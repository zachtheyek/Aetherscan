"""
Process-pool wrapper for the RF SHAP passes.

shap's TreeSHAP C extension is single-threaded (no OpenMP, no ``n_jobs``), so explaining a
1000-tree forest at production sample counts runs for hours-to-days — dominated by the interaction
pass. SHAP values are per-sample independent, though, so we chunk the samples across processes and
call a **stock** ``shap.TreeExplainer`` in each worker (not a fork of the algorithm — just
parallelism). Measured ~40-45x on a 96-core node, byte-identical to the single-threaded result.

This module is deliberately kept small and off the TF/training import graph. ``train.py`` imports
TensorFlow at module level (and pulls in matplotlib/umap/…), and multiprocessing's ``spawn`` re-imports
the parent's ``__main__`` (``aetherscan.main`` → TF → the whole training stack) into every worker. So
the pool runs under the **forkserver** start method with an **empty preload**: the fork server is
spawned once, clean (no ``__main__`` re-import), and workers fork from it — importing only this module
+ shap, never TF. See ``_compute_or_load_shap_values`` in ``train.py`` for the caller and
``docs/TRAINING_PIPELINE.md`` for the CPU-vs-GPU comparison behind this choice.

Design notes:
  * **Rebuild the explainer inside each worker** from the picklable sklearn RF — never pickle a
    pre-built ``TreeExplainer`` into workers (segfaults large-model workers; shap #1204). Workers
    load the RF from its persisted joblib path so the model isn't re-serialised through the pool.
  * **One pool per session** (``shap_pool``): all three passes map onto the same worker set, so
    workers start, load the RF, and build their explainers once per session rather than once per
    pass. Each worker caches one explainer per pass family (plain vs log-loss) — see
    ``_get_explainer``.
  * **forkserver + empty preload** keeps workers off the TF/training stack (see above); the fork
    server is spawned once and forks lightweight workers.
  * **Pin BLAS/OpenMP threads to 1 per worker** so N workers don't oversubscribe the CPU (best-effort:
    shap's TreeSHAP is single-threaded, so this only tames incidental numpy/BLAS threads).
"""

from __future__ import annotations

import contextlib
import logging
import os
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, wait
from time import monotonic

import numpy as np

from aetherscan.manager.manager import (
    block_shutdown_retry_for_children,
    plot_worker_pool,
)

logger = logging.getLogger(__name__)

# Kinds of SHAP pass a worker can run.
_RAW_KINDS = ("summary", "interaction")
_LOGLOSS_KIND = "logloss"

# Per-worker globals, populated once by the pool initializer (or in-process for the n_workers==1
# fallback). Module-level so the forkserver workers can resolve them. _EXPLAINERS caches one built
# explainer per pass family ("raw" vs "logloss") so a worker serving several chunks — and several
# passes, now that one pool spans all of them — parses the forest once per family, not per chunk.
_RF = None
_BACKGROUND = None
_EXPLAINERS: dict[str, object] = {}

# Rows per chunk. The overrun past a deadline is one chunk per worker, so chunks are small:
# eight rows for summary and log-loss, one for interaction, whose rows cost far more (about 80
# times a summary row at 48 features). The chunking cannot change the numbers: TreeSHAP is
# per-sample exact and per-sample independent.
_CHUNK_SIZES = {"summary": 8, "interaction": 1, "logloss": 8}
_PROGRESS_SECONDS = 300.0

_ChunkTask = tuple[str, np.ndarray, np.ndarray | None]


def select_positive_class_shap(values, log_loss: bool = False) -> np.ndarray:
    """
    Normalize SHAP output across shap versions into a single positive-class ndarray.

    TreeExplainer returns results in several shapes depending on shap version & task:
    - classic binary classification: list ``[neg, pos]`` of ``(n, F)`` arrays
    - newer shap, last axis is class: ``(n, F, 2)`` for values, ``(n, F, F, 2)`` for interactions
    - log-loss (single scalar output): ``(n, F)`` or ``(n, F, F)``

    Picks the positive-class slice in all cases. For log-loss there is only one output, so it is
    returned as-is (modulo a preserved class axis). Kept here (not in train.py) so both the pipeline
    and the TF-free workers share one definition.
    """
    if log_loss:
        if isinstance(values, list):
            return np.asarray(values[0])
        values = np.asarray(values)
        # newer shap preserves the class axis even for model_output="log_loss":
        # (n, F, 2) -> (n, F); (n, F, F, 2) -> (n, F, F)
        if values.ndim >= 3 and values.shape[-1] == 2:
            return values[..., 1]
        return values

    if isinstance(values, list):
        return np.asarray(values[1])

    values = np.asarray(values)
    # (n, F, 2) -> (n, F); (n, F, F, 2) -> (n, F, F)
    if values.ndim >= 3 and values.shape[-1] == 2:
        return values[..., 1]
    return values


def _pin_worker_threads() -> None:
    # Must run before numpy/shap import their native thread pools. shap's TreeSHAP is single-threaded
    # anyway, so this only tames incidental numpy/BLAS threads — but with all cores as workers that
    # still matters. setdefault so an explicitly-set env is respected.
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        os.environ.setdefault(var, "1")


def _worker_init(rf_path: str, background) -> None:
    """Pool initializer: pin threads, then load the RF once per worker (rebuild-per-worker source)."""
    _pin_worker_threads()
    import joblib  # noqa: PLC0415  (deferred so _pin_worker_threads() sets env before numpy/BLAS init)

    global _RF, _BACKGROUND
    _RF = joblib.load(rf_path)
    _BACKGROUND = background
    # In-process (n_workers==1) sessions reuse this module's globals across calls — drop any
    # explainers built for a previous session's RF.
    _EXPLAINERS.clear()


def _get_explainer(kind: str):
    """
    Return the cached per-worker explainer for ``kind``, building it on first use.

    The log-loss pass needs a structurally different explainer (interventional:
    ``model_output="log_loss"`` + background data), so it gets its own cache slot; the summary
    and interaction passes share the one plain ``TreeExplainer``.
    """
    import shap  # noqa: PLC0415  (deferred so the worker pins threads before shap/BLAS init)

    # Validate here, not just at the top-level API: the in-process (n_workers <= 1) path
    # reaches _worker without _validate_pass, and silently collapsing an unknown kind into
    # the "raw" slot would hand a future pass the wrong explainer.
    if kind != _LOGLOSS_KIND and kind not in _RAW_KINDS:
        raise ValueError(f"unknown SHAP kind {kind!r}")
    key = _LOGLOSS_KIND if kind == _LOGLOSS_KIND else "raw"
    explainer = _EXPLAINERS.get(key)
    if explainer is None:
        if key == _LOGLOSS_KIND:
            explainer = shap.TreeExplainer(_RF, data=_BACKGROUND, model_output="log_loss")
        else:
            explainer = shap.TreeExplainer(_RF)
        _EXPLAINERS[key] = explainer
    return explainer


def _worker(task: _ChunkTask) -> np.ndarray:
    """Compute one SHAP pass on one chunk of samples using the module-global RF. Returns the
    positive-class array for the chunk."""
    kind, x_chunk, y_chunk = task
    explainer = _get_explainer(kind)

    # Suppress shap's tqdm (it writes to stderr, which the pipeline logger forwards to Slack).
    with open(os.devnull, "w") as devnull, contextlib.redirect_stderr(devnull):
        if kind == _LOGLOSS_KIND:
            raw = explainer.shap_values(x_chunk, y=y_chunk)
        elif kind == "interaction":
            raw = explainer.shap_interaction_values(x_chunk)
        else:
            raw = explainer.shap_values(x_chunk)
    return select_positive_class_shap(raw, log_loss=(kind == _LOGLOSS_KIND))


def _validate_pass(kind: str, n: int) -> None:
    if kind != _LOGLOSS_KIND and kind not in _RAW_KINDS:
        raise ValueError(f"unknown SHAP kind {kind!r}")
    if n == 0:
        raise ValueError("cannot explain zero samples")


def _run_chunks(
    submit: Callable[[_ChunkTask], Future[np.ndarray]],
    kind: str,
    x: np.ndarray,
    y: np.ndarray | None,
    chunks: list[slice],
    *,
    n_workers: int,
    deadline: float | None = None,
    clock: Callable[[], float] = monotonic,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return input positions, SHAP values, and elapsed seconds in one pass."""
    started = clock()
    next_progress = started + _PROGRESS_SECONDS
    limit = (
        "no time limit"
        if deadline is None
        else f"limit in {max(0, deadline - started) / 60:.1f} min"
    )
    logger.info(
        f"SHAP {kind} starting: {len(x)} samples, {len(chunks)} chunks, {n_workers} workers, "
        f"{limit}"
    )

    pending: dict[Future[np.ndarray], int] = {}
    results: dict[int, np.ndarray] = {}
    next_chunk = held = 0
    while pending or next_chunk < len(chunks):
        now = clock()
        if now >= next_progress:
            elapsed = now - started
            estimate = (
                f"about {elapsed * (len(x) - held) / held / 60:.1f} min for the rest at this rate"
                if held
                else "rate unknown yet"
            )
            limit = (
                "no time limit"
                if deadline is None
                else f"limit in {max(0, deadline - now) / 60:.1f} min"
            )
            logger.info(
                f"SHAP {kind} progress: {held}/{len(x)} samples in {elapsed / 60:.1f} min, "
                f"{estimate}, {limit}"
            )
            next_progress = now + _PROGRESS_SECONDS

        # Give every idle worker its first chunk even after the deadline. The first wave
        # runs in parallel, so the overrun is still one chunk per worker and a cut pass
        # always holds at least one whole chunk.
        while (
            next_chunk < len(chunks)
            and len(pending) < n_workers
            and (deadline is None or next_chunk < n_workers or clock() < deadline)
        ):
            chunk = chunks[next_chunk]
            task = kind, x[chunk], None if y is None else y[chunk]
            pending[submit(task)] = next_chunk
            next_chunk += 1
        if not pending:
            break

        # After the first wave, the deadline stops submissions. Draining submitted chunks
        # leaves the pool clean. Keeping chunks regardless of their own cost avoids favoring
        # cheap samples. A cancelled future means the pool was stopped and its error must
        # end the pass.
        now = clock()
        wake_at = next_progress
        if deadline is not None and now < deadline:
            wake_at = min(wake_at, deadline)
        done = {future for future in pending if future.done()}
        if not done:
            done, _ = wait(pending, timeout=max(0, wake_at - now), return_when=FIRST_COMPLETED)
        for future in done:
            values = future.result()
            results[pending.pop(future)] = values
            held += len(values)

    elapsed = clock() - started
    cut = held < len(x)
    rate = held / elapsed if elapsed else 0.0
    report = logger.warning if cut else logger.info
    report(
        f"SHAP {kind} held {held}/{len(x)} samples in {elapsed:.1f} s ({rate:.3f} samples/s)"
        f"{', time limit' if cut else ''}"
    )
    ordered = sorted(results)
    positions = np.concatenate([np.arange(*chunks[i].indices(len(x))) for i in ordered])
    return positions, np.concatenate([results[i] for i in ordered]), elapsed


@contextlib.contextmanager
def shap_pool(rf_path: str, n_workers: int, *, background: np.ndarray | None = None):
    """
    One worker pool shared by every SHAP pass computed inside the block.

    Yields ``run(kind, x, y=None, *, deadline=None)`` computing the positive-class SHAP values for
    one pass ``kind`` in ``{"summary", "interaction", "logloss"}``. Each pass historically spun
    up (and tore down) its own pool; sharing one pool starts the workers — and parses the RF
    into per-worker explainers (see ``_get_explainer``) — once per session instead of once per
    pass. ``background`` must be supplied at pool creation when a ``"logloss"`` pass will run
    (workers receive it through the initializer, not per task). ``n_workers <= 1`` runs every
    pass in-process (no pool) — single-core hosts or tiny inputs.

    Each pass returns ``(positions, values, seconds)``. Positions refer to rows of ``x``, in
    submission order. The optional deadline is monotonic.
    """
    worker_count = max(1, n_workers)

    def run(
        kind: str,
        x: np.ndarray,
        y: np.ndarray | None = None,
        *,
        deadline: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        _validate_pass(kind, len(x))
        size = _CHUNK_SIZES[kind]
        chunks = [slice(i, min(i + size, len(x))) for i in range(0, len(x), size)]
        return _run_chunks(submit, kind, x, y, chunks, n_workers=worker_count, deadline=deadline)

    if n_workers <= 1:
        _worker_init(rf_path, background)

        def submit_in_process(task: _ChunkTask) -> Future[np.ndarray]:
            future = Future()
            future.set_result(_worker(task))
            return future

        submit = submit_in_process
        yield run
        return

    # forkserver with an EMPTY preload: the fork server is spawned clean and does NOT re-import the
    # parent's __main__ (aetherscan.main -> TF -> the whole training stack), so workers stay light.
    with plot_worker_pool(
        n_workers,
        name="shap",
        initializer=_worker_init,
        initargs=(rf_path, background),
    ) as pool:

        def submit_to_pool(task: _ChunkTask) -> Future[np.ndarray]:
            # On rf-shap-compute the mask protects child bootstrap; Python handles retries on main.
            with block_shutdown_retry_for_children():
                return pool.submit(_worker, task)

        submit = submit_to_pool
        yield run


def parallel_shap(
    rf_path: str,
    x: np.ndarray,
    kind: str,
    n_workers: int,
    *,
    background: np.ndarray | None = None,
    y: np.ndarray | None = None,
) -> np.ndarray:
    """
    Compute the positive-class SHAP values for ``x`` under one pass ``kind`` in
    ``{"summary", "interaction", "logloss"}``, chunked across up to ``n_workers`` worker processes
    (a dedicated single-pass pool; callers running several passes should hold one ``shap_pool``
    open instead — ``_compute_or_load_shap_values`` in ``train.py`` does).

    ``rf_path`` is the persisted sklearn RF joblib (each worker loads it). ``background`` and ``y`` are
    required only for the ``"logloss"`` (interventional) pass. TreeSHAP is per-sample deterministic, so
    the concatenated result is bitwise-identical to the single-process computation.
    """
    _validate_pass(kind, len(x))
    with shap_pool(rf_path, max(1, min(n_workers, len(x))), background=background) as run:
        _, values, _ = run(kind, x, y)
        return values
