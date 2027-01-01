"""
Inference orchestration for Aetherscan Pipeline
Implements distributed encoding of preprocessed cadence snippets and Random Forest candidate
classification. Supports distributed datasets, per-replica latent generation, and writing
predictions / latent vectors to the database for downstream analysis.
"""

from __future__ import annotations

import gc
import heapq
import itertools
import logging
import os
import time
import zlib
from contextlib import contextmanager
from dataclasses import dataclass
from zipfile import BadZipFile

import joblib
import numpy as np
import tensorflow as tf
from scipy.sparse import issparse
from sklearn.ensemble import RandomForestClassifier

from aetherscan.benchmark import stage_timer
from aetherscan.config import Config, get_config
from aetherscan.db import get_db, get_machine_name
from aetherscan.display_tag import display_tag
from aetherscan.latent_variants import (
    apply_probability_calibrator,
    build_variant_features,
    calibrator_method_mismatch,
    exception_detail,
    probability_calibrator_problem,
    variant_feature_count,
)
from aetherscan.manager.manager import raise_if_shutdown_requested
from aetherscan.models import RandomForestModel, prepare_latent_features
from aetherscan.owned_tmp import owned_tmp_path
from aetherscan.run_state import inference_config_fingerprint
from aetherscan.seeding import (
    INFERENCE_SEED_VERSION,
    STREAM_INFERENCE_MC,
    STREAM_REFERENCE_CLOUD,
    legacy_file_content_key,
    reference_cloud_priorities,
    seed_tensorflow,
    stamp_mc_noise,
)

logger = logging.getLogger(__name__)

# Quantile levels stored in each cadence's confidence summary (inference_cadences manifest)
_CONFIDENCE_QUANTILES = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)


@contextmanager
def _inference_stage(stage: str, stage_totals: dict[str, float] | None):
    if stage_totals is None:
        with stage_timer(stage):
            yield
    else:
        start = time.perf_counter()
        try:
            yield
        finally:
            stage_totals[stage] = stage_totals.get(stage, 0.0) + (time.perf_counter() - start)


class NonRetryableInferenceError(RuntimeError):
    """End a run without retrying when no inputs can safely be attempted.

    The pass records permanent failures of individual inputs, continues scoring other
    inputs, and skips the failed inputs if a transient error triggers another pass in
    this invocation.
    """


class PermanentCadenceInferenceError(RuntimeError):
    """An on-disk input failure that is deterministic within the current invocation."""


class InferencePassError(RuntimeError):
    """Report unresolved input failures alongside the totals scored so far."""

    def __init__(
        self,
        permanent_failures: dict[str, str],
        transient_failures: dict[str, str],
        *,
        totals: dict[str, int] | None = None,
    ):
        self.has_transient_failures = bool(transient_failures)
        self.totals = totals
        lines = [
            f"Inference stage failed for {len(permanent_failures) + len(transient_failures)} cadence(s)."
        ]
        for label, failures in (
            ("Permanent", permanent_failures),
            ("Transient", transient_failures),
        ):
            if failures:
                reasons = ", ".join(
                    f"{path}: {reason}" for path, reason in sorted(failures.items())
                )
                lines.append(f"{label} failures: {reasons}")
        super().__init__("\n".join(lines))


def validate_stamp_frequency_count(
    stamp_frequencies_mhz: list[float] | None, n_file_rows: int, npy_path: str
) -> None:
    """Validate sidecar frequencies against the stamp file's original row count."""
    if stamp_frequencies_mhz is not None and len(stamp_frequencies_mhz) != n_file_rows:
        raise PermanentCadenceInferenceError(
            f"stamp_frequencies_mhz has {len(stamp_frequencies_mhz)} entries but "
            f"stamp file {npy_path} has {n_file_rows} rows"
        )


def _above_threshold(scores: np.ndarray, threshold: float) -> np.ndarray:
    return np.asarray(scores, dtype=np.float32) > np.float32(threshold)


def decide_candidates(
    rule: str,
    screening_probas: np.ndarray,
    screened: np.ndarray,
    mc_mean: np.ndarray,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the reported decision probabilities and strict float32 verdicts."""
    if rule == "deterministic":
        return screening_probas, _above_threshold(screening_probas, threshold)
    if rule == "mc_mean":
        scores = np.where(screened, np.nan_to_num(mc_mean), screening_probas)
        return scores, screened & _above_threshold(scores, threshold)
    raise ValueError(f"Unknown decision score {rule!r}")


def summarize_confidences(
    proba_true: np.ndarray, threshold: float, decision_score: str = "deterministic"
) -> dict:
    """
    Aggregate a cadence's P(true) vector into the JSON-serializable confidence summary
    stored on its inference_cadences manifest row.

    Returns n, threshold, decision_score, n_above_threshold, mean, min, max, and quantiles.
    The quantiles map 'p01'/'p05'/.../'p99' to values of proba_true. Keeping the summary in
    the manifest means run-level artifacts don't depend on the positives-only
    inference_results table. Raises ValueError on an empty vector (a cadence with zero
    snippets never reaches inference).
    """
    proba_true = np.asarray(proba_true, dtype=np.float64)
    if proba_true.size == 0:
        raise ValueError("summarize_confidences requires at least one confidence value")

    quantiles = np.quantile(proba_true, _CONFIDENCE_QUANTILES)
    return {
        "n": int(proba_true.size),
        "threshold": float(threshold),
        "decision_score": decision_score,
        "n_above_threshold": int(_above_threshold(proba_true, threshold).sum()),
        "mean": float(proba_true.mean()),
        "min": float(proba_true.min()),
        "max": float(proba_true.max()),
        "quantiles": {
            f"p{int(q * 100):02d}": float(v)
            for q, v in zip(_CONFIDENCE_QUANTILES, quantiles, strict=True)
        },
    }


# Row blocks bound scratch memory. Tree grouping fixes the summation order across hosts.
_FOREST_PREDICTION_BLOCK_ROWS = 65_536
_FOREST_PREDICTION_TREE_GROUPS = 32


def _sum_tree_probabilities(trees, features: np.ndarray, n_classes: int) -> np.ndarray:
    total = np.zeros((len(features), n_classes), dtype=np.float64)
    for tree in trees:
        total += tree.predict_proba(features, check_input=False)
    return total


def _predict_forest_proba(model, features: np.ndarray) -> np.ndarray:
    """Score contiguous groups of trees in parallel and reduce them in fixed order."""
    if issparse(features):
        raise TypeError("Forest inference requires dense features. Sparse input is unsupported.")
    if not isinstance(model, RandomForestClassifier):
        return model.predict_proba(features)

    # NOTE: This private method is covered by our scikit-learn pin (<1.6).
    # Re-check the method and the tree prediction contract on any scikit-learn bump.
    features = model._validate_X_predict(np.ascontiguousarray(features, dtype=np.float32))
    if model.n_outputs_ != 1:
        raise TypeError("Inference does not support a multi-output forest.")
    trees = model.estimators_
    n_trees = len(trees)
    n_groups = min(n_trees, _FOREST_PREDICTION_TREE_GROUPS)
    groups = [
        trees[i * n_trees // n_groups : (i + 1) * n_trees // n_groups] for i in range(n_groups)
    ]
    n_jobs = min(n_groups, joblib.effective_n_jobs(model.n_jobs))
    result = np.empty((len(features), model.n_classes_), dtype=np.float64)
    with joblib.Parallel(n_jobs=n_jobs, backend="threading") as parallel:
        for start in range(0, len(features), _FOREST_PREDICTION_BLOCK_ROWS):
            rows = slice(start, start + _FOREST_PREDICTION_BLOCK_ROWS)
            total, *partials = parallel(
                joblib.delayed(_sum_tree_probabilities)(group, features[rows], model.n_classes_)
                for group in groups
            )
            for partial in partials:
                total += partial
            total /= n_trees
            result[rows] = total
    return result


def _batched_mc_scores(
    rf_model: RandomForestModel,
    calibrator: dict | None,
    variant: str,
    mean_flat: np.ndarray,
    logvar_flat: np.ndarray,
    num_observations: int,
    latent_dim: int,
    active_dims: list[int] | None,
    mc_draws: int,
    root_seed: int | None,
    identities: np.ndarray,
) -> np.ndarray:
    """Return (stamp, draw) probabilities, with fixed reductions within each stamp."""
    n_rows, n_features = mean_flat.shape
    scores = np.empty((n_rows, mc_draws), dtype=np.float64)
    # Cap temporary feature storage while keeping forest calls large enough to amortize dispatch.
    for start in range(0, n_rows, 4096):
        rows = slice(start, start + 4096)
        logvar = logvar_flat[rows]
        sampled = stamp_mc_noise(root_seed, identities[rows], mc_draws, n_features)
        sampled *= np.exp(0.5 * logvar[:, None, :])
        sampled += mean_flat[rows, None, :]
        features = build_variant_features(
            variant,
            sampled.reshape(-1, n_features),
            np.repeat(logvar, mc_draws, axis=0),
            num_observations,
            latent_dim,
            active_dims,
        )
        probas = _predict_forest_proba(rf_model.model, features)[:, 1]
        scores[rows] = apply_probability_calibrator(calibrator, probas).reshape(-1, mc_draws)
    return scores


@dataclass
class StampScores:
    raw: np.ndarray
    screening: np.ndarray
    screened: np.ndarray
    mc_mean: np.ndarray
    mc_std: np.ndarray
    decision: np.ndarray
    candidates: np.ndarray


def score_stamps(
    config,
    rf_model: RandomForestModel,
    calibrator: dict | None,
    mean_flat: np.ndarray,
    logvar_flat: np.ndarray,
    identities: np.ndarray,
    *,
    force_mc: bool = False,
) -> StampScores:
    """Score posteriors with the same stamp keys in inference and the probe.

    Forced MC adds diagnostics for screen rejects while preserving their decision scores.
    """
    settings = config.inference
    variant = config.rf.latent_variant
    geometry = config.data.num_observations, config.beta_vae.latent_dim, config.rf.active_dims
    features = build_variant_features(variant, mean_flat, logvar_flat, *geometry)
    raw = _predict_forest_proba(rf_model.model, features)[:, 1]
    screening = apply_probability_calibrator(calibrator, raw).astype(np.float32)
    screened = _above_threshold(screening, settings.screening_threshold)
    mc_mean = np.full(len(screening), np.nan, dtype=np.float32)
    mc_std = np.full_like(mc_mean, np.nan)
    sampled = np.ones_like(screened) if force_mc else screened
    if settings.mc_draws and sampled.any():
        draws = _batched_mc_scores(
            rf_model,
            calibrator,
            variant,
            mean_flat[sampled],
            logvar_flat[sampled],
            *geometry,
            settings.mc_draws,
            config.reproducibility.seed,
            identities[sampled],
        )
        mc_mean[sampled] = draws.mean(axis=1)
        mc_std[sampled] = draws.std(axis=1)
    scores, candidates = decide_candidates(
        settings.decision_score, screening, screened, mc_mean, settings.classification_threshold
    )
    return StampScores(raw, screening, screened, mc_mean, mc_std, scores, candidates)


class ReferenceCloudReservoir:
    """Keep the bottom-k pass-1 rejects by content-keyed priority.

    The cadence and stamp identities break priority ties and travel with the posterior
    parameters so the selected rows can be MC-scored in any order. Priority keys are
    offered and persisted as uint64 and stored in the heap as Python ints.
    """

    def __init__(self, capacity: int):
        self.capacity = int(capacity)
        self.seen = 0
        self.covered: set[int] = set()
        self.known_gaps: set[int] = set()
        self.snapshot_path: str | None = None
        self._snapshot_config: dict[str, int | str] = {}
        self.snapshot_loaded = False
        self._pending_cadence: int | None = None
        # Max-heap via negated keys; the monotonic counter breaks exact key ties without
        # ever comparing the payload arrays
        self._heap: list[tuple[tuple, int, np.ndarray, np.ndarray, float]] = []
        self._tiebreak = itertools.count()
        self._open_backup: (
            tuple[int, list[tuple[tuple, int, np.ndarray, np.ndarray, float]], int] | None
        ) = None

    def discard_open_cadence(self) -> None:
        """Restore the reservoir to before the first part of the open cadence."""
        if self._open_backup is not None:
            cadence_key, self._heap, self.seen = self._open_backup
            self.covered.discard(cadence_key)
            self._open_backup = None
            self._pending_cadence = None

    def offer(
        self,
        keys: np.ndarray,
        mean_flat: np.ndarray,
        log_var_flat: np.ndarray,
        screening_probas: np.ndarray,
        identities: np.ndarray,
        *,
        cadence_key: int | None = None,
        completes_cadence: bool = True,
    ) -> bool:
        """Take a cadence's rejects; return False when nothing was taken because the
        reservoir is disabled or the cadence is already covered."""
        n_rows = len(mean_flat)
        if self.capacity <= 0:
            return False
        if n_rows and not np.issubdtype(keys.dtype, np.unsignedinteger):
            raise TypeError(
                f"Reference-cloud priority keys must be unsigned integers, got {keys.dtype}."
            )
        if cadence_key is None:
            if n_rows == 0:
                return False
            cadence_key = int(identities[0, 0])
        if self._pending_cadence is not None and self._pending_cadence != cadence_key:
            raise ValueError(
                f"Cadence {self._pending_cadence} is still open. A split cadence must be "
                f"completed before another one is offered."
            )
        if self._pending_cadence is None and self._open_backup is not None:
            completed_key = self._open_backup[0]
            if cadence_key != completed_key:
                raise ValueError(f"Cadence {completed_key} awaits its snapshot.")
        if cadence_key in self.covered:
            return False
        if not completes_cadence and self._pending_cadence is None:
            self._open_backup = (cadence_key, self._heap.copy(), self.seen)
        self._pending_cadence = None if completes_cadence else cadence_key
        if completes_cadence:
            self.covered.add(cadence_key)
            # Keep a split cadence's backup until its snapshot is published.
        if n_rows == 0:
            return True
        self.seen += n_rows

        # Prefilter against the worst retained priority. Process ties by stamp identity.
        if len(self._heap) >= self.capacity:
            candidate_idx = np.nonzero(keys <= -self._heap[0][0][0])[0]
        else:
            candidate_idx = np.arange(n_rows)
        candidate_idx = candidate_idx[np.argsort(keys[candidate_idx], kind="stable")]

        for i in candidate_idx:
            row = int(i)
            cadence, stamp = (int(value) for value in identities[row])
            priority = (-keys[row].item(), -cadence, -stamp)
            if len(self._heap) >= self.capacity and priority[0] < self._heap[0][0][0]:
                break
            item = (
                priority,
                next(self._tiebreak),
                np.array(mean_flat[row]),
                np.array(log_var_flat[row]),
                float(screening_probas[row]),
            )
            if len(self._heap) < self.capacity:
                heapq.heappush(self._heap, item)
            elif priority > self._heap[0][0]:
                heapq.heapreplace(self._heap, item)
        return True

    @property
    def cadences_offered(self) -> int:
        return len(self.covered)

    def arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if not self._heap:
            empty = np.empty((0, 0), dtype=np.float32)
            return empty, empty, np.empty(0, dtype=np.float32), np.empty((0, 2), dtype=np.uint64)
        ordered = sorted(self._heap, key=lambda item: item[0], reverse=True)
        return (
            np.stack([item[2] for item in ordered]),
            np.stack([item[3] for item in ordered]),
            np.asarray([item[4] for item in ordered], dtype=np.float32),
            np.asarray([(-item[0][1], -item[0][2]) for item in ordered], dtype=np.uint64),
        )

    def save(self) -> None:
        """Atomically publish the snapshot when configured by load()."""
        if self._pending_cadence is not None:
            raise ValueError(
                f"Cannot save the reference-cloud snapshot while cadence "
                f"{self._pending_cadence} is still open."
            )
        path = self.snapshot_path
        if path is None:
            self._open_backup = None
            return
        os.makedirs(os.path.dirname(path), exist_ok=True)
        keys = [-item[0][0] for item in self._heap]
        with owned_tmp_path(path) as tmp_path:
            with open(tmp_path, "wb") as handle:
                np.savez(
                    handle,
                    **self._snapshot_config,
                    priority_keys=np.asarray(keys, dtype=np.uint64),
                    tiebreaks=np.asarray([item[1] for item in self._heap], dtype=np.int64),
                    identities=np.asarray(
                        [(-item[0][1], -item[0][2]) for item in self._heap], dtype=np.uint64
                    ).reshape(-1, 2),
                    latent_mean=np.asarray([item[2] for item in self._heap])
                    if keys
                    else np.empty((0, 0), dtype=np.float32),
                    latent_log_var=np.asarray([item[3] for item in self._heap])
                    if keys
                    else np.empty((0, 0), dtype=np.float32),
                    screening_proba=np.asarray([item[4] for item in self._heap], dtype=np.float64),
                    rejects_seen=np.int64(self.seen),
                    covered=np.asarray(sorted(self.covered), dtype=np.uint64),
                    known_gaps=np.asarray(sorted(self.known_gaps), dtype=np.uint64),
                )
            os.replace(tmp_path, path)
        self._open_backup = None

    @classmethod
    def load(cls, config: Config) -> ReferenceCloudReservoir:
        """Build the configured reservoir, restoring a usable snapshot if present."""
        capacity = config.inference.reference_cloud_size if config.inference.mc_draws else 0
        reservoir = cls(capacity)
        if capacity <= 0:
            return reservoir

        tag = display_tag(config.checkpoint.save_tag, get_machine_name())
        path = os.path.join(config.output_path, f"inference_reference_cloud_state_{tag}.npz")
        root_seed = config.reproducibility.seed
        snapshot_config = {
            "capacity": capacity,
            "root_seed": str(-1 if root_seed is None else root_seed),
            "reservoir_key_stream": STREAM_REFERENCE_CLOUD,
            "seed_scheme_version": INFERENCE_SEED_VERSION,
            "config_fingerprint": inference_config_fingerprint(config.to_dict()),
        }
        reservoir.snapshot_path = path
        reservoir._snapshot_config = snapshot_config
        try:
            with np.load(path, allow_pickle=False) as state:
                for field, expected in snapshot_config.items():
                    stored = state[field].item()
                    if stored != expected:
                        raise ValueError(
                            f"{field} differs (snapshot {stored!r}, current {expected!r})"
                        )
                seen = int(state["rejects_seen"].item())
                covered = state["covered"]
                gaps = state["known_gaps"]
                keys = state["priority_keys"]
                tiebreaks = state["tiebreaks"]
                identities = state["identities"]
                means = state["latent_mean"]
                log_vars = state["latent_log_var"]
                screening = state["screening_proba"]
                rows = min(seen, capacity)
                if (
                    keys.shape != (rows,)
                    or tiebreaks.shape != (rows,)
                    or len(set(tiebreaks.tolist())) != rows
                    or identities.shape != (rows, 2)
                    or identities.dtype != np.uint64
                    or means.ndim != 2
                    or len(means) != rows
                    or means.shape != log_vars.shape
                    or screening.shape != (rows,)
                    or covered.ndim != 1
                    or covered.dtype != np.uint64
                    or gaps.ndim != 1
                    or gaps.dtype != np.uint64
                ):
                    raise ValueError("invalid reference-cloud snapshot rows or coverage")
                heap = [
                    (
                        (-key.item(), -int(cadence), -int(stamp)),
                        int(tiebreak),
                        mean,
                        log_var,
                        float(proba),
                    )
                    for key, tiebreak, (cadence, stamp), mean, log_var, proba in zip(
                        keys, tiebreaks, identities, means, log_vars, screening, strict=True
                    )
                ]
                heapq.heapify(heap)
        except FileNotFoundError:
            return reservoir
        except (
            BadZipFile,
            EOFError,
            KeyError,
            OverflowError,
            TypeError,
            ValueError,
            zlib.error,
        ) as e:
            raise_if_shutdown_requested(e)
            refused_path = f"{path}.refused"
            try:
                os.replace(path, refused_path)
            except OSError as move_error:
                raise_if_shutdown_requested(move_error)
                logger.warning(
                    f"Refused reference-cloud snapshot {path} ({e}). Could not move it to "
                    f"{refused_path} ({move_error}). The snapshot will be overwritten."
                )
            else:
                logger.warning(
                    f"Refused reference-cloud snapshot {path} ({e}). Moved to {refused_path}"
                )
            return reservoir

        reservoir.seen = seen
        reservoir.covered = set(covered.tolist())
        reservoir.known_gaps = set(gaps.tolist())
        reservoir._heap = heap
        reservoir._tiebreak = itertools.count(int(tiebreaks.max()) + 1 if heap else 0)
        reservoir.snapshot_loaded = True
        return reservoir


def reference_cloud_path(config: Config) -> str:
    """Path to the finalized reference cloud for this run."""
    tag = display_tag(config.checkpoint.save_tag, get_machine_name())
    return os.path.join(config.output_path, f"inference_reference_cloud_{tag}.npz")


def _derive_encode_model(encoder):
    """Encode-only view of the VAE encoder (#301): inference consumes z_mean/z_log_var and
    discards the sampled z, but the Sampling layer's tf.random draw is a STATEFUL op that
    graph pruning must retain — it executed per step per replica for nothing. Slicing the
    functional encoder's first two outputs excludes the sampling branch from the traced
    graph (the z_mean/z_log_var tensors are the same graph nodes, so outputs are unchanged).

    Must be called inside strategy.scope() (its Model wraps the encoder's mirrored
    variables). Returns the full encoder unchanged as a graceful fallback when the submodel
    can't be built.

    Shape contract the traced encode step relies on: the encoder is
    keras.Model(inputs, [z_mean, z_log_var, z]) (vae.py — 3 heads). The guard checks the
    SOURCE encoder's head COUNT (not the derived model's, which is always <= 2 by
    construction, #305 pass-2 note): a future encoder that adds or drops a head falls back
    loudly instead of the [:2] slice silently taking the wrong two tensors. A head REORDER
    at the same count is still vae.py's construction contract (unguardable by shape alone).
    """
    import tensorflow as tf  # noqa: PLC0415  (module already imports it; local keeps the helper self-contained)

    try:
        if len(encoder.outputs) != 3:
            raise ValueError(
                f"encoder has {len(encoder.outputs)} outputs, expected 3 "
                f"(z_mean, z_log_var, z); refusing to build a potentially mis-sliced "
                f"encode submodel"
            )
        return tf.keras.Model(encoder.inputs, encoder.outputs[:2])
    except Exception as e:
        logger.warning(
            f"Encode-only submodel derivation failed ({e}); using the full encoder "
            f"(the discarded sampling op will run per step)"
        )
        return encoder


def load_probability_calibrator(rf_path: str, config: Config) -> dict | None:
    """
    The checked probability calibrator of the forest at rf_path, or None when the saved
    training config records none (#282). Applying it identically at scoring time is
    mandatory (an unapplied calibrator is a silent train/serve mismatch), so a missing,
    unreadable or foreign calibrator is a hard error (#628).
    """
    if not config.rf.calibration_active:
        return None
    calibrator_path = os.path.join(
        os.path.dirname(rf_path),
        os.path.basename(rf_path).replace("random_forest", "rf_calibrator"),
    )
    recorded_method = config.rf.calibration_method
    try:
        calibrator = joblib.load(calibrator_path)
    except Exception as e:
        raise_if_shutdown_requested(e)
        if isinstance(e, FileNotFoundError) and not os.path.exists(calibrator_path):
            raise FileNotFoundError(
                f"config records an active probability calibrator "
                f"({recorded_method}) but {calibrator_path} does not "
                "exist — refusing to score uncalibrated (train/serve mismatch)"
            ) from None
        raise ValueError(f"Refusing to score: {calibrator_path}: {exception_detail(e)}") from e
    if (problem := probability_calibrator_problem(calibrator)) is not None:
        raise ValueError(f"Refusing to score: {calibrator_path}: {problem}")
    mismatch = calibrator_method_mismatch(calibrator["method"], recorded_method)
    if mismatch is not None:
        raise ValueError(f"Refusing to score: {calibrator_path}: {mismatch}")
    logger.info(f"Loaded probability calibrator ({calibrator['method']}) from {calibrator_path}")
    return calibrator


class InferencePipeline:
    """Inference pipeline"""

    def __init__(
        self,
        strategy: tf.distribute.Strategy = None,
        *,
        reference_reservoir: ReferenceCloudReservoir | None = None,
    ):
        """
        Initialize the inference pipeline with an optional tf.distribute strategy (defaults to
        the current strategy, i.e. no-op for single-device).
        """
        self.config = get_config()
        if self.config is None:
            raise ValueError("get_config() returned None")

        self.db = get_db()
        if self.db is None:
            raise ValueError("get_db() returned None")
        self.start_time = time.time()

        # Reproducibility (#279): inference used to be entirely unseeded — the encoder's
        # Sampling layer drew fresh entropy every run, so the same encoder + RF + stamps
        # could yield a different candidate set on every run. Seed TF's global RNG from the
        # shared root seed (sub-key 1 = the inference stream; training uses 0) and honor
        # tf_deterministic_ops on this path too. run_inference re-seeds per cadence.
        applied_tf_seed = seed_tensorflow(
            self.config.reproducibility.seed,
            self.config.reproducibility.tf_deterministic_ops,
            1,
        )
        if applied_tf_seed is not None:
            logger.info(
                f"Seeded TF global RNG from root seed {self.config.reproducibility.seed} "
                f"(derived inference stream seed {applied_tf_seed})"
            )

        # Set distributed strategy
        self.strategy = strategy or tf.distribute.get_strategy()
        self.num_replicas = self.strategy.num_replicas_in_sync

        # Initialize models
        self.init_models(
            encoder_path=self.config.inference.encoder_path, rf_path=self.config.inference.rf_path
        )

        self.latent_dim = self.config.beta_vae.latent_dim
        self.num_observations = self.config.data.num_observations

        self.per_replica_inf_batch_size = self.config.inference.per_replica_batch_size

        # Reference cloud (#282): a seeded uniform reservoir over the pass-1 REJECTS across
        # the whole run — MC-scored once at finalize so the candidate uncertainty plot
        # compares candidates against the survey, not against other candidates. Selection
        # keys are derived per cadence at offer time (#401), so no reservoir-level rng.
        self._reference_reservoir = (
            ReferenceCloudReservoir.load(self.config)
            if reference_reservoir is None
            else reference_reservoir
        )

        # Lazily-built tf.function for the distributed encode step, cached so repeated
        # run_inference calls (one per cadence in the streaming loop) reuse one trace
        # instead of accumulating a new concrete function per cadence
        self._encode_step = None

    # NOTE: HuggingFace Hub model loading is handled upstream: when no local artifact paths
    # are given, hf_hub.resolve_inference_artifacts() (called from main()) downloads the
    # revision-pinned artifacts and routes their cache paths into config.inference, so the
    # paths received here are always local files
    def init_models(self, encoder_path: str, rf_path: str):
        """Load the VAE encoder (inside strategy.scope) and the Random Forest classifier from disk."""
        if not os.path.exists(encoder_path):
            raise FileNotFoundError(f"Encoder not found at {encoder_path}")
        if not os.path.exists(rf_path):
            raise FileNotFoundError(f"Random Forest not found at {rf_path}")

        try:
            # Load encoder within strategy scope
            # NOTE: per-layer dtype policies are baked into the saved .keras file, so an
            # encoder trained with beta_vae.mixed_precision infers in bf16 automatically
            # (z_mean/z_log_var/Sampling stay fp32 islands) — no global policy call here.
            logger.info(f"Loading encoder from {encoder_path} within strategy scope")
            with self.strategy.scope():
                self.encoder = tf.keras.models.load_model(encoder_path)
                # Encode-only view (#301): inference consumes z_mean/z_log_var and
                # discards the sampled z, but the Sampling layer's tf.random draw is a
                # STATEFUL op that graph pruning must retain — it executed per step per
                # replica for nothing. Slicing the functional model's first two outputs
                # excludes the sampling branch from the traced graph entirely; z_mean /
                # z_log_var tensors are the same graph nodes, so outputs are unchanged.
                self._encode_model = _derive_encode_model(self.encoder)
            logger.info("Encoder loaded successfully")
        except Exception as e:
            logger.error(f"Error loading encoder: {e}")
            raise  # Re-raise to propagate error

        try:
            # Load Random Forest
            logger.info(f"Loading Random Forest from {rf_path}")
            self.rf_model = RandomForestModel()
            self.rf_model.load(rf_path)
            logger.info("Random Forest loaded successfully")

        except Exception as e:
            logger.error(f"Error loading Random Forest: {e}")
            raise  # Re-raise to propagate error

        self._check_rf_feature_layout()

        self.calibrator = load_probability_calibrator(rf_path, self.config)
        logger.info(
            f"Inference feature layout: latent_variant='{self.config.rf.latent_variant}', "
            f"active_dims={self.config.rf.active_dims}"
        )

    def _check_rf_feature_layout(self) -> None:
        """#282/#318 hardening: fail loud when the loaded forest disagrees with the latent
        representation the config declares, via three checks of increasing specificity. Each
        no-ops when the signal it needs is absent, so together they get progressively stricter as
        the forest carries more self-description — never false-tripping on an older artifact.

        1. Feature COUNT — ``variant_feature_count(config.rf.latent_variant, …)`` vs the forest's
           ``n_features_in_``. Catches DIFFERENT-width mismatches (e.g. a z_mean=48 config against
           a z_mean_logvar=96 forest) at model-load time: a clearer, earlier failure than sklearn's
           own predict-time count check, and the only signal available for a forest that does not
           self-describe its variant. No-ops on a forest without ``n_features_in_``.

        2. Variant IDENTITY — the forest's ``aetherscan_latent_variant_`` stamp (written at train
           time, #318) vs ``config.rf.latent_variant``. This is the check the count test CANNOT
           make: several variants are the SAME width (z / z_mean / z_aug are all
           num_observations*latent_dim), so a config↔weights mix among them passes both the count
           check above AND sklearn's predict-time check, and inference would silently score the
           wrong representation. No-ops on a forest with no ``aetherscan_latent_variant_`` stamp
           (including the released v1.0.0 weights) — exactly as (1) no-ops without ``n_features_in_``.

        3. Active-dims IDENTITY — the forest's ``aetherscan_active_dims_`` stamp vs
           ``config.rf.active_dims``, checked ONLY for ``z_mean_logvar_active`` (the one variant
           whose feature COLUMNS are selected by active-dim index). Two equal-LENGTH active-dim
           sets (e.g. ``[0,1,2]`` vs ``[5,6,7]``) pass checks (1) and (2) yet score different
           log_var columns; this closes that residual hole. No-ops on any other variant and on a
           forest with no ``aetherscan_active_dims_`` stamp.

        The sanctioned HF path always ships the winner RF with its own config, so none of these
        fire there; they guard --config-path/--rf-path pairings from different runs, or a
        hand-edited config.
        """
        expected_features = variant_feature_count(
            self.config.rf.latent_variant,
            self.config.data.num_observations,
            self.config.beta_vae.latent_dim,
            self.config.rf.active_dims,
        )
        actual_features = getattr(self.rf_model.model, "n_features_in_", None)
        if actual_features is not None and actual_features != expected_features:
            raise ValueError(
                f"RF feature-count mismatch: the loaded forest expects {actual_features} "
                f"features, but the config declares latent_variant="
                f"'{self.config.rf.latent_variant}' (active_dims={self.config.rf.active_dims}) "
                f"→ {expected_features} features. The config and RF weights are from different "
                "runs, or the config was hand-edited — refusing to score the wrong "
                "latent representation."
            )

        declared_variant = self.config.rf.latent_variant
        recorded_variant = getattr(self.rf_model.model, "aetherscan_latent_variant_", None)
        if recorded_variant is not None and recorded_variant != declared_variant:
            raise ValueError(
                f"RF latent-variant mismatch: the loaded forest was trained on latent_variant="
                f"'{recorded_variant}', but the config declares '{declared_variant}'. These "
                "variants can share the same feature width (z / z_mean / z_aug are all "
                "num_observations*latent_dim), so the feature-count check above cannot catch this "
                "— refusing to score the wrong latent representation. The config and RF weights "
                "are from different runs, or the config was hand-edited."
            )

        # z_mean_logvar_active selects its log_var COLUMNS by active-dim index via
        # _active_logvar_columns, which SORTS — so the columns are a function of the active-dim SET,
        # not its order. Two equal-length sets share a feature count and pass checks 1-2 yet score
        # different columns; compare as sets (sorted) so a reordered-but-equivalent config doesn't
        # false-trip.
        recorded_active_dims = getattr(self.rf_model.model, "aetherscan_active_dims_", None)
        if (
            recorded_active_dims is not None
            and declared_variant == "z_mean_logvar_active"
            and sorted(recorded_active_dims) != sorted(self.config.rf.active_dims or [])
        ):
            raise ValueError(
                f"RF active-dims mismatch for latent_variant='z_mean_logvar_active': the loaded "
                f"forest was trained on active_dims={list(recorded_active_dims)}, but the config "
                f"declares {list(self.config.rf.active_dims or [])}. This variant selects log_var columns "
                "by active-dim index, so two equal-length sets pass the feature-count check yet "
                "score different columns — refusing to score the wrong latent representation."
            )

    def discard_open_cadence(self) -> None:
        """Discard the partial reference-cloud contribution of an unfinished cadence."""
        self._reference_reservoir.discard_open_cadence()

    def complete_split_cadence(
        self, cadence_key: int, *, stage_totals: dict[str, float] | None = None
    ) -> None:
        """Record coverage and save the reference cloud after scoring all parts."""
        reservoir = self._reference_reservoir
        if self.config.inference.mc_draws and reservoir.capacity > 0:
            with _inference_stage("reference_cloud_snapshot", stage_totals):
                rows = np.empty((0, 0), dtype=np.float32)
                took = reservoir.offer(
                    np.empty(0, dtype=np.uint64),
                    rows,
                    rows,
                    np.empty(0, dtype=np.float32),
                    np.empty((0, 2), dtype=np.uint64),
                    cadence_key=cadence_key,
                    completes_cadence=True,
                )
                if took:
                    reservoir.save()

    def run_inference(
        self,
        data: np.ndarray,
        npy_path: str,
        target: str | None = None,
        session: str | None = None,
        cadence_id: str | int | None = None,
        band: str | None = None,
        frequency_mhz: float | None = None,
        stamp_frequencies_mhz: list[float] | None = None,
        timestamp_observed: float | None = None,
        h5_path: str | None = None,
        *,
        cadence_key: int | None = None,
        coverage_key: int | None = None,
        completes_cadence: bool = True,
        stamp_starts: list[int] | np.ndarray | None = None,
        snippet_indices: np.ndarray | None = None,
        n_file_rows: int | None = None,
        write_buffer: list[tuple[str, tuple]] | None = None,
        quiet: bool = False,
        stage_totals: dict[str, float] | None = None,
    ) -> dict:
        """
        Run inference on preprocessed cadence snippets (shape (n, 6, 16, 512)) sourced from
        npy_path, and return {n_cadence_snippets, n_processed, n_candidates, proba_true,
        predictions, snippet_indices, latents}. proba_true is the per-snippet P(true) vector,
        predictions the thresholded 0/1 array, and latents the per-observation array of shape
        (n * num_observations, latent_dim) — callers use them for the per-cadence manifest
        summary and the visualization suite, then drop them (they are per-cadence transients,
        never accumulated catalog-wide).

        Encodes each snippet through the VAE encoder under the distribution strategy, then runs
        the Random Forest classifier on the latents and writes positive predictions to the
        database or stages them in write_buffer for the cadence transaction (along with the
        latent vector and observational provenance: target, session,
        cadence_id, band, frequency, timestamp_observed, h5_path — typically derived by
        preprocessing.derive_cadence_provenance from the cadence's metadata JSON).
        snippet_indices maps scoring positions to original .npy rows, and n_file_rows is the
        full stamp file's row count. Both default to the identity mapping for unfiltered data.
        stamp_frequencies_mhz, when given, is indexed by original row and takes precedence
        over the scalar frequency_mhz. stamp_starts is also indexed by original row.
        Without cadence_key, real files use the basename-and-size key and in-memory inputs
        use a key derived from the path string. coverage_key defaults to cadence_key.
        For a cadence scored in parts, set completes_cadence=False until the final call,
        or score every part with False and call complete_split_cadence afterwards. Completion
        records coverage and saves the snapshot. If scoring fails before completion, call
        discard_open_cadence to restore the reservoir before replaying or scoring another cadence.
        Set quiet=True to log per-call progress at DEBUG. Pass stage_totals to accumulate
        stage durations across calls for one cadence.

        Safe to call repeatedly on one pipeline instance (the per-cadence streaming loop does):
        models stay loaded, and per-call dataset state is released in the finally block. The
        session is cleared by main._run_streaming_csv_inference or
        main._run_legacy_test_files_inference when the pass ends.
        """
        # Sanity check
        if not self.encoder or not self.rf_model:
            raise RuntimeError("Encoder and/or Random Forest not initialized")

        try:
            n_samples = data.shape[0]
            # Sanity check: verify there's at least one sample to run inference on
            if n_samples == 0:
                raise PermanentCadenceInferenceError(
                    f"Not enough samples (0) to run inference for {npy_path}"
                )
            log = logger.debug if quiet else logger.info
            log(f"Running inference on {n_samples} cadence snippets from {npy_path}")

            if snippet_indices is None:
                snippet_indices = np.arange(n_samples)
            if snippet_indices.shape != (n_samples,):
                raise PermanentCadenceInferenceError(
                    f"Expected one original stamp index per loaded snippet in {npy_path}"
                )
            if n_file_rows is None:
                n_file_rows = n_samples
            if snippet_indices.min() < 0 or snippet_indices.max() >= n_file_rows:
                raise PermanentCadenceInferenceError(
                    f"Original stamp indices must be in [0, {n_file_rows}) for {npy_path}"
                )
            if np.unique(snippet_indices).size != n_samples:
                raise PermanentCadenceInferenceError(
                    f"Duplicate original stamp indices for {npy_path}"
                )
            validate_stamp_frequency_count(stamp_frequencies_mhz, n_file_rows, npy_path)

            if cadence_key is None:
                cadence_key = legacy_file_content_key(npy_path)
            stamp_keys = snippet_indices
            if stamp_starts is not None:
                try:
                    starts = np.asarray(stamp_starts)
                except ValueError as e:
                    raise PermanentCadenceInferenceError(
                        f"Invalid stamp_starts in {npy_path}"
                    ) from e
                if starts.shape != (n_file_rows,):
                    raise PermanentCadenceInferenceError(
                        f"stamp_starts must have one entry per original row in {npy_path} "
                        f"({n_file_rows} rows, got shape {starts.shape})"
                    )
                if not np.issubdtype(starts.dtype, np.integer) or np.any(starts < 0):
                    raise PermanentCadenceInferenceError(
                        f"stamp_starts must be nonnegative fine-channel indices in {npy_path}"
                    )
                stamp_keys = starts[snippet_indices]
            identities = np.empty((n_samples, 2), dtype=np.uint64)
            identities[:, 0] = cadence_key
            identities[:, 1] = stamp_keys
            root_seed = self.config.reproducibility.seed
            seed_tensorflow(root_seed, False, 1, cadence_key)

            # Encode directly from numpy slices (#298 I2+I4): no per-cadence tf.data
            # dataset build / distribute / iter() churn, no full-array pad copy — see
            # _distributed_encode for the fixed batch geometry and padding semantics.
            # Only the real snippets' latent rows come back (padding never leaves encode).
            with _inference_stage("encode", stage_totals):
                z_mean, z_log_var = self._distributed_encode(data, quiet=quiet)

            # NOTE: no gc.collect() here — `data` is still referenced by the caller
            # (main._infer_cadence holds cadence_data until after run_inference returns),
            # so a full collection frees nothing material and each one costs ~0.3 s with
            # TF's object graph loaded while holding the GIL against the prefetch thread
            # (#298 I7). The finally-block collect below is the one per-call collection
            # point.
            del data

            log(f"Running Random Forest classification ({self.config.inference.decision_score})")
            with _inference_stage("rf", stage_totals):
                mean_flat = prepare_latent_features(z_mean, self.num_observations, dtype=np.float32)
                logvar_flat = prepare_latent_features(
                    z_log_var, self.num_observations, dtype=np.float32
                )
                scores = score_stamps(
                    self.config, self.rf_model, self.calibrator, mean_flat, logvar_flat, identities
                )
                predictions = scores.candidates.astype(int)

            reservoir = self._reference_reservoir
            if self.config.inference.mc_draws and reservoir.capacity > 0:
                rejects = ~scores.screened
                reject_ids = identities[rejects]
                # The reservoir update and the snapshot write are one leaf of the cadence's span.
                with _inference_stage("reference_cloud_snapshot", stage_totals):
                    took = reservoir.offer(
                        reference_cloud_priorities(root_seed, cadence_key, reject_ids[:, 1]),
                        mean_flat[rejects],
                        logvar_flat[rejects],
                        scores.screening[rejects],
                        reject_ids,
                        cadence_key=cadence_key if coverage_key is None else coverage_key,
                        completes_cadence=completes_cadence,
                    )
                    if took and completes_cadence:
                        # Publish coverage before the database writer can complete the
                        # cadence. A cadence that was already covered writes nothing.
                        reservoir.save()

            # Write results to database
            with _inference_stage("db_write", stage_totals):
                n_candidates = self._write_inference_results(
                    npy_path=npy_path,
                    snippet_indices=snippet_indices,
                    predictions=predictions,
                    confidence_scores=scores.decision,
                    latents=z_mean,
                    screening_probas=scores.screening,
                    mc_mean=scores.mc_mean,
                    mc_std=scores.mc_std,
                    target=target,
                    session=session,
                    cadence_id=cadence_id,
                    band=band,
                    frequency_mhz=frequency_mhz,
                    stamp_frequencies_mhz=stamp_frequencies_mhz,
                    timestamp_observed=timestamp_observed,
                    h5_path=h5_path,
                    write_buffer=write_buffer,
                    quiet=quiet,
                )

        except Exception as e:
            logger.error(f"Error in run_inference(): {e}")
            raise  # Re-raise to propagate error

        finally:
            # One full collection per call (#298 I7 kept exactly this one) — clears any
            # cyclic debris from the encode/cascade path. tf.keras.backend.clear_session()
            # is intentionally NOT called here: the streaming loop reuses this pipeline's
            # loaded models across cadences; the caller clears the session once when the
            # whole run is done.
            gc.collect()

        return {
            "n_cadence_snippets": n_samples,
            "n_processed": n_samples,
            "n_candidates": n_candidates,
            "proba_true": scores.decision,
            "predictions": predictions,
            "snippet_indices": snippet_indices,
            "latents": z_mean,
            "screening_probas": scores.screening,
            "mc_mean": scores.mc_mean,
            "mc_std": scores.mc_std,
        }

    def _distributed_encode(
        self, data: np.ndarray, *, quiet: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Encode `data` (n_samples, num_obs, time_bins, width) into pre-allocated
        (n_samples * num_observations, latent_dim) arrays of z_mean and z_log_var — the
        DETERMINISTIC posterior parameters (#282: pass 1 scores on z_mean-based features;
        pass-2 MC draws are reparameterized in numpy from these, seeded per cadence, so no
        stochastic z ever crosses the GPU boundary).

        Feeds the replicas directly from numpy slices via
        experimental_distribute_values_from_function (#298 I2 option (b)): no tf.data
        dataset, no per-cadence distribute/iter() rebuild (measured ~9.1 s per iter() on a
        5-GPU distributed dataset), no per-element generator crossings, and no full-array
        pad copy. Every step uses the same per-replica shape, including the partial tail:
        changing the shape can change cuDNN's arithmetic for an otherwise identical stamp.
        Tail padding cycles through the cadence start. Each replica gathers its own rows,
        and the encoder returns only real rows. Per-replica results are gathered via
        experimental_local_results and np.concatenate for the small latent payload.
        """
        n_samples = len(data)
        num_replicas = self.num_replicas
        per_replica = self.per_replica_inf_batch_size
        global_rows = num_replicas * per_replica

        # Pre-allocate output arrays
        # Use np.empty() instead of np.zeros() so problematic latent values don't fail silently
        z_mean_out = np.empty((n_samples * self.num_observations, self.latent_dim), np.float32)
        z_log_var_out = np.empty_like(z_mean_out)

        if self._encode_step is None:
            # Cache dimensions for tf.function
            time_bins = self.config.data.time_bins
            width_bin = self.config.data.width_bin // self.config.data.downsample_factor
            # The encode-only submodel when init_models derived one (#301: skips the
            # discarded sampling draw); a bare stub/full encoder still works — the first
            # two outputs are z_mean/z_log_var either way
            encode_model = getattr(self, "_encode_model", None) or self.encoder

            @tf.function
            def encode_step(batch_data):
                def encode_fn(data):
                    """Per-replica encoding step"""
                    # Reshape for encoder: (batch, 6, 16, 512) -> (batch * 6, 16, 512, 1)
                    reshaped = tf.reshape(data, [-1, time_bins, width_bin, 1])
                    outputs = encode_model(reshaped, training=False)
                    return outputs[0], outputs[1]  # z_mean, z_log_var

                # Run encoding on all replicas
                return self.strategy.run(encode_fn, args=(batch_data,))

            self._encode_step = encode_step

        encode_step = self._encode_step

        def _harvest(entry) -> None:
            # Extract results from each replica and concatenate (cheaper than an NCCL
            # gather for the small latent payload). The .numpy() calls block until the
            # step's kernels finish — which, in the pipelined loop below, overlaps the
            # NEXT step's device work instead of serializing against it.
            per_replica_mean, per_replica_log_var, out_rows, write_idx = entry
            batch_mean = np.concatenate(
                [r.numpy() for r in self.strategy.experimental_local_results(per_replica_mean)],
                axis=0,
            )
            batch_log_var = np.concatenate(
                [r.numpy() for r in self.strategy.experimental_local_results(per_replica_log_var)],
                axis=0,
            )
            # Only the real rows land in the outputs (obs-major: out_rows snippet rows)
            z_mean_out[write_idx : write_idx + out_rows] = batch_mean[:out_rows]
            z_log_var_out[write_idx : write_idx + out_rows] = batch_log_var[:out_rows]

        # One-step-deep software pipeline (#301): dispatch step k+1 (h2d + kernels are
        # enqueued asynchronously by eager TF) BEFORE harvesting step k, so the host-side
        # d2h + numpy writes of step k run while step k+1 computes on the GPUs. The old
        # loop harvested immediately, fully serializing convert -> compute -> sync per
        # step (~2% of benched encode throughput). Numerics are untouched: same tensors,
        # same step geometry, same write order — only the harvest timing moves.
        pending = None
        n_steps = 0
        out_idx = 0
        start = 0
        while start < n_samples:
            remaining = n_samples - start
            real_rows = min(remaining, global_rows)
            if real_rows == global_rows:
                step_data = data[start : start + global_rows]
                row_indices = None
            else:
                # Build the padded row order once. Each replica gathers only its own batch.
                step_data = data
                row_indices = np.concatenate(
                    [np.arange(start, n_samples), np.arange(global_rows - real_rows) % n_samples]
                )

            def value_fn(ctx, step_data=step_data, row_indices=row_indices):
                replica = ctx.replica_id_in_sync_group
                rows = slice(replica * per_replica, (replica + 1) * per_replica)
                return tf.convert_to_tensor(
                    step_data[rows] if row_indices is None else step_data[row_indices[rows]]
                )

            per_replica_batch = self.strategy.experimental_distribute_values_from_function(value_fn)
            per_replica_mean, per_replica_log_var = encode_step(per_replica_batch)

            if pending is not None:
                _harvest(pending)

            out_rows = real_rows * self.num_observations
            pending = (per_replica_mean, per_replica_log_var, out_rows, out_idx)

            out_idx += out_rows
            start += real_rows
            n_steps += 1
            if n_steps % 10 == 0 or start >= n_samples:
                log = logger.debug if quiet else logger.info
                log(f"Encoded {start}/{n_samples} snippets ({n_steps} steps)")

            # Refcount-managed numpy arrays and eager tensors: freed on del/rebind. The
            # full gc.collect() that used to run here EVERY STEP (~0.3 s each with TF
            # loaded, GIL held) reclaimed nothing cyclic (#298 I7). At most one extra
            # step of outputs stays live (the pipeline depth).
            del per_replica_mean, per_replica_log_var

        if pending is not None:
            _harvest(pending)

        return z_mean_out, z_log_var_out

    def _write_inference_results(
        self,
        npy_path: str,
        predictions: np.ndarray,
        confidence_scores: np.ndarray,
        latents: np.ndarray,
        screening_probas: np.ndarray | None = None,
        mc_mean: np.ndarray | None = None,
        mc_std: np.ndarray | None = None,
        target: str | None = None,
        session: str | None = None,
        cadence_id: str | int | None = None,
        band: str | None = None,
        frequency_mhz: float | None = None,
        stamp_frequencies_mhz: list[float] | None = None,
        timestamp_observed: float | None = None,
        h5_path: str | None = None,
        *,
        snippet_indices: np.ndarray,
        write_buffer: list[tuple[str, tuple]] | None = None,
        quiet: bool = False,
    ) -> int:
        """Write inference results to database.

        Predictions, confidences and latents keep scoring order. snippet_indices maps that order
        to row indices in npy_path and stamp_frequencies_mhz. If per-stamp frequencies are absent,
        frequency_mhz is used instead. Latent rows are per observation, so snippet idx spans
        latents[idx * num_observations : (idx + 1) * num_observations], flattened to one
        (num_observations * latent_dim,) provenance vector.
        """
        if self.db is None:
            raise RuntimeError("No database instance detected - cannot store inference results")

        tag = self.config.checkpoint.save_tag

        def _optional_float(values, index):
            if values is None:
                return None
            value = float(values[index])
            return None if np.isnan(value) else value

        # NOTE: should we just store everything? benchmark storage requirements
        # Only store candidates above threshold (to reduce db size). Iterate the positives
        # directly (rider on #298 I8) — identical rows in identical order, without a Python
        # loop over every negative snippet of a 1e4-1e5-stamp cadence.
        positive_indices = np.nonzero(np.asarray(predictions) == 1)[0]
        n_candidates = len(positive_indices)
        for raw_idx in positive_indices:
            idx = int(raw_idx)
            snippet_index = int(snippet_indices[idx])
            confidence = float(confidence_scores[idx])
            prediction = int(predictions[idx])

            snippet_frequency_mhz = frequency_mhz
            if stamp_frequencies_mhz is not None:
                snippet_frequency_mhz = float(stamp_frequencies_mhz[snippet_index])

            # One latent row per observation -> flatten the snippet's num_observations
            # rows into a single (num_observations * latent_dim,) vector
            latent_rows = latents[idx * self.num_observations : (idx + 1) * self.num_observations]

            self.db.write_inference_result(
                npy_path=npy_path,
                snippet_index=snippet_index,
                prediction=prediction,
                confidence=confidence,
                latent_vector=latent_rows.reshape(-1),
                target=target,
                session=session,
                cadence_id=cadence_id,
                band=band,
                frequency_mhz=snippet_frequency_mhz,
                timestamp_observed=timestamp_observed,
                h5_path=h5_path,
                tag=tag,
                screening_proba=_optional_float(screening_probas, idx),
                mc_mean=_optional_float(mc_mean, idx),
                mc_std=_optional_float(mc_std, idx),
                write_buffer=write_buffer,
            )

        log = logger.debug if quiet else logger.info
        if write_buffer is None:
            log(f"Wrote {n_candidates} candidates to database")
        else:
            log(f"Prepared {n_candidates} candidate rows for database commit")
        return n_candidates

    def finalize_reference_cloud(self) -> str | None:
        """
        MC-score the reject reservoir and persist the reference cloud (#282): the
        (screening_proba, mc_mean, mc_std) triples for a seeded uniform subsample of the
        survey's pass-1 rejects, written to
        {output_path}/inference_reference_cloud_{tag}.npz together with the subsample
        size, total rejects seen, root seed, and draw count — so the candidate uncertainty
        plot can be regenerated later without re-running inference. Call once, after the
        last run_inference of the run. Returns the npz path (None when the cloud is
        disabled or no rejects were seen).
        """
        mc_draws = self.config.inference.mc_draws
        if not mc_draws:
            return None
        mean_flat, logvar_flat, screening, identities = self._reference_reservoir.arrays()
        if len(screening) == 0:
            logger.info("Reference cloud: no pass-1 rejects collected — nothing to persist")
            return None

        logger.info(
            f"MC-scoring the reference cloud: {len(screening)} reject rows "
            f"(uniform reservoir over {self._reference_reservoir.seen} rejects) x "
            f"{mc_draws} draws"
        )
        variant = self.config.rf.latent_variant
        active_dims = self.config.rf.active_dims
        draw_scores = _batched_mc_scores(
            self.rf_model,
            self.calibrator,
            variant,
            mean_flat,
            logvar_flat,
            self.num_observations,
            self.latent_dim,
            active_dims,
            mc_draws,
            self.config.reproducibility.seed,
            identities,
        )

        cloud_path = reference_cloud_path(self.config)
        os.makedirs(os.path.dirname(cloud_path), exist_ok=True)
        np.savez_compressed(
            cloud_path,
            screening_proba=screening,
            mc_mean=draw_scores.mean(axis=1).astype(np.float32),
            mc_std=draw_scores.std(axis=1).astype(np.float32),
            # Reservoir latents (#397): the reject rows' flattened z_mean features, making
            # the cloud a survey-representative latent sample for candidate OOD triage
            # (candidate_triage.survey_ood_scores). ~2 MB at the 10k default capacity.
            latent_mean=mean_flat.astype(np.float32),
            subsample_size=np.int64(len(screening)),
            rejects_seen=np.int64(self._reference_reservoir.seen),
            mc_draws=np.int64(mc_draws),
            root_seed=np.int64(
                -1 if self.config.reproducibility.seed is None else self.config.reproducibility.seed
            ),
            # Historical field name. Counts covered cadences, including those with zero screen
            # rejects. OOD consumers compare it with the inferred-cadence count to flag gaps.
            n_contributing_cadences=np.int64(self._reference_reservoir.cadences_offered),
            seed_scheme_version=np.int64(INFERENCE_SEED_VERSION),
            reservoir_key_stream=np.array([STREAM_REFERENCE_CLOUD], dtype=np.int64),
            mc_stream_key=np.array([STREAM_INFERENCE_MC], dtype=np.int64),
            cadence_keys=identities[:, 0],
            stamp_keys=identities[:, 1],
        )
        logger.info(f"Reference cloud persisted to {cloud_path}")
        return cloud_path

    # NOTE: candidate plotting lives in aetherscan.inference_viz (plot_candidate /
    # plot_candidate_gallery), rendered at end of run from the inference_results rows +
    # stamp .npy files so it also covers cadences skipped by the stage-aware resume.
