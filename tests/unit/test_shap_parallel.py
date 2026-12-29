"""
Unit tests for aetherscan.shap_parallel (TF-free): the positive-class shape normalization and the
process-pool wrapper, whose output must be byte-identical to the single-threaded computation.
"""

from __future__ import annotations

import logging
from concurrent.futures import CancelledError, Future
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager, nullcontext
from functools import partial
from time import monotonic
from unittest.mock import patch

import joblib
import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier

from aetherscan import shap_parallel
from aetherscan.shap_parallel import parallel_shap, select_positive_class_shap, shap_pool


class TestSelectPositiveClassShap:
    N, F = 5, 8

    def test_list_of_class_arrays_selects_positive(self):
        neg = np.zeros((self.N, self.F))
        pos = np.ones((self.N, self.F))
        result = select_positive_class_shap([neg, pos])
        np.testing.assert_array_equal(result, pos)

    def test_trailing_class_axis_values(self):
        values = np.stack(
            [np.zeros((self.N, self.F)), np.ones((self.N, self.F))], axis=-1
        )  # (N,F,2)
        result = select_positive_class_shap(values)
        assert result.shape == (self.N, self.F)
        assert np.all(result == 1.0)

    def test_trailing_class_axis_interactions(self):
        values = np.stack(
            [np.zeros((self.N, self.F, self.F)), np.ones((self.N, self.F, self.F))], axis=-1
        )  # (N, F, F, 2)
        result = select_positive_class_shap(values)
        assert result.shape == (self.N, self.F, self.F)
        assert np.all(result == 1.0)

    def test_single_output_passthrough(self):
        values = np.arange(self.N * self.F, dtype=float).reshape(self.N, self.F)
        np.testing.assert_array_equal(select_positive_class_shap(values), values)

    def test_log_loss_list_selects_first(self):
        first = np.ones((self.N, self.F))
        result = select_positive_class_shap([first, np.zeros((self.N, self.F))], log_loss=True)
        np.testing.assert_array_equal(result, first)

    def test_log_loss_trailing_class_axis(self):
        values = np.stack([np.zeros((self.N, self.F)), np.ones((self.N, self.F))], axis=-1)
        result = select_positive_class_shap(values, log_loss=True)
        assert result.shape == (self.N, self.F)
        assert np.all(result == 1.0)

    def test_log_loss_passthrough(self):
        values = np.arange(self.N * self.F, dtype=float).reshape(self.N, self.F)
        np.testing.assert_array_equal(select_positive_class_shap(values, log_loss=True), values)


@pytest.fixture(scope="module")
def small_rf(tmp_path_factory):
    """A tiny persisted binary RF + a held-out set to explain + a background set."""
    rng = np.random.default_rng(0)
    n_features = 6
    train_x = rng.standard_normal((128, n_features))
    train_y = (train_x[:, 0] + 0.3 * rng.standard_normal(128) > 0).astype(int)
    rf = RandomForestClassifier(n_estimators=8, max_depth=4, random_state=0, n_jobs=1)
    rf.fit(train_x, train_y)
    rf_path = tmp_path_factory.mktemp("shap_parallel") / "rf.joblib"
    joblib.dump(rf, rf_path)
    val_x = rng.standard_normal((24, n_features))
    val_y = (val_x[:, 0] > 0).astype(int)
    background = rng.standard_normal((16, n_features))
    return str(rf_path), val_x, val_y, background


def _serial_shap(rf_path, x, kind, *, background=None, y=None):
    shap_parallel._worker_init(rf_path, background)
    return shap_parallel._worker((kind, x, y))


@pytest.mark.parametrize("kind", ["summary", "interaction", "logloss"])
def test_parallel_matches_single_process(small_rf, kind):
    """The pooled result must equal the single-process result for every pass, in sample order.
    The held-out input spans several chunks for each pass, pinning chunked values against
    the serial computation."""
    pytest.importorskip("shap")  # the compute path needs shap in the workers
    rf_path, val_x, val_y, background = small_rf
    extra = {"background": background, "y": val_y} if kind == "logloss" else {}
    serial = _serial_shap(rf_path, val_x, kind, **extra)
    in_process = parallel_shap(rf_path, val_x, kind, 1, **extra)
    pooled = parallel_shap(rf_path, val_x, kind, 4, **extra)
    assert serial.shape == in_process.shape == pooled.shape
    assert in_process.tobytes() == serial.tobytes()
    assert serial.shape[0] == len(val_x)  # sample axis preserved
    # TreeSHAP is per-sample deterministic, so chunking yields a bitwise-identical result.
    assert pooled.tobytes() == serial.tobytes()


def test_shared_pool_all_passes_match_single_process(small_rf):
    """One shap_pool serving all three passes must reproduce each dedicated single-process
    result bitwise — the shared pool and per-worker explainer cache cannot leak state between
    pass kinds (a broken cache key would hand the log-loss pass the plain explainer, or vice
    versa)."""
    pytest.importorskip("shap")  # the compute path needs shap in the workers
    rf_path, val_x, val_y, background = small_rf
    serial = {
        "summary": _serial_shap(rf_path, val_x, "summary"),
        "interaction": _serial_shap(rf_path, val_x, "interaction"),
        "logloss": _serial_shap(rf_path, val_x, "logloss", background=background, y=val_y),
    }
    with (
        patch.object(
            shap_parallel,
            "plot_worker_pool",
            wraps=shap_parallel.plot_worker_pool,
        ) as worker_pool,
        shap_pool(rf_path, 4, background=background) as run_pass,
    ):
        positions, first_wave, _ = run_pass("interaction", val_x, deadline=monotonic() - 10)
        np.testing.assert_array_equal(positions, np.arange(4))
        assert first_wave.tobytes() == serial["interaction"][:4].tobytes()
        pooled = {}
        # Reverse the rows to also check that a changed submission order preserves each value.
        for kind in serial:
            y = val_y[::-1] if kind == "logloss" else None
            positions, values, _ = run_pass(kind, val_x[::-1], y=y)
            np.testing.assert_array_equal(positions, np.arange(len(val_x)))
            pooled[kind] = values[::-1]
        # Stop after the warmed pool submits one chunk beyond the first wave.
        # The number of chunks submitted is independent of worker speed.
        now = 0.0
        real_run_chunks = shap_parallel._run_chunks

        def submit_then_advance(real_submit, *args, **kwargs):
            submitted = 0

            def submit(task):
                nonlocal now, submitted
                future = real_submit(task)
                submitted += 1
                if submitted == 5:
                    # Ensure at least one real task ran before closing submissions.
                    future.result()
                    now = 2.0
                return future

            return real_run_chunks(submit, *args, **kwargs, clock=lambda: now)

        with patch.object(shap_parallel, "_run_chunks", submit_then_advance):
            cut_positions, cut_values, _ = run_pass("interaction", val_x, deadline=1.0)
        np.testing.assert_array_equal(cut_positions, np.arange(5))
        assert cut_values.tobytes() == serial["interaction"][:5].tobytes()
        # The raw explainer cache must survive the log-loss explainer being built alongside it.
        _, summary_again, _ = run_pass("summary", val_x[:13])
    worker_pool.assert_called_once()
    for kind, expected in serial.items():
        assert pooled[kind].tobytes() == expected.tobytes()
    assert summary_again.tobytes() == serial["summary"][:13].tobytes()
    # The two explainer families genuinely disagree at this scale, so the equalities above
    # really do discriminate cross-contamination.
    assert not np.array_equal(pooled["summary"], pooled["logloss"])


def test_in_process_sessions_do_not_reuse_stale_explainers(small_rf, tmp_path):
    """n_workers==1 sessions share this module's globals across calls; a second session against
    a different RF must rebuild its explainer (not replay the first RF's values)."""
    pytest.importorskip("shap")
    rf_path, val_x, _, _ = small_rf
    rng = np.random.default_rng(7)
    other_x = rng.standard_normal((128, val_x.shape[1]))
    other_y = (other_x[:, 1] > 0).astype(int)  # keyed on a different feature than small_rf
    other = RandomForestClassifier(n_estimators=8, max_depth=4, random_state=7, n_jobs=1)
    other.fit(other_x, other_y)
    other_path = tmp_path / "other_rf.joblib"
    joblib.dump(other, other_path)

    first = parallel_shap(rf_path, val_x, "summary", 1)
    second = parallel_shap(str(other_path), val_x, "summary", 1)
    assert not np.array_equal(first, second)


def test_more_workers_than_samples_is_safe(small_rf):
    """n_workers is clamped to the sample count; a 2-row input with 4 workers still works."""
    pytest.importorskip("shap")  # the compute path needs shap in the workers
    rf_path, val_x, _, _ = small_rf
    out = parallel_shap(rf_path, val_x[:2], "summary", 4)
    assert out.shape[0] == 2


def test_unknown_kind_raises(small_rf):
    rf_path, val_x, _, _ = small_rf
    with pytest.raises(ValueError):
        parallel_shap(rf_path, val_x, "bogus", 2)


class _FakeShapExecutor:
    def __init__(self):
        self.submitted = []

    def submit(self, worker, task):
        future = Future()
        self.submitted.append((future, worker, task))
        return future

    def finish(self, index):
        future, worker, task = self.submitted[index]
        future.set_result(worker(task))
        return future


@pytest.mark.parametrize("chunk_size", [1, 3, 8])
def test_scheduler_preserves_serial_bytes(monkeypatch, caplog, chunk_size):
    caplog.set_level(logging.INFO, logger="aetherscan.shap_parallel")
    x = np.arange(19, dtype=np.float32).reshape(-1, 1)
    pool = _FakeShapExecutor()
    monkeypatch.setattr(shap_parallel, "_worker", lambda task: task[1] * 2)

    def complete_last(pending, *, timeout, return_when):
        for index in reversed(range(len(pool.submitted))):
            if pool.submitted[index][0] in pending:
                return {pool.finish(index)}, set(pending)

    monkeypatch.setattr(shap_parallel, "wait", complete_last)
    chunks = [slice(i, i + chunk_size) for i in range(0, len(x), chunk_size)]
    positions, values, seconds = shap_parallel._run_chunks(
        partial(pool.submit, shap_parallel._worker),
        "summary",
        x,
        None,
        chunks,
        n_workers=2,
        clock=lambda: 0.0,
    )
    np.testing.assert_array_equal(positions, np.arange(len(x)))
    assert values.tobytes() == (x * 2).tobytes()
    assert seconds == 0.0
    assert [r.levelname for r in caplog.records if "held" in r.message] == ["INFO"]


@pytest.mark.parametrize(
    ("n_chunks", "held", "level", "suffix"),
    [(4, 16, logging.WARNING, ", time limit"), (1, 8, logging.INFO, "")],
)
def test_scheduler_past_deadline_keeps_first_wave(
    monkeypatch, caplog, n_chunks, held, level, suffix
):
    caplog.set_level(logging.INFO, logger="aetherscan.shap_parallel")
    pool = _FakeShapExecutor()
    x = np.arange(n_chunks * 8).reshape(-1, 1)
    chunks = [slice(i, i + 8) for i in range(0, len(x), 8)]
    monkeypatch.setattr(shap_parallel, "_worker", lambda task: task[1])

    def finish_wave(pending, *, timeout, return_when):
        assert len(pool.submitted) == len(pending) == min(n_chunks, 2)
        return {pool.finish(i) for i in range(len(pool.submitted))}, set()

    monkeypatch.setattr(shap_parallel, "wait", finish_wave)
    positions, values, _ = shap_parallel._run_chunks(
        partial(pool.submit, shap_parallel._worker),
        "summary",
        x,
        None,
        chunks,
        n_workers=2,
        deadline=1.0,
        clock=lambda: 2.0,
    )
    assert len(pool.submitted) == min(n_chunks, 2)
    np.testing.assert_array_equal(positions, np.arange(held))
    np.testing.assert_array_equal(values, x[:held])
    last = caplog.records[-1]
    assert last.levelno == level
    assert (
        last.message
        == f"SHAP summary held {held}/{len(x)} samples in 0.0 s (0.000 samples/s){suffix}"
    )


def test_scheduler_progress_when_no_samples_finished(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="aetherscan.shap_parallel")
    pool = _FakeShapExecutor()
    now = 0.0

    def advance(pending, *, timeout, return_when):
        nonlocal now
        if now == 0.0:
            now = 300.0
            return set(), set(pending)
        return {pool.finish(0)}, set()

    monkeypatch.setattr(shap_parallel, "_worker", lambda task: task[1])
    monkeypatch.setattr(shap_parallel, "wait", advance)
    shap_parallel._run_chunks(
        partial(pool.submit, shap_parallel._worker),
        "summary",
        np.ones((1, 1)),
        None,
        [slice(0, 1)],
        n_workers=1,
        clock=lambda: now,
    )
    assert (
        "SHAP summary progress: 0/1 samples in 5.0 min, rate unknown yet, no time limit"
        in caplog.messages
    )


def test_scheduler_drains_every_submitted_chunk_at_deadline(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="aetherscan.shap_parallel")
    pool = _FakeShapExecutor()
    x = np.arange(32).reshape(-1, 1)
    chunks = [slice(i, i + 8) for i in range(0, len(x), 8)]
    now = 0.0
    waits = []
    monkeypatch.setattr(shap_parallel, "_worker", lambda task: task[1])

    def advance(pending, *, timeout, return_when):
        nonlocal now
        waits.append(timeout)
        if len(waits) == 1:
            assert pool.submitted[0][0].set_running_or_notify_cancel()
            assert pool.submitted[1][0].set_running_or_notify_cancel()
            now = 300.0
            return {pool.finish(1)}, {pool.submitted[0][0]}
        if len(waits) == 2:
            assert len(pool.submitted) == 3
            now = 360.0
            return set(), set(pending)
        third = pool.submitted[2][0]
        assert third in pending
        assert not third.running()
        assert third.set_running_or_notify_cancel()
        assert len(pending) == 2
        now = 361.0
        return {pool.finish(0), pool.finish(2)}, set()

    monkeypatch.setattr(shap_parallel, "wait", advance)
    positions, values, seconds = shap_parallel._run_chunks(
        partial(pool.submit, shap_parallel._worker),
        "summary",
        x,
        None,
        chunks,
        n_workers=2,
        deadline=360.0,
        clock=lambda: now,
    )
    assert waits == [300.0, 60.0, 240.0]
    assert len(pool.submitted) == 3
    assert all(not future.cancelled() for future, _, _ in pool.submitted)
    np.testing.assert_array_equal(positions, np.arange(24))
    np.testing.assert_array_equal(values, x[:24])
    assert seconds == 361.0
    assert [(r.levelname, r.message) for r in caplog.records] == [
        ("INFO", "SHAP summary starting: 32 samples, 4 chunks, 2 workers, limit in 6.0 min"),
        (
            "INFO",
            "SHAP summary progress: 8/32 samples in 5.0 min, "
            "about 15.0 min for the rest at this rate, limit in 1.0 min",
        ),
        ("WARNING", "SHAP summary held 24/32 samples in 361.0 s (0.066 samples/s), time limit"),
    ]


def test_scheduler_propagates_failed_future(monkeypatch):
    pool = _FakeShapExecutor()
    error = BrokenProcessPool("the pool was stopped")

    def fail_while_waiting(pending, *, timeout, return_when):
        (future,) = pending
        future.set_exception(error)
        return {future}, set()

    monkeypatch.setattr(shap_parallel, "wait", fail_while_waiting)
    x = np.zeros((1, 1))
    with pytest.raises(BrokenProcessPool) as info:
        shap_parallel._run_chunks(
            partial(pool.submit, shap_parallel._worker),
            "summary",
            x,
            None,
            [slice(0, 1)],
            n_workers=1,
            clock=lambda: 0.0,
        )
    assert info.value is error


@pytest.mark.parametrize("deadline", [None, 1.0], ids=["no-deadline", "at-deadline"])
def test_scheduler_propagates_outside_cancellation(monkeypatch, deadline):
    pool = _FakeShapExecutor()
    now = 0.0
    waits = 0

    def cancel_while_waiting(pending, *, timeout, return_when):
        nonlocal now, waits
        waits += 1
        # wait() does not report a future that somebody else cancelled: a scheduler without
        # its own look at Future.done() would come back here for ever.
        assert waits == 1, "the scheduler waited again on a future that is already cancelled"
        (future,) = pending
        assert future.cancel()
        now = 1.0
        # A cancelled Future may not yet be reported as done by wait().
        return set(), set(pending)

    monkeypatch.setattr(shap_parallel, "wait", cancel_while_waiting)
    x = np.zeros((1, 1))
    with pytest.raises(CancelledError):
        shap_parallel._run_chunks(
            partial(pool.submit, shap_parallel._worker),
            "summary",
            x,
            None,
            [slice(0, 1)],
            n_workers=1,
            deadline=deadline,
            clock=lambda: now,
        )


@pytest.mark.parametrize(
    ("kind", "rows", "sizes"),
    [("summary", 17, [8, 8, 1]), ("interaction", 3, [1, 1, 1]), ("logloss", 17, [8, 8, 1])],
)
def test_in_process_shap_pool_chunk_sizes(monkeypatch, kind, rows, sizes):
    seen = []

    def worker(task):
        _, chunk, _ = task
        seen.append(len(chunk))
        return chunk

    monkeypatch.setattr(shap_parallel, "_worker_init", lambda *args: None)
    monkeypatch.setattr(shap_parallel, "_worker", worker)
    x = np.arange(rows).reshape(-1, 1)
    with shap_pool("unused", 1) as run:
        run(kind, x)
    assert seen == sizes


@pytest.mark.parametrize(("deadline", "held"), [(None, 24), (-1.0, 8), (2.0, 16)])
def test_in_process_shap_pool_respects_deadlines(monkeypatch, deadline, held):
    x = np.arange(24, dtype=np.float64).reshape(-1, 1)
    calls = []
    now = 0.0

    def worker(task):
        nonlocal now
        _, rows, _ = task
        calls.append(len(rows))
        now += 1.1
        return rows * 2

    def unexpected_pool(*args, **kwargs):
        pytest.fail("one worker must compute in-process")

    monkeypatch.setattr(shap_parallel, "_worker_init", lambda *args: None)
    monkeypatch.setattr(shap_parallel, "_worker", worker)
    monkeypatch.setattr(shap_parallel, "plot_worker_pool", unexpected_pool)
    monkeypatch.setattr(
        shap_parallel, "_run_chunks", partial(shap_parallel._run_chunks, clock=lambda: now)
    )
    serial = _serial_shap("unused", x, "summary")
    assert calls == [len(x)]
    calls.clear()
    now = 0.0

    with shap_pool("unused", 1) as run:
        positions, values, _ = run("summary", x, deadline=deadline)
    np.testing.assert_array_equal(positions, np.arange(held))
    assert values.tobytes() == serial[:held].tobytes()
    assert calls == [8] * (held // 8)


def test_pool_masks_submissions_and_waits_unmasked(monkeypatch):
    masked = False
    pool = _FakeShapExecutor()
    submit = pool.submit

    @contextmanager
    def block_shutdown():
        nonlocal masked
        assert not masked
        masked = True
        try:
            yield
        finally:
            masked = False

    def submit_masked(worker, task):
        assert masked
        return submit(worker, task)

    def wait_unmasked(pending, *, timeout, return_when):
        assert not masked
        return {pool.finish(0)}, set()

    monkeypatch.setattr(shap_parallel, "block_shutdown_retry_for_children", block_shutdown)
    monkeypatch.setattr(
        shap_parallel, "plot_worker_pool", lambda *args, **kwargs: nullcontext(pool)
    )
    monkeypatch.setattr(shap_parallel, "_worker", lambda task: task[1])
    monkeypatch.setattr(shap_parallel, "wait", wait_unmasked)
    monkeypatch.setattr(pool, "submit", submit_masked)
    x = np.arange(8).reshape(-1, 1)
    with shap_pool("unused", 2) as run_pass:
        positions, values, _ = run_pass("summary", x)
    np.testing.assert_array_equal(positions, np.arange(len(x)))
    np.testing.assert_array_equal(values, x)
