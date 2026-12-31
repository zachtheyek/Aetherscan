from __future__ import annotations

import contextlib
import logging
import os
import signal
import threading
import time
from concurrent.futures import Future
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from aetherscan.manager import init_manager
from aetherscan.manager import manager as manager_module
from aetherscan.manager.manager import ShutdownRequested


def _sleep(marker: Path, ignore_term: bool = False):
    if ignore_term:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    marker.touch()
    time.sleep(60)


def _return_after(value: int, delay: float) -> int:
    time.sleep(delay)
    return value


def _wait_for_start(*markers: Path):
    deadline = time.monotonic() + 10
    while not all(marker.exists() for marker in markers):
        assert time.monotonic() < deadline, "Workers did not start"
        time.sleep(0.01)


def _assert_workers_gone(workers, count=2):
    assert len(workers) == count
    for worker in workers:
        assert not worker.is_alive()
        with pytest.raises(ProcessLookupError):
            os.kill(worker.pid, 0)


def _kill_leftovers(workers):
    for worker in workers:
        if worker.is_alive():
            worker.kill()
            worker.join(timeout=2)


@pytest.fixture
def manager(monkeypatch):
    manager = init_manager()
    monkeypatch.setattr(manager.config.manager, "pool_terminate_timeout", 0.25)
    return manager


@pytest.mark.parametrize(
    ("error", "ignore_term"),
    [(ShutdownRequested(143), True), (ValueError("plot task failed"), False)],
    ids=["shutdown-and-kill-escalation", "ordinary-exception"],
)
def test_exception_stops_running_workers_and_queued_work(manager, tmp_path, error, ignore_term):
    workers = []
    try:
        with (
            pytest.raises(type(error)) as caught,
            manager_module.plot_worker_pool(2, name="exception") as pool,
        ):
            started = [tmp_path / f"started-{i}" for i in range(2)]
            for marker in started:
                pool.submit(_sleep, marker, ignore_term)
            workers.extend(pool._processes.values())
            _wait_for_start(*started)
            queued = [tmp_path / f"queued-{i}" for i in range(6)]
            futures = [pool.submit(_sleep, marker) for marker in queued]
            start = time.monotonic()
            raise error
        assert time.monotonic() - start < 15
        assert caught.value is error
        assert all(future.done() for future in futures)
        assert all(
            future.cancelled() or isinstance(future.exception(), BrokenProcessPool)
            for future in futures
        )
        assert not any(marker.exists() for marker in queued)
        _assert_workers_gone(workers)
        assert not manager._plot_pools
    finally:
        _kill_leftovers(workers)


def test_normal_exit_waits_for_ordered_results():
    workers = []
    try:
        with manager_module.plot_worker_pool(2, name="normal") as pool:
            futures = [pool.submit(_return_after, 1, 0.3), pool.submit(_return_after, 2, 0)]
            workers.extend(pool._processes.values())
        assert all(future.done() for future in futures)
        assert [future.result() for future in futures] == [1, 2]
        _assert_workers_gone(workers)
    finally:
        _kill_leftovers(workers)


def test_manager_cleanup_counts_and_stops_open_pool(manager, tmp_path):
    budget = manager._signal_cleanup_budget()
    workers = []
    try:
        with manager_module.plot_worker_pool(2, name="registered") as pool:
            markers = [tmp_path / f"running-{i}" for i in range(2)]
            futures = [pool.submit(_sleep, marker) for marker in markers]
            workers.extend(pool._processes.values())
            _wait_for_start(*markers)
            assert manager._signal_cleanup_budget() == budget + 0.5
            manager.cleanup_all()
            assert all(future.done() for future in futures)
            _assert_workers_gone(workers)
        assert not manager._plot_pools
        assert manager._signal_cleanup_budget() == budget
    finally:
        _kill_leftovers(workers)


def test_manager_cleanup_unblocks_background_map(manager, tmp_path):
    markers = [tmp_path / f"background-{i}" for i in range(2)]
    workers = []
    errors = []
    pools = []
    submitted = threading.Event()

    def run():
        try:
            with manager_module.plot_worker_pool(2, name="background") as pool:
                pools.append(pool)
                results = pool.map(_sleep, markers)
                workers.extend(pool._processes.values())
                submitted.set()
                list(results)
        except Exception as error:
            errors.append(error)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    try:
        assert submitted.wait(timeout=10)
        _wait_for_start(*markers)
        with patch.object(pools[0], "shutdown", wraps=pools[0].shutdown) as shutdown:
            manager.cleanup_all()
            thread.join(timeout=5)
            assert not thread.is_alive()
            shutdown.assert_called_once_with(wait=False, cancel_futures=True)
        assert len(errors) == 1 and isinstance(errors[0], BrokenProcessPool)
        _assert_workers_gone(workers)
        assert not manager._plot_pools
    finally:
        _kill_leftovers(workers)
        thread.join(timeout=2)


def test_shutdown_during_the_drain_stops_the_workers(manager, tmp_path):
    # The usual shape of an interrupted plot stage: the work is submitted, the block has
    # been left, and the main thread waits for the workers when the run is told to stop.
    def interrupt(signum, frame):
        raise ShutdownRequested(143)

    markers = [tmp_path / f"draining-{i}" for i in range(2)]
    workers = []
    previous = signal.signal(signal.SIGALRM, interrupt)
    try:
        start = time.monotonic()
        with (
            pytest.raises(ShutdownRequested),
            manager_module.plot_worker_pool(2, name="drain") as pool,
        ):
            futures = [pool.submit(_sleep, marker) for marker in markers]
            workers.extend(pool._processes.values())
            _wait_for_start(*markers)
            signal.setitimer(signal.ITIMER_REAL, 0.3)
        assert time.monotonic() - start < 15
        _assert_workers_gone(workers)
        assert not manager._plot_pools
        # The executor's own thread marks the futures. On Python 3.10 to 3.12 a join that an
        # exception from a signal handler interrupted leaves the thread object marked as
        # finished, so the stop cannot wait for that thread here: the futures follow shortly.
        deadline = time.monotonic() + 5
        while not all(future.done() for future in futures):
            assert time.monotonic() < deadline, "futures of the stopped workers never completed"
            time.sleep(0.01)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        _kill_leftovers(workers)


def test_manager_cleanup_cuts_short_a_drain_in_another_thread(manager, tmp_path):
    # The SHAP stage: a background thread owns the pool and is already waiting for its
    # workers when the main thread's cleanup stops the pool.
    markers = [tmp_path / f"owned-{i}" for i in range(2)]
    workers = []
    errors = []

    def run():
        try:
            with manager_module.plot_worker_pool(2, name="owned") as pool:
                for marker in markers:
                    pool.submit(_sleep, marker)
                workers.extend(pool._processes.values())
        except BaseException as error:
            errors.append(error)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    try:
        _wait_for_start(*markers)
        time.sleep(0.2)  # the owner is in its wait by now
        started = time.monotonic()
        manager.cleanup_all()
        # The tasks sleep for a minute: a cleanup that waited for the owner's drain (the pool's
        # lock held across it) would take that long.
        assert time.monotonic() - started < 10
        thread.join(timeout=5)
        assert not thread.is_alive()
        assert errors == []
        _assert_workers_gone(workers)
        assert not manager._plot_pools
    finally:
        _kill_leftovers(workers)
        thread.join(timeout=2)


def test_cleanup_finishes_a_stop_that_a_shutdown_request_cut_short(manager, tmp_path):
    # An ordinary exception is unwinding the block when the signal arrives in the middle of
    # the pool's stop. The original exception goes on, and the workers that the unfinished
    # stop left (they ignore SIGTERM here) must still be ended, by the manager's cleanup.
    markers = [tmp_path / f"cut-short-{i}" for i in range(2)]
    workers = []
    real_wait = manager_module.wait
    interrupted = []

    def wait_once_interrupted(*args, **kwargs):
        if not interrupted:
            interrupted.append(True)
            raise ShutdownRequested(143)
        return real_wait(*args, **kwargs)

    try:
        with patch.object(manager_module, "wait", wait_once_interrupted):
            with (
                pytest.raises(ValueError, match="plot task failed"),
                manager_module.plot_worker_pool(2, name="cut-short") as pool,
            ):
                for marker in markers:
                    pool.submit(_sleep, marker, True)
                workers.extend(pool._processes.values())
                _wait_for_start(*markers)
                raise ValueError("plot task failed")
            assert interrupted == [True]
            assert len(manager._plot_pools) == 1
            assert all(worker.is_alive() for worker in workers)
            manager.cleanup_all()
        _assert_workers_gone(workers)
        assert not manager._plot_pools
    finally:
        _kill_leftovers(workers)


@pytest.mark.parametrize("stop", ["completed", "cut-short", None])
def test_owner_wait_and_the_executors_own_shutdown_race(manager, tmp_path, stop):
    # ProcessPoolExecutor.shutdown reads its attributes twice. A stop from another thread can
    # clear them in between, and the owner's call then fails with AttributeError. The window
    # is two bytecodes wide, so the test opens it by hand: the owner's wait runs a stop on
    # another thread and then fails the way the executor would.
    #   completed: the stop ran to its end; the owner returns as if it had waited.
    #   cut-short: a shutdown request interrupted that stop. It still has the pool (the
    #     handles are taken, nothing is closed yet), so the owner returns, the pool stays
    #     registered and the manager's cleanup finishes it.
    #   None: no stop at all; the error is somebody else's and propagates.
    marker = tmp_path / "running"
    workers = []
    real_wait = manager_module.wait
    interrupted = []

    def wait_once_interrupted(*args, **kwargs):
        if stop == "cut-short" and not interrupted:
            interrupted.append(True)
            raise ShutdownRequested(143)
        return real_wait(*args, **kwargs)

    def stop_from_another_thread(managed):
        with contextlib.suppress(ShutdownRequested):
            managed.stop()

    def leave_the_block():
        with manager_module.plot_worker_pool(1, name="race") as pool:
            pool.submit(_sleep, marker, stop == "cut-short")
            workers.extend(pool._processes.values())
            _wait_for_start(marker)
            (managed,) = manager._plot_pools
            real_shutdown = pool.shutdown

            def shutdown(wait=True, *, cancel_futures=False):
                if not wait:
                    return real_shutdown(wait=False, cancel_futures=cancel_futures)
                if stop:
                    stopper = threading.Thread(target=stop_from_another_thread, args=(managed,))
                    stopper.start()
                    stopper.join(timeout=10)
                    assert not stopper.is_alive()
                raise AttributeError("'NoneType' object has no attribute 'join'")

            pool.shutdown = shutdown

    try:
        with patch.object(manager_module, "wait", wait_once_interrupted):
            if stop is None:
                with pytest.raises(AttributeError, match="has no attribute 'join'"):
                    leave_the_block()
            else:
                leave_the_block()
            if stop == "cut-short":
                assert interrupted == [True]
                assert len(manager._plot_pools) == 1
                assert all(worker.is_alive() for worker in workers)
                manager.cleanup_all()
        _assert_workers_gone(workers, count=1)
        assert not manager._plot_pools
    finally:
        _kill_leftovers(workers)


def test_cleanup_goes_on_when_stopping_a_plot_pool_fails(manager, tmp_path):
    marker = tmp_path / "running"
    workers = []
    try:
        with manager_module.plot_worker_pool(1, name="failing") as pool:
            pool.submit(_sleep, marker)
            workers.extend(pool._processes.values())
            _wait_for_start(marker)
            (managed,) = manager._plot_pools
            stopped = []
            real_stop = managed.stop

            def stop():
                stopped.append(True)
                real_stop()
                raise RuntimeError("stop failed")

            manager.create_shared_memory(size=1024, name="after-the-plot-pools")
            with patch.object(managed, "stop", stop):
                manager.cleanup_all()
            assert stopped == [True]
            # Shared memory is released after the pools: the cleanup did not end at the failure.
            assert manager.stats.shared_memories_cleaned == 1
        assert len(workers) == 1 and not workers[0].is_alive()
    finally:
        _kill_leftovers(workers)


@pytest.mark.parametrize("inline", [False, True], ids=["forkserver", "inline"])
def test_no_manager_or_config_needed(monkeypatch, caplog, inline):
    assert manager_module.ResourceManager._instance is None
    monkeypatch.setattr(manager_module, "get_config", lambda: None)
    if inline:
        # Exercise the warning path in environments that cannot start a forkserver.
        def submit(fn, *args):
            future = Future()
            future.set_result(fn(*args))
            return future

        executor = Mock(_processes={})
        executor.submit.side_effect = submit
        monkeypatch.setattr(manager_module, "plot_worker_context", lambda: None)
        monkeypatch.setattr(manager_module, "ProcessPoolExecutor", lambda **_: executor)

    workers = []
    try:
        with manager_module.plot_worker_pool(1, name="unregistered") as pool:
            future = pool.submit(abs, -42)
            workers.extend(pool._processes.values())
        assert future.result() == 42
        assert not [
            record.message for record in caplog.records if record.levelno >= logging.WARNING
        ]
    finally:
        _kill_leftovers(workers)
