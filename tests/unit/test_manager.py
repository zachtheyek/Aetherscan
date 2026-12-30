# NOTE: come back to this later

"""Unit tests for aetherscan.manager: pool / shared-memory tracking and cleanup idempotence.

ResourceManager registers atexit + signal handlers on construction; the conftest autouse
fixture snapshots/restores signal handlers and unregisters the atexit hook after each test,
so per-test instances don't accumulate process-global state.
"""

from __future__ import annotations

import atexit
import multiprocessing
import signal
import threading
import time
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from types import SimpleNamespace

import pytest

from aetherscan import owned_tmp
from aetherscan.manager import get_manager, init_manager
from aetherscan.manager import manager as manager_module
from aetherscan.manager.manager import ManagedProcess, ResourceManager


@pytest.fixture
def manager():
    return init_manager()


def test_cleanup_budget_includes_all_managed_resources_and_service_timeouts(manager, monkeypatch):
    config = manager.config
    assert manager._signal_cleanup_budget() == 710.0

    monkeypatch.setattr(config.manager, "pool_terminate_timeout", 4)
    monkeypatch.setattr(config.monitor, "stop_monitor_timeout", 11)
    monkeypatch.setattr(config.monitor, "final_plot_timeout", 7)
    monkeypatch.setattr(config.db, "stop_drain_timeout", 100)
    monkeypatch.setattr(config.db, "stop_writer_timeout", 9)
    monkeypatch.setattr(manager, "_pools", [None, None])
    monkeypatch.setattr(manager, "_processes", [None])
    assert manager._signal_cleanup_budget() == 181

    monkeypatch.setattr(config.manager, "signal_cleanup_timeout", 12)
    assert manager._signal_cleanup_budget() == 12


def test_blocked_heartbeat_leaves_stderr_flags_and_watchdog_deadline_alone(manager, monkeypatch):
    now = 100.0
    monkeypatch.setattr(manager, "_cleanup_window", (now, 15.0))
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    forced = threading.Event()
    writers = []
    flag_changes = []
    exits = []

    def write(fd, message):
        writers.append((threading.get_ident(), fd, message))
        started.set()
        release.wait()
        finished.set()

    def sleep(delay):
        nonlocal now
        if now >= 110:
            # Let the writer enter its blocking call before advancing to the deadline.
            started.wait(timeout=3)
        now += delay

    def force(status, reason):
        exits.append((status, reason, now, finished.is_set()))
        forced.set()

    monkeypatch.setattr(manager_module, "time", SimpleNamespace(monotonic=lambda: now, sleep=sleep))
    monkeypatch.setattr(
        manager_module,
        "os",
        SimpleNamespace(
            write=write,
            get_blocking=lambda fd: True,
            set_blocking=lambda *args: flag_changes.append(args),
        ),
    )
    monkeypatch.setattr(manager, "_force_signal_exit", force)
    watchdog = threading.Thread(target=manager._watch_signal_cleanup, args=(143, now), daemon=True)
    watchdog.start()
    try:
        assert started.wait(timeout=3)
        assert forced.wait(timeout=3), "blocked stderr prevented forced exit"
        # Forced at the deadline while the heartbeat's write was still blocked.
        assert exits == [(143, b"cleanup deadline", 115.0, False)]
        [(writer, fd, message)] = writers
        assert writer != watchdog.ident
        assert fd == 2 and b"cleanup running for 10.0s (budget 15s)" in message
        assert flag_changes == []
    finally:
        release.set()
        watchdog.join(timeout=3)
        assert finished.wait(timeout=3)


def test_heartbeat_without_a_spare_thread_is_written_without_blocking(manager, monkeypatch):
    now = 100.0
    monkeypatch.setattr(manager, "_cleanup_window", (now, 15.0))
    written = []
    exits = []

    def no_thread(*_):
        raise RuntimeError("can't start new thread")

    def sleep(delay):
        nonlocal now
        now += delay

    monkeypatch.setattr(manager_module, "time", SimpleNamespace(monotonic=lambda: now, sleep=sleep))
    monkeypatch.setattr(manager_module, "_thread", SimpleNamespace(start_new_thread=no_thread))
    monkeypatch.setattr(manager, "_write_shutdown_stderr", written.append)
    monkeypatch.setattr(
        manager, "_force_signal_exit", lambda status, reason: exits.append((status, reason, now))
    )

    manager._watch_signal_cleanup(143, now)

    [message] = written
    assert b"cleanup running for 10.0s (budget 15s)" in message
    assert exits == [(143, b"cleanup deadline", 115.0)]


@pytest.mark.parametrize("tracker", [SimpleNamespace(_pid=1001), SimpleNamespace(_pid=None), None])
def test_force_exit_spares_the_resource_tracker(manager, monkeypatch, tracker):
    children = [SimpleNamespace(pid=1001), SimpleNamespace(pid=1002)]
    monkeypatch.setattr(
        manager_module.psutil, "Process", lambda: SimpleNamespace(children=lambda **_: children)
    )
    tracker_module = SimpleNamespace(_resource_tracker=tracker) if tracker else SimpleNamespace()
    monkeypatch.setattr(manager_module, "resource_tracker", tracker_module)
    killed = set()

    def record_kill(pid, signum):
        assert signum == signal.SIGKILL
        killed.add(pid)

    def stop(status):
        raise SystemExit(status)

    monkeypatch.setattr(manager_module.os, "kill", record_kill)
    monkeypatch.setattr(manager_module.os, "_exit", stop)
    with pytest.raises(SystemExit) as exc:
        manager._force_signal_exit(143, b"test")
    assert exc.value.code == 143
    assert killed == ({1002} if getattr(tracker, "_pid", None) else {1001, 1002})


class TestSingletonSemantics:
    def test_init_returns_singleton(self, manager):
        assert ResourceManager() is manager
        assert get_manager() is manager

    def test_reset_produces_fresh_instance(self, manager):
        ResourceManager._reset()
        try:
            assert init_manager() is not manager
        finally:
            # The conftest teardown only unregisters the *current* instance's atexit hook;
            # drop the first instance's hook here so it can't fire at interpreter exit.
            atexit.unregister(manager.cleanup_all)

    def test_boundary_preserves_early_initialization_error(self, monkeypatch):
        def fail():
            raise RuntimeError("config unavailable")

        monkeypatch.setattr(manager_module, "get_config", fail)
        try:
            with (
                pytest.raises(RuntimeError, match="config unavailable"),
                manager_module.pipeline_shutdown(),
            ):
                init_manager()
            manager_module.raise_if_shutdown_requested()
        finally:
            ResourceManager._reset()


def test_shutdown_requested_follows_the_signal_status(manager):
    assert manager_module.shutdown_requested() is False
    manager._signal_exit_status = 143
    try:
        assert manager_module.shutdown_requested() is True
    finally:
        manager._signal_exit_status = None


def test_shutdown_requested_is_false_before_initialization():
    assert ResourceManager._instance is None
    assert manager_module.shutdown_requested() is False


@pytest.mark.parametrize("forced", [False, True])
def test_child_sweep_survives_snapshot_failure(manager, monkeypatch, forced):
    def fail(*args):
        raise RuntimeError("snapshot unavailable")

    swept = []

    def stop(status):
        raise SystemExit(status)

    with monkeypatch.context() as patch, pytest.raises(SystemExit) as error:
        patch.setattr(manager, "_kill_run_children", swept.append)
        if forced:

            class BrokenSnapshot(list):
                copy = fail
                __iter__ = fail

            patch.setattr(manager, "_pools", BrokenSnapshot())
            patch.setattr(manager_module.os, "_exit", stop)
            manager._force_signal_exit(143, b"test")
        else:
            patch.setattr(manager_module.multiprocessing, "active_children", fail)
            patch.setattr(manager, "_exit_after_cleanup", stop)
            patch.setattr(manager, "_signal_exit_status", 143)
            manager._finish_run()
    assert error.value.code == 143
    assert swept == [set()]


def test_cleanup_flushes_and_closes_local_handlers_after_logger_stop_error(manager, monkeypatch):
    from aetherscan import logger as logger_package  # noqa: PLC0415

    events = []
    handler = SimpleNamespace(
        flush=lambda: events.append("flush"), close=lambda: events.append("close")
    )
    manager.set_logger(
        SimpleNamespace(log_listener=SimpleNamespace(handlers=[handler]), slack_handler=None)
    )

    def fail():
        raise RuntimeError("listener could not stop")

    monkeypatch.setattr(logger_package, "shutdown_logger", fail)
    manager.cleanup_all()
    assert events == ["flush", "close"]


def test_cleanup_omits_memory_freed_without_measurement(manager, caplog):
    with caplog.at_level("INFO", logger=manager_module.__name__):
        manager.cleanup_all()
    assert "ResourceManager cleanup complete" in caplog.text
    assert "Memory freed" not in caplog.text


def test_cleanup_removes_open_temp_after_closing_pools(manager, monkeypatch, tmp_path):
    manager.create_pool(n_processes=1, name="stamp-pool")
    events = []
    close_pool = manager._close_managed_pool
    remove_tmps = owned_tmp.remove_live_tmps

    with owned_tmp.owned_tmp_path(str(tmp_path / "cadence.npy"), suffix=".npy") as path:
        temporary = Path(path)
        temporary.write_bytes(b"stamps")

        def record_close_pool(managed):
            close_pool(managed)
            assert temporary.exists()
            events.append("pool closed")

        def record_remove_tmps():
            assert not manager._pools
            assert remove_tmps() == 1
            events.append("temporary removed")

        monkeypatch.setattr(manager, "_close_managed_pool", record_close_pool)
        monkeypatch.setattr(owned_tmp, "remove_live_tmps", record_remove_tmps)
        manager.cleanup_all()
        assert not temporary.exists()
    assert events == ["pool closed", "temporary removed"]


def test_cleanup_goes_on_when_removing_open_temps_fails(manager, monkeypatch):
    def fail():
        raise RuntimeError("cannot remove")

    monkeypatch.setattr(owned_tmp, "remove_live_tmps", fail)
    manager.create_shared_memory(size=1024, name="after-the-temporaries")
    manager.cleanup_all()
    # Shared memory is released after this step: the cleanup did not end at the failure.
    assert manager.stats.shared_memories_cleaned == 1


def test_memory_measurement_propagates_unrelated_attribute_errors(manager, monkeypatch):
    from aetherscan import monitor  # noqa: PLC0415

    monkeypatch.setattr(manager, "_monitor", object())
    monkeypatch.setattr(
        manager_module.psutil,
        "Process",
        lambda pid: SimpleNamespace(pid=pid),
    )

    def fail(process):
        raise AttributeError("unrelated process-tree bug")

    monkeypatch.setattr(monitor, "get_process_tree_stats", fail)
    with pytest.raises(AttributeError, match="unrelated process-tree bug"):
        manager._get_memory_usage()


def test_memory_measurement_uses_tree_stats_without_memory_full_info(manager, monkeypatch):
    from aetherscan import monitor  # noqa: PLC0415

    def fail():
        raise AssertionError("cleanup must use the same measurement as the monitor")

    root = SimpleNamespace(pid=manager._main_process_pid, memory_full_info=fail)

    def get_process(pid):
        assert pid == root.pid
        return root

    stats = {"ram_gb": 1.25, "ram_bytes": 1_342_177_280}

    def tree_stats(process):
        assert process is root
        return stats

    monkeypatch.setattr(manager, "_monitor", object())
    monkeypatch.setattr(manager_module.psutil, "Process", get_process)
    monkeypatch.setattr(monitor, "get_process_tree_stats", tree_stats)
    assert manager._get_memory_usage() == 1.25
    # A reading that could not be made comes back as zeros: that is not a measurement.
    stats.update(ram_gb=0.0, ram_bytes=0)
    assert manager._get_memory_usage() is None


class TestPoolTracking:
    def test_create_pool_tracks_and_works(self, manager):
        pool = manager.create_pool(n_processes=2, name="test-pool")
        assert manager.stats.pools_active == 1
        # abs is importable-by-reference in spawned workers — keeps the test light.
        assert pool.map(abs, [-2, -3, 4]) == [2, 3, 4]

    def test_close_pool_updates_stats(self, manager):
        pool = manager.create_pool(n_processes=2, name="test-pool")
        manager.close_pool(pool)
        assert manager.stats.pools_active == 0
        assert manager.stats.pools_closed == 1
        assert manager._pools == []

    def test_close_pool_twice_is_safe(self, manager):
        pool = manager.create_pool(n_processes=2, name="test-pool")
        manager.close_pool(pool)
        manager.close_pool(pool)  # logs a warning; must not raise or double-count
        assert manager.stats.pools_closed == 1

    def test_managed_pool_close_is_idempotent(self, manager):
        manager.create_pool(n_processes=2, name="test-pool")
        managed = manager._pools[0]
        managed.close(timeout=10.0)
        assert managed.closed is True
        managed.close(timeout=10.0)  # second call short-circuits on the closed flag
        assert managed.closed is True

    def test_multiple_pools_tracked_independently(self, manager):
        pool_a = manager.create_pool(n_processes=1, name="a")
        pool_b = manager.create_pool(n_processes=1, name="b")
        assert manager.stats.pools_active == 2
        manager.close_pool(pool_a)
        assert manager.stats.pools_active == 1
        assert manager._pools[0].pool is pool_b
        manager.close_pool(pool_b)
        assert manager.stats.pools_active == 0


class TestSharedMemoryTracking:
    def test_create_tracks_and_is_usable(self, manager):
        shm = manager.create_shared_memory(size=1024, name="test-shm")
        assert manager.stats.shared_memories_active == 1
        shm.buf[:4] = b"seti"
        # Another handle attached by name sees the same bytes (i.e. it's real POSIX shm).
        other = SharedMemory(name=shm.name)
        try:
            assert bytes(other.buf[:4]) == b"seti"
        finally:
            other.close()

    def test_close_unlinks_and_updates_stats(self, manager):
        shm = manager.create_shared_memory(size=1024, name="test-shm")
        name = shm.name
        manager.close_shared_memory(shm)
        assert manager.stats.shared_memories_active == 0
        assert manager.stats.shared_memories_cleaned == 1
        # The segment must be gone from the system namespace.
        with pytest.raises(FileNotFoundError):
            SharedMemory(name=name)

    def test_close_twice_is_safe(self, manager):
        shm = manager.create_shared_memory(size=1024, name="test-shm")
        manager.close_shared_memory(shm)
        manager.close_shared_memory(shm)  # logs a warning; must not raise or double-count
        assert manager.stats.shared_memories_cleaned == 1


class TestCleanupAll:
    def test_cleanup_all_closes_everything(self, manager):
        manager.create_pool(n_processes=1, name="pool")
        shm = manager.create_shared_memory(size=512, name="shm")
        name = shm.name

        manager.cleanup_all()

        assert manager.stats.pools_active == 0
        assert manager.stats.pools_closed == 1
        assert manager.stats.shared_memories_active == 0
        assert manager.stats.shared_memories_cleaned == 1
        with pytest.raises(FileNotFoundError):
            SharedMemory(name=name)

    def test_cleanup_all_is_idempotent(self, manager):
        manager.create_pool(n_processes=1, name="pool")
        manager.cleanup_all()
        closed = manager.stats.pools_closed
        manager.cleanup_all()  # second call must be a guarded no-op
        assert manager.stats.pools_closed == closed

    def test_cleanup_time_recorded(self, manager):
        manager.create_shared_memory(size=512, name="shm")
        manager.cleanup_all()
        assert manager.stats.cleanup_time_seconds >= 0.0


def _sleep_target(ready_event):
    """Process target that just idles (module-level so spawn-based platforms can pickle it)."""
    ready_event.set()
    time.sleep(60)


def _sigterm_ignoring_target(ready_event):
    """Process target that ignores SIGTERM, forcing the kill escalation path."""
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    ready_event.set()
    time.sleep(60)


def _start_process(target):
    ready = multiprocessing.Event()
    process = multiprocessing.Process(target=target, args=(ready,))
    process.start()
    assert ready.wait(timeout=30)  # don't race the target's signal-handler setup
    return process


class _FakeSubtreeChild:
    def __init__(self):
        self.killed = False

    def kill(self):
        self.killed = True


def _fake_psutil_process_cls(children):
    """psutil.Process stand-in whose children(recursive=True) returns the given fakes."""

    class _FakePsutilProcess:
        def __init__(self, pid):
            self.pid = pid

        def children(self, recursive=False):
            return children

    return _FakePsutilProcess


class TestProcessTracking:
    def test_register_and_close_process(self, manager):
        process = _start_process(_sleep_target)
        manager.register_process(process, name="test-process")
        assert manager.stats.processes_active == 1

        manager.close_process(process)
        assert not process.is_alive()
        assert manager.stats.processes_active == 0
        assert manager.stats.processes_closed == 1
        assert manager._processes == []

    def test_close_process_twice_is_safe(self, manager):
        process = _start_process(_sleep_target)
        manager.register_process(process, name="test-process")
        manager.close_process(process)
        manager.close_process(process)  # logs a warning; must not raise or double-count
        assert manager.stats.processes_closed == 1

    def test_close_escalates_to_kill_when_sigterm_ignored(self, manager):
        process = _start_process(_sigterm_ignoring_target)
        manager.register_process(process, name="stubborn-process")
        managed = manager._processes[0]
        managed.close(timeout=1.0)  # SIGTERM is ignored -> join times out -> SIGKILL
        assert managed.closed is True
        process.join(timeout=10)
        assert not process.is_alive()

    def test_managed_process_close_on_dead_process_is_clean(self, manager):
        process = _start_process(_sleep_target)
        manager.register_process(process, name="test-process")
        process.terminate()
        process.join(timeout=10)
        # Closing an already-dead process must succeed without escalation
        manager.close_process(process)
        assert manager.stats.processes_closed == 1

    def test_close_on_dead_process_reaps_recorded_children(self, manager, monkeypatch):
        # A process that died before its own SIGTERM handler could reap its pool must still
        # get a subtree sweep on close() — not a bare closed=True (issue #141).
        process = _start_process(_sleep_target)
        manager.register_process(process, name="test-process")
        process.terminate()
        process.join(timeout=10)

        children = [_FakeSubtreeChild(), _FakeSubtreeChild()]
        monkeypatch.setattr(
            "aetherscan.manager.manager.psutil.Process", _fake_psutil_process_cls(children)
        )
        manager._processes[0].close(timeout=1.0)
        assert all(child.killed for child in children)

    def test_close_exception_fallback_reaps_subtree_before_kill(self, monkeypatch):
        # If terminate() raises, the fallback must sweep the subtree before SIGKILLing the
        # process — a bare kill() would orphan its children (issue #141).
        kill_calls = []

        class _ExplodingProcess:
            pid = 424242

            def is_alive(self):
                return True

            def terminate(self):
                raise RuntimeError("terminate exploded")

            def kill(self):
                kill_calls.append("kill")

        children = [_FakeSubtreeChild()]
        monkeypatch.setattr(
            "aetherscan.manager.manager.psutil.Process", _fake_psutil_process_cls(children)
        )
        managed = ManagedProcess(
            process=_ExplodingProcess(), name="exploding", created_at=time.time()
        )
        managed.close(timeout=0.1)
        assert managed.closed is True
        assert children[0].killed
        assert kill_calls == ["kill"]
