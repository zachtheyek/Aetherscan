"""Exercise the production shutdown boundary with real POSIX signals and no TensorFlow."""

from __future__ import annotations

import contextlib
import logging
import multiprocessing
import os
import select
import signal
import sqlite3
import subprocess
import sys
import threading
import time
import weakref
from functools import partial
from logging.handlers import QueueListener
from pathlib import Path

import psutil
import pytest

from aetherscan.config import init_config
from aetherscan.dashboard_launcher import _terminate
from aetherscan.db import init_db
from aetherscan.logger.logger import ShutdownSafeQueueHandler
from aetherscan.manager import init_manager
from aetherscan.manager.manager import ShutdownRequested, pipeline_shutdown

pytestmark = pytest.mark.skipif(os.name != "posix", reason="requires POSIX signals")


@pytest.fixture(autouse=True)
def aetherscan_isolated_env(tmp_path, monkeypatch):
    # All singletons live in the child. The suite fixture imports the TensorFlow monitor.
    for name in ("DATA", "MODEL", "OUTPUT"):
        path = tmp_path / name.lower()
        path.mkdir()
        monkeypatch.setenv(f"AETHERSCAN_{name}_PATH", str(path))


def _pool_worker(pid_path):
    started = pid_path.with_suffix(".starting")
    started.write_text(str(os.getpid()))
    started.replace(pid_path)
    time.sleep(120)


def _restore_worker_sigterm():
    signal.signal(signal.SIGTERM, signal.SIG_DFL)


def _start_pool(manager, tmp_path, mode):
    if mode == "energy":
        from aetherscan.preprocessing import _init_plain_worker  # noqa: PLC0415

        initializer = _init_plain_worker
    else:
        initializer = _restore_worker_sigterm
    pool = manager.create_pool(n_processes=1, initializer=initializer)
    pid_path = tmp_path / "worker.pid"
    result = pool.apply_async(_pool_worker, (pid_path,))
    deadline = time.monotonic() + 10
    while not pid_path.exists():
        assert time.monotonic() < deadline, "pool task did not start"
        time.sleep(0.01)
    return result


def _start_dashboard(manager, tmp_path):
    child_pid = tmp_path / "dashboard-member.pid"
    group_member = (
        "import os, signal, sys, time; from pathlib import Path; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "Path(sys.argv[1]).write_text(str(os.getpid())); time.sleep(120)"
    )
    leader = (
        "import subprocess, sys, time; "
        "subprocess.Popen([sys.executable, '-c', sys.argv[1], sys.argv[2]]); time.sleep(120)"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", leader, group_member, str(child_pid)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    (tmp_path / "dashboard.pid").write_text(str(proc.pid))
    manager.set_dashboard_cleanup(partial(_terminate, proc, pgid=proc.pid), pgid=proc.pid)
    deadline = time.monotonic() + 10
    while not child_pid.exists() or child_pid.stat().st_size == 0:
        assert time.monotonic() < deadline, "dashboard group member did not start"
        time.sleep(0.01)


def _start_queue_logging(manager, tmp_path):
    queue = multiprocessing.Queue()
    handler = ShutdownSafeQueueHandler(queue)
    output = logging.FileHandler(tmp_path / "run.log")
    listener = QueueListener(queue, output)
    listener.start()
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(handler)

    cleanup = manager._cleanup_resources

    def stop_logging_after_cleanup():
        try:
            cleanup()
        finally:
            root.removeHandler(handler)
            listener.stop()
            output.close()
            queue.close()
            queue.cancel_join_thread()

    manager._cleanup_resources = stop_logging_after_cleanup
    return handler


def _run_child(mode, signum, tmp_path):
    multiprocessing.set_start_method("fork")
    config = init_config()
    config.db.write_interval = 60
    config.manager.pool_terminate_timeout = 12
    if mode == "ack-timeout":
        config.manager.signal_ack_timeout = 3
    if mode == "cleanup-timeout":
        config.manager.signal_cleanup_timeout = 1.5
    if mode in {"log-loop", "condition-handoff"}:
        config.manager.signal_cleanup_timeout = 8

    with pipeline_shutdown():
        manager = init_manager()
        _exercise_shutdown(manager, mode, signum, tmp_path)


def _exercise_shutdown(manager, mode, signum, tmp_path):
    if mode in {"prefetch", "log-lock", "db-lock", "energy"}:
        result = _start_pool(manager, tmp_path, mode)
    if mode in {"db-lock", "log-lock", "weakref", "condition-handoff"}:
        db = init_db()
        db.write_training_stat("vae", "loss", 0.5)
    if mode in {"ack-timeout", "cleanup-timeout", "second"}:
        child = multiprocessing.Process(target=time.sleep, args=(120,))
        child.start()
        manager.register_process(child, "forced-exit test worker")
        (tmp_path / "worker.pid").write_text(str(child.pid))
        # Also exercise the unregistered-child scan when the platform exposes the tree.
        with contextlib.suppress(OSError, psutil.Error):
            psutil.Process().children(recursive=True)
            extra = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(120)"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            (tmp_path / "unregistered.pid").write_text(str(extra.pid))
    if mode in {"ack-timeout", "cleanup-timeout", "second", "normal-dashboard"}:
        _start_dashboard(manager, tmp_path)

    if mode == "prefetch":
        waiting = threading.Event()

        def wait_for_pool_result():
            waiting.set()
            result.get()

        threading.Thread(target=wait_for_pool_result, daemon=True).start()
        assert waiting.wait(timeout=5)
        sys.stdout.write("buffered stdout")
        sys.stderr.write("buffered stderr")
        signal.raise_signal(signum)
    elif mode == "log-lock":
        handler = _start_queue_logging(manager, tmp_path)
        with handler.lock:
            signal.raise_signal(signum)
    elif mode == "db-lock":
        with db.write_queue.mutex:
            signal.raise_signal(signum)
    elif mode == "condition-handoff":
        condition = db.write_queue.not_full

        def interrupt_before_enter_returns(frame, event, arg):
            if (
                event == "return"
                and frame.f_code is threading.Condition.__enter__.__code__
                and frame.f_locals.get("self") is condition
            ):
                sys.setprofile(None)
                signal.raise_signal(signum)
                os.write(1, b"condition handoff deferred\n")

        sys.setprofile(interrupt_before_enter_returns)
        with condition:
            pass
        _wait_forever()
    elif mode == "weakref":

        class Referent:
            pass

        referent = Referent()
        reference = weakref.ref(referent, lambda _: signal.raise_signal(signum))
        del referent
        assert reference() is None
        os.write(1, b"first exception swallowed\n")
        _wait_forever()
    elif mode == "ack-timeout":
        first = True
        while True:
            try:
                if first:
                    first = False
                    signal.raise_signal(signum)
                time.sleep(0.05)
            except ShutdownRequested:
                os.write(1, b"shutdown swallowed\n")
    elif mode in {"cleanup-timeout", "second"}:

        def block_cleanup():
            os.write(1, b"cleanup entered\n")
            _wait_forever()

        manager._cleanup_resources = block_cleanup
        signal.raise_signal(signum)
    elif mode == "log-loop":
        _start_queue_logging(manager, tmp_path)
        log = logging.getLogger(__name__)
        log.info("training step")
        os.write(1, b"ready\n")
        while True:
            log.info("training step")
    elif mode == "energy":
        os.write(1, b"ready\n")
        _wait_forever()
    elif mode == "no-log":
        manager.cleanup_all = lambda: None
        logging.basicConfig(level=logging.INFO, force=True)
        signal.raise_signal(signum)
    elif mode == "already-cleaning":

        def finish_cleanup():
            os.write(1, b"cleanup entered\n")
            signal.raise_signal(signum)
            os.write(1, b"cleanup finished\n")

        manager._cleanup_resources = finish_cleanup
        return
    elif mode == "normal-dashboard":
        return
    raise AssertionError("signal handler returned")


def _wait_forever():
    while True:
        time.sleep(0.05)


def _is_alive(pid):
    with contextlib.suppress(psutil.NoSuchProcess):
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    return False


def _run(mode, signum, tmp_path, *, signal_delay=0):
    source_dir = str(Path(__file__).resolve().parents[2] / "src")
    env = {**os.environ, "PYTHONPATH": source_dir}
    with subprocess.Popen(
        [sys.executable, __file__, mode, str(int(signum)), str(tmp_path)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    ) as proc:
        try:
            prefix = ""
            if mode in {"log-loop", "second"}:
                assert select.select([proc.stdout], [], [], 15)[0], "child did not become ready"
                prefix = proc.stdout.readline()
                expected = "cleanup entered\n" if mode == "second" else "ready\n"
                assert prefix == expected
                if signal_delay:
                    time.sleep(signal_delay)
                signaled_at = time.monotonic()
                proc.send_signal(signal.SIGTERM)
            elif mode == "energy":
                deadline = time.monotonic() + 15
                while not (tmp_path / "worker.pid").exists():
                    assert time.monotonic() < deadline, "energy detection worker did not start"
                    assert proc.poll() is None
                    time.sleep(0.01)
                signaled_at = time.monotonic()
                proc.send_signal(signal.SIGTERM)
            stdout, stderr = proc.communicate(timeout=20)
            if mode in {"energy", "second"}:
                assert time.monotonic() - signaled_at < 8, stderr
            for path in tmp_path.glob("*.pid"):
                pid = int(path.read_text())
                deadline = time.monotonic() + 3
                while _is_alive(pid) and time.monotonic() < deadline:
                    time.sleep(0.02)
                assert not _is_alive(pid), f"{path.stem} {pid} survived"
            return proc.returncode, prefix + stdout, stderr
        finally:
            dashboard_pid = tmp_path / "dashboard.pid"
            if dashboard_pid.exists():
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(int(dashboard_pid.read_text()), signal.SIGKILL)
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)


def _assert_db_row(tmp_path):
    db_path = next((tmp_path / "output").rglob("*.db"))
    with contextlib.closing(sqlite3.connect(db_path)) as conn:
        assert conn.execute("SELECT value FROM training_stats").fetchall() == [(0.5,)]


def _assert_graceful(status, stderr, signum):
    assert status == 128 + signum, stderr
    assert "cleanup cut short" not in stderr


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
def test_signal_exits_with_blocked_prefetch_and_reaps_pool(signum, tmp_path):
    status, stdout, stderr = _run("prefetch", signum, tmp_path)
    _assert_graceful(status, stderr, signum)
    assert stdout == "buffered stdout"
    assert stderr == "buffered stderr"


@pytest.mark.parametrize("mode", ["log-lock", "db-lock"])
def test_signal_unwinds_main_thread_locks_and_drains_db(mode, tmp_path):
    status, _, stderr = _run(mode, signal.SIGTERM, tmp_path)
    _assert_graceful(status, stderr, signal.SIGTERM)
    _assert_db_row(tmp_path)


def test_signal_defers_until_queue_condition_handoff_finishes(tmp_path):
    status, stdout, stderr = _run("condition-handoff", signal.SIGTERM, tmp_path)
    _assert_graceful(status, stderr, signal.SIGTERM)
    assert stdout == "condition handoff deferred\n"
    _assert_db_row(tmp_path)


@pytest.mark.parametrize("attempt", range(20))
def test_external_sigterm_during_queue_logging(tmp_path, attempt):
    status, _, stderr = _run(
        "log-loop", signal.SIGTERM, tmp_path, signal_delay=0.01 + 0.001 * attempt
    )
    _assert_graceful(status, stderr, signal.SIGTERM)
    log = (tmp_path / "run.log").read_text()
    assert "training step" in log
    assert "ResourceManager cleanup complete" in log


def test_signal_in_weakref_callback_is_redelivered_and_drains_db(tmp_path):
    status, stdout, stderr = _run("weakref", signal.SIGTERM, tmp_path)
    _assert_graceful(status, stderr, signal.SIGTERM)
    assert stdout == "first exception swallowed\n"
    _assert_db_row(tmp_path)


@pytest.mark.parametrize("mode", ["ack-timeout", "cleanup-timeout"])
def test_watchdog_forces_exit_and_kills_worker_and_dashboard(mode, tmp_path):
    status, stdout, stderr = _run(mode, signal.SIGTERM, tmp_path)
    assert status == 143, stderr
    assert "cleanup cut short, queued writes may be lost" in stderr
    if mode == "ack-timeout":
        assert "shutdown acknowledgement deadline" in stderr
        assert stdout.count("shutdown swallowed") >= 2
    else:
        assert "cleanup deadline" in stderr
        assert stdout == "cleanup entered\n"


def test_second_signal_exits_during_cleanup(tmp_path):
    status, stdout, stderr = _run("second", signal.SIGINT, tmp_path)
    assert status == 143, stderr
    assert "second signal; cleanup cut short, queued writes may be lost" in stderr
    assert stdout == "cleanup entered\n"


def test_first_signal_during_normal_cleanup_finishes_that_cleanup(tmp_path):
    status, stdout, stderr = _run("already-cleaning", signal.SIGTERM, tmp_path)
    _assert_graceful(status, stderr, signal.SIGTERM)
    assert stdout == "cleanup entered\ncleanup finished\n"


def test_normal_cleanup_stops_dashboard(tmp_path):
    # The dashboard and its group must also stop on a successful, unsignaled run.
    status, _, stderr = _run("normal-dashboard", signal.SIGTERM, tmp_path)
    assert status == 0, stderr


def test_signal_handler_emits_no_log_records(tmp_path):
    status, stdout, stderr = _run("no-log", signal.SIGTERM, tmp_path)
    assert (status, stdout, stderr) == (143, "", "")


def test_energy_detection_pool_terminates_before_sigkill_escalation(tmp_path):
    status, _, stderr = _run("energy", signal.SIGTERM, tmp_path)
    _assert_graceful(status, stderr, signal.SIGTERM)


if __name__ == "__main__":
    _run_child(sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]))
