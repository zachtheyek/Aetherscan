"""Real POSIX signal delivery without importing TensorFlow."""

from __future__ import annotations

import contextlib
import logging
import multiprocessing
import os
import signal
import sqlite3
import subprocess
import sys
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import psutil
import pytest

from aetherscan.config import init_config
from aetherscan.db import init_db
from aetherscan.manager import init_manager
from aetherscan.manager import manager as manager_module

pytestmark = pytest.mark.skipif(os.name != "posix", reason="requires POSIX signals")


@pytest.fixture(autouse=True)
def aetherscan_isolated_env(tmp_path, monkeypatch):
    # All singletons live in the child. The suite fixture imports the TensorFlow monitor.
    for name in ("DATA", "MODEL", "OUTPUT"):
        path = tmp_path / name.lower()
        path.mkdir()
        monkeypatch.setenv(f"AETHERSCAN_{name}_PATH", str(path))


def _pool_worker(pid_file):
    pid_path = Path(pid_file)
    started_path = pid_path.with_suffix(".starting")
    started_path.write_text(str(os.getpid()))
    started_path.replace(pid_path)
    time.sleep(60)


def _wait_for_pool_result(result, waiting):
    waiting.set()
    result.get()


def _run_child(mode, signum, pid_file):
    multiprocessing.set_start_method("fork")
    init_config()
    manager = init_manager()

    if mode == "pool":
        pool = manager.create_pool(n_processes=1, initializer=_restore_worker_sigterm)
        result = pool.apply_async(_pool_worker, (pid_file,))
        deadline = time.monotonic() + 5
        while not Path(pid_file).exists():
            assert time.monotonic() < deadline, "pool task did not start"
            time.sleep(0.01)
        with ThreadPoolExecutor(max_workers=1) as executor:
            waiting = threading.Event()
            executor.submit(_wait_for_pool_result, result, waiting)
            assert waiting.wait(timeout=5)
            sys.stdout.write("buffered stdout")
            sys.stderr.write("buffered stderr")
            os.kill(os.getpid(), signum)
    elif mode == "no-log":
        # Only records emitted in the handler itself would reach this sink.
        manager.cleanup_all = lambda: None
        logging.basicConfig(level=logging.INFO, force=True)
        os.kill(os.getpid(), signum)
    elif mode == "weakref":
        config = manager.config
        config.db.write_interval = 60
        db = init_db()
        db.write_training_stat("vae", "loss", 0.5)

        class Referent:
            pass

        referent = Referent()
        reference = weakref.ref(referent, lambda _: signal.raise_signal(signum))
        del referent
        assert reference() is None
    elif mode == "already-cleaning":

        def finish_cleanup():
            os.write(1, b"cleanup entered\n")
            signal.raise_signal(signum)
            os.write(1, b"cleanup finished\n")

        manager._cleanup_resources = finish_cleanup
        manager.cleanup_all()
    else:
        started = threading.Event()

        def block_cleanup():
            os.write(1, b"cleanup entered\n")
            started.set()
            threading.Event().wait()

        manager.cleanup_all = block_cleanup
        if mode == "watchdog":
            manager_module.SIGNAL_CLEANUP_TIMEOUT = 0.5
        else:

            def send_second_signal():
                if started.wait(timeout=5):
                    os.kill(os.getpid(), signal.SIGTERM)

            threading.Thread(target=send_second_signal, daemon=True).start()
        os.kill(os.getpid(), signum)
    raise AssertionError("signal handler returned")


def _restore_worker_sigterm():
    # This test pool has no production initializer to replace the inherited PID guard.
    signal.signal(signal.SIGTERM, signal.SIG_DFL)


def _run(mode, signum, tmp_path):
    pid_file = tmp_path / "worker.pid"
    source_dir = str(Path(__file__).resolve().parents[2] / "src")
    env = {**os.environ, "PYTHONPATH": source_dir}
    with subprocess.Popen(
        [sys.executable, __file__, mode, str(int(signum)), str(pid_file)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    ) as proc:
        try:
            stdout, stderr = proc.communicate(timeout=10)
            if pid_file.exists():
                pid = int(pid_file.read_text())
                assert not psutil.pid_exists(pid), f"pool worker {pid} survived"
        finally:
            # End the isolated process group if a regression leaves anything running.
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
        return proc.returncode, stdout, stderr


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
def test_signal_exits_with_blocked_prefetch_and_reaps_pool(signum, tmp_path):
    status, stdout, stderr = _run("pool", signum, tmp_path)
    assert status == 128 + signum, stderr
    assert stdout == "buffered stdout"
    assert stderr == "buffered stderr"


def test_second_signal_exits_during_cleanup(tmp_path):
    status, stdout, stderr = _run("second", signal.SIGINT, tmp_path)
    assert status == 143, stderr
    assert stdout == "cleanup entered\n"


def test_first_signal_during_normal_cleanup_finishes_that_cleanup(tmp_path):
    status, stdout, stderr = _run("already-cleaning", signal.SIGTERM, tmp_path)
    assert status == 143, stderr
    assert stdout == "cleanup entered\ncleanup finished\n"


def test_watchdog_exits_when_cleanup_blocks(tmp_path):
    status, stdout, stderr = _run("watchdog", signal.SIGTERM, tmp_path)
    assert status == 143, stderr
    assert stdout == "cleanup entered\n"


def test_signal_handler_emits_no_log_records(tmp_path):
    status, stdout, stderr = _run("no-log", signal.SIGTERM, tmp_path)
    assert stderr == ""
    assert stdout == ""
    assert status == 143


def test_signal_in_weakref_callback_drains_db_and_exits(tmp_path):
    status, _, stderr = _run("weakref", signal.SIGTERM, tmp_path)
    assert status == 143, stderr
    db_path = next((tmp_path / "output").rglob("*.db"))
    with contextlib.closing(sqlite3.connect(db_path)) as conn:
        assert conn.execute("SELECT value FROM training_stats").fetchall() == [(0.5,)]


if __name__ == "__main__":
    _run_child(sys.argv[1], int(sys.argv[2]), sys.argv[3])
