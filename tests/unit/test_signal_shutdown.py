"""Exercise the production shutdown boundary with real POSIX signals and no TensorFlow."""

from __future__ import annotations

import contextlib
import faulthandler
import io
import logging
import multiprocessing
import os
import queue
import select
import signal
import sqlite3
import subprocess
import sys
import threading
import time
import weakref
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from logging.handlers import QueueListener
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest

from aetherscan.config import init_config
from aetherscan.dashboard_launcher import _terminate
from aetherscan.db import init_db
from aetherscan.logger.logger import ShutdownSafeQueueHandler
from aetherscan.manager import init_manager
from aetherscan.manager.manager import (
    ShutdownRequested,
    block_shutdown_retry_for_children,
    init_shutdown_neutral_worker,
    pipeline_shutdown,
)
from aetherscan.round_data import RoundDataProducer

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
    if mode in {"log-loop", "condition-handoff", "log-loop-deferred"}:
        config.manager.signal_cleanup_timeout = 8

    if mode.startswith("retry-"):
        # The probe catches each retry itself. A failing assertion should surface
        # as a test error, without the command boundary translating its exit code.
        _stress_signal_redelivery(init_manager(), mode)
        return

    with pipeline_shutdown():
        manager = init_manager()
        _exercise_shutdown(manager, mode, signum, tmp_path)


def _probe_worker_sigusr2():
    ignored = signal.getsignal(signal.SIGUSR2) == signal.SIG_IGN
    masked = signal.SIGUSR2 in signal.pthread_sigmask(signal.SIG_BLOCK, set())
    os.kill(os.getpid(), signal.SIGUSR2)
    return ignored, masked


def _exercise_worker_bootstrap(manager, method):
    if method == "fork":
        from aetherscan.preprocessing import _init_plain_worker  # noqa: PLC0415

        pool = manager.create_pool(1, initializer=_init_plain_worker)
        assert pool.apply_async(_probe_worker_sigusr2).get(timeout=10) == (True, True)
        return

    context = multiprocessing.get_context(method)
    if method == "forkserver":
        context.set_forkserver_preload([])
    with ProcessPoolExecutor(
        max_workers=1,
        mp_context=context,
        initializer=init_shutdown_neutral_worker,
        initargs=(None,),
    ) as executor:
        try:
            with block_shutdown_retry_for_children():
                result = executor.submit(_probe_worker_sigusr2)
        except PermissionError as exc:
            if method != "forkserver":
                raise
            os.write(1, f"forkserver startup unavailable: {exc}\n".encode())
            return
        assert result.result(timeout=10) == (True, True)


def _exercise_shutdown(manager, mode, signum, tmp_path):
    if mode.startswith("worker-"):
        _exercise_worker_bootstrap(manager, mode.removeprefix("worker-"))
        return

    if mode in {"prefetch", "log-lock", "db-lock", "energy"}:
        result = _start_pool(manager, tmp_path, mode)
    if mode in {"db-lock", "log-lock", "weakref", "condition-handoff", "slow-unwind"}:
        db = init_db()
        db.write_training_stat("vae", "loss", 0.5)
    if mode in {"ack-timeout", "cleanup-timeout", "second", "second-deferred"}:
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
    if mode in {"ack-timeout", "cleanup-timeout", "second", "second-deferred", "normal-dashboard"}:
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
        # Unlike an asynchronously injected exception, SIGUSR2 wakes this syscall.
        time.sleep(120)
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
    elif mode == "slow-unwind":
        child = multiprocessing.Process(target=time.sleep, args=(1.8,))
        child.start()
        manager.register_process(child, "slow test producer")
        (tmp_path / "worker.pid").write_text(str(child.pid))
        pidfile = tmp_path / "producer-state"
        pidfile.write_text(str(child.pid))
        producer = SimpleNamespace(
            _process=child,
            _request_queue=queue.SimpleQueue(),
            _drainer=None,
            _log_relay=None,
            _pidfile=pidfile,
        )
        try:
            signal.raise_signal(signum)
        finally:
            RoundDataProducer.shutdown(producer)
            assert producer._process is None and not pidfile.exists()
            os.write(1, b"producer shutdown finished\n")
            _wait_forever()  # Only a re-delivery can get the main thread past this unwind.
    elif mode == "tracker":
        try:
            shm = manager.create_shared_memory(1024, "forced-exit test segment")
        except PermissionError as exc:
            os.write(1, f"shared memory unavailable: {exc}\n".encode())
            return
        os.write(1, f"{shm.name}\n".encode())
        manager._force_signal_exit(128 + signum, b"tracker test")
    elif mode in {"cleanup-timeout", "second"}:

        def block_cleanup():
            os.write(1, b"cleanup entered\n")
            _wait_forever()

        manager._cleanup_resources = block_cleanup
        signal.raise_signal(signum)
    elif mode == "second-deferred":
        condition = threading.Condition()
        retry_handler = signal.getsignal(signal.SIGUSR2)

        def observe_retry(number, frame):
            retry_handler(number, frame)
            os.write(1, b"internal retry deferred\n")

        def defer_first_signal(frame, event, arg):
            if event == "return" and frame.f_code is threading.Condition.__enter__.__code__:
                sys.setprofile(None)
                signal.raise_signal(signum)
                _wait_forever()

        signal.signal(signal.SIGUSR2, observe_retry)
        sys.setprofile(defer_first_signal)
        with condition:
            pass
    elif mode == "idle-usr2":
        os.write(1, b"ready\n")
        deadline = time.monotonic() + 10
        while not (tmp_path / "usr2-sent").exists():
            assert time.monotonic() < deadline
            time.sleep(0.01)
        assert manager._signal_exit_status is None
        os.write(1, b"still running\n")
        return
    elif mode in {"log-loop", "log-loop-deferred"}:
        handler = _start_queue_logging(manager, tmp_path)
        log = logging.getLogger(__name__)
        log.info("training step")
        if mode == "log-loop-deferred":
            # Keep a logging frame on the stack while inner records go to the real
            # queue handler, and land SIGTERM in the queue condition's handoff.
            def interrupt_at_handoff(frame, event, arg):
                if (
                    event == "return"
                    and frame.f_code is threading.Condition.__enter__.__code__
                    and frame.f_locals.get("self") is handler.queue._notempty
                ):
                    sys.setprofile(None)
                    signal.raise_signal(signum)
                    os.write(1, b"SIGTERM deferred in the logging queue handoff\n")

            def log_inside_filter(record):
                log.removeFilter(log_inside_filter)
                sys.setprofile(interrupt_at_handoff)
                while True:
                    log.info("training step")

            log.addFilter(log_inside_filter)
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


def _stress_signal_redelivery(manager, mode):
    """Drive the production retry handler with actual SIGUSR2 deliveries."""
    sys.setswitchinterval(0.0005)
    main_id = threading.get_ident()
    armed = False
    deferred = 0
    deferred_starts = 0
    interrupted = ""
    retry_handler = signal.getsignal(signal.SIGUSR2)
    manager._signal_exit_status = 143
    manager._signal_received_at = time.monotonic()

    def observe_retry(signum, frame):
        nonlocal armed, deferred, deferred_starts, interrupted
        # The probe adds a Python frame before the real handler. Give that
        # frame the same re-entrancy protection as the production handler.
        caller = frame
        while caller is not None:
            if caller.f_code is observe_retry.__code__:
                return
            caller = caller.f_back
        assert threading.get_ident() == main_id
        if not armed:
            return
        armed = False
        try:
            retry_handler(signum, frame)
        except ShutdownRequested:
            interrupted = (
                f"{frame.f_globals.get('__name__')}.{frame.f_code.co_name}:{frame.f_lineno}"
            )
            raise
        deferred += 1
        if mode == "retry-thread":
            while frame is not None:
                if frame.f_code is threading.Thread.start.__code__:
                    deferred_starts += 1
                    break
                frame = frame.f_back
        armed = True

    def retry_unraisable(error):
        nonlocal armed
        if isinstance(error.exc_value, ShutdownRequested):
            armed = True
        else:
            sys.__unraisablehook__(error)

    def resend():
        while True:
            time.sleep(0.0003 + (time.perf_counter_ns() % 700) / 1e6)
            if armed:
                signal.pthread_kill(main_id, signal.SIGUSR2)

    work_queue = queue.Queue()
    sink = io.StringIO()
    handler = logging.StreamHandler(sink)
    log = logging.getLogger("signal-redelivery-test")
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False
    signal.signal(signal.SIGUSR2, observe_retry)
    # Re-arm when a weakref callback discards the raise. Otherwise let it
    # reach the outer try before sending more signals into the same unwind.
    sys.unraisablehook = retry_unraisable
    threading.Thread(target=resend, daemon=True).start()
    attempts = 250 if mode == "retry-thread" else 2000
    for attempt in range(attempts):
        try:
            armed = True
            while True:
                if mode == "retry-q":
                    work_queue.put(1)
                    work_queue.get()
                elif mode == "retry-thread":
                    thread = threading.Thread(target=lambda: None, daemon=True)
                    thread.start()
                    thread.join()
                    time.sleep(0.0003)
                else:
                    log.info("training step")
                # Give the sampler application frames between successive library calls,
                # so 2,000 successful deliveries also finish on a loaded CI worker.
                for _ in range(48):
                    pass
        except ShutdownRequested:
            pass

        assert not work_queue.mutex.locked(), (
            f"queue mutex leaked on retry {attempt + 1} in {interrupted}"
        )
        assert not handler.lock._is_owned(), (
            f"handler lock leaked on retry {attempt + 1} in {interrupted}"
        )
        if not work_queue.empty():
            work_queue.get_nowait()
        sink.seek(0)
        sink.truncate()
    assert deferred > 0, "no samples landed in standard-library code"
    if mode == "retry-thread":
        assert deferred_starts > 0, "no deliveries landed inside Thread.start()"
    manager._signal_exit_status = None  # The probe has accounted for all retries.
    os.write(1, f"{attempts} deliveries, zero leaked locks\n".encode())


def _is_alive(pid):
    with contextlib.suppress(psutil.NoSuchProcess):
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    return False


def _run(mode, signum, tmp_path, *, signal_delay=0, timeout=20):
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
        started_at = time.monotonic()
        signaled_at = None
        try:
            prefix = ""
            if mode in {"log-loop", "second", "second-deferred", "idle-usr2"}:
                assert select.select([proc.stdout], [], [], 15)[0], "child did not become ready"
                prefix = proc.stdout.readline()
                expected = {
                    "second": "cleanup entered\n",
                    "second-deferred": "internal retry deferred\n",
                }.get(mode, "ready\n")
                assert prefix == expected
                if signal_delay:
                    time.sleep(signal_delay)
                signaled_at = time.monotonic()
                if mode == "idle-usr2":
                    proc.send_signal(signal.SIGUSR2)
                    (tmp_path / "usr2-sent").touch()
                else:
                    proc.send_signal(signal.SIGTERM)
            elif mode == "energy":
                deadline = time.monotonic() + 15
                while not (tmp_path / "worker.pid").exists():
                    assert time.monotonic() < deadline, "energy detection worker did not start"
                    assert proc.poll() is None
                    time.sleep(0.01)
                signaled_at = time.monotonic()
                proc.send_signal(signal.SIGTERM)
            stdout, stderr = proc.communicate(timeout=timeout)
            if mode in {"energy", "second", "second-deferred"}:
                assert time.monotonic() - signaled_at < 8, stderr
            for path in tmp_path.glob("*.pid"):
                pid = int(path.read_text())
                deadline = time.monotonic() + 3
                while _is_alive(pid) and time.monotonic() < deadline:
                    time.sleep(0.02)
                assert not _is_alive(pid), f"{path.stem} {pid} survived"
            return proc.returncode, prefix + stdout, stderr
        except (AssertionError, subprocess.TimeoutExpired) as exc:
            now = time.monotonic()
            elapsed = f"child elapsed {now - started_at:.2f}s, returncode={proc.poll()}"
            if signaled_at is not None:
                elapsed += f", signal sent {now - signaled_at:.2f}s ago"
            stack_path = tmp_path / "child-stacks.txt"
            stacks = stack_path.read_text() if stack_path.exists() else "No stack dump was saved."
            output = ""
            if isinstance(exc, subprocess.TimeoutExpired):
                output = (exc.stdout or b"")[-2000:].decode(errors="replace")
                output += (exc.stderr or b"")[-2000:].decode(errors="replace")
            raise AssertionError(f"{exc}\n{elapsed}\n{output}\n{stack_path}\n{stacks}") from None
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
    if status != 143 or "cleanup cut short" in stderr:
        stacks = (tmp_path / "child-stacks.txt").read_text()
        pytest.fail(f"logger exited {status}\n{stderr[-2000:]}\n{stacks}", pytrace=False)
    log = (tmp_path / "run.log").read_text()
    assert "training step" in log
    assert "ResourceManager cleanup complete" in log


def test_queue_logging_recovers_from_deferred_sigterm(tmp_path):
    status, stdout, stderr = _run("log-loop-deferred", signal.SIGTERM, tmp_path, timeout=8)
    _assert_graceful(status, stderr, signal.SIGTERM)
    assert stdout == "SIGTERM deferred in the logging queue handoff\n"
    assert "ResourceManager cleanup complete" in (tmp_path / "run.log").read_text()


def test_signal_in_weakref_callback_is_redelivered_and_drains_db(tmp_path):
    status, stdout, stderr = _run("weakref", signal.SIGTERM, tmp_path)
    _assert_graceful(status, stderr, signal.SIGTERM)
    assert stdout == "first exception swallowed\n"
    _assert_db_row(tmp_path)


@pytest.mark.parametrize("mode", ["retry-log", "retry-q", "retry-thread"])
def test_signal_redelivery_does_not_leak_stdlib_locks_or_stall(mode, tmp_path):
    timeout = 60 if mode == "retry-thread" else 180
    status, stdout, stderr = _run(mode, signal.SIGTERM, tmp_path, timeout=timeout)
    assert status == 0, stderr + (tmp_path / "child-stacks.txt").read_text()
    expected = 250 if mode == "retry-thread" else 2000
    assert stdout == f"{expected} deliveries, zero leaked locks\n"


def test_redelivery_waits_for_slow_producer_shutdown_during_unwind(tmp_path):
    status, stdout, stderr = _run("slow-unwind", signal.SIGTERM, tmp_path)
    _assert_graceful(status, stderr, signal.SIGTERM)
    assert stdout == "producer shutdown finished\n"
    _assert_db_row(tmp_path)


def test_resource_tracker_unlinks_shared_memory_after_forced_exit(tmp_path):
    status, stdout, stderr = _run("tracker", signal.SIGTERM, tmp_path)
    if status == 0 and stdout.startswith("shared memory unavailable:"):
        pytest.skip(stdout.strip())
    assert status == 143, stderr
    assert "tracker test; cleanup cut short" in stderr
    # communicate() also waits for the tracker to close its inherited stderr.
    try:
        leaked = SharedMemory(name=stdout.strip())
    except FileNotFoundError:
        return
    try:
        leaked.unlink()
    finally:
        leaked.close()
    pytest.fail(f"shared memory {stdout.strip()} survived the forced exit")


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


def test_external_second_sigterm_forces_exit_while_retry_is_deferred(tmp_path):
    status, stdout, stderr = _run("second-deferred", signal.SIGTERM, tmp_path)
    assert status == 143, stderr
    assert stdout.startswith("internal retry deferred\n")
    assert "second signal; cleanup cut short, queued writes may be lost" in stderr


def test_external_sigusr2_does_not_start_shutdown(tmp_path):
    status, stdout, stderr = _run("idle-usr2", signal.SIGUSR2, tmp_path)
    assert (status, stdout, stderr) == (0, "ready\nstill running\n", "")


@pytest.mark.parametrize("method", ["fork", "spawn", "forkserver"])
def test_workers_ignore_sigusr2(method, tmp_path):
    status, stdout, stderr = _run(f"worker-{method}", signal.SIGUSR2, tmp_path)
    assert status == 0, stderr
    if stdout.startswith("forkserver startup unavailable:"):
        pytest.skip(stdout.strip())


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
    workdir = Path(sys.argv[3])
    with (workdir / "child-stacks.txt").open("w") as stack_file:
        stop_dumping = threading.Event()

        def dump_stacks():
            # Take diagnostic snapshots with the GIL. On CPython 3.10 the
            # native dump_traceback_later timer can race with frame teardown.
            while not stop_dumping.wait(3):
                faulthandler.dump_traceback(file=stack_file)

        faulthandler.enable(file=stack_file)
        diagnostic = threading.Thread(target=dump_stacks, daemon=True)
        diagnostic.start()
        try:
            _run_child(sys.argv[1], int(sys.argv[2]), workdir)
        finally:
            stop_dumping.set()
            diagnostic.join()
            faulthandler.disable()
