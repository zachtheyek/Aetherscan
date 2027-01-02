"""Exercise the production shutdown boundary with real POSIX signals and no TensorFlow."""

from __future__ import annotations

import contextlib
import dis
import faulthandler
import io
import logging
import logging.config
import multiprocessing
import os
import queue
import re
import select
import signal
import sqlite3
import subprocess
import sys
import threading
import time
import weakref
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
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
from aetherscan.manager import manager as manager_module
from aetherscan.manager.manager import (
    ShutdownRequested,
    block_shutdown_retry_for_children,
    init_shutdown_neutral_worker,
    pipeline_shutdown,
    plot_worker_context,
)
from aetherscan.round_data import RoundDataProducer

pytestmark = pytest.mark.skipif(os.name != "posix", reason="requires POSIX signals")

_PARKED_WAITS = {
    "park-futures": 3.0,
    "park-round": 3.0,
    "park-event": 3.0,
    "park-pool": 4.0,
    "park-join": 4.0,
    "park-queue": 4.0,
    "park-process-queue": 4.0,
    "park-reacquire": 4.0,
    "park-reacquire-rlock": 4.0,
    "park-start": 4.0,
}


def _ready_at_native_call(code, operation):
    def ready(frame, event, arg):
        if frame.f_code is code and event == "c_call" and arg.__name__ == operation:
            if code is threading.Condition.wait.__code__ and "saved_state" not in frame.f_locals:
                return  # Wait for the blocking acquire, after releasing the caller lock.
            sys.setprofile(None)
            os.write(1, b"ready\n")

    sys.setprofile(ready)


def _park_main_thread(mode, manager, tmp_path):
    if mode in {"park-futures", "park-round"}:
        init_db().write_training_stat("vae", "loss", 0.5)
    if mode == "park-process-queue":
        # Connection._recv uses a native read with the queue's receive lock held.
        from multiprocessing.connection import Connection  # noqa: PLC0415

        inbox = multiprocessing.Queue()
        _ready_at_native_call(Connection._recv.__code__, "read")
        inbox.get()
        return
    if mode == "park-join":
        thread = threading.Thread(target=time.sleep, args=(120,), daemon=True)
        thread.start()
        _ready_at_native_call(threading.Thread._wait_for_tstate_lock.__code__, "acquire")
        thread.join()
        return
    if mode == "park-start":
        _ready_at_native_call(threading.Condition.wait.__code__, "acquire")
        threading._start_new_thread = lambda *_: None
        threading.Thread(target=int).start()
        return
    if mode == "park-pool":
        result = _start_pool(manager, tmp_path, mode)
    if mode in {"park-reacquire", "park-reacquire-rlock"}:
        condition = threading.Event()._cond if mode == "park-reacquire" else threading.Condition()
        holder_done = threading.Event()

        def hold_mutex():
            with condition:
                time.sleep(1.5)
            holder_done.set()
            os.write(1, b"owner released lock\n")

        with condition:
            holder = threading.Thread(target=hold_mutex, daemon=True)
            holder.start()
            if mode == "park-reacquire":
                _ready_at_native_call(threading.Condition._acquire_restore.__code__, "acquire")
            else:
                _ready_at_native_call(threading.Condition.wait.__code__, "_acquire_restore")
            condition.wait(0.1)
        assert holder_done.wait(0.25), "lock owner failed to release its condition"
        holder.join()
        _wait_forever()

    _ready_at_native_call(threading.Condition.wait.__code__, "acquire")
    if mode == "park-futures":
        in_flight = {Future(): i for i in range(4)}
        while in_flight:
            done, _ = wait(in_flight, timeout=0.1, return_when=FIRST_COMPLETED)
            if not done:
                continue
    elif mode == "park-round":
        producer = SimpleNamespace(
            _condition=threading.Condition(), _results={}, _drainer_done=False, _process=None
        )
        RoundDataProducer.await_round(producer, 0)
    elif mode == "park-event":
        event = threading.Event()
        while not event.wait(0.1):
            pass
    elif mode == "park-pool":
        result.get()
    elif mode == "park-queue":
        queue.Queue().get()


def _slow_pool_initializer(pid_path):
    _restore_worker_sigterm()
    _pool_worker(pid_path)


def _signal_at_opcode(manager, action, code, offset, *, elapsed=2):
    """Deliver a real retry at a chosen opcode, forwarding the tracee's frame."""
    manager._signal_exit_status = 143
    manager._signal_received_at = time.monotonic() - elapsed
    retry = signal.getsignal(signal.SIGUSR2)
    seen = False

    def forward(signum, frame):
        # The trace callback is the interrupted frame during this test. Give
        # the handler the library frame it would see without instrumentation.
        retry(signum, frame.f_back)

    def interrupt(frame, event, arg):
        nonlocal seen
        if frame.f_code is code:
            frame.f_trace_opcodes = True
            if event == "opcode" and frame.f_lasti == offset:
                sys.settrace(None)
                seen = True
                signal.raise_signal(signal.SIGUSR2)
        return interrupt

    signal.signal(signal.SIGUSR2, forward)
    harness_frame = sys._getframe()
    # CPython 3.12 enables opcode tracing only if a frame requests it before settrace.
    harness_frame.f_trace_opcodes = True
    try:
        sys.settrace(interrupt)
        action()
    except ShutdownRequested as error:
        raise AssertionError(
            f"raised during {code.co_qualname if hasattr(code, 'co_qualname') else code.co_name} handoff"
        ) from error
    finally:
        sys.settrace(None)
        harness_frame.f_trace_opcodes = False
        signal.signal(signal.SIGUSR2, retry)
        manager._signal_exit_status = None
    assert seen, f"did not exercise {code.co_name}"


def _after_call(code, method):
    instructions = iter(dis.get_instructions(code))
    next(op for op in instructions if op.argval == method)
    next(op for op in instructions if op.opname.startswith("CALL"))
    return next(instructions).offset


def _exercise_leaf_handoff(manager, mode, tmp_path):
    condition = threading.Condition(threading.Lock())
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    log = logging.getLogger("test-handoff")
    log.setLevel(logging.INFO)
    log.addHandler(handler)
    record = logging.LogRecord(log.name, logging.INFO, __file__, 1, "record", (), None)

    def wait_with_lock():
        with condition:
            condition.wait(0)

    def use_mask():
        with block_shutdown_retry_for_children():
            pass

    def start_thread():
        worker = threading.Thread(target=int)
        worker.start()
        worker.join()

    cases = {
        "cond-enter": (threading.Condition.__enter__, "__enter__", wait_with_lock),
        "cond-exit": (threading.Condition.__exit__, None, wait_with_lock),
        "cond-release": (threading.Condition._release_save, "release", wait_with_lock),
        "cond-restore": (threading.Condition._acquire_restore, None, wait_with_lock),
        "cond-owned": (threading.Condition._is_owned, "acquire", condition._is_owned),
        "handler-acquire": (logging.Handler.acquire, "acquire", lambda: handler.handle(record)),
        "handler-release": (logging.Handler.release, None, lambda: handler.handle(record)),
        "handler-handle": (logging.Handler.handle, "acquire", lambda: handler.handle(record)),
        "stream-flush": (logging.StreamHandler.flush, "acquire", handler.flush),
        "stream-set": (
            logging.StreamHandler.setStream,
            "acquire",
            lambda: handler.setStream(io.StringIO()),
        ),
        "file-close": (
            logging.FileHandler.close,
            "acquire",
            lambda: logging.FileHandler(tmp_path / "handoff.log").close(),
        ),
        "is-enabled": (
            logging.Logger.isEnabledFor,
            "_acquireLock",
            lambda: log.isEnabledFor(logging.INFO),
        ),
        "logging-acquire": (
            logging._acquireLock,
            "acquire",
            lambda: log.isEnabledFor(logging.INFO),
        ),
        "logging-release": (logging._releaseLock, None, lambda: log.isEnabledFor(logging.INFO)),
        "logging-get-logger": (
            logging.Manager.getLogger,
            "_acquireLock",
            lambda: logging.getLogger("test-handoff.new"),
        ),
        "logging-add-handler": (
            logging.Logger.addHandler,
            "_acquireLock",
            lambda: log.addHandler(logging.NullHandler()),
        ),
        "logging-remove-handler": (
            logging.Logger.removeHandler,
            "_acquireLock",
            lambda: log.removeHandler(handler),
        ),
        "logging-clear-cache": (
            logging.Manager._clear_cache,
            "_acquireLock",
            lambda: log.setLevel(logging.WARNING),
        ),
        "logging-add-handler-ref": (
            logging._addHandlerRef,
            "_acquireLock",
            logging.NullHandler,
        ),
        "logging-dict-config": (
            logging.config.DictConfigurator.configure,
            "_acquireLock",
            lambda: logging.config.dictConfig({"version": 1, "incremental": True}),
        ),
        "thread-start": (threading.Event.wait, None, start_thread),
        "child-mask": (block_shutdown_retry_for_children.__wrapped__, "pthread_sigmask", use_mask),
    }
    function, method, action = cases[mode]
    code = function.__code__
    offset = (
        _after_call(code, method)
        if method is not None
        else next(op.offset for op in dis.get_instructions(code) if op.opname != "RESUME")
    )
    _signal_at_opcode(
        manager, action, code, offset, elapsed=0.2 if mode in {"thread-start", "child-mask"} else 2
    )
    assert not logging._lock._is_owned()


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
    if mode == "heartbeat":
        config.manager.signal_cleanup_timeout = 1
        manager_module._CLEANUP_HEARTBEAT_DELAY = 0.05
        manager_module._CLEANUP_HEARTBEAT_INTERVAL = 0.15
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

    try:
        if method == "forkserver":
            context = plot_worker_context()
            assert context.get_start_method() == "forkserver"
        else:
            context = multiprocessing.get_context(method)
    except PermissionError as exc:
        if method != "forkserver":
            raise
        os.write(1, f"forkserver startup unavailable: {exc}\n".encode())
        return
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
    if mode in _PARKED_WAITS:
        _park_main_thread(mode, manager, tmp_path)
        raise AssertionError("parked wait returned without shutdown")
    if mode.startswith("handoff-"):
        _exercise_leaf_handoff(manager, mode.removeprefix("handoff-"), tmp_path)
        return
    if mode.startswith("thread-worker-"):
        result = Future()

        def bootstrap():
            try:
                _exercise_worker_bootstrap(manager, mode.removeprefix("thread-worker-"))
            except BaseException as error:
                result.set_exception(error)
            else:
                result.set_result(None)

        threading.Thread(target=bootstrap, daemon=True).start()
        result.result(timeout=20)
        return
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
    elif mode in {"after-condition-release", "after-saved-state"}:
        condition = threading.Condition(threading.Lock())
        code = threading.Condition.wait.__code__
        instructions = list(dis.get_instructions(code))
        save = next(i for i, op in enumerate(instructions) if op.argval == "saved_state")
        offset = instructions[save + (mode == "after-saved-state")].offset

        def wait_with_lock():
            with condition:
                condition.wait(0.1)

        _signal_at_opcode(manager, wait_with_lock, code, offset)
        if mode == "after-saved-state":
            # The native RLock restore shares the wait frame. On systems where
            # its acquire defers OS signals itself, inject at the call boundary.
            condition = threading.Condition()
            restore = next(
                i for i, op in enumerate(instructions) if op.argval == "_acquire_restore"
            )
            call = next(op.offset for op in instructions[restore:] if op.opname.startswith("CALL"))
            _signal_at_opcode(manager, wait_with_lock, code, call)
        os.write(1, b"release handoff deferred\n")
        signal.raise_signal(signum)
    elif mode == "exception-restore":
        condition = threading.Condition()
        code = threading.Condition.wait.__code__
        instructions = list(dis.get_instructions(code))
        _, restore = (i for i, op in enumerate(instructions) if op.argval == "_acquire_restore")
        call = next(op.offset for op in instructions[restore:] if op.opname.startswith("CALL"))

        class BrokenTimeout:
            def __gt__(self, other):
                raise ValueError("enter exception-path restore")

        def wait_with_error():
            try:
                with condition:
                    condition.wait(BrokenTimeout())
            except ValueError as error:
                assert str(error) == "enter exception-path restore"
            else:
                raise AssertionError("wait did not enter the exception path")

        _signal_at_opcode(manager, wait_with_error, code, call)
        os.write(1, b"exception restore deferred\n")
        signal.raise_signal(signum)
    elif mode == "pool-registration":
        from aetherscan.manager import manager as manager_module  # noqa: PLC0415

        pid_path = tmp_path / "worker.pid"
        original = manager_module.ManagedPool

        def before_registration(*args, **kwargs):
            deadline = time.monotonic() + 5
            while not pid_path.exists():
                assert time.monotonic() < deadline
                time.sleep(0.01)
            os.write(1, b"ready\n")
            time.sleep(120)
            return original(*args, **kwargs)

        manager_module.ManagedPool = before_registration
        manager.create_pool(1, initializer=_slow_pool_initializer, initargs=(pid_path,))
    elif mode == "unhandled-retry":
        sends = []
        two_sends = threading.Event()

        def record_retry(*_):
            sends.append(time.monotonic())
            if len(sends) == 2:
                two_sends.set()

        signal.pthread_kill = record_retry

        def request_at_handoff(frame, event, arg):
            if frame.f_code is threading.Condition.__enter__.__code__ and event == "return":
                sys.setprofile(None)
                signal.raise_signal(signum)

        condition = threading.Condition()
        sys.setprofile(request_at_handoff)
        with condition:
            assert two_sends.wait(timeout=5), "watchdog did not retry an unhandled delivery"
        os.write(1, repr(sends).encode())
        raise ShutdownRequested(128 + signum)
    elif mode == "replaced-shutdown":

        @contextlib.contextmanager
        def fail_during_unwind():
            try:
                yield
            finally:
                raise RuntimeError("replacement error")

        original_cleanup = manager.cleanup_all

        def cleanup():
            assert threading.current_thread() is threading.main_thread()
            assert manager._cleanup_window is not None
            os.write(1, b"main-thread cleanup\n")
            original_cleanup()

        manager.cleanup_all = cleanup
        with fail_during_unwind():
            signal.raise_signal(signum)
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
            os.write(1, b"producer shutdown started\n")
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
    elif mode in {"cleanup-timeout", "second", "heartbeat"}:

        def block_cleanup():
            os.write(1, b"cleanup entered\n")
            _wait_forever()

        manager._cleanup_resources = block_cleanup
        signal.raise_signal(signum)
    elif mode == "duplicate-signals":

        def wait_for_parent():
            os.write(1, b"cleanup entered\n")
            while not (tmp_path / "finish-cleanup").exists():
                time.sleep(0.01)

        manager._cleanup_resources = wait_for_parent
        os.write(1, b"ready\n")
        _wait_forever()
    elif mode == "second-deferred":
        condition = threading.Condition(threading.Lock())
        retry_handler = signal.getsignal(signal.SIGUSR2)

        def observe_retry(number, frame):
            retry_handler(number, frame)
            os.write(1, b"internal retry deferred\n")

        def request_while_contended():
            with condition:
                time.sleep(0.3)  # The main thread timed out and is now reacquiring.
                os.kill(os.getpid(), signum)
                time.sleep(120)

        signal.signal(signal.SIGUSR2, observe_retry)
        with condition:
            threading.Thread(target=request_while_contended, daemon=True).start()
            condition.wait(0.1)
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
        logging.basicConfig(level=logging.INFO, format="LOGGED:%(message)s", force=True)
        logging.info("test logging active")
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
    # A process that has exited can be reported as a zombie or as "dead" before it
    # disappears. Read as alive, the second state failed a lane after the first had ended
    # the wait below (#649). Keep in step with round_data._EXITED_STATUSES.
    with contextlib.suppress(psutil.NoSuchProcess):
        return psutil.Process(pid).status() not in (psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD)
    return False


def _run(mode, signum, tmp_path, *, signal_delay=0, timeout=20, followups=()):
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
            if mode in {
                *_PARKED_WAITS,
                "pool-registration",
                "log-loop",
                "second",
                "second-deferred",
                "idle-usr2",
            }:
                assert select.select([proc.stdout], [], [], 25)[0], "child did not become ready"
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
                    os.kill(proc.pid, signal.SIGTERM)
            elif mode == "duplicate-signals":
                assert select.select([proc.stdout], [], [], 25)[0], "child did not become ready"
                assert proc.stdout.readline() == "ready\n"
                signaled_at = time.monotonic()
                os.kill(proc.pid, signum)
                assert select.select([proc.stdout], [], [], 5)[0], "cleanup did not start"
                prefix = proc.stdout.readline()
                assert prefix == "cleanup entered\n"
                for delay, followup in followups:
                    time.sleep(max(0, signaled_at + delay - time.monotonic()))
                    with contextlib.suppress(ProcessLookupError):
                        os.kill(proc.pid, followup)
                if len(followups) == 1:
                    time.sleep(0.1)
                    (tmp_path / "finish-cleanup").touch()
            elif mode == "energy":
                deadline = time.monotonic() + 15
                while not (tmp_path / "worker.pid").exists():
                    assert time.monotonic() < deadline, "energy detection worker did not start"
                    assert proc.poll() is None
                    time.sleep(0.01)
                signaled_at = time.monotonic()
                proc.send_signal(signal.SIGTERM)
            stdout, stderr = proc.communicate(timeout=timeout)
            if mode in _PARKED_WAITS:
                elapsed = time.monotonic() - signaled_at
                assert elapsed < _PARKED_WAITS[mode], stderr
                if mode == "park-start":
                    assert elapsed > 0.7, "thread startup protection was skipped"
            if mode in {"energy", "second", "second-deferred"}:
                # Energy workers must still exit before the 12s terminate timeout.
                assert time.monotonic() - signaled_at < 11, stderr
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


@pytest.mark.parametrize("mode", _PARKED_WAITS)
def test_external_signal_while_parked(mode, tmp_path):
    status, stdout, stderr = _run(mode, signal.SIGTERM, tmp_path, signal_delay=0.03, timeout=7)
    _assert_graceful(status, stderr, signal.SIGTERM)
    if mode in {"park-futures", "park-round"}:
        _assert_db_row(tmp_path)
    if mode in {"park-reacquire", "park-reacquire-rlock"}:
        assert stdout == "ready\nowner released lock\n"
        assert "RuntimeError" not in stderr


@pytest.mark.parametrize("mode", ["after-condition-release", "after-saved-state"])
def test_signal_defers_in_exact_condition_release_window(mode, tmp_path):
    status, stdout, stderr = _run(mode, signal.SIGTERM, tmp_path, timeout=10)
    _assert_graceful(status, stderr, signal.SIGTERM)
    assert stdout == "release handoff deferred\n"
    assert "RuntimeError" not in stderr


def test_signal_defers_during_exception_path_condition_restore(tmp_path):
    status, stdout, stderr = _run("exception-restore", signal.SIGTERM, tmp_path, timeout=10)
    _assert_graceful(status, stderr, signal.SIGTERM)
    assert stdout == "exception restore deferred\n"


@pytest.mark.parametrize(
    "handoff",
    [
        "cond-enter",
        "cond-exit",
        "cond-release",
        "cond-restore",
        "cond-owned",
        "handler-acquire",
        "handler-release",
        "handler-handle",
        "stream-flush",
        "stream-set",
        "file-close",
        "is-enabled",
        "logging-acquire",
        "logging-release",
        "thread-start",
        "child-mask",
    ],
)
def test_signal_does_not_unwind_protected_handoff(handoff, tmp_path):
    if handoff == "is-enabled":
        assert "_acquireLock" in logging.Logger.isEnabledFor.__code__.co_names, (
            "Logger.isEnabledFor changed its logging-lock acquisition"
        )
    status, _, stderr = _run(f"handoff-{handoff}", signal.SIGTERM, tmp_path, timeout=10)
    assert status == 0, stderr


@pytest.mark.skipif(not hasattr(logging, "_acquireLock"), reason="requires logging._acquireLock")
@pytest.mark.parametrize(
    "caller",
    [
        "get-logger",
        "add-handler",
        "remove-handler",
        "clear-cache",
        "add-handler-ref",
        "dict-config",
    ],
)
def test_signal_keeps_logging_module_lock_balanced(caller, tmp_path):
    status, _, stderr = _run(f"handoff-logging-{caller}", signal.SIGTERM, tmp_path, timeout=10)
    assert status == 0, stderr


def test_logging_lock_caller_scan_handles_interpreters_without_helper(monkeypatch):
    monkeypatch.setattr(manager_module, "logging", SimpleNamespace())
    assert not manager_module._logging_lock_callers()


def test_unacknowledged_retry_is_rate_limited(tmp_path):
    status, stdout, stderr = _run("unhandled-retry", signal.SIGTERM, tmp_path, timeout=10)
    _assert_graceful(status, stderr, signal.SIGTERM)
    assert stdout, stderr
    sends = [float(value) for value in stdout.strip("[]").split(", ")]
    assert len(sends) >= 2
    assert all(second - first >= 0.95 for first, second in zip(sends, sends[1:], strict=False))


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
def test_replaced_shutdown_is_logged_and_keeps_signal_status(signum, tmp_path):
    status, stdout, stderr = _run("replaced-shutdown", signum, tmp_path)
    _assert_graceful(status, stderr, signum)
    assert stdout == "main-thread cleanup\n"
    assert stderr.count("Error while unwinding shutdown") == 1
    assert stderr.count("RuntimeError: replacement error") == 1


def test_signal_between_pool_creation_and_registration_reaps_worker(tmp_path):
    status, _, stderr = _run("pool-registration", signal.SIGTERM, tmp_path, timeout=5)
    _assert_graceful(status, stderr, signal.SIGTERM)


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


def test_redelivery_interrupts_slow_producer_join_during_unwind(tmp_path):
    status, stdout, stderr = _run("slow-unwind", signal.SIGTERM, tmp_path)
    _assert_graceful(status, stderr, signal.SIGTERM)
    assert stdout == "producer shutdown started\n"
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


def test_child_sweep_spares_resource_tracker(monkeypatch):
    killed = []
    monkeypatch.setattr(manager_module.os, "kill", lambda pid, _: killed.append(pid))
    monkeypatch.setattr(
        manager_module.psutil, "Process", lambda: SimpleNamespace(children=lambda **_: [])
    )
    monkeypatch.setattr(
        manager_module.resource_tracker, "_resource_tracker", SimpleNamespace(_pid=42)
    )
    manager = SimpleNamespace(_dashboard_pgid=None)
    manager_module.ResourceManager._kill_run_children(manager, {42, 43})
    assert killed == [43]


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
    status, stdout, stderr = _run("second", signal.SIGINT, tmp_path, signal_delay=1.5)
    assert status == 143, stderr
    assert "second signal; cleanup cut short, queued writes may be lost" in stderr
    assert stdout == "cleanup entered\n"


def test_external_second_sigterm_forces_exit_while_retry_is_deferred(tmp_path):
    status, stdout, stderr = _run("second-deferred", signal.SIGTERM, tmp_path, signal_delay=1.5)
    assert status == 143, stderr
    assert stdout.startswith("internal retry deferred\n")
    assert "second signal; cleanup cut short, queued writes may be lost" in stderr


@pytest.mark.parametrize("first", [signal.SIGINT, signal.SIGTERM])
def test_external_duplicate_signal_keeps_first_shutdown_request(first, tmp_path):
    status, stdout, stderr = _run(
        "duplicate-signals", first, tmp_path, followups=((0.05, signal.SIGINT),), timeout=5
    )
    _assert_graceful(status, stderr, first)
    assert stdout == "cleanup entered\n"


def test_external_third_signal_forces_exit_after_grace(tmp_path):
    status, stdout, stderr = _run(
        "duplicate-signals",
        signal.SIGINT,
        tmp_path,
        followups=((0.05, signal.SIGINT), (1.5, signal.SIGTERM)),
        timeout=5,
    )
    assert status == 143, stderr
    assert stdout == "cleanup entered\n"
    assert "second signal; cleanup cut short" in stderr


def test_external_sigusr2_does_not_start_shutdown(tmp_path):
    status, stdout, _ = _run("idle-usr2", signal.SIGUSR2, tmp_path)
    assert (status, stdout) == (0, "ready\nstill running\n")


@pytest.mark.parametrize("method", ["fork", "spawn", "forkserver"])
def test_workers_ignore_sigusr2(method, tmp_path):
    status, stdout, stderr = _run(f"worker-{method}", signal.SIGUSR2, tmp_path)
    assert status == 0, stderr
    if stdout.startswith("forkserver startup unavailable:"):
        pytest.skip(stdout.strip())


@pytest.mark.parametrize("method", ["fork", "spawn", "forkserver"])
def test_workers_created_off_main_thread_ignore_sigusr2(method, tmp_path):
    status, stdout, stderr = _run(f"thread-worker-{method}", signal.SIGUSR2, tmp_path, timeout=25)
    assert status == 0, stderr
    if stdout.startswith("forkserver startup unavailable:"):
        pytest.skip(stdout.strip())


def test_cleanup_watchdog_reports_progress_to_stderr(tmp_path):
    status, _, stderr = _run("heartbeat", signal.SIGTERM, tmp_path)
    assert status == 143
    messages = [line for line in stderr.splitlines() if "cleanup running for" in line]
    assert len(messages) >= 2, stderr
    assert all(
        "budget 1s" in line and manager_module._FORCE_EXIT_NOTICE in line for line in messages
    )
    assert "cleanup deadline; cleanup cut short" in stderr


def test_first_signal_during_normal_cleanup_finishes_that_cleanup(tmp_path):
    status, stdout, stderr = _run("already-cleaning", signal.SIGTERM, tmp_path)
    _assert_graceful(status, stderr, signal.SIGTERM)
    assert stdout == "cleanup entered\ncleanup finished\n"


@pytest.mark.parametrize(
    ("status", "alive"),
    [
        (psutil.STATUS_RUNNING, True),
        (psutil.STATUS_SLEEPING, True),
        (psutil.STATUS_ZOMBIE, False),
        (psutil.STATUS_DEAD, False),
    ],
    ids=["running", "sleeping", "zombie", "dead"],
)
def test_is_alive_counts_an_exited_process_as_gone(monkeypatch, status, alive):
    # A process that has exited can be reported as a zombie or as dead (#649).
    monkeypatch.setattr(psutil, "Process", lambda pid: SimpleNamespace(status=lambda: status))
    assert _is_alive(1) is alive


@pytest.mark.parametrize("missing_at", ["lookup", "status"])
def test_is_alive_counts_a_vanished_process_as_gone(monkeypatch, missing_at):
    # The process can go before it is looked up, or between the lookup and the status read.
    def gone(*_):
        raise psutil.NoSuchProcess(1)

    found = SimpleNamespace(status=gone)
    monkeypatch.setattr(psutil, "Process", gone if missing_at == "lookup" else lambda pid: found)
    assert _is_alive(1) is False


def test_normal_cleanup_stops_dashboard(tmp_path):
    # The dashboard and its group must also stop on a successful, unsignaled run.
    status, _, stderr = _run("normal-dashboard", signal.SIGTERM, tmp_path)
    assert status == 0, stderr


def test_signal_handler_emits_no_log_records(tmp_path):
    status, stdout, stderr = _run("no-log", signal.SIGTERM, tmp_path)
    assert (status, stdout) == (143, "")
    baseline, acknowledgement = [line for line in stderr.splitlines() if line.startswith("LOGGED:")]
    assert baseline == "LOGGED:test logging active"
    assert re.fullmatch(
        re.escape("LOGGED:SIGTERM received. Cleanup started (budget ")
        + r"\d+"
        + re.escape(
            "s). A second SIGINT or SIGTERM more than 1 second after the first forces exit "
            "and can lose queued writes."
        ),
        acknowledgement,
    )


def test_energy_detection_pool_terminates_before_sigkill_escalation(tmp_path):
    status, _, stderr = _run("energy", signal.SIGTERM, tmp_path)
    _assert_graceful(status, stderr, signal.SIGTERM)


def test_condition_wait_windows_exist_on_this_interpreter():
    # One window after the lock is released and one per restoring finally block.
    windows = manager_module._condition_wait_handoffs()
    assert len(windows) >= 2
    assert all(len(window) > 0 for window in windows)


def test_unknown_condition_wait_bytecode_degrades_to_no_windows(monkeypatch):
    # A new interpreter must not break the import; the windows are simply absent.
    monkeypatch.setattr(manager_module.dis, "get_instructions", lambda code: iter(()))
    assert manager_module._condition_wait_handoffs() == ()


def test_condition_wait_window_without_receiver_takes_fallback(monkeypatch):
    for prefix in ((), ("self",)):
        instructions = [
            SimpleNamespace(argval=arg, opname="LOAD_FAST", offset=i)
            for i, arg in enumerate((*prefix, "_acquire_restore", "_release_save", "timeout"))
        ]
        instructions.append(
            SimpleNamespace(argval=None, opname="POP_TOP", offset=len(instructions))
        )
        with monkeypatch.context() as patch:
            patch.setattr(
                manager_module.dis, "get_instructions", lambda code, ops=instructions: iter(ops)
            )
            assert manager_module._condition_wait_handoffs() == ()


@pytest.mark.parametrize(
    ("owner", "names"),
    [
        (
            threading.Condition,
            ("__enter__", "__exit__", "_release_save", "_acquire_restore", "_is_owned"),
        ),
        (logging.Handler, ("acquire", "release", "handle")),
        (logging.StreamHandler, ("flush", "setStream")),
        (logging.FileHandler, ("close",)),
    ],
)
def test_lock_frames_exist_on_this_interpreter(owner, names):
    for name in names:
        code = getattr(getattr(owner, name, None), "__code__", None)
        assert code in manager_module._LOCK_FRAMES, (
            f"missing protection for {owner.__name__}.{name}"
        )


def test_stack_protected_frames_exist_on_this_interpreter():
    assert threading.Thread.start.__code__ in manager_module._REDELIVERY_PROTECTED_STACK
    assert (
        block_shutdown_retry_for_children.__wrapped__.__code__
        in manager_module._REDELIVERY_PROTECTED_STACK
    )
    assert manager_module._frame_codes(
        (threading.Thread, "_missing_helper"), (threading.Thread, "start")
    ) == (threading.Thread.start.__code__,)


def test_logging_lock_callers_exist_on_this_interpreter():
    assert logging.Logger.isEnabledFor.__code__ in manager_module._LOGGING_LOCK_CALLERS, (
        "logging lock caller discovery no longer covers Logger.isEnabledFor"
    )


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


def test_managed_pool_workers_leave_sigterm_to_the_kernel():
    """Every managed pool starts its workers through this wrapper, also with no initializer
    of their own: a forked worker must not keep the main process's Python-level handler,
    which a thread about to sleep on the task queue's lock can lose (#524)."""
    before = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGUSR2)}
    signal.signal(signal.SIGTERM, lambda signum, frame: None)  # what a fork inherits
    try:
        init_shutdown_neutral_worker(None)
        assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL
        assert signal.getsignal(signal.SIGUSR2) is signal.SIG_IGN
    finally:
        for sig, handler in before.items():
            # getsignal() gives None for a handler that was not set from Python.
            signal.signal(sig, handler if handler is not None else signal.SIG_DFL)
