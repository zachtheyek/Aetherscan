# BUG: sometimes cleanup_all hangs (is it cuz of slack logger)?
"""
Resource manager for Aetherscan Pipeline
Centralizes orchestration of all system resources -- including multiprocessing pools, shared memory,
and background threads (e.g. database, monitor, logger)
"""

from __future__ import annotations

import _thread
import atexit
import contextlib
import dis
import logging
import logging.config
import logging.handlers
import multiprocessing
import os
import signal
import sys
import threading
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import Pool, forkserver, resource_tracker
from multiprocessing.connection import wait
from multiprocessing.shared_memory import SharedMemory
from types import CodeType, FrameType, FunctionType

import psutil

from aetherscan.config import ManagerConfig, get_config
from aetherscan.logger import get_logger

logger = logging.getLogger(__name__)


class ShutdownRequested(BaseException):
    """Unwind to the pipeline's main-thread shutdown boundary."""


@contextlib.contextmanager
def block_shutdown_retry_for_children():
    """Defer main-thread SIGUSR2 retries during startup and pass a blocked mask to new children."""
    previous_mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGUSR2})
    try:
        yield
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, previous_mask)


def plot_worker_context():
    """Return the forkserver context for plot workers, its server started under the mask.

    A forkserver child inherits the SERVER's signal mask, which is fixed when the server
    starts. Starting it here with SIGUSR2 blocked gives every plot worker a blocked mask
    whichever call site, and whichever thread, uses the forkserver first. The preload is
    empty so that the server does not import the pipeline's main module (TensorFlow).
    """
    ctx = multiprocessing.get_context("forkserver")
    ctx.set_forkserver_preload([])
    with block_shutdown_retry_for_children():
        forkserver.ensure_running()
    return ctx


@contextlib.contextmanager
def plot_worker_pool(
    max_workers: int, *, name: str, initializer: Callable | None = None, initargs: tuple = ()
):
    """Run plot jobs in a forkserver executor with bounded shutdown on failure."""
    manager = get_manager()
    config = manager.config if manager is not None else get_config()
    settings = config.manager if config is not None else ManagerConfig()
    executor = ProcessPoolExecutor(
        max_workers=max_workers,
        mp_context=plot_worker_context(),
        initializer=init_shutdown_neutral_worker,
        initargs=(initializer, *initargs),
    )
    # Stopping a pool needs the executor's own worker handles, which are private before
    # Python 3.14 (see _ManagedPlotPool.stop). An interpreter without them must say so here,
    # not leave workers behind at the first interrupted run.
    private = ("_shutdown_lock", "_shutdown_thread", "_executor_manager_thread", "_call_queue")
    if not (
        isinstance(getattr(executor, "_processes", None), Mapping)
        and all(hasattr(executor, attr) for attr in private)
    ):
        executor.shutdown(wait=False, cancel_futures=True)
        raise RuntimeError(
            f"Plot worker pools need ProcessPoolExecutor._processes and {', '.join(private)}, "
            "which this Python does not have"
        )

    managed = _ManagedPlotPool(executor, name, settings.pool_terminate_timeout)
    try:
        if manager is not None:
            manager._register_plot_pool(managed)
        logger.info(f"Created plot pool '{name}' with {max_workers} worker(s)")
        yield executor
        managed.finish()
    except BaseException:
        try:
            with block_shutdown_retry_for_children():
                managed.stop()
        except ShutdownRequested:
            # A retry delivered on unmasking must not replace the original exception.
            pass
        except Exception as error:
            logger.warning(f"Error stopping plot pool '{name}': {error}")
        raise
    finally:
        # A stop that was cut short (a shutdown request can land in the middle of it) stays
        # registered, so that the manager's cleanup finishes it.
        if manager is not None and managed.closed:
            manager._unregister_plot_pool(managed)


class _ManagedPlotPool:
    def __init__(self, executor: ProcessPoolExecutor, name: str, timeout: float):
        self.executor = executor
        self.name = name
        self.timeout = timeout
        self._lock = threading.Lock()
        self._closed = False
        self._stopping: tuple | None = None

    @property
    def closed(self) -> bool:
        return self._closed

    def finish(self):
        """Wait for the submitted work. Public executor API only: this is every normal run."""
        with self._lock:
            if self._closed:
                return
        try:
            # Not under the lock: a stop from another thread must be able to cut the wait short.
            self.executor.shutdown(wait=True)
        except AttributeError:
            # The executor's shutdown reads its own attributes twice, and a stop from another
            # thread clears them in between (it is not written to be called from two threads).
            # That stop has the pool now; without one, the error is somebody else's.
            with self._lock:
                if self._stopping is None:
                    raise
            return
        with self._lock:
            self._closed = True

    def stop(self):
        """Cancel queued work and end the workers within the configured time.

        Can be called again after an interruption: the worker handles are taken once and kept
        until every step has run, because the executor forgets them at its own shutdown.
        """
        with self._lock:
            if self._closed:
                return
            executor = self.executor
            if self._stopping is None:
                with executor._shutdown_lock:
                    # Private handles, taken before shutdown clears the mapping (None once a
                    # finish has completed: nothing is left to stop then). The public Python
                    # 3.14 stop methods clear it too, so they cannot escalate a prior stop.
                    workers = tuple((executor._processes or {}).values())
                    thread = executor._executor_manager_thread
                    executor._shutdown_thread = True  # No new workers after the snapshot.
                    call_queue = executor._call_queue
                    if call_queue is not None:
                        # Older executors can otherwise join a feeder with no remaining readers.
                        call_queue.cancel_join_thread()
                self._stopping = (workers, thread)
                logger.info(f"Terminating plot pool '{self.name}'")
            workers, thread = self._stopping
            executor.shutdown(wait=False, cancel_futures=True)

            for worker in workers:
                # A worker that has exited is skipped: its PID may already belong to
                # another process.
                if worker.is_alive():
                    worker.terminate()
            deadline = time.monotonic() + self.timeout
            survivors = [
                worker
                for worker in workers
                if not wait([worker.sentinel], max(0, deadline - time.monotonic()))
            ]
            for worker in survivors:
                worker.kill()
            deadline = time.monotonic() + 1.0
            for worker in survivors:
                worker.join(max(0, deadline - time.monotonic()))
            if thread is not None:
                # Best effort. On Python 3.10 to 3.12 this returns at once when an exception
                # from a signal handler interrupted an earlier join of the same thread (the
                # thread object is then marked as finished); the workers are gone either way.
                thread.join(max(0, deadline - time.monotonic()))
            self._closed = True


_CONDITION_WAIT = threading.Condition.wait.__code__


def _condition_wait_handoffs() -> tuple[range, ...]:
    # The acquired caller lock is absent from _release_save until the wait's
    # try begins, and again while its finally restores it. Built-in RLock
    # helpers run in the Condition.wait frame. Compute the offsets once, as
    # the 3.10 block stack and 3.11+ exception table use different bytecode.
    try:
        instructions = list(dis.get_instructions(_CONDITION_WAIT))
        release = next(i for i, op in enumerate(instructions) if op.argval == "_release_save")
        start = instructions[release + 1].offset  # PRECALL or CALL, including inline caches
        end = next(op.offset for op in instructions[release:] if op.argval == "timeout")
        handoffs = [range(start, end)]
        for i, op in enumerate(instructions):
            if op.argval == "_acquire_restore":
                start = i - 1  # LOAD_FAST self
                if start < 1:
                    raise IndexError("missing condition restore prelude")
                if instructions[start - 1].opname == "PUSH_EXC_INFO":
                    start -= 1
                end = next(op.offset for op in instructions[i:] if op.opname == "POP_TOP")
                handoffs.append(range(instructions[start].offset, end))
    except (StopIteration, IndexError):
        # NOTE: An interpreter whose Condition.wait has another shape gets no windows, so the
        # module still imports and a parked wait stays interruptible. What is lost is the
        # protection of the few instructions around the lock handoff; the shutdown tests fail
        # on such an interpreter, which is how a new Python version shows up here.
        return ()
    return tuple(handoffs)


_CONDITION_WAIT_HANDOFFS = _condition_wait_handoffs()
_LOCKING_MODULES = ("logging", "threading", "queue", "concurrent.futures", "multiprocessing")
_REDELIVERY_INTERVAL = 1.0
_REDELIVERY_RETRY_INTERVAL = 0.02
_SECOND_SIGNAL_GRACE = 1.0
_REDELIVERY_STDLIB_GRACE = 0.1
_REDELIVERY_PROTECTED_MAX = 1.0
_CLEANUP_HEARTBEAT_DELAY = 10.0
_CLEANUP_HEARTBEAT_INTERVAL = 30.0
_FORCE_EXIT_NOTICE = (
    f"A second SIGINT or SIGTERM more than {_SECOND_SIGNAL_GRACE:g} "
    f"{'second' if _SECOND_SIGNAL_GRACE == 1 else 'seconds'} after the first forces exit "
    "and can lose queued writes."
)


def _frame_codes(*members: tuple[object, str]) -> tuple[CodeType, ...]:
    """Keep available protections when an interpreter changes a private helper."""
    return tuple(
        code
        for owner, name in members
        if isinstance(code := getattr(getattr(owner, name, None), "__code__", None), CodeType)
    )


_REDELIVERY_PROTECTED_STACK = _frame_codes(
    # Let thread startup finish installing its bookkeeping before unwinding.
    (threading.Thread, "start"),
    (block_shutdown_retry_for_children, "__wrapped__"),
)
_LOCK_FRAMES = _frame_codes(
    (threading.Condition, "__enter__"),
    (threading.Condition, "__exit__"),
    (threading.Condition, "_release_save"),
    (threading.Condition, "_acquire_restore"),
    (threading.Condition, "_is_owned"),
    (logging.Handler, "acquire"),
    (logging.Handler, "release"),
    (logging.Handler, "handle"),
    (logging.StreamHandler, "flush"),
    (logging.StreamHandler, "setStream"),
    (logging.FileHandler, "close"),
)


def _logging_lock_callers() -> frozenset[CodeType]:
    if not hasattr(logging, "_acquireLock"):
        return frozenset()

    pending = []
    for module in (logging, logging.config, logging.handlers):
        members = [
            value for value in vars(module).values() if isinstance(value, (type, FunctionType))
        ]
        while members:
            member = members.pop()
            if isinstance(member, (classmethod, staticmethod)):
                member = member.__func__
            if getattr(member, "__module__", None) != module.__name__:
                continue
            if isinstance(member, type):
                members.extend(vars(member).values())
            elif isinstance(member, FunctionType):
                pending.append(member.__code__)

    callers = set()
    while pending:
        code = pending.pop()
        if "_acquireLock" in code.co_names:
            callers.add(code)
        pending.extend(value for value in code.co_consts if isinstance(value, CodeType))
    return frozenset(callers)


_LOGGING_LOCK_CALLERS = _logging_lock_callers()


def _stack_has_code(frame: FrameType | None, codes: tuple) -> bool:
    while frame is not None:
        if frame.f_code in codes:
            return True
        frame = frame.f_back
    return False


def _in_redelivery_handoff(frame: FrameType | None) -> bool:
    # Handler.handle acquires before entering its try/finally. Check these
    # logging operations by active frame so an outer logging call
    # cannot indefinitely shield its callback from shutdown.
    return frame is not None and (
        frame.f_code in _LOCK_FRAMES
        or frame.f_code in _LOGGING_LOCK_CALLERS
        or (
            frame.f_code is _CONDITION_WAIT
            and any(frame.f_lasti in window for window in _CONDITION_WAIT_HANDOFFS)
        )
        or (
            frame.f_globals is vars(logging)
            and frame.f_code.co_name in {"_acquireLock", "_releaseLock"}
        )
    )


def _in_stdlib_locking_code(frame: FrameType | None) -> bool:
    while frame is not None:
        module = frame.f_globals.get("__name__", "")
        for prefix in _LOCKING_MODULES:
            if module == prefix or module.startswith(prefix + "."):
                return True
        frame = frame.f_back
    return False


def init_shutdown_neutral_worker(initializer, *initargs):
    """Keep internal shutdown retries inert in a multiprocessing worker, and leave SIGTERM to
    the kernel: every managed pool starts its workers through here, so none of them keeps the
    main process's Python-level handler, whatever its own initializer does (#524)."""
    signal.signal(signal.SIGUSR2, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    if initializer is not None:
        initializer(*initargs)


@dataclass
class ResourceStats:
    """Statistics about managed resources"""

    pools_active: int = 0
    pools_closed: int = 0
    processes_active: int = 0
    processes_closed: int = 0
    shared_memories_active: int = 0
    shared_memories_cleaned: int = 0
    total_memory_freed_gb: float = 0.0
    cleanup_time_seconds: float = 0.0


def _reap_process_subtree(pid: int | None) -> None:
    """Best-effort kill of every live descendant of `pid`. A process that is SIGKILLed (or
    crashed before its own SIGTERM handler ran) gets no chance to reap its children (e.g. the
    producer's pool workers), which would otherwise survive as orphans. Descendants of a
    process that already died have reparented to init and can no longer be found through its
    PID — the producer's own parent-death watch (round_data._producer_main) covers those."""
    if pid is None:
        return
    with contextlib.suppress(Exception):
        for child in psutil.Process(pid).children(recursive=True):
            with contextlib.suppress(psutil.NoSuchProcess):
                child.kill()


@dataclass
class ManagedProcess:
    """Wrapper for a tracked multiprocessing.Process (e.g. the RoundDataProducer)"""

    process: multiprocessing.Process
    name: str
    created_at: float
    closed: bool = False

    def close(self, timeout):
        """Close the process with terminate -> join -> kill escalation (mirrors ManagedPool.close)"""
        if self.closed:
            return

        try:
            if self.process.is_alive():
                logger.info(f"Terminating process '{self.name}' (PID {self.process.pid})")

                # SIGTERM first: the process's handler gets a chance to clean up (e.g. the
                # producer kills its own pool workers before dying)
                self.process.terminate()
                self.process.join(timeout)

                if self.process.is_alive():
                    logger.warning(f"Process '{self.name}' survived SIGTERM, escalating to SIGKILL")
                    # SIGKILL gives the process no chance to reap its own children (e.g. the
                    # producer's pool workers), so kill any survivors in its subtree first —
                    # otherwise they'd be orphaned and keep running
                    _reap_process_subtree(self.process.pid)
                    self.process.kill()
                    self.process.join(timeout)

                    if self.process.is_alive():
                        # Surviving SIGKILL is extremely rare (uninterruptible sleep state 'D').
                        # Log and proceed — the OS will clean up on exit
                        logger.error(
                            f"Process '{self.name}' survived SIGKILL (uninterruptible state?)"
                        )
            else:
                # Already dead on entry (e.g. it crashed before its own SIGTERM handler could
                # terminate its pool) — the cleanup-ordering rationale ("processes before
                # SHM") assumes the subtree is gone, so reap any children still findable
                # rather than silently marking closed
                _reap_process_subtree(self.process.pid)

            self.closed = True
            logger.info(f"Process '{self.name}' closed")

        except Exception as e:
            logger.warning(f"Error terminating process '{self.name}': {e}")
            # Same subtree sweep as the normal escalation path: a bare kill() here would
            # orphan the process's children
            with contextlib.suppress(Exception):
                _reap_process_subtree(self.process.pid)
                self.process.kill()
            self.closed = True


@dataclass
class ManagedPool:
    """Wrapper for tracked multiprocessing Pool"""

    pool: Pool
    name: str
    created_at: float
    process_count: int
    closed: bool = False

    def close(self, timeout):
        """Close the pool with terminate-or-fail policy"""
        if self.closed:
            return

        try:
            logger.info(f"Terminating pool '{self.name}'")

            # NOTE: does terminating instead of closing lead to any issues with corrupted db writes?
            # Forcefully kill all running processes & clear internal job queues with pool.terminate()
            # Then, wait for parent to finish handling dead processes, and exit & close the pool
            # with pool.join()
            # Note, less forceful alternative is to use self.pool.close()
            # Which stops accepting new jobs, but lets running processes finish current job queue
            # Don't use both! Better to "terminate or fail". Inconsistent states are worse than leaks
            # We wrap both terminate() and join() in daemon threads with timeout as a defensive
            # measure against blocking on exit or hanging indefinitely
            # If the thread timeout is exceeded, force-kill surviving workers

            # Send SIGTERM to workers
            terminate_thread = threading.Thread(target=self.pool.terminate, daemon=True)
            terminate_thread.start()
            terminate_thread.join(timeout=timeout)

            if terminate_thread.is_alive():
                logger.warning(f"Pool '{self.name}' terminate() timed out, escalating to SIGKILL")
                self._force_kill_workers()
                # NOTE: 0.1 seems arbitrary & can potentially add latency to shutdown. is there a more precise wall we can use?
                time.sleep(0.1)  # Brief wait for SIGKILL to take effect

            # Join to reap processes & clean up Pool internals
            # Should be fast if workers are dead (either from SIGTERM or SIGKILL)
            join_thread = threading.Thread(target=self.pool.join, daemon=True)
            join_thread.start()
            join_thread.join(timeout=timeout)

            if join_thread.is_alive():
                # join() hanging after workers should be dead indicates Pool internal thread issues
                # (feeder thread, result handler) - SIGKILL on workers won't help here, so just log
                # a warning & move on
                logger.warning(
                    f"Pool '{self.name}' join() timed out (Pool internal threads may be stuck)"
                )

            # Verify workers are gone
            if self._check_alive():
                logger.warning(f"Pool '{self.name}' workers still alive, forcing SIGKILL")
                self._force_kill_workers()
                # NOTE: 0.1 seems arbitrary & can potentially add latency to shutdown. is there a more precise wall we can use?
                time.sleep(0.1)  # Brief wait for SIGKILL to take effect

                # Verify again after SIGKILL
                if self._check_alive():
                    # Workers surviving SIGKILL is extremely rare (only possible with
                    # uninterruptible sleep state 'D'). Log and proceed -- OS will clean up on exit
                    # NOTE: will self.closed = True on repeated failure lead to downstream issues?
                    logger.error(
                        f"Pool '{self.name}' workers survived SIGKILL (uninterruptible state?)"
                    )

            self.closed = True
            logger.info(f"Pool '{self.name}' closed ({self.process_count} processes)")

        except Exception as e:
            logger.warning(f"Error terminating pool '{self.name}': {e}")
            # Still try to force-kill on error, If it fails, let the OS clean up on exit
            with contextlib.suppress(Exception):
                self._force_kill_workers()
                # NOTE: 0.1 seems arbitrary & can potentially add latency to shutdown. is there a more precise wall we can use?
                time.sleep(0.1)  # Brief wait for SIGKILL to take effect
                # NOTE: should we add _check_alive() & error logging after failed SIGKILL?
                # NOTE: will self.closed = True on repeated failure lead to downstream issues?
            self.closed = True

    def _check_alive(self):
        """Check if any worker processes are still alive"""
        try:
            return any(p.is_alive() for p in getattr(self.pool, "_pool", []))
        except Exception as e:
            logger.info(f"_check_alive(): unable to inspect pool '{self.name}': {e}")
            logger.info(f"Assuming pool '{self.name}' is gone and no remaining workers alive")
            # NOTE: is there a more precise way to differentiate pool already destroyed vs internal state corrupted?
            return False  # pool already destroyed or internal state corrupted

    def _force_kill_workers(self):
        """Force-kill all worker processes with SIGKILL"""
        killed_any = False

        # Method 1: Via pool._pool attribute
        try:
            for worker in getattr(self.pool, "_pool", []):
                if worker.is_alive():
                    pid = worker.pid
                    try:
                        process = psutil.Process(pid)
                        process.kill()  # SIGKILL - cannot be ignored
                        logger.info(f"Force-killed worker PID {pid}")
                        killed_any = True
                    except psutil.NoSuchProcess:
                        pass  # Already dead
                    except Exception as e:
                        logger.warning(f"Failed to kill worker PID {pid}: {e}")
        except Exception as e:
            logger.warning(f"Error accessing pool._pool: {e}")

            # Method 2: Fallback - find & kill all child processes via psutil
            # Useful for when getattr(self.pool, "_pool", []) raises an Exception, of if _pool is
            # in an inconsistent state during cleanup
            # Note, method 2 kills ALL child processes, not just the workers belonging to a specific
            # Pool. This is acceptable in our current implementation, since pool closures either
            # happen sequentially (PreProc Pool is opened & closed before DataGen, etc.), or
            # indiscriminately during cleanup (atexit, SIGINT, SIGTERM, etc.).
            # However, in the case where we have multiple long-lived pools or workers, and SIGTERM
            # is escalated to SIGKILL, and pool._pool attribution fails, that innocent workers may
            # be killed by accident. If this becomes an issue in the future, simply comment out
            # method 2 and let the OS clean up on process exit
            # Note, could alternatively try tracking worker PIDs by Pool proactively, though this
            # requires architectural changes that aren't worth the time rn

            # logger.info("Attempting fallback: killing ALL child processes directly")
            # try:
            #     current = psutil.Process(os.getpid())
            #     children = current.children(recursive=True)
            #
            #     if not children:
            #         logger.info("No child processes found")
            #         return
            #
            #     for child in children:
            #         try:
            #             if child.is_running():
            #                 child.kill()
            #                 logger.info(f"Force-killed child process PID {child.pid}")
            #                 killed_any = True
            #         except psutil.NoSuchProcess:
            #             pass  # Already terminated
            #         except Exception as child_error:
            #             logger.warning(f"Failed to kill child PID {child.pid}: {child_error}")
            # except Exception as fallback_error:
            #     logger.error(f"Fallback force-kill failed: {fallback_error}")

        if not killed_any:
            logger.info("No workers force-killed")


@dataclass
class ManagedSharedMemory:
    """Wrapper for tracked shared memory"""

    shm: SharedMemory
    name: str  # NOTE: this should just be self.shm.name?
    created_at: float
    size_gb: float
    closed: bool = False

    def close(self):
        """Close and unlink shared memory"""
        if self.closed:
            return

        try:
            logger.info(f"Closing shared memory '{self.shm.name}'")
            # Detach current process's reference to shared memory object
            # Importantly, shm.close() doesn't remove the shared memory from the system
            # It just closes the file descriptor / memory mapping in the current process
            # Other processes with references to this shared memory can continue using it
            self.shm.close()
        except Exception as e:
            logger.warning(f"Error closing '{self.shm.name}': {e}")

        try:
            logger.info(f"Unlinking shared memory '{self.shm.name}'")
            # Remove shared memory object from system namespace
            # Once all processes close their handles, the OS reclaims the memory
            self.shm.unlink()
        except FileNotFoundError:
            pass  # Already unlinked by another process
        except Exception as e:
            logger.warning(f"Error unlinking '{self.shm.name}': {e}")

        # Verify after attempting both close() and unlink()
        if not self._check_unlinked():
            raise RuntimeError(f"Shared memory '{self.shm.name}' still exists after cleanup")

        self.closed = True
        logger.info(f"Shared memory '{self.shm.name}' cleaned ({self.size_gb:.2f} GB)")

    def _check_unlinked(self):
        """Check if shared memory can still be reattached to by name"""
        try:
            test_shm = SharedMemory(name=self.name)
            test_shm.close()
            return False  # Reattached successfully, shared memory object still exists
        except FileNotFoundError:
            return True  # Successfully unlinked
        except Exception as e:
            logger.info(f"_check_unlinked(): unable to inspect shared memory'{self.name}': {e}")
            logger.info(f"Assuming shared memory '{self.name}' didn't close properly")
            return False  # Assume unexpected failure = close() didn't run properly


class ResourceManager:
    """
    Resource manager for centralized tracking & cleanup
    Handles multiprocessing pools, shared memory, and background threads
    """

    _instance = None  # Stores singleton instance
    _signal_exit_status: int | None = None
    _cleanup_ready = False
    _lock = threading.Lock()  # Ensures thread safety on object initialization

    # __new__ allocates the object in memory (constructor at the object-creation level)
    # __init__ initializes the object's attributes after it's created
    # since __new__ is called before __init__ every time we instantiate a class,
    # by overriding __new__, we can short-circuit object creation entirely, and control whether a
    # new instance is created, or just return the existing instance
    def __new__(cls):
        # Double-checked locking pattern:
        # First check if _instance is None, without lock (for performance)
        if cls._instance is None:
            # If None, acquire the lock to serialize the initialization path,
            # preventing race conditions (2 threads violating singleton semantics)
            with cls._lock:
                # Check if _instance is None again inside the lock
                # (since multiple threads can be calling simultaneously)
                if cls._instance is None:
                    # If still None, only then we construct the singleton instance
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False  # Mark as not initialized (for __init__)
        # Return the same instance for all subsequent constructor calls
        return cls._instance

    def __init__(self):
        """Initialize manager"""
        # Note, __init__ is triggered every time the class's constructor is called,
        # even if __new__ returned the existing singleton instance
        # Hence, we use the _initialized flag to make sure __init__ only runs once
        if self._initialized:
            return

        self._initialized = True
        self.config = get_config()
        if self.config is None:
            raise ValueError("get_config() returned None")

        self._main_process_pid = os.getpid()
        self._main_thread_id = threading.main_thread().ident
        self._cleanup_executed = False
        self._cleanup_lock = threading.Lock()
        self._signal_received_at = 0.0
        self._signal_delivery = (0.0, 0.0)  # last handled, next retry due
        self._cleanup_window: tuple[float, float] | None = None

        # NOTE: should these be strong or weak references? import weakref ...
        # Track resources
        self._pools: list[ManagedPool] = []
        self._plot_pools: set[_ManagedPlotPool] = set()
        self._processes: list[ManagedProcess] = []
        self._shared_memories: list[ManagedSharedMemory] = []

        # Track threads
        self._db = None
        self._logger = None
        self._monitor = None
        self._stop_dashboard: Callable[[], None] | None = None
        self._dashboard_pgid: int | None = None

        # Track statistics
        self.stats = ResourceStats()

        # Register cleanup handlers
        self._cleanup_ready = True
        self._register_cleanup_handlers()

        logger.info(f"ResourceManager initialized (PID: {self._main_process_pid})")
        logger.info(f"  Pools active: {self.stats.pools_active}")
        logger.info(f"  Shared memories active: {self.stats.shared_memories_active}")

    @classmethod
    def _reset(cls):
        """
        Teardown hook for thread-safe singleton
        Resets the manager instance to None

        WARNING: Only use for testing or restarting the application
        Calling this while the manager is active will cause issues.
        Do NOT call this method unless you know what you're doing
        """
        # Acquire lock to prevent race conditions
        with cls._lock:
            # Discard the singleton instance by removing the global reference
            # Guarantees the next constructor call will produce a fresh instance
            # Note, resources held by the old instance will remain alive unless explicitly closed beforehand
            cls._instance = None
            logger.info("Manager singleton instance reset")
            logger.info(
                "Note that resource cleanup has not been triggered, and will still run as expected on exit."
            )

    def _register_cleanup_handlers(self):
        """Register atexit and signal handlers for cleanup"""
        # Register cleanup handler to fire on system exit
        atexit.register(self.cleanup_all)

        # Register signal handlers to fire on interruptions and terminations
        self._install_signal_handlers()

        logger.info("Cleanup handlers registered")

    def _install_signal_handlers(self):
        signal.signal(signal.SIGUSR2, self._signal_handler)  # Internal shutdown retry
        signal.signal(signal.SIGINT, self._signal_handler)  # Ctrl+C
        signal.signal(signal.SIGTERM, self._signal_handler)  # kill/docker stop

    def set_dashboard_cleanup(self, stop_dashboard: Callable[[], None], *, pgid: int):
        """Bring dashboard teardown under the manager's shutdown deadline."""
        self._dashboard_pgid = pgid
        self._stop_dashboard = stop_dashboard

    def _signal_handler(self, signum, frame):
        """Request main-thread shutdown without acquiring application locks."""
        if os.getpid() != self._main_process_pid:
            return

        now = time.monotonic()
        if signum == signal.SIGUSR2:
            status = self._signal_exit_status
            if status is None or _stack_has_code(
                frame, (ResourceManager._signal_handler.__code__,)
            ):
                return
        else:
            status = 128 + signum
            if self._signal_exit_status is not None:
                # The terminal can signal the group while the runtime also forwards the request.
                if now - self._signal_received_at < _SECOND_SIGNAL_GRACE:
                    return
                self._force_signal_exit(status, b"second signal")
            self._signal_received_at = now
            self._signal_delivery = (now, now + _REDELIVERY_INTERVAL)
            self._signal_exit_status = status

            try:
                # Avoid Thread.start(), which waits for threading's bookkeeping locks.
                _thread.start_new_thread(self._watch_signal_cleanup, (status, now))
            except RuntimeError:
                self._force_signal_exit(status, b"watchdog could not start")

        # A first signal during normal cleanup gives that cleanup a deadline.
        # A retry already in flight when the main thread acknowledges is inert.
        if self._cleanup_window is not None:
            return
        elapsed = now - self._signal_received_at
        if (
            _in_redelivery_handoff(frame)
            or (elapsed < _REDELIVERY_STDLIB_GRACE and _in_stdlib_locking_code(frame))
            or (
                elapsed < _REDELIVERY_PROTECTED_MAX
                and _stack_has_code(frame, _REDELIVERY_PROTECTED_STACK)
            )
        ):
            self._signal_delivery = (now, now + _REDELIVERY_RETRY_INTERVAL)
            return

        self._signal_delivery = (now, now + _REDELIVERY_INTERVAL)
        raise ShutdownRequested(status)

    def _watch_signal_cleanup(self, status: int, received_at: float):
        ack_deadline = received_at + self.config.manager.signal_ack_timeout
        sent_at = 0.0
        while self._cleanup_window is None:
            now = time.monotonic()
            remaining = ack_deadline - now
            if remaining <= 0:
                if self._cleanup_window is None:
                    self._force_signal_exit(status, b"shutdown acknowledgement deadline")
                break
            handled_at, due_at = self._signal_delivery
            if now >= due_at and (handled_at > sent_at or now >= sent_at + _REDELIVERY_INTERVAL):
                # The Python handler decides from the actual interrupted frame.
                # Target the main thread so the OS also interrupts a blocking syscall.
                sent_at = now
                with contextlib.suppress(OSError):
                    signal.pthread_kill(self._main_thread_id, signal.SIGUSR2)
            time.sleep(min(_REDELIVERY_RETRY_INTERVAL, remaining))

        started_at, budget = self._cleanup_window
        started_at = max(started_at, received_at)
        deadline = started_at + budget
        heartbeat = started_at + _CLEANUP_HEARTBEAT_DELAY
        while (now := time.monotonic()) < deadline:
            if now >= heartbeat:
                message = (
                    f"Aetherscan: cleanup running for {now - started_at:.1f}s "
                    f"(budget {budget:g}s). {_FORCE_EXIT_NOTICE}\n"
                ).encode()
                # A stalled stderr consumer must not delay the cleanup deadline, so the line
                # gets a thread of its own, started like the watchdog itself: without
                # Thread.start() and its bookkeeping locks.
                try:
                    _thread.start_new_thread(self._write_cleanup_heartbeat, (message,))
                except RuntimeError:
                    # No thread to spare. A non-blocking write cannot park the watchdog.
                    self._write_shutdown_stderr(message)
                heartbeat = now + _CLEANUP_HEARTBEAT_INTERVAL
            time.sleep(max(0.0, min(heartbeat, deadline) - time.monotonic()))
        self._force_signal_exit(status, b"cleanup deadline")

    @staticmethod
    def _write_cleanup_heartbeat(message: bytes):
        with contextlib.suppress(OSError):
            os.write(2, message)

    @staticmethod
    def _write_shutdown_stderr(message: bytes):
        # Used immediately before forced exit, and for a heartbeat only when no thread
        # could be started. The toggle affects every descriptor sharing stderr's file
        # description, including stdout under 2>&1.
        with contextlib.suppress(OSError):
            blocking = os.get_blocking(2)
            try:
                os.set_blocking(2, False)
                os.write(2, message)
            finally:
                os.set_blocking(2, blocking)

    def _kill_run_children(self, pids: set[int]):
        # psutil uses an OS parent-PID snapshot and fresh, private Process locks.
        with contextlib.suppress(psutil.Error, OSError):
            pids.update(child.pid for child in psutil.Process().children(recursive=True))
        # The tracker unlinks registered SHM and semaphores when its clients exit.
        tracker = getattr(resource_tracker, "_resource_tracker", None)
        pids.discard(getattr(tracker, "_pid", None))
        if self._dashboard_pgid is not None:
            with contextlib.suppress(OSError):
                os.killpg(self._dashboard_pgid, signal.SIGKILL)
        for pid in pids:
            with contextlib.suppress(OSError):
                os.kill(pid, signal.SIGKILL)

    def _force_signal_exit(self, status: int, reason: bytes):
        try:
            # Preserve the tracked PIDs even where the OS denies a process-tree snapshot.
            processes = []
            with contextlib.suppress(Exception):
                for managed in self._processes.copy():
                    with contextlib.suppress(Exception):
                        processes.append(managed.process)
            with contextlib.suppress(Exception):
                for managed in self._pools.copy():
                    with contextlib.suppress(Exception):
                        processes.extend(list(managed.pool._pool))
            pids = set()
            for proc in processes:
                with contextlib.suppress(Exception):
                    if proc._popen is not None and proc._popen.returncode is None:
                        pids.add(proc.pid)
            self._kill_run_children(pids)
            self._write_shutdown_stderr(
                b"Aetherscan: " + reason + b"; cleanup cut short, queued writes may be lost.\n"
            )
        finally:
            os._exit(status)

    def _signal_cleanup_budget(self) -> float:
        if (override := self.config.manager.signal_cleanup_timeout) is not None:
            return override
        n_managed = len(self._pools) + len(self._plot_pools) + len(self._processes)
        return (
            2 * n_managed * self.config.manager.pool_terminate_timeout
            + self.config.db.stop_drain_timeout
            + self.config.db.stop_writer_timeout
            + self.config.monitor.stop_monitor_timeout
            + self.config.monitor.final_plot_timeout
            + 30.0
        )

    def _finish_run(self, failure: BaseException | None = None):
        if not self._cleanup_ready:
            return
        # A retry already in flight can interrupt entry to this boundary. Once the
        # main thread acknowledges, the handler ignores further SIGUSR2 deliveries.
        while self._cleanup_window is None:
            try:
                budget = self._signal_cleanup_budget()
                self._cleanup_window = (time.monotonic(), budget)
            except ShutdownRequested:
                continue
        try:
            try:
                if (status := self._signal_exit_status) is not None:
                    budget = self._cleanup_window[1]
                    logger.info(
                        f"{signal.Signals(status - 128).name} received. Cleanup started "
                        f"(budget {budget:g}s). {_FORCE_EXIT_NOTICE}"
                    )
                if failure is not None:
                    logger.error("Error while unwinding shutdown", exc_info=failure)
            finally:
                self.cleanup_all()
        finally:
            if self._signal_exit_status is not None:
                try:
                    # A signal can land after a pool starts but before it is registered.
                    pids = set()
                    with contextlib.suppress(Exception):
                        pids.update(p.pid for p in multiprocessing.active_children())
                    self._kill_run_children(pids)
                finally:
                    self._exit_after_cleanup(self._signal_exit_status)

    @staticmethod
    def _exit_after_cleanup(status: int):
        try:
            for stream in (sys.stdout, sys.stderr):
                with contextlib.suppress(Exception):
                    stream.flush()
        finally:
            # SystemExit can be swallowed by callbacks or wait on threads during unwind.
            os._exit(status)

    def cleanup_all(self):
        """
        Unified cleanup of all resources.
        Strict order:
            1. Processes (before shared memory — e.g. the producer's workers attach to the
               background-plate block)
            2. Pools, then the cache temporaries this process still has open
            3. SharedMemory
            4. Monitor
            5. DB
            6. Logger
        """
        # Skip if not main process
        if os.getpid() != self._main_process_pid:
            logger.info(f"Skipping cleanup in worker process (PID: {os.getpid()})")
            return

        # Idempotent cleanup (skip if already cleaned)
        # Guarantees cleanup routine only runs once, even if multiple threads call it concurrently
        # First, acquire a mutual-exclusion lock. Only one thread can enter this block at a time
        # (prevents race conditions)
        with self._cleanup_lock:
            # Once inside the lock, the thread checks whether cleanup already occured
            if self._cleanup_executed:
                # If so, we return from the function immediately and do nothing
                return
            # Otherwise, the current thread marks cleanup as complete and executes the rest of the routine
            self._cleanup_executed = True

        self._cleanup_resources()

    def _cleanup_resources(self):
        logger.info("=" * 60)
        logger.info("Starting ResourceManager cleanup...")

        # Log initial stats
        start_time = time.time()
        initial_memory = self._get_memory_usage()

        if self._stop_dashboard is not None:
            self._stop_dashboard()
            self._dashboard_pgid = None

        # Close managed processes
        logger.info("Closing managed processes...")
        for managed in list(self._processes):
            if not managed.closed:
                self._close_managed_process(managed)

        # Close managed pools
        logger.info("Closing multiprocessing pools...")
        for managed in list(self._pools):
            if not managed.closed:
                self._close_managed_pool(managed)
        for managed_plot in tuple(self._plot_pools):
            try:
                managed_plot.stop()
                # Its owner may be gone already (a stop of its own that was cut short).
                self._unregister_plot_pool(managed_plot)
            except Exception as e:
                # The rest of the cleanup (shared memory, monitor, database) must still run.
                with contextlib.suppress(Exception):
                    logger.error(f"Error stopping plot pool '{managed_plot.name}': {e}")

        # Imported here, not at the top: the test of this step's place in the order (after
        # the pools, before shared memory) replaces the function on its module.
        from aetherscan.owned_tmp import remove_live_tmps  # noqa: PLC0415

        try:
            remove_live_tmps()
        except Exception as e:
            # Shared memory, the monitor and the database below must still be shut down.
            with contextlib.suppress(Exception):
                logger.error(f"Error removing open cache temporaries: {e}")

        # Close managed shared memory
        logger.info("Closing shared memory...")
        for managed in list(self._shared_memories):
            if not managed.closed:
                self._close_managed_shared_memory(managed)

        # Shutdown monitor
        if self._monitor:
            logger.info("Shutting down monitor...")
            try:
                # Late import to avoid circular dependency (monitor imports from manager)
                from aetherscan.monitor import shutdown_monitor  # noqa: PLC0415

                shutdown_monitor()
            except Exception as e:
                with contextlib.suppress(Exception):
                    logger.error(f"Error during monitor shutdown: {e}")

        # Shutdown database
        if self._db:
            logger.info("Shutting down database...")
            try:
                # Late import to avoid circular dependency (db imports from manager)
                from aetherscan.db import shutdown_db  # noqa: PLC0415

                shutdown_db()
            except Exception as e:
                with contextlib.suppress(Exception):
                    logger.error(f"Error during database shutdown: {e}")

        # BUG: sometimes total_memory_freed_gb < 0
        # Log final stats
        final_memory = self._get_memory_usage()
        measured_memory = initial_memory is not None and final_memory is not None
        if measured_memory:
            self.stats.total_memory_freed_gb = initial_memory - final_memory

        end_time = time.time()
        self.stats.cleanup_time_seconds = end_time - start_time

        logger.info("=" * 60)
        logger.info("ResourceManager cleanup complete:")
        logger.info(f"  Pools closed: {self.stats.pools_closed}")
        logger.info(f"  Processes closed: {self.stats.processes_closed}")
        logger.info(f"  Shared memories cleaned: {self.stats.shared_memories_cleaned}")
        if measured_memory:
            logger.info(f"  Memory freed: {self.stats.total_memory_freed_gb:.2f} GB")
        logger.info(f"  Cleanup time: {self.stats.cleanup_time_seconds:.2f} seconds")
        logger.info("=" * 60)

        # Shutdown logger
        if self._logger:
            handlers = getattr(getattr(self._logger, "log_listener", None), "handlers", ())
            slack_handler = getattr(self._logger, "slack_handler", None)
            with contextlib.suppress(Exception):
                # Late import to avoid circular dependency (logger imports from manager)
                from aetherscan.logger import shutdown_logger  # noqa: PLC0415

                shutdown_logger()
            # Close local handlers explicitly because os._exit skips logging's atexit hook.
            for handler in handlers:
                if handler is not slack_handler:
                    with contextlib.suppress(Exception):
                        try:
                            handler.flush()
                        finally:
                            handler.close()

    def _get_memory_usage(self) -> float | None:
        """Get the process tree's current PSS in GB when available."""
        if self._monitor is None:
            return None

        from aetherscan.monitor import get_process_tree_stats  # noqa: PLC0415

        process = psutil.Process(self._main_process_pid)
        # psutil exposes PSS on Linux. Cleanup must also run where PSS is unavailable.
        try:
            pss_available = hasattr(process.memory_full_info(), "pss")
        except (psutil.Error, OSError):
            return None
        if not pss_available:
            return None
        return get_process_tree_stats(process)["ram_gb"]

    def _register_plot_pool(self, managed: _ManagedPlotPool):
        with self._cleanup_lock:
            if self._cleanup_executed:
                raise RuntimeError(f"Cannot open plot pool '{managed.name}' during cleanup")
            self._plot_pools.add(managed)
            self.stats.pools_active += 1

    def _unregister_plot_pool(self, managed: _ManagedPlotPool):
        with self._cleanup_lock:
            if managed in self._plot_pools:
                self._plot_pools.remove(managed)
                self.stats.pools_active -= 1
                self.stats.pools_closed += 1

    def create_pool(
        self,
        n_processes: int,
        name: str = "unnamed",
        initializer: Callable | None = None,
        initargs: tuple = (),
    ) -> Pool:
        """
        Construct a multiprocessing.Pool with `n_processes` workers and register it for
        lifecycle tracking; returns the raw Pool. `name` is a debugging label that surfaces in
        manager logs and stats. `initializer` and `initargs` are forwarded to Pool() so each
        worker runs that setup function at startup (commonly used to attach shared memory).
        """
        with block_shutdown_retry_for_children():
            pool = Pool(
                processes=n_processes,
                initializer=init_shutdown_neutral_worker,
                initargs=(initializer, *initargs),
            )

        managed = ManagedPool(
            pool=pool, name=name, created_at=time.time(), process_count=n_processes
        )

        self._pools.append(managed)
        self.stats.pools_active += 1

        logger.info(f"Created pool '{name}' with {n_processes} processes")
        logger.info(f"  Current total active: {self.stats.pools_active}")
        return pool

    def close_pool(self, pool: Pool):
        """Explicitly close a specific pool by reference"""
        for managed in self._pools:
            if managed.pool is pool and not managed.closed:
                self._close_managed_pool(managed)
                return
        logger.warning("ResourceManager.close_pool(): Pool not found in managed pools")

    def _close_managed_pool(self, managed: ManagedPool):
        """Internal method to close a ManagedPool"""
        managed.close(timeout=self.config.manager.pool_terminate_timeout)
        # Remove from tracking list to allow garbage collection of Pool object and its file descriptors
        self._pools.remove(managed)
        self.stats.pools_active -= 1
        self.stats.pools_closed += 1

    def register_process(self, process: multiprocessing.Process, name: str = "unnamed"):
        """
        Register an externally-created multiprocessing.Process (e.g. the RoundDataProducer)
        for lifecycle tracking, so cleanup_all() can escalate terminate -> join -> kill on it.
        """
        managed = ManagedProcess(process=process, name=name, created_at=time.time())

        self._processes.append(managed)
        self.stats.processes_active += 1

        logger.info(f"Registered process '{name}' (PID {process.pid})")
        logger.info(f"  Current total active: {self.stats.processes_active}")

    def close_process(self, process: multiprocessing.Process):
        """Explicitly close a specific tracked process by reference"""
        for managed in self._processes:
            if managed.process is process and not managed.closed:
                self._close_managed_process(managed)
                return
        logger.warning("ResourceManager.close_process(): Process not found in managed processes")

    def _close_managed_process(self, managed: ManagedProcess):
        """Internal method to close a ManagedProcess"""
        managed.close(timeout=self.config.manager.pool_terminate_timeout)
        # Remove from tracking list to allow garbage collection of the Process object
        self._processes.remove(managed)
        self.stats.processes_active -= 1
        self.stats.processes_closed += 1

    def create_shared_memory(self, size: int, name: str = "unnamed") -> SharedMemory:
        """
        Allocate a POSIX shared-memory block of `size` bytes and register it for lifecycle
        tracking; returns the raw SharedMemory. `name` is a debugging label that surfaces in
        manager logs and stats (the OS-assigned shm name is separate and available via
        shm.name).
        """
        with block_shutdown_retry_for_children():
            shm = SharedMemory(create=True, size=size)

        managed = ManagedSharedMemory(
            shm=shm, name=name, created_at=time.time(), size_gb=size / 1e9
        )

        self._shared_memories.append(managed)
        self.stats.shared_memories_active += 1

        logger.info(f"Created shared memory '{name}' ({managed.size_gb:.2f} GB)")
        logger.info(f"  Current total active: {self.stats.shared_memories_active}")
        return shm

    def close_shared_memory(self, shm: SharedMemory):
        """Explicitly close specific shared memory by reference"""
        for managed in self._shared_memories:
            if managed.shm is shm and not managed.closed:
                self._close_managed_shared_memory(managed)
                return
        logger.warning(
            "ResourceManager.close_shared_memory(): SharedMemory not found in managed memories"
        )

    def _close_managed_shared_memory(self, managed: ManagedSharedMemory):
        """Internal method to close a ManagedSharedMemory"""
        managed.close()
        # Remove from tracking list to allow garbage collection of SharedMemory object and its file descriptors
        self._shared_memories.remove(managed)
        self.stats.shared_memories_active -= 1
        self.stats.shared_memories_cleaned += 1

    def set_db(self, db):
        """Set database"""
        self._db = db

    def set_logger(self, logger):
        """Set logger"""
        self._logger = logger

    def set_monitor(self, monitor):
        """Set monitor"""
        self._monitor = monitor

    def get_stats(self) -> ResourceStats:
        """Get current resource statistics"""
        return self.stats


@contextlib.contextmanager
def pipeline_shutdown():
    """Run top-level cleanup after command frames have unwound on the main thread."""
    failure = None
    try:
        yield
    except ShutdownRequested as error:
        failure = error.__cause__
    except BaseException as error:
        # The boundary may run before initialization, when get_manager() would log a warning.
        manager = ResourceManager._instance
        if manager is None or manager._signal_exit_status is None:
            raise
        failure = error
    finally:
        if (manager := ResourceManager._instance) is not None:
            manager._finish_run(failure)


def shutdown_requested() -> bool:
    """Whether a signal has asked the run to stop (False before initialization)."""
    manager = ResourceManager._instance
    return manager is not None and manager._signal_exit_status is not None


def raise_if_shutdown_requested(error: BaseException | None = None) -> None:
    """Leave the command's retry path as soon as a signal requests shutdown."""
    # A pending-status check before initialization should be silent.
    manager = ResourceManager._instance
    if manager is not None and (status := manager._signal_exit_status) is not None:
        raise ShutdownRequested(status) from error


def init_manager() -> ResourceManager:
    """
    Initialize global manager instance (call once at startup)
    """
    manager = ResourceManager()
    return manager


# NOTE: suppress None return type for now to reduce pyright errors
# def get_manager() -> ResourceManager | None:
def get_manager() -> ResourceManager:
    """Get the global manager instance"""
    manager = ResourceManager._instance

    if manager is None:
        logger.warning("No manager instance initialized")

    return manager


def register_db(db):
    """Register database instance to resource manager"""
    manager = ResourceManager._instance

    if manager is None:
        logger.warning("Cannot register db, no manager instance initialized")
        return

    manager.set_db(db)
    logger.info("Registered database")


def register_logger():
    """Register logger instance to resource manager"""
    manager = ResourceManager._instance

    if manager is None:
        logger.warning("Cannot register logger, no manager instance initialized")
        return

    # Note, unlike other modules, due to dependency chains,
    # register_logger() is not baked into init_logger()
    # Hence, we need to get the logger instance separately with get_logger()
    logger_instance = get_logger()
    if logger_instance is None:
        logger.warning("Cannot register logger, no logger instance initialized")
        return

    manager.set_logger(logger_instance)
    logger.info("Registered logger")


def register_monitor(monitor):
    """Register monitor instance to resource manager"""
    manager = ResourceManager._instance

    if manager is None:
        logger.warning("Cannot register monitor, no manager instance initialized")
        return

    manager.set_monitor(monitor)
    logger.info("Registered monitor")
