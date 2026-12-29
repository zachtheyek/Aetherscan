# TODO: archive old logs
"""
Logger for Aetherscan Pipeline
Runs as background thread & uses thread-safe queue-based logging to avoid deadlocks and corrupted
outputs from concurrent writes (e.g. from worker processes)
"""

from __future__ import annotations

import contextlib
import io
import logging
import os
import re
import stat
import sys
import threading
from logging.handlers import QueueHandler, QueueListener
from multiprocessing import Queue

from aetherscan.config import get_config

# NOTE: can this just be from aetherscan.logger import SlackHandler?
from aetherscan.logger.slack_handler import SlackHandler

logger = logging.getLogger(__name__)

_TRACEBACK_HEADER = "Traceback (most recent call last):"
_GROUP_TRACEBACK_HEADER = f"+ Exception Group {_TRACEBACK_HEADER}"
_EXCEPTION_CHAIN = {
    "During handling of the above exception, another exception occurred:",
    "The above exception was the direct cause of the following exception:",
}
# How long the main logger waits for its own listener to stop. A healthy listener may still
# be handing a backlog to slow handlers, so this is generous.
_LISTENER_STOP_TIMEOUT_S = 30.0

_STDERR_LINE_END = re.compile(r"\r\n|[\r\n]")
_STDERR_PENDING_LIMIT = 8192
_PYTHON_EXCEPTION = re.compile(
    r"^(?:[a-zA-Z_]\w*\.)*"
    r"(?:\w*(?:Error|Exception)|KeyboardInterrupt|SystemExit|GeneratorExit|Stop(?:Async)?Iteration)"
    r"(?::|$)"
)


def _parse_level(level_str: str) -> int:
    """Map a level name ('INFO', 'WARNING', 'DEBUG', etc.) to its logging constant; defaults to
    logging.INFO for unknown values. Case-insensitive."""
    level_map = {
        "DEBUG": logging.DEBUG,
        "INFO": logging.INFO,
        "WARNING": logging.WARNING,
        "WARN": logging.WARNING,
        "ERROR": logging.ERROR,
        "CRITICAL": logging.CRITICAL,
    }
    return level_map.get(level_str.upper(), logging.INFO)


class ShutdownSafeQueueHandler(QueueHandler):
    """
    QueueHandler that silently drops records once its multiprocessing queue is closed (#281).

    After Logger.stop() disposes the queue, a vanilla emit() raises ValueError("Queue ... is
    closed"); logging's handleError() then prints the traceback to sys.stderr — and if stderr
    is (or becomes) a StreamToLogger redirect, that print logs again, raises again, and
    recurses without bound (the observed RecursionError + "lost sys.stderr" at teardown).
    Swallowing the closed-queue error here makes that loop structurally impossible no matter
    what the streams point at; late shutdown-time records are dropped, which is the only
    sane destination for them anyway.
    """

    def enqueue(self, record):
        # Queue closed (or its pipe broken) during teardown — drop the record
        with contextlib.suppress(ValueError, OSError):
            super().enqueue(record)


def log_path_for_tag(output_path: str, tag: str) -> str:
    """Return this run's log-file path: ``{output_path}/logs/aetherscan_{tag}.log``.

    Pure and dependency-free so the tag->path derivation is unit-testable on its own. Naming the
    log file with the run's save_tag mirrors how every other artifact is already tag-scoped
    (config_{tag}.json, model files, plots, DB rows), so each run gets its own log instead of
    overwriting a single shared aetherscan.log.
    """
    return os.path.join(output_path, "logs", f"aetherscan_{tag}.log")


class _StreamState:
    """One thread's unfinished stderr line and its place in the classifier's state machine."""

    def __init__(self):
        # Held only while the line state is read or changed: string processing, with no
        # I/O and no logging call. Taken by the owning thread, and by shutdown when it
        # drains the line. Re-entrant because shutdown can run on the owning thread itself,
        # from a signal handler that interrupted it.
        self.lock = threading.RLock()
        self.closed = False
        self.fragments: list[bytes] = []
        self.pending_size = 0
        self.trailing_cr = False
        self.stderr_mode = "normal"
        self.summary_in_write = False
        self.line_follows_summary = False
        self.line_level: int | None = None
        self.line_has_whitespace_prefix = False


def stop_listener_within(listener, timeout: float) -> bool:
    """Stop a QueueListener within `timeout`; False if it has not stopped.

    stop() sends the listener a sentinel through the queue and joins its thread without a
    timeout. A process that was killed while it held the queue's write lock (in the middle
    of writing a record) leaves that lock taken, the sentinel never arrives, and the caller
    would wait for good. The sentinel is written by this process's feeder thread for that
    queue, which would wait on the same lock; multiprocessing joins such a thread when the
    interpreter exits, so that join is cancelled first.

    This is QueueListener.stop() with a timeout on its join, and it starts no thread of its
    own: it may run while the interpreter is shutting down, when a thread can no longer be
    started. The queue may still have to start its feeder thread for the sentinel (when
    this process has never written to it, as with the producer's relay); if that fails the
    listener cannot be told to stop, and the answer is False like for one that did not
    stop in time. The timeout is on the wait for the listener: handing the sentinel to the
    queue does not wait for the pipe.
    """
    with contextlib.suppress(Exception):
        listener.queue.cancel_join_thread()
    thread = listener._thread
    if thread is None:
        return True  # never started, or stopped already
    try:
        listener.enqueue_sentinel()
    except Exception:
        return False
    thread.join(timeout)
    if thread.is_alive():
        return False
    listener._thread = None
    return True


class _StartupQueueListener(QueueListener):
    """Hold queued records until startup can commit their output."""

    def __init__(self, queue, *handlers):
        super().__init__(queue, *handlers, respect_handler_level=True)
        self.ready = threading.Event()
        self._aborted = False

    def _monitor(self):
        self.ready.wait()
        if self._aborted:
            try:
                while self.dequeue(True) is not self._sentinel:
                    pass
            except (EOFError, OSError, ValueError):
                pass
            except TypeError:
                # CPython can reach the read after close has cleared the pipe's handle.
                if not getattr(self.queue, "_closed", False):
                    raise
        else:
            super()._monitor()

    def abort_start(self):
        self._aborted = True
        self.ready.set()  # Let the drain free a slot before waiting to put the sentinel.
        thread = self._thread
        # Start the feeder even if the listener never started. Queue.close() then lets
        # the feeder close both pipe ends asynchronously.
        # A producer that keeps writing after the sentinel can still strand the feeder.
        with contextlib.suppress(Exception):
            if thread is not None and thread.is_alive():
                self.queue.put(self._sentinel, timeout=_LISTENER_STOP_TIMEOUT_S)
            else:
                self.enqueue_sentinel()
        if thread is not None and thread.is_alive():
            thread.join(_LISTENER_STOP_TIMEOUT_S)
            if thread.is_alive():
                with contextlib.suppress(Exception):
                    sys.__stderr__.write(
                        "aetherscan: the log listener did not stop after startup failed\n"
                    )
                return
        self._thread = None


class StreamToLogger:
    """Redirect a stream to a fixed level or classify its text by line."""

    def __init__(self, logger, level, *, classify: bool = False):
        self.logger = logger
        self.level = level
        self.classify = classify
        # Re-entrancy guard (#281): if anything downstream of logger.log ever writes back to
        # this stream (e.g. logging's handleError printing to a redirected stderr), the
        # second entry is dropped instead of recursing without bound. Thread-local so
        # concurrent writers on other threads are unaffected.
        self._local = threading.local()
        # Every thread's line state, so that shutdown can log the unfinished line of each.
        # Each thread writes under a lock of its own and no lock is shared: a worker process
        # forked while another thread held a shared one could never write to the stream it
        # inherits. One entry per thread that ever wrote to or flushed the stream, kept until
        # shutdown: it grows with the number of such threads, not with their output.
        self._states: list[_StreamState] = []
        self._closed = False

    def write(self, buf):
        if getattr(self._local, "writing", False):
            return
        self._local.writing = True
        try:
            if isinstance(buf, bytes):
                buf = buf.decode(errors="replace")
            if not self.classify:
                for line in buf.rstrip().splitlines():
                    self.logger.log(self.level, line.rstrip())
            elif buf:
                state = self._thread_state()
                with state.lock:
                    records = None if state.closed else list(self._write_stderr(state, buf))
                if records is None:
                    # Shutdown has drained this thread's line. The redirect is over.
                    if sys.__stderr__ is not None:
                        sys.__stderr__.write(buf)
                    return
                for level, line in records:
                    self.logger.log(level, line)
        finally:
            self._local.writing = False

    def _thread_state(self) -> _StreamState:
        state = getattr(self._local, "state", None)
        if state is None:
            state = _StreamState()
            # Register first, then read the flag. Shutdown sets the flag first, then reads
            # the registry. So a state that shutdown does not find is created closed here.
            self._states.append(state)
            if self._closed:
                state.closed = True
            # Last: an interruption before this line leaves a registered state nobody uses,
            # never a used state that shutdown cannot see.
            self._local.state = state
        return state

    def _write_stderr(self, state: _StreamState, text: str):
        state.summary_in_write = False
        # A CR is a complete progress update. Swallow the LF of a split CRLF delimiter.
        start = int(state.trailing_cr and text.startswith("\n"))
        for delimiter in _STDERR_LINE_END.finditer(text, start):
            yield from self._buffer_stderr(state, text[start : delimiter.start()])
            record = self._take_stderr_line(state)
            if record is not None:
                yield record
            start = delimiter.end()
        yield from self._buffer_stderr(state, text[start:])
        # A line that begins in a summary's write belongs to it even when a later write ends
        # the line: the interpreter's own excepthook writes the final newline separately.
        if state.summary_in_write and state.pending_size:
            state.line_follows_summary = True
        state.trailing_cr = text.endswith("\r")

    def _buffer_stderr(self, state: _StreamState, text: str):
        data = text.encode("utf-8", errors="surrogatepass")
        start = 0
        while start < len(data):
            end = min(len(data), start + _STDERR_PENDING_LIMIT - state.pending_size)
            # Keep UTF-8 characters intact when a single write crosses the byte limit.
            while end < len(data) and data[end] & 0xC0 == 0x80:
                end -= 1
            if end > start:
                state.fragments.append(data[start:end])
                state.pending_size += end - start
                start = end
            if end < len(data):
                record = self._take_stderr_line(state, complete=False)
                if record is not None:
                    yield record

    def _take_stderr_line(
        self, state: _StreamState, *, complete: bool = True
    ) -> tuple[int, str] | None:
        line = b"".join(state.fragments).decode("utf-8", errors="surrogatepass").rstrip()
        state.fragments.clear()
        state.pending_size = 0
        if line and state.line_level is None:
            # A cap can consume an entire indentation prefix before any text arrives.
            prefix = " " if state.line_has_whitespace_prefix else ""
            state.line_level = self._stderr_level(state, prefix + line)
        level = state.line_level
        if complete:
            if state.line_level is None and state.stderr_mode == "traceback":
                state.stderr_mode = "normal"
            state.line_level = None
            state.line_has_whitespace_prefix = False
            state.line_follows_summary = False
        elif state.line_level is None:
            state.line_has_whitespace_prefix = True
        return (level, line) if line and level is not None else None

    def _stderr_level(self, state: _StreamState, line: str) -> int:
        stripped = line.lstrip(" \t")
        if state.stderr_mode == "group":
            if stripped.startswith(("|", "+")):
                return logging.ERROR
            state.stderr_mode = "normal"

        if stripped.removeprefix("| ").lstrip(" \t") == _GROUP_TRACEBACK_HEADER:
            state.stderr_mode = "group"
            return logging.ERROR
        if stripped == _TRACEBACK_HEADER:
            state.stderr_mode = "traceback"
            return logging.ERROR

        if state.stderr_mode == "traceback":
            if not line[0].isspace():
                state.stderr_mode = "normal"
                state.summary_in_write = True
            return logging.ERROR

        if (
            state.summary_in_write
            or state.line_follows_summary
            or line in _EXCEPTION_CHAIN
            or _PYTHON_EXCEPTION.match(line)
            or line.startswith(
                (
                    "Fatal Python error:",
                    "Exception in thread ",
                    "Exception ignored in:",
                    "--- Logging error ---",
                )
            )
        ):
            return logging.ERROR
        return logging.WARNING

    def flush(self):
        if getattr(self._local, "writing", False):
            return
        self._local.writing = True
        try:
            if self.classify:
                state = self._thread_state()
                with state.lock:
                    closed = state.closed
                    record = None
                    if not closed and state.fragments:
                        record = self._take_stderr_line(state)
                if closed:
                    if sys.__stderr__ is not None:
                        sys.__stderr__.flush()
                    return
                if record is not None:
                    self.logger.log(*record)
            self._flush_handlers()
        finally:
            self._local.writing = False

    def _flush_handlers(self):
        for handler in self.logger.handlers:
            handler.flush()

    def _drain_stderr(self):
        """
        Log every thread's unfinished line and end the redirect, before the logging queue is
        closed. Text written through this stream afterwards goes to the original stderr.

        A write or flush that another thread is in the middle of is not waited for: holding
        a line state's lock across logging calls, or waiting here for a writer, is how a
        shutdown ends up waiting on a thread that is waiting on it. The price: the lines
        such a write is still logging reach the log only if they get there before the
        listener stops, and its unfinished line may be logged ahead of them.
        """
        writing = getattr(self._local, "writing", False)
        self._local.writing = True
        try:
            self._closed = True
            for state in list(self._states):
                with state.lock:
                    state.closed = True
                    record = self._take_stderr_line(state) if state.fragments else None
                if record is not None:
                    self.logger.log(*record)
            self._flush_handlers()
        finally:
            self._local.writing = writing

    # File-protocol probes: libraries that write to sys.stdout/sys.stderr (tqdm progress
    # bars via huggingface_hub, click, rich, ...) probe the stream for interactivity and
    # capabilities before writing. Without these, any such probe crashes with
    # AttributeError (e.g. hf_upload failed with "'StreamToLogger' object has no
    # attribute 'isatty'"), so answer like the non-interactive pipe this stream is.

    def isatty(self) -> bool:
        """Never a terminal — suppresses interactive control codes/progress rendering."""
        return False

    def readable(self) -> bool:
        return False

    def writable(self) -> bool:
        return True

    def fileno(self):
        """No OS-level file descriptor backs this stream. io.UnsupportedOperation is the
        io-module convention (what io.StringIO raises); it subclasses both OSError and
        ValueError, which is what fileno() probers guard against."""
        raise io.UnsupportedOperation("fileno")


class Logger:
    """
    Thread- and process-safe logging singleton.

    The main process runs a QueueListener on a background thread; both the main process and any
    multiprocessing workers push records onto the same shared queue, and the listener drains it
    and writes to file/console/Slack. Funneling concurrent writes through one consumer eliminates
    interleaved-output and lock-contention issues from naive multi-process logging.
    """

    _instance = None  # Stores singleton instance
    # Deliberately non-reentrant: nothing reached from _start constructs or resets a Logger.
    # A nested call would wait forever instead of getting the half-built object as before.
    _lock = threading.Lock()  # Ensures thread safety on object initialization

    # __new__ allocates the object in memory (constructor at the object-creation level)
    # __init__ initializes the object's attributes after it's created
    # since __new__ is called before __init__ every time we instantiate a class,
    # by overriding __new__, we can short-circuit object creation entirely, and control whether a
    # new instance is created, or just return the existing instance
    def __new__(cls, *args, **kwargs):
        # *args/**kwargs are accepted (and ignored here) so the constructor can forward
        # __init__ arguments like save_tag; object.__new__ takes no extra args itself.
        # Keep the observed object even if startup fails and clears the class reference
        # before this caller reaches __init__.
        # Double-checked locking pattern:
        # First check if _instance is None, without lock (for performance)
        instance = cls._instance
        if instance is None:
            # If None, acquire the lock to serialize the initialization path,
            # preventing race conditions (2 threads violating singleton semantics)
            with cls._lock:
                # Check if _instance is None again inside the lock
                # (since multiple threads can be calling simultaneously)
                instance = cls._instance
                if instance is None:
                    # If still None, only then we construct the singleton instance
                    instance = super().__new__(cls)
                    instance._initialized = False  # Mark as not initialized (for __init__)
                    instance._startup_error = None
                    cls._instance = instance
        return instance

    def __init__(
        self, save_tag: str | None = None, *, log_path: str | None = None, append: bool = False
    ):
        """Initialize logger.

        `log_path` is this run's log file. main() passes it, derived from the effective output
        root and the run's resolved {command}_{datetime} tag, because CLI overrides are not on
        the config yet when the logger starts. When omitted, the path is
        {config.output_path}/logs/aetherscan_{display tag}.log, with `save_tag` (falling back to
        config.checkpoint.save_tag) as the tag. `append` continues the log of a tag this run
        adopts instead of truncating it.

        An interrupt during Slack's final `start_run()` rolls back startup after the fresh log
        has been emptied or the continuation marker written, and the summary may already be
        posted because file I/O deliberately comes first.
        Records queued by other threads are held until the listener is released and dropped
        if startup fails before release.
        """
        cls = type(self)
        with cls._lock:
            if self._startup_error is not None:
                raise RuntimeError("Concurrent logger startup failed") from self._startup_error
            # Note, __init__ is triggered every time the class's constructor is called,
            # even if __new__ returned the existing singleton instance
            # Hence, we use the _initialized flag to make sure __init__ only runs once
            if self._initialized:
                return
            if self is not cls._instance:
                raise RuntimeError("Logger was reset during construction")
            try:
                with contextlib.ExitStack() as rollback:
                    rollback.callback(setattr, self, "_initialized", False)
                    self._start(save_tag, log_path, append, rollback)
                    # NOTE: keep this order. Releasing the listener BEFORE the commit means an
                    # interrupt in between may have written a record and then rolls back
                    # cleanly. Committing first would leave, for the same interrupt, a
                    # singleton whose listener waits on `ready` for ever: no output at all.
                    self._initialized = True
                    self.log_listener.ready.set()
                    rollback.pop_all()
            except BaseException as error:
                if not self._initialized:
                    self._startup_error = error
                    cls._instance = None
                raise

    def _start(
        self,
        save_tag: str | None,
        log_path: str | None,
        append: bool,
        rollback: contextlib.ExitStack,
    ):
        self.config = get_config()
        if self.config is None:
            raise ValueError("get_config() returned None")

        # Per-run, tag-scoped log file: each run writes aetherscan_{display_tag}.log, so a new run
        # no longer overwrites the previous run's log. main.py passes the path it derived from
        # the effective output root and the run's resolved tag; the configured root and tag are
        # the fallback for any other caller. The FILENAME carries the display tag
        # ({command}_{machine}_{datetime}); the DB tag is unchanged.
        if log_path is None:
            # Deferred import: logger is initialized early and importing db (which pulls in
            # manager) at module top could cycle — mirror monitor.py's late
            # get_system_metadata import.
            from aetherscan.db import get_machine_name  # noqa: PLC0415
            from aetherscan.display_tag import display_tag  # noqa: PLC0415

            tag = save_tag if save_tag is not None else self.config.checkpoint.save_tag
            log_path = log_path_for_tag(
                self.config.output_path, display_tag(tag, get_machine_name())
            )
        # The directory is created through the path as given, so the operating system decides
        # what that path means: a root through a symlink and then ".." lands where a plain
        # open() would, and a root that is not a directory fails here, before any file is
        # touched. The handler is then given the file through that directory's physical path,
        # because logging.FileHandler normalises the path it is given without looking at
        # symlinks and would otherwise open a different file from the one the given path
        # reaches. log_path stays the path as given: it is what the run reports, and it names
        # the same file.
        self.log_path = log_path
        log_dir = os.path.dirname(log_path) or "."
        os.makedirs(log_dir, exist_ok=True)  # Create dir if it doesn't exist
        physical_path = os.path.join(
            os.path.realpath(log_dir, strict=True), os.path.basename(log_path)
        )

        # Create formatter
        formatter = logging.Formatter("%(asctime)s | %(name)s | %(levelname)s | %(message)s")

        # Setup file handler (only used by main process via listener). Every writer of a log
        # appends: a fresh tag's file is opened like an adopted one and emptied through the same
        # descriptor, so the lines of a process that adopts this tag while this one still runs
        # (a relaunch that is then refused) are not overwritten by this one's later writes.
        file_handler = logging.FileHandler(physical_path, mode="a")
        rollback.callback(file_handler.close)
        stream = file_handler.stream
        # A log that is not a regular file (a link to a pipe or a device) has nothing to empty
        # and no end to continue from.
        regular = stat.S_ISREG(os.fstat(stream.fileno()).st_mode)
        file_handler.setLevel(_parse_level(self.config.logger.file_level))
        file_handler.setFormatter(formatter)
        append_marker = None
        if regular and append and stream.tell():
            # The earlier attempt may have stopped mid-line. Keep the marker on its own line.
            # Looking at the last byte only spares a blank line, so no error here stops the run.
            separator = "\n"
            with contextlib.suppress(OSError), open(physical_path, "rb") as previous_log:
                previous_log.seek(-1, os.SEEK_END)
                if previous_log.read(1) == b"\n":
                    separator = ""
            message = f"--- New process continues this run's log (PID {os.getpid()}) ---"
            marker = logging.LogRecord(logger.name, logging.INFO, __file__, 0, message, (), None)
            append_marker = f"{separator}{formatter.format(marker)}\n"

        # Import before changing process logging. Kept lazy for callers that only derive paths.
        # A caller that has not imported TensorFlow yet (main.py has) no longer gets the
        # import's own log records in this run's log: they are emitted before the swap.
        import tensorflow as tf  # noqa: PLC0415

        # Setup stream handler (only used by main process via listener)
        stream_handler = logging.StreamHandler(sys.stdout)
        rollback.callback(stream_handler.close)
        stream_handler.setLevel(_parse_level(self.config.logger.console_level))
        stream_handler.setFormatter(formatter)

        # Build handler list for QueueListener
        handlers: list[logging.Handler] = [file_handler, stream_handler]

        # Initialize Slack handler if enabled
        self.slack_handler: SlackHandler | None = None
        slack_init_message: str | None = None
        slack_init_level: int = logging.INFO

        if self.config.logger.slack_enabled:
            slack_token = os.environ.get("SLACK_BOT_TOKEN")
            slack_channel = os.environ.get("SLACK_CHANNEL", self.config.logger.slack_channel)

            # Defer logging until after the queue infrastructure is ready
            if not slack_token:
                slack_init_message = (
                    "Slack logging enabled but SLACK_BOT_TOKEN not found in environment. "
                    "Slack logging disabled."
                )
                slack_init_level = logging.WARNING
            elif not slack_channel:
                slack_init_message = (
                    "Slack logging enabled but no channel configured. "
                    "Set SLACK_CHANNEL env var or config.logger.slack_channel. Slack logging disabled."
                )
                slack_init_level = logging.WARNING
            else:
                try:
                    self.slack_handler = SlackHandler(
                        token=slack_token,
                        channel=slack_channel,
                        username=self.config.logger.slack_username,
                        timeout=self.config.logger.slack_timeout,
                        retry_attempts=self.config.logger.slack_retry_attempts,
                        buffer_size=self.config.logger.slack_buffer_size,
                        flush_interval=self.config.logger.slack_flush_interval,
                        broadcast_level=_parse_level(self.config.logger.slack_broadcast_level),
                    )
                    rollback.callback(self.slack_handler.close)
                    self.slack_handler.setLevel(_parse_level(self.config.logger.slack_level))
                    slack_formatter = logging.Formatter("%(message)s")
                    self.slack_handler.setFormatter(slack_formatter)
                    handlers.append(self.slack_handler)
                    slack_init_message = f"Slack handler initialized for channel: {slack_channel}"
                    slack_init_level = logging.INFO
                except Exception as e:
                    slack_init_message = f"Failed to initialize Slack handler: {e}"
                    slack_init_level = logging.WARNING

        # Create queue for worker processes (no size limit on Linux; macOS caps a queue at
        # 32,767 waiting items). On failure, stop the consumer before closing the queue,
        # and cancel the feeder's exit-time join.
        self.log_queue = Queue(-1)
        rollback.callback(self.log_queue.close)
        rollback.callback(self.log_queue.cancel_join_thread)
        self.log_listener = _StartupQueueListener(self.log_queue, *handlers)
        rollback.callback(self.log_listener.abort_start)
        self.log_listener.start()

        # Set the root to DEBUG to let handlers filter. The queue handler drops post-stop()
        # records instead of raising through handleError (#281).
        queue_handler = ShutdownSafeQueueHandler(self.log_queue)
        rollback.callback(queue_handler.close)
        root_logger = logging.getLogger()
        rollback.callback(root_logger.setLevel, root_logger.level)
        rollback.callback(root_logger.handlers.__setitem__, slice(None), root_logger.handlers[:])
        root_logger.setLevel(logging.DEBUG)
        root_logger.handlers.clear()
        root_logger.addHandler(queue_handler)

        # The listener holds these records until startup succeeds.
        if slack_init_message:
            logger.log(slack_init_level, slack_init_message)

        # Redirect TensorFlow logs to Python logging.
        tf_cpp_level = os.environ.get("TF_CPP_MIN_LOG_LEVEL")
        if tf_cpp_level is None:
            rollback.callback(os.environ.pop, "TF_CPP_MIN_LOG_LEVEL", None)
        else:
            rollback.callback(os.environ.__setitem__, "TF_CPP_MIN_LOG_LEVEL", tf_cpp_level)
        os.environ["TF_CPP_MIN_LOG_LEVEL"] = "0"  # Show all TF logs
        tf_logger = tf.get_logger()
        rollback.callback(tf_logger.setLevel, tf_logger.level)
        # The list itself, not a copy: start-up detaches it by assignment below and never
        # mutates it, so it also keeps a handler another thread adds before the swap.
        rollback.callback(setattr, tf_logger, "handlers", tf_logger.handlers)
        rollback.callback(setattr, tf_logger, "propagate", tf_logger.propagate)
        tf_logger.setLevel(logging.INFO)
        tf_logger.handlers = []  # Remove TF's default handlers
        tf_logger.propagate = True  # Use root logger handlers

        # Capture Python warnings module output
        warnings_logger = logging.getLogger("py.warnings")
        rollback.callback(warnings_logger.setLevel, warnings_logger.level)
        # Start-up itself adds no handler here, but the first warning that logging captures
        # does (logging._showwarning gives this logger a NullHandler when it has none).
        rollback.callback(
            warnings_logger.handlers.__setitem__, slice(None), warnings_logger.handlers[:]
        )
        # Read defensively: this is a private name, and it is read on every start.
        rollback.callback(
            logging.captureWarnings, getattr(logging, "_warnings_showwarning", None) is not None
        )
        logging.captureWarnings(True)
        warnings_logger.setLevel(logging.WARNING)

        # Redirect stdout and stderr to logging
        # This captures writes to Python's streams.
        # Note that workers will reset these with init_worker_logging to avoid inheritance issues
        rollback.callback(setattr, sys, "stdout", sys.stdout)
        rollback.callback(setattr, sys, "stderr", sys.stderr)
        sys.stdout = StreamToLogger(logging.getLogger("STDOUT"), logging.INFO)
        self._stderr = sys.stderr = StreamToLogger(
            logging.getLogger("STDERR"), logging.ERROR, classify=True
        )

        logger.info(f"Logger initialized at: {self.log_path}")

        # Commit the file only after startup setup has succeeded.
        if regular and not append:
            stream.truncate(0)
        elif append_marker is not None:
            # Write before releasing the listener, even if the file level excludes INFO.
            stream.write(append_marker)
            stream.flush()

        # Slack is best effort. Post last so earlier failures have no external side effects,
        # and open the run thread before releasing any queued records to Slack.
        if self.slack_handler is not None:
            try:
                started = self.slack_handler.start_run()
            except Exception as e:
                started = False
                detail = f" ({type(e).__name__}: {e})"
            else:
                detail = ""
            if not started:
                logger.warning(
                    f"The Slack run summary was not posted{detail}; "
                    "this run's Slack messages, if Slack can be reached, go to the channel "
                    "without a thread."
                )

    @classmethod
    def _reset(cls):
        """
        Teardown hook for the thread-safe singleton — discards the cached instance so the next
        constructor call yields a fresh one. Only safe to call after stop() has completed;
        calling it while the listener thread is still active leaves callers holding a stale
        reference.
        """
        # Acquire lock to prevent race conditions
        with cls._lock:
            # Discard the singleton instance by removing the global reference
            # Guarantees the next constructor call will produce a fresh instance
            # Note, resources held by the old instance will remain alive unless explicitly closed beforehand
            cls._instance = None
            # Note, can't log here after tear down

    def stop(self):
        """
        Stop the queue listener thread and flush Slack messages.

        Idempotent (#281): a second call is a no-op — QueueListener.stop() raises if called
        twice, and cleanup paths can legitimately overlap (conftest teardown + explicit
        stops). Restores sys.stdout/sys.stderr BEFORE the listener/queue teardown, so any
        output produced during or after shutdown (including logging's own handleError)
        reaches the real console instead of recursing through the redirect — the
        RecursionError / "lost sys.stderr" loop this method used to leave armed.
        """
        if getattr(self, "_stopped", False):
            return
        self._stopped = True

        # Root fix (#281): put the real streams back first — same idiom the worker path
        # already uses in init_worker_logging. Guarded so a foreign redirect installed on
        # top of ours (e.g. pytest's capture) is left alone.
        if isinstance(sys.stdout, StreamToLogger):
            sys.stdout = sys.__stdout__
        stderr = getattr(self, "_stderr", None)
        if stderr is not None:
            if sys.stderr is stderr:
                sys.stderr = sys.__stderr__
            stderr._drain_stderr()

        # Flush and close Slack handler first (while listener is still running)
        if self.slack_handler is not None:
            self.slack_handler.close()

        try:
            # Bounded (#538): a pool worker killed in the middle of writing a record leaves
            # the queue's write lock taken, and stop() would wait for its sentinel for good.
            # The helper cancels the feeder's exit-time join before it sends the sentinel.
            if self.log_listener is not None and not stop_listener_within(
                self.log_listener, _LISTENER_STOP_TIMEOUT_S
            ):
                with contextlib.suppress(Exception):
                    sys.__stderr__.write(
                        "aetherscan: the log listener did not stop; the last records may be "
                        "missing from the log\n"
                    )
            # Note, can't log after this point -- listener thread has stopped
            # All subsequent logs will get queued but never logged
        finally:
            # Dispose of the multiprocessing.Queue's feeder thread, whatever happened above.
            # Once the listener (the consumer) is stopped, a mp.Queue with buffered records
            # left its feeder thread blocked in _feed/_send_bytes on a pipe nobody drains;
            # its exit-time join finalizer then hangs the interpreter (surfaces when a real
            # Logger is built in-process, e.g. the unit tests). close() +
            # cancel_join_thread() drops those undelivered shutdown-time records and lets
            # the process exit cleanly. Both, always: the helper above cancels the join
            # too (before its sentinel), but it may not have got that far.
            if self.log_queue is not None:
                with contextlib.suppress(Exception):
                    self.log_queue.cancel_join_thread()
                    self.log_queue.close()

    # NOTE:
    # currently only title is broadcasted to main channel,
    # since there's a delay in the title vs image appearing in the thread
    # not sure if this is a fundamental limitation to slack webhooks?
    # maybe instead of forcing image to be kept in thread AND broadcast to main,
    # we simply broadcast it to main and forget about keeping it in thread
    # logs can always have text references to where images are saved
    # but the main logs of interest in main are errors & results
    def upload_image_to_slack(
        self,
        file_path: str,
        channels: str | list[str] | None = None,
        title: str | None = None,
        message: str | None = None,
        broadcast: bool = True,
    ) -> bool:
        """
        Upload an image to Slack and return True on success, False otherwise.

        The image goes into the current run's thread. With broadcast=True (default) a link-back
        message is also posted to the main channel — equivalent to ticking the "Also send to
        channel" checkbox in Slack. `channels` overrides the handler's configured channel; if
        None, the configured one is used.
        """
        if self.slack_handler is None:
            logger.debug("Slack handler not initialized, skipping image upload")
            return False

        return self.slack_handler.upload_file(
            file_path=file_path,
            channels=channels,
            title=title,
            initial_comment=message,
            broadcast=broadcast,
        )


def init_logger(
    save_tag: str | None = None, *, log_path: str | None = None, append: bool = False
) -> Logger:
    """
    Initialize global logger instance (call once at startup).

    Pass the effective `log_path` if CLI overrides have yet to be applied. Otherwise the path
    comes from the configured output root and `save_tag`, which defaults to the configured tag.
    Use `append` for a run that adopts an existing tag.
    """
    logger_instance = Logger(save_tag=save_tag, log_path=log_path, append=append)

    # Note, unlike other modules, due to dependency chains,
    # we wait to call register_logger() inside main.py:main()

    return logger_instance


def init_worker_logging(log_queue=None):
    """
    Initialize logging in a multiprocessing worker: reset stdout/stderr to the original streams
    (so the inherited StreamToLogger from the parent doesn't fire), then attach a QueueHandler
    pointing at the main process's shared log queue.

    `log_queue` defaults to the Logger singleton's queue, which fork-started workers inherit.
    Spawn-started processes (e.g. the RoundDataProducer and its pool workers) run a fresh
    interpreter where the singleton doesn't exist — they must pass the queue explicitly
    (a multiprocessing.Queue survives the spawn pickling boundary). Without either, falls back
    to a NullHandler to avoid noise.
    """
    if log_queue is None:
        logger_instance = Logger._instance

        if logger_instance is None:
            logger.warning(
                "No logger instance initialized - disabling worker logging to avoid conflicts"
            )
            logging.getLogger().handlers.clear()
            logging.getLogger().addHandler(logging.NullHandler())
            return

        log_queue = logger_instance.log_queue

    # Reset stdout/stderr to avoid inherited StreamToLogger from parent
    sys.stdout = sys.__stdout__
    sys.stderr = sys.__stderr__

    # Configure process-local logging to use queue
    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.addHandler(ShutdownSafeQueueHandler(log_queue))
    root_logger.setLevel(logging.INFO)


def get_logger() -> Logger | None:
    """Get the global logger instance"""
    logger_instance = Logger._instance

    if logger_instance is None:
        logger.warning("No logger instance initialized")

    return logger_instance


def shutdown_logger():
    """Shutdown the global logger instance (call on exit)"""
    logger_instance = Logger._instance

    if logger_instance is None:
        logger.warning("No logger instance initialized")
        return

    logger_instance.stop()
    Logger._reset()
