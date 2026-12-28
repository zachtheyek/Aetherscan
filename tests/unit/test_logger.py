"""Unit tests for aetherscan.logger.logger:
- StreamToLogger: the file-protocol probe surface that libraries writing to the redirected
  sys.stdout/sys.stderr rely on (tqdm progress bars via huggingface_hub probe isatty(); others
  probe writable()/fileno()).
- log_path_for_tag: the pure tag->path derivation that gives each run its own tag-scoped log file
  (aetherscan_{save_tag}.log) instead of overwriting a single aetherscan.log."""

from __future__ import annotations

import builtins
import contextlib
import gc
import io
import logging
import os
import stat
import sys
import threading
import time
import traceback
import warnings
from logging.handlers import QueueListener
from multiprocessing import Lock
from queue import Full, Queue
from unittest.mock import Mock, patch

import pytest

from aetherscan.logger import logger as logger_module
from aetherscan.logger.logger import (
    Logger,
    ShutdownSafeQueueHandler,
    StreamToLogger,
    init_logger,
    log_path_for_tag,
    shutdown_logger,
    stop_listener_within,
)


class _CaptureHandler(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record):
        self.records.append(record)


@pytest.fixture
def capture_logger():
    log = logging.getLogger("test_stream_to_logger")
    log.setLevel(logging.DEBUG)
    log.propagate = False
    handler = _CaptureHandler()
    log.addHandler(handler)
    yield log, handler
    log.removeHandler(handler)


class TestStreamToLogger:
    @pytest.mark.parametrize("level", [logging.INFO, logging.ERROR])
    def test_unclassified_write_routes_lines_immediately(self, capture_logger, level):
        log, handler = capture_logger
        stream = StreamToLogger(log, level)
        stream.write("line one\nline two")
        assert [r.getMessage() for r in handler.records] == ["line one", "line two"]
        assert all(r.levelno == level for r in handler.records)

    @pytest.mark.parametrize("level", [logging.INFO, logging.WARNING, logging.ERROR])
    def test_classification_is_independent_of_level(self, capture_logger, level):
        log, handler = capture_logger
        stream = StreamToLogger(log, level, classify=True)
        stream.write("notice\nValueError: failure")
        assert [(r.levelno, r.getMessage()) for r in handler.records] == [
            (logging.WARNING, "notice")
        ]
        stream.flush()
        assert (handler.records[-1].levelno, handler.records[-1].getMessage()) == (
            logging.ERROR,
            "ValueError: failure",
        )

    def test_flush_is_safe(self, capture_logger):
        log, _handler = capture_logger
        StreamToLogger(log, logging.INFO).flush()  # must not raise

    def test_stderr_levels_for_multiline_write(self, capture_logger):
        log, handler = capture_logger
        stream = StreamToLogger(log, logging.ERROR, classify=True)
        stream.write(
            "Notice: requests are unauthenticated\n"
            "Traceback (most recent call last):\n"
            '  File "example.py", line 1, in <module>\n'
            "    fail()\n"
            "CustomFailure: failed\n"
        )
        stream.write("Another notice\n")
        stream.write("SyntaxError: invalid syntax\n")
        assert [r.levelno for r in handler.records] == [
            logging.WARNING,
            logging.ERROR,
            logging.ERROR,
            logging.ERROR,
            logging.ERROR,
            logging.WARNING,
            logging.ERROR,
        ]

    def test_stderr_buffers_split_writes_per_thread_through_flush(self, capture_logger):
        log, handler = capture_logger
        stream = StreamToLogger(log, logging.ERROR, classify=True)
        stream.write("Traceback (most re")
        assert handler.records == []
        thread = threading.Thread(target=stream.write, args=("Independent notice\n",))
        thread.start()
        thread.join()
        stream.write("cent call last):\n  frame\nValueErr")
        stream.write("or: broken")
        stream.flush()
        stream.write("\nAfterwards\n")
        assert [(r.getMessage(), r.levelno) for r in handler.records] == [
            ("Independent notice", logging.WARNING),
            ("Traceback (most recent call last):", logging.ERROR),
            ("  frame", logging.ERROR),
            ("ValueError: broken", logging.ERROR),
            ("Afterwards", logging.WARNING),
        ]

    def test_stderr_traceback_and_python_warning(self, capture_logger, monkeypatch):
        log, handler = capture_logger
        stream = StreamToLogger(log, logging.ERROR, classify=True)
        monkeypatch.setattr(sys, "stderr", stream)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            warnings.warn("ordinary warning", stacklevel=1)
        [warning] = caught
        stream.write(
            warnings.formatwarning(
                warning.message, warning.category, warning.filename, warning.lineno
            )
        )
        try:
            raise RuntimeError("broken")
        except RuntimeError:
            traceback.print_exc()

        records = handler.records
        assert "UserWarning: ordinary warning" in records[0].getMessage()
        traceback_start = next(
            i for i, record in enumerate(records) if record.msg.startswith("Traceback")
        )
        assert all(r.levelno == logging.WARNING for r in records[:traceback_start])
        assert all(r.levelno == logging.ERROR for r in records[traceback_start:])
        assert records[-1].getMessage() == "RuntimeError: broken"

    @pytest.mark.parametrize("kind", ["plain", "explicit-chain", "implicit-chain", "multiline"])
    def test_stderr_real_traceback_ends_before_next_write(self, capture_logger, kind):
        log, handler = capture_logger
        stream = StreamToLogger(log, logging.ERROR, classify=True)
        try:
            if kind == "plain":
                raise ValueError("boom")
            if kind == "multiline":
                raise ValueError("first\nsecond")
            try:
                raise KeyError("inner")
            except KeyError as error:
                if kind == "explicit-chain":
                    raise ValueError("outer") from error
                raise ValueError("outer")  # noqa: B904 - exercise implicit chaining
        except ValueError:
            expected = traceback.format_exc().splitlines()
            traceback.print_exc(file=stream)

        stream.write("Notice: requests are unauthenticated\n")

        assert [(record.levelno, record.getMessage()) for record in handler.records] == [
            *((logging.ERROR, line.rstrip()) for line in expected if line.strip()),
            (logging.WARNING, "Notice: requests are unauthenticated"),
        ]

    def test_stderr_continuation_within_same_write(self, capture_logger):
        log, handler = capture_logger
        stream = StreamToLogger(log, logging.ERROR, classify=True)
        try:
            raise ValueError("boom")
        except ValueError:
            stream.write(traceback.format_exc() + "tail of the same write\n")

        stream.write("Separate notice\n")

        assert len(handler.records) > 2
        assert all(r.levelno == logging.ERROR and r.getMessage() for r in handler.records[:-1])
        assert handler.records[-2].getMessage() == "tail of the same write"
        assert (handler.records[-1].levelno, handler.records[-1].getMessage()) == (
            logging.WARNING,
            "Separate notice",
        )

    def test_stderr_multiline_message_from_the_default_excepthook(self, capture_logger):
        log, handler = capture_logger
        stream = StreamToLogger(log, logging.ERROR, classify=True)
        # The interpreter's excepthook writes an uncaught exception in these pieces: the type,
        # the separator, the whole message, and the final newline on its own.
        for piece in (
            "Traceback (most recent call last):\n",
            '  File "run.py", line 1, in <module>\n',
            "ValueError",
            ": ",
            "first line\nsecond line\nthird line",
            "\n",
            "Notice after\n",
        ):
            stream.write(piece)

        assert [(record.levelno, record.getMessage()) for record in handler.records] == [
            (logging.ERROR, "Traceback (most recent call last):"),
            (logging.ERROR, '  File "run.py", line 1, in <module>'),
            (logging.ERROR, "ValueError: first line"),
            (logging.ERROR, "second line"),
            (logging.ERROR, "third line"),
            (logging.WARNING, "Notice after"),
        ]

    @pytest.mark.skipif(sys.version_info < (3, 11), reason="ExceptionGroup needs Python 3.11")
    def test_stderr_real_exception_group_ends_before_next_write(self, capture_logger):
        log, handler = capture_logger
        stream = StreamToLogger(log, logging.ERROR, classify=True)
        try:
            raise builtins.ExceptionGroup("group", [ValueError("first"), KeyError("second")])
        except builtins.ExceptionGroup as error:
            expected = "".join(traceback.format_exception(error)).splitlines()
            traceback.print_exception(error, file=stream)

        stream.write("Notice after group\n")

        assert [(record.levelno, record.getMessage()) for record in handler.records] == [
            *((logging.ERROR, line.rstrip()) for line in expected if line.strip()),
            (logging.WARNING, "Notice after group"),
        ]

    def test_stderr_logging_handler_error(self, capture_logger, monkeypatch):
        log, handler = capture_logger
        stream = StreamToLogger(log, logging.ERROR, classify=True)
        monkeypatch.setattr(sys, "stderr", stream)
        monkeypatch.setattr(logging, "raiseExceptions", True)

        class BrokenHandler(logging.Handler):
            def emit(self, record):
                try:
                    raise OSError("emit failed")
                except OSError:
                    self.handleError(record)

        record = logging.LogRecord("broken", logging.INFO, __file__, 1, "message", (), None)
        BrokenHandler().handle(record)

        lines = [(record.levelno, record.getMessage()) for record in handler.records]
        summary = lines.index((logging.ERROR, "OSError: emit failed"))
        assert lines[:2] == [
            (logging.ERROR, "--- Logging error ---"),
            (logging.ERROR, "Traceback (most recent call last):"),
        ]
        assert all(level == logging.ERROR for level, _ in lines[:summary])
        assert (logging.WARNING, "Call stack:") in lines[summary + 1 :]
        assert (logging.WARNING, "Message: 'message'") in lines[summary + 1 :]
        assert (logging.WARNING, "Arguments: ()") in lines[summary + 1 :]
        assert all(message for _, message in lines)

    @pytest.mark.parametrize(
        ("fixture", "separate_warning"),
        [
            pytest.param(
                "ValueError: first line\nsecond line\n", "second line", id="multiline-message"
            ),
            pytest.param("ValueError: with note\nnote line\n", "note line", id="exception-note"),
            pytest.param("keyerr_custom.<locals>.Boom\n", None, id="custom-exception"),
            pytest.param(
                "ZeroDivisionError: division by zero\n\n"
                "During handling of the above exception, another exception occurred:\n\n"
                "Traceback (most recent call last):\n  frame\nValueError: inner\n",
                None,
                id="implicit-chain",
            ),
            pytest.param(
                "ZeroDivisionError: division by zero\n\n"
                "The above exception was the direct cause of the following exception:\n\n"
                "Traceback (most recent call last):\n  frame\nRuntimeError: outer\n",
                None,
                id="explicit-cause",
            ),
        ],
    )
    def test_stderr_review_traceback_fixtures(self, capture_logger, fixture, separate_warning):
        log, handler = capture_logger
        stream = StreamToLogger(log, logging.ERROR, classify=True)
        lines = f"Traceback (most recent call last):\n  frame\n{fixture}".splitlines()
        for line in lines:
            stream.write(f"{line}\n")
        stream.write("Next notice\n")
        assert [(r.levelno, r.getMessage()) for r in handler.records] == [
            *(
                (logging.WARNING if line == separate_warning else logging.ERROR, line)
                for line in lines
                if line
            ),
            (logging.WARNING, "Next notice"),
        ]

    @pytest.mark.parametrize(
        ("fixture", "level"),
        [
            pytest.param(
                "  + Exception Group Traceback (most recent call last):\n"
                '  |   File "example.py", line 19, in group\n'
                "  |     raise ExceptionGroup(...)\n"
                "  | ExceptionGroup: grp (2 sub-exceptions)\n"
                "  +-+---------------- 1 ----------------\n"
                "    | ValueError: a\n"
                "    +---------------- 2 ----------------\n"
                "    | TypeError: b\n"
                "    +------------------------------------\n",
                logging.ERROR,
                id="exception-group",
            ),
            pytest.param(
                "Exception in thread worker:\nTraceback (most recent call last):\n"
                '  File "threading.py", line 1075, in _bootstrap_inner\n'
                "    self.run()\nZeroDivisionError: division by zero\n",
                logging.ERROR,
                id="thread-exception",
            ),
            pytest.param(
                "example.py:33: DeprecationWarning: deprecated thing\n"
                '  warnings.warn("deprecated thing", DeprecationWarning)\n',
                logging.WARNING,
                id="deprecation-warning",
            ),
        ],
    )
    def test_stderr_review_group_thread_and_warning(self, capture_logger, fixture, level):
        log, handler = capture_logger
        stream = StreamToLogger(log, logging.ERROR, classify=True)
        stream.write(fixture)
        stream.write("Next notice\n")
        assert [(record.levelno, record.getMessage()) for record in handler.records] == [
            *((level, line) for line in fixture.splitlines()),
            (logging.WARNING, "Next notice"),
        ]

    def test_stderr_blank_ends_truncated_traceback(self, capture_logger):
        log, handler = capture_logger
        stream = StreamToLogger(log, logging.ERROR, classify=True)
        stream.write('Traceback (most recent call last):\n  File "x", line 1\r')
        stream.write("\n  missing()\n\n  a later indented notice\n")
        stream.write("  Traceback (most recent call last):\nValueError: boom\n")
        stream.write("Another notice\n")
        assert [(r.levelno, r.getMessage()) for r in handler.records] == [
            (logging.ERROR, "Traceback (most recent call last):"),
            (logging.ERROR, '  File "x", line 1'),
            (logging.ERROR, "  missing()"),
            (logging.WARNING, "  a later indented notice"),
            (logging.ERROR, "  Traceback (most recent call last):"),
            (logging.ERROR, "ValueError: boom"),
            (logging.WARNING, "Another notice"),
        ]

    def test_stderr_capped_pieces_keep_their_line_level(self, capture_logger):
        log, handler = capture_logger
        stream = StreamToLogger(log, logging.ERROR, classify=True)
        stack_start = "  " + "x" * 8190
        notice_start = "n" * 8192
        stream.write(f"Traceback (most recent call last):\n{stack_start}stack tail")
        stream.write("\nCustomFailure: boom\n")
        stream.write(f"{notice_start}ValueError: part of notice\n")

        assert [(record.levelno, record.getMessage()) for record in handler.records] == [
            (logging.ERROR, "Traceback (most recent call last):"),
            (logging.ERROR, stack_start),
            (logging.ERROR, "stack tail"),
            (logging.ERROR, "CustomFailure: boom"),
            (logging.WARNING, notice_start),
            (logging.WARNING, "ValueError: part of notice"),
        ]

    def test_stderr_caps_fragments_and_runs_in_linear_time(self, capture_logger):
        log, handler = capture_logger
        stream = StreamToLogger(log, logging.ERROR, classify=True)
        started = time.perf_counter()
        for _ in range(20_000):
            stream.write("x" * 100)
        elapsed = time.perf_counter() - started
        assert elapsed < 5, f"20,000 writes took {elapsed:.3f}s"
        assert len(handler.records) == 2_000_000 // 8192
        stream.flush()
        assert sum(len(r.getMessage()) for r in handler.records) == 2_000_000
        assert all(len(r.getMessage()) <= 8192 for r in handler.records)
        assert all(r.levelno == logging.WARNING for r in handler.records)

    def test_stderr_caps_utf8_without_splitting_characters(self, capture_logger):
        log, handler = capture_logger
        stream = StreamToLogger(log, logging.ERROR, classify=True)
        line = "x" + "🌈" * 5000
        stream.write(line + "\n")
        assert "".join(r.getMessage() for r in handler.records) == line
        assert all(len(r.getMessage().encode()) <= 8192 for r in handler.records)

    def test_stderr_carriage_return_emits_progress(self, capture_logger):
        log, handler = capture_logger
        stream = StreamToLogger(log, logging.ERROR, classify=True)
        for update in ("\r 10%|#", "\r 20%|##", "\r100%|###"):
            stream.write(update)
        assert [(r.levelno, r.getMessage()) for r in handler.records] == [
            (logging.WARNING, " 10%|#"),
            (logging.WARNING, " 20%|##"),
        ]
        stream.flush()
        assert handler.records[-1].getMessage() == "100%|###"

    @pytest.mark.parametrize("level", [logging.INFO, logging.ERROR])
    def test_stream_decodes_bytes_with_replacement(self, capture_logger, level):
        log, handler = capture_logger
        StreamToLogger(log, level).write(b"bytes line \xff\n")
        assert [r.getMessage() for r in handler.records] == ["bytes line \ufffd"]

    def test_stderr_flush_only_emits_callers_unfinished_line(self, capture_logger):
        log, handler = capture_logger
        stream = StreamToLogger(log, logging.ERROR, classify=True)
        waiting = threading.Event()
        release = threading.Event()

        def worker():
            stream.write("worker tail")
            waiting.set()
            release.wait(5)
            stream.flush()

        thread = threading.Thread(target=worker)
        thread.start()
        try:
            assert waiting.wait(2)
            stream.write("caller tail")
            stream.flush()
            assert [r.getMessage() for r in handler.records] == ["caller tail"]
        finally:
            release.set()
            thread.join()
        assert [r.getMessage() for r in handler.records] == ["caller tail", "worker tail"]

    def test_stderr_drain_logs_every_tail_and_ends_the_redirect(self, capture_logger, monkeypatch):
        log, handler = capture_logger
        stream = StreamToLogger(log, logging.ERROR, classify=True)
        original_stderr = io.StringIO()
        monkeypatch.setattr(sys, "__stderr__", original_stderr)

        stream.write("complete notice\nValueError: this thread's tail")
        other = threading.Thread(target=stream.write, args=("another thread's tail",))
        other.start()
        other.join(10)
        stream._drain_stderr()
        stream._drain_stderr()  # nothing is left to log a second time

        assert [(r.levelno, r.getMessage()) for r in handler.records] == [
            (logging.WARNING, "complete notice"),
            (logging.ERROR, "ValueError: this thread's tail"),
            (logging.WARNING, "another thread's tail"),
        ]
        assert all(state.closed and not state.fragments for state in stream._states)
        # From here on the text goes to the original stderr: for a thread that wrote
        # before, and for one whose first write comes now.
        stream.write("after shutdown\n")
        first_write = threading.Thread(target=stream.write, args=("a new thread\n",))
        first_write.start()
        first_write.join(10)
        assert original_stderr.getvalue() == "after shutdown\na new thread\n"
        assert len(handler.records) == 3

    def test_stderr_drain_does_not_wait_for_a_write_in_progress(self, capture_logger):
        log, handler = capture_logger
        stream = StreamToLogger(log, logging.ERROR, classify=True)
        stuck = threading.Event()
        release = threading.Event()

        def block_one_record(record):
            if record.getMessage() == "stuck notice":
                stuck.set()
                release.wait(60)
            return True

        log.addFilter(block_one_record)
        writer = threading.Thread(
            target=stream.write, args=("stuck notice\nValueError: its tail",), daemon=True
        )
        writer.start()
        try:
            assert stuck.wait(10)
            stream._drain_stderr()
            # Returned while the writer is still inside its logging call, with its tail.
            assert writer.is_alive(), "the writer was meant to be stuck while the drain ran"
            assert [(r.levelno, r.getMessage()) for r in handler.records] == [
                (logging.ERROR, "ValueError: its tail")
            ]
        finally:
            release.set()
            writer.join(10)
            log.removeFilter(block_one_record)

        assert not writer.is_alive()
        assert sorted(r.getMessage() for r in handler.records) == [
            "ValueError: its tail",
            "stuck notice",
        ]

    def test_stderr_drain_inside_the_threads_own_write_does_not_deadlock(
        self, capture_logger, monkeypatch
    ):
        # A signal handler that runs cleanup interrupts the main thread wherever it is,
        # including while it holds its own line state's lock.
        log, handler = capture_logger
        stream = StreamToLogger(log, logging.ERROR, classify=True)
        original_stderr = io.StringIO()
        monkeypatch.setattr(sys, "__stderr__", original_stderr)
        level_of = stream._stderr_level
        cleanups = []

        def cleanup_while_classifying(state, line):
            if line == "interrupted here" and not cleanups:
                # The interrupted frame holds the lock: this is the case under test.
                lock = state.lock
                cleanups.append(lock._is_owned() if hasattr(lock, "_is_owned") else lock.locked())
                stream._drain_stderr()
            return level_of(state, line)

        monkeypatch.setattr(stream, "_stderr_level", cleanup_while_classifying)

        def write():
            stream.write("unfinished")
            stream.write(" line\ninterrupted here\n")
            stream.write("after shutdown\n")

        writer = threading.Thread(target=write, daemon=True)
        writer.start()
        writer.join(10)

        assert not writer.is_alive(), "the drain waited for a lock its own thread holds"
        assert cleanups == [True]
        assert [record.getMessage() for record in handler.records] == [
            "unfinished line",
            "interrupted here",
        ]
        assert original_stderr.getvalue() == "after shutdown\n"
        [state] = stream._states
        assert state.closed and not state.fragments

    def test_stderr_write_needs_no_lock_that_another_thread_holds(self, capture_logger):
        # A worker process forked while another thread is inside a write inherits that
        # thread's lock in its held state, for good. Its own writes must not need it.
        log, handler = capture_logger
        stream = StreamToLogger(log, logging.ERROR, classify=True)
        other = threading.Thread(target=stream.write, args=("another thread's notice\n",))
        other.start()
        other.join(10)
        [other_state] = stream._states
        wrote_once = threading.Event()
        write_again = threading.Event()

        def write_twice():
            stream.write("first write of a second thread\n")
            wrote_once.set()
            write_again.wait(30)
            stream.write("its second write\n")

        second = threading.Thread(target=write_twice, daemon=True)
        third = threading.Thread(target=stream.write, args=("a third thread\n",), daemon=True)
        second.start()
        assert wrote_once.wait(10)
        with other_state.lock:
            write_again.set()
            second.join(10)
            third.start()
            third.join(10)
            assert not second.is_alive() and not third.is_alive()

        assert [record.getMessage() for record in handler.records] == [
            "another thread's notice",
            "first write of a second thread",
            "its second write",
            "a third thread",
        ]
        # Nor does the stream own a lock that all threads would share.
        assert [
            name
            for name, value in vars(stream).items()
            if hasattr(value, "acquire") and hasattr(value, "release")
        ] == []

    def test_stderr_flush_after_drain_goes_to_the_original_stream(
        self, capture_logger, monkeypatch
    ):
        log, handler = capture_logger
        stream = StreamToLogger(log, logging.ERROR, classify=True)
        flushes = []
        original_stderr = io.StringIO()
        monkeypatch.setattr(original_stderr, "flush", lambda: flushes.append("original"))
        monkeypatch.setattr(sys, "__stderr__", original_stderr)
        monkeypatch.setattr(stream, "_flush_handlers", lambda: flushes.append("handlers"))

        stream.flush()
        assert flushes == ["handlers"]
        stream._drain_stderr()
        assert flushes == ["handlers", "handlers"]
        # A thread whose first use of the stream is a flush after shutdown follows the
        # stream's state, like a thread that has used it before.
        fresh = threading.Thread(target=stream.flush)
        fresh.start()
        fresh.join(10)
        stream.flush()
        assert flushes == ["handlers", "handlers", "original", "original"]
        assert handler.records == []

    def test_isatty_is_false(self, capture_logger):
        # The exact probe that killed the hf_upload stage: huggingface_hub's tqdm progress
        # machinery calls sys.stdout.isatty() on the redirected stream.
        log, _handler = capture_logger
        assert StreamToLogger(log, logging.INFO).isatty() is False

    def test_capability_probes(self, capture_logger):
        log, _handler = capture_logger
        stream = StreamToLogger(log, logging.INFO)
        assert stream.writable() is True
        assert stream.readable() is False

    def test_fileno_raises_unsupported_operation(self, capture_logger):
        # io.UnsupportedOperation subclasses both OSError and ValueError — the two types
        # libraries guard fileno() probes against (matching io.StringIO's behavior).
        log, _handler = capture_logger
        stream = StreamToLogger(log, logging.INFO)
        with pytest.raises(io.UnsupportedOperation):
            stream.fileno()
        assert issubclass(io.UnsupportedOperation, OSError)
        assert issubclass(io.UnsupportedOperation, ValueError)


class TestLogPathForTag:
    """The pure tag->path derivation (issue #215): each run's log lives at
    {output_path}/logs/aetherscan_{save_tag}.log."""

    def test_explicit_tag(self):
        # An explicit --save-tag (e.g. test_v30) names the file aetherscan_test_v30.log.
        path = log_path_for_tag("/datax/out", "test_v30")
        assert path == os.path.join("/datax/out", "logs", "aetherscan_test_v30.log")
        assert os.path.basename(path) == "aetherscan_test_v30.log"

    def test_timestamp_default_tag(self):
        # Untagged runs fall back to the import-time YYYYMMDD_HHMMSS tag; it flows into the
        # filename unchanged, so even untagged runs stop clobbering each other.
        tag = "20260723_141516"
        path = log_path_for_tag("/datax/out", tag)
        assert path == os.path.join("/datax/out", "logs", f"aetherscan_{tag}.log")

    def test_different_tags_yield_distinct_files_same_dir(self):
        # The crux of #215: two tags -> two separate files under the same logs/ dir; neither
        # overwrites the other.
        a = log_path_for_tag("/out", "final_v1")
        b = log_path_for_tag("/out", "final_v2")
        assert a != b
        assert os.path.dirname(a) == os.path.dirname(b) == os.path.join("/out", "logs")


class TestLoggerUsesTaggedPath:
    """Light integration check that Logger actually builds its FileHandler from the tagged path."""

    def test_logger_targets_tag_named_file(self):
        # A Logger built with an explicit tag points log_path (and its FileHandler) at the
        # tag-named file under the config's output_path, and creates it. get_config() is the
        # conftest-initialized singleton (output_path scoped to tmp_path); shutdown_logger()
        # tears the singleton down so it can't leak into the next test.
        from aetherscan.config import get_config  # noqa: PLC0415

        output_path = get_config().output_path
        try:
            instance = Logger(save_tag="test_v30")
            assert instance.log_path == log_path_for_tag(output_path, "test_v30")
            assert os.path.basename(instance.log_path) == "aetherscan_test_v30.log"
            assert os.path.exists(instance.log_path)
        finally:
            shutdown_logger()

    def test_logger_falls_back_to_config_tag_when_omitted(self):
        # No save_tag passed (the untagged-run / default-timestamp-tag path, arguably more
        # common than the explicit-tag path) — Logger must fall back to
        # config.checkpoint.save_tag rather than name the file after a None/sentinel tag.
        from aetherscan.config import get_config  # noqa: PLC0415

        config = get_config()
        try:
            instance = Logger()
            expected = log_path_for_tag(config.output_path, config.checkpoint.save_tag)
            assert instance.log_path == expected
            assert os.path.exists(instance.log_path)
        finally:
            shutdown_logger()


class TestLoggerLogPathAndAppend:
    """The constructor's own contract for `log_path` and `append` (main() is one caller)."""

    def test_log_path_wins_over_the_tag(self, tmp_path):
        path = tmp_path / "elsewhere" / "run.log"
        try:
            instance = Logger(save_tag="test_v30", log_path=str(path))
            assert instance.log_path == str(path)
            assert path.exists()
        finally:
            shutdown_logger()
        from aetherscan.config import get_config  # noqa: PLC0415

        assert not os.path.exists(log_path_for_tag(get_config().output_path, "test_v30"))

    def test_append_creates_a_missing_directory_and_writes_no_marker(self, tmp_path):
        path = tmp_path / "not" / "yet" / "there" / "run.log"
        try:
            Logger(log_path=str(path), append=True)
        finally:
            shutdown_logger()
        assert "Logger initialized at" in path.read_text()
        assert "New process continues" not in path.read_text()

    def test_append_continues_and_fresh_empties(self, tmp_path):
        path = tmp_path / "run.log"
        path.write_text("Earlier attempt\n")
        try:
            Logger(log_path=str(path), append=True)
        finally:
            shutdown_logger()
        lines = path.read_text().splitlines()
        assert lines[0] == "Earlier attempt"
        assert "New process continues this run's log" in lines[1]
        try:
            Logger(log_path=str(path))
        finally:
            shutdown_logger()
        assert "Earlier attempt" not in path.read_text()

    def test_a_bare_file_name_is_a_file_in_the_working_directory(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        try:
            instance = Logger(log_path="run.log")
            assert instance.log_path == "run.log"
        finally:
            shutdown_logger()
        assert "Logger initialized at: run.log" in (tmp_path / "run.log").read_text()


@pytest.fixture
def startup_logging(monkeypatch):
    import tensorflow as tf  # noqa: PLC0415

    root = logging.getLogger()
    tf_logger = tf.get_logger()
    warnings_logger = logging.getLogger("py.warnings")
    console = io.StringIO()
    original_levels = {}
    for log in (root, tf_logger, warnings_logger):
        handlers = [] if log is warnings_logger else [logging.NullHandler(), logging.NullHandler()]
        monkeypatch.setattr(log, "handlers", handlers)
        original_levels[log] = log.level
        log.setLevel(logging.ERROR)
    monkeypatch.setattr(tf_logger, "propagate", False)
    monkeypatch.setattr(logging, "_warnings_showwarning", logging._warnings_showwarning)
    monkeypatch.setattr(warnings, "showwarning", warnings.showwarning)

    files, queues, threads, slack_handlers = [], [], [], []
    open_file, queue_factory, start = logging.FileHandler, logger_module.Queue, QueueListener.start

    def file_handler(*args, **kwargs):
        handler = open_file(*args, **kwargs)
        files.append(handler)
        return handler

    def queue(*args):
        result = queue_factory(*args)
        queues.append(result)
        return result

    def start_listener(listener):
        start(listener)
        threads.append((listener, listener._thread))

    def slack_handler(**kwargs):
        handler = logging.NullHandler()
        handler.start_run = Mock()
        slack_handlers.append(handler)
        return handler

    monkeypatch.setattr(logging, "FileHandler", file_handler)
    monkeypatch.setattr(logger_module, "Queue", queue)
    monkeypatch.setattr(QueueListener, "start", start_listener)
    monkeypatch.setattr(logger_module, "SlackHandler", slack_handler)
    monkeypatch.setenv("SLACK_BOT_TOKEN", "fake-token")
    monkeypatch.setenv("SLACK_CHANNEL", "fake-channel")
    monkeypatch.setenv("TF_CPP_MIN_LOG_LEVEL", "2")

    def state():
        return (
            tuple(root.handlers),
            root.level,
            sys.stdout,
            sys.stderr,
            # The list object (start-up must put the same one back) and its contents (it
            # must not have been mutated in place).
            tf_logger.handlers,
            tuple(tf_logger.handlers),
            tf_logger.level,
            tf_logger.propagate,
            tuple(warnings_logger.handlers),
            warnings_logger.level,
            logging._warnings_showwarning,
            warnings.showwarning,
            os.environ.get("TF_CPP_MIN_LOG_LEVEL"),
        )

    try:
        yield state, files, queues, threads, slack_handlers, console
    finally:
        # Clean up a regression as well, including resources the old singleton cannot stop.
        root.handlers.clear()
        for listener, thread in threads:
            if thread.is_alive():
                assert stop_listener_within(listener, 5)
        for result in queues:
            result.cancel_join_thread()
            result.close()
        for handler in [*files, *slack_handlers]:
            handler.close()
        Logger._reset()
        for log, level in original_levels.items():
            log.setLevel(level)


def _assert_logger_retry(path, console):
    with patch.object(sys, "stdout", console):
        instance = init_logger(log_path=str(path))
        try:
            assert instance is Logger._instance
            logging.getLogger("startup_retry").error("retry record one")
            sys.stdout.write("retry record two\n")
        finally:
            shutdown_logger()
    lines = path.read_text().splitlines()
    console_lines = console.getvalue().splitlines()
    for message in ("retry record one", "retry record two"):
        for output in (lines, console_lines):
            assert sum(line.endswith(f" | {message}") for line in output) == 1


@pytest.fixture
def gc_disabled():
    # Let earlier tests' shutdown finish before measuring a new queue.
    for thread in threading.enumerate():
        if thread.name == "QueueFeederThread":
            thread.join(timeout=2)
            assert not thread.is_alive()
    # Warm the multiprocessing resource tracker before taking the descriptor baseline.
    Lock()
    gc.collect()
    gc.disable()
    try:
        yield
    finally:
        gc.enable()


def _count_fifo_descriptors():
    count = 0
    for entry in os.listdir("/dev/fd"):
        try:
            mode = os.fstat(int(entry)).st_mode
        except (OSError, ValueError):
            continue
        count += stat.S_ISFIFO(mode)
    return count


def _wait_for_queue_cleanup(fifos_before, listeners):
    deadline = time.monotonic() + 2
    poll = threading.Event()
    while True:
        counts = (
            _count_fifo_descriptors(),
            sum(thread.name == "QueueFeederThread" for thread in threading.enumerate()),
            sum(thread.is_alive() for thread in listeners),
        )
        remaining = deadline - time.monotonic()
        if counts == (fifos_before, 0, 0) or remaining <= 0:
            return counts
        poll.wait(min(0.01, remaining))


@pytest.mark.parametrize(
    "stage", ["directory", "file", "tensorflow", "listener", "final", "append"]
)
def test_failed_logger_start_rolls_back(stage, tmp_path, monkeypatch, startup_logging, gc_disabled):
    state, files, queues, threads, slack_handlers, console = startup_logging
    logging.captureWarnings(False)
    if stage == "append":
        logging.captureWarnings(True)
        monkeypatch.delenv("TF_CPP_MIN_LOG_LEVEL", raising=False)
    else:
        monkeypatch.setenv("TF_CPP_MIN_LOG_LEVEL", "2")
    before = state()
    fifos_before = _count_fifo_descriptors()
    path = tmp_path / "run.log"
    previous = b"earlier attempt without a newline"
    error = OSError("injected logger startup failure")
    expected = pytest.raises(OSError, match="injected logger startup failure")

    def fail(*args, **kwargs):
        raise error

    with monkeypatch.context() as inject:
        if stage == "directory":
            parent = tmp_path / "not-a-directory"
            parent.touch()
            path = parent / "run.log"
            expected = pytest.raises(FileExistsError)
        elif stage == "file":
            inject.setattr(logging, "FileHandler", fail)
        elif stage == "tensorflow":
            inject.setitem(sys.modules, "tensorflow", None)
            expected = pytest.raises(ModuleNotFoundError, match="tensorflow")
        elif stage == "listener":
            start = QueueListener.start

            def start_then_fail(listener):
                start(listener)
                raise error

            inject.setattr(QueueListener, "start", start_then_fail)
        else:
            path.write_bytes(previous)
            info = logger_module.logger.info

            def log_then_fail(message):
                assert isinstance(sys.stdout, StreamToLogger)
                assert isinstance(sys.stderr, StreamToLogger)
                warnings.showwarning("startup warning", UserWarning, __file__, 1)
                info(message)
                raise error

            inject.setattr(logger_module.logger, "info", log_then_fail)

        with expected:
            init_logger(log_path=str(path), append=stage == "append")

    if stage == "directory":
        assert Logger._instance is None
    elif stage == "file":
        assert state()[:2] == before[:2]
    elif stage == "tensorflow":
        assert files and all(handler.stream is None for handler in files)
    elif stage == "listener":
        assert threads and all(not thread.is_alive() for _, thread in threads)
    elif stage == "final":
        assert state()[2:4] == before[2:4]
    if stage in {"final", "append"}:
        assert path.read_bytes() == previous
        assert files and queues and threads and slack_handlers

    assert Logger._instance is None
    assert state() == before
    assert all(not thread.is_alive() for _, thread in threads)
    assert all(result._closed and result._joincancelled for result in queues)
    listener_threads = [thread for _, thread in threads]
    assert _wait_for_queue_cleanup(fifos_before, listener_threads) == (fifos_before, 0, 0)
    assert all(handler.stream is None and handler._closed for handler in files)
    for handler in slack_handlers:
        assert handler._closed
        handler.start_run.assert_not_called()
    _assert_logger_retry(tmp_path / "retry.log", console)


@pytest.mark.parametrize(
    ("result", "detail"),
    [
        (False, ""),
        (RuntimeError("injected Slack failure"), " (RuntimeError: injected Slack failure)"),
        (True, ""),
    ],
    ids=["false", "raises", "true"],
)
def test_slack_start_warns_only_on_failure(result, detail, tmp_path, monkeypatch, startup_logging):
    make_handler = logger_module.SlackHandler

    def slack_handler(**kwargs):
        handler = make_handler(**kwargs)
        if isinstance(result, Exception):
            handler.start_run.side_effect = result
        else:
            handler.start_run.return_value = result
        return handler

    monkeypatch.setattr(logger_module, "SlackHandler", slack_handler)
    path = tmp_path / "run.log"
    instance = init_logger(log_path=str(path))
    try:
        instance.slack_handler.start_run.assert_called_once_with()
        assert instance is Logger._instance
        assert instance.log_listener._thread.is_alive()
        logger_module.logger.info("logging after Slack startup")
    finally:
        shutdown_logger()

    lines = path.read_text().splitlines()
    summary_warnings = [line for line in lines if "The Slack run summary was not posted" in line]
    if result is True:
        assert summary_warnings == []
    else:
        assert len(summary_warnings) == 1
        assert summary_warnings[0].endswith(
            f" | WARNING | The Slack run summary was not posted{detail}; "
            "this run's Slack messages, if Slack can be reached, go to the channel "
            "without a thread."
        )
    assert any(line.endswith(" | logging after Slack startup") for line in lines)


@pytest.mark.parametrize("backlog", [True, False], ids=["backlog", "before-first-record"])
def test_failed_start_closes_queue_pipe_without_gc(
    backlog, tmp_path, monkeypatch, gc_disabled, record_property
):
    monkeypatch.setattr(logger_module.get_config().logger, "slack_enabled", False)
    listeners = []
    start = QueueListener.start

    def track_listener(listener):
        start(listener)
        listeners.append(listener._thread)

    path = tmp_path / "run.log"
    fds_before = len(os.listdir("/dev/fd"))
    fifos_before = _count_fifo_descriptors()

    def produce():
        log = logging.getLogger("startup_backlog")
        payload = "x" * 200
        for index in range(2_000):
            log.warning(f"{payload} {index}")

    def fail(*args):
        if backlog:
            producer = threading.Thread(target=produce, daemon=True)
            producer.start()
            producer.join(timeout=2)
            assert not producer.is_alive()
        raise OSError("injected startup failure")

    if backlog:
        monkeypatch.setattr(QueueListener, "start", track_listener)
        monkeypatch.setattr(logger_module.logger, "info", fail)
    else:
        monkeypatch.setattr(QueueListener, "start", fail)
    with pytest.raises(OSError, match="injected startup failure"):
        init_logger(log_path=str(path))

    counts = _wait_for_queue_cleanup(fifos_before, listeners)
    record_property("before_fifos_feeders_listeners", (fifos_before, 0, 0))
    record_property("after_fifos_feeders_listeners", counts)
    assert counts == (fifos_before, 0, 0), "FIFO descriptor, queue feeder, and listener counts"

    # The retained exception can keep the queue and its macOS semaphore descriptors
    # alive until collection, after the feeder has closed the pipe.
    gc.collect()
    fds_after = len(os.listdir("/dev/fd"))
    record_property("before_total_descriptors", fds_before)
    record_property("after_gc_total_descriptors", fds_after)
    assert fds_after == fds_before
    assert path.read_bytes() == b""


def test_startup_queue_listener_holds_records_until_ready_and_drops_them_on_abort():
    delivered = threading.Event()

    class SignalHandler(logging.Handler):
        def emit(self, record):
            delivered.set()

    handler = SignalHandler()
    record = logging.LogRecord("startup_probe", logging.INFO, __file__, 1, "queued", (), None)
    for abort in (False, True):
        delivered.clear()
        queue = Queue()
        listener = logger_module._StartupQueueListener(queue, handler)
        listener.start()
        thread = listener._thread
        try:
            assert thread is not None, "QueueListener.start() did not expose its listener thread"
            queue.put_nowait(record)
            assert not delivered.wait(0.05), "QueueListener.start() bypassed the startup gate"
            if abort:
                # Shorten the production timeout so a changed stdlib contract fails here.
                with patch.object(logger_module, "_LISTENER_STOP_TIMEOUT_S", 1):
                    listener.abort_start()
                assert not thread.is_alive(), "The listener thread survived startup abort"
                assert not delivered.is_set(), "The aborted listener delivered a record"
            else:
                listener.ready.set()
                assert delivered.wait(1), "The ready listener did not deliver its queued record"
        finally:
            listener.ready.set()
            listener.enqueue_sentinel()
            if thread is not None:
                thread.join(timeout=1)
                assert not thread.is_alive(), "The listener thread survived test cleanup"


def test_abort_start_drains_full_queue(monkeypatch, gc_disabled):
    fifos_before = _count_fifo_descriptors()
    queue = logger_module.Queue(1)
    listener = logger_module._StartupQueueListener(queue)
    put = queue.put
    rejected = False

    def put_with_full_sentinel(item, block=True, timeout=None):
        nonlocal rejected
        if item is listener._sentinel and not block and not rejected:
            rejected = True
            raise Full
        put(item, block, timeout)

    monkeypatch.setattr(queue, "put", put_with_full_sentinel)
    monkeypatch.setattr(logger_module, "_LISTENER_STOP_TIMEOUT_S", 1)
    put("pending record")
    listener.start()
    thread = listener._thread
    try:
        start = time.monotonic()
        listener.abort_start()
        elapsed = time.monotonic() - start
        alive_after_abort = thread.is_alive()
    finally:
        if thread.is_alive():
            put(listener._sentinel, timeout=1)
        thread.join(timeout=1)
        queue.cancel_join_thread()
        queue.close()

    assert not alive_after_abort, f"Listener still alive after {elapsed:.3f}s abort"
    assert elapsed < 1.5
    assert _wait_for_queue_cleanup(fifos_before, [thread]) == (fifos_before, 0, 0)


def test_aborted_listener_exits_quietly_when_queue_closes(monkeypatch, recwarn):
    queue = logger_module.Queue(-1)
    listener = logger_module._StartupQueueListener(queue)
    waiting = threading.Event()
    dequeue = listener.dequeue

    def observe_dequeue(block):
        waiting.set()
        return dequeue(block)

    def warn_on_thread_exception(args):
        # Report to recwarn now. Pytest's own hook reports after the test returns.
        warnings.warn(
            pytest.PytestUnhandledThreadExceptionWarning(
                "".join(
                    traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback)
                )
            ),
            stacklevel=2,
        )

    monkeypatch.setattr(listener, "dequeue", observe_dequeue)
    monkeypatch.setattr(threading, "excepthook", warn_on_thread_exception)
    queue.put("pending record")
    listener.start()
    thread = listener._thread
    try:
        # Enter the abort drain without a sentinel so it has to exit on queue close.
        listener._aborted = True
        listener.ready.set()
        assert waiting.wait(1)
    finally:
        queue.cancel_join_thread()
        queue.close()
        thread.join(timeout=1)

    assert not thread.is_alive()
    assert not [
        warning.message
        for warning in recwarn
        if issubclass(warning.category, pytest.PytestUnhandledThreadExceptionWarning)
    ]


def test_shutdown_after_failed_logger_start(tmp_path, startup_logging):
    *_, console = startup_logging
    parent = tmp_path / "not-a-directory"
    parent.touch()
    with pytest.raises(FileExistsError):
        init_logger(log_path=str(parent / "run.log"))
    shutdown_logger()
    assert Logger._instance is None
    _assert_logger_retry(tmp_path / "retry.log", console)


@pytest.mark.parametrize("fail", [False, True], ids=["success", "failure"])
def test_logger_serializes_construction(fail, tmp_path, monkeypatch, startup_logging):
    state, *_, console = startup_logging
    before = state()
    blocked, second_allocated, release, second_done = (threading.Event() for _ in range(4))
    original_get_config, allocate = logger_module.get_config, Logger.__new__
    results, errors = {}, {}
    error = OSError("first constructor failed")
    path = tmp_path / "run.log"

    def get_config():
        blocked.set()
        assert release.wait(5)
        if fail:
            raise error
        return original_get_config()

    def observe_allocation(cls, *args, **kwargs):
        instance = allocate(cls, *args, **kwargs)
        if threading.current_thread() is second:
            second_allocated.set()
        return instance

    def construct(name):
        try:
            results[name] = Logger(log_path=str(path))
        except Exception as exc:
            errors[name] = exc
        finally:
            if name == "second":
                second_done.set()

    first = threading.Thread(target=construct, args=("first",), daemon=True)
    second = threading.Thread(target=construct, args=("second",), daemon=True)
    with monkeypatch.context() as inject:
        inject.setattr(logger_module, "get_config", get_config)
        inject.setattr(Logger, "__new__", staticmethod(observe_allocation))
        first.start()
        try:
            assert blocked.wait(5)
            lock_held = Logger._lock.locked()
            second.start()
            assert second_allocated.wait(5)
            returned_early = second_done.wait(0.1)
        finally:
            release.set()
            first.join(timeout=5)
            if second.ident is not None:
                second.join(timeout=5)
    assert not first.is_alive() and not second.is_alive()

    if fail:
        assert errors.get("first") is error
        assert errors.get("second") is not None
        assert errors["second"].__cause__ is error
        assert results == {}
        assert Logger._instance is None
        assert state() == before
        _assert_logger_retry(path, console)
    else:
        assert not returned_early
        assert errors == {}
        assert results["first"] is results["second"] is Logger._instance
        assert results["first"].log_listener._thread.is_alive()
        shutdown_logger()
        assert path.read_text().count("Logger initialized") == 1
    assert lock_held


class TestLoggerStop:
    """Regression guard for the #221 interpreter-hang fix in Logger.stop()."""

    def test_stop_disposes_log_queue_feeder_thread(self):
        # stop() must call BOTH log_queue.close() AND log_queue.cancel_join_thread(): once the
        # QueueListener (consumer) is stopped, an mp.Queue with a live feeder thread hangs the
        # interpreter's exit-time join unless both are called (issue #221, logger.py stop()).
        # Dropping either call currently only surfaces as a >90s suite timeout — this converts
        # it into a fast, localized failure. Build a real Logger (the conftest-initialized
        # config singleton scopes output_path to tmp_path) and spy on the queue's disposal calls.
        instance = Logger(save_tag="test_v31")
        try:
            with (
                patch.object(instance.log_queue, "close") as mock_close,
                patch.object(instance.log_queue, "cancel_join_thread") as mock_cancel,
            ):
                instance.stop()
            mock_close.assert_called_once()
            # At least once: stop() cancels the join itself, and so does the bounded stop
            # of the listener before it sends its sentinel (the call is idempotent).
            assert mock_cancel.called
        finally:
            # stop() ran with close()/cancel_join_thread() mocked out, so the real queue was
            # never disposed — do it for real now so its feeder thread can't outlive the test
            # (the very hang #221 fixed). Then drop the singleton via _reset() rather than
            # shutdown_logger(): stop() is not idempotent (QueueListener.stop() raises on a
            # second call), so shutdown_logger()'s stop() would crash after the explicit one above.
            with contextlib.suppress(Exception):
                instance.log_queue.close()
                instance.log_queue.cancel_join_thread()
            Logger._reset()

    def test_stop_disposes_the_queue_when_the_wait_for_the_listener_is_interrupted(self):
        # The bounded wait for the listener (#538) can be interrupted: a second signal during
        # cleanup raises in the main thread, possibly before the helper has done anything.
        # The queue is closed and its feeder's join cancelled all the same, or the feeder
        # thread holds the interpreter's exit (#221).
        from aetherscan.logger.logger import stop_listener_within  # noqa: PLC0415

        instance = Logger(save_tag="test_v538")
        try:
            with (
                patch(
                    "aetherscan.logger.logger.stop_listener_within",
                    side_effect=KeyboardInterrupt,
                ),
                patch.object(instance.log_queue, "close") as mock_close,
                patch.object(instance.log_queue, "cancel_join_thread") as mock_cancel,
                pytest.raises(KeyboardInterrupt),
            ):
                instance.stop()
            mock_close.assert_called_once()
            # The half that keeps the interpreter from hanging: the helper never ran here,
            # so stop() itself must have cancelled the join.
            assert mock_cancel.called
        finally:
            # The stop was replaced and close() was mocked out: stop the real listener and
            # dispose of the real queue, as in the test above.
            with contextlib.suppress(Exception):
                stop_listener_within(instance.log_listener, 10)
                instance.log_queue.close()
                instance.log_queue.cancel_join_thread()
            Logger._reset()


class TestTeardownRecursionFix:
    """#281: Logger.stop() must restore the real streams and disarm the logging error path,
    so teardown-time output can never recurse through a redirected stderr."""

    def _build_logger(self):
        return Logger(save_tag="test_v281")

    def test_stop_restores_real_streams(self):
        instance = self._build_logger()
        try:
            assert isinstance(sys.stdout, StreamToLogger)
            assert isinstance(sys.stderr, StreamToLogger)
            instance.stop()
            assert sys.stdout is sys.__stdout__
            assert sys.stderr is sys.__stderr__
        finally:
            Logger._reset()

    def test_shutdown_logger_flushes_caller_stderr_to_run_log(self):
        instance = self._build_logger()
        sys.stderr.write("unfinished stderr notice")
        shutdown_logger()
        with open(instance.log_path) as log_file:
            assert "| STDERR | WARNING | unfinished stderr notice\n" in log_file.read()

    def test_shutdown_logger_drains_live_and_exited_threads(self):
        instance = self._build_logger()
        stream = sys.stderr
        ready = threading.Event()
        release = threading.Event()

        def write_notice():
            stream.write("unfinished worker notice")
            ready.set()
            release.wait(30)

        live = threading.Thread(target=write_notice)
        ended = threading.Thread(
            target=stream.write,
            args=("Traceback (most recent call last):\n  frame\nCustomFailure: exited worker",),
        )
        live.start()
        ended.start()
        try:
            assert ready.wait(10)
            ended.join(10)
            assert not ended.is_alive() and live.is_alive()
            shutdown_logger()
        finally:
            release.set()
            live.join(10)
            ended.join(10)

        with open(instance.log_path) as log_file:
            contents = log_file.read()
        assert contents.count("| STDERR | WARNING | unfinished worker notice\n") == 1
        assert contents.count("| STDERR | ERROR | CustomFailure: exited worker\n") == 1
        assert stream._states and all(state.closed for state in stream._states)

    def test_stop_leaves_foreign_redirect_alone(self):
        instance = self._build_logger()
        foreign = io.StringIO()
        try:
            sys.stderr = foreign  # someone else redirected after us (e.g. pytest capture)
            instance.stop()
            assert sys.stderr is foreign  # not clobbered
            assert sys.stdout is sys.__stdout__  # ours was restored
        finally:
            Logger._reset()

    def test_logging_after_stop_is_a_silent_noop(self):
        instance = self._build_logger()
        try:
            instance.stop()
            # The root logger still carries the (shutdown-safe) queue handler; emitting must
            # neither raise nor recurse now that the queue is closed
            logging.getLogger("post_stop_probe").error("logged after Logger.stop()")
            sys.stderr.write("written after Logger.stop()\n")
        finally:
            Logger._reset()

    def test_stop_is_idempotent(self):
        instance = self._build_logger()
        try:
            instance.stop()
            instance.stop()  # QueueListener.stop() would raise without the guard
        finally:
            Logger._reset()

    def test_shutdown_safe_handler_drops_on_closed_queue(self):
        from multiprocessing import Queue as MpQueue  # noqa: PLC0415

        queue = MpQueue(-1)
        handler = ShutdownSafeQueueHandler(queue)
        record = logging.LogRecord("probe", logging.INFO, __file__, 1, "msg", None, None)
        queue.close()
        queue.cancel_join_thread()
        handler.emit(record)  # must not raise (vanilla QueueHandler would ValueError)

    def test_stream_to_logger_write_is_reentrancy_guarded(self, capture_logger):
        log, handler = capture_logger
        stream = StreamToLogger(log, logging.INFO)

        class _Recurser(logging.Handler):
            def emit(self, record):
                stream.write("recursed")  # second entry must be dropped, not recurse

        recurser = _Recurser()
        log.addHandler(recurser)
        try:
            stream.write("outer")
        finally:
            log.removeHandler(recurser)
        # Only the outer write landed; the re-entrant one was dropped instead of recursing
        assert [r.getMessage() for r in handler.records] == ["outer"]

    def test_flush_reentered_from_classified_write_is_a_noop(self, capture_logger):
        log, handler = capture_logger
        stream = StreamToLogger(log, logging.ERROR, classify=True)

        class FlushOnEmit(logging.Handler):
            def emit(self, record):
                stream.flush()

        flusher = FlushOnEmit()
        log.addHandler(flusher)
        try:
            with patch.object(flusher, "flush") as flush:
                stream.write("outer line\nunfinished line")
                assert [r.getMessage() for r in handler.records] == ["outer line"]
                flush.assert_not_called()
                stream.flush()
                flush.assert_called_once()
        finally:
            log.removeHandler(flusher)
        assert [r.getMessage() for r in handler.records] == ["outer line", "unfinished line"]
