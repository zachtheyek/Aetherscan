# TODO: add warning when aetherscan.db file size exceeds 1TB (at that point we should consider migrating to PostgreSQL or sharding the SQLite db)
# TODO: add functions to delete entries in db based on query results (e.g. query_system_resource -> DELETE)
"""
Database for Aetherscan Pipeline
Uses SQLite with asynchronous queue-based writes to handle concurrent data collection from multiple
processes safely
"""

from __future__ import annotations

import getpass
import json
import logging
import math
import os
import re
import socket
import sqlite3
import threading
import time
from contextlib import contextmanager
from enum import Enum, auto
from numbers import Integral
from queue import Empty, Full, Queue
from typing import Any

import numpy as np

from aetherscan.config import get_config
from aetherscan.manager import register_db

logger = logging.getLogger(__name__)

_REQUEST_WAIT_WARNING_INTERVAL_S = 60.0
_ROW_ERRORS = (
    sqlite3.IntegrityError,
    sqlite3.InterfaceError,
    sqlite3.DataError,
    sqlite3.ProgrammingError,
    OverflowError,  # Python int outside the SQLite binding range
)


class DatabaseWriteError(RuntimeError):
    """The database can no longer accept writes in this process."""


class DatabaseCommitOutcomeUnknownError(DatabaseWriteError):
    """A started writer request did not finish before its hard deadline."""


class _WriteState(Enum):
    PENDING = auto()
    STARTED = auto()
    DONE = auto()
    ABANDONED = auto()


class _WriteRequest:
    def __init__(
        self,
        operation: str,
        payload: tuple,
        row_count: int,
        queue_timeout: float,
        *,
        strict: bool = False,
    ):
        self.operation = operation
        self.payload = payload
        self.row_count = row_count
        self.condition = threading.Condition()
        self.state = _WriteState.PENDING
        self.queue_timeout = queue_timeout
        self.strict = strict
        self.start_deadline = time.monotonic() + queue_timeout
        self.started_at: float | None = None
        self.success = False

    def start(self) -> bool:
        with self.condition:
            now = time.monotonic()
            if self.state is not _WriteState.PENDING:
                return False
            if now >= self.start_deadline:
                self.state = _WriteState.ABANDONED
                self.condition.notify_all()
                return False
            self.started_at = now
            self.state = _WriteState.STARTED
            self.condition.notify_all()
            return True

    def finish(self, success: bool) -> None:
        with self.condition:
            if self.state is not _WriteState.ABANDONED:
                self.success = success
                self.state = _WriteState.DONE
                self.condition.notify_all()

    def wait(self, hard_timeout: float) -> bool:
        with self.condition:
            while self.state is _WriteState.PENDING:
                remaining = self.start_deadline - time.monotonic()
                if remaining <= 0:
                    self.state = _WriteState.ABANDONED
                    break
                self.condition.wait(remaining)

            if self.started_at is not None:
                deadline = self.started_at + hard_timeout
                warn_at = self.started_at + _REQUEST_WAIT_WARNING_INTERVAL_S
                while self.state is _WriteState.STARTED:
                    now = time.monotonic()
                    if now >= deadline:
                        break
                    if now >= warn_at:
                        elapsed = now - self.started_at
                        logger.warning(
                            f"Database {self.operation} still waiting on the writer after {elapsed:.2f}s"
                        )
                        warn_at = now + _REQUEST_WAIT_WARNING_INTERVAL_S
                    self.condition.wait(min(deadline, warn_at) - time.monotonic())
                if self.state is _WriteState.DONE:
                    return self.success
                raise DatabaseCommitOutcomeUnknownError(
                    f"Database {self.operation} commit outcome is unknown after "
                    f"the {hard_timeout}s request deadline"
                )
            if self.state is _WriteState.DONE:
                return self.success
        logger.error(
            f"Database {self.operation} timed out waiting {self.queue_timeout}s for the writer to start"
        )
        return False


# Current schema version, stored in SQLite's PRAGMA user_version (0 on any pre-versioning db).
# Bump this and extend _migrate_schema() with an `if version < N:` block for future changes.
# v1: added `superseded INTEGER DEFAULT 0` to training_stats, injection_stats,
#     latent_snapshots, and inference_results (stale-data supersede semantics on retry)
# v2: added the `inference_cadences` table (per-cadence inference run manifest driving
#     stage-aware retries). New tables need no ALTER step — the CREATE TABLE IF NOT EXISTS
#     statements in _init_database() run before migration for old and new databases alike —
#     so the version bump exists to record the change and keep future `if version < N:`
#     blocks ordered.
# v3: added `inference_cadences.config_fingerprint` so the stage-aware resume only skips a
#     cadence whose stored 'inferred' row was written under the same inference config — guards
#     the reused-tag-with-changed-config stale-reuse footgun (the inference counterpart of the
#     training-side config_fingerprint guard).
# v4: added the `pipeline_stages` table (always-on stage timing spans from
#     aetherscan.benchmark, consumed by utils/benchmark_report.py and the monitor's
#     stage-band overlay). New table -> no ALTER step, same as v2.
# v5: added `inference_results.screening_proba` / `mc_mean` / `mc_std` (#282 two-pass
#     inference: the deterministic pass-1 score plus the seeded MC mean/spread that carries
#     the science threshold for survivors).
# v6: added `training_stats.is_finite` (#289) — a NaN stat value binds as SQL NULL, violated
#     the NOT NULL constraint, and the failed executemany silently dropped the whole flush
#     batch. Non-finite values now store as 0.0 with is_finite=0 (the injection_stats
#     semantics), and query_training_stat filters them by default.
# v7: index sweep against the real production query shapes. Both changes share one lesson:
#     with equality on the leading columns and the range (timestamp) trailing, SQLite's
#     default cost model picks the index with no ANALYZE stats — db.py never runs ANALYZE —
#     while a range-column-buried shape loses to a (tag, timestamp, ...) index absent
#     sqlite_stat1.
#     - injection_stats: added idx_injection_stats_by_stat (tag, stat_name, signal_type,
#       injection_stage, timestamp) — the end-of-run plot pass scanned the whole tag
#       partition ~165x, ~6 h projected at release scale; a round_number-trailing variant
#       was measured to never be chosen (benchmarks/bench_injection_index.py).
#     - latent_snapshots: idx_latent_snapshots_filter (tag, timestamp, ...) reshaped to
#       idx_latent_snapshots_by_key (tag, round_number, epoch_number, step_number,
#       model_name, timestamp) — the GIF pass loads one capture per frame (up to 500
#       queries/run), each a whole-window scan under the old shape: measured 67x per
#       frame at 2M rows (~1.5 h -> ~2 s per GIF pass at release scale), and the
#       dashboard's latest-capture lookup becomes a backward index walk instead of a
#       partition sort, at no measurable write cost
#       (benchmarks/bench_db_index_shapes.py).
#     The remaining tables were measured or reasoned through and deliberately left alone —
#     notably a training_stats reshape to (tag, model_name, stat_name, timestamp) was
#     benchmarked and REJECTED: it regressed the dominant loss-curve fetch 1.8x and cost
#     ~20% insert throughput (scattered stat_name subtree writes vs append-only timestamp
#     order) to speed only the minor single-stat shape on a table whose tag partitions
#     stay ~58k rows.
# v8: added idx_inference_results_supersede — a partial index on (tag, npy_path) WHERE
#     superseded = 0, matching _execute_mark_superseded's exact predicate. The only prior
#     index led with (tag, timestamp, ...), so the once-per-cadence supersede UPDATE (which
#     BLOCKS the inference thread via the writer-queue sentinel) visited every live row of
#     the tag partition — a quadratic-in-catalog term on RFI-dense 6k-cadence runs (#301).
# v9: the #375 index audit. Added idx_injection_stats_by_round (tag, round_number,
#     timestamp) — before it, round_number appeared in NO injection_stats index, so the
#     training-resume supersede UPDATE (writer-thread-blocking) and the round-bounded
#     time-span aggregate each row-fetched the tag's entire partition (~190M rows on a
#     catalog DB) to test the round predicate. Because the no-ANALYZE planner prefers a
#     leading-range index over by_stat's equality columns, the round-bound terms in
#     query_injection_stat / query_injection_stat_stability are written `+round_number`
#     (unary plus = not usable for index selection) so the v7 plot-pass plans are
#     untouched. Also added idx_latent_snapshots_keys, a covering partial index (WHERE
#     superseded = 0) for query_latent_snapshot_keys' DISTINCT scan — previously a
#     whole-partition row fetch through latent_vector JSON payloads once per GIF pass.
# v10: added inference_results.catalog_cadence_id and inference_cadences.cadence_identity.
_SCHEMA_VERSION = 10


def _normalize_cadence_id(value: str | int | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, Integral) and not isinstance(value, bool):
        return str(int(value))
    raise TypeError(f"cadence_id must be a string, an integer, or None, got {type(value).__name__}")


def _canonical_integer_cadence_id(value: str | None, *, allow_negative: bool = False) -> int | None:
    """Parse a canonical decimal ID in SQLite's range, optionally allowing negatives."""
    if value is None or not re.fullmatch(r"0|-?[1-9][0-9]{0,18}", value):
        return None
    number = int(value)
    minimum = -(2**63) if allow_negative else 0
    return number if minimum <= number <= 2**63 - 1 else None


def preferred_cadence_id(row: dict[str, Any]) -> str | int | None:
    """Read the catalogue ID, falling back to the integer on historical rows."""
    catalog_id = row.get("catalog_cadence_id")
    return catalog_id if catalog_id is not None else row.get("cadence_id")


# Per-process cache for get_system_metadata(): every field (hostname, user, outbound IP, PID)
# is constant for the life of a process, and the uncached version opened a UDP socket per call
# — a real cost on the injection-stat hot path, which calls this tens of millions of times per
# round (#277). A spawned child process re-imports the module and rebuilds its own cache, so
# the PID is always correct.
_SYSTEM_METADATA_CACHE: str | None = None
# Per-process cache for get_machine_name(): the machine name is a process-constant too, and the
# display-tag hot sites now call get_machine_name() several times back-to-back (_model_pair_exists
# twice, save_models/load_models 3x, every `display_tag_value = ...` line). Memoized off the same
# metadata as _SYSTEM_METADATA_CACHE; neither is reset in-process, so both survive singleton
# teardown together.
_MACHINE_NAME_CACHE: str | None = None


def get_system_metadata() -> str:
    """
    Collects system metadata (machine name, user name, IP address, process ID)
    and returns it as a JSON string suitable for database storage. Cached per process —
    every field is process-constant.
    """
    global _SYSTEM_METADATA_CACHE
    if _SYSTEM_METADATA_CACHE is not None:
        return _SYSTEM_METADATA_CACHE

    # Machine and user info
    machine_name = socket.gethostname()
    user_name = getpass.getuser()

    # IP Address
    def _get_ip_address():
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(
                ("8.8.8.8", 80)  # Doesn't have to be reachable; used to infer the outbound IP
            )
            return s.getsockname()[0]
        except Exception:
            return "Unknown"
        finally:
            s.close()

    ip_address = _get_ip_address()

    # Process ID
    process_id = os.getpid()

    # Pack into JSON
    metadata = {
        "machine_name": machine_name,
        "user_name": user_name,
        "ip_address": ip_address,
        "process_id": process_id,
    }

    # Use sorted keys for deterministic ordering (optional, good for diffs)
    _SYSTEM_METADATA_CACHE = json.dumps(metadata, sort_keys=True)
    return _SYSTEM_METADATA_CACHE


def get_machine_name() -> str:
    """This host's machine name (``socket.gethostname()``), read from the cached system metadata.

    The single accessor for the machine name: it unifies the two divergent sources that used to
    coexist — ``json.loads(get_system_metadata())["machine_name"]`` (training plots + monitor) and
    a raw ``socket.gethostname()`` (inference-viz, Slack banner) — so every filename / plot title /
    Slack message derives the identical string. A per-process memoized constant: the machine name is
    derived once (off the already-cached system metadata) and returned directly thereafter, so the
    display-tag hot sites can call it several times back-to-back at no cost. See
    ``aetherscan.display_tag.display_tag``, which composes this into the presentation/filename
    "display tag".
    """
    global _MACHINE_NAME_CACHE
    if _MACHINE_NAME_CACHE is not None:
        return _MACHINE_NAME_CACHE
    _MACHINE_NAME_CACHE = json.loads(get_system_metadata())["machine_name"]
    return _MACHINE_NAME_CACHE


class Database:
    """
    Thread-safe SQLite database with asynchronous queue-based writes.

    Multiple threads/processes push records to a shared queue; a single background writer thread
    drains it and commits to SQLite at a configured interval. Serializing writes through one
    thread eliminates SQLITE_BUSY contention that would otherwise arise from concurrent writers.
    """

    _instance = None  # Stores singleton instance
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
        """Initialize database"""
        # Note, __init__ is triggered every time the class's constructor is called,
        # even if __new__ returned the existing singleton instance
        # Hence, we use the _initialized flag to make sure __init__ only runs once
        if self._initialized:
            return

        self._initialized = True

        self.config = get_config()
        if self.config is None:
            raise ValueError("get_config() returned None")

        self.db_path = os.path.join(self.config.output_path, "db", "aetherscan.db")
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)  # Create dir if it doesn't exist

        self.get_connection_timeout = self.config.db.get_connection_timeout
        self.stop_writer_timeout = self.config.db.stop_writer_timeout
        self.write_interval = self.config.db.write_interval
        self.write_buffer_max_size = self.config.db.write_buffer_max_size
        self.write_retry_delay = self.config.db.write_retry_delay
        self.write_retry_timeout = self.config.db.write_retry_timeout
        self.write_retry_max_rows = self.config.db.write_retry_max_rows
        self.flush_timeout = self.config.db.flush_timeout
        self.request_hard_timeout_s = self.config.db.request_hard_timeout_s
        self.bulk_chunk_rows = self.config.db.bulk_chunk_rows
        self.stop_drain_timeout = self.config.db.stop_drain_timeout

        self.write_queue = Queue()
        # Bulk lane (#277): bounded queue for high-volume injection-stat chunks. The bound
        # applies backpressure to the enqueuer (the round-data drainer / in-process data-gen
        # stats callback — background work that can afford to wait), never the training path,
        # and caps writer-side memory (the old single unbounded queue grew to ~35 GB of
        # anonymous RSS on the release run). flush() only drains the foreground write_queue,
        # so plot flushes no longer wait behind a round's worth of injection rows.
        self.bulk_queue = Queue(maxsize=self.config.db.bulk_queue_max_items)
        # Pending bulk rows per round_number (None keyed as -1), so plot code can verify that
        # every injection row for rounds <= N is committed before rendering round N's figures
        self._write_lock = threading.Condition()
        self._pending_rows = 0
        self._retry_error: Exception | None = None
        self._retry_deadline = 0.0
        self._write_failure: DatabaseWriteError | None = None
        self._unreported_row_loss = 0
        self._drain_deadline = 0.0
        self._post_stop_dropped_rows = 0
        self._unreported_shutdown_drops = 0
        self._shutdown_total_reported = False
        self._system_resource_rejects = 0
        self._next_resource_reject_log = 0.0
        self._bulk_pending_by_round: dict[int, int] = {}
        self.buffer: list[tuple[str, tuple]] = []
        self._buffered_bulk_counts: dict[int, int] = {}
        self.writer_thread = None
        self.stop_event = threading.Event()  # Thread-safe flag for stopping
        self.drain_event = threading.Event()  # Graceful-shutdown flag: drain both lanes first

        # Initialize database schema
        self._init_database()

        logger.info(f"Database initialized at: {self.db_path}")
        # Startup logs only O(1) facts. The per-table COUNT(*) summary that used to print
        # here (get_db_stats) cost a measured ~13 min per cold-cache process launch on a
        # catalog-scale DB (80 GB, ~190M injection_stats rows) and was re-paid on every
        # retry-loop relaunch (#301); get_db_stats() remains for on-demand diagnostics.
        with self._get_connection() as conn:
            db_size_bytes = conn.execute(
                "SELECT page_count * page_size FROM pragma_page_count(), pragma_page_size()"
            ).fetchone()[0]
        logger.info(f"  db_size_bytes: {db_size_bytes}")
        logger.info(f"Write interval: {self.write_interval} seconds")
        logger.info(f"Max buffer size: {self.write_buffer_max_size} records")

    @classmethod
    def _reset(cls):
        """
        Teardown hook for the thread-safe singleton — discards the cached instance so the next
        constructor call yields a fresh one. Only safe to call after stop() has completed; calling
        it while the database is active leaves live threads holding a stale reference.
        """
        # Acquire lock to prevent race conditions
        with cls._lock:
            # Discard the singleton instance by removing the global reference
            # Guarantees the next constructor call will produce a fresh instance
            # Note, resources held by the old instance will remain alive unless explicitly closed beforehand
            cls._instance = None
            logger.info("Database singleton instance reset")

    # NOTE: should we consider migrating to PostgreSQL? or should we go all in on SQLite?
    def _init_database(self):
        """Create database tables if they don't exist, then run schema migrations"""
        with self._get_connection() as conn:
            cursor = conn.cursor()

            # System resources table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS system_resources (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    resource_type TEXT NOT NULL,
                    resource_name TEXT NOT NULL,
                    value REAL NOT NULL,
                    unit TEXT,
                    tag TEXT,
                    metadata TEXT
                )
            """)

            # NOTE: removing ORDER BY to reduce indexing costs
            # # Composite index optimized for query_system_resource ORDER BY pattern
            # # Also works for common filter patterns (tag + timestamp)
            # # Recall that composite indices follow the left-prefix rule
            # # That is, if your query contains a left prefix of the index columns,
            # # you'll still get (some of) the benefits of indexing
            # cursor.execute("""
            #     CREATE INDEX IF NOT EXISTS idx_system_resources_query
            #     ON system_resources(tag, timestamp, resource_type, resource_name)
            # """)

            # Composite index for common filter patterns (tag + timestamp)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_system_resources_filter
                ON system_resources(tag, timestamp)
            """)

            # Injection statistics table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS injection_stats (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    stat_name TEXT NOT NULL,
                    value REAL NOT NULL,
                    round_number INTEGER,
                    chunk_number INTEGER,
                    sample_index INTEGER,
                    background_index INTEGER,
                    signal_class TEXT,
                    signal_type TEXT,
                    injection_stage TEXT,
                    is_finite INTEGER DEFAULT 1,
                    slope_clamped INTEGER DEFAULT 0,
                    tag TEXT,
                    metadata TEXT,
                    superseded INTEGER DEFAULT 0
                )
            """)

            # NOTE: removing ORDER BY to reduce indexing costs
            # # Composite index optimized for query_injection_stat ORDER BY pattern
            # cursor.execute("""
            #     CREATE INDEX IF NOT EXISTS idx_injection_stats_query
            #     ON injection_stats(tag, signal_class, signal_type, round_number, chunk_number, sample_index, stat_name)
            # """)

            # Composite index for common filter pattern (tag + timestamp + stat_name + signal_type + injection_stage)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_injection_stats_filter
                ON injection_stats(tag, timestamp, stat_name, signal_type, injection_stage)
            """)

            # Secondary composite index for the stat-scoped query shape (schema v7): the
            # end-of-run plot pass filters on (tag, stat_name, signal_type, injection_stage)
            # with run-wide timestamp bounds, which the (tag, timestamp, ...) index above can
            # only answer by scanning the tag's whole timestamp range — ~165 times per call.
            # Leading with the equality columns turns each of those into a seek; round_number
            # trails so round-scoped queries seek too. No query changes needed — SQLite's
            # planner picks the better index per query.
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_injection_stats_by_stat
                ON injection_stats(tag, stat_name, signal_type, injection_stage, timestamp)
            """)

            # Round-scoped index (schema v9, #375): serves exactly two consumers — the
            # training-resume supersede UPDATE (superseded=0 AND tag=? AND round_number>=?,
            # which blocks the writer thread) and query_injection_stat_time_span's round
            # bounds — as a bounded (tag, round-range) seek instead of a whole-partition
            # row fetch. DELIBERATELY invisible to the plot-pass queries: without ANALYZE
            # (which this pipeline never runs) SQLite's cost model would prefer this
            # leading-range shape over by_stat's equality prefix and re-create the ~6h
            # pathology v7 fixed, so query_injection_stat / query_injection_stat_stability
            # disqualify it with unary-plus round terms (`+round_number`). Keep those
            # guards if you touch either builder.
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_injection_stats_by_round
                ON injection_stats(tag, round_number, timestamp)
            """)

            # Training statistics table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS training_stats (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    model_name TEXT NOT NULL,
                    stat_name TEXT NOT NULL,
                    value REAL NOT NULL,
                    round_number INTEGER,
                    epoch_number INTEGER,
                    tag TEXT,
                    metadata TEXT,
                    superseded INTEGER DEFAULT 0,
                    is_finite INTEGER DEFAULT 1
                )
            """)

            # NOTE: removing ORDER BY to reduce indexing costs
            # # Composite index optimized for query_training_stat ORDER BY pattern
            # cursor.execute("""
            #     CREATE INDEX IF NOT EXISTS idx_training_stats_query
            #     ON training_stats(tag, model_name, round_number, epoch_number, stat_name)
            # """)

            # Composite index for common filter pattern (tag + timestamp + model_name + stat_name).
            # Deliberately kept through the v7 index sweep: an equality-first reshape
            # (tag, model_name, stat_name, timestamp) was benchmarked and rejected — it
            # regressed the dominant run-window loss-curve fetch 1.8x (stat-sorted index
            # order scatters the table-row lookups that timestamp order visits
            # sequentially) and cost ~20% insert throughput, to speed only the minor
            # single-stat shape on ~58k-row tag partitions
            # (benchmarks/bench_db_index_shapes.py).
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_training_stats_filter
                ON training_stats(tag, timestamp, model_name, stat_name)
            """)

            # Latent snapshots table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS latent_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    model_name TEXT NOT NULL,
                    round_number INTEGER NOT NULL,
                    epoch_number INTEGER NOT NULL,
                    step_number INTEGER NOT NULL,
                    cadence_index INTEGER NOT NULL,
                    signal_type TEXT NOT NULL,
                    latent_vector TEXT NOT NULL,
                    snr_base INTEGER,
                    snr_range INTEGER,
                    tag TEXT,
                    metadata TEXT,
                    superseded INTEGER DEFAULT 0
                )
            """)

            # Capture-key composite index (schema v7, replacing the (tag, timestamp, ...)
            # shape): the GIF pass loads one capture per frame — up to
            # latent_viz_gif_max_frames (500) queries with equality on tag/round/epoch/
            # step/model and the run window trailing — and the old shape answered each by
            # scanning the tag's whole timestamp window (~100M rows at release scale, per
            # frame). round/epoch/step lead so the dashboard's model-less latest-capture
            # lookup (ORDER BY round DESC, epoch DESC, step DESC LIMIT 1) walks the index
            # backward instead of sorting; timestamp trails as the range column
            # (benchmarks/bench_db_index_shapes.py).
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_latent_snapshots_by_key
                ON latent_snapshots(tag, round_number, epoch_number, step_number,
                                    model_name, timestamp)
            """)
            # A second latent_snapshots index exists — idx_latent_snapshots_keys, the v9
            # covering partial for query_latent_snapshot_keys — but its CREATE lives only
            # in _migrate_schema (its WHERE superseded = 0 predicate needs the v1 column;
            # same convention as idx_inference_results_supersede below).

            # Inference results table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS inference_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    npy_path TEXT NOT NULL,
                    snippet_index INTEGER NOT NULL,
                    prediction INTEGER NOT NULL,
                    confidence REAL NOT NULL,
                    latent_vector TEXT,
                    target TEXT,
                    session TEXT,
                    cadence_id INTEGER, -- Canonical decimal IDs that fit in SQLite.
                    band TEXT,
                    frequency_mhz REAL,
                    timestamp_observed REAL,
                    h5_path TEXT,
                    tag TEXT,
                    metadata TEXT,
                    superseded INTEGER DEFAULT 0,
                    screening_proba REAL,
                    mc_mean REAL,
                    mc_std REAL,
                    catalog_cadence_id TEXT
                )
            """)

            # Composite index for common filter pattern (tag + confidence + prediction)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_inference_results_filter
                ON inference_results(tag, timestamp, confidence, prediction)
            """)

            # v8's idx_inference_results_supersede is created ONLY in _migrate_schema
            # (unlike the indexes here): its partial-index predicate references the
            # superseded column, which a pre-v1 database gains from the v1 ALTER — a
            # CREATE here would run before that ALTER and fail with "no such column"
            # on any legacy file. Fresh databases still get it at init because
            # _migrate_schema always runs (version 0 -> current).

            # Inference cadence manifest table (schema v2): one row per (cadence, stage
            # transition) — status 'preprocessed' when the stamp .npy lands, a superseding
            # 'inferred' row (with aggregate stats) when inference completes, and 'failed'
            # when the inference stage of a cadence dies. Preprocessing refusals and
            # empty results use 'skipped_<reason>'. Drives stage-aware retry resume:
            # a live 'inferred' row means the cadence is skipped entirely on retry.
            # cadence_key and confidence_summary are JSON TEXT.
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS inference_cadences (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    tag TEXT,
                    csv_path TEXT,
                    cadence_key TEXT,
                    npy_path TEXT NOT NULL,
                    status TEXT NOT NULL,
                    n_stamps INTEGER,
                    n_candidates INTEGER,
                    confidence_summary TEXT,
                    duration_s REAL,
                    config_fingerprint TEXT,
                    superseded INTEGER DEFAULT 0,
                    cadence_identity TEXT
                )
            """)

            # Composite index for the resume lookup pattern (tag + npy_path + status)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_inference_cadences_filter
                ON inference_cadences(tag, npy_path, status)
            """)

            # Pipeline stage timing table (schema v4): one row per timed pipeline stage
            # span, written by aetherscan.benchmark (stage_timer / record_stage). stage is
            # a hierarchical dot-name ("train.round_02.data_generation"); metadata is an
            # optional JSON TEXT blob (e.g. {"status": "failed", ...} for spans that ended
            # in an exception). Retried stages simply append new rows — consumers see every
            # attempt, each with its own span.
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS pipeline_stages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    stage TEXT NOT NULL,
                    start_time REAL NOT NULL,
                    end_time REAL NOT NULL,
                    duration_s REAL NOT NULL,
                    tag TEXT,
                    metadata TEXT
                )
            """)

            # Composite index for the common filter pattern (tag + start_time)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_pipeline_stages_filter
                ON pipeline_stages(tag, start_time)
            """)

            conn.commit()

            # Bring pre-existing databases (older schema) up to the current version
            self._migrate_schema(conn)

            # Enable Write-Ahead Logging (WAL) mode for better concurrent read performance
            # WAL places writes in a separate log file so reads can still go through while writes happen
            # The WAL log is periodically merged back into the main db (i.e. checkpointing)
            cursor.execute("PRAGMA journal_mode=WAL")

            logger.info("Database schema initialized with WAL mode")

    def _migrate_schema(self, conn):
        """
        Minimal schema migration gated on SQLite's PRAGMA user_version.

        Each block below upgrades one version step via additive ALTER TABLE ... ADD COLUMN
        statements (the only in-place table change SQLite supports); a per-table column-existence
        check keeps every step idempotent even if user_version was lost (e.g. a db file copied
        without its journal). Fresh databases already get the full schema from the CREATE TABLE
        statements in _init_database(), so migration only stamps their version.
        """
        cursor = conn.cursor()
        version = cursor.execute("PRAGMA user_version").fetchone()[0]

        if version >= _SCHEMA_VERSION:
            return

        if version < 1:
            # v1: stale-data supersede semantics — rows from failed/superseded attempts are
            # flagged (never deleted) so default queries can filter them out
            for table in (
                "training_stats",
                "injection_stats",
                "latent_snapshots",
                "inference_results",
            ):
                columns = {row[1] for row in cursor.execute(f"PRAGMA table_info({table})")}
                if "superseded" not in columns:
                    cursor.execute(f"ALTER TABLE {table} ADD COLUMN superseded INTEGER DEFAULT 0")
                    logger.info(f"Schema migration: added {table}.superseded")

        # v2 (inference_cadences table) needs no migration step here: the table is created for
        # old and new databases alike by the CREATE TABLE IF NOT EXISTS statements in
        # _init_database(), which always runs before this method.

        if version < 3:
            # v3: config_fingerprint on inference_cadences. A fresh db already has the column
            # from the CREATE TABLE above; this ALTER patches a db that created the v2 table
            # before the column existed. The column-existence check keeps it idempotent.
            columns = {row[1] for row in cursor.execute("PRAGMA table_info(inference_cadences)")}
            if "config_fingerprint" not in columns:
                cursor.execute("ALTER TABLE inference_cadences ADD COLUMN config_fingerprint TEXT")
                logger.info("Schema migration: added inference_cadences.config_fingerprint")

        # v4 (pipeline_stages table) needs no migration step here either: like v2, the table is
        # created for old and new databases alike by the CREATE TABLE IF NOT EXISTS statement in
        # _init_database(). Only the version stamp below advances.

        if version < 5:
            # v5: two-pass inference columns (#282). A fresh db already has them from the
            # CREATE TABLE above; the ALTERs patch a pre-v5 db. Column-existence checks keep
            # each step idempotent.
            columns = {row[1] for row in cursor.execute("PRAGMA table_info(inference_results)")}
            for column in ("screening_proba", "mc_mean", "mc_std"):
                if column not in columns:
                    cursor.execute(f"ALTER TABLE inference_results ADD COLUMN {column} REAL")
                    logger.info(f"Schema migration: added inference_results.{column}")

        if version < 6:
            # v6: is_finite on training_stats (#289) — the injection_stats semantics. Existing
            # rows were all finite by construction (a non-finite value could never be written:
            # it bound as NULL and blew the NOT NULL constraint), so DEFAULT 1 is exact.
            columns = {row[1] for row in cursor.execute("PRAGMA table_info(training_stats)")}
            if "is_finite" not in columns:
                cursor.execute("ALTER TABLE training_stats ADD COLUMN is_finite INTEGER DEFAULT 1")
                logger.info("Schema migration: added training_stats.is_finite")

        if version < 7:
            # v7: the index sweep (see the version-history comment). The CREATEs mirror
            # _init_database() — it already ran for old and new databases alike, and the
            # statements are themselves idempotent, so re-executing them here just records
            # the step explicitly. The DROP is the real migration work: it retires the
            # (tag, timestamp, ...) latent_snapshots shape its equality-first replacement
            # supersedes on a pre-v7 db; on a fresh db it is a no-op.
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_injection_stats_by_stat
                ON injection_stats(tag, stat_name, signal_type, injection_stage, timestamp)
            """)
            cursor.execute("DROP INDEX IF EXISTS idx_latent_snapshots_filter")
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_latent_snapshots_by_key
                ON latent_snapshots(tag, round_number, epoch_number, step_number,
                                    model_name, timestamp)
            """)
            logger.info(
                "Schema migration: v7 index sweep (injection_stats/latent_snapshots) applied"
            )

        if version < 8:
            # v8: the supersede partial index (see the version-history comment). UNLIKE
            # v7, this CREATE lives only here and deliberately NOT in _init_database():
            # its WHERE superseded = 0 predicate needs the column the v1 block above
            # adds, so on a pre-v1 file an init-time CREATE would precede the ALTER and
            # fail. Fresh databases reach this block too (version 0 -> current), so both
            # paths land the same final index set.
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_inference_results_supersede
                ON inference_results(tag, npy_path) WHERE superseded = 0
            """)
            logger.info("Schema migration: v8 supersede partial index applied")

        if version < 9:
            # v9: the #375 index audit (see the version-history comment). The by_round
            # CREATE mirrors _init_database (idempotent recording, v7 convention); the
            # latent-keys partial index lives ONLY here, for the same reason as v8: its
            # WHERE superseded = 0 predicate needs the column the v1 block above adds.
            # NOTE: on an existing catalog-scale DB (~190M injection_stats rows / 80 GB)
            # the by_round build is a one-time full-table scan + sort — expect the FIRST
            # pipeline launch against such a DB after this upgrade to stall here for
            # minutes to tens of minutes (and budget transient WAL disk headroom well
            # beyond the final index size). Subsequent launches are unaffected.
            # Warn only when there are rows to scan: fresh databases hit this block too
            # (version 0 -> current), and a scary tens-of-minutes warning against an empty
            # table would land in Slack (INFO forwards) on every new output path. The
            # EXISTS probe is O(1) at any table size and keeps the warning for the one
            # upgrade that actually pays the build.
            if cursor.execute("SELECT EXISTS(SELECT 1 FROM injection_stats)").fetchone()[0]:
                logger.info(
                    "Schema migration: v9 building idx_injection_stats_by_round and "
                    "idx_latent_snapshots_keys — on a catalog-scale DB this is a one-time "
                    "full-table scan + sort per index that can take minutes to tens of "
                    "minutes; do not interrupt"
                )
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_injection_stats_by_round
                ON injection_stats(tag, round_number, timestamp)
            """)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_latent_snapshots_keys
                ON latent_snapshots(tag, model_name, round_number, epoch_number,
                                    step_number, snr_base, snr_range, timestamp)
                WHERE superseded = 0
            """)
            logger.info(
                "Schema migration: v9 index audit applied "
                "(injection_stats by_round + latent_snapshots keys partial)"
            )

        if version < 10:
            for table, column in (
                ("inference_results", "catalog_cadence_id"),
                ("inference_cadences", "cadence_identity"),
            ):
                columns = {row[1] for row in cursor.execute(f"PRAGMA table_info({table})")}
                if column not in columns:
                    cursor.execute(f"ALTER TABLE {table} ADD COLUMN {column} TEXT")
                    logger.info(f"Schema migration: added {table}.{column}")

        # PRAGMA doesn't support parameter binding; _SCHEMA_VERSION is a module-level int constant
        cursor.execute(f"PRAGMA user_version = {_SCHEMA_VERSION:d}")
        conn.commit()
        logger.info(f"Database schema migrated from version {version} to {_SCHEMA_VERSION}")

    @contextmanager
    def _get_connection(self):
        """Context manager for database connections with proper cleanup"""
        timeout = self.get_connection_timeout
        if threading.current_thread() is self.writer_thread:
            with self._write_lock:
                now = time.monotonic()
                if self._retry_error is not None:
                    timeout = min(timeout, max(0.0, self._retry_deadline - now))
                if self.drain_event.is_set():
                    timeout = min(timeout, max(0.0, self._drain_deadline - now))
        conn = sqlite3.connect(self.db_path, timeout=timeout)
        try:
            # Under WAL, synchronous=NORMAL only skips the per-commit WAL fsync (the WAL is
            # still synced at checkpoints) — a crash can lose the most recent commits but
            # never corrupts the database. That durability is ample for diagnostic telemetry
            # and removes the dominant per-transaction fsync stall (#277).
            conn.execute("PRAGMA synchronous=NORMAL")
            # Keep GROUP BY / ORDER BY / window-function sorts in RAM instead of spilling to an
            # on-disk temp b-tree. The read-heavy end-of-round / teardown passes that sort large
            # scans (per-round injection-stat aggregates, the decimated resource-monitor window
            # query, whole-tag plot scans) benefit; small result sets never spill, so it is free
            # otherwise. Per-connection and numerics-neutral. (mmap_size is deliberately NOT set:
            # its benefit is largely lost to this per-query open/close model, and SQLite mmap I/O
            # faults surface as SIGBUS on a shared node — not worth the marginal gain.)
            conn.execute("PRAGMA temp_store=MEMORY")
            yield conn
        finally:
            conn.close()

    def start(self):
        """Start the background writer thread"""
        if self.writer_thread is not None and self.writer_thread.is_alive():
            return

        with self._write_lock:
            if self._write_failure is not None:
                return
            self.stop_event.clear()
            self.drain_event.clear()
            self._post_stop_dropped_rows = 0
            self._shutdown_total_reported = False
        # A stuck SQLite COMMIT must not prevent the process exiting after an unknown outcome.
        # Normal shutdown explicitly drains via the resource manager.
        self.writer_thread = threading.Thread(target=self._writer_loop, daemon=True)
        self.writer_thread.start()
        logger.info("Database writer thread started")

    def stop(self):
        """Retry pending writes until committed, terminal failure, or the drain deadline."""
        with self._write_lock:
            self._drain_deadline = time.monotonic() + self.stop_drain_timeout
            self.drain_event.set()
            self._write_lock.notify_all()
        writer = self.writer_thread
        while writer is not None and writer.is_alive():
            with self._write_lock:
                if isinstance(self._write_failure, DatabaseCommitOutcomeUnknownError):
                    break
            remaining = self._drain_deadline - time.monotonic()
            if remaining <= 0:
                with self._write_lock:
                    self._fail_writes_locked("shutdown drain deadline expired")
                self.stop_event.set()
                writer.join(timeout=self.stop_writer_timeout)
                if writer.is_alive():
                    logger.error("Database writer still inside SQLite after shutdown deadline")
                break
            writer.join(timeout=min(remaining, 5.0))
            if writer.is_alive():
                with self._write_lock:
                    logger.info(f"Draining database backlog: {self._pending_rows} pending row(s)")

        if writer is not None and not writer.is_alive():
            with self._write_lock:
                if not self._shutdown_total_reported:
                    self._shutdown_total_reported = True
                    if self._post_stop_dropped_rows:
                        logger.warning(
                            f"Database shutdown drop total: {self._post_stop_dropped_rows} "
                            "row(s) at writer exit"
                        )

    def _fail_writes_locked(self, reason: str, failure: DatabaseWriteError | None = None) -> None:
        if self._write_failure is None:
            detail = f"{reason}: {self._retry_error}" if self._retry_error is not None else reason
            self._write_failure = failure if failure is not None else DatabaseWriteError(detail)
            self._write_lock.notify_all()

    def _check_retry_limit_locked(self, extra_rows: int = 0) -> None:
        if self._retry_error is not None:
            if self._pending_rows + extra_rows > self.write_retry_max_rows:
                self._fail_writes_locked(
                    f"write retry row limit ({self.write_retry_max_rows}) exceeded"
                )
            elif time.monotonic() >= self._retry_deadline:
                self._fail_writes_locked(
                    f"write retry time limit ({self.write_retry_timeout}s) expired"
                )

    def _check_writable_locked(self, extra_rows: int = 0) -> None:
        self._check_retry_limit_locked(extra_rows)
        if (
            self.drain_event.is_set()
            and not self.stop_event.is_set()
            and time.monotonic() >= self._drain_deadline
        ):
            self._fail_writes_locked("shutdown drain deadline expired")
        if self._write_failure is not None:
            raise type(self._write_failure)(str(self._write_failure))

    def raise_if_failed(self) -> None:
        """Fail a critical pipeline transition once the writer has entered its failed state."""
        with self._write_lock:
            self._check_writable_locked()

    def _drop_after_stop_locked(self, row_count: int) -> bool:
        if not self.drain_event.is_set():
            return False
        previous_count = self._post_stop_dropped_rows
        self._post_stop_dropped_rows += row_count
        self._unreported_shutdown_drops += row_count
        if previous_count == 0 and row_count:
            logger.warning(f"Dropped {row_count} row(s) received after database shutdown began")
        return True

    def _enqueue_row(self, row: tuple[str, tuple]) -> bool:
        with self._write_lock:
            if self._drop_after_stop_locked(1):
                return False
            self._check_writable_locked(1)
            self._pending_rows += 1
            self.write_queue.put_nowait(row)
            return True

    def _record_write_error(self, error: Exception) -> None:
        with self._write_lock:
            if not self.buffer:
                return
            if self._retry_error is None:
                self._retry_deadline = time.monotonic() + self.write_retry_timeout
                logger.error(f"Database write failed, retrying pending rows: {error}")
            self._retry_error = error
            self._check_retry_limit_locked()

    def _discard_pending_writes(self) -> None:
        with self._write_lock:
            logger.error(
                f"Database writer failed, dropping {self._pending_rows} pending row(s): "
                f"{self._write_failure}"
            )
            while not self.write_queue.empty():
                item = self.write_queue.get_nowait()
                if isinstance(item, _WriteRequest):
                    item.finish(False)
            while not self.bulk_queue.empty():
                self.bulk_queue.get_nowait()
            self.buffer.clear()
            self._buffered_bulk_counts = {}
            self._bulk_pending_by_round.clear()
            self._pending_rows = 0

    def flush(self, timeout: float | None = None, *, strict: bool = False) -> bool:
        """Wait for queued foreground writes. Strict mode also acknowledges row losses."""
        if self.writer_thread is None or not self.writer_thread.is_alive():
            return self._inactive_writer_is_clean("flush", strict=strict)

        return self._submit_write_command("flush", (), timeout, strict=strict)

    def _inactive_writer_is_clean(self, operation: str, *, strict: bool = False) -> bool:
        with self._write_lock:
            row_loss = strict and self._report_row_loss_locked()
            if self._write_failure is not None:
                return False
            if self._pending_rows:
                logger.error(
                    f"Database {operation} failed: writer stopped with unacknowledged writes"
                )
                return False
            return not row_loss

    def pending_row_loss_counts(self) -> tuple[int, int]:
        """Return unreported batch rejects and late shutdown drops, in that order."""
        with self._write_lock:
            return self._unreported_row_loss, self._unreported_shutdown_drops

    def _report_row_loss_locked(self) -> bool:
        rejected = self._unreported_row_loss
        if rejected:
            self._unreported_row_loss = 0
            logger.error(f"Database flush covered {rejected} rejected row(s)")
        dropped = self._unreported_shutdown_drops
        if dropped:
            self._unreported_shutdown_drops = 0
            logger.warning(f"Database flush covered {dropped} row(s) dropped during shutdown")
        return bool(rejected or dropped)

    def _submit_write_command(
        self,
        operation: str,
        payload: tuple,
        timeout: float | None,
        row_count: int = 0,
        *,
        strict: bool = False,
    ) -> bool:
        if timeout is None:
            timeout = self.flush_timeout
        with self._write_lock:
            if row_count and self._drop_after_stop_locked(row_count):
                return False
            self._check_retry_limit_locked(row_count)
            if self._write_failure is not None:
                return False
            if self.stop_event.is_set() or self.drain_event.is_set():
                logger.error(f"Database {operation} called during shutdown")
                return False
            request = _WriteRequest(operation, payload, row_count, timeout, strict=strict)
            self._pending_rows += row_count
            self.write_queue.put_nowait(request)

        try:
            return request.wait(self.request_hard_timeout_s)
        except DatabaseCommitOutcomeUnknownError as error:
            with self._write_lock:
                self._fail_writes_locked(str(error), error)
            raise

    # Tables that support supersede marking, mapped to the optional filters each accepts
    # (round_ge needs a round_number column; npy_path exists on inference_results and
    # inference_cadences)
    _SUPERSEDE_TABLES = {
        "training_stats": frozenset({"round_ge"}),
        "injection_stats": frozenset({"round_ge"}),
        "latent_snapshots": frozenset({"round_ge"}),
        "inference_results": frozenset({"npy_path"}),
        "inference_cadences": frozenset({"npy_path"}),
    }

    def mark_superseded(
        self,
        table: str,
        tag: str,
        *,
        round_ge: int | None = None,
        npy_path: str | None = None,
        timeout: float | None = None,
    ) -> bool:
        """
        Flag existing rows for `tag` as superseded (stale data from a failed attempt) so the
        default query_* filters ignore them. Rows are never deleted — pass
        include_superseded=True to a query method to inspect them.

        round_ge narrows the mark to round_number >= round_ge (training_stats /
        injection_stats / latent_snapshots only); npy_path narrows to one cadence file
        (inference_results / inference_cadences only).

        The command executes on the background writer thread (a command tuple through the
        write queue, like the flush sentinel) so single-writer semantics are preserved:
        buffered rows are flushed first, then the UPDATE runs — queue FIFO ordering
        guarantees every row queued before this call gets marked while later writes keep
        superseded = 0. Blocks until the mark lands; returns False on write failure, timeout, or shutdown.
        When the writer thread isn't running there are no queued rows to order against, so
        the UPDATE executes synchronously in the caller thread.
        """
        if table not in self._SUPERSEDE_TABLES:
            raise ValueError(
                f"mark_superseded does not support table {table!r}; "
                f"expected one of {sorted(self._SUPERSEDE_TABLES)}"
            )
        allowed_filters = self._SUPERSEDE_TABLES[table]
        if round_ge is not None and "round_ge" not in allowed_filters:
            raise ValueError(f"round_ge is not supported for table {table!r}")
        if npy_path is not None and "npy_path" not in allowed_filters:
            raise ValueError(
                "npy_path is only supported for tables 'inference_results' and 'inference_cadences'"
            )
        if not tag:
            raise ValueError("mark_superseded requires a non-empty tag")

        payload = (table, tag, round_ge, npy_path)
        if self.writer_thread is None or not self.writer_thread.is_alive():
            if not self._inactive_writer_is_clean("mark_superseded"):
                return False
            try:
                self._commit_superseded(*payload)
            except Exception:
                logger.exception(f"Database mark_superseded failed for {table}")
                return False
            return True

        return self._submit_write_command("mark_superseded", payload, timeout)

    def commit_inference_cadence(
        self,
        rows: list[tuple[str, tuple]],
        *,
        tag: str,
        npy_path: str,
        timeout: float | None = None,
    ) -> bool:
        """Atomically replace a cadence's results and manifest with the staged rows."""
        if self.writer_thread is None or not self.writer_thread.is_alive():
            with self._write_lock:
                if not self._drop_after_stop_locked(len(rows)) and self._write_failure is None:
                    logger.error("Cannot commit inference cadence without a database writer")
            return False
        return self._submit_write_command(
            "commit_inference_cadence", (rows.copy(), (tag, npy_path)), timeout, len(rows)
        )

    def _commit_superseded(
        self,
        table: str,
        tag: str,
        round_ge: int | None,
        npy_path: str | None,
    ) -> None:
        with self._get_connection() as conn:
            count = self._execute_mark_superseded(conn, table, tag, round_ge, npy_path)
            self._commit(conn)
        logger.info(
            f"Marked {count} row(s) superseded in {table} "
            f"(tag={tag}, round_ge={round_ge}, npy_path={npy_path})"
        )

    def _execute_mark_superseded(
        self, conn, table: str, tag: str, round_ge: int | None, npy_path: str | None
    ) -> int:
        """Apply an UPDATE in the caller's transaction using a whitelisted table."""
        query = f"UPDATE {table} SET superseded = 1 WHERE superseded = 0 AND tag = ?"
        params: list = [tag]

        if round_ge is not None:
            query += " AND round_number >= ?"
            params.append(round_ge)

        if npy_path is not None:
            query += " AND npy_path = ?"
            params.append(npy_path)

        return conn.cursor().execute(query, params).rowcount

    def _commit(self, conn) -> None:
        with self._write_lock:
            self._check_writable_locked()
        conn.commit()

    def _process_write_command(self, request: _WriteRequest) -> None:
        success = False
        started = request.start()
        try:
            if not started:
                return
            self.raise_if_failed()
            self._flush_pending()

            if request.operation == "mark_superseded":
                self._commit_superseded(*request.payload)
            elif request.operation == "commit_inference_cadence":
                rows, cadence = request.payload
                self._flush_buffer(rows, supersede_cadence=cadence)
            success = True
        except DatabaseWriteError:
            pass
        except Exception as error:
            self._record_write_error(error)
            logger.error(f"Database {request.operation} failed: {error}")
        finally:
            with self._write_lock:
                self._pending_rows -= request.row_count
                if started and request.strict and self._report_row_loss_locked():
                    success = False
            request.finish(success)

    def _settle_bulk_rows_locked(self, round_counts: dict[int, int]) -> None:
        for round_key, count in round_counts.items():
            remaining = self._bulk_pending_by_round.get(round_key, 0) - count
            if remaining > 0:
                self._bulk_pending_by_round[round_key] = remaining
            else:
                self._bulk_pending_by_round.pop(round_key, None)

    def _flush_pending(self) -> None:
        if not self.buffer:
            return
        rejected = self._flush_buffer()
        with self._write_lock:
            self._pending_rows -= len(self.buffer)
            self.buffer.clear()
            self._settle_bulk_rows_locked(self._buffered_bulk_counts)
            self._buffered_bulk_counts = {}
            self._retry_error = None
            self._unreported_row_loss += rejected

    def _flush_automatically(self) -> None:
        try:
            self._flush_pending()
        except DatabaseWriteError:
            pass
        except Exception as error:
            self._record_write_error(error)

    def _consume_bulk_item(self) -> bool:
        """Buffer one bulk chunk for the next transaction, alongside foreground rows."""
        if self._buffered_bulk_counts:
            return False
        with self._write_lock:
            try:
                table, rows, round_counts = self.bulk_queue.get_nowait()
            except Empty:
                return False
            self._write_lock.notify_all()
        self.buffer.extend((table, values) for values in rows)
        self._buffered_bulk_counts = round_counts
        return True

    def _writer_loop(self):
        """Drain the foreground queue first and service bounded bulk chunks when idle."""
        last_write_time = time.monotonic()

        while not self.stop_event.is_set():
            now = time.monotonic()
            draining = self.drain_event.is_set()
            with self._write_lock:
                self._check_retry_limit_locked()
                if self._write_failure is not None:
                    break
                if draining and now >= self._drain_deadline:
                    self._fail_writes_locked("shutdown drain deadline expired")
                    break
                retrying = self._retry_error is not None
                interval = self.write_retry_delay if retrying else self.write_interval
                deadline = last_write_time + interval
                if retrying:
                    deadline = min(deadline, self._retry_deadline)
            ceiling = 0.1 if retrying or draining else 1.0
            timeout = max(0.01, min(ceiling, deadline - now))
            if not retrying and not self.bulk_queue.empty():
                timeout = 0.01
            try:
                item = self.write_queue.get(timeout=0 if draining else timeout)
            except Empty:
                if draining and not self.buffer and self.bulk_queue.empty():
                    break
                if retrying and now < deadline:
                    self.stop_event.wait(
                        min(timeout, max(0.0, self._drain_deadline - now)) if draining else timeout
                    )
                    continue
                consumed_bulk = self._consume_bulk_item()
                if not draining and not consumed_bulk and time.monotonic() < deadline:
                    continue
            else:
                if isinstance(item, _WriteRequest):
                    self._process_write_command(item)
                    last_write_time = time.monotonic()
                    continue
                self.buffer.append(item)
                if retrying:
                    if time.monotonic() < deadline:
                        continue
                elif len(self.buffer) < self.write_buffer_max_size and (
                    draining or time.monotonic() < deadline
                ):
                    continue

            self._flush_automatically()
            last_write_time = time.monotonic()

        if self._write_failure is not None:
            self._discard_pending_writes()
        self.stop_event.set()

    def _insert_batch(
        self, cursor, table: str, sql: str, records: list[tuple], isolate: bool
    ) -> int:
        if not isolate:
            cursor.executemany(sql, records)
            if cursor.rowcount != len(records):
                raise sqlite3.IntegrityError(f"Incomplete insert into {table}")
            return 0

        cursor.execute("SAVEPOINT row_batch")
        try:
            cursor.executemany(sql, records)
            if cursor.rowcount != len(records):
                raise sqlite3.IntegrityError(f"Incomplete insert into {table}")
        except _ROW_ERRORS:
            cursor.execute("ROLLBACK TO row_batch")
            rejected = 0
            for record in records:
                cursor.execute("SAVEPOINT one_row")
                try:
                    cursor.execute(sql, record)
                    if cursor.rowcount != 1:
                        raise sqlite3.IntegrityError("Row was skipped")
                except _ROW_ERRORS:
                    cursor.execute("ROLLBACK TO one_row")
                    rejected += 1
                cursor.execute("RELEASE one_row")
        else:
            rejected = 0
        cursor.execute("RELEASE row_batch")
        return rejected

    def _flush_buffer(
        self,
        buffer: list[tuple[str, tuple]] | None = None,
        *,
        supersede_cadence: tuple[str, str] | None = None,
    ) -> int:
        """
        Write buffered data to database in a single transaction using executemany().

        Groups records by table and uses executemany() for bulk inserts, which is more efficient
        than individual execute() calls because the SQL is parsed once and reused for all rows.
        Defaults to the writer thread's buffer; an explicit `buffer` supports the inline
        no-writer path of write_injection_stats_bulk.
        """
        if buffer is None:
            buffer = self.buffer
        if not buffer and supersede_cadence is None:
            return 0

        isolate = supersede_cadence is None
        rejected = {}
        with self._get_connection() as conn:
            if isolate:
                conn.execute("BEGIN")
            if supersede_cadence is not None:
                # Sync the WAL before acknowledging science rows that permit stamp pruning.
                conn.execute("PRAGMA synchronous=FULL")
                tag, npy_path = supersede_cadence
                for table in ("inference_results", "inference_cadences"):
                    self._execute_mark_superseded(conn, table, tag, None, npy_path)
            cursor = conn.cursor()

            # Group records by table for bulk inserts
            system_resources_records: list[tuple] = []
            injection_stats_records: list[tuple] = []
            training_stats_records: list[tuple] = []
            latent_snapshots_records: list[tuple] = []
            inference_results_records: list[tuple] = []
            inference_cadences_records: list[tuple] = []
            pipeline_stages_records: list[tuple] = []

            for table, values in buffer:
                if table == "system_resources":
                    system_resources_records.append(values)
                elif table == "injection_stats":
                    injection_stats_records.append(values)
                elif table == "training_stats":
                    training_stats_records.append(values)
                elif table == "latent_snapshots":
                    latent_snapshots_records.append(values)
                elif table == "inference_results":
                    inference_results_records.append(values)
                elif table == "inference_cadences":
                    inference_cadences_records.append(values)
                elif table == "pipeline_stages":
                    pipeline_stages_records.append(values)
                else:
                    raise ValueError(f"Unsupported database write table {table!r}")

            # Bulk insert each table type
            if system_resources_records:
                rejected["system_resources"] = self._insert_batch(
                    cursor,
                    "system_resources",
                    """
                    INSERT INTO system_resources
                    (timestamp, resource_type, resource_name, value, unit, tag, metadata)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    system_resources_records,
                    isolate,
                )

            if injection_stats_records:
                rejected["injection_stats"] = self._insert_batch(
                    cursor,
                    "injection_stats",
                    """
                    INSERT INTO injection_stats
                    (timestamp, stat_name, value, round_number, chunk_number, sample_index,
                     background_index, signal_class, signal_type, injection_stage, is_finite,
                     slope_clamped, tag, metadata)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    injection_stats_records,
                    isolate,
                )

            if training_stats_records:
                rejected["training_stats"] = self._insert_batch(
                    cursor,
                    "training_stats",
                    """
                    INSERT INTO training_stats
                    (timestamp, model_name, stat_name, value, round_number, epoch_number,
                     tag, metadata, is_finite)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    training_stats_records,
                    isolate,
                )

            if latent_snapshots_records:
                rejected["latent_snapshots"] = self._insert_batch(
                    cursor,
                    "latent_snapshots",
                    """
                    INSERT INTO latent_snapshots
                    (timestamp, model_name, round_number, epoch_number, step_number,
                     cadence_index, signal_type, latent_vector, snr_base, snr_range, tag,
                     metadata)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    latent_snapshots_records,
                    isolate,
                )

            if inference_results_records:
                rejected["inference_results"] = self._insert_batch(
                    cursor,
                    "inference_results",
                    """
                    INSERT INTO inference_results
                    (timestamp, npy_path, snippet_index, prediction, confidence, latent_vector,
                     target, session, cadence_id, band, frequency_mhz, timestamp_observed,
                     h5_path, tag, metadata, screening_proba, mc_mean, mc_std, catalog_cadence_id)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    inference_results_records,
                    isolate,
                )

            if inference_cadences_records:
                rejected["inference_cadences"] = self._insert_batch(
                    cursor,
                    "inference_cadences",
                    """
                    INSERT INTO inference_cadences
                    (timestamp, tag, csv_path, cadence_key, npy_path, status, n_stamps,
                     n_candidates, confidence_summary, duration_s, config_fingerprint,
                     cadence_identity)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    inference_cadences_records,
                    isolate,
                )

            if pipeline_stages_records:
                rejected["pipeline_stages"] = self._insert_batch(
                    cursor,
                    "pipeline_stages",
                    """
                    INSERT INTO pipeline_stages
                    (stage, start_time, end_time, duration_s, tag, metadata)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    pipeline_stages_records,
                    isolate,
                )

            self._commit(conn)

        for table, count in rejected.items():
            if count:
                logger.error(f"Rejected {count} of the buffered rows for {table}")
        return sum(rejected.values())

    def write_system_resource(
        self,
        resource_type: str,
        resource_name: str,
        value: float | None,
        unit: str | None = None,
        tag: str | None = None,
        timestamp: float | None = None,
    ) -> bool:
        """
        Queue a non-blocking write to system_resources.

        resource_type takes broad categories like 'cpu', 'ram', 'gpu'; resource_name takes
        finer sub-labels like 'system_total' or 'process_tree'. unit is a free-form label
        ('percent', 'MB', etc.). Timestamp defaults to current wall time if omitted.
        """
        try:
            numeric_value = float(value)
            ts = time.time() if timestamp is None else float(timestamp)
            if not (
                math.isfinite(numeric_value)
                and math.isfinite(ts)
                and isinstance(resource_type, str)
                and isinstance(resource_name, str)
                and (unit is None or isinstance(unit, str))
                and (tag is None or isinstance(tag, str))
            ):
                raise ValueError("invalid resource row")
            return self._enqueue_row(
                (
                    "system_resources",
                    (
                        ts,
                        resource_type,
                        resource_name,
                        numeric_value,
                        unit,
                        tag,
                        get_system_metadata(),
                    ),
                )
            )
        except (TypeError, ValueError, OverflowError, DatabaseWriteError) as error:
            with self._write_lock:
                self._system_resource_rejects += 1
                now = time.monotonic()
                if now >= self._next_resource_reject_log:
                    logger.error(
                        f"Rejected system_resources samples: {self._system_resource_rejects} "
                        f"total (latest: {error})"
                    )
                    self._next_resource_reject_log = now + 60.0
            return False

    # TODO: write checks to sanitize values before writing to db. raise error if problematic value passed
    def write_injection_stat(
        self,
        stat_name: str,
        value: float,
        round_number: int | None = None,
        chunk_number: int | None = None,
        sample_index: int | None = None,
        background_index: int | None = None,
        signal_class: str | None = None,
        signal_type: str | None = None,
        injection_stage: str | None = None,
        slope_clamped: bool | None = None,
        tag: str | None = None,
        timestamp: float | None = None,
    ):
        """
        Queue a non-blocking write to injection_stats.

        stat_name labels the metric (global_mean, eti_snr, rfi_drift_rate, num_samples, etc.).
        signal_class is one of {main, false, true}; signal_type is one of
        {false_no_signal, false_with_rfi, true_only_eti, true_eti_rfi}; injection_stage is one of
        {A (pre-inj pre-norm), B (post-inj pre-norm), C (post-inj post-norm)}. Non-finite values
        are coerced to 0.0 with is_finite=0 so queries can drop them via the default only_finite
        filter — this is required because the schema's NOT NULL constraint forbids storing NaN/Inf
        directly. Timestamp defaults to current wall time.
        """
        metadata_json = get_system_metadata()

        # Since higher-order moments from _compute_intensity_stats() could lead to NaN/Inf values
        # We explicitly check if a value is finite to set the flag accordingly
        # We will opt to store these values as 0.0 due to the schema's NOT NULL constraint
        # However, queries for injection_stats should by default use the is_finite flag, unless
        # sanitization is explicitly not needed
        is_finite = 1 if np.isfinite(value) else 0
        sanitized_value = float(value) if is_finite else 0.0

        if not is_finite:
            logger.warning(
                f"write_injection_stat: {stat_name} is {value}, storing as 0.0 with is_finite=0"
            )

        # Convert slope_clamped bool to int (0 or 1), defaulting to 0 if None
        slope_clamped_int = 1 if slope_clamped else 0

        self._enqueue_row(
            (
                "injection_stats",
                (
                    timestamp or time.time(),
                    stat_name,
                    sanitized_value,
                    round_number,
                    chunk_number,
                    sample_index,
                    background_index,
                    signal_class,
                    signal_type,
                    injection_stage,
                    is_finite,
                    slope_clamped_int,
                    tag,
                    metadata_json,
                ),
            )
        )

    def write_injection_stats_bulk(self, stats: list[dict], tag: str | None = None) -> None:
        """
        Queue a batch of injection-stat rows on the bounded bulk lane (#277).

        Each dict takes the same keys as write_injection_stat's parameters (stat_name and
        value required; the rest optional). Semantics per row are identical — NaN/Inf
        coercion with is_finite=0, slope_clamped bool -> int — but the batch shares ONE
        system-metadata lookup and is enqueued in bulk_chunk_rows-sized chunks, so a
        ~300K-row segment costs a handful of queue operations instead of ~300K (the per-row
        Python overhead that capped the writer at ~590 rows/s). put() blocks when the bulk
        lane is full — deliberate backpressure on the (background) enqueuer; never call this
        from the training-critical path. With no writer thread running the rows are written
        inline, mirroring mark_superseded's no-writer path.
        """
        with self._write_lock:
            if self._drop_after_stop_locked(len(stats)):
                return
            self._check_writable_locked()
        metadata_json = get_system_metadata()
        now = time.time()

        rows: list[tuple] = []
        non_finite = 0
        for stat in stats:
            value = stat["value"]
            is_finite = 1 if np.isfinite(value) else 0
            if not is_finite:
                non_finite += 1
            round_number = stat.get("round_number")
            rows.append(
                (
                    stat.get("timestamp") or now,
                    stat["stat_name"],
                    float(value) if is_finite else 0.0,
                    round_number,
                    stat.get("chunk_number"),
                    stat.get("sample_index"),
                    stat.get("background_index"),
                    stat.get("signal_class"),
                    stat.get("signal_type"),
                    stat.get("injection_stage"),
                    is_finite,
                    1 if stat.get("slope_clamped") else 0,
                    tag,
                    metadata_json,
                )
            )
        if non_finite:
            logger.warning(
                f"write_injection_stats_bulk: coerced {non_finite} non-finite value(s) to 0.0 "
                "with is_finite=0"
            )

        if not rows:
            return

        with self._write_lock:
            if self._drop_after_stop_locked(len(rows)):
                return
            writer = self.writer_thread
        if writer is None or not writer.is_alive():
            self._write_bulk_inline(rows)
            return

        for start in range(0, len(rows), self.bulk_chunk_rows):
            chunk = rows[start : start + self.bulk_chunk_rows]
            chunk_counts: dict[int, int] = {}
            for values in chunk:
                round_key = values[3] if values[3] is not None else -1
                chunk_counts[round_key] = chunk_counts.get(round_key, 0) + 1

            with self._write_lock:
                while True:
                    if self._drop_after_stop_locked(len(rows) - start):
                        return
                    if not writer.is_alive() or self.stop_event.is_set():
                        self._check_writable_locked()
                        # This chunk has no pending count to settle if the inline write fails.
                        chunk_counts = None
                        break
                    self._check_writable_locked(len(chunk))
                    try:
                        self.bulk_queue.put_nowait(("injection_stats", chunk, chunk_counts))
                    except Full:
                        self._write_lock.wait(0.1)
                        continue
                    for round_key, count in chunk_counts.items():
                        self._bulk_pending_by_round[round_key] = (
                            self._bulk_pending_by_round.get(round_key, 0) + count
                        )
                    self._pending_rows += len(chunk)
                    break
            if chunk_counts is None:
                self._write_bulk_inline(chunk)

    def _write_bulk_inline(self, rows: list[tuple]) -> None:
        try:
            rejected = self._flush_buffer([("injection_stats", values) for values in rows])
        except sqlite3.Error as error:
            raise DatabaseWriteError(f"Inline injection-stat write failed: {error}") from error
        if rejected:
            with self._write_lock:
                self._unreported_row_loss += rejected

    def injection_backlog_rows(self, max_round: int | None = None) -> int:
        """
        Bulk-lane injection rows enqueued but not yet committed for rounds <= max_round
        (None = all rounds). Rows with round_number None are counted against every
        max_round (conservative). Plot code uses this to verify a round's injection rows
        are all committed before rendering its figures (#277).
        """
        with self._write_lock:
            if max_round is None:
                return sum(self._bulk_pending_by_round.values())
            return sum(
                count
                for round_key, count in self._bulk_pending_by_round.items()
                if round_key == -1 or round_key <= max_round
            )

    # TODO: write checks to sanitize values before writing to db. raise error if problematic value passed
    def write_training_stat(
        self,
        model_name: str,
        stat_name: str,
        value: float,
        round_number: int | None = None,
        epoch_number: int | None = None,
        tag: str | None = None,
        timestamp: float | None = None,
    ):
        """
        Queue a non-blocking write to training_stats.

        model_name labels the model ('beta_vae', 'rf'); stat_name labels the metric ('total_loss',
        'reconstruction_loss', 'learning_rate', etc.). Timestamp defaults to current wall time.

        Non-finite (or None) values are coerced to 0.0 with is_finite=0 (#289) — the
        injection_stats semantics — so queries can drop them via the default only_finite
        filter. Writing them raw is impossible anyway: sqlite binds NaN as NULL, and the NOT
        NULL constraint used to make the whole flush batch vanish.
        """
        metadata_json = get_system_metadata()

        is_finite = 1 if value is not None and np.isfinite(value) else 0
        if not is_finite:
            logger.warning(
                f"write_training_stat: {stat_name} is {value}, storing as 0.0 with is_finite=0"
            )

        self._enqueue_row(
            (
                "training_stats",
                (
                    timestamp or time.time(),
                    model_name,
                    stat_name,
                    float(value) if is_finite else 0.0,
                    round_number,
                    epoch_number,
                    tag,
                    metadata_json,
                    is_finite,
                ),
            )
        )

    # TODO: write checks to sanitize values before writing to db. raise error if problematic value passed
    def write_latent_snapshot(
        self,
        model_name: str,
        round_number: int,
        epoch_number: int,
        step_number: int,
        cadence_index: int,
        signal_type: str,
        latent_vector: list[list[float]],
        snr_base: int | None = None,
        snr_range: int | None = None,
        tag: str | None = None,
        timestamp: float | None = None,
    ):
        """
        Queue a non-blocking write to latent_snapshots.

        cadence_index is the position within the viz batch (0 to num_cadences-1). signal_type is
        one of {false_no_signal, false_with_rfi, true_only_eti, true_eti_rfi}. latent_vector is a
        nested list of shape (6, latent_dim), serialized to JSON before storage. Timestamp defaults
        to current wall time.
        """
        metadata_json = get_system_metadata()
        latent_vector_json = json.dumps(latent_vector)

        self._enqueue_row(
            (
                "latent_snapshots",
                (
                    timestamp or time.time(),
                    model_name,
                    round_number,
                    epoch_number,
                    step_number,
                    cadence_index,
                    signal_type,
                    latent_vector_json,
                    snr_base,
                    snr_range,
                    tag,
                    metadata_json,
                ),
            )
        )

    def write_latent_snapshots_bulk(
        self,
        model_name: str,
        round_number: int,
        epoch_number: int,
        step_number: int,
        snapshots: list[tuple],
        snr_base: int | None = None,
        snr_range: int | None = None,
        tag: str | None = None,
        timestamp: float | None = None,
    ) -> None:
        """
        Queue one snapshot capture's worth of latent_snapshots rows in a single call.

        `snapshots` is a list of (cadence_index, signal_type, latent_vector) tuples sharing
        the given capture-level fields; latent_vector is array-like of shape
        (num_observations, latent_dim). Row semantics are identical to per-row
        write_latent_snapshot calls, but the system-metadata lookup happens once per batch
        instead of once per cadence — the per-row Python cost ran inside the epoch loop via
        _capture_latent_snapshot (measured ~0.12 s per capture at 3,840 rows).
        """
        metadata_json = get_system_metadata()
        ts = timestamp or time.time()
        for cadence_index, signal_type, latent_vector in snapshots:
            self._enqueue_row(
                (
                    "latent_snapshots",
                    (
                        ts,
                        model_name,
                        round_number,
                        epoch_number,
                        step_number,
                        cadence_index,
                        signal_type,
                        json.dumps(np.asarray(latent_vector).tolist()),
                        snr_base,
                        snr_range,
                        tag,
                        metadata_json,
                    ),
                )
            )

    # TODO: write checks to sanitize values before writing to db. raise error if problematic value passed
    def write_inference_result(
        self,
        npy_path: str,
        snippet_index: int,
        prediction: int,
        confidence: float,
        latent_vector: np.ndarray | None = None,
        target: str | None = None,
        session: str | None = None,
        cadence_id: str | int | None = None,
        band: str | None = None,
        frequency_mhz: float | None = None,
        timestamp_observed: float | None = None,
        h5_path: str | None = None,
        tag: str | None = None,
        timestamp: float | None = None,
        screening_proba: float | None = None,
        mc_mean: float | None = None,
        mc_std: float | None = None,
        *,
        write_buffer: list[tuple[str, tuple]] | None = None,
    ):
        """
        Queue a non-blocking write to inference_results or stage it in a cadence buffer.

        prediction is 0 (RFI) or 1 (candidate); confidence is in [0.0, 1.0]. latent_vector, when
        provided, is a (6 * latent_dim,) array that gets serialized to JSON for later analysis.
        target, session, cadence_id, band, frequency_mhz, timestamp_observed, and h5_path carry
        the observational provenance (e.g. target='DDO210', session='AGBT18A_999_103', band='L').
        The stripped ID goes in catalog_cadence_id. Canonical non-negative integers that fit
        in SQLite also populate cadence_id.
        cadence_id accepts strings, non-boolean integers, and None. Other types raise TypeError.
        Timestamp defaults to current wall time (distinct from timestamp_observed, which is the
        original observation time). Candidate confidence is the selected decision probability.
        screening_proba is the deterministic probability. mc_mean and mc_std report optional
        uncertainty and are NULL when the stamp was not sampled.
        """
        catalog_cadence_id = _normalize_cadence_id(cadence_id)
        metadata_json = get_system_metadata()

        # Convert latent vector to JSON string if provided
        latent_json = None
        if latent_vector is not None:
            latent_json = json.dumps(latent_vector.tolist())

        row = (
            "inference_results",
            (
                timestamp or time.time(),
                npy_path,
                snippet_index,
                prediction,
                confidence,
                latent_json,
                target,
                session,
                _canonical_integer_cadence_id(catalog_cadence_id),
                band,
                frequency_mhz,
                timestamp_observed,
                h5_path,
                tag,
                metadata_json,
                screening_proba,
                mc_mean,
                mc_std,
                catalog_cadence_id,
            ),
        )
        if write_buffer is None:
            self._enqueue_row(row)
        else:
            write_buffer.append(row)

    # TODO: write checks to sanitize values before writing to db. raise error if problematic value passed
    def write_inference_cadence(
        self,
        npy_path: str,
        status: str,
        tag: str | None = None,
        csv_path: str | None = None,
        cadence_key: tuple | list | None = None,
        n_stamps: int | None = None,
        n_candidates: int | None = None,
        confidence_summary: dict | None = None,
        duration_s: float | None = None,
        config_fingerprint: str | None = None,
        timestamp: float | None = None,
        *,
        cadence_identity: str | None = None,
        write_buffer: list[tuple[str, tuple]] | None = None,
    ):
        """
        Queue a non-blocking manifest write or stage it in a cadence buffer.

        One row per (cadence, stage transition): status='preprocessed' when the cadence's
        stamp .npy lands (n_stamps set, aggregates None), status='inferred' when inference
        completes (aggregates set and older rows superseded in the cadence transaction),
        status='failed' when inference fails, and status='skipped_<reason>' when
        preprocessing did not produce stamps. Recoverable failures can be retried.
        cadence_key and confidence_summary are JSON-serialized. cadence_identity is the
        full digest of the ordered observation paths when available. On inferred rows,
        confidence_summary holds the decision rule, confidence aggregates, and n_load_rejected.
        The inference driver records failure_reason on failed rows and n_load_rejected
        when rows were discarded. Skipped rows may carry pre-read h5_paths and h5_file_stats.
        duration_s is the stage's wall-clock duration. Timestamp defaults to current wall time.
        """
        cadence_key_json = None
        if cadence_key is not None:
            cadence_key_json = json.dumps([str(part) for part in cadence_key])
        confidence_summary_json = None
        if confidence_summary is not None:
            confidence_summary_json = json.dumps(confidence_summary)

        row = (
            "inference_cadences",
            (
                timestamp or time.time(),
                tag,
                csv_path,
                cadence_key_json,
                npy_path,
                status,
                n_stamps,
                n_candidates,
                confidence_summary_json,
                duration_s,
                config_fingerprint,
                cadence_identity,
            ),
        )
        if write_buffer is None:
            self._enqueue_row(row)
        else:
            write_buffer.append(row)

    # TODO: write checks to sanitize values before writing to db. raise error if problematic value passed
    def write_pipeline_stage(
        self,
        stage: str,
        start_time: float,
        end_time: float,
        tag: str | None = None,
        metadata: str | None = None,
    ):
        """
        Queue a non-blocking write to pipeline_stages.

        stage is a hierarchical dot-name ("train.round_02.data_generation"); start_time /
        end_time are unix timestamps bounding the span (duration_s is derived here so the
        table stays internally consistent). metadata, when given, is an already-serialized
        JSON string (aetherscan.benchmark owns the serialization). Prefer the stage_timer /
        record_stage helpers in aetherscan.benchmark over calling this directly.
        """
        self._enqueue_row(
            (
                "pipeline_stages",
                (
                    stage,
                    start_time,
                    end_time,
                    end_time - start_time,
                    tag,
                    metadata,
                ),
            )
        )

    # Column whitelists per table (for SQL injection prevention when using column projection)
    _SYSTEM_RESOURCES_COLUMNS = {
        "id",
        "timestamp",
        "resource_type",
        "resource_name",
        "value",
        "unit",
        "tag",
        "metadata",
    }
    _INJECTION_STATS_COLUMNS = {
        "id",
        "timestamp",
        "stat_name",
        "value",
        "round_number",
        "chunk_number",
        "sample_index",
        "background_index",
        "signal_class",
        "signal_type",
        "injection_stage",
        "is_finite",
        "slope_clamped",
        "tag",
        "metadata",
        "superseded",
    }
    _TRAINING_STATS_COLUMNS = {
        "id",
        "timestamp",
        "model_name",
        "stat_name",
        "value",
        "round_number",
        "epoch_number",
        "tag",
        "metadata",
        "superseded",
        "is_finite",
    }
    _LATENT_SNAPSHOTS_COLUMNS = {
        "id",
        "timestamp",
        "model_name",
        "round_number",
        "epoch_number",
        "step_number",
        "cadence_index",
        "signal_type",
        "latent_vector",
        "snr_base",
        "snr_range",
        "tag",
        "metadata",
        "superseded",
    }
    _INFERENCE_RESULTS_COLUMNS = {
        "id",
        "timestamp",
        "npy_path",
        "snippet_index",
        "prediction",
        "confidence",
        "latent_vector",
        "target",
        "session",
        "cadence_id",
        "catalog_cadence_id",
        "band",
        "frequency_mhz",
        "timestamp_observed",
        "h5_path",
        "tag",
        "metadata",
        "superseded",
        "screening_proba",
        "mc_mean",
        "mc_std",
    }
    _INFERENCE_CADENCES_COLUMNS = {
        "id",
        "timestamp",
        "tag",
        "csv_path",
        "cadence_key",
        "cadence_identity",
        "npy_path",
        "status",
        "n_stamps",
        "n_candidates",
        "confidence_summary",
        "duration_s",
        "config_fingerprint",
        "superseded",
    }
    _PIPELINE_STAGES_COLUMNS = {
        "id",
        "stage",
        "start_time",
        "end_time",
        "duration_s",
        "tag",
        "metadata",
    }

    @staticmethod
    def _build_select(table: str, columns: list[str] | None, whitelist: set[str]) -> str:
        """
        Build SELECT clause with optional column projection
        Use SELECT * if no columns provided; Use SELECT col_1, ..., col_n if columns provided
        Validates columns exist in table from whitelist. Raise ValueError if any column is invalid

        Note that this API is not meant for public consumption, and should never be called with
        user input! Since `table` is interpolated directly, this represents a possible SQL injection
        vector
        """
        if columns is None:
            return f"SELECT * FROM {table}"
        # Validate all requested columns against whitelist
        invalid = set(columns) - whitelist
        if invalid:
            raise ValueError(f"Invalid column(s) for {table}: {invalid}")
        cols = ", ".join(columns)
        return f"SELECT {cols} FROM {table}"

    @staticmethod
    def _add_str_filter(
        query: str,
        params: list,
        column: str,
        value: str | list[str],
    ) -> str:
        """
        Handle str or list[str] filter
        Use = for str; Use IN for list

        Note that this is an asymmetric API:
            params (list -> mutable) is modified in place,
            query (str -> immutable) is returned as a new value.
        A cleaner approach would be to either return both (query, params), or modify both in-place
        However, functionally, this method is correct as is, and should be noted by the caller
        """
        if isinstance(value, list):
            if not value:
                return query
            placeholders = ", ".join("?" for _ in value)
            query += f" AND {column} IN ({placeholders})"
            params.extend(value)
        else:
            query += f" AND {column} = ?"
            params.append(value)
        return query

    # NOTE: how to additionally filter by metadata (e.g. machine_name)?
    # NOTE: should we also let user filter by value (e.g. >= or <= some value)?
    def query_system_resource(
        self,
        resource_type: str | list[str] | None = None,
        resource_name: str | list[str] | None = None,
        tag: str | list[str] | None = None,
        start_time: float | None = None,
        end_time: float | None = None,
        columns: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Query rows from system_resources as a list of dicts.

        resource_type, resource_name, and tag accept either a single value (= filter) or a list
        (IN filter). start_time/end_time bound the timestamp range (unix time, inclusive on both
        ends). columns lets callers project a subset of fields; values are validated against
        _SYSTEM_RESOURCES_COLUMNS to block SQL injection through column names.
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()

            select = self._build_select("system_resources", columns, self._SYSTEM_RESOURCES_COLUMNS)
            # WHERE 1=1 is a way of building parametrized queries
            # Since 1=1 is always true, it does nothing functionally
            # But it allows us to safely add more conditions by appending AND clauses
            # While not breaking the query if none are added
            query = f"{select} WHERE 1=1"
            params = []

            # Build the query dynamically based on user-specified conditions
            if resource_type:
                query = self._add_str_filter(query, params, "resource_type", resource_type)

            if resource_name:
                query = self._add_str_filter(query, params, "resource_name", resource_name)

            if tag:
                query = self._add_str_filter(query, params, "tag", tag)

            if start_time is not None:
                query += " AND timestamp >= ?"
                params.append(start_time)

            if end_time is not None:
                query += " AND timestamp <= ?"
                params.append(end_time)

            # NOTE: removing ORDER BY to reduce indexing costs
            # Intentionally hard-coded. Update if schema changes
            # query += " ORDER BY tag, timestamp, resource_type, resource_name"

            cursor.execute(query, params)

            # Create a list of column names using query result's metadata
            result_columns = [desc[0] for desc in cursor.description]
            # Pair column names with values and return to user as a dict
            return [dict(zip(result_columns, row, strict=False)) for row in cursor.fetchall()]

    def query_system_resource_decimated(
        self,
        tag: str,
        start_time: float,
        end_time: float,
        max_points_per_series: int,
    ) -> list[dict[str, Any]]:
        """
        Per-series uniformly-strided subset of system_resources rows for the teardown
        resource plot (#301): a multi-week catalog run accumulates tens of millions of
        rows while the plot renders ~2k px wide, so materializing every row cost a
        multi-GB teardown RAM spike for invisible detail. The stride is computed from the
        LARGEST series so every (resource_type, resource_name) line keeps up to
        max_points_per_series uniformly-spaced points; stride 1 degenerates to the full
        query. Returns the same dict shape as query_system_resource.
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT MAX(cnt) FROM (SELECT COUNT(*) AS cnt FROM system_resources"
                " WHERE tag = ? AND timestamp >= ? AND timestamp <= ?"
                " GROUP BY resource_type, resource_name)",
                (tag, start_time, end_time),
            )
            max_series = cursor.fetchone()[0] or 0
            stride = max(1, -(-max_series // max_points_per_series))  # ceil div
            if stride == 1:
                # Small run: identical to the unstrided query (window overhead skipped)
                return self.query_system_resource(tag=tag, start_time=start_time, end_time=end_time)
            cursor.execute(
                "SELECT * FROM ("
                " SELECT *, ROW_NUMBER() OVER ("
                "   PARTITION BY resource_type, resource_name ORDER BY timestamp"
                " ) AS _rn FROM system_resources"
                " WHERE tag = ? AND timestamp >= ? AND timestamp <= ?"
                ") WHERE (_rn - 1) % ? = 0",
                (tag, start_time, end_time, stride),
            )
            result_columns = [desc[0] for desc in cursor.description]
            rows = [dict(zip(result_columns, row, strict=False)) for row in cursor.fetchall()]
            for row in rows:
                row.pop("_rn", None)
            logger.info(
                f"Resource-plot query decimated by stride {stride} "
                f"(largest series {max_series} rows -> <= {max_points_per_series}/series)"
            )
            return rows

    def query_injection_stat_time_span(
        self,
        tag: str,
        start_round_number: int | None = None,
        end_round_number: int | None = None,
    ) -> tuple[float, float] | None:
        """
        MIN/MAX timestamp over a tag's injection_stats rows, optionally bounded to a round
        range. One deliberate full-partition aggregate (no timestamp filter; superseded and
        non-finite rows included) that lets callers tighten the (tag, timestamp) index window
        for the many row-level queries that follow — those run on the timestamp/stat-leading
        indexes (their round terms carry the `+` planner guard, see query_injection_stat), so
        a run-wide window would make every round-scoped query re-scan the tag's whole
        history. This aggregate itself is the intended reader of idx_injection_stats_by_round
        (v9): tag equality + round range + in-index timestamp make it a covering index-only
        scan. The span covers every row a filtered query could return for those rounds, so
        intersecting a query window with it never changes that query's result set. Returns
        None when no rows match.
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            query = "SELECT MIN(timestamp), MAX(timestamp) FROM injection_stats WHERE tag = ?"
            params: list = [tag]
            if start_round_number is not None:
                query += " AND round_number >= ?"
                params.append(start_round_number)
            if end_round_number is not None:
                query += " AND round_number <= ?"
                params.append(end_round_number)
            cursor.execute(query, params)
            row = cursor.fetchone()
        if row is None or row[0] is None:
            return None
        return float(row[0]), float(row[1])

    # NOTE: how to additionally filter by metadata (e.g. machine_name)?
    # NOTE: should we also let user filter by value (e.g. >= or <= some value)?
    def query_injection_stat(
        self,
        stat_name: str | list[str] | None = None,
        start_round_number: int | None = None,
        end_round_number: int | None = None,
        start_chunk_number: int | None = None,
        end_chunk_number: int | None = None,
        start_sample_index: int | None = None,
        end_sample_index: int | None = None,
        start_background_index: int | None = None,
        end_background_index: int | None = None,
        signal_class: str | list[str] | None = None,
        signal_type: str | list[str] | None = None,
        injection_stage: str | list[str] | None = None,
        only_finite: bool = True,
        only_slope_clamped: bool | None = None,
        tag: str | list[str] | None = None,
        start_time: float | None = None,
        end_time: float | None = None,
        columns: list[str] | None = None,
        include_superseded: bool = False,
    ) -> list[dict[str, Any]]:
        """
        Query rows from injection_stats as a list of dicts.

        String filters (stat_name, signal_class, signal_type, injection_stage, tag) accept either
        a single value (= filter) or a list (IN filter). signal_class is one of {main, false, true};
        signal_type is one of {false_no_signal, false_with_rfi, true_only_eti, true_eti_rfi};
        injection_stage is one of {A=pre-inj pre-norm, B=post-inj pre-norm, C=post-inj post-norm}.
        start_*/end_* pairs bound the corresponding integer column. only_finite (default True)
        drops rows where the stored value was non-finite at write time; only_slope_clamped, when
        not None, filters by the slope_clamped flag. include_superseded (default False) controls
        whether rows flagged stale by mark_superseded() are returned. columns is validated
        against _INJECTION_STATS_COLUMNS.
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()

            select = self._build_select("injection_stats", columns, self._INJECTION_STATS_COLUMNS)
            # WHERE 1=1 is a way of building parametrized queries
            # Since 1=1 is always true, it does nothing functionally
            # But it allows us to safely add more conditions by appending AND clauses
            # While not breaking the query if none are added
            query = f"{select} WHERE 1=1"
            params = []

            # Build the query dynamically based on user-specified conditions
            if stat_name:
                query = self._add_str_filter(query, params, "stat_name", stat_name)

            # `+round_number`: the unary plus keeps the term out of index selection
            # (semantics unchanged for the int-typed params this API takes — the `+` also
            # drops column affinity, so a numeric *string* bound here would no longer
            # coerce; the signature's `int | None` is the boundary). Without it, the
            # no-ANALYZE planner prefers idx_injection_stats_by_round's leading range over
            # by_stat's equality prefix for the ~165-query plot pass — re-creating the
            # pre-v7 pathology (see the v9 entry in the version-history comment).
            if start_round_number is not None:
                query += " AND +round_number >= ?"
                params.append(start_round_number)

            if end_round_number is not None:
                query += " AND +round_number <= ?"
                params.append(end_round_number)

            if start_chunk_number is not None:
                query += " AND chunk_number >= ?"
                params.append(start_chunk_number)

            if end_chunk_number is not None:
                query += " AND chunk_number <= ?"
                params.append(end_chunk_number)

            if start_sample_index is not None:
                query += " AND sample_index >= ?"
                params.append(start_sample_index)

            if end_sample_index is not None:
                query += " AND sample_index <= ?"
                params.append(end_sample_index)

            if start_background_index is not None:
                query += " AND background_index >= ?"
                params.append(start_background_index)

            if end_background_index is not None:
                query += " AND background_index <= ?"
                params.append(end_background_index)

            if signal_class:
                query = self._add_str_filter(query, params, "signal_class", signal_class)

            if signal_type:
                query = self._add_str_filter(query, params, "signal_type", signal_type)

            if injection_stage:
                query = self._add_str_filter(query, params, "injection_stage", injection_stage)

            if only_finite:
                query += " AND is_finite = 1"

            if only_slope_clamped is not None:
                query += " AND slope_clamped = ?"
                params.append(1 if only_slope_clamped else 0)

            if not include_superseded:
                query += " AND superseded = 0"

            if tag:
                query = self._add_str_filter(query, params, "tag", tag)

            if start_time is not None:
                query += " AND timestamp >= ?"
                params.append(start_time)

            if end_time is not None:
                query += " AND timestamp <= ?"
                params.append(end_time)

            # NOTE: removing ORDER BY to reduce indexing costs
            # Intentionally hard-coded. Update if schema changes
            # query += " ORDER BY tag, signal_class, signal_type, round_number, chunk_number, sample_index, stat_name"

            cursor.execute(query, params)

            # Create a list of column names using query result's metadata
            result_columns = [desc[0] for desc in cursor.description]
            # Pair column names with values and return to user as a dict
            return [dict(zip(result_columns, row, strict=False)) for row in cursor.fetchall()]

    def query_injection_stat_stability(
        self,
        stat_name: str | list[str] | None = None,
        start_round_number: int | None = None,
        end_round_number: int | None = None,
        injection_stage: str | list[str] | None = None,
        tag: str | list[str] | None = None,
        start_time: float | None = None,
        end_time: float | None = None,
        include_superseded: bool = False,
    ) -> list[dict[str, Any]]:
        """
        Per-round aggregation of injection_stats for sanitization and clamping rates.

        Returns dicts of {round_number, total_count, non_finite_count, clamped_count} so callers
        can compute sanitization rate (non_finite_count / total_count) and clamping rate
        (clamped_count / total_count) without fetching every row. Preferred over
        query_injection_stat + Python-side aggregation: SQLite's native COUNT/SUM in C beats
        materializing rows into Python dicts and iterating. String filters accept str or list[str];
        start_round_number/end_round_number bound the rounds aggregated (#277 — callers scope to
        the rounds being plotted so pre-generated later rounds don't show partial bars).
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()

            query = """
                SELECT
                    round_number,
                    COUNT(*) as total_count,
                    SUM(CASE WHEN is_finite = 0 THEN 1 ELSE 0 END) as non_finite_count,
                    SUM(CASE WHEN slope_clamped = 1 THEN 1 ELSE 0 END) as clamped_count
                FROM injection_stats
                WHERE 1=1
            """
            params: list = []

            if stat_name:
                query = self._add_str_filter(query, params, "stat_name", stat_name)

            # `+round_number` planner guard — same rationale as query_injection_stat
            # (keep the per-round aggregation on by_stat/filter, not by_round).
            if start_round_number is not None:
                query += " AND +round_number >= ?"
                params.append(start_round_number)

            if end_round_number is not None:
                query += " AND +round_number <= ?"
                params.append(end_round_number)

            if injection_stage:
                query = self._add_str_filter(query, params, "injection_stage", injection_stage)

            if tag:
                query = self._add_str_filter(query, params, "tag", tag)

            if start_time is not None:
                query += " AND timestamp >= ?"
                params.append(start_time)

            if end_time is not None:
                query += " AND timestamp <= ?"
                params.append(end_time)

            if not include_superseded:
                query += " AND superseded = 0"

            # `+round_number` here too: without it, a call with no timestamp bounds lets the
            # planner pick by_round(tag=?) purely for its free GROUP BY ordering — the
            # whole-partition row-fetch plan the term guards above exist to prevent. The
            # span-tightened caller shape is safe either way; this covers every shape.
            query += " GROUP BY +round_number ORDER BY +round_number"

            cursor.execute(query, params)

            # Create a list of column names using query result's metadata
            result_columns = [desc[0] for desc in cursor.description]
            # Pair column names with values and return to user as a dict
            return [dict(zip(result_columns, row, strict=False)) for row in cursor.fetchall()]

    # NOTE: how to additionally filter by metadata (e.g. machine_name)?
    # NOTE: should we also let user filter by value (e.g. >= or <= some value)?
    def query_training_stat(
        self,
        model_name: str | list[str] | None = None,
        stat_name: str | list[str] | None = None,
        start_round_number: int | None = None,
        end_round_number: int | None = None,
        start_epoch_number: int | None = None,
        end_epoch_number: int | None = None,
        tag: str | list[str] | None = None,
        start_time: float | None = None,
        end_time: float | None = None,
        columns: list[str] | None = None,
        include_superseded: bool = False,
        only_finite: bool = True,
    ) -> list[dict[str, Any]]:
        """
        Query rows from training_stats as a list of dicts.

        model_name, stat_name, and tag accept either a single value (= filter) or a list
        (IN filter). start_*/end_* pairs bound the corresponding integer column (inclusive).
        include_superseded (default False) controls whether rows flagged stale by
        mark_superseded() are returned. only_finite (default True) drops rows whose stat value
        was non-finite at write time (stored as 0.0 with is_finite=0, #289) — pass False to
        inspect them. columns is validated against _TRAINING_STATS_COLUMNS.
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()

            select = self._build_select("training_stats", columns, self._TRAINING_STATS_COLUMNS)
            # WHERE 1=1 is a way of building parametrized queries
            # Since 1=1 is always true, it does nothing functionally
            # But it allows us to safely add more conditions by appending AND clauses
            # While not breaking the query if none are added
            query = f"{select} WHERE 1=1"
            params = []

            # Build the query dynamically based on user-specified conditions
            if model_name:
                query = self._add_str_filter(query, params, "model_name", model_name)

            if stat_name:
                query = self._add_str_filter(query, params, "stat_name", stat_name)

            if start_round_number is not None:
                query += " AND round_number >= ?"
                params.append(start_round_number)

            if end_round_number is not None:
                query += " AND round_number <= ?"
                params.append(end_round_number)

            if start_epoch_number is not None:
                query += " AND epoch_number >= ?"
                params.append(start_epoch_number)

            if end_epoch_number is not None:
                query += " AND epoch_number <= ?"
                params.append(end_epoch_number)

            if not include_superseded:
                query += " AND superseded = 0"

            if only_finite:
                query += " AND is_finite = 1"

            if tag:
                query = self._add_str_filter(query, params, "tag", tag)

            if start_time is not None:
                query += " AND timestamp >= ?"
                params.append(start_time)

            if end_time is not None:
                query += " AND timestamp <= ?"
                params.append(end_time)

            # NOTE: removing ORDER BY to reduce indexing costs
            # Intentionally hard-coded. Update if schema changes
            # query += " ORDER BY tag, model_name, round_number, epoch_number, stat_name"

            cursor.execute(query, params)

            # Create a list of column names using query result's metadata
            result_columns = [desc[0] for desc in cursor.description]
            # Pair column names with values and return to user as a dict
            return [dict(zip(result_columns, row, strict=False)) for row in cursor.fetchall()]

    # NOTE: how to additionally filter by metadata (e.g. machine_name)?
    def query_latent_snapshots(
        self,
        model_name: str | list[str] | None = None,
        round_number: int | None = None,
        epoch_number: int | None = None,
        step_number: int | None = None,
        signal_type: str | list[str] | None = None,
        tag: str | list[str] | None = None,
        start_time: float | None = None,
        end_time: float | None = None,
        columns: list[str] | None = None,
        include_superseded: bool = False,
    ) -> list[dict[str, Any]]:
        """
        Query rows from latent_snapshots as a list of dicts.

        model_name, signal_type, and tag accept either a single value (= filter) or a list
        (IN filter). round_number/epoch_number/step_number are exact-match filters (no range
        variant). The returned latent_vector field is a JSON string — callers parse it with
        json.loads. include_superseded (default False) controls whether rows flagged stale by
        mark_superseded() are returned. columns is validated against _LATENT_SNAPSHOTS_COLUMNS.
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()

            select = self._build_select("latent_snapshots", columns, self._LATENT_SNAPSHOTS_COLUMNS)
            # WHERE 1=1 is a way of building parametrized queries
            # Since 1=1 is always true, it does nothing functionally
            # But it allows us to safely add more conditions by appending AND clauses
            # While not breaking the query if none are added
            query = f"{select} WHERE 1=1"
            params = []

            # Build the query dynamically based on user-specified conditions
            if model_name:
                query = self._add_str_filter(query, params, "model_name", model_name)

            if round_number is not None:
                query += " AND round_number = ?"
                params.append(round_number)

            if epoch_number is not None:
                query += " AND epoch_number = ?"
                params.append(epoch_number)

            if step_number is not None:
                query += " AND step_number = ?"
                params.append(step_number)

            if signal_type:
                query = self._add_str_filter(query, params, "signal_type", signal_type)

            if tag:
                query = self._add_str_filter(query, params, "tag", tag)

            if start_time is not None:
                query += " AND timestamp >= ?"
                params.append(start_time)

            if end_time is not None:
                query += " AND timestamp <= ?"
                params.append(end_time)

            if not include_superseded:
                query += " AND superseded = 0"

            # NOTE: hard-coded ORDER BY? add template index to init_db

            cursor.execute(query, params)

            # Create a list of column names using query result's metadata
            result_columns = [desc[0] for desc in cursor.description]
            # Pair column names with values and return to user as a dict
            return [dict(zip(result_columns, row, strict=False)) for row in cursor.fetchall()]

    def query_latent_snapshot_keys(
        self,
        tag: str | list[str] | None = None,
        start_time: float | None = None,
        end_time: float | None = None,
        include_superseded: bool = False,
    ) -> list[dict[str, Any]]:
        """
        Distinct snapshot keys (model_name, round_number, epoch_number, step_number, snr_base,
        snr_range) sorted by training progression. Avoids the cost of loading every row through
        query_latent_snapshots() when the caller only needs the set of available keys.
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()

            query = """
                SELECT DISTINCT model_name, round_number, epoch_number, step_number, snr_base, snr_range
                FROM latent_snapshots
                WHERE 1=1
            """
            params: list = []

            # Build the query dynamically based on user-specified conditions
            if tag:
                query = self._add_str_filter(query, params, "tag", tag)

            if start_time is not None:
                query += " AND timestamp >= ?"
                params.append(start_time)

            if end_time is not None:
                query += " AND timestamp <= ?"
                params.append(end_time)

            if not include_superseded:
                query += " AND superseded = 0"

            # The bare `superseded = 0` above proves idx_latent_snapshots_keys' partial
            # predicate (v9), whose column order after the tag equality matches this
            # DISTINCT projection and ORDER BY prefix exactly — so the default-path query
            # is a covering index-only scan (timestamp bounds evaluate in-index on the
            # trailing column), never touching the latent_vector row payloads. An
            # include_superseded=True audit call can't use the partial index and falls
            # back to a tag-bounded scan of idx_latent_snapshots_by_key — accepted.
            query += " ORDER BY model_name, round_number, epoch_number, step_number"

            cursor.execute(query, params)

            # Create a list of column names using query result's metadata
            result_columns = [desc[0] for desc in cursor.description]
            # Pair column names with values and return to user as a dict
            return [dict(zip(result_columns, row, strict=False)) for row in cursor.fetchall()]

    # NOTE: how to additionally filter by metadata (e.g. machine_name)?
    def query_inference_result(
        self,
        npy_path: str | list[str] | None = None,
        start_snippet_index: int | None = None,
        end_snippet_index: int | None = None,
        prediction: int | None = None,
        min_confidence: float | None = None,
        max_confidence: float | None = None,
        target: str | list[str] | None = None,
        session: str | list[str] | None = None,
        cadence_id: str | int | None = None,
        band: str | list[str] | None = None,
        min_frequency_mhz: float | None = None,
        max_frequency_mhz: float | None = None,
        start_timestamp_observed: float | None = None,
        end_timestamp_observed: float | None = None,
        h5_path: str | list[str] | None = None,
        tag: str | list[str] | None = None,
        start_time: float | None = None,
        end_time: float | None = None,
        columns: list[str] | None = None,
        include_superseded: bool = False,
    ) -> list[dict[str, Any]]:
        """
        Query rows from inference_results as a list of dicts.

        String filters (npy_path, target, session, band, h5_path, tag) accept either a single
        value (= filter) or a list (IN filter). prediction is exact-match (0=RFI, 1=candidate).
        cadence_id matches catalogue text after stripping whitespace, with canonical integers
        also matching the integer ID on rows whose catalogue text is NULL.
        A blank cadence_id raises ValueError. None omits the filter.
        cadence_id accepts strings, non-boolean integers, and None. Other types raise TypeError.
        start_*/end_*/min_*/max_* pairs bound the corresponding numeric column (inclusive).
        timestamp_observed is the original observation time (distinct from the write-time
        timestamp). include_superseded (default False) controls whether rows flagged stale by
        mark_superseded() are returned. columns is validated against _INFERENCE_RESULTS_COLUMNS.
        """
        catalog_id = _normalize_cadence_id(cadence_id)
        if cadence_id is not None and catalog_id is None:
            raise ValueError("cadence_id filter is blank")
        with self._get_connection() as conn:
            cursor = conn.cursor()

            select = self._build_select(
                "inference_results", columns, self._INFERENCE_RESULTS_COLUMNS
            )
            # WHERE 1=1 is a way of building parametrized queries
            # Since 1=1 is always true, it does nothing functionally
            # But it allows us to safely add more conditions by appending AND clauses
            # While not breaking the query if none are added
            query = f"{select} WHERE 1=1"
            params = []

            # Build the query dynamically based on user-specified conditions
            if npy_path:
                query = self._add_str_filter(query, params, "npy_path", npy_path)

            if start_snippet_index is not None:
                query += " AND snippet_index >= ?"
                params.append(start_snippet_index)

            if end_snippet_index is not None:
                query += " AND snippet_index <= ?"
                params.append(end_snippet_index)

            if prediction is not None:
                query += " AND prediction = ?"
                params.append(prediction)

            if min_confidence is not None:
                query += " AND confidence >= ?"
                params.append(min_confidence)

            if max_confidence is not None:
                query += " AND confidence <= ?"
                params.append(max_confidence)

            if target:
                query = self._add_str_filter(query, params, "target", target)

            if session:
                query = self._add_str_filter(query, params, "session", session)

            if catalog_id is not None:
                integer_id = _canonical_integer_cadence_id(catalog_id, allow_negative=True)
                query += (
                    " AND (catalog_cadence_id = ?"
                    " OR (catalog_cadence_id IS NULL AND cadence_id = ?))"
                )
                params.extend((catalog_id, integer_id))

            if band:
                query = self._add_str_filter(query, params, "band", band)

            if min_frequency_mhz is not None:
                query += " AND frequency_mhz >= ?"
                params.append(min_frequency_mhz)

            if max_frequency_mhz is not None:
                query += " AND frequency_mhz <= ?"
                params.append(max_frequency_mhz)

            if start_timestamp_observed is not None:
                query += " AND timestamp_observed >= ?"
                params.append(start_timestamp_observed)

            if end_timestamp_observed is not None:
                query += " AND timestamp_observed <= ?"
                params.append(end_timestamp_observed)

            if h5_path:
                query = self._add_str_filter(query, params, "h5_path", h5_path)

            if tag:
                query = self._add_str_filter(query, params, "tag", tag)

            if start_time is not None:
                query += " AND timestamp >= ?"
                params.append(start_time)

            if end_time is not None:
                query += " AND timestamp <= ?"
                params.append(end_time)

            if not include_superseded:
                query += " AND superseded = 0"

            # NOTE: hard-coded ORDER BY? add template index to init_db

            cursor.execute(query, params)

            # Create a list of column names using query result's metadata
            result_columns = [desc[0] for desc in cursor.description]
            # Pair column names with values and return to user as a dict
            return [dict(zip(result_columns, row, strict=False)) for row in cursor.fetchall()]

    def query_inference_cadences(
        self,
        npy_path: str | list[str] | None = None,
        status: str | list[str] | None = None,
        csv_path: str | list[str] | None = None,
        tag: str | list[str] | None = None,
        start_time: float | None = None,
        end_time: float | None = None,
        columns: list[str] | None = None,
        include_superseded: bool = False,
    ) -> list[dict[str, Any]]:
        """
        Query rows from the inference_cadences run manifest as a list of dicts.

        String filters (npy_path, status, csv_path, tag) accept either a single value
        (= filter) or a list (IN filter). Status values include 'preprocessed', 'inferred',
        'failed', and preprocessing's 'skipped_<reason>'. The returned cadence_key and
        confidence_summary fields are JSON strings —
        callers parse them with json.loads. include_superseded (default False) controls
        whether rows flagged stale by mark_superseded() are returned — the resume flow relies
        on the default so a cadence whose 'inferred' row was superseded is re-attempted.
        columns is validated against _INFERENCE_CADENCES_COLUMNS.
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()

            select = self._build_select(
                "inference_cadences", columns, self._INFERENCE_CADENCES_COLUMNS
            )
            # WHERE 1=1 is a way of building parametrized queries
            # Since 1=1 is always true, it does nothing functionally
            # But it allows us to safely add more conditions by appending AND clauses
            # While not breaking the query if none are added
            query = f"{select} WHERE 1=1"
            params: list = []

            # Build the query dynamically based on user-specified conditions
            if npy_path:
                query = self._add_str_filter(query, params, "npy_path", npy_path)

            if status:
                query = self._add_str_filter(query, params, "status", status)

            if csv_path:
                query = self._add_str_filter(query, params, "csv_path", csv_path)

            if tag:
                query = self._add_str_filter(query, params, "tag", tag)

            if start_time is not None:
                query += " AND timestamp >= ?"
                params.append(start_time)

            if end_time is not None:
                query += " AND timestamp <= ?"
                params.append(end_time)

            if not include_superseded:
                query += " AND superseded = 0"

            cursor.execute(query, params)

            # Create a list of column names using query result's metadata
            result_columns = [desc[0] for desc in cursor.description]
            # Pair column names with values and return to user as a dict
            return [dict(zip(result_columns, row, strict=False)) for row in cursor.fetchall()]

    def query_pipeline_stages(
        self,
        stage: str | list[str] | None = None,
        tag: str | list[str] | None = None,
        start_time: float | None = None,
        end_time: float | None = None,
        columns: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Query rows from pipeline_stages as a list of dicts, ordered by start_time.

        stage and tag accept either a single value (= filter) or a list (IN filter).
        start_time/end_time bound the row's start_time column (unix time, inclusive on both
        ends) — a span that started inside the window but ended after end_time is still
        returned. The returned metadata field is a JSON string or None — callers parse it
        with json.loads. columns is validated against _PIPELINE_STAGES_COLUMNS.
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()

            select = self._build_select("pipeline_stages", columns, self._PIPELINE_STAGES_COLUMNS)
            # WHERE 1=1 is a way of building parametrized queries
            # Since 1=1 is always true, it does nothing functionally
            # But it allows us to safely add more conditions by appending AND clauses
            # While not breaking the query if none are added
            query = f"{select} WHERE 1=1"
            params: list = []

            # Build the query dynamically based on user-specified conditions
            if stage:
                query = self._add_str_filter(query, params, "stage", stage)

            if tag:
                query = self._add_str_filter(query, params, "tag", tag)

            if start_time is not None:
                query += " AND start_time >= ?"
                params.append(start_time)

            if end_time is not None:
                query += " AND start_time <= ?"
                params.append(end_time)

            # Chronological order is what every consumer (report tree, timeline plot,
            # monitor overlay) wants; the table stays small (one row per stage span), so
            # the filesort on top of idx_pipeline_stages_filter is cheap
            query += " ORDER BY start_time"

            cursor.execute(query, params)

            # Create a list of column names using query result's metadata
            result_columns = [desc[0] for desc in cursor.description]
            # Pair column names with values and return to user as a dict
            return [dict(zip(result_columns, row, strict=False)) for row in cursor.fetchall()]

    # NOTE: this call gets expensive as db grows. create a separate schema to track num_rows_added per pipeline run. then count & update as part of db cleanup routine? or use SQLite's dbstat virtual table or periodic ANALYZE?
    def get_db_stats(self) -> dict[str, Any]:
        """Get summary statistics for the database.

        On-demand diagnostics only — deliberately NOT called at init: the per-table
        COUNT(*) scans cost ~13 min on a cold-cache catalog-scale DB (#301)."""
        with self._get_connection() as conn:
            cursor = conn.cursor()

            stats = {}

            # Row counts
            cursor.execute("SELECT COUNT(*) FROM system_resources")
            stats["system_resources_row_count"] = cursor.fetchone()[0]

            cursor.execute("SELECT COUNT(*) FROM injection_stats")
            stats["injection_stats_row_count"] = cursor.fetchone()[0]

            cursor.execute("SELECT COUNT(*) FROM training_stats")
            stats["training_stats_row_count"] = cursor.fetchone()[0]

            cursor.execute("SELECT COUNT(*) FROM latent_snapshots")
            stats["latent_snapshots_row_count"] = cursor.fetchone()[0]

            cursor.execute("SELECT COUNT(*) FROM inference_results")
            stats["inference_results_row_count"] = cursor.fetchone()[0]

            cursor.execute("SELECT COUNT(*) FROM inference_cadences")
            stats["inference_cadences_row_count"] = cursor.fetchone()[0]

            cursor.execute("SELECT COUNT(*) FROM pipeline_stages")
            stats["pipeline_stages_row_count"] = cursor.fetchone()[0]

            # Time range
            # Use system_resources as proxy
            cursor.execute("""
                SELECT MIN(timestamp), MAX(timestamp)
                FROM system_resources
            """)
            min_time, max_time = cursor.fetchone()
            stats["min_timestamp"] = min_time
            stats["max_timestamp"] = max_time

            # Database size
            cursor.execute(
                "SELECT page_count * page_size as size FROM pragma_page_count(), pragma_page_size()"
            )
            stats["db_size_bytes"] = cursor.fetchone()[0]
            stats["db_size_mb"] = stats["db_size_bytes"] / (1024 * 1024)

            return stats


def init_db() -> Database:
    """
    Initialize global database instance (call once at startup)
    """
    db = Database()
    db.start()

    register_db(db)

    return db


def get_db() -> Database | None:
    """Get the global database instance"""
    db = Database._instance

    if db is None:
        logger.warning("No database instance initialized")

    return db


# TODO: complete this function
# NOTE: where should source of truth be? (bla0, blpc2, blpc3, other)
def merge_db() -> None:
    """Merge (join & dedup) two different aetherscan.db files into a single source-of-truth"""
    pass


def shutdown_db() -> None:
    """Shutdown the global database instance (call on exit)"""
    db = Database._instance

    if db is None:
        logger.warning("No database instance initialized")
        return

    db.stop()
    Database._reset()
