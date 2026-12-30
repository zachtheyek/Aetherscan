# BUG: sometimes entire sections (e.g. data generation for round X) just don't show up in the resource utilization plot. not sure if data isn't being written to the db properly (haven't verified)?
# TODO: add a threshold to config where if RAM usage > threshold, immediately exit & initiate cleanup. set threshold in monitor config
"""
Resource monitor for Aetherscan Pipeline
Runs as background thread & records system metrics (CPU, RAM, GPU) to database writer queue
Saves resource utilization plot on exit
"""

from __future__ import annotations

import contextlib
import gc
import io
import logging
import math
import os
import subprocess
import threading
import time
from dataclasses import dataclass
from numbers import Real

import numpy as np
import psutil
import tensorflow as tf
from matplotlib import colormaps
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch

from aetherscan.config import get_config
from aetherscan.logger import get_logger

logger = logging.getLogger(__name__)


@dataclass
class _ResourcePlot:
    tag: str
    png: bytes
    annotation_message: tuple[int, str] | None = None


# Only pipeline_stages spans this shallow (dot-separated components) are overlaid on the
# resource plot — deep spans (per-ON-file energy detection, encode/rf sub-stages, ...) stay
# report-tool-only so the panels don't drown in divider lines
_ANNOTATION_MAX_DEPTH = 2

# Color shared by the stage boundary lines and their text labels (matplotlib named color)
_ANNOTATION_COLOR = "dimgray"

# GPU display names shown in the resource-plot legend ONLY (never the DB resource_name or
# self.gpu_names): a raw name containing one of these substrings collapses to the short alias,
# preserving the ":<idx>" suffix. _sanitize_gpu_display_name returns on the FIRST substring
# match in dict (insertion) order, so if a future key is a substring of another, list the more
# specific (longer) one first. The current two keys don't overlap, so order isn't load-bearing
# yet. Anything outside the whitelist falls back to length-based truncation.
_GPU_DISPLAY_NAME_WHITELIST = {
    "NVIDIA RTX PRO 6000 Blackwell": "PRO 6000",
    "NVIDIA RTX A4000": "A4000",
}

# GPU display names past this length fall back to <cutoff-1> chars + "..." (whitelist misses)
_GPU_NAME_MAX_LEN = 20

# Cap the GPU legend at this many rows per metric group before spilling into another column,
# biasing the busy GPU legend toward fewer columns / more rows so it clears the centered title
_GPU_LEGEND_MAX_ROWS = 6

# Headroom-band layout for the per-panel legends moved outside/above each panel (issue #214):
# each legend's lower edge is pinned at _LEGEND_Y (axes fraction, just above the top spine) so
# it grows upward into the band, and the subplot title is lifted enough to sit above it. The
# title pad must exceed its panel's legend height so the legend's upper edge stays no higher
# than the title: a small pad clears the single-row CPU/RAM legends, a taller one clears the
# multi-row GPU legend (up to _GPU_LEGEND_MAX_ROWS rows).
_TITLE_PAD = 26
_GPU_TITLE_PAD = 80
_LEGEND_Y = 1.005


def select_annotation_spans(rows: list[dict], max_depth: int = _ANNOTATION_MAX_DEPTH) -> list[dict]:
    """
    Filter pipeline_stages rows down to the ones the resource plot overlays: spans whose
    dot-name has at most max_depth components (e.g. "train.round_03" but not
    "train.round_03.epochs"), sorted by start_time. Pure helper, unit-testable without a
    monitor instance.
    """
    spans = [row for row in rows if len(str(row["stage"]).split(".")) <= max_depth]
    spans.sort(key=lambda row: row["start_time"])
    return spans


def _sanitize_gpu_display_name(name: str) -> str:
    """
    Map a raw GPU name to the short label shown in the resource-plot legend ONLY (never the DB
    resource_name or self.gpu_names). Whitelisted product strings (_GPU_DISPLAY_NAME_WHITELIST)
    collapse to a short alias; anything else falls back to the previous length-based truncation
    (name parts longer than _GPU_NAME_MAX_LEN chars become _GPU_NAME_MAX_LEN-1 chars + "...").
    The ":<idx>" suffix appended by _detect_gpus() is preserved in both cases. Pure helper,
    unit-testable.

    e.g. "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition:2" -> "PRO 6000:2",
    "NVIDIA RTX A4000:0" -> "A4000:0", "GPU:1" -> "GPU:1" (short, unchanged).
    """
    name_part, sep, idx_part = name.rpartition(":")
    if not sep:
        name_part = name

    for needle, alias in _GPU_DISPLAY_NAME_WHITELIST.items():
        if needle in name_part:
            return f"{alias}:{idx_part}" if sep else alias

    # Fallback: hard cutoff, truncating to _GPU_NAME_MAX_LEN-1 chars + "..." keeping the
    # ":<idx>" suffix when present (fires with or without a colon).
    if len(name_part) > _GPU_NAME_MAX_LEN:
        truncated = f"{name_part[: _GPU_NAME_MAX_LEN - 1]}..."
        return f"{truncated}:{idx_part}" if sep else truncated
    return name


def _grouped_legend_entries(
    handles1: list,
    labels1: list,
    handles2: list,
    labels2: list,
    *,
    max_rows: int,
) -> tuple[list, list, int]:
    """
    Arrange two metric groups (GPU usage + GPU memory) into a column-major legend grid that
    keeps each group in its own column block and caps the row count at `max_rows`, adding a
    column block to a group only once it exceeds `max_rows` entries. Matplotlib fills legends
    column-major, so each group is padded with invisible handles up to a whole number of
    columns — usage entries then occupy their own column(s) and memory entries always start a
    fresh column (e.g. 5 GPUs at max_rows>=5 -> columns of 5 | 5). Returns (handles, labels,
    ncol). Pure helper.
    """
    n = max(len(handles1), len(handles2))
    cols_per_group = math.ceil(n / max_rows) if n else 1
    nrows = math.ceil(n / cols_per_group) if n else 0
    slots = nrows * cols_per_group

    handles = list(handles1) + [Line2D([], [], alpha=0)] * (slots - len(handles1))
    labels = list(labels1) + [""] * (slots - len(labels1))
    handles += list(handles2) + [Line2D([], [], alpha=0)] * (slots - len(handles2))
    labels += list(labels2) + [""] * (slots - len(labels2))

    return handles, labels, 2 * cols_per_group


def _legend_above_panel(
    ax, handles: list, labels: list, *, ncol: int, fontsize: int, y_anchor: float = _LEGEND_Y
) -> None:
    """
    Place `ax`'s legend outside the panel, in the headroom band between the panel and its title:
    the legend's lower-centre is pinned to (0.5, `y_anchor` in axes fraction) so it is centred
    horizontally under the (also-centred) title and grows upward into the reserved band. The
    title pad must exceed the legend height so the two stay vertically stacked without overlap.
    No-op when there are no labelled artists.
    """
    if not handles:
        return
    ax.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, y_anchor),
        ncol=ncol,
        fontsize=fontsize,
        frameon=True,
        borderaxespad=0.0,
    )


def _draw_stage_boundaries(
    axes: list, spans: list[dict], start_time: float, current_time: float
) -> None:
    """
    Draw the pipeline-stage overlay: ONE dashed, semi-transparent `dimgray` vertical line at
    each span's right edge (its end time, in minutes since `start_time`), spanning
    continuously from the top of `axes[0]` to the bottom of `axes[-1]` — crossing the
    inter-panel gaps instead of rendering as three clipped per-panel segments (#280) — and
    label each stage once, anchored just left of its line and rotated 30 deg from horizontal,
    sitting just BELOW the x-axis of `axes[0]` (in the inter-panel band, not inside the
    plot). Pure drawing helper (no DB or instance state) so it's exercisable with synthetic
    spans in tests and the render harness. `axes` must be non-empty; `axes[0]` is the top
    (CPU) panel whose x-axis the labels hang under.
    """
    label_ax = axes[0]
    figure = label_ax.get_figure()
    for span in spans:
        end_min = (min(span["end_time"], current_time) - start_time) / 60
        # ConnectionPatch with get_xaxis_transform() endpoints: x in data coords (the shared
        # x-axis makes one value valid for both panels), y in axes fraction — (end_min, 1.0)
        # is the top of the first panel, (end_min, 0.0) the bottom of the last, independent
        # of y-limits. Figure-level artists draw over panel contents, so the line is dashed
        # and lighter (alpha 0.4) than the old per-panel alpha 0.7 to keep titles, tick
        # labels, and the rotated stage annotations readable underneath it.
        boundary = ConnectionPatch(
            xyA=(end_min, 1.0),
            coordsA=axes[0].get_xaxis_transform(),
            xyB=(end_min, 0.0),
            coordsB=axes[-1].get_xaxis_transform(),
            color=_ANNOTATION_COLOR,
            linewidth=1.0,
            linestyle="--",
            alpha=0.4,
            zorder=2,
        )
        figure.add_artist(boundary)
        # Leaf name only ("round_03", not "train.round_03"), anchored just left of the line and
        # angled so long names stay legible without overrunning into the neighbouring stage
        label = str(span["stage"]).split(".")[-1]
        label_ax.annotate(
            label,
            # x in data coords (the line); y in axes fraction just BELOW the bottom spine
            # (negative) so the label sits under the top panel's x-axis, in the inter-panel
            # band, rather than inside the plot. y-fraction (not data) survives any y-limit change.
            xy=(end_min, -0.02),
            xycoords=label_ax.get_xaxis_transform(),
            xytext=(-3, 0),
            textcoords="offset points",
            rotation=30,
            rotation_mode="anchor",
            ha="right",
            va="top",
            fontsize=7,
            color=_ANNOTATION_COLOR,
            clip_on=False,  # label lives outside the axes (below the x-axis) — must not be clipped
            zorder=3,
        )


_RESIDENT_COUNTER_FIELDS = (b"RssAnon", b"RssFile", b"RssShmem")


def _read_resident_counters(pid: int) -> tuple[int, int, int] | None:
    """Read RssAnon, RssFile, and RssShmem from Linux proc status in bytes."""
    counters = {}
    try:
        with open(f"/proc/{pid}/status", "rb") as status:
            for line in status:
                field, _, value = line.partition(b":")
                if field in _RESIDENT_COUNTER_FIELDS:
                    amount, unit = value.split()
                    if unit != b"kB":
                        return None
                    counters[field] = int(amount) * 1024
                    if len(counters) == len(_RESIDENT_COUNTER_FIELDS):
                        return counters[b"RssAnon"], counters[b"RssFile"], counters[b"RssShmem"]
    except (OSError, ValueError):
        return None
    return None


def _read_system_anon_bytes() -> int | None:
    """Read the system-wide AnonPages counter from Linux meminfo in bytes."""
    try:
        with open("/proc/meminfo", "rb") as meminfo:
            for line in meminfo:
                field, _, value = line.partition(b":")
                if field == b"AnonPages":
                    amount, unit = value.split()
                    if unit != b"kB":
                        return None
                    return int(amount) * 1024
    except (OSError, ValueError):
        return None
    return None


def get_process_tree_stats(
    process: psutil.Process, proc_cache: dict[int, psutil.Process] | None = None
) -> dict[str, float]:
    """
    Sum CPU and RAM usage across `process` and its descendants (the multiprocessing pool
    workers it spawned), returning {cpu_percent, ram_percent, ram_bytes, ram_gb}.

    `proc_cache` maps PID -> psutil.Process and should persist across calls when CPU accuracy
    matters: cpu_percent(interval=0) measures against the baseline recorded by the previous
    call on the *same* Process object, so a freshly created object always reads 0.0 (issue
    #12's undercount). With a persistent cache, each PID is accurate from its second sample
    onward (a new PID contributes one 0.0 reading when first seen), and PIDs that leave the
    tree are evicted. Without a cache (None), every call reads 0.0 CPU per process — fine for
    RAM-only callers.

    cpu_percent is normalized against the system core count (0-100). ram_bytes sums RssAnon
    across the tree. This counts anonymous memory exactly for processes started by spawn.
    Forked workers also count anonymous pages they inherited and have yet to write, so the
    sum is capped at the machine's AnonPages when available. On a node used only by the run,
    that cap is approximately the tree's own anonymous memory (it also holds the node's
    services and the launching shell). A value below the largest single process's RssAnon
    cannot be the machine's (a virtualised /proc/meminfo) and is ignored.

    The largest RssFile and largest RssShmem are added separately. Each kind of shared memory
    is counted once by its largest user, a lower bound for that part. If a process's counters
    are unavailable, its RSS is added separately from the capped anonymous sum. On platforms
    without the counters this becomes a sum of RSS, which can count shared memory several
    times. Dead children that vanish mid-iteration are silently skipped.
    """
    if proc_cache is None:
        proc_cache = {}

    try:
        # Get all processes in tree (main + children)
        processes = [process]
        with contextlib.suppress(psutil.NoSuchProcess):
            processes.extend(process.children(recursive=True))

        # Aggregate CPU and RAM usage across all processes, measuring through the cached
        # Process object for any PID seen on a previous call — children() returns brand-new
        # objects every call, which would reset the cpu_percent baseline each interval
        total_cpu = 0.0
        total_anon_bytes = 0
        max_anon_bytes = 0
        fallback_rss_bytes = 0
        max_file_bytes = 0
        max_shmem_bytes = 0

        for proc in processes:
            cached = proc_cache.setdefault(proc.pid, proc)
            try:
                # CPU: Get percentage (can be >100% for multi-core usage)
                cpu = cached.cpu_percent(interval=0.0)  # Non-blocking
                total_cpu += cpu

                counters = _read_resident_counters(cached.pid)
                if counters is None:
                    fallback_rss_bytes += cached.memory_info().rss
                else:
                    anon_bytes, file_bytes, shmem_bytes = counters
                    total_anon_bytes += anon_bytes
                    max_anon_bytes = max(max_anon_bytes, anon_bytes)
                    max_file_bytes = max(max_file_bytes, file_bytes)
                    max_shmem_bytes = max(max_shmem_bytes, shmem_bytes)

            except psutil.NoSuchProcess:
                # Process died between children() and the stat calls — drop it immediately
                proc_cache.pop(proc.pid, None)
                continue
            except (psutil.AccessDenied, psutil.ZombieProcess):
                # Still exists (just unreadable/unreaped) — keep the cache entry; it gets
                # evicted below once the PID leaves the tree
                continue

        # Evict cached entries for PIDs no longer in the tree so dead pool workers don't
        # accumulate across a long run
        tree_pids = {proc.pid for proc in processes}
        for pid in set(proc_cache) - tree_pids:
            del proc_cache[pid]

        # Convert CPU to percentage of total system CPU
        num_cores = psutil.cpu_count() or 0
        cpu_percent = total_cpu / num_cores if num_cores > 0 else 0.0

        if total_anon_bytes:
            system_anon_bytes = _read_system_anon_bytes()
            if system_anon_bytes is not None and system_anon_bytes >= max_anon_bytes:
                total_anon_bytes = min(total_anon_bytes, system_anon_bytes)

        # Convert RAM to percentage of total system RAM
        total_ram_bytes = total_anon_bytes + max_file_bytes + max_shmem_bytes + fallback_rss_bytes
        total_system_ram = psutil.virtual_memory().total
        ram_percent = (total_ram_bytes / total_system_ram) * 100

        return {
            "cpu_percent": cpu_percent,
            "ram_percent": ram_percent,
            "ram_bytes": total_ram_bytes,
            "ram_gb": total_ram_bytes / 1e9,
        }

    except (psutil.NoSuchProcess, psutil.AccessDenied) as e:
        logger.warning(f"Error getting process tree stats for PID {process.pid}: {e}")
        return {
            "cpu_percent": 0.0,
            "ram_percent": 0.0,
            "ram_bytes": 0,
            "ram_gb": 0.0,
        }


class ResourceMonitor:
    """Background thread to monitor system resources"""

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
        """Initialize monitor"""
        # Note, __init__ is triggered every time the class's constructor is called,
        # even if __new__ returned the existing singleton instance
        # Hence, we use the _initialized flag to make sure __init__ only runs once
        if self._initialized:
            return

        self.config = get_config()
        if self.config is None:
            raise ValueError("get_config() returned None")

        self.tag = self.config.checkpoint.save_tag
        # A bad value here would not fail later, it would misbehave for the whole run: a NaN
        # interval makes the sampling loop log an error every second, a zero one makes it spin,
        # and a zero GPU timeout kills every nvidia-smi query before it answers. The upper
        # bound is the largest wait the threading module accepts: Event.wait and Thread.join
        # raise OverflowError above it.
        for kind, names in (
            ("timeout", ("stop_monitor_timeout", "final_plot_timeout", "get_gpu_timeout")),
            ("interval", ("monitor_interval", "monitor_retry_delay")),
        ):
            for name in names:
                value = getattr(self.config.monitor, name)
                if (
                    isinstance(value, bool)
                    or not isinstance(value, Real)
                    or not 0 < value <= threading.TIMEOUT_MAX
                ):
                    raise ValueError(
                        f"monitor.{name} must be a positive finite {kind}, got {value!r}"
                    )
        self.get_gpu_timeout = self.config.monitor.get_gpu_timeout
        self.stop_monitor_timeout = self.config.monitor.stop_monitor_timeout
        self.final_plot_timeout = self.config.monitor.final_plot_timeout
        self.monitor_interval = self.config.monitor.monitor_interval
        self.monitor_retry_delay = self.config.monitor.monitor_retry_delay

        self.monitor_thread = None
        self.stop_event = threading.Event()  # Thread-safe flag for stopping
        self._sampling_lock = threading.Lock()

        # Get main process ID
        self.process = psutil.Process(os.getpid())

        # PID -> psutil.Process cache reused across monitoring intervals so per-child
        # cpu_percent(interval=0) has a baseline from the previous sample (issue #12)
        self._proc_cache: dict[int, psutil.Process] = {}

        # Detect GPUs
        self._detect_gpus()

        # Get database instance
        # Late import to avoid circular dependency (db imports from manager)
        from aetherscan.db import get_db  # noqa: PLC0415

        self.db = get_db()
        if self.db is None:
            raise RuntimeError(
                "Database not initialized - resource monitoring data won't be persisted"
            )

        self._initialized = True
        logger.info("Resource monitor initialized")
        logger.info(f"Main process PID: {self.process.pid}")
        logger.info(f"CPU cores: {psutil.cpu_count() or 0}")
        logger.info(f"Total memory: {psutil.virtual_memory().total / (1024**3):.2f} GB")
        logger.info(f"GPUs detected: {self.num_gpus}")
        if self.num_gpus > 0:
            for name in self.gpu_names:
                logger.info(f"  {name}")
        logger.info(f"Monitor interval: {self.monitor_interval} seconds")

    @classmethod
    def _reset(cls):
        """
        Teardown hook for thread-safe singleton
        Resets the monitor instance to None

        WARNING: Only use for testing or cleanup after shutdown.
        Calling this while the monitor is active will cause issues.
        Should only be called after stop() has completed.
        """
        # Acquire lock to prevent race conditions
        with cls._lock:
            # Discard the singleton instance by removing the global reference
            # Guarantees the next constructor call will produce a fresh instance
            # Note, resources held by the old instance will remain alive unless explicitly closed beforehand
            cls._instance = None
            logger.info("Monitor singleton instance reset")

    def _detect_gpus(self):
        """Detect available GPUs"""
        try:
            gpus = tf.config.list_physical_devices("GPU")
            self.num_gpus = len(gpus)

            # Try to get GPU names using nvidia-smi if available
            if self.num_gpus > 0:
                try:
                    result = subprocess.run(
                        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                        check=False,
                        capture_output=True,
                        text=True,
                        timeout=self.get_gpu_timeout,
                    )
                    if result.returncode == 0:
                        self.gpu_names = [
                            f"{name.strip()}:{i}"
                            for i, name in enumerate(result.stdout.strip().split("\n"))
                        ]
                    else:
                        self.gpu_names = [f"GPU:{i}" for i in range(self.num_gpus)]
                except Exception:
                    self.gpu_names = [f"GPU:{i}" for i in range(self.num_gpus)]
            else:
                self.gpu_names = []

        except Exception:
            self.num_gpus = 0
            self.gpu_names = []

    def _get_process_tree_stats(self):
        """Convenience wrapper returning (cpu_percent_total, ram_percent) from
        get_process_tree_stats() against the monitor's own root process, threading the
        persistent Process cache through so per-child CPU readings are accurate."""
        stats = get_process_tree_stats(self.process, self._proc_cache)
        return stats["cpu_percent"], stats["ram_percent"]

    def _get_gpu_stats(self):
        """Get GPU usage and memory statistics"""
        gpu_utils = []
        gpu_mems = []

        if self.num_gpus > 0 and not self.stop_event.is_set():
            try:
                # Get GPU utilization
                with subprocess.Popen(
                    [
                        "nvidia-smi",
                        "--query-gpu=utilization.gpu,memory.used,memory.total",
                        "--format=csv,noheader,nounits",
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                ) as query:
                    deadline = time.monotonic() + self.get_gpu_timeout
                    try:
                        while not self.stop_event.is_set():
                            remaining = deadline - time.monotonic()
                            if remaining <= 0:
                                return [0.0] * self.num_gpus, [0.0] * self.num_gpus
                            try:
                                stdout, _ = query.communicate(timeout=min(remaining, 0.1))
                                break
                            except subprocess.TimeoutExpired:
                                continue
                        else:
                            return [], []
                    finally:
                        if query.poll() is None:
                            query.kill()

                if query.returncode == 0:
                    for line in stdout.strip().split("\n"):
                        parts = line.split(",")
                        util = float(parts[0].strip())
                        mem_used = float(parts[1].strip())
                        mem_total = float(parts[2].strip())
                        mem_percent = (mem_used / mem_total) * 100 if mem_total > 0 else 0

                        gpu_utils.append(util)
                        gpu_mems.append(mem_percent)
                else:
                    gpu_utils = [0.0] * self.num_gpus
                    gpu_mems = [0.0] * self.num_gpus
            except Exception:
                gpu_utils = [0.0] * self.num_gpus
                gpu_mems = [0.0] * self.num_gpus

        return gpu_utils, gpu_mems

    def start(self):
        """Start monitoring in background thread"""
        if self.monitor_thread is not None and self.monitor_thread.is_alive():
            return

        self.stop_event.clear()
        self.start_time = time.time()
        self.monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.monitor_thread.start()
        logger.info("Resource monitoring thread started")

    def stop(self):
        """Stop sampling, then use one budget for the final plot and its upload."""
        sampler = self.monitor_thread
        if sampler is None or self.stop_event.is_set():
            return

        # Sampling and the final plot have separate budgets. At 300,000 rows the final plot
        # spent 1.4 s querying and 2.0 s rendering, and a busy writer made flush wait 9 s.
        with self._sampling_lock:
            self.stop_event.set()
        sampler.join(timeout=self.stop_monitor_timeout)
        sampling_stopped = not sampler.is_alive()
        if sampling_stopped:
            logger.info("Resource sampling stopped")
        else:
            logger.warning("Resource sampling did not stop before its timeout. Continuing to plot")

        abandoned = threading.Event()
        result = None
        failure = None

        def render():
            nonlocal result, failure
            db_logger = logging.getLogger(type(self.db).__module__)
            render_thread_id = threading.get_ident()

            def allow_other_threads(record):
                return record.thread != render_thread_id

            # The caller reports the result. Suppress query and flush diagnostics from
            # this worker while leaving the writer thread's own diagnostics enabled.
            db_logger.addFilter(allow_other_threads)
            try:
                result = self._save_plot(abandoned)
            except Exception as error:
                failure = error
            finally:
                db_logger.removeFilter(allow_other_threads)

        # The DB writer owns all flushing. The worker only reads and renders to memory, so a
        # timed-out worker cannot publish a plot, enqueue samples, or keep Python alive.
        plot = threading.Thread(target=render, daemon=True)
        deadline = time.monotonic() + min(self.final_plot_timeout, threading.TIMEOUT_MAX)

        def remaining_timeout():
            return max(0, min(deadline - time.monotonic(), threading.TIMEOUT_MAX))

        plot.start()
        plot.join(timeout=remaining_timeout())
        if plot.is_alive():
            abandoned.set()
            sampling_status = (
                "sampling stopped normally" if sampling_stopped else "sample writes are disabled"
            )
            logger.warning(f"Final resource plot abandoned after timeout; {sampling_status}")
            return

        try:
            if failure is not None:
                raise failure
            if result is None:
                logger.warning("No resource monitoring data to plot")
                return
            output_path = os.path.join(
                self.config.output_path, "plots", f"resource_utilization_{result.tag}.png"
            )
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            with open(output_path, "wb") as output:
                output.write(result.png)
            if result.annotation_message:
                logger.log(*result.annotation_message)
            logger.info(f"Resource utilization plot saved to: {output_path}")
        except Exception as error:
            message = " ".join(str(error).splitlines())
            logger.warning(f"Final resource plot failed: {type(error).__name__}: {message}")
            return

        logger_instance = get_logger()
        if logger_instance is None or logger_instance.slack_handler is None:
            return

        upload_failure = None
        title = f"Resource Utilization - {result.tag}"

        def upload():
            nonlocal upload_failure
            try:
                logger_instance.upload_image_to_slack(output_path, title=title)
            except Exception as error:
                upload_failure = error

        uploader = threading.Thread(target=upload, daemon=True)
        uploader.start()
        uploader.join(timeout=remaining_timeout())
        if uploader.is_alive():
            logger.warning("Slack upload was not waited for after timeout; cleanup continues")
            return
        if upload_failure is not None:
            message = " ".join(str(upload_failure).splitlines())
            logger.warning(
                f"Resource plot upload failed: {type(upload_failure).__name__}: {message}"
            )

    def _write_sample(self, **sample):
        with self._sampling_lock:
            if not self.stop_event.is_set():
                self.db.write_system_resource(**sample)

    def _monitor_loop(self):
        """Background monitoring loop with database writes"""

        # Keep looping until told to stop
        while not self.stop_event.is_set():
            try:
                current_time = time.time()

                if self.db is None:
                    raise RuntimeError("No database instance detected - cannot run monitoring loop")

                # Get system resources & queue db writes (non-blocking)
                self._write_sample(
                    resource_type="cpu",
                    resource_name="system_total",
                    value=psutil.cpu_percent(interval=0.1),
                    unit="percent",
                    tag=self.tag,
                    timestamp=current_time,
                )
                self._write_sample(
                    resource_type="ram",
                    resource_name="system_total",
                    value=psutil.virtual_memory().percent,
                    unit="percent",
                    tag=self.tag,
                    timestamp=current_time,
                )

                cpu_process, ram_process = self._get_process_tree_stats()
                self._write_sample(
                    resource_type="cpu",
                    resource_name="process_tree",
                    value=cpu_process,
                    unit="percent",
                    tag=self.tag,
                    timestamp=current_time,
                )
                self._write_sample(
                    resource_type="ram",
                    resource_name="process_tree",
                    value=ram_process,
                    unit="percent",
                    tag=self.tag,
                    timestamp=current_time,
                )

                gpu_utils, gpu_mems = self._get_gpu_stats()
                for gpu_idx, (gpu_util, gpu_mem) in enumerate(
                    zip(gpu_utils, gpu_mems, strict=False)
                ):
                    gpu_name = (
                        self.gpu_names[gpu_idx]
                        if gpu_idx < len(self.gpu_names)
                        else f"GPU:{gpu_idx}"
                    )
                    self._write_sample(
                        resource_type="gpu",
                        resource_name=f"{gpu_name}_utilization",
                        value=gpu_util,
                        unit="percent",
                        tag=self.tag,
                        timestamp=current_time,
                    )
                    self._write_sample(
                        resource_type="gpu",
                        resource_name=f"{gpu_name}_memory",
                        value=gpu_mem,
                        unit="percent",
                        tag=self.tag,
                        timestamp=current_time,
                    )

                # Sleep until next interval (interruptible for faster shutdown)
                self.stop_event.wait(self.monitor_interval)

            except Exception as e:
                logger.error(f"Error in resource monitoring loop: {e}")
                # Sleep until next interval (interruptible for faster shutdown)
                self.stop_event.wait(self.monitor_retry_delay)

    def _save_plot(self, abandoned: threading.Event) -> _ResourcePlot | None:
        """Render the resource plot to memory for the cleanup caller to publish."""
        if abandoned.is_set():
            return None
        current_time = time.time()

        # Query resource metrics from database
        if self.db is None:
            raise RuntimeError("No database instance detected - cannot generate resource plot")

        # Decimated per series (#301): a multi-week run holds tens of millions of rows;
        # the plot renders ~2k px wide, so >4k points/line is invisible and the full
        # materialization cost a multi-GB teardown RAM spike.
        all_resources = self.db.query_system_resource_decimated(
            tag=self.tag,
            start_time=self.start_time,
            end_time=current_time,
            max_points_per_series=4096,
        )

        if abandoned.is_set() or not all_resources:
            return None

        spans = []
        annotation_message = None
        flush_note = ""
        if self.config.monitor.annotate_stages:
            try:
                # This timeout bounds only the queue wait. The caller's join bounds the plot
                # wait. An abandoned worker can remain in a started flush until the writer
                # finishes, the database stops, or the database's hard timeout expires.
                flushed = self.db.flush(timeout=min(self.db.flush_timeout, self.final_plot_timeout))
                if abandoned.is_set():
                    return None
                if not flushed:
                    flush_note = (
                        ". The database flush did not complete, so the newest spans may be missing"
                    )
                spans = select_annotation_spans(
                    self.db.query_pipeline_stages(
                        tag=self.tag, start_time=self.start_time, end_time=current_time
                    )
                )
                if not spans:
                    annotation_message = (
                        logging.INFO,
                        f"No top-level pipeline stage spans to annotate{flush_note}",
                    )
            except Exception as error:
                message = " ".join(str(error).splitlines())
                annotation_message = (
                    logging.WARNING,
                    f"Failed to annotate pipeline stages on resource plot: {message}{flush_note}",
                )
        if abandoned.is_set():
            return None

        # TODO: potential memory optimization here with array pre-allocation? or instead of extracting dict -> ndarray|dict, just use dict directly? is the potential improvement worth the effort?
        # Organize resources by type and name
        timestamps_dict = {}
        values_dict = {}

        for resource in all_resources:
            key = f"{resource['resource_type']}_{resource['resource_name']}"
            if key not in timestamps_dict:
                timestamps_dict[key] = []
                values_dict[key] = []

            # Timestamps measured relative to start time, in minutes
            timestamps_dict[key].append((resource["timestamp"] - self.start_time) / 60)
            values_dict[key].append(resource["value"])

        del all_resources
        gc.collect()

        # Extract CPU data
        cpu_system_timestamps = np.array(timestamps_dict.get("cpu_system_total", []))
        cpu_system_data = np.array(values_dict.get("cpu_system_total", []))
        cpu_process_timestamps = np.array(timestamps_dict.get("cpu_process_tree", []))
        cpu_process_data = np.array(values_dict.get("cpu_process_tree", []))

        # Extract RAM data
        ram_system_timestamps = np.array(timestamps_dict.get("ram_system_total", []))
        ram_system_data = np.array(values_dict.get("ram_system_total", []))
        ram_process_timestamps = np.array(timestamps_dict.get("ram_process_tree", []))
        ram_process_data = np.array(values_dict.get("ram_process_tree", []))

        # Extract GPU data (organized by GPU)
        gpu_data = {}
        for key in timestamps_dict:
            if key.startswith("gpu_"):
                parts = key.split("_")
                # Format: gpu_<name>_<utilization|memory>
                if len(parts) >= 2:
                    metric_type = parts[-1]  # utilization or memory
                    gpu_name = "_".join(parts[1:-1])  # everything between gpu and metric_type

                    if gpu_name not in gpu_data:
                        gpu_data[gpu_name] = {}

                    timestamps = np.array(timestamps_dict.get(key, []))
                    values = np.array(values_dict.get(key, []))
                    gpu_data[gpu_name][metric_type] = (timestamps, values)

        del timestamps_dict, values_dict
        gc.collect()

        # Create figure with 3 subplots. Extra height over the classic 3-panel figure buys the
        # headroom band above each panel that now holds the external legend (issue #214).
        fig = Figure(figsize=(14, 15))
        FigureCanvasAgg(fig)
        axes = fig.subplots(3, 1, sharex=True)

        # Late import to avoid circular dependency (db imports from manager)
        from aetherscan.db import get_machine_name  # noqa: PLC0415
        from aetherscan.display_tag import display_tag  # noqa: PLC0415

        # self.tag stays the plain DB tag (its DB queries above); the display tag scopes the
        # figure title, filename, and Slack message to this host.
        display_tag_value = display_tag(self.tag, get_machine_name())

        fig.suptitle(
            f"Aetherscan Pipeline: Resource Utilization ({display_tag_value})",
            fontsize=16,
            fontweight="bold",
        )

        # CPU plot
        ax_cpu = axes[0]
        if len(cpu_process_data) > 0:
            ax_cpu.plot(
                cpu_process_timestamps,
                cpu_process_data,
                color="#1f77b4",
                linewidth=1.5,
                label="Aetherscan",
                alpha=0.8,
            )
            ax_cpu.fill_between(
                cpu_process_timestamps, cpu_process_data, alpha=0.3, color="#1f77b4"
            )

        if len(cpu_system_data) > 0:
            ax_cpu.plot(
                cpu_system_timestamps,
                cpu_system_data,
                color="#ff7f0e",
                linewidth=2.0,
                label="System Total",
                alpha=0.9,
            )

        ax_cpu.set_ylabel("CPU Usage (%)", fontsize=12, fontweight="bold")
        ax_cpu.set_ylim(0, 100)
        ax_cpu.grid(True, alpha=0.3)
        ax_cpu.set_title(
            f"CPU Pressure (n={psutil.cpu_count()} cores)", fontsize=12, pad=_TITLE_PAD
        )
        _legend_above_panel(ax_cpu, *ax_cpu.get_legend_handles_labels(), ncol=2, fontsize=10)

        # RAM plot
        ax_ram = axes[1]
        if len(ram_process_data) > 0:
            ax_ram.plot(
                ram_process_timestamps,
                ram_process_data,
                color="#2ca02c",
                linewidth=1.5,
                label="Aetherscan",
                alpha=0.8,
            )
            ax_ram.fill_between(
                ram_process_timestamps, ram_process_data, alpha=0.3, color="#2ca02c"
            )

        if len(ram_system_data) > 0:
            ax_ram.plot(
                ram_system_timestamps,
                ram_system_data,
                color="#d62728",
                linewidth=2.0,
                label="System Total",
                alpha=0.9,
            )

        ax_ram.set_ylabel("RAM Usage (%)", fontsize=12, fontweight="bold")
        ax_ram.set_ylim(0, 100)
        ax_ram.grid(True, alpha=0.3)
        ax_ram.set_title(
            f"Memory Pressure (total={psutil.virtual_memory().total / (1024**3):.2f} GB)",
            fontsize=12,
            pad=_TITLE_PAD,
        )
        _legend_above_panel(ax_ram, *ax_ram.get_legend_handles_labels(), ncol=2, fontsize=10)

        # GPU plot
        ax_gpu = axes[2]
        if gpu_data and self.num_gpus > 0:
            # Create second y-axis
            ax_gpu_mem = ax_gpu.twinx()

            colors = colormaps["tab10"](np.linspace(0, 1, len(gpu_data)))

            for gpu_idx, (gpu_name, metrics) in enumerate(gpu_data.items()):
                color = colors[gpu_idx]

                # Shorten the GPU name for the legend only (whitelist -> short alias, else the
                # length-based truncation), preserving the ":<idx>" suffix. The DB
                # resource_name and self.gpu_names are untouched.
                display_name = _sanitize_gpu_display_name(gpu_name)

                # Usage (solid line, y1)
                if "utilization" in metrics:
                    timestamps, values = metrics["utilization"]
                    ax_gpu.plot(
                        timestamps,
                        values,
                        label=f"{display_name} (Usage)",
                        color=color,
                        linewidth=1.5,
                        alpha=0.9,
                    )

                # Memory (dashed line, y2, dimmer)
                if "memory" in metrics:
                    timestamps, values = metrics["memory"]
                    ax_gpu_mem.plot(
                        timestamps,
                        values,
                        label=f"{display_name} (Memory)",
                        color=color,
                        linewidth=1.5,
                        alpha=0.6,
                        linestyle="--",
                    )

            ax_gpu.set_ylabel("GPU Usage (%)", fontsize=12, fontweight="bold")
            ax_gpu_mem.set_ylabel("GPU Memory (%)", fontsize=12, fontweight="bold")
            ax_gpu.set_ylim(0, 100)
            ax_gpu_mem.set_ylim(0, 100)

            # Combine both y-axes' legends, grouping usage and memory into their own column
            # blocks and biasing toward more rows / fewer columns so the busy legend stays
            # narrow enough to clear the centered title once moved above the panel.
            lines1, labels1 = ax_gpu.get_legend_handles_labels()
            lines2, labels2 = ax_gpu_mem.get_legend_handles_labels()
            handles, labels, ncol = _grouped_legend_entries(
                lines1, labels1, lines2, labels2, max_rows=_GPU_LEGEND_MAX_ROWS
            )
            _legend_above_panel(ax_gpu, handles, labels, ncol=ncol, fontsize=8)
        else:
            ax_gpu.text(
                0.5,
                0.5,
                "No GPUs detected",
                ha="center",
                va="center",
                transform=ax_gpu.transAxes,
                fontsize=14,
            )
            ax_gpu.set_ylabel("GPU Usage (%)", fontsize=12, fontweight="bold")

        ax_gpu.grid(True, alpha=0.3)
        ax_gpu.set_title(
            f"GPU Pressure (n={self.num_gpus} devices)", fontsize=12, pad=_GPU_TITLE_PAD
        )
        ax_gpu.set_xlabel("Time (minutes)", fontsize=12, fontweight="bold")

        # Overlay top-level pipeline stage boundaries as dimgray divider lines on all three
        # panels (labelled once on the CPU panel) so resource plateaus are attributable at a
        # glance ("this plateau = round 3 data gen"). Done after all panels exist so the lines
        # land on every shared-x axis. Fully exception-guarded: a broken overlay must never
        # cost the resource plot.
        if spans:
            artist_count = len(fig.artists)
            label_count = len(ax_cpu.texts)
            try:
                _draw_stage_boundaries(
                    [ax_cpu, ax_ram, ax_gpu], spans, self.start_time, current_time
                )
                annotation_message = (
                    logging.INFO,
                    f"Annotated {len(spans)} pipeline stage boundary line(s) across "
                    f"{len(axes)} panel(s){flush_note}",
                )
            except Exception as error:
                for artist in [*fig.artists[artist_count:], *ax_cpu.texts[label_count:]]:
                    artist.remove()
                message = " ".join(str(error).splitlines())
                annotation_message = (
                    logging.WARNING,
                    f"Failed to annotate pipeline stages on resource plot: {message}{flush_note}",
                )

        # Reserve the headroom band above each panel for the external legends and lifted titles
        # (per-axes bbox_to_anchor handles the right-alignment). `top` leaves room above the CPU
        # panel for its lifted title to clear the suptitle; `hspace` sizes the inter-panel band
        # that holds the (tallest) GPU legend. tight_layout is intentionally not used: it doesn't
        # account for the out-of-axes legends and warns on the twinx GPU panel;
        # savefig(bbox_inches="tight") still trims the final canvas.
        fig.subplots_adjust(left=0.07, right=0.91, top=0.91, bottom=0.05, hspace=0.5)

        if abandoned.is_set():
            return None
        with io.BytesIO() as output:
            fig.savefig(output, format="png", dpi=150, bbox_inches="tight")
            return _ResourcePlot(display_tag_value, output.getvalue(), annotation_message)


def init_monitor() -> ResourceMonitor:
    """
    Initialize global monitor instance (call once at startup)
    """
    monitor = ResourceMonitor()
    monitor.start()

    # Late import to avoid circular dependency (manager imports from monitor)
    from aetherscan.manager import register_monitor  # noqa: PLC0415

    register_monitor(monitor)

    return monitor


def get_monitor() -> ResourceMonitor | None:
    """Get the global monitor instance"""
    monitor = ResourceMonitor._instance

    if monitor is None:
        logger.warning("No monitor instance initialized")

    return monitor


def shutdown_monitor():
    """Shutdown the global monitor instance (call on exit)"""
    monitor = ResourceMonitor._instance

    if monitor is None:
        logger.warning("No monitor instance initialized")
        return

    monitor.stop()
    ResourceMonitor._reset()
