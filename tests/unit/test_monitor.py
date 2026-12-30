"""Unit tests for aetherscan.monitor.get_process_tree_stats(): the PID -> Process cache
that fixes issue #12's CPU undercount (a freshly created psutil.Process reads 0.0 on its
first cpu_percent(interval=0) call, and children() manufactures fresh objects every call).

Importing aetherscan.monitor pulls TensorFlow at collection (monitor.py imports tf for GPU
detection) — same as most unit modules. The tests themselves drive the pure function with
fake Process objects; no monitor instance, GPU, or cluster data involved.
"""

from __future__ import annotations

import builtins
import io
import logging
import os
import re
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import psutil
import pytest
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch

import aetherscan.monitor.monitor as monitor_module
from aetherscan.config import get_config
from aetherscan.monitor import get_process_tree_stats
from aetherscan.monitor.monitor import (
    ResourceMonitor,
    _draw_stage_boundaries,
    _grouped_legend_entries,
    _sanitize_gpu_display_name,
)


class PlotDatabase(SimpleNamespace):
    pass


@pytest.fixture
def start_monitor(monkeypatch):
    def start(*, plot_timeout=30.0, sample=None, flush=None, gpu=False, process_stats=None):
        config = get_config()
        config.checkpoint.save_tag = "monitor-test"
        monkeypatch.setattr(config.monitor, "final_plot_timeout", plot_timeout, raising=False)
        db = PlotDatabase(
            write_system_resource=sample or (lambda **kwargs: None),
            flush=flush or (lambda *args, **kwargs: True),
            flush_timeout=config.db.flush_timeout,
            query_pipeline_stages=lambda **kwargs: [],
            query_system_resource_decimated=lambda **kwargs: [
                {
                    "resource_type": "cpu",
                    "resource_name": "system_total",
                    "timestamp": ts,
                    "value": value,
                }
                for ts, value in ((kwargs["start_time"], 20), (kwargs["end_time"], 70))
            ],
        )
        monkeypatch.setattr("aetherscan.db.get_db", lambda: db)
        monkeypatch.setattr("aetherscan.db.get_machine_name", lambda: "test-host")
        monkeypatch.setattr(monitor_module, "get_logger", lambda: None)
        monkeypatch.setattr(
            ResourceMonitor,
            "_get_process_tree_stats",
            lambda self: process_stats() if process_stats else (0, 0),
        )

        def detect_gpu(monitor):
            monitor.gpu_names = ["GPU:0"] if gpu else []
            monitor.num_gpus = len(monitor.gpu_names)

        monkeypatch.setattr(ResourceMonitor, "_detect_gpus", detect_gpu)
        monitor = ResourceMonitor()
        monitor.start()
        return monitor

    return start


def test_sampling_stops_before_slow_final_plot(start_monitor, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger=monitor_module.__name__)
    sampled = threading.Event()
    monitor = start_monitor(sample=lambda **kwargs: sampled.set())
    assert sampled.wait(2)
    sampling_stopped = []

    def slow_plot(*args):
        sampling_stopped.append("Resource sampling stopped" in caplog.messages)
        time.sleep(0.2)
        return monitor_module._ResourcePlot("monitor-test", b"plot")

    monkeypatch.setattr(monitor, "_save_plot", slow_plot)
    started = time.monotonic()
    monitor.stop()
    assert time.monotonic() - started < 2
    assert sampling_stopped == [True]
    assert any("Resource utilization plot saved" in message for message in caplog.messages)
    assert "did not stop cleanly" not in caplog.text


@pytest.mark.parametrize("stall", ["flush", "stage_query"])
def test_final_plot_timeout_abandons_output(start_monitor, monkeypatch, tmp_path, caplog, stall):
    entered = threading.Event()
    release = threading.Event()
    workers = []

    def pause():
        workers.append(threading.current_thread())
        entered.set()
        release.wait(5)

    def flush(*args, **kwargs):
        if stall == "flush":
            pause()
        return True

    monitor = start_monitor(plot_timeout=0.8, flush=flush)
    stage_query = threading.Event()

    def query_stages(**kwargs):
        stage_query.set()
        if stall == "stage_query":
            # Stall in the read that follows the flush. Anything later would make the test
            # depend on the process: two full garbage collections precede the first drawing
            # call, and in a full-suite run they take longer than this test's budget.
            pause()
        return []

    monitor.db.query_pipeline_stages = query_stages
    started = time.monotonic()
    try:
        monitor.stop()
        assert time.monotonic() - started < 2
        assert entered.is_set()
        assert workers[0].daemon
    finally:
        release.set()
        for worker in workers:
            worker.join(timeout=5)
    [warning] = [r.message for r in caplog.records if r.levelno >= logging.WARNING]
    assert "abandoned" in warning and "sampling stopped normally" in warning
    assert stage_query.is_set() is (stall == "stage_query")
    assert not list(tmp_path.rglob("resource_utilization_*.png"))


def test_upload_uses_remaining_plot_budget(start_monitor, monkeypatch, tmp_path, caplog):
    monitor = start_monitor(plot_timeout=0.8)
    uploads = []
    release = threading.Event()

    def slow_render(*args):
        time.sleep(0.5)
        return monitor_module._ResourcePlot("monitor-test", b"plot")

    def upload(path, **kwargs):
        assert list(tmp_path.rglob("resource_utilization_*.png"))
        uploads.append((threading.current_thread(), path))
        release.wait(3)
        raise RuntimeError("late Slack failure")

    monkeypatch.setattr(monitor, "_save_plot", slow_render)
    monkeypatch.setattr(
        monitor_module,
        "get_logger",
        lambda: SimpleNamespace(slack_handler=object(), upload_image_to_slack=upload),
    )
    caplog.set_level(logging.DEBUG)
    started = time.monotonic()
    try:
        monitor.stop()
        elapsed = time.monotonic() - started
        assert 0.75 <= elapsed < 2.5
        [(worker, _)] = uploads
        assert worker.daemon and worker.is_alive()
        records_at_stop = list(caplog.records)
    finally:
        release.set()
        for worker, _ in uploads:
            if worker is not threading.current_thread():
                worker.join(3)
    assert not worker.is_alive()
    assert caplog.records == records_at_stop
    [warning] = [r.message for r in caplog.records if r.levelno >= logging.WARNING]
    assert "upload" in warning and "not waited for" in warning


def test_upload_failure_within_budget_warns_from_caller(start_monitor, monkeypatch, caplog):
    monitor = start_monitor()
    monkeypatch.setattr(
        monitor, "_save_plot", lambda *args: monitor_module._ResourcePlot("monitor-test", b"plot")
    )
    uploads = []

    def upload(*args, **kwargs):
        uploads.append(threading.current_thread())
        raise RuntimeError("Slack request failed")

    monkeypatch.setattr(
        monitor_module,
        "get_logger",
        lambda: SimpleNamespace(slack_handler=object(), upload_image_to_slack=upload),
    )

    monitor.stop()

    [worker] = uploads
    assert worker is not threading.current_thread() and worker.daemon
    assert not worker.is_alive()
    [warning] = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert warning.levelno == logging.WARNING
    assert warning.thread == threading.get_ident()
    assert warning.exc_info is None
    assert warning.getMessage() == "Resource plot upload failed: RuntimeError: Slack request failed"


def test_stalled_daemon_sampler_cannot_write_after_stop(
    start_monitor, monkeypatch, tmp_path, caplog
):
    writes = []
    entered = threading.Event()
    release = threading.Event()

    def process_stats():
        entered.set()
        release.wait()
        return 12, 34

    monkeypatch.setattr(
        Figure, "savefig", lambda self, destination, **kw: destination.write(b"plot")
    )
    monitor = start_monitor(sample=lambda **row: writes.append(row), process_stats=process_stats)
    monitor.stop_monitor_timeout = 0.1
    sampler = monitor.monitor_thread
    try:
        assert entered.wait(2)
        monitor.stop()
        assert sampler.daemon and sampler.is_alive()
        assert [row["resource_name"] for row in writes] == ["system_total", "system_total"]
        [plot] = tmp_path.rglob("resource_utilization_*.png")
        assert plot.read_bytes() == b"plot"
        assert "Continuing to plot" in caplog.text
    finally:
        release.set()
        sampler.join(3)
    assert not sampler.is_alive()
    assert [row["resource_name"] for row in writes] == ["system_total", "system_total"]


@pytest.mark.parametrize(
    "annotation",
    [
        "none",
        "spans",
        "flush-false",
        "flush-error",
        "query-error",
        "draw-error",
        "flush-false-query-error",
        "flush-false-draw-error",
    ],
)
def test_final_plot_reports_annotations_from_caller(
    start_monitor, monkeypatch, caplog, tmp_path, annotation
):
    def flush(**kwargs):
        if annotation == "flush-error":
            logging.getLogger(type(monitor.db).__module__).warning("worker flush failure")
            raise ValueError("flush failed")
        return not annotation.startswith("flush-false")

    monitor = start_monitor(flush=flush)

    def query(**kwargs):
        if annotation.endswith("query-error"):
            raise ValueError("query failed")
        if annotation in {"spans", "flush-false"} or annotation.endswith("draw-error"):
            return [
                {
                    "stage": "train",
                    "start_time": kwargs["start_time"],
                    "end_time": kwargs["end_time"],
                }
            ]
        return []

    def save(figure, destination, **kwargs):
        assert len(figure.artists) == (annotation in {"spans", "flush-false"})
        destination.write(b"plot")

    monitor.db.query_pipeline_stages = query
    monkeypatch.setattr(Figure, "savefig", save)
    if annotation.endswith("draw-error"):
        draw = monitor_module._draw_stage_boundaries

        def fail_to_draw(*args):
            draw(*args)
            raise ValueError("draw failed")

        monkeypatch.setattr(monitor_module, "_draw_stage_boundaries", fail_to_draw)
    caplog.set_level(logging.INFO, logger=monitor_module.__name__)
    monitor.stop()
    assert list(tmp_path.rglob("resource_utilization_*.png"))
    message = {
        "none": "No top-level pipeline stage spans",
        "spans": "Annotated 1 pipeline stage boundary line(s) across 3 panel(s)",
        "flush-false": "Annotated 1 pipeline stage boundary line(s) across 3 panel(s)",
    }.get(annotation, "Failed to annotate")
    [record] = [r for r in caplog.records if message in r.getMessage()]
    assert record.thread == threading.get_ident()
    if annotation in {"none", "spans", "flush-false"}:
        assert record.levelno == logging.INFO
    else:
        assert [r for r in caplog.records if r.levelno >= logging.WARNING] == [record]
    if annotation == "flush-false":
        assert "database flush did not complete" in record.getMessage()
        assert "newest spans may be missing" in record.getMessage()
    elif annotation.startswith("flush-false"):
        assert "query failed" in record.getMessage() or "draw failed" in record.getMessage()
        assert "database flush did not complete" in record.getMessage()
    assert record.exc_info is None
    assert "worker flush failure" not in caplog.text


def test_failed_final_plot_logs_one_line(start_monitor, monkeypatch, caplog):
    monitor = start_monitor()

    def fail(*args, **kwargs):
        raise ValueError("image size\nrender rejected")

    monkeypatch.setattr(Figure, "savefig", fail)
    monkeypatch.setattr(plt, "savefig", fail)
    monitor.stop()
    [warning] = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert warning.levelno == logging.WARNING
    assert "ValueError: image size render rejected" in warning.message
    assert "\n" not in warning.message
    assert warning.exc_info is None


def test_final_plot_leaves_another_threads_current_figure_alone(
    start_monitor, monkeypatch, tmp_path
):
    monitor = start_monitor()
    other = plt.figure(figsize=(1, 1))
    original_subplots = plt.subplots

    def switch_current(*args, **kwargs):
        result = original_subplots(*args, **kwargs)
        plt.figure(other.number)
        return result

    try:
        monkeypatch.setattr(plt, "subplots", switch_current)
        monitor.stop()
        [path] = list(tmp_path.rglob("resource_utilization_*.png"))
        pixels = plt.imread(path)
        assert min(pixels.shape[:2]) > 1000
        assert np.any(pixels[:, :, 0] != pixels[:, :, 1])
        assert plt.gcf() is other
    finally:
        plt.close(other)


def test_final_plot_never_uses_pyplot(start_monitor, monkeypatch, tmp_path):
    class ForbiddenPyplot(type(plt)):
        def __getattribute__(self, name):
            raise AssertionError(f"Unexpected pyplot attribute: {name}")

    monitor = start_monitor()
    with monkeypatch.context() as guard:
        guard.setattr(plt, "__class__", ForbiddenPyplot)
        monitor.stop()
    assert len(list(tmp_path.rglob("resource_utilization_*.png"))) == 1


def test_sampling_stop_interrupts_gpu_poll(start_monitor, monkeypatch):
    started_query = threading.Event()
    queries = []
    popen = subprocess.Popen

    def slow_query(args, **kwargs):
        assert args[0] == "nvidia-smi"
        query = popen([sys.executable, "-c", "import time; time.sleep(5)"], **kwargs)
        queries.append(query)
        started_query.set()
        return query

    monkeypatch.setattr(subprocess, "Popen", slow_query)
    monitor = start_monitor(gpu=True)
    monkeypatch.setattr(monitor, "_save_plot", lambda *args: None)
    assert started_query.wait(2)
    started = time.monotonic()
    monitor.stop()
    assert time.monotonic() - started < 2
    assert queries[0].returncode is not None


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("stop_monitor_timeout", "timeout"),
        ("final_plot_timeout", "timeout"),
        ("get_gpu_timeout", "timeout"),
        ("monitor_interval", "interval"),
        ("monitor_retry_delay", "interval"),
    ],
)
@pytest.mark.parametrize(
    "value", [0, -1, float("inf"), float("nan"), "60", True, threading.TIMEOUT_MAX * 2]
)
def test_monitor_timeouts_and_intervals_reject_invalid_values(monkeypatch, name, kind, value):
    monkeypatch.setattr(get_config().monitor, name, value)
    message = rf"monitor\.{name} must be a positive finite {kind}, got {re.escape(repr(value))}"
    with pytest.raises(ValueError, match=message):
        ResourceMonitor()


class FakeProcess:
    """Mimics the psutil.Process surface get_process_tree_stats() touches.

    cpu_percent() reproduces psutil's documented behavior for interval=0: the first call on
    a given object has no baseline and returns 0.0; subsequent calls return `cpu`.
    """

    def __init__(self, pid: int, cpu: float = 0.0, rss: int = 0):
        self.pid = pid
        self.cpu_calls = 0
        self._cpu = cpu
        self._rss = rss
        self.dead = False
        self.access_denied = False

    def cpu_percent(self, interval: float = 0.0) -> float:
        if self.dead:
            raise psutil.NoSuchProcess(self.pid)
        if self.access_denied:
            raise psutil.AccessDenied(self.pid)
        self.cpu_calls += 1
        return 0.0 if self.cpu_calls == 1 else self._cpu

    def memory_info(self):
        if self.dead:
            raise psutil.NoSuchProcess(self.pid)
        return SimpleNamespace(rss=self._rss)


class FakeRoot(FakeProcess):
    """Root process whose children() manufactures brand-new FakeProcess objects on every
    call — exactly what psutil.Process.children(recursive=True) does, and the reason the
    cache is needed. `spawned` records every manufactured child for identity assertions."""

    def __init__(self, pid: int = 1, cpu: float = 0.0, rss: int = 0):
        super().__init__(pid, cpu, rss)
        self.child_specs: list[tuple[int, float, int]] = []  # (pid, cpu, rss)
        self.spawned: list[FakeProcess] = []

    def children(self, recursive: bool = False) -> list[FakeProcess]:
        procs = [FakeProcess(pid, cpu, rss) for pid, cpu, rss in self.child_specs]
        self.spawned.extend(procs)
        return procs


@pytest.fixture(autouse=True)
def _system_totals(monkeypatch):
    """Pin core count (4) and total RAM (10_000 bytes) so normalization is deterministic."""
    monkeypatch.setattr(psutil, "cpu_count", lambda: 4)
    monkeypatch.setattr(
        psutil, "virtual_memory", lambda: SimpleNamespace(total=10_000, percent=0.0)
    )


@pytest.fixture
def _no_resident_counters(monkeypatch):
    monkeypatch.setattr(monitor_module, "_read_resident_counters", lambda pid: None)


@pytest.mark.usefixtures("_no_resident_counters")
class TestProcessCache:
    def test_cached_object_reused_for_stable_pid(self):
        root = FakeRoot()
        root.child_specs = [(2, 100.0, 0)]
        cache: dict[int, FakeProcess] = {}

        get_process_tree_stats(root, cache)
        first_seen = root.spawned[0]
        get_process_tree_stats(root, cache)

        # Second call manufactured a fresh object for pid 2, but measurement went through
        # the cached first-seen object (fresh one untouched)
        assert cache[2] is first_seen
        assert first_seen.cpu_calls == 2
        assert root.spawned[1].cpu_calls == 0

    def test_cpu_accurate_from_second_sample(self):
        root = FakeRoot(cpu=40.0)
        root.child_specs = [(2, 100.0, 0), (3, 100.0, 0)]
        cache: dict[int, FakeProcess] = {}

        first = get_process_tree_stats(root, cache)
        second = get_process_tree_stats(root, cache)

        # First sample: every object is new -> all 0.0 (the one-time cost the fix accepts)
        assert first["cpu_percent"] == 0.0
        # Second sample: (40 + 100 + 100) / 4 cores
        assert second["cpu_percent"] == pytest.approx(60.0)

    def test_new_pid_contributes_one_zero_reading(self):
        root = FakeRoot()
        root.child_specs = [(2, 100.0, 0)]
        cache: dict[int, FakeProcess] = {}

        get_process_tree_stats(root, cache)
        root.child_specs.append((3, 60.0, 0))

        # pid 2 is warm (100.0); pid 3 is new -> 0.0 this interval
        second = get_process_tree_stats(root, cache)
        assert second["cpu_percent"] == pytest.approx(100.0 / 4)

        # Next interval both are warm
        third = get_process_tree_stats(root, cache)
        assert third["cpu_percent"] == pytest.approx((100.0 + 60.0) / 4)

    def test_departed_pids_evicted_from_cache(self):
        root = FakeRoot()
        root.child_specs = [(2, 0.0, 0), (3, 0.0, 0)]
        cache: dict[int, FakeProcess] = {}

        get_process_tree_stats(root, cache)
        assert set(cache) == {1, 2, 3}

        root.child_specs = [(2, 0.0, 0)]
        get_process_tree_stats(root, cache)
        assert set(cache) == {1, 2}

    def test_nosuchprocess_evicts_and_skips(self):
        root = FakeRoot(cpu=40.0)
        root.child_specs = [(2, 100.0, 0)]
        cache: dict[int, FakeProcess] = {}

        get_process_tree_stats(root, cache)
        # pid 2 dies between children() enumeration and the stat calls
        cache[2].dead = True

        stats = get_process_tree_stats(root, cache)
        assert 2 not in cache
        assert stats["cpu_percent"] == pytest.approx(40.0 / 4)  # root still counted

    def test_access_denied_skipped_but_kept_in_cache(self):
        root = FakeRoot(cpu=40.0)
        root.child_specs = [(2, 100.0, 0)]
        cache: dict[int, FakeProcess] = {}

        get_process_tree_stats(root, cache)
        cache[2].access_denied = True

        stats = get_process_tree_stats(root, cache)
        assert stats["cpu_percent"] == pytest.approx(40.0 / 4)
        assert 2 in cache  # process still exists; only this sample is skipped


@pytest.mark.usefixtures("_no_resident_counters")
class TestAggregation:
    @pytest.fixture(autouse=True)
    def _no_anon_cap(self, monkeypatch):
        monkeypatch.setattr(monitor_module, "_read_system_anon_bytes", lambda: None)

    def test_sampling_never_calls_memory_full_info(self, monkeypatch):
        root = FakeRoot(rss=1_000)

        def fail():
            raise AssertionError("sampling must use resident counters or RSS")

        monkeypatch.setattr(root, "memory_full_info", fail, raising=False)
        assert get_process_tree_stats(root)["ram_bytes"] == 1_000

    def test_ram_sums_anon_and_takes_each_shared_maximum(self, monkeypatch):
        root = FakeRoot()
        root.child_specs = [(2, 0.0, 0), (3, 0.0, 0)]
        counters = {1: (100, 2_000, 600), 2: (200, 300, 3_400), 3: (300, 400, 1_000)}
        monkeypatch.setattr(monitor_module, "_read_resident_counters", counters.get)

        stats = get_process_tree_stats(root, {})
        assert stats["ram_bytes"] == 6_000
        assert stats["ram_gb"] == pytest.approx(6_000 / 1e9)
        assert stats["ram_percent"] == pytest.approx(60.0)  # of the pinned 10_000 total

    def test_thirty_workers_count_one_shared_segment(self, monkeypatch):
        root = FakeRoot()
        root.child_specs = [(pid, 0.0, 0) for pid in range(2, 32)]
        monkeypatch.setattr(
            monitor_module,
            "_read_resident_counters",
            lambda pid: (0, 0, 80 * 10**9 if pid > 1 else 0),
        )
        assert get_process_tree_stats(root)["ram_gb"] == pytest.approx(80.0)

    def test_rss_used_for_process_without_counters(self, monkeypatch):
        root = FakeRoot(rss=1_000)
        root.child_specs = [(2, 0.0, 9_000)]
        counters = {2: (100, 200, 300)}
        monkeypatch.setattr(monitor_module, "_read_resident_counters", counters.get)
        assert get_process_tree_stats(root)["ram_bytes"] == 1_600

    def test_child_vanishing_during_memory_read_is_skipped(self, monkeypatch):
        root = FakeRoot(rss=1_000)
        child = FakeProcess(2, rss=9_000)

        def gone():
            raise psutil.NoSuchProcess(child.pid)

        monkeypatch.setattr(root, "children", lambda recursive: [child])
        monkeypatch.setattr(child, "memory_info", gone)
        cache = {}
        stats = get_process_tree_stats(root, cache)
        assert set(cache) == {root.pid}
        assert stats["ram_bytes"] == 1_000

    def test_no_cache_still_aggregates_ram(self):
        # RAM-only callers (manager._get_memory_usage) pass no cache and build a fresh root
        # Process object per call; RAM aggregation must work regardless, while CPU stays at
        # the no-baseline 0.0
        for _ in range(2):
            root = FakeRoot(cpu=40.0, rss=1_000)
            root.child_specs = [(2, 100.0, 2_000)]
            stats = get_process_tree_stats(root)
            assert stats["cpu_percent"] == 0.0
            assert stats["ram_bytes"] == 3_000

    def test_unreadable_root_returns_zeros(self):
        # AccessDenied from children() escapes the NoSuchProcess suppression and lands in
        # the outer guard, which degrades to all-zero stats instead of raising
        root = FakeRoot()

        def _raise(recursive: bool = False):
            raise psutil.AccessDenied(root.pid)

        root.children = _raise

        stats = get_process_tree_stats(root, {})
        assert stats == {
            "cpu_percent": 0.0,
            "ram_percent": 0.0,
            "ram_bytes": 0,
            "ram_gb": 0.0,
        }


@pytest.mark.parametrize(
    ("contents", "expected"),
    [
        (
            b"Name:\tpython\nPid:\t123\nVmRSS:\t  35 kB\nRssAnon:\t  12 kB\n"
            b"RssFile:\t  20 kB\nRssShmem:\t   3 kB\nThreads:\t1\n",
            (12 * 1024, 20 * 1024, 3 * 1024),
        ),
        (b"Name:\tpython\nVmRSS:\t  35 kB\n", None),
        (b"RssAnon:\t  12 kB\nRssFile:\t  20 kB\n", None),
        (None, None),
        (b"RssFile: 20 kB\nRssShmem: 3 kB\nRssAnon: unknown kB\n", None),
        (b"RssFile: 20 kB\nRssShmem: 3 kB\nRssAnon:\n", None),
        (b"RssFile: 20 kB\nRssShmem: 3 kB\nRssAnon: 12", None),
        (b"RssFile: 20 kB\nRssShmem: 3 kB\nRssAnon: 12 MB\n", None),
    ],
    ids=[
        "complete",
        "no-counters",
        "missing-counter",
        "missing-file",
        "nonnumeric",
        "empty",
        "truncated",
        "other-unit",
    ],
)
def test_read_resident_counters(monkeypatch, tmp_path, contents, expected):
    status = tmp_path / "status"
    if contents is not None:
        status.write_bytes(contents)

    def open_status(path, mode):
        assert path == "/proc/123/status"
        return status.open(mode)

    monkeypatch.setattr(monitor_module, "open", open_status, raising=False)
    assert monitor_module._read_resident_counters(123) == expected


@pytest.mark.parametrize(
    "line",
    [b"AnonPages: unknown kB\n", b"AnonPages:\n", b"AnonPages: 4", b"AnonPages: 4 MB\n"],
    ids=["nonnumeric", "empty", "truncated", "other-unit"],
)
def test_read_system_anon_bytes_rejects_malformed_counter(monkeypatch, line):
    monkeypatch.setattr(monitor_module, "open", lambda path, mode: io.BytesIO(line), raising=False)
    assert monitor_module._read_system_anon_bytes() is None


@pytest.mark.parametrize(
    ("meminfo", "expected_anon"),
    [
        (b"MemTotal: 100 kB\nAnonPages: 4 kB\n", 4 * 1024),
        (b"MemTotal: 100 kB\nAnonPages: 16 kB\n", 8 * 1024),
        (b"MemTotal: 100 kB\nAnonPages: 2 kB\n", 8 * 1024),
        (b"MemTotal: 100 kB\n", 8 * 1024),
        (None, 8 * 1024),
    ],
    ids=[
        "cap-applies",
        "sum-below-cap",
        "cap-below-one-process",
        "missing-counter",
        "unreadable",
    ],
)
def test_anon_cap_uses_meminfo_when_available(monkeypatch, meminfo, expected_anon):
    root = FakeRoot(rss=8_000)
    root.child_specs = [(2, 0.0, 0), (3, 0.0, 0)]
    counters = {2: (4096, 200, 300), 3: (4096, 100, 500)}
    monkeypatch.setattr(monitor_module, "_read_resident_counters", counters.get)
    opened = []

    def open_meminfo(path, mode):
        opened.append(path)
        if meminfo is None:
            raise PermissionError(path)
        return io.BytesIO(meminfo)

    monkeypatch.setattr(monitor_module, "open", open_meminfo, raising=False)
    assert get_process_tree_stats(root)["ram_bytes"] == 8_000 + expected_anon + 200 + 500
    assert opened == ["/proc/meminfo"]


def test_tree_memory_reads_only_proc_counters(monkeypatch, tmp_path):
    root = FakeRoot()
    child = FakeProcess(2)
    files = {
        "/proc/1/status": b"RssAnon: 2 kB\nRssFile: 0 kB\nRssShmem: 0 kB\n",
        "/proc/2/status": b"RssAnon: 2 kB\nRssFile: 0 kB\nRssShmem: 0 kB\n",
        "/proc/meminfo": b"AnonPages: 4 kB\n",
    }
    for path, contents in files.items():
        fixture_path = tmp_path / path.lstrip("/")
        fixture_path.parent.mkdir(parents=True, exist_ok=True)
        fixture_path.write_bytes(contents)

    # Recorded, not raised: a call wrapped in a broad handler must not get past this test.
    forbidden = []
    for name in ("memory_full_info", "memory_maps"):
        monkeypatch.setattr(
            FakeProcess, name, lambda *args, _name=name: forbidden.append(_name), raising=False
        )
    monkeypatch.setattr(root, "children", lambda recursive: [child])
    monkeypatch.setattr(psutil, "Process", {1: root, 2: child}.__getitem__)

    opened = set()

    def track_proc_open(opener):
        def tracked(path, *args, **kwargs):
            if not isinstance(path, int) and os.fsdecode(path).startswith("/proc/"):
                proc_path = os.fsdecode(path)
                opened.add(proc_path)
                assert proc_path in files, f"unexpected proc read: {proc_path}"
                path = tmp_path / proc_path.lstrip("/")
            return opener(path, *args, **kwargs)

        return tracked

    with monkeypatch.context() as patch:
        patch.setattr(builtins, "open", track_proc_open(builtins.open))
        patch.setattr(io, "open", track_proc_open(io.open))
        patch.setattr(os, "open", track_proc_open(os.open))
        get_process_tree_stats(root)

    assert forbidden == []
    assert opened == files.keys()


@pytest.mark.skipif(sys.platform != "linux", reason="requires Linux /proc status counters")
def test_resident_counters_match_current_process_rss():
    process = psutil.Process()
    counters = monitor_module._read_resident_counters(process.pid)
    assert counters is not None
    assert sum(counters) == pytest.approx(process.memory_info().rss, rel=0.03)


class TestSanitizeGpuDisplayName:
    """The resource-plot legend name sanitization (issue #214): whitelist hits collapse to a
    short alias, misses fall back to the pre-existing 20-char truncation, and the ":<idx>"
    suffix is preserved throughout. Plot-legend only — DB resource_name / gpu_names untouched."""

    def test_a4000_whitelist_hit(self):
        assert _sanitize_gpu_display_name("NVIDIA RTX A4000:0") == "A4000:0"

    def test_pro6000_whitelist_hit_preserves_maxq_and_idx(self):
        raw = "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition:2"
        assert _sanitize_gpu_display_name(raw) == "PRO 6000:2"

    def test_non_whitelisted_long_name_truncates_to_19_chars_plus_ellipsis(self):
        raw = "NVIDIA GeForce RTX 3090 Ti Founders:4"
        # Name part is 35 chars (> 20) -> first 19 chars + "..." + preserved ":4"
        expected = f"{'NVIDIA GeForce RTX 3090 Ti Founders'[:19]}...:4"
        assert _sanitize_gpu_display_name(raw) == expected == "NVIDIA GeForce RTX ...:4"

    def test_short_non_whitelisted_name_unchanged(self):
        assert _sanitize_gpu_display_name("GPU:1") == "GPU:1"

    def test_long_non_whitelisted_name_without_colon_still_truncates(self):
        # No ":<idx>" suffix — the truncation fallback must still fire (the suffixless case).
        raw = "NVIDIA GeForce RTX 3090 Ti Founders"
        assert _sanitize_gpu_display_name(raw) == f"{raw[:19]}..."


class TestDrawStageBoundaries:
    """The boundary-line/label overlay (issue #214): a divider line on every panel at each
    span's right edge, with the leaf stage name labelled once on the CPU (first) panel."""

    @staticmethod
    def _boundary_patches(fig):
        """The figure-level ConnectionPatch artists _draw_stage_boundaries adds (#280)."""
        return [artist for artist in fig.artists if isinstance(artist, ConnectionPatch)]

    def test_one_figure_line_per_span_labels_on_cpu_only(self):
        fig, axes = plt.subplots(3, 1)
        try:
            spans = [
                {"stage": "load_backgrounds", "start_time": 0, "end_time": 600},
                {"stage": "train.round_01", "start_time": 600, "end_time": 1200},
                {"stage": "train.round_02", "start_time": 1200, "end_time": 1800},
            ]
            _draw_stage_boundaries(list(axes), spans, start_time=0, current_time=1800)

            # ONE figure-level line per span (#280) — the panels themselves stay untouched
            boundaries = self._boundary_patches(fig)
            assert len(boundaries) == len(spans)
            for ax in axes:
                assert len(ax.lines) == 0

            # Labels only on the CPU (first) panel, one per span, leaf name only
            assert [t.get_text() for t in axes[0].texts] == [
                "load_backgrounds",
                "round_01",
                "round_02",
            ]
            assert len(axes[1].texts) == 0
            assert len(axes[2].texts) == 0

            # Boundaries sit at each span's end time in minutes since start (600s -> 10min, ...)
            xs = [patch.xy1[0] for patch in boundaries]
            assert xs == pytest.approx([10.0, 20.0, 30.0])

            # Labels are dimgray and angled 30 deg from horizontal — byte-identical to the
            # pre-#280 annotations (only the lines changed)
            assert axes[0].texts[0].get_color() == "dimgray"
            assert axes[0].texts[0].get_rotation() == pytest.approx(30.0)
        finally:
            plt.close(fig)

    def test_boundary_line_style_and_span(self):
        # #280 acceptance: dashed, semi-transparent, dimgray, spanning from the top of the
        # first panel (y=1 in axes fraction) to the bottom of the last (y=0)
        fig, axes = plt.subplots(3, 1)
        try:
            spans = [{"stage": "round_01", "start_time": 0, "end_time": 600}]
            _draw_stage_boundaries(list(axes), spans, start_time=0, current_time=1800)
            [boundary] = self._boundary_patches(fig)
            assert boundary.get_linestyle() == "--"
            assert boundary.get_alpha() is not None and boundary.get_alpha() < 1.0
            assert boundary.get_edgecolor()[:3] == mcolors.to_rgb("dimgray")
            assert boundary.xy1 == (10.0, 1.0)
            assert boundary.xy2 == (10.0, 0.0)
            # Endpoint transforms anchor to the FIRST and LAST axes respectively
            assert boundary.coords1 is axes[0].get_xaxis_transform()
            assert boundary.coords2 is axes[-1].get_xaxis_transform()
        finally:
            plt.close(fig)

    def test_end_time_clamped_to_current_time(self):
        # A span still open at teardown (end_time in the future) is clamped to current_time
        fig, axes = plt.subplots(3, 1)
        try:
            spans = [{"stage": "final_save", "start_time": 0, "end_time": 9_999}]
            _draw_stage_boundaries(list(axes), spans, start_time=0, current_time=1800)
            # min(9999, 1800) = 1800s -> 30 min
            [boundary] = self._boundary_patches(fig)
            assert boundary.xy1[0] == pytest.approx(30.0)
        finally:
            plt.close(fig)


class TestGroupedLegendEntries:
    """The column-major legend grid helper (issue #217): two GPU-metric groups (usage + memory)
    each occupy their own column block, padded with invisible handles so the second group always
    starts a fresh column, and a group grows a second column only once it exceeds `max_rows`.
    Pure helper — handles pass straight through, so plain sentinels stand in for Line2D artists."""

    @pytest.mark.parametrize(
        ("n_usage", "n_memory", "max_rows", "expected_ncol", "expected_slots"),
        [
            # No wrap (n <= max_rows -> cols_per_group=1, ncol=2): the two groups sit in one
            # column each, and the memory group starts at the column boundary (slots).
            pytest.param(3, 3, 5, 2, 3, id="no_wrap_equal"),
            # No wrap with a shorter memory group: it is padded up to a whole column (slots).
            pytest.param(3, 2, 5, 2, 3, id="no_wrap_padded"),
            # The docstring's worked example: 5 GPUs at max_rows>=5 -> columns of 5 | 5.
            pytest.param(5, 5, 5, 2, 5, id="docstring_5x5"),
            # Wrap (n > max_rows -> cols_per_group=2, ncol=4): each group spans two columns.
            pytest.param(6, 6, 5, 4, 6, id="wrap_equal"),
            # Wrap with a shorter memory group: padded up to two whole columns (slots).
            pytest.param(6, 4, 5, 4, 6, id="wrap_padded"),
        ],
    )
    def test_grid_shape_and_column_major_padding(
        self, n_usage, n_memory, max_rows, expected_ncol, expected_slots
    ):
        # Unique sentinels so real entries are identifiable by identity and padding entries
        # (Line2D with alpha=0) are unambiguously distinguishable from them.
        usage_handles = [object() for _ in range(n_usage)]
        usage_labels = [f"usage{i}" for i in range(n_usage)]
        memory_handles = [object() for _ in range(n_memory)]
        memory_labels = [f"mem{i}" for i in range(n_memory)]

        handles, labels, ncol = _grouped_legend_entries(
            usage_handles, usage_labels, memory_handles, memory_labels, max_rows=max_rows
        )

        assert ncol == expected_ncol
        # Both groups are padded to `slots`, so the output is exactly two column blocks.
        assert len(handles) == len(labels) == 2 * expected_slots

        def _assert_group(offset, real_handles, real_labels):
            # Real entries land first, unchanged and in order...
            assert handles[offset : offset + len(real_handles)] == real_handles
            assert labels[offset : offset + len(real_labels)] == real_labels
            # ...then invisible Line2D handles + "" labels pad the block up to `slots`.
            for i in range(offset + len(real_handles), offset + expected_slots):
                assert isinstance(handles[i], Line2D)
                assert handles[i].get_alpha() == 0
                assert labels[i] == ""

        # Group 1 (usage) fills the first block; group 2 (memory) starts a fresh column block
        # at index `slots` — the column-major invariant.
        _assert_group(0, usage_handles, usage_labels)
        _assert_group(expected_slots, memory_handles, memory_labels)
