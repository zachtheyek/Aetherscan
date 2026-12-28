"""Synthetic HDF5 and catalog coverage for the background compiler."""

from __future__ import annotations

import csv
import hashlib
import json
import multiprocessing
import os
import random
import shutil
import signal
import socket
import subprocess
import sys
from collections import Counter
from contextlib import contextmanager
from multiprocessing.connection import Connection
from pathlib import Path
from select import select
from threading import Event
from unittest.mock import Mock
from weakref import ref

import h5py
import hdf5plugin
import numpy as np
import pytest

from aetherscan import backgrounds, pfb
from aetherscan.pfb import equalize_passband, gen_coarse_channel_response
from aetherscan.signal_model import robust_noise_std

WIDTH = 8192
STAMP = 4096
ROWS = 16
HIT = 6240
CLI = Path(__file__).resolve().parents[2] / "utils" / "compile_backgrounds.py"


@pytest.fixture
def catalog(tmp_path):
    rng = np.random.default_rng(71)
    response = gen_coarse_channel_response(WIDTH, 2, 12)
    paths_by_target = {}
    path = tmp_path / "catalog.csv"
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Target", "Session", "Band", "Cadence ID", "Frequency", ".h5 path"])
        cases = [
            ("Alpha", "L", ""),
            ("Beta", "S", ""),
            ("Short", "X", "short"),
            ("Mismatch", "X", "mismatch"),
            ("Flagged", "X", "flagged"),
            ("Unresolved", "X", "unresolved"),
            ("Timeout", "X", "timeout"),
        ]
        for target, band, defect in cases:
            paths = paths_by_target[target] = []
            for obs in range(5 if defect == "flagged" else 6):
                h5_path = tmp_path / f"{target}_{obs}.h5"
                paths.append(h5_path)
                writer.writerow([target, "session", band, 0, 1400, h5_path])
                if defect == "timeout" and obs == 5:
                    os.mkfifo(h5_path)
                    continue
                rows = ROWS - 1 if defect == "short" and obs == 5 else ROWS + obs
                raw = rng.normal(20, 1, (rows, 2, 2 * WIDTH)).astype("float32")
                for base in (0, WIDTH):
                    raw[:, 0, base : base + WIDTH] *= response
                    raw[:, 0, base + WIDTH // 2] = 1e5  # DC, retained in raw stamps.
                    if obs in (0, 2):
                        raw[:, 0, base + HIT] = 200
                    if obs == 1:
                        raw[:, 0, base + 1800] = 1000  # OFF-only detection.
                with h5py.File(h5_path, "w") as hf:
                    ds = hf.create_dataset(
                        "data", data=raw, chunks=(1, 1, WIDTH), **hdf5plugin.Bitshuffle()
                    )
                    ds.attrs.update(
                        nchans=2 * WIDTH,
                        nfpc=0 if defect == "unresolved" and obs == 5 else WIDTH,
                        fch1=1401.0 if defect == "mismatch" and obs == 5 else 1400.0,
                        foff=-0.0001,
                        tsamp=18.0,
                        tstart=60000 + obs / 100.0,
                    )
    return path, paths_by_target


def compile_fixture(catalog, out_dir, **overrides):
    options = {
        "cadences_per_band": 1,
        "channels_per_cadence": 2,
        "random_per_channel": 3,
        "hits_per_channel": 2,
        "workers": 2,
        "read_timeout_s": 0.75,
        "read_retries": 0,
        "seed": 17,
    }
    options.update(overrides)
    return backgrounds.compile_backgrounds(catalog[0], out_dir, **options)


def test_compiler_warm_pfb_cache_matches_fresh_generation(catalog, tmp_path, monkeypatch, caplog):
    source = write_catalog(tmp_path / "pfb.csv", [("Alpha", "G", catalog[1]["Alpha"])])
    fresh, warm = tmp_path / "fresh", tmp_path / "warm"
    gen_coarse_channel_response.cache_clear()
    caplog.set_level("INFO", logger="aetherscan.pfb")
    manifest = compile_fixture(source, fresh)
    cache_dir = Path(os.environ["AETHERSCAN_DATA_PATH"]) / "cache" / "pfb"
    response_path = cache_dir / f"pfb_response_w{WIDTH}_c2_t12.npy"
    assert response_path.is_file()
    assert caplog.text.count("Generating PFB response:") == 1
    assert "width=8192, coarse_channels=2, taps=12, FFT length=16,384" in caplog.text
    override = tmp_path / "alternate-pfb"
    cache_dir.rename(override)
    response_path = override / response_path.name
    mtime = response_path.stat().st_mtime_ns

    def unexpected_generation(*args):
        pytest.fail("a warm compiler PFB cache must not call the generator")

    monkeypatch.setattr(pfb, "gen_coarse_channel_response", unexpected_generation)
    monkeypatch.setattr(
        backgrounds, "gen_coarse_channel_response", unexpected_generation, raising=False
    )
    cached = compile_fixture(source, warm, pfb_cache_dir=override)
    assert cached["shards"] and cached["shards"] == manifest["shards"]
    assert cached["runs"][-1]["pfb_cache_dir"] == str(override)
    csv_name = cached["shards"][0]["csv"]
    assert (fresh / csv_name).read_bytes() == (warm / csv_name).read_bytes()
    assert response_path.stat().st_mtime_ns == mtime


@pytest.mark.parametrize("invalid", ["shape", "dtype", "nonfinite", "different"])
def test_pfb_cache_repairs_invalid_response(tmp_path, invalid):
    width, channels, taps = 256, 4, 12
    response = gen_coarse_channel_response(width, channels, taps)
    altered = {
        "shape": response[:25],
        "dtype": response.astype(np.float32),
        "nonfinite": np.full(width, np.nan),
        "different": np.ones(width),
    }[invalid]
    path = tmp_path / "pfb_response_w256_c4_t12.npy"
    np.save(path, altered)
    actual_path, actual = pfb.ensure_pfb_response(
        tmp_path, width, channels, taps, verify=invalid == "different"
    )
    assert actual_path == str(path)
    assert actual.dtype == np.float64
    np.testing.assert_array_equal(actual, response)
    np.testing.assert_array_equal(np.load(path), response)


def test_compile_round_trip(catalog, tmp_path):
    from aetherscan.preprocessing import _remove_dc_spike, _sliding_normality_k2  # noqa: PLC0415

    out = tmp_path / "out"
    manifest = compile_fixture(catalog, out)
    arrays, metadata = backgrounds.load_background_shards(out)

    assert manifest["catalog_sha256"] == hashlib.sha256(catalog[0].read_bytes()).hexdigest()
    assert set(manifest["counts"]) == {"L", "S"}
    assert all(
        count["hit"] == 2 and 0 <= count["random"] <= 6 for count in manifest["counts"].values()
    )
    assert {item["target"]: item["reason"] for item in manifest["skipped"]} == {
        "Short": "short_observation",
        "Mismatch": "grid_mismatch",
        "Flagged": "observation_count",
        "Unresolved": "unresolved_channelisation",
        "Timeout": "read_timeout",
    }
    assert len(arrays) == 2
    assert len(set(metadata.plate_id)) == len(metadata)
    assert metadata.groupby("target").source_id.nunique().to_dict() == {"Alpha": 1, "Beta": 1}
    for shard, array in zip(manifest["shards"], arrays, strict=True):
        assert isinstance(array, np.memmap)
        assert not array.flags.writeable
        assert array.shape == (sum(shard["counts"].values()), 6, ROWS, STAMP)
        assert array.dtype == np.float32
        for filename, digest in shard["sha256"].items():
            assert hashlib.sha256((out / filename).read_bytes()).hexdigest() == digest
        all_stats = {}
        with (out / shard["csv"]).open(newline="") as stream:
            for stamp, row in zip(array, csv.DictReader(stream), strict=True):
                start = int(row["start_fine_channel"])
                coarse = int(row["coarse_channel"])
                assert 0 <= start <= 2 * WIDTH - STAMP
                assert (start + STAMP // 2) // WIDTH == coarse
                assert float(row["centre_frequency_mhz"]) == pytest.approx(
                    1400 - (start + STAMP // 2) * 0.0001
                )
                assert float(row["foff_hz"]) == -100
                assert float(row["tsamp_s"]) == 18
                assert json.loads(row["observation_start_mjd"]) == [
                    60000 + obs / 100.0 for obs in range(6)
                ]
                assert json.loads(row["rows_available"]) == list(range(ROWS, ROWS + 6))
                paths = catalog[1][row["target"]]
                assert json.loads(row["h5_paths"]) == list(map(str, paths))
                stats = []
                for obs, path in enumerate(paths):
                    with h5py.File(path, "r") as hf:
                        base = coarse * WIDTH
                        raw = hf["data"][:ROWS, 0, base : base + WIDTH]
                        np.testing.assert_array_equal(
                            stamp[obs], hf["data"][:ROWS, 0, start : start + STAMP]
                        )
                    if (coarse, obs) not in all_stats:
                        _remove_dc_spike(raw, WIDTH, 1)
                        adjusted = equalize_passband(raw, gen_coarse_channel_response(WIDTH, 2, 12))
                        all_stats[coarse, obs] = _sliding_normality_k2(adjusted, 256, 128)
                    offsets = np.arange(len(all_stats[coarse, obs])) * 128 + base
                    inside = (offsets >= start) & (offsets + 256 <= start + STAMP)
                    stats.append(np.nanmax(all_stats[coarse, obs][inside]))
                assert int(row["k2_windows"]) == int(inside.sum())
                assert json.loads(row["noise_std"]) == [robust_noise_std(obs) for obs in stamp]
                stop = start + STAMP
                centre = coarse * WIDTH + WIDTH // 2
                assert (row["covers_dc"] == "True") == (
                    start <= centre < stop or start <= centre - 1 < stop
                )
                assert (row["near_edge"] == "True") == (
                    min(start - coarse * WIDTH, (coarse + 1) * WIDTH - stop) <= 0.05 * WIDTH
                )
                assert float(row["max_k2_all"]) >= float(row["max_k2_on"])
                assert float(row["max_k2_all"]) == pytest.approx(max(stats))
                assert float(row["max_k2_on"]) == pytest.approx(max(stats[::2]))
                if row["category"] == "hit":
                    assert float(row["max_k2_on"]) > 512
                    assert start <= coarse * WIDTH + HIT < start + STAMP
                    hit_window = int(row["hit_window_start"])
                    assert hit_window == start + STAMP // 2
                    on_values = [
                        all_stats[coarse, obs][(hit_window - base) // 128] for obs in (0, 2, 4)
                    ]
                    assert int(row["hit_observation"]) == np.argmax(on_values) * 2
                else:
                    assert row["hit_window_start"] == row["hit_observation"] == ""


def test_seed_exclusions_and_resume(catalog, tmp_path, monkeypatch):
    exclusions = tmp_path / "exclude.txt"
    exclusions.write_text("Mismatch\n")
    options = {
        "cadences_per_band": 2,
        "exclude_targets": ["Beta"],
        "exclude_targets_file": exclusions,
    }
    reference_dir, resumed_dir, different_dir = [tmp_path / name for name in "abc"]
    # Give L band two good cadences so resume has another cadence to sample.
    with catalog[0].open("a", newline="") as stream:
        writer = csv.writer(stream)
        for index, path in enumerate(catalog[1]["Beta"]):
            alternative = tmp_path / f"Gamma_{index}.h5"
            os.link(path, alternative)
            writer.writerow(["Gamma", "session", "L", 0, 1400, alternative])
    reference = compile_fixture(catalog, reference_dir, **options)
    _, table = backgrounds.load_background_shards(reference_dir)
    assert set(table.target) == {"Alpha", "Gamma"}
    assert {
        item["target"] for item in reference["skipped"] if item["reason"] == "excluded_target"
    } == {
        "Beta",
        "Mismatch",
    }

    compile_cadence = backgrounds._compile_cadence

    def interrupt(*args):
        outcome = compile_cadence(*args)
        os.kill(os.getpid(), signal.SIGINT)
        return outcome

    with monkeypatch.context() as patch:
        patch.setattr(backgrounds, "_compile_cadence", interrupt)
        with pytest.raises(KeyboardInterrupt):
            compile_fixture(catalog, resumed_dir, **options, workers=1)
    checkpoint = json.loads((resumed_dir / "manifest.json").read_text())
    assert not checkpoint["complete"] and checkpoint["cadences_examined"] == 1
    assert checkpoint["shards"] == reference["shards"][:1]
    assert checkpoint["counts"] == {"L": reference["shards"][0]["counts"]}
    for name in checkpoint["shards"][0]["sha256"]:
        assert (resumed_dir / name).read_bytes() == (reference_dir / name).read_bytes()
    shard = resumed_dir / reference["shards"][0]["npy"]
    original_mtime = shard.stat().st_mtime_ns
    assert not (resumed_dir / reference["shards"][1]["npy"]).exists()
    moved = resumed_dir.rename(tmp_path / "moved")
    shard = moved / shard.name
    with monkeypatch.context() as patch:
        patch.chdir(tmp_path)
        patch.setattr(backgrounds, "_git_commit", lambda: "simulated-new-commit")
        resumed = compile_fixture(
            catalog,
            moved,
            **options,
            workers=1,
            read_timeout_s=1,
            read_retries=1,
            max_consecutive_read_failures=5,
        )
    resumed_dir = moved
    assert resumed["runs"][-1]["workers"] == 1
    assert resumed["runs"][-1]["git_commit"] == "simulated-new-commit"
    assert resumed["complete"] and shard.stat().st_mtime_ns == original_mtime
    assert resumed["shards"] == reference["shards"]
    for entry in reference["shards"]:
        for name in entry["sha256"]:
            assert (reference_dir / name).read_bytes() == (resumed_dir / name).read_bytes()

    compile_fixture(catalog, different_dir, **{**options, "seed": 7})
    _, different = backgrounds.load_background_shards(different_dir)
    assert list(table.start_fine_channel) != list(different.start_fine_channel)
    with pytest.raises(ValueError, match="resume"):
        compile_fixture(catalog, resumed_dir, **{**options, "seed": 7})


def test_two_worker_interrupt_checkpoints_first_and_stages_second(catalog, tmp_path, monkeypatch):
    source = write_catalog(
        tmp_path / "two-workers.csv",
        [(name, name, catalog[1][name]) for name in ("Alpha", "Beta")],
    )
    options = {"cadences_per_band": 2, "workers": 2, "manifest_interval_s": 3600}
    reference_dir, resumed_dir = tmp_path / "reference", tmp_path / "resumed"
    reference = compile_fixture(source, reference_dir, **options)
    first, second = reference["shards"]
    blocked_path = str(catalog[1][second["target"]][0])
    read_started, release_read = Event(), Event()
    original_reader, original_await = backgrounds._observation_reader, backgrounds._await

    @contextmanager
    def block_second_reader(*args):
        with original_reader(*args) as read:

            def read_or_wait(path, selection=None):
                if path == blocked_path and selection is None:
                    read_started.set()
                    assert release_read.wait(15), "second cadence's read was not released"
                return read(path, selection)

            yield read_or_wait

    def interrupt_after_first_result(futures):
        if len(futures) == 2:
            try:
                assert futures[0].done() and not futures[1].done()
            finally:
                release_read.set()
            original_await(futures)
        else:
            original_await(futures)
            assert read_started.wait(10), "second cadence did not start reading"
            signal.raise_signal(signal.SIGINT)

    with monkeypatch.context() as patch:
        patch.setattr(backgrounds, "_observation_reader", block_second_reader)
        patch.setattr(backgrounds, "_await", interrupt_after_first_result)
        with pytest.raises(KeyboardInterrupt):
            compile_fixture(source, resumed_dir, **options)

    checkpoint = json.loads((resumed_dir / "manifest.json").read_text())
    assert not checkpoint["complete"] and checkpoint["cadences_examined"] == 1
    assert checkpoint["shards"] == [first]
    assert checkpoint["counts"] == {"L": first["counts"]}
    for name in first["sha256"]:
        assert (resumed_dir / name).read_bytes() == (reference_dir / name).read_bytes()
    for name in second["sha256"]:
        assert (resumed_dir / ".staging" / name).read_bytes() == (reference_dir / name).read_bytes()
        assert not (resumed_dir / name).exists()

    with pytest.raises(ValueError, match="1 recorded shard.*same arguments to resume") as exc:
        backgrounds.load_background_shards(resumed_dir)
    assert str(resumed_dir) in str(exc.value)

    resumed = compile_fixture(source, resumed_dir, **options)
    assert resumed["complete"] and resumed["shards"] == reference["shards"]
    assert not (resumed_dir / ".staging").exists()
    for shard in resumed["shards"]:
        for name in shard["sha256"]:
            assert (resumed_dir / name).read_bytes() == (reference_dir / name).read_bytes()
    arrays, table = backgrounds.load_background_shards(resumed_dir)
    assert len(arrays) == 2 and set(table["target"]) == {"Alpha", "Beta"}


@pytest.mark.parametrize("second_signal", [signal.SIGINT, signal.SIGTERM])
def test_second_signal_terminates_compiler_during_cadence(catalog, tmp_path, second_signal):
    context = multiprocessing.get_context("fork")
    source = write_catalog(tmp_path / "signals.csv", [("Alpha", "G", catalog[1]["Alpha"])])
    first_signal = signal.SIGTERM if second_signal == signal.SIGINT else signal.SIGINT
    receive, send = context.Pipe(duplex=False)

    def compile_until_signalled():
        receive.close()
        install = signal.signal

        def observe_handler(signum, handler):
            if not callable(handler):
                return install(signum, handler)

            def wrapped(received, frame):
                handler(received, frame)
                send.send(received)

            return install(signum, wrapped)

        def block_cadence(*args):
            send.send("cadence in flight")
            Event().wait()

        signal.signal = observe_handler
        backgrounds._compile_cadence = block_cadence
        compile_fixture(source, tmp_path / "signals", workers=1)

    with receive, send:
        child = context.Process(target=compile_until_signalled)
        child.start()
        send.close()
        try:
            assert receive.poll(15) and receive.recv() == "cadence in flight"
            os.kill(child.pid, first_signal)
            assert receive.poll(10) and receive.recv() == first_signal
            assert child.is_alive()
            os.kill(child.pid, second_signal)
            child.join(5)
            assert child.exitcode == -second_signal
        finally:
            if child.is_alive():
                child.kill()
                child.join(5)


def test_checkpoint_interrupts_restores_default_for_none(monkeypatch):
    install = Mock(return_value=None)
    monkeypatch.setattr(backgrounds.signal, "signal", install)
    with backgrounds._checkpoint_interrupts() as check:
        check()
    assert [call.args for call in install.call_args_list[2:]] == [
        (signal.SIGTERM, signal.SIG_DFL),
        (signal.SIGINT, signal.SIG_DFL),
    ]


def test_hit_sampling_log_strata_and_spacing():
    stats = np.zeros(128)
    stats[[3, 4, 42, 46, 118]] = [512, 560, 700, 30000, 40000]
    chosen = set()
    for salt in range(20):
        starts = backgrounds._hit_starts(
            stats, 0, 130, 10, 1, 3, 512, set(), np.random.default_rng(salt)
        )
        assert starts[-1] == (113, 118)
        assert len(starts) == 2
        chosen.add(starts[0][1])
    assert chosen == {42, 46}  # Either conflicting logarithmic bin can be visited first.


def partition_rows(groups, stratum="L"):
    return [
        {"partition_group": group, "partition_stratum": stratum, "source_id": f"{group}-one"}
        for group in groups
    ]


def _default_partition_sample():
    rng = random.Random(502)
    for case in range(300):
        rows = []
        for group_index in range(rng.randrange(3, 19)):
            group = f"session-{case}-{group_index}"
            for cadence in range(rng.randrange(1, 5)):
                rows.append(
                    {
                        "partition_group": group,
                        "partition_stratum": rng.choice(("L", "S", "C")),
                        "source_id": f"{group}-{cadence}",
                    }
                )
        yield case, rows


def _default_partition_results():
    results = []
    for case, rows in _default_partition_sample():
        assignments, summary = backgrounds.assign_partitions(rows, salt=case)
        results.append((assignments, summary["repairs"]))
    encoded = json.dumps(results, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest(), sum(len(repairs) for _, repairs in results)


def test_default_partition_assignments_and_repairs_match_baseline():
    # Pin assignments and repairs across the same 300 sets as the 7fa6220 baseline.
    assert _default_partition_results() == (
        "325649d20eeab466f0768663185f322f74c7f4423d377b7aabc7f4279b56bffe",
        498,
    )


def test_partition_repair_uses_largest_custom_partition():
    fractions = {"fit": 0.7, "dev": 0.15, "holdout": 0.15}
    rows = partition_rows(["session-0", "session-2", "session-3"])
    for row in rows:
        assignment, _ = backgrounds.assign_partitions([row], fractions)
        assert assignment[row["partition_group"]] == "fit"
    assignments, summary = backgrounds.assign_partitions(rows, fractions)
    assert set(assignments.values()) == set(fractions)
    assert [repair["partition"] for repair in summary["repairs"]] == ["dev", "holdout"]


def test_partition_repair_preserves_the_only_train_group():
    train, *test = ["session-0", "session-1", "session-6"]
    rows = partition_rows([train, *test])
    initial = {}
    for row in rows:
        assignment, _ = backgrounds.assign_partitions([row])
        initial.update(assignment)
    assert list(initial.values()) == ["train", "test", "test"]

    moved = min(test, key=lambda group: backgrounds._digest(0, group))
    assigned, summary = backgrounds.assign_partitions(rows)
    assert assigned == {**initial, moved: "validation"}
    assert summary["repairs"] == [{"group": moved, "stratum": "L", "partition": "validation"}]


@pytest.mark.parametrize(
    "fractions",
    [
        backgrounds.DEFAULT_FRACTIONS,
        {"fit": 0.55, "dev": 0.20, "holdout": 0.15, "audit": 0.10, "unused": 0.0},
        {"fit": 0.70, "holdout": 0.30},
    ],
)
def test_partition_repair_fills_eligible_random_strata(fractions):
    rng = random.Random(501)
    active = {name for name, fraction in fractions.items() if fraction > 0}
    eligible = 0
    for salt in range(60):
        sizes = {band: rng.randrange(1, 9) for band in ("L", "S", "C", "X")}
        rows = [
            row
            for band, size in sizes.items()
            for row in partition_rows([f"{band}-{i}" for i in range(size)], band)
        ]
        _, summary = backgrounds.assign_partitions(rows, fractions, salt=salt)
        for band, size in sizes.items():
            if size >= len(active):
                eligible += 1
                actual = {
                    name for name, counts in summary["strata"][band].items() if counts["groups"]
                }
                assert actual == active
    assert eligible > 100


def test_assign_partitions():
    sources = [f"session-{i}" for i in range(20_000)]
    rows = partition_rows(sources)
    names, summary = backgrounds.assign_partitions(rows, salt=42)
    assert len(names) == len(sources)
    extended, expanded = backgrounds.assign_partitions(
        [*partition_rows(["new"]), *reversed(rows), rows[0]], salt=42
    )
    assert {key: extended[key] for key in sources} == names
    assert names != backgrounds.assign_partitions(rows, salt=43)[0]
    assert not summary["repairs"] and not expanded["repairs"]
    assert sum(c["plates"] for c in expanded["overall"].values()) == len(sources) + 2
    counts = Counter(names.values())
    for name, fraction in backgrounds.DEFAULT_FRACTIONS.items():
        assert counts[name] / len(names) == pytest.approx(fraction, abs=0.012)
    assert backgrounds.assign_partitions(rows[:2], {"one": 1, "zero": 0})[0] == dict.fromkeys(
        sources[:2], "one"
    )


def test_partition_repair_dominant_stratum_and_warnings(caplog):
    group_names = [f"session-{i}" for i in range(40)]
    baseline, _ = backgrounds.assign_partitions(partition_rows(group_names), salt=32)
    train = sorted(
        (g for g in group_names if baseline[g] == "train"),
        key=lambda g: backgrounds._digest(32, g),
    )[:3]
    rows = partition_rows(train)
    # A large S-band plate count does not outweigh two distinct L-band cadences for the group.
    rows += [{**rows[0], "source_id": "second"}]
    rows += partition_rows(train[:1], "S") * 20
    assigned, stats = backgrounds.assign_partitions(rows, salt=32)
    assert set(assigned.values()) == {"train", "test", "validation"}
    assert [fix["group"] for fix in stats["repairs"]] == train[:2]
    assert stats["strata"]["S"][assigned[train[0]]] == {
        "groups": 0,
        "groups_fraction": 0,
        "cadences": 1,
        "cadences_fraction": 1.0,
        "plates": 20,
        "plates_fraction": 1.0,
    }
    assert "S:" in caplog.text and "plate fraction" in caplog.text
    before, _ = backgrounds.assign_partitions(partition_rows(train[1:]), salt=32)
    assert set(before.values()) == {"train"}
    assert any(before[group] != assigned[group] for group in before)


def test_help_and_import_without_tensorflow():
    help_result = subprocess.run(
        [sys.executable, "-S", str(CLI), "--help"], check=True, capture_output=True, text=True
    )
    assert "--read-timeout-s" in help_result.stdout
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.modules['tensorflow'] = None; import aetherscan.backgrounds",
        ],
        check=True,
        env={**os.environ, "PYTHONPATH": str(CLI.parents[1] / "src")},
    )


def test_partition_group_metadata(catalog, tmp_path):
    manifest = compile_fixture(catalog, tmp_path / "groups")
    assert {shard["partition_group"] for shard in manifest["shards"]} == {"session"}


def test_refuses_bad_timing(catalog, tmp_path, monkeypatch):
    cases = {
        "missing_start": (2, "tstart", None, "tstart"),
        "nan_start": (2, "tstart", np.nan, "tstart"),
        "out_of_order": (2, "tstart", 60000.0, "strictly increasing"),
        "overlap": (2, "tstart", 60000.011, "overlap"),
        "missing_tsamp": (2, "tsamp", None, "tsamp"),
        "inf_tsamp": (2, "tsamp", np.inf, "tsamp"),
        "zero_tsamp": (2, "tsamp", 0, "tsamp"),
        "negative_tsamp": (0, "tsamp", -1, "tsamp"),
        "bad_tsamp": (0, "tsamp", "invalid", "tsamp"),
        "zero_foff": (2, "foff", 0, "frequency grid"),
        "nan_foff": (2, "foff", np.nan, "frequency grid"),
    }
    entries = []
    for name, (index, attr, value, _) in cases.items():
        paths = []
        for observation, original in enumerate(catalog[1]["Alpha"]):
            path = tmp_path / f"{name}_{observation}.h5"
            if observation == index:
                shutil.copyfile(original, path)
                with h5py.File(path, "r+") as hf:
                    attrs = hf["data"].attrs
                    if value is None:
                        del attrs[attr]
                    else:
                        attrs[attr] = value
            else:
                os.link(original, path)
            paths.append(path)
        entries.append((name, "Group", paths))

    source = write_catalog(tmp_path / "timing.csv", entries)

    def unexpected_sampling(*args, **kwargs):
        pytest.fail("an invalid cadence must be refused before sampling")

    monkeypatch.setattr(backgrounds, "_channel_stamps", unexpected_sampling)
    result = compile_fixture(source, tmp_path / "timing")
    assert result["shards"] == []
    skips = {skip["target"]: skip for skip in result["skipped"]}
    for name, (index, _, _, problem) in cases.items():
        assert skips[name]["reason"] == "invalid_observation"
        assert f"{name}_{index}.h5" in skips[name]["detail"]
        assert problem in skips[name]["detail"]
    out_of_order = skips["out_of_order"]["detail"]
    assert "out_of_order_1.h5" in out_of_order and "start MJD 60000.0" in out_of_order
    assert f"previous end MJD {60000.01 + (ROWS + 1) * 18 / 86400}" in out_of_order


def test_no_stamps_does_not_publish(catalog, tmp_path):
    manifest = compile_fixture(
        catalog, tmp_path / "no-stamps", random_per_channel=0, hit_threshold=1e9
    )
    assert manifest["shards"] == []
    assert {item["target"] for item in manifest["skipped"] if item["reason"] == "no_stamps"} == {
        "Alpha",
        "Beta",
    }


@pytest.mark.parametrize("gap_s", [400, 576])
def test_overlap_uses_full_observation_duration(catalog, tmp_path, gap_s):
    paths = catalog[1]["Alpha"].copy()
    for obs in (0, 1):
        path = tmp_path / f"timing_{obs}.h5"
        with h5py.File(paths[obs], "r") as original, h5py.File(path, "w") as output:
            data = original["data"]
            power = data[:] if obs else np.concatenate([data[:], data[:]], axis=0)
            copied = output.create_dataset("data", data=power, chunks=data.chunks)
            copied.attrs.update(data.attrs)
            if obs:
                copied.attrs["tstart"] = 60000.0 + gap_s / 86400
        paths[obs] = path

    source = write_catalog(tmp_path / "full-duration.csv", [("Alpha", "G", paths)])
    out = tmp_path / "full-duration"
    manifest = compile_fixture(source, out)
    if gap_s == 400:
        assert not manifest["shards"]
        (skip,) = manifest["skipped"]
        assert skip["reason"] == "invalid_observation"
        assert str(paths[0]) in skip["detail"] and str(paths[1]) in skip["detail"]
        assert f"start MJD {60000.0 + 400 / 86400}" in skip["detail"]
        assert f"end MJD {60000.0 + 576 / 86400}" in skip["detail"]
    else:
        (shard,) = manifest["shards"]
        array = np.load(out / shard["npy"], mmap_mode="r")
        assert len(array) > 0 and array.shape[1:] == (6, ROWS, STAMP)


def _timed_observations(spans):
    return [
        (f"obs-{i}.h5", {"tstart": 60000.0 + offset / 86400, "tsamp": 1}, (duration, 1, WIDTH))
        for i, (offset, duration) in enumerate(spans)
    ]


def test_long_file_spanning_later_observations_is_refused():
    from aetherscan.preprocessing import CadenceSkipError  # noqa: PLC0415

    # A file long enough to reach past its successor is caught at the successor.
    with pytest.raises(CadenceSkipError) as exc:
        backgrounds._observation_starts(_timed_observations([(0, 600), (400, 100), (800, 100)]))
    assert exc.value.reason == "invalid_observation"
    assert "obs-1.h5: observation overlaps obs-0.h5" in str(exc.value)
    assert f"end MJD {60000.0 + 600 / 86400}" in str(exc.value)


def test_accepted_start_times_never_overlap_any_earlier_file():
    from aetherscan.preprocessing import CadenceSkipError  # noqa: PLC0415

    # The rule compares each file with its predecessor only. That is complete: whenever a
    # sequence is accepted, every start is at or after EVERY earlier end.
    rng = np.random.default_rng(501)
    accepted = 0
    for _ in range(400):
        durations = rng.integers(1, 900, 6)
        offsets = np.concatenate([[0], np.cumsum(rng.integers(1, 1200, 5))])
        spans = list(zip(offsets.tolist(), durations.tolist(), strict=True))
        try:
            backgrounds._observation_starts(_timed_observations(spans))
        except CadenceSkipError:
            continue
        accepted += 1
        ends = np.maximum.accumulate(offsets + durations)
        assert np.all(offsets[1:] >= ends[:-1])
    assert 25 <= accepted <= 65


def test_compiler_refuses_non_six_observation_config(tmp_path):
    from aetherscan.config import get_config  # noqa: PLC0415

    get_config().inference.cadence_expected_obs = 5
    out = tmp_path / "must-not-start"
    with pytest.raises(
        ValueError, match=r"requires exactly 6 observations.*cadence_expected_obs is 5"
    ):
        compile_fixture((tmp_path / "unread.csv", {}), out)
    assert not out.exists()


@pytest.mark.parametrize("keep_usable", [True, False])
def test_counts_unusable_plates(catalog, tmp_path, monkeypatch, keep_usable):
    source = write_catalog(tmp_path / "pixels.csv", [("Alpha", "G", catalog[1]["Alpha"])])
    out = tmp_path / "pixels"
    starts = np.arange(5 if keep_usable else 4) * 128

    class Draws:
        def choice(self, width, count, *, replace):
            assert not replace
            return np.array([0]) if width == 2 else starts + STAMP // 2

    monkeypatch.setattr(backgrounds, "_seeded_rng", lambda *args: Draws())
    read_stamp = backgrounds._read_stamp

    def corrupt_stamp(read, paths, raw, start, stop, base, time_bins):
        stamp = read_stamp(read, paths, raw, start, stop, base, time_bins)
        if start == starts[0]:
            stamp[5, -1, -1] = np.nan
        elif start == starts[1]:
            stamp[5, -1, -1] = -1
        elif start == starts[2]:
            stamp[5] = 0
        elif start == starts[3]:
            stamp[5] = 1
        return stamp

    monkeypatch.setattr(backgrounds, "_read_stamp", corrupt_stamp)
    options = {"channels_per_cadence": 1, "random_per_channel": len(starts), "hits_per_channel": 0}
    manifest = compile_fixture(source, out, **options)
    expected = dict.fromkeys(("finite", "non_negative", "no_zero_observation", "noise_std"), 1)
    assert manifest["rejected_plates"] == expected
    assert manifest["plate_checks"] == {
        "version": 1,
        "checks": [
            "finite",
            "non_negative",
            "no_zero_observation",
            "noise_std",
            "start_times",
            "tsamp",
            "foff",
        ],
    }
    assert json.loads((out / "manifest.json").read_text())["rejected_plates"] == expected
    if keep_usable:
        (shard,) = manifest["shards"]
        assert shard["rejected_plates"] == expected
        assert shard["counts"] == {"random": 1, "hit": 0}
        arrays, rows = backgrounds.load_background_shards(out)
        assert len(arrays[0]) == 1 and rows.start_fine_channel.tolist() == [starts[4]]
        (out / shard["csv"]).write_text("corrupt")
        rebuilt = compile_fixture(source, out, **options)
        assert rebuilt["rejected_plates"] == expected and rebuilt["shards"] == manifest["shards"]
    else:
        assert not manifest["shards"] and not list(out.glob("backgrounds_*.npy"))
        (skip,) = manifest["skipped"]
        assert skip["reason"] == "no_stamps" and skip["rejected_plates"] == expected
        assert f"rejected_plates={expected}" in skip["detail"]


@pytest.mark.parametrize("tool_version", [2, 3])
def test_resume_refuses_earlier_manifest(catalog, tmp_path, tool_version):
    out = tmp_path / "earlier"
    out.mkdir()
    path = out / "manifest.json"
    record = {"tool_version": tool_version, "complete": True, "shards": []}
    if tool_version == 3:
        record["plate_checks"] = {
            "version": 1,
            "checks": [
                "finite",
                "non_negative",
                "no_zero_observation",
                "noise_std",
                "start_times",
                "tsamp",
                "foff",
            ],
        }
    original = json.dumps(record)
    path.write_text(original)
    with pytest.raises(ValueError, match="earlier compiler.*new output directory"):
        compile_fixture(catalog, out)
    assert path.read_text() == original


def write_catalog(path, cadences):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "Target",
                "Session",
                "Band",
                "Cadence ID",
                "Frequency",
                ".h5 path",
                "Epoch",
                "Receiver",
            ]
        )
        for index, (target, group, paths) in enumerate(cadences):
            for h5_path in paths:
                writer.writerow([target, "session", "L", index, 1400, h5_path, group, "r1"])
    return path, {}


def test_compiler_validates_catalog_and_group_columns(tmp_path):
    from aetherscan.config import get_config  # noqa: PLC0415

    catalog = tmp_path / "missing-column.csv"
    config = get_config()
    config.inference.cadence_group_by_cols.remove("Target")
    catalog.write_text("Session,Band,Cadence ID,Frequency,.h5 path\n")
    with pytest.raises(ValueError, match=r"missing-column\.csv.*missing columns: Target"):
        compile_fixture((catalog, {}), tmp_path / "missing")

    catalog.write_text("Target,Session,Band,Cadence ID,Frequency,.h5 path\n")
    with pytest.raises(ValueError, match=r"missing-column\.csv.*group.*Target"):
        compile_fixture((catalog, {}), tmp_path / "missing-key")


def test_target_exclusion_precedes_group_for_aliases(catalog, tmp_path):
    paths = catalog[1]["Alpha"]
    source = write_catalog(tmp_path / "aliases.csv", [("Alias", "G", paths), ("Alpha", "G", paths)])
    manifest = compile_fixture(
        source,
        tmp_path / "aliases",
        partition_by="Epoch",
        exclude_targets=["Alpha"],
        exclude_groups=["G"],
    )
    assert [(skip["target"], skip["reason"]) for skip in manifest["skipped"]] == [
        ("Alias", "excluded_target"),
        ("Alpha", "duplicate_source"),
    ]


def test_symlink_cannot_hide_cross_partition_file(catalog, tmp_path):
    original = catalog[1]["Alpha"][0]
    alias = tmp_path / "alias.h5"
    alias.symlink_to(original)
    source = write_catalog(
        tmp_path / "symlink.csv",
        [
            ("A", "G1", catalog[1]["Alpha"]),
            ("B", "G2", [alias, *catalog[1]["Beta"][1:]]),
        ],
    )
    with pytest.raises(ValueError) as exc:
        compile_fixture(source, tmp_path / "symlink", partition_by="Epoch")
    assert (
        str(exc.value).splitlines()[-1]
        == f"{original.resolve()} (via {original} for G1, {alias} for G2)"
    )


def test_two_dimensional_dataset_is_invalid_at_reader_and_compile(catalog, tmp_path):
    from aetherscan.preprocessing import CadenceSkipError  # noqa: PLC0415

    path = tmp_path / "2d.h5"
    with h5py.File(path, "w") as hf:
        data = hf.create_dataset("data", shape=(ROWS, WIDTH), dtype="f4")
        data.attrs.update(tstart=60000.0, tsamp=18.0)
    args = {"read_retries": 0, "read_timeout_s": 2}
    with backgrounds._observation_reader(args, CadenceSkipError) as read:
        for selection in (None, (ROWS, 0, WIDTH)):
            with pytest.raises(CadenceSkipError, match="2d.h5") as exc:
                read(str(path), selection)
            assert exc.value.reason == "invalid_observation"

    paths = [path, *catalog[1]["Alpha"][1:]]
    source = write_catalog(tmp_path / "malformed.csv", [("A", "G", paths)])
    manifest = compile_fixture(source, tmp_path / "malformed", max_consecutive_read_failures=1)
    (skip,) = manifest["skipped"]
    assert skip["reason"] == "invalid_observation" and path.name in skip["detail"]


def test_manifest_interval_and_kill_before_checkpoint(catalog, tmp_path, monkeypatch):
    source = write_catalog(
        tmp_path / "kill.csv", [(name, name, catalog[1][name]) for name in ("Alpha", "Beta")]
    )
    options = {"cadences_per_band": 2, "manifest_interval_s": 3600}
    writes = []
    write = backgrounds._write_manifest

    def track(path, manifest):
        writes.append((len(manifest["shards"]), manifest["complete"]))
        write(path, manifest)

    monkeypatch.setattr(backgrounds, "_write_manifest", track)
    reference_dir, killed_dir = tmp_path / "reference", tmp_path / "killed"
    reference = compile_fixture(source, reference_dir, **options)
    assert writes == [(0, False), (2, True)]

    publish = backgrounds._publish_shard

    def fail_second(shard, scratch, out_dir):
        if shard["source_id"] == reference["shards"][1]["source_id"]:
            raise OSError("simulated publication failure")
        publish(shard, scratch, out_dir)

    error_dir = tmp_path / "error"
    with monkeypatch.context() as patch:
        patch.setattr(backgrounds, "_publish_shard", fail_second)
        with pytest.raises(OSError, match="simulated publication failure"):
            compile_fixture(source, error_dir, **options)
    checkpoint = json.loads((error_dir / "manifest.json").read_text())
    assert checkpoint["shards"] == reference["shards"][:1]
    assert checkpoint["cadences_examined"] == 1 and not checkpoint["complete"]

    # A forked child inherits this process's imports, so it needs neither the source path
    # nor its own TensorFlow. It dies by SIGKILL right after publishing its first shard,
    # before any manifest checkpoint.
    def compile_then_die():
        def kill_after_publish(*args):
            publish(*args)
            os.kill(os.getpid(), signal.SIGKILL)

        backgrounds._publish_shard = kill_after_publish
        backgrounds.compile_backgrounds(
            str(source[0]),
            str(killed_dir),
            cadences_per_band=2,
            channels_per_cadence=2,
            random_per_channel=3,
            hits_per_channel=2,
            seed=17,
            workers=1,
            manifest_interval_s=3600,
        )

    child = multiprocessing.get_context("fork").Process(target=compile_then_die)
    child.start()
    child.join(120)
    assert child.exitcode == -signal.SIGKILL
    checkpoint = json.loads((killed_dir / "manifest.json").read_text())
    assert not checkpoint["complete"] and checkpoint["shards"] == []
    (uncheckpointed,) = killed_dir.glob("backgrounds_*.npy")
    original_inode = uncheckpointed.stat().st_ino
    assert uncheckpointed.read_bytes() == (reference_dir / uncheckpointed.name).read_bytes()
    resumed = compile_fixture(source, killed_dir, **options, workers=1)
    assert resumed["complete"] and resumed["shards"] == reference["shards"]
    assert uncheckpointed.stat().st_ino != original_inode
    for shard in resumed["shards"]:
        for key in ("npy", "csv"):
            name = shard[key]
            assert (killed_dir / name).read_bytes() == (reference_dir / name).read_bytes()


def test_shared_files_round_robin_and_duplicate(catalog, tmp_path):
    a, b = catalog[1]["Alpha"], catalog[1]["Beta"]
    # Use a new set of paths for G2, which has no observations in common with G1.
    other = [tmp_path / f"other{i}.h5" for i in range(6)]
    for src, dst in zip(a, other, strict=True):
        os.link(src, dst)
    shared = a[:4] + b[4:]
    entries = [("A", "G1", a), ("Alias", "G1", a), ("Sliding", "G1", shared), ("B", "G2", other)]
    source = write_catalog(tmp_path / "shared.csv", entries)
    options = {"partition_by": "Epoch", "stratify_by": "Receiver", "cadences_per_band": 2}
    manifest = compile_fixture(source, tmp_path / "two", **options)
    assert {s["partition_group"] for s in manifest["shards"]} == {"G1", "G2"}
    assert [skip["reason"] for skip in manifest["skipped"]] == ["duplicate_source"]

    out = tmp_path / "all"
    manifest = compile_fixture(source, out, **{**options, "cadences_per_band": 3})
    assert len(manifest["shards"]) == 3
    _, table = backgrounds.load_background_shards(out)
    assert set(table.partition_stratum) == {"r1"}
    assignments, _ = backgrounds.assign_partitions(table, salt=3)
    valid = table.set_index("target").partition_group
    assert {assignments[group] for group in valid.loc[["A", "Sliding"]]} == {assignments["G1"]}

    bad = write_catalog(tmp_path / "bad.csv", [("A", "G1", a), ("Sliding", "G2", shared)])
    with pytest.raises(ValueError, match="multiple Epoch partition groups") as conflict:
        compile_fixture(bad, tmp_path / "conflict", **options)
    assert all(str(path) in str(conflict.value) for path in a[:4])


def test_unmatched_exclusion_only_opens_sampled_cadences(catalog, tmp_path, caplog, monkeypatch):
    entries = []
    for cadence in range(24):
        paths = []
        for observation, original in enumerate(catalog[1]["Alpha"]):
            path = tmp_path / f"sample_{cadence}_{observation}.h5"
            os.link(original, path)
            paths.append(path)
        entries.append((f"Target {cadence}", f"Group {cadence}", paths))
    source = write_catalog(tmp_path / "many.csv", entries)
    opens = Counter()
    original_reader = backgrounds._observation_reader

    @contextmanager
    def watch_opens(*args):
        with original_reader(*args) as read:

            def tracked(path, selection=None):
                opens[Path(path)] += 1
                return read(path, selection)

            yield tracked

    monkeypatch.setattr(backgrounds, "_observation_reader", watch_opens)
    out = tmp_path / "limited"
    result = compile_fixture(
        source,
        out,
        exclude_targets=["Not Found"],
        channels_per_cadence=1,
        random_per_channel=0,
        hits_per_channel=1,
    )
    (shard,) = result["shards"]
    sampled_paths = {target: paths for target, _, paths in entries}[shard["target"]]
    assert opens == Counter(dict.fromkeys(sampled_paths, 2))  # Each header and one coarse channel.
    assert result["complete"] and result["cadences_examined"] == 1
    persisted = json.loads((out / "manifest.json").read_text())
    assert persisted["complete"]
    assert persisted["unmatched_exclusions"]["targets"] == ["Not Found"]
    assert persisted["exclusion_match_scope"]["targets"] == (
        "catalog targets and headers of cadences examined for sampling"
    )
    assert "Not Found" in caplog.text
    assert (
        "matched no catalog target and no header among the 1 cadence examined for sampling"
        in caplog.text
    )

    # A current manifest interrupted after shard publication can finalize with zero opens.
    persisted["complete"] = False
    del persisted["exclusion_match_scope"]
    (out / "manifest.json").write_text(json.dumps(persisted))
    opens.clear()
    options = {
        "exclude_targets": ["Not Found"],
        "channels_per_cadence": 1,
        "random_per_channel": 0,
        "hits_per_channel": 1,
    }
    resumed = compile_fixture(source, out, **options)
    assert resumed["complete"] and resumed["cadences_examined"] == 1
    assert resumed["shards"] == result["shards"] and not opens


def test_excluded_names_alias_header_and_group(catalog, tmp_path, caplog, monkeypatch):
    a, b = catalog[1]["Alpha"], catalog[1]["Beta"]
    sky = [tmp_path / f"sky{i}.h5" for i in range(6)]
    for src, dst in zip(a, sky, strict=True):
        os.link(src, dst)
    with h5py.File(sky[3], "r+") as hf:
        hf["data"].attrs["source_name"] = np.bytes_("PSR 05-21")
    with h5py.File(catalog[1]["Mismatch"][5], "r+") as hf:
        hf["data"].attrs["source_name"] = "Audit Only"
    entries = [
        ("HIP 13402", "ignore", b),
        ("Alias", "ignore", b),
        ("Sky", "keep", sky),
        ("Bright", "Drop_Me", catalog[1]["Mismatch"]),
    ]
    source = write_catalog(tmp_path / "exclusions.csv", entries)
    header_reads = Counter()
    original_reader = backgrounds._observation_reader

    @contextmanager
    def watch_headers(*args):
        with original_reader(*args) as read:

            def tracked(path, selection=None):
                if selection is None:
                    header_reads[Path(path)] += 1
                return read(path, selection)

            yield tracked

    monkeypatch.setattr(backgrounds, "_observation_reader", watch_headers)
    result = compile_fixture(
        source,
        tmp_path / "excluded",
        partition_by="Epoch",
        exclude_targets=["hip_134-02", "psr0521", "Audit-Only", "Not Found"],
        exclude_groups=["  DROP_ME  ", "absent"],
    )
    assert result["shards"] == []
    assert {item["target"]: item["reason"] for item in result["skipped"]} == {
        "HIP 13402": "excluded_target",
        "Alias": "duplicate_source",
        "Sky": "excluded_target",
        "Bright": "excluded_group",
    }
    assert result["unmatched_exclusions"] == {
        "targets": ["Audit-Only", "Not Found"],
        "groups": ["absent"],
    }
    assert "Not Found" in caplog.text and "absent" in caplog.text
    assert header_reads == Counter(dict.fromkeys(sky, 1))
    assert result["cadences_examined"] == 1


@pytest.mark.parametrize("coarse_count", [1, 2])
def test_hits_match_production_extraction(coarse_count, tmp_path):
    from aetherscan.config import get_config  # noqa: PLC0415
    from aetherscan.preprocessing import CadenceGroup, DataPreprocessor  # noqa: PLC0415

    rng = np.random.default_rng(13)
    paths = []
    tstart = 60000.0
    for obs in range(6):
        path = tmp_path / f"obs{obs}.h5"
        paths.append(str(path))
        raw = rng.normal(20, 1, (ROWS, 1, coarse_count * WIDTH)).astype(np.float32)
        if obs % 2 == 0:
            positions = [900, 6000] if coarse_count == 1 else [900, 6000, WIDTH + 800]
            raw[:, 0, positions] = 200 + obs
        with h5py.File(path, "w") as hf:
            data = hf.create_dataset("data", data=raw, chunks=(1, 1, WIDTH))
            data.attrs.update(nfpc=WIDTH, fch1=1400.0, foff=0.0001, tsamp=18.0, tstart=tstart)
        tstart += ROWS * 18.0 / 86400
    source = write_catalog(tmp_path / "parity.csv", [("Hit", "group", paths)])

    config = get_config()
    config.inference.bandpass_method = "pfb" if coarse_count == 1 else "spline"
    config.inference.detection_step_size = 256
    config.inference.stat_threshold = 512
    config.inference.overlap_search = False
    config.inference.store_downsampled_stamps = False
    preprocessor = DataPreprocessor.__new__(DataPreprocessor)
    preprocessor.config, preprocessor.db = config, Mock()
    preprocessor._ed_pool, preprocessor._extracted_this_run = None, set()
    group = CadenceGroup(("Hit", "session", "L", "0", "1400"), paths, str(source[0]), 6, True)
    production = preprocessor._process_cadence(group, str(tmp_path / "production.npy"))
    production_starts = json.loads(Path(production.metadata_path).read_text())["stamp_starts"]

    out = tmp_path / "compiled"
    compile_fixture(source, out, random_per_channel=0, channels_per_cadence=8)
    arrays, rows = backgrounds.load_background_shards(out)
    expected = [3840] if coarse_count == 1 else [3840, 6912]
    assert production_starts == list(rows.start_fine_channel) == expected
    assert list(rows.hit_window_start) == [start + STAMP // 2 for start in expected]
    assert set(rows.foff_hz) == {100}
    if coarse_count == 2:
        assert rows.k2_windows.iloc[1] < rows.k2_windows.iloc[0]
    np.testing.assert_array_equal(arrays[0], np.load(production.npy_path))


def test_retries_and_outage_resume(catalog, tmp_path, monkeypatch):
    source = write_catalog(
        tmp_path / "outage.csv",
        [(letter, letter, [tmp_path / f"{letter}_{i}.h5" for i in range(6)]) for letter in "AB"],
    )
    out = tmp_path / "outage"
    opened = []

    base_popen = subprocess.Popen

    def track(command, *args, **kwargs):
        if "_h5_reader" in " ".join(command):
            opened.append(command)
        return base_popen(command, *args, **kwargs)

    monkeypatch.setattr(backgrounds.subprocess, "Popen", track)
    options = {"cadences_per_band": 2, "read_retries": 1, "max_consecutive_read_failures": 2}
    with pytest.raises(ValueError, match="2 consecutive cadence read failures"):
        compile_fixture(source, out, **options)
    manifest = json.loads((out / "manifest.json").read_text())
    assert not manifest["complete"] and not manifest["skipped"]
    assert len(opened) == 4  # Each missing file got a fresh process for its retry.
    final = compile_fixture(source, tmp_path / "final-errors", read_retries=0)
    assert len(final["skipped"]) == 2
    assert all(
        skip["reason"] == "read_error" and skip["path"] and skip["detail"]
        for skip in final["skipped"]
    )

    for letter in "AB":
        for i, path in enumerate(catalog[1]["Alpha"]):
            os.link(path, tmp_path / f"{letter}_{i}.h5")
    resumed = compile_fixture(source, out, **options, workers=1)
    reference = compile_fixture(source, tmp_path / "reference", **options, workers=2)
    assert resumed["shards"] == reference["shards"]
    assert len(resumed["shards"]) == 2


@pytest.mark.parametrize("outcome", ["result", "OSError", "ValueError"])
def test_abandoned_reader_exits_quietly(tmp_path, outcome):
    path = tmp_path / "observation.h5"
    with h5py.File(path, "w") as hf:
        hf.create_dataset("data", shape=(1, 1, 4), dtype="f4")
    program = """
import sys
import h5py
from aetherscan import backgrounds

open_file = h5py.File
def wait_for_peer_to_close(*args, **kwargs):
    print("read in flight", flush=True)
    sys.stdin.buffer.read(1)
    if sys.argv[2] == "OSError":
        raise OSError("simulated read error")
    if sys.argv[2] == "ValueError":
        raise ValueError("simulated invalid observation")
    return open_file(*args, **kwargs)

h5py.File = wait_for_peer_to_close
backgrounds._h5_reader(int(sys.argv[1]))
"""
    parent, peer = socket.socketpair()
    with parent, peer, Connection(parent.detach()) as conn:
        fd = peer.fileno()
        with subprocess.Popen(
            [sys.executable, "-c", program, str(fd), outcome],
            pass_fds=(fd,),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env={**os.environ, "PYTHONPATH": str(CLI.parents[1] / "src")},
        ) as child:
            peer.close()
            try:
                assert conn.poll(15) and conn.recv() is None
                conn.send((str(path), None))
                assert select([child.stdout], [], [], 10)[0]
                assert child.stdout.readline() == b"read in flight\n"
                conn.close()
                _, stderr = child.communicate(input=b"\n", timeout=10)
                assert child.returncode == 0, stderr.decode()
                assert stderr == b""
            finally:
                if child.poll() is None:
                    child.kill()
                    child.communicate(timeout=10)


def test_reader_crash_before_ready_retried_then_skipped(catalog, tmp_path, monkeypatch, caplog):
    source = write_catalog(tmp_path / "crash.csv", [("A", "G", catalog[1]["Alpha"])])
    out = tmp_path / "crash"
    opened = []
    base_popen = subprocess.Popen

    def crash(command, *args, **kwargs):
        if "_h5_reader" in " ".join(command):
            opened.append(command)
            command = [sys.executable, "-c", "raise SystemExit(3)"]
        return base_popen(command, *args, **kwargs)

    monkeypatch.setattr(backgrounds.subprocess, "Popen", crash)
    caplog.set_level("WARNING", logger="aetherscan.backgrounds")
    result = compile_fixture(source, out, read_retries=2)
    assert not result["shards"] and len(opened) == 3
    # Every attempt but the last says that it failed and that another follows.
    retries = [r.getMessage() for r in caplog.records if "HDF5 read attempt" in r.getMessage()]
    assert [message.split(" for ")[0] for message in retries] == [
        "HDF5 read attempt 1/3",
        "HDF5 read attempt 2/3",
    ]
    (skip,) = result["skipped"]
    assert skip["reason"] == "reader_crashed"
    assert skip["path"] == str(catalog[1]["Alpha"][0])
    assert "closed" in skip["detail"]


def _tiny_compile(root, shards):
    """A completed compile with one two-row shard per name; only what the loader reads."""
    manifest = {"complete": True, "tool_version": backgrounds.TOOL_VERSION, "shards": []}
    for number in range(shards):
        name = f"shard_{number:03d}"
        np.save(root / f"{name}.npy", np.full((2, 3), number, dtype=np.float32))
        (root / f"{name}.csv").write_text(
            f"plate_id,source_id\n{number}a,{name}\n{number}b,{name}\n"
        )
        manifest["shards"].append({"npy": f"{name}.npy", "csv": f"{name}.csv"})
    (root / "manifest.json").write_text(json.dumps(manifest))


def test_load_background_shards_keeps_no_shard_open(tmp_path, monkeypatch):
    """#552: a live memory map holds a file descriptor, and a full compile has more shards
    than a process may have files open; the loader's arrays are opened when they are used."""
    _tiny_compile(tmp_path, 5)
    opened, most = [], [0]
    load = np.load

    def tracking(path, *args, **kwargs):
        array = load(path, *args, **kwargs)
        opened[:] = [alive for alive in opened if alive() is not None]
        opened.append(ref(array))
        most[0] = max(most[0], len(opened))
        return array

    monkeypatch.setattr(np, "load", tracking)
    arrays, table = backgrounds.load_background_shards(tmp_path)
    assert most[0] == 1, "the row-count check opens the shards one after another"
    assert [alive() for alive in opened] == [None], "nothing is left open by the loader"
    assert len(arrays) == 5 and len(table) == 10
    assert table.plate_id.tolist()[:4] == ["0a", "0b", "1a", "1b"]

    third = arrays[2]
    assert isinstance(third, np.memmap) and not third.flags.writeable
    np.testing.assert_array_equal(third, np.full((2, 3), 2, dtype=np.float32))
    np.testing.assert_array_equal(arrays[-1], np.full((2, 3), 4, dtype=np.float32))
    assert [int(array[0, 0]) for array in arrays] == [0, 1, 2, 3, 4]
    assert [int(array[0, 0]) for array in arrays[1:3]] == [1, 2]
    with pytest.raises(IndexError):
        arrays[5]
    assert arrays[1] is not arrays[1], "every index is a fresh map"
    with pytest.raises(TypeError, match="membership is not defined"):
        third in arrays  # noqa: B015
    del third
    assert all(alive() is None for alive in opened), "a map lives only as long as its user holds it"


def test_loaded_shards_survive_a_change_of_working_directory(tmp_path, monkeypatch):
    compile_dir = tmp_path / "compile"
    compile_dir.mkdir()
    _tiny_compile(compile_dir, 2)
    monkeypatch.chdir(tmp_path)
    arrays, _ = backgrounds.load_background_shards("compile")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    np.testing.assert_array_equal(arrays[1], np.full((2, 3), 1, dtype=np.float32))


def test_a_shard_replaced_after_loading_is_refused_when_opened(tmp_path):
    """Rows are matched to the metadata table by position, so a shard that no longer has
    the rows it was loaded with must not be read as if nothing had happened."""
    _tiny_compile(tmp_path, 3)
    arrays, _ = backgrounds.load_background_shards(tmp_path)
    np.save(tmp_path / "shard_001.npy", np.zeros((3, 3), dtype=np.float32))
    np.testing.assert_array_equal(arrays[0], np.zeros((2, 3), dtype=np.float32))
    with pytest.raises(
        ValueError, match=r"shard_001\.npy has a row count of 3 where the loaded compile had 2"
    ):
        arrays[1]
    with pytest.raises(ValueError, match="changed while it was in use"):
        list(arrays)
    assert len(arrays[2]) == 2


def test_a_refused_shard_is_not_kept_open_by_its_exception(tmp_path, monkeypatch):
    _tiny_compile(tmp_path, 2)
    arrays, _ = backgrounds.load_background_shards(tmp_path)
    np.save(tmp_path / "shard_000.npy", np.zeros((1, 3), dtype=np.float32))
    opened = []
    load = np.load

    def tracking(path, *args, **kwargs):
        array = load(path, *args, **kwargs)
        opened.append(ref(array))
        return array

    monkeypatch.setattr(np, "load", tracking)
    with pytest.raises(ValueError) as kept:
        arrays[0]
    assert kept.value.__traceback__ is not None, "the traceback and its frames are still held"
    assert [alive() for alive in opened] == [None]


@pytest.mark.parametrize("delta", [-1, 1])
def test_load_background_shards_refuses_other_tool_versions(tmp_path, delta):
    expected = backgrounds.TOOL_VERSION
    recorded = expected + delta
    manifest = {"complete": True, "tool_version": recorded, "shards": []}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError) as exc:
        backgrounds.load_background_shards(tmp_path)
    message = str(exc.value)
    assert str(tmp_path) in message
    assert f"has tool version {recorded}" in message
    assert f"requires tool version {expected}" in message


def test_resume_rebuilds_corrupt_artifacts_only(catalog, tmp_path, monkeypatch):
    source = write_catalog(
        tmp_path / "checksums.csv", [(name, name, catalog[1][name]) for name in ("Alpha", "Beta")]
    )
    out = tmp_path / "checksums"
    flushed = []
    original_fsync = os.fsync

    def sync(fd):
        flushed.append(os.fstat(fd).st_ino)
        original_fsync(fd)

    monkeypatch.setattr(backgrounds.os, "fsync", sync)
    result = compile_fixture(source, out, cadences_per_band=2)
    broken, good = result["shards"]
    flushed_files = [out / name for shard in result["shards"] for name in shard["sha256"]]
    assert all(path.stat().st_ino in flushed for path in [out, *flushed_files])
    good_mtimes = {name: (out / name).stat().st_mtime_ns for name in good["sha256"]}
    (out / broken["npy"]).write_bytes(b"corrupt")
    resumed = compile_fixture(source, out, cadences_per_band=2, workers=1)
    assert resumed["shards"] == result["shards"]
    for name, digest in broken["sha256"].items():
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest
    (out / broken["csv"]).unlink()
    assert compile_fixture(source, out, cadences_per_band=2)["shards"] == result["shards"]
    assert {name: (out / name).stat().st_mtime_ns for name in good_mtimes} == good_mtimes


def test_random_center_can_cross_coarse_boundary_and_no_stamps_leaves_quota(
    catalog, tmp_path, monkeypatch
):
    entries = [(name, "G", catalog[1][name]) for name in ("Alpha", "Beta")]
    source = write_catalog(tmp_path / "edges.csv", entries)
    source_ids = {name: backgrounds._digest(list(map(str, paths))) for name, _, paths in entries}
    first = min(source_ids, key=lambda name: backgrounds._digest(17, "L", source_ids[name]))

    class Draws:
        def __init__(self, only_out_of_bounds):
            self.only_out_of_bounds = only_out_of_bounds

        def choice(self, width, count, *, replace):
            assert not replace
            if width == 2:
                assert count == 1
                return np.array([0])
            return np.array([0, 1 if self.only_out_of_bounds else WIDTH - 1])

    monkeypatch.setattr(
        backgrounds, "_seeded_rng", lambda seed, source: Draws(source == source_ids[first])
    )
    out = tmp_path / "edges"
    result = compile_fixture(
        source, out, channels_per_cadence=1, random_per_channel=2, hits_per_channel=0
    )
    assert [(skip["target"], skip["reason"]) for skip in result["skipped"]] == [
        (first, "no_stamps")
    ]
    arrays, table = backgrounds.load_background_shards(out)
    row = table.iloc[0]
    start = WIDTH - 1 - STAMP // 2
    assert len(table) == 1 and row.start_fine_channel == start
    assert row.k2_windows < 30 and row.near_edge
    with h5py.File(catalog[1][row.target][0], "r") as hf:
        np.testing.assert_array_equal(arrays[0][0, 0], hf["data"][:ROWS, 0, start : start + STAMP])
