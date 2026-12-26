"""Synthetic HDF5 and catalog coverage for the background compiler."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import h5py
import hdf5plugin
import numpy as np
import pytest

from aetherscan import backgrounds
from aetherscan.pfb import equalize_passband, gen_coarse_channel_response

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
        "seed": 17,
    }
    options.update(overrides)
    return backgrounds.compile_backgrounds(catalog[0], out_dir, **options)


def test_compile_round_trip(catalog, tmp_path):
    from aetherscan.preprocessing import _remove_dc_spike, _sliding_normality_k2  # noqa: PLC0415

    out = tmp_path / "out"
    manifest = compile_fixture(catalog, out)
    arrays, metadata = backgrounds.load_background_shards(out)

    assert manifest["catalog_sha256"] == hashlib.sha256(catalog[0].read_bytes()).hexdigest()
    assert manifest["counts"] == {"L": {"random": 6, "hit": 2}, "S": {"random": 6, "hit": 2}}
    assert {item["target"]: item["reason"] for item in manifest["skipped"]} == {
        "Short": "short_observation",
        "Mismatch": "grid_mismatch",
        "Flagged": "observation_count",
        "Unresolved": "unresolved_channelisation",
        "Timeout": "read_timeout",
    }
    assert len(arrays) == 2
    assert len(set(metadata.plate_id)) == len(metadata) == 16
    assert metadata.groupby("target").source_id.nunique().to_dict() == {"Alpha": 1, "Beta": 1}
    for shard, array in zip(manifest["shards"], arrays, strict=True):
        assert isinstance(array, np.memmap)
        assert not array.flags.writeable
        assert array.shape == (8, 6, ROWS, STAMP)
        assert array.dtype == np.float32
        for filename, digest in shard["sha256"].items():
            assert hashlib.sha256((out / filename).read_bytes()).hexdigest() == digest
        all_stats = {}
        with (out / shard["csv"]).open(newline="") as stream:
            for stamp, row in zip(array, csv.DictReader(stream), strict=True):
                start = int(row["start_fine_channel"])
                coarse = int(row["coarse_channel"])
                assert coarse * WIDTH <= start <= (coarse + 1) * WIDTH - STAMP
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
                        stamp[obs], raw[:, start - base : start - base + STAMP]
                    )
                    if (coarse, obs) not in all_stats:
                        _remove_dc_spike(raw, WIDTH, 1)
                        adjusted = equalize_passband(raw, gen_coarse_channel_response(WIDTH, 2, 12))
                        all_stats[coarse, obs] = _sliding_normality_k2(adjusted, 256, 128)
                    offsets = np.arange(len(all_stats[coarse, obs])) * 128 + base
                    inside = (offsets >= start) & (offsets + 256 <= start + STAMP)
                    stats.append(np.nanmax(all_stats[coarse, obs][inside]))
                assert len(json.loads(row["noise_std"])) == 6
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


def test_seed_exclusions_and_resume(catalog, tmp_path, monkeypatch):
    exclusions = tmp_path / "exclude.txt"
    exclusions.write_text("Mismatch\n")
    options = {
        "cadences_per_band": 2,
        "exclude_targets": ["Beta"],
        "exclude_targets_file": exclusions,
    }
    reference_dir, resumed_dir, different_dir = [tmp_path / name for name in "abc"]
    # Give L band two good cadences so the worker batch can stage both before interruption.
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

    publish = backgrounds._write_manifest

    def interrupt(path, manifest):
        if manifest["shards"] and not manifest["complete"]:
            publish(path, manifest)
            raise KeyboardInterrupt
        publish(path, manifest)

    with monkeypatch.context() as patch:
        patch.setattr(backgrounds, "_write_manifest", interrupt)
        with pytest.raises(KeyboardInterrupt):
            compile_fixture(catalog, resumed_dir, **options)
    shard = resumed_dir / reference["shards"][0]["npy"]
    original_mtime = shard.stat().st_mtime_ns
    stage = resumed_dir / ".staging" / reference["shards"][1]["npy"]
    assert stage.exists() and not (resumed_dir / stage.name).exists()
    resumed = compile_fixture(catalog, resumed_dir, **options)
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


def test_hit_sampling_log_strata_and_spacing():
    stats = np.zeros(128)
    stats[[3, 4, 42, 83, 118]] = [512, 560, 3000, 30000, 40000]
    starts = backgrounds._hit_starts(stats, 130, 10, 2, 1, 3, 512, set(), np.random.default_rng(42))
    assert starts[:2] == [0, 38]
    assert starts[-1] in [79, 114]
    assert min(np.diff(starts)) >= 10


def test_assign_partitions():
    sources = [f"source-{i}" for i in range(20_000)]
    names = backgrounds.assign_partitions(sources, seed=42)
    assert len(names) == len(sources)
    extended = backgrounds.assign_partitions(["new", *reversed(sources), sources[0]], seed=42)
    assert {key: extended[key] for key in sources} == names
    assert names != backgrounds.assign_partitions(sources, seed=43)
    counts = Counter(names.values())
    assert counts == {name: counts[name] for name in backgrounds.DEFAULT_FRACTIONS}
    for name, fraction in backgrounds.DEFAULT_FRACTIONS.items():
        assert counts[name] / len(names) == pytest.approx(fraction, abs=0.012)
    assert backgrounds.assign_partitions(sources[:2], {"one": 1, "zero": 0}) == dict.fromkeys(
        sources[:2], "one"
    )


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
