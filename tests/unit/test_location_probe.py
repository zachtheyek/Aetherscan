"""Check location-probe reader parity and the CLI that uses it."""

from __future__ import annotations

import csv
import runpy
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import h5py
import numpy as np
import pytest
from numpy.typing import NDArray

from aetherscan import location_probe
from aetherscan.config import get_config

_ROOT = Path(__file__).resolve().parents[2]


class ArrayReader:
    def __init__(self, arrays: dict[str, NDArray[Any]]) -> None:
        self.arrays = arrays

    def read_coarse_channel(
        self, path: str, time_bins: int, coarse_channel: int, coarse_width: int
    ) -> NDArray[Any]:
        start = coarse_channel * coarse_width
        return self.arrays[path][:time_bins, start : start + coarse_width].copy()

    def read_span(
        self, paths: list[str], time_bins: int, start: int, end: int
    ) -> Iterator[NDArray[Any]]:
        for path in paths:
            yield self.arrays[path][:time_bins, start:end]


@pytest.fixture
def synthetic_cadence(make_h5_observation):
    config = get_config()
    config.data.width_bin = config.inference.stamp_width = 1024
    config.data.downsample_factor = 2
    config.inference.bandpass_method = "spline"
    config.inference.stat_threshold = 1.0

    arrays = {}
    for index in range(6):
        path = str(make_h5_observation(f"obs{index}.h5", chunks=(1, 1, 512), compression="gzip"))
        with h5py.File(path, "r+") as handle:
            data = handle["data"]
            data.attrs["nfpc"] = 512
            power = data[:, 0, :] * (index + 1)
            data[:, 0, :] = power
        arrays[path] = power

    paths = list(arrays)
    axis = location_probe.resolve_geometry(paths, config)
    return config, paths, axis, ArrayReader(arrays)


@pytest.mark.parametrize("stored_downsampled", [True, False])
def test_reader_parity(synthetic_cadence, stored_downsampled):
    config, paths, axis, reader = synthetic_cadence
    config.inference.store_downsampled_stamps = stored_downsampled
    flatten, method, _ = location_probe.select_bandpass_flattener(config, axis)
    disk = location_probe.ProbeContext(paths, axis, config, flatten, method)
    memory = location_probe.ProbeContext(paths, axis, config, flatten, method, reader=reader)

    disk_k2 = location_probe.energy_k2(disk, paths[0], 1)
    memory_k2 = location_probe.energy_k2(memory, paths[0], 1)
    assert np.isfinite(disk_k2).all() and disk_k2.size > 0
    np.testing.assert_array_equal(disk_k2.view(np.uint64), memory_k2.view(np.uint64))

    frequency = axis.fch1 + axis.foff * 1000
    disk_result = location_probe.prepare_location(disk, frequency)
    memory_result = location_probe.prepare_location(memory, frequency)
    assert disk_result.status == memory_result.status == "ok"
    assert disk_result.ed_would_propose and memory_result.ed_would_propose
    assert disk_result.proposal_max_k2 == memory_result.proposal_max_k2

    bounds = (disk_result.stamp_start_bin, disk_result.stamp_end_bin)
    disk_stamp = location_probe.extract_stamp(disk, *bounds)
    memory_stamp = location_probe.extract_stamp(memory, *bounds)
    np.testing.assert_array_equal(disk_stamp.view(np.uint32), memory_stamp.view(np.uint32))
    np.testing.assert_array_equal(
        disk_result.normalized_stamp.view(np.uint32), memory_result.normalized_stamp.view(np.uint32)
    )


def test_import_with_tensorflow_blocked():
    code = """
import importlib.abc
import sys

class BlockTensorFlow(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] == 'tensorflow':
            raise AssertionError(f'Unexpected import: {fullname}')

sys.meta_path.insert(0, BlockTensorFlow())
import aetherscan.location_probe
assert 'tensorflow' not in sys.modules
"""
    completed = subprocess.run(
        [sys.executable, "-c", code], cwd=_ROOT / "src", capture_output=True, text=True, check=False
    )
    assert completed.returncode == 0, completed.stderr


def test_cli_csv_reader_parity(synthetic_cadence, tmp_path, monkeypatch, capsys):
    _, paths, axis, reader = synthetic_cadence
    cli = runpy.run_path(str(_ROOT / "utils" / "probe_candidate_location.py"))
    saved_config = tmp_path / "config.json"
    saved_config.write_text("{}")
    output = tmp_path / "probe.csv"
    args = cli["build_parser"]().parse_args(
        [
            "--h5-files",
            *paths,
            "--frequency-mhz",
            str(axis.fch1),
            str(axis.fch1 + axis.foff * 1000),
            "-1",
            "--encoder-path",
            "unused.keras",
            "--rf-path",
            "unused.joblib",
            "--config-path",
            str(saved_config),
            "--decision-score",
            "deterministic",
            "--mc-draws",
            "3",
            "--seed",
            "11",
            "--csv",
            str(output),
        ]
    )

    def encode(stamps):
        means = stamps.mean(axis=(-2, -1)).reshape(-1, 1)
        return means, np.full_like(means, -2)

    def predict(features):
        probability = np.clip(features[:, 0].astype(np.float64), 0, 1)
        return np.column_stack([1 - probability, probability])

    assets = location_probe.ScoringAssets(
        SimpleNamespace(_distributed_encode=encode),
        SimpleNamespace(model=SimpleNamespace(predict_proba=predict)),
        None,
    )
    monkeypatch.setattr(location_probe, "load_scoring_assets", lambda *args: assets)
    cli["_run"](args)
    disk_csv = output.read_bytes()
    disk_stdout = capsys.readouterr().out
    rows = list(csv.DictReader(disk_csv.decode().splitlines()))
    assert [row["status"] for row in rows] == ["ok", "ok", "error"]
    assert all(np.isfinite(float(row["mc_mean"])) for row in rows[:2])

    cli["_run"](args, reader=reader)
    assert output.read_bytes() == disk_csv
    assert capsys.readouterr().out == disk_stdout
