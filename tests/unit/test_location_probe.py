"""Check location-probe reader parity and the CLI that uses it."""

from __future__ import annotations

import csv
import errno
import io
import json
import logging
import os
import re
import runpy
import subprocess
import sys
from collections.abc import Iterator
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import h5py
import joblib
import numpy as np
import pytest
from numpy.typing import NDArray

from aetherscan import location_probe
from aetherscan.config import Config, get_config

_ROOT = Path(__file__).resolve().parents[2]


class ArrayReader:
    def __init__(self, arrays: dict[str, NDArray[Any]]) -> None:
        self.arrays = arrays

    def read_coarse_channel(
        self, path: str, time_bins: int, coarse_channel: int, coarse_width: int
    ) -> NDArray[Any]:
        start = coarse_channel * coarse_width
        return self.arrays[path][:time_bins, start : start + coarse_width]

    def read_span(
        self, paths: list[str], time_bins: int, start: int, end: int
    ) -> Iterator[NDArray[Any]]:
        for path in paths:
            yield self.arrays[path][:time_bins, start:end]


@pytest.fixture
def synthetic_cadence(make_h5_observation, request):
    config = get_config()
    config.data.width_bin = config.inference.stamp_width = 1024
    config.data.downsample_factor = 2
    config.inference.bandpass_method = "spline"
    config.inference.stat_threshold = 1.0

    arrays = {}
    nchans, nfpc = getattr(request, "param", (2048, 512))
    for index in range(6):
        path = str(
            make_h5_observation(
                f"obs{index}.h5", n_chans=nchans, chunks=(1, 1, 512), compression="gzip"
            )
        )
        with h5py.File(path, "r+") as handle:
            data = handle["data"]
            data.attrs["nfpc"] = nfpc
            power = data[:, 0, :] * (index + 1)
            data[:, 0, :] = power
        arrays[path] = power

    paths = list(arrays)
    axis = location_probe.resolve_geometry(paths, config)
    data_dtypes = location_probe.resolve_data_dtypes(paths)
    return config, paths, axis, data_dtypes, ArrayReader(arrays)


@pytest.mark.parametrize("by_basename", [False, True], ids=["missing-path", "basenames"])
def test_context_requires_dtype_for_each_path(synthetic_cadence, by_basename):
    config, paths, axis, data_dtypes, _ = synthetic_cadence
    flatten, method, _ = location_probe.select_bandpass_flattener(config, axis)
    if by_basename:
        data_dtypes = {Path(path).name: dtype for path, dtype in data_dtypes.items()}
        missing = paths
    else:
        del data_dtypes[paths[-1]]
        missing = [paths[-1]]

    with pytest.raises(ValueError) as exc_info:
        location_probe.ProbeContext(paths, axis, config, flatten, method, data_dtypes)
    assert str(exc_info.value) == f"data_dtypes is missing an entry for observation(s): {missing}"


def test_energy_k2_returns_read_only_cache(synthetic_cadence):
    config, paths, axis, data_dtypes, reader = synthetic_cadence
    flatten, method, _ = location_probe.select_bandpass_flattener(config, axis)
    context = location_probe.ProbeContext(
        paths, axis, config, flatten, method, data_dtypes, reader=reader
    )
    k2 = location_probe.energy_k2(context, paths[0], 1)
    original = k2.copy()

    with pytest.raises(ValueError, match="read-only"):
        k2[0] = -1

    cached = location_probe.energy_k2(context, paths[0], 1)
    assert cached is k2
    np.testing.assert_array_equal(cached, original)


def test_energy_k2_refuses_a_path_outside_the_cadence(synthetic_cadence):
    config, paths, axis, data_dtypes, reader = synthetic_cadence
    flatten, method, _ = location_probe.select_bandpass_flattener(config, axis)
    context = location_probe.ProbeContext(
        paths, axis, config, flatten, method, data_dtypes, reader=reader
    )
    with pytest.raises(ValueError, match="elsewhere.h5 is not one of this context's observations"):
        location_probe.energy_k2(context, "/data/elsewhere.h5", 1)


def test_score_locations_rejects_missing_stamps_before_stacking(synthetic_cadence, monkeypatch):
    config, paths, axis, data_dtypes, reader = synthetic_cadence
    flatten, method, _ = location_probe.select_bandpass_flattener(config, axis)
    context = location_probe.ProbeContext(
        paths, axis, config, flatten, method, data_dtypes, reader=reader
    )
    valid = location_probe.prepare_location(context, axis.fch1)
    assert valid.normalized_stamp is not None
    missing = replace(valid, normalized_stamp=None, status="error")
    assets = location_probe.ScoringAssets(SimpleNamespace(), SimpleNamespace(), None)

    def unexpected_stack(*args, **kwargs):
        pytest.fail("score_locations stacked inputs before checking for missing stamps")

    monkeypatch.setattr(np, "stack", unexpected_stack)
    with pytest.raises(ValueError) as exc_info:
        location_probe.score_locations([missing, valid, missing], assets, config, paths)
    assert (
        str(exc_info.value)
        == "score_locations requires a normalized stamp; results [0, 2] have none"
    )


@pytest.mark.parametrize(
    ("data", "inference", "message"),
    [
        (
            {"time_bins": 8},
            {},
            "The production six-observation, 16-time-bin model geometry is required; "
            "saved config declares (6, 8)",
        ),
        (
            {},
            {"stamp_width": 2048},
            "Saved config mismatch: inference.stamp_width=2048 but data.width_bin=4096",
        ),
        (
            {"downsample_factor": 3},
            {},
            "stamp_width=4096 is not divisible by downsample_factor=3",
        ),
        (
            {"downsample_factor": 4},
            {},
            "Saved config produces 1024 frequency bins, but the deployed encoder contract requires 512",
        ),
        ({}, {"decision_score": "unknown"}, "Unknown decision score 'unknown'"),
        (
            {},
            {"decision_score": "mc_mean", "mc_draws": 0},
            "Invalid mc_draws=0 for mc_mean",
        ),
        (
            {},
            {
                "decision_score": "mc_mean",
                "screening_threshold": 0.9,
                "classification_threshold": 0.8,
            },
            "screening_threshold=0.9 exceeds classification_threshold=0.8",
        ),
    ],
    ids=[
        "geometry",
        "stamp-width",
        "divisibility",
        "encoder-width",
        "decision-score",
        "mc-draws",
        "thresholds",
    ],
)
def test_validate_config_rejects_invalid_settings(data, inference, message):
    config = get_config()
    for name, value in data.items():
        setattr(config.data, name, value)
    for name, value in inference.items():
        setattr(config.inference, name, value)

    with pytest.raises(ValueError) as exc_info:
        location_probe.validate_config(config)
    assert str(exc_info.value) == message


@pytest.mark.parametrize("stored_downsampled", [True, False])
def test_reader_parity(synthetic_cadence, stored_downsampled):
    config, paths, axis, data_dtypes, reader = synthetic_cadence
    original = {path: array.copy() for path, array in reader.arrays.items()}
    config.inference.store_downsampled_stamps = stored_downsampled
    flatten, method, _ = location_probe.select_bandpass_flattener(config, axis)
    disk = location_probe.ProbeContext(paths, axis, config, flatten, method, data_dtypes)
    memory = location_probe.ProbeContext(
        paths, axis, config, flatten, method, data_dtypes, reader=reader
    )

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
    for path in paths:
        np.testing.assert_array_equal(
            reader.arrays[path].view(np.uint32), original[path].view(np.uint32)
        )


def test_reader_rejects_wrong_dtype(synthetic_cadence):
    config, paths, axis, data_dtypes, reader = synthetic_cadence
    flatten, method, _ = location_probe.select_bandpass_flattener(config, axis)
    float64_reader = ArrayReader(
        {path: data.astype(np.float64) for path, data in reader.arrays.items()}
    )
    context = location_probe.ProbeContext(
        paths, axis, config, flatten, method, data_dtypes, reader=float64_reader
    )

    with pytest.raises(
        ValueError, match="coarse channel 1 yielded dtype float64; expected float32"
    ):
        location_probe.energy_k2(context, paths[0], 1)
    with pytest.raises(ValueError, match="stamp yielded dtype float64; expected float32"):
        location_probe.extract_stamp(context, 0, config.inference.stamp_width)


def test_array_reader_must_mirror_each_files_dtype(synthetic_cadence):
    config, paths, axis, _, reader = synthetic_cadence
    path = paths[-1]
    with h5py.File(path, "r+") as handle:
        attrs = dict(handle["data"].attrs)
        del handle["data"]
        data = handle.create_dataset(
            "data", data=reader.arrays[path][:, None, :].astype(np.float64)
        )
        data.attrs.update(attrs)

    # A cadence whose files differ in dtype is read as before through the HDF5 reader.
    data_dtypes = location_probe.resolve_data_dtypes(paths)
    assert [str(data_dtypes[p]) for p in paths] == ["float32"] * 5 + ["float64"]
    flatten, method, _ = location_probe.select_bandpass_flattener(config, axis)
    disk = location_probe.ProbeContext(paths, axis, config, flatten, method, data_dtypes)
    stamp = location_probe.extract_stamp(disk, 0, config.inference.stamp_width)
    assert stamp.dtype == np.float32 and np.isfinite(stamp).all()

    # An array reader that holds float32 for the float64 file is refused, by file.
    memory = location_probe.ProbeContext(
        paths, axis, config, flatten, method, data_dtypes, reader=reader
    )
    with pytest.raises(ValueError, match=r"obs5\.h5 stamp yielded dtype float32; expected float64"):
        location_probe.extract_stamp(memory, 0, config.inference.stamp_width)


def test_import_with_scientific_dependencies_blocked():
    code = """
import importlib.abc
import sys

blocked = {'tensorflow', 'numpy', 'h5py', 'hdf5plugin'}

class BlockDependencies(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in blocked:
            raise AssertionError(f'Unexpected import: {fullname}')

sys.meta_path.insert(0, BlockDependencies())
import aetherscan.location_probe
assert not blocked.intersection(sys.modules)
"""
    completed = subprocess.run(
        [sys.executable, "-c", code], cwd=_ROOT / "src", capture_output=True, text=True, check=False
    )
    assert completed.returncode == 0, completed.stderr


@pytest.mark.parametrize("read", ["coarse", "span"])
def test_hdf5_reader_registers_bitshuffle(tmp_path, read):
    import hdf5plugin  # noqa: PLC0415

    path = tmp_path / "bitshuffle.h5"
    with h5py.File(path, "w") as handle:
        handle.create_dataset(
            "data", data=np.arange(16, dtype=np.float32).reshape(2, 1, 8), **hdf5plugin.Bitshuffle()
        )

    code = """
import sys
from aetherscan.location_probe import HDF5LocationReader

assert 'aetherscan.preprocessing' not in sys.modules
assert 'hdf5plugin' not in sys.modules
reader = HDF5LocationReader()
path, read = sys.argv[1:]
if read == 'coarse':
    result = reader.read_coarse_channel(path, 2, 1, 4)
else:
    result, = reader.read_span([path], 2, 4, 8)
assert result.tolist() == [[4, 5, 6, 7], [12, 13, 14, 15]]
assert 'hdf5plugin' in sys.modules
"""
    completed = subprocess.run(
        [sys.executable, "-c", code, str(path), read],
        cwd=_ROOT / "src",
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


@pytest.fixture
def probe_cli(synthetic_cadence, tmp_path, monkeypatch):
    _, paths, axis, _, _ = synthetic_cadence
    monkeypatch.setattr(sys, "path", sys.path.copy())
    cli = runpy.run_path(str(_ROOT / "utils" / "probe_candidate_location.py"))
    saved_config = tmp_path / "config.json"
    saved_config.write_text("{}")
    output = tmp_path / "probe.csv"
    command = [
        "probe_candidate_location.py",
        "--h5-files",
        *paths,
        "--frequency-mhz",
        str(axis.fch1),
        str(axis.fch1 + axis.foff * 1400),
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
    return cli, command, output


# The cascade output with receiver-region skipping off, as the probe wrote it before it
# knew about skipping or tiles: this module's fixture run against f3f7537. Numbers that come
# out of floating-point reductions differ in their last digits between platforms and NumPy
# versions, so those are compared numerically. Everything else is compared exactly.
_LEGACY_CSV = (
    "\n".join(
        [
            "status,error,requested_frequency_mhz,resolved_frequency_mhz,frequency_offset_hz,absolute_bin,coarse_channel,bin_in_coarse,stamp_start_bin,stamp_end_bin_exclusive,stamp_clamped,on1_max_k2,on2_max_k2,on3_max_k2,ed_max_k2,ed_proposal_max_k2,ed_proposal_scan_lo_exclusive,ed_proposal_scan_hi_inclusive,stat_threshold,ed_would_propose,bandpass_method_used,latent_variant,raw_rf_probability,screening_probability,screening_threshold,screen_pass,mc_mean,mc_std,mc_draws,mc_scoring_mode,classification_threshold,decision_score,decision_probability,is_candidate,mc_pass,plot_path",
            "ok,,8421.386717353016,8421.386717353016,0.0,0,0,0,0,1024,True,1112.7683672960065,1112.7683652947505,1112.7683753262843,1112.7683753262843,1103.9430812881844,-1024,1024,1.0,True,spline,z,0.4399414658546448,0.4399414658546448,0.5,False,0.4649071991443634,0.41125378012657166,3,forced below screen,0.99,deterministic,0.4399414658546448,False,False,",
            "ok,,8421.382805798203,8421.382805798203,0.0,1400,2,376,888,1912,False,1103.9430812881844,1103.9430738189467,1103.9430660267064,1103.9430812881844,1112.7683753262843,376,2424,1.0,True,spline,z,0.4394296705722809,0.4394296705722809,0.5,False,0.5171828866004944,0.21605658531188965,3,forced below screen,0.99,deterministic,0.4394296705722809,False,False,",
            'error,"ValueError: Frequency -1.000000000 MHz lies outside the h5 bin-center range [8421.380998101, 8421.386717353] MHz",-1.0,nan,nan,-1,-1,-1,-1,-1,,nan,nan,nan,nan,nan,-1,-1,1.0,,spline,z,nan,nan,0.5,,nan,nan,3,,0.99,deterministic,nan,,,',
        ]
    )
    + "\n"
)
_LEGACY_STDOUT = (
    "\n".join(
        [
            "Cadence observations (row order):",
            "  1: <fixture>/obs0.h5",
            "  2: <fixture>/obs1.h5",
            "  3: <fixture>/obs2.h5",
            "  4: <fixture>/obs3.h5",
            "  5: <fixture>/obs4.h5",
            "  6: <fixture>/obs5.h5",
            "Axis: fch1=8421.386717353 MHz, foff=-2.79396772385e-06 MHz/bin, nchans=2048, coarse channel width=512",
            "Preprocessing: bandpass=spline, stamp_width=1024, downsample_factor=2, ED window/step=256/128, stat_threshold=1, overlap_search=True (fraction 0.5)",
            "ED column semantics: 'max k^2' is the in-stamp maximum (what the waterfall shows); 'ED proposes' scans every hit position whose production stamp — center or ±overlap offset, in bounds — would cover the location, so a NO is sound (given the same bandpass method as the run); a YES is an upper bound w.r.t. dedup absorption alone, which is not replayed",
            "Scoring: latent_variant=z, decision_score=deterministic, mc_draws=3, root_seed=11. To reproduce a stored stamp, probe its center frequency with the same observation paths and order, model artifacts, and inference settings.",
            "",
            "Frequency MHz             Bin    Coarse:fine  max k^2  ED proposes  RF raw    Screen P  Screen gate  MC mean   MC std    Decision P",
            "------------------------  -----  -----------  -------  -----------  --------  --------  -----------  --------  --------  ----------",
            "8421.386717353 (clamped)  0      0:0          1112.77  yes          0.439941  0.439941  FAIL         0.464907  0.411254  0.439941  ",
            "8421.382805798            1400   2:376        1103.94  yes          0.439430  0.439430  FAIL         0.517183  0.216057  0.439430  ",
            "-1.000000000              ERROR  -            nan      -            -         -         -            -         -         -         ",
            "",
            "VERDICT 8421.386717353 MHz: [stamp clamped off-center at a band edge] ED would propose this location; scoring says: deterministic P=0.439941, strict threshold 0.99: not a candidate.",
            "VERDICT 8421.382805798 MHz: ED would propose this location; scoring says: deterministic P=0.439430, strict threshold 0.99: not a candidate.",
            "VERDICT -1.000000000 MHz: preprocessing failed — ValueError: Frequency -1.000000000 MHz lies outside the h5 bin-center range [8421.380998101, 8421.386717353] MHz",
            "CSV: <fixture>/probe.csv",
        ]
    )
    + "\n"
)
_REDUCTION_COLUMNS = {
    "on1_max_k2",
    "on2_max_k2",
    "on3_max_k2",
    "ed_max_k2",
    "ed_proposal_max_k2",
    "raw_rf_probability",
    "screening_probability",
    "mc_mean",
    "mc_std",
    "decision_probability",
}
_DECIMAL = re.compile(r"-?\d+\.\d+")


def _assert_legacy_csv(rows: list[dict[str, str]]) -> None:
    expected = list(csv.DictReader(io.StringIO(_LEGACY_CSV, newline="")))
    assert [list(row) for row in rows] == [list(row) for row in expected]
    for row, expected_row in zip(rows, expected, strict=True):
        for column, value in expected_row.items():
            if column in _REDUCTION_COLUMNS and value != "nan":
                assert float(row[column]) == pytest.approx(float(value), rel=1e-6), column
            else:
                assert row[column] == value, column


# Table cells that hold computed statistics: max k^2, RF raw, Screen P, MC mean, MC std,
# Decision P. The other cells, and every configuration value printed elsewhere, are exact.
_COMPUTED_CELLS = {3, 5, 6, 8, 9, 10}
_VERDICT_SCORE = re.compile(r"P=(\d+\.\d+)")


def _assert_printed_close(number: str, expected: str) -> None:
    # Equal to within two units of the last digit printed.
    tolerance = 2 * 10.0 ** -len(expected.split(".")[1])
    assert float(number) == pytest.approx(float(expected), abs=tolerance), (number, expected)


def _assert_legacy_stdout(stdout: str) -> None:
    lines, expected_lines = stdout.splitlines(), _LEGACY_STDOUT.splitlines()
    assert len(lines) == len(expected_lines)
    rule = next(i for i, line in enumerate(expected_lines) if line.startswith("---"))
    end = expected_lines.index("", rule)
    for index, (line, expected) in enumerate(zip(lines, expected_lines, strict=True)):
        if index in (rule - 1, rule):
            # The header and its rule follow the printed width of the cells below them.
            assert re.sub(r"[ -]{2,}", " ", line) == re.sub(r"[ -]{2,}", " ", expected)
        elif rule < index < end:
            cells = re.split(r" {2,}", line.rstrip())
            expected_cells = re.split(r" {2,}", expected.rstrip())
            assert len(cells) == len(expected_cells), index
            for column, (cell, value) in enumerate(zip(cells, expected_cells, strict=True)):
                if column in _COMPUTED_CELLS and _DECIMAL.fullmatch(value):
                    _assert_printed_close(cell, value)
                else:
                    assert cell == value, (index, column)
        elif expected.startswith("VERDICT"):
            assert _VERDICT_SCORE.sub("P=#", line) == _VERDICT_SCORE.sub("P=#", expected)
            scores = zip(
                _VERDICT_SCORE.findall(line), _VERDICT_SCORE.findall(expected), strict=True
            )
            for number, value in scores:
                _assert_printed_close(number, value)
        else:
            assert line == expected, index


def test_cli_csv_reader_parity(synthetic_cadence, probe_cli, capsys, monkeypatch):
    from aetherscan import seeding  # noqa: PLC0415

    # Keep the MC identities stable across pytest's temporary directories.
    cadence_key = seeding.cadence_content_key
    monkeypatch.setattr(
        seeding,
        "cadence_content_key",
        lambda paths: cadence_key([Path(path).name for path in paths]),
    )
    _, paths, _, _, reader = synthetic_cadence
    original = {path: array.copy() for path, array in reader.arrays.items()}
    cli, command, output = probe_cli
    args = cli["build_parser"]().parse_args([*command[1:], "--frequency-mhz", "-1"])
    cli["_run"](args)
    disk_csv = output.read_bytes()
    disk_stdout = capsys.readouterr().out
    rows = list(csv.DictReader(disk_csv.decode().splitlines()))
    # With skipping off the three appended columns are empty and everything else is what the
    # probe wrote before it knew about skipping or tiles.
    added = ["receiver_band", "in_skipped_region", "ed_covered"]
    assert all(list(row)[-3:] == added for row in rows)
    assert all([row.pop(column) for column in added] == ["", "", ""] for row in rows)
    _assert_legacy_csv(rows)
    _assert_legacy_stdout(disk_stdout.replace(str(output.parent), "<fixture>"))
    assert [row["status"] for row in rows] == ["ok", "ok", "error"]
    assert all(np.isfinite(float(row["mc_mean"])) for row in rows[:2])

    cli["_run"](args, reader=reader)
    assert output.read_bytes() == disk_csv
    assert capsys.readouterr().out == disk_stdout
    for path in paths:
        np.testing.assert_array_equal(
            reader.arrays[path].view(np.uint32), original[path].view(np.uint32)
        )


def _probe_command(probe_cli, frequency, **settings):
    cli, command, _ = probe_cli
    command = command.copy()
    index = command.index("--frequency-mhz")
    command[index + 1 : index + 3] = [str(frequency)]
    config_file = Path(command[command.index("--config-path") + 1])
    config_file.write_text(json.dumps({"inference": settings}))
    return cli, command


def _run_probe(probe_cli, monkeypatch, frequency, *flags, **settings):
    cli, command = _probe_command(probe_cli, frequency, **settings)
    monkeypatch.setattr(sys, "argv", [*command, *flags])
    assert cli["main"]() == 0
    with probe_cli[2].open(newline="") as handle:
        return list(csv.DictReader(handle))


def _window_count(channel, window, step):
    # As many windows as the pipeline's statistic returns for the channel.
    from aetherscan.preprocessing import detection_window_count  # noqa: PLC0415

    return detection_window_count(channel.shape[1], window, step)


def _notch_frequencies(synthetic_cadence, *, edge):
    _, paths, axis, _, _ = synthetic_cadence
    # In the edge case the first fully notched coarse channel begins at bin 1024.
    foff = abs(axis.foff)
    fch1 = 1200.0 - 1024 * foff if edge else 1250.0
    for path in paths:
        with h5py.File(path, "r+") as handle:
            handle["data"].attrs["fch1"] = fch1
            handle["data"].attrs["foff"] = foff
    return fch1, foff


@pytest.mark.parametrize("edge", [False, True])
def test_cascade_receiver_skipping(synthetic_cadence, probe_cli, monkeypatch, capsys, edge):
    from aetherscan import preprocessing  # noqa: PLC0415

    fch1, foff = _notch_frequencies(synthetic_cadence, edge=edge)
    monkeypatch.setattr(
        preprocessing,
        "_sliding_normality_k2",
        lambda channel, window, step: np.full(_window_count(channel, window, step), 100.0),
    )
    rows = _run_probe(
        probe_cli,
        monkeypatch,
        fch1 + 1030 * foff,
        "--band",
        "L",
        skip_receiver_regions=True,
    )
    assert len(rows) == 1
    row = rows[0]
    assert row["receiver_band"] == "L"
    assert row["in_skipped_region"] == "True"
    assert row["ed_covered"] == str(edge)
    assert row["ed_would_propose"] == str(edge)
    assert np.isfinite(float(row["decision_probability"]))
    verdict = next(
        line for line in capsys.readouterr().out.splitlines() if line.startswith("VERDICT")
    )
    if edge:
        assert "ED would propose this location; scoring says:" in verdict
        assert "skip_receiver_regions" not in verdict
    else:
        assert "inference.skip_receiver_regions leaves this location out" in verdict
        assert "(band L); forced scoring says:" in verdict


def test_cascade_straddling_placement_below_threshold_is_searched(
    synthetic_cadence, probe_cli, monkeypatch, capsys
):
    """The bin lies in the notch, and a placement that straddles the notch's edge covers it.
    Its statistic is below the threshold: the location is searched and not proposed, which
    is not the same as left out of the search."""
    from aetherscan import preprocessing  # noqa: PLC0415

    fch1, foff = _notch_frequencies(synthetic_cadence, edge=True)
    monkeypatch.setattr(
        preprocessing,
        "_sliding_normality_k2",
        lambda channel, window, step: np.full(_window_count(channel, window, step), 100.0),
    )
    rows = _run_probe(
        probe_cli,
        monkeypatch,
        fch1 + 1030 * foff,
        "--band",
        "L",
        skip_receiver_regions=True,
        stat_threshold=1000.0,
    )
    assert [row["in_skipped_region"] for row in rows] == ["True"]
    assert [row["ed_covered"] for row in rows] == ["True"]
    assert [row["ed_would_propose"] for row in rows] == ["False"]
    assert float(rows[0]["ed_proposal_max_k2"]) == 100.0
    verdict = next(
        line for line in capsys.readouterr().out.splitlines() if line.startswith("VERDICT")
    )
    assert "ED would not propose this location; forced scoring says:" in verdict
    assert "skip_receiver_regions" not in verdict


@pytest.mark.parametrize(
    ("intervals", "absolute_bin", "covered"),
    [
        # One coarse channel of 1024 bins, detection windows of 256 every 128 bins, stamps
        # of 64 centred on a window's start. The pipeline makes the windows that start at
        # 0, 128, ..., 640: not the one at 768, which would end exactly at the last bin.
        # Bins 370 to 700 skipped. Bin 360's only covering stamp (352 to 415) straddles the
        # region's edge and is kept, but it belongs to the window at 384, which lies wholly
        # inside the region and is not evaluated.
        (((370, 700),), 360, False),
        # Bins 300 to 700 skipped. The window at 512 reaches past the region and is
        # evaluated, but its stamp (480 to 543) lies wholly inside the region and is dropped.
        (((300, 700),), 500, False),
        # A narrower region: the window at 512 is evaluated and its stamp is kept.
        (((600, 700),), 500, True),
        ((), 360, True),
        ((), 500, True),
        # Bin 790 could only be covered by a stamp around a window at 768, and there is none.
        ((), 790, False),
    ],
)
def test_covered_by_an_evaluated_window(intervals, absolute_bin, covered):
    assert (
        location_probe._covered_by_an_evaluated_window(
            [0], 1024, 256, 128, absolute_bin, 64, [0], 1024, intervals
        )
        is covered
    )


def test_cascade_undefined_statistic_is_not_left_out(
    synthetic_cadence, probe_cli, monkeypatch, capsys
):
    """A window the search evaluates can have an undefined statistic (a flat window). The
    location is then searched and not proposed: nothing was left out by skipping."""
    from aetherscan import preprocessing  # noqa: PLC0415

    fch1, foff = _notch_frequencies(synthetic_cadence, edge=True)
    monkeypatch.setattr(
        preprocessing,
        "_sliding_normality_k2",
        lambda channel, window, step: np.full(_window_count(channel, window, step), np.nan),
    )
    rows = _run_probe(
        probe_cli,
        monkeypatch,
        fch1 + 1030 * foff,
        "--band",
        "L",
        skip_receiver_regions=True,
    )
    assert [row["in_skipped_region"] for row in rows] == ["True"]
    assert [row["ed_covered"] for row in rows] == ["True"]
    assert [row["ed_would_propose"] for row in rows] == ["False"]
    assert rows[0]["ed_proposal_max_k2"] == "nan"
    verdict = next(
        line for line in capsys.readouterr().out.splitlines() if line.startswith("VERDICT")
    )
    assert "ED would not propose this location; forced scoring says:" in verdict
    assert "skip_receiver_regions" not in verdict


def test_cascade_uncovered_either_way_is_not_attributed_to_skipping(
    synthetic_cadence, probe_cli, monkeypatch, capsys
):
    """Every coarse channel of this band lies in the L notch, so nothing is searched. With
    a detection window as wide as a coarse channel the pipeline makes no window at all, so
    the location would not be covered with skipping off either: skipping is not what
    leaves it out, and the VERDICT does not say it is."""
    fch1, foff = _notch_frequencies(synthetic_cadence, edge=False)
    rows = _run_probe(
        probe_cli,
        monkeypatch,
        fch1 + 1030 * foff,
        "--band",
        "L",
        skip_receiver_regions=True,
        detection_window_size=512,
    )
    assert [row["in_skipped_region"] for row in rows] == ["True"]
    assert [row["ed_covered"] for row in rows] == ["False"]
    assert [row["ed_would_propose"] for row in rows] == ["False"]
    verdict = next(
        line for line in capsys.readouterr().out.splitlines() if line.startswith("VERDICT")
    )
    assert "ED would not propose this location; forced scoring says:" in verdict
    assert "skip_receiver_regions" not in verdict


@pytest.mark.parametrize("fraction", ["bad", 10**400, [0.5]])
def test_cascade_header_prints_an_unused_fraction_as_saved(
    synthetic_cadence, probe_cli, monkeypatch, capsys, fraction
):
    _, _, axis, _, _ = synthetic_cadence
    rows = _run_probe(
        probe_cli,
        monkeypatch,
        axis.fch1 + 700 * axis.foff,
        overlap_search=False,
        overlap_fraction=fraction,
    )
    assert [row["status"] for row in rows] == ["ok"]
    assert f"overlap_search=False (fraction {fraction!r})" in capsys.readouterr().out


def test_table_writers_tolerate_no_rows(probe_cli, tmp_path, capsys):
    cli = probe_cli[0]
    target = tmp_path / "none.csv"
    assert cli["_write_csv"](str(target), []) is False
    assert not target.exists()
    cli["_print_rows"](["frequency", "tile"], [])
    assert capsys.readouterr().out.splitlines() == ["frequency  tile", "---------  ----"]


def test_h5_band_requires_receiver_skipping(synthetic_cadence, probe_cli, monkeypatch, capsys):
    _, _, axis, _, _ = synthetic_cadence
    cli, command = _probe_command(probe_cli, axis.fch1, skip_receiver_regions=True)
    monkeypatch.setattr(sys, "argv", command)
    assert cli["main"]() == 1
    error = capsys.readouterr().err
    assert "inference.skip_receiver_regions requires --band with --h5-files" in error

    rows = _run_probe(probe_cli, monkeypatch, axis.fch1, "--band", "X", skip_receiver_regions=True)
    assert rows[0]["in_skipped_region"] == "False"
    cli, command = _probe_command(probe_cli, axis.fch1)
    monkeypatch.setattr(sys, "argv", [*command, "--band", "X"])
    with pytest.raises(SystemExit) as exc:
        cli["main"]()
    assert exc.value.code == 2
    assert "--target/--band/--session/--cadence-id are only valid with --catalog" in (
        capsys.readouterr().err
    )


def test_grid_covering_tiles_match_direct_scores(synthetic_cadence, probe_cli, monkeypatch, capsys):
    config, paths, axis, dtypes, reader = synthetic_cadence
    frequency = axis.fch1 + 1024 * axis.foff
    cli, command = _probe_command(
        probe_cli, frequency, proposal="tile_grid", screening_threshold=0.0
    )
    cli["_load_config"](cli["build_parser"]().parse_args(command[1:]))
    no_ed = Mock(side_effect=AssertionError("Tile-grid probing does not use ED or bandpass"))
    monkeypatch.setattr(location_probe, "select_bandpass_flattener", no_ed)
    monkeypatch.setattr(location_probe, "energy_k2", no_ed)
    context = location_probe.ProbeContext(paths, axis, config, no_ed, "none", dtypes, reader)
    assets = location_probe.load_scoring_assets()
    direct = [
        location_probe.score_prepared_stamps(
            location_probe.prepare_stamp(context, start, start + 1024)[None],
            [start],
            assets,
            config,
            paths,
        )[0]
        for start in (512, 1024)
    ]
    threshold = float(np.mean([float(scores.decision[0]) for scores in direct]))
    rows = _run_probe(
        probe_cli,
        monkeypatch,
        frequency,
        "--proposal",
        "tile_grid",
        classification_threshold=threshold,
        screening_threshold=0.0,
    )
    assert list(rows[0]) == [
        "status",
        "error",
        "requested_frequency_mhz",
        "resolved_frequency_mhz",
        "frequency_offset_hz",
        "absolute_bin",
        "coarse_channel",
        "bin_in_coarse",
        "proposal",
        "tile_start_bin",
        "tile_end_bin_exclusive",
        "reference_offset",
        "tile_searched",
        "tile_valid",
        "latent_variant",
        "raw_rf_probability",
        "screening_probability",
        "screening_threshold",
        "screen_pass",
        "mc_mean",
        "mc_std",
        "mc_draws",
        "classification_threshold",
        "decision_score",
        "decision_probability",
        "is_candidate",
        "location_attribution",
        "location_is_candidate",
        "receiver_band",
        "plot_path",
    ]
    assert [row["tile_start_bin"] for row in rows] == ["512", "1024"]
    assert [row["tile_end_bin_exclusive"] for row in rows] == ["1536", "2048"]
    assert [row["reference_offset"] for row in rows] == ["512", "0"]
    assert all(row["tile_searched"] == row["tile_valid"] == "True" for row in rows)
    assert [row["is_candidate"] for row in rows].count("True") == 1
    assert {row["location_is_candidate"] for row in rows} == {"True"}
    assert {row["location_attribution"] for row in rows} == {"candidate"}
    for row, scores in zip(rows, direct, strict=True):
        for key, values in (
            ("raw_rf_probability", scores.raw),
            ("screening_probability", scores.screening),
            ("mc_mean", scores.mc_mean),
            ("mc_std", scores.mc_std),
            ("decision_probability", scores.decision),
        ):
            assert float(row[key]) == float(values[0])
    stdout = capsys.readouterr().out
    assert "Tile grid: stamp_width=1024, stride=512, grid tiles=3" in stdout
    assert "a candidate in tile" in stdout
    assert "ED column semantics" not in stdout


@pytest.mark.parametrize("synthetic_cadence", [(2304, 256)], indirect=True)
def test_grid_tail_reports_no_tile(synthetic_cadence, probe_cli, monkeypatch, capsys):
    _, _, axis, _, _ = synthetic_cadence
    monkeypatch.setattr(location_probe, "load_scoring_assets", Mock(side_effect=AssertionError))
    rows = _run_probe(probe_cli, monkeypatch, axis.fch1 + 2200 * axis.foff, proposal="tile_grid")
    assert len(rows) == 1
    assert rows[0]["status"] == "ok"
    assert rows[0]["location_attribution"] == "no_tile"
    assert rows[0]["location_is_candidate"] == "False"
    assert all(rows[0][key] == "" for key in ("tile_start_bin", "tile_searched", "tile_valid"))
    stdout = capsys.readouterr().out
    assert "the last 256 channels of the file (by channel index) are in no complete tile" in stdout
    assert "skipped receiver region" not in stdout


@pytest.mark.parametrize("edge", [False, True])
def test_grid_receiver_skipping(synthetic_cadence, probe_cli, monkeypatch, capsys, edge):
    fch1, foff = _notch_frequencies(synthetic_cadence, edge=edge)
    rows = _run_probe(
        probe_cli,
        monkeypatch,
        fch1 + 1030 * foff,
        "--band",
        "L",
        proposal="tile_grid",
        skip_receiver_regions=True,
        classification_threshold=0.0,
    )
    assert [row["tile_searched"] for row in rows] == [str(edge), "False"]
    assert [row["is_candidate"] for row in rows] == ["True", "True"]
    assert all(float(row["decision_probability"]) > 0 for row in rows)
    assert {row["location_is_candidate"] for row in rows} == {str(edge)}
    assert {row["location_attribution"] for row in rows} == {
        "candidate" if edge else "skipped_region"
    }
    captured = capsys.readouterr()
    stdout = captured.out
    assert "Unknown receiver band" not in captured.err  # L is in the receiver table
    assert f"searched={2 if edge else 0} (band L)" in stdout
    if not edge:
        assert "every covering tile lies in a skipped receiver region (band L)" in stdout
        assert "scored anyway: best decision P=" in stdout


def test_saved_grid_proposal_can_be_overridden(synthetic_cadence, probe_cli, monkeypatch):
    _, _, axis, _, _ = synthetic_cadence
    frequency = axis.fch1 + 1024 * axis.foff
    rows = _run_probe(probe_cli, monkeypatch, frequency, proposal="tile_grid")
    assert [row["proposal"] for row in rows] == ["tile_grid", "tile_grid"]
    rows = _run_probe(
        probe_cli, monkeypatch, frequency, "--proposal", "energy_detection", proposal="tile_grid"
    )
    assert len(rows) == 1
    assert "ed_would_propose" in rows[0]
    assert "proposal" not in rows[0]


def test_catalog_band_is_not_a_receiver_band_with_skipping_off(
    synthetic_cadence, probe_cli, make_inference_csv, monkeypatch
):
    """With --catalog the band selects the cadence. It becomes the receiver band only when
    the setting is on: with it off the appended receiver columns stay empty."""
    _, paths, axis, _, _ = synthetic_cadence
    cli, command = _probe_command(probe_cli, axis.fch1 + 700 * axis.foff)
    key = {"Target": "T", "Session": "s", "Band": "L", "Cadence ID": "0", "Frequency": "1400"}
    catalog = make_inference_csv("probe_catalog.csv", [(key, [str(path) for path in paths])])
    first = command.index("--h5-files")
    command[first : first + 1 + len(paths)] = [
        "--catalog",
        str(catalog),
        "--target",
        "T",
        "--band",
        "L",
    ]
    monkeypatch.setattr(sys, "argv", command)
    assert cli["main"]() == 0
    with probe_cli[2].open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["receiver_band"] for row in rows] == [""]
    assert [(row["in_skipped_region"], row["ed_covered"]) for row in rows] == [("", "")]


def test_grid_unknown_band_keeps_all_tiles(synthetic_cadence, probe_cli, monkeypatch, capsys):
    _, _, axis, _, _ = synthetic_cadence
    rows = _run_probe(
        probe_cli,
        monkeypatch,
        axis.fch1 + 1024 * axis.foff,
        "--band",
        "missing",
        proposal="tile_grid",
        skip_receiver_regions=True,
    )
    assert [row["tile_searched"] for row in rows] == ["True", "True"]
    assert (
        capsys.readouterr().err == "Unknown receiver band 'MISSING'; no receiver regions skipped\n"
    )


def test_grid_invalid_tile_keeps_other_tile(synthetic_cadence, probe_cli, monkeypatch, tmp_path):
    from matplotlib.axes import Axes  # noqa: PLC0415

    _, paths, axis, _, _ = synthetic_cadence
    with h5py.File(paths[1], "r+") as handle:
        handle["data"][:, 0, 512:516] = -100
    frequency = axis.fch1 + 1024 * axis.foff
    plot_dir = tmp_path / "plots"
    lines = []
    axvline = Axes.axvline

    def record_line(self, x, **kwargs):
        lines.append(x)
        return axvline(self, x, **kwargs)

    monkeypatch.setattr(Axes, "axvline", record_line)
    # runpy returns a copy of the tool's namespace: patch the one its functions use.
    tool_globals = probe_cli[0]["main"].__globals__
    write_plot = tool_globals["_write_plot"]
    plotted = {}

    def record_plot(axis, output, frequency, absolute_bin, start, end, stamp):
        plotted[int(start)] = stamp
        return write_plot(axis, output, frequency, absolute_bin, start, end, stamp)

    monkeypatch.setitem(tool_globals, "_write_plot", record_plot)
    rows = _run_probe(
        probe_cli, monkeypatch, frequency, "--plot-dir", str(plot_dir), proposal="tile_grid"
    )
    # The valid tile is drawn from its pixels; the invalid one has none to draw.
    assert plotted[512] is None
    assert plotted[1024].shape == (6, 16, 512)
    assert [row["tile_valid"] for row in rows] == ["False", "True"]
    assert rows[0]["status"] == "ok"
    assert "log-normalization validation" in rows[0]["error"]
    assert rows[0]["raw_rf_probability"] == ""
    assert np.isfinite(float(rows[1]["raw_rf_probability"]))
    for row, start in zip(rows, (512, 1024), strict=True):
        output = plot_dir / f"probe_01_{frequency:.6f}_MHz_tile_{start}.png"
        assert row["plot_path"] == str(output)
        assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert lines == [frequency] * 12


@pytest.mark.parametrize("synthetic_cadence", [(2304, 256)], indirect=True)
def test_grid_tail_in_a_skipped_region_names_both_reasons(
    synthetic_cadence, probe_cli, monkeypatch, capsys
):
    _, paths, _, _, _ = synthetic_cadence
    # 1898 MHz upward in 1 kHz channels: the tail (bins 2048 to 2303) lies above the L
    # receiver's range, while every tile reaches below 1900 MHz and is searched.
    for path in paths:
        with h5py.File(path, "r+") as handle:
            handle["data"].attrs["fch1"] = 1898.0
            handle["data"].attrs["foff"] = 0.001
    monkeypatch.setattr(location_probe, "load_scoring_assets", Mock(side_effect=AssertionError))
    rows = _run_probe(
        probe_cli,
        monkeypatch,
        1898.0 + 2100 * 0.001,
        "--band",
        "L",
        proposal="tile_grid",
        skip_receiver_regions=True,
    )
    assert [row["location_attribution"] for row in rows] == ["skipped_region"]
    stdout = capsys.readouterr().out
    assert "searched=3 (band L)" in stdout
    assert "in no tile: the last 256 channels of the file (by channel index)" in stdout
    assert "and the bin lies in a skipped receiver region (band L)" in stdout


def test_grid_one_failing_frequency_does_not_abort_the_run(
    synthetic_cadence, probe_cli, monkeypatch, capsys
):
    from aetherscan import injection_recovery  # noqa: PLC0415

    _, _, axis, _, _ = synthetic_cadence
    stamp_scores = injection_recovery.stamp_scores
    calls = []

    def flaky(context, starts, scorer, batch_size):
        calls.append(list(starts))
        if len(calls) == 1:
            raise OSError("read failed")
        return stamp_scores(context, starts, scorer, batch_size)

    monkeypatch.setattr(injection_recovery, "stamp_scores", flaky)
    rows = _run_probe(
        probe_cli,
        monkeypatch,
        axis.fch1 + 600 * axis.foff,
        "--frequency-mhz",
        str(axis.fch1 + 1024 * axis.foff),
        proposal="tile_grid",
    )
    assert [row["status"] for row in rows] == ["error", "ok", "ok"]
    assert rows[0]["error"] == "OSError: read failed"
    assert rows[0]["tile_start_bin"] == ""
    assert "failed — OSError: read failed" in capsys.readouterr().out


@pytest.mark.parametrize("synthetic_cadence", [(512, 256)], indirect=True)
def test_grid_refuses_a_band_narrower_than_a_tile(
    synthetic_cadence, probe_cli, monkeypatch, capsys
):
    _, _, axis, _, _ = synthetic_cadence
    cli, command = _probe_command(probe_cli, axis.fch1 + 100 * axis.foff, proposal="tile_grid")
    monkeypatch.setattr(sys, "argv", command)
    assert cli["main"]() == 1
    assert "nchans=512 is smaller than configured stamp_width=1024" in capsys.readouterr().err


def test_cascade_plot_path_is_recorded(synthetic_cadence, probe_cli, monkeypatch, tmp_path):
    _, _, axis, _, _ = synthetic_cadence
    frequency = axis.fch1 + 700 * axis.foff
    plot_dir = tmp_path / "plots"
    rows = _run_probe(probe_cli, monkeypatch, frequency, "--plot-dir", str(plot_dir))
    output = plot_dir / f"probe_01_{frequency:.6f}_MHz.png"
    assert [row["plot_path"] for row in rows] == [str(output)]
    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_cascade_error_row_has_no_skipped_region_flag(synthetic_cadence, probe_cli, monkeypatch):
    # Every bin of this band lies in the L notch. A frequency outside the band has no bin:
    # its row says nothing about regions.
    fch1, foff = _notch_frequencies(synthetic_cadence, edge=False)
    rows = _run_probe(
        probe_cli,
        monkeypatch,
        fch1 + 700 * foff,
        "--band",
        "L",
        "--frequency-mhz",
        str(fch1 - 1.0),
        skip_receiver_regions=True,
    )
    assert [row["status"] for row in rows] == ["ok", "error"]
    assert [row["in_skipped_region"] for row in rows] == ["True", ""]
    assert [row["ed_covered"] for row in rows] == ["False", ""]
    assert [row["receiver_band"] for row in rows] == ["L", "L"]


def test_grid_unreadable_skipped_tile_keeps_the_searched_result(
    synthetic_cadence, probe_cli, monkeypatch, capsys
):
    """A tile the search leaves out is read for information only: when it cannot be read,
    the tiles the search does read are reported as they are."""
    fch1, foff = _notch_frequencies(synthetic_cadence, edge=True)
    read_span = location_probe.HDF5LocationReader.read_span

    def read(self, paths, time_bins, start, end):
        # Bins 1536 and above cannot be read: the searched tile (512 to 1535) is unaffected.
        if end > 1536:
            raise OSError("unreadable last chunk")
        return read_span(self, paths, time_bins, start, end)

    monkeypatch.setattr(location_probe.HDF5LocationReader, "read_span", read)
    rows = _run_probe(
        probe_cli,
        monkeypatch,
        fch1 + 1030 * foff,
        "--band",
        "L",
        proposal="tile_grid",
        skip_receiver_regions=True,
        classification_threshold=0.0,
    )
    assert [row["tile_start_bin"] for row in rows] == ["512", "1024"]
    assert [row["tile_searched"] for row in rows] == ["True", "False"]
    assert [row["tile_valid"] for row in rows] == ["True", "False"]
    assert [row["status"] for row in rows] == ["ok", "ok"]
    assert rows[0]["is_candidate"] == "True"
    assert rows[1]["error"] == "OSError: unreadable last chunk"
    assert rows[1]["decision_probability"] == ""
    assert (
        "WARNING: tile 1024, which the search leaves out, could not be scored: "
        "OSError: unreadable last chunk"
    ) in capsys.readouterr().err
    assert {row["location_is_candidate"] for row in rows} == {"True"}
    assert {row["location_attribution"] for row in rows} == {"candidate"}


def test_grid_missing_model_ends_the_run(synthetic_cadence, probe_cli, monkeypatch, capsys):
    """A model that cannot be loaded is not a tile's failure, even when every covering tile
    is one the search leaves out."""
    fch1, foff = _notch_frequencies(synthetic_cadence, edge=False)
    missing = Mock(side_effect=FileNotFoundError("Artifact file(s) not found: ['unused.keras']"))
    monkeypatch.setattr(location_probe, "load_scoring_assets", missing)
    cli, command = _probe_command(
        probe_cli, fch1 + 1030 * foff, proposal="tile_grid", skip_receiver_regions=True
    )
    monkeypatch.setattr(sys, "argv", [*command, "--band", "L"])
    assert cli["main"]() == 1
    assert "FileNotFoundError: Artifact file(s) not found" in capsys.readouterr().err
    missing.assert_called_once()


def test_saved_grid_configuration_without_a_fraction_runs_in_both_modes(
    synthetic_cadence, probe_cli, monkeypatch, capsys
):
    _, _, axis, _, _ = synthetic_cadence
    frequency = axis.fch1 + 1024 * axis.foff
    saved = {"proposal": "tile_grid", "overlap_search": False, "overlap_fraction": None}
    rows = _run_probe(probe_cli, monkeypatch, frequency, **saved)
    assert [row["tile_start_bin"] for row in rows] == ["1024"]  # the stride is a whole stamp
    capsys.readouterr()
    rows = _run_probe(probe_cli, monkeypatch, frequency, "--proposal", "energy_detection", **saved)
    assert [row["status"] for row in rows] == ["ok"]
    assert "overlap_search=False (fraction none)" in capsys.readouterr().out


def test_grid_frequency_that_overflows_is_one_error_row(synthetic_cadence, probe_cli, monkeypatch):
    _, _, axis, _, _ = synthetic_cadence
    rows = _run_probe(
        probe_cli,
        monkeypatch,
        1e308,
        "--frequency-mhz",
        str(axis.fch1 + 1024 * axis.foff),
        proposal="tile_grid",
    )
    assert [row["status"] for row in rows] == ["error", "ok", "ok"]
    assert rows[0]["error"].startswith("OverflowError")


def test_grid_fills_monte_carlo_columns_only_past_the_screen(
    synthetic_cadence, probe_cli, monkeypatch
):
    """The grid mode scores as the pipeline does: no Monte-Carlo draws for a tile the screen
    rejects (the cascade mode forces them for its one stamp)."""
    _, _, axis, _, _ = synthetic_cadence
    rows = _run_probe(
        probe_cli,
        monkeypatch,
        axis.fch1 + 1024 * axis.foff,
        proposal="tile_grid",
        screening_threshold=1.0,
    )
    assert [row["tile_valid"] for row in rows] == ["True", "True"]
    assert [row["screen_pass"] for row in rows] == ["False", "False"]
    assert [(row["mc_mean"], row["mc_std"]) for row in rows] == [("", ""), ("", "")]
    assert all(row["decision_probability"] == row["raw_rf_probability"] != "" for row in rows)


def test_cascade_builds_no_bandpass_response_when_nothing_is_searched(
    synthetic_cadence, probe_cli, monkeypatch
):
    """Every coarse channel of this band lies in the L notch: energy detection never runs,
    so the response (a large transform with the PFB method) is not built."""
    fch1, foff = _notch_frequencies(synthetic_cadence, edge=False)
    built = Mock(side_effect=AssertionError("no bandpass response should be built"))
    monkeypatch.setattr(location_probe, "select_bandpass_flattener", built)
    rows = _run_probe(
        probe_cli,
        monkeypatch,
        fch1 + 700 * foff,
        "--band",
        "L",
        skip_receiver_regions=True,
        bandpass_method="pfb",
    )
    assert [row["status"] for row in rows] == ["ok"]
    assert rows[0]["bandpass_method_used"] == "none"
    assert rows[0]["ed_would_propose"] == "False"
    assert rows[0]["in_skipped_region"] == "True"
    assert rows[0]["raw_rf_probability"] != ""


@pytest.mark.parametrize("cache", ["present", "missing"])
def test_pfb_flattener_gives_what_the_runs_flattener_gives(synthetic_cadence, cache):
    # The probe divides by the response in memory, a run by its cache file. This compares the
    # probe's flattener with the function a run uses, on the file a run writes: a difference
    # in either, or a probe that stopped flattening, shows here bit for bit.
    from aetherscan.pfb import ensure_pfb_response  # noqa: PLC0415
    from aetherscan.preprocessing import _pfb_flatten_bandpass  # noqa: PLC0415

    config, _, axis, _, _ = synthetic_cadence
    config.inference.bandpass_method = "pfb"
    cache_dir = Path(config.data_path) / "cache" / "pfb"
    geometry = (
        axis.coarse_channel_width,
        axis.n_coarse_channels,
        config.inference.pfb_taps_per_channel,
    )
    if cache == "present":
        ensure_pfb_response(cache_dir, *geometry)
    untouched = {path: path.read_bytes() for path in cache_dir.glob("*.npy")}
    flatten, method, note = location_probe.select_bandpass_flattener(config, axis)
    assert method == "pfb"
    assert bool(note) == (cache == "missing")
    assert cache_dir.exists() == (cache == "present")
    # Read-only: a usable cache is left exactly as it was found.
    assert {path: path.read_bytes() for path in cache_dir.glob("*.npy")} == untouched

    # The file a run reads, in its own directory so the next step cannot disturb it.
    run_path, _ = ensure_pfb_response(Path(config.data_path) / "cache" / "pfb_run", *geometry)
    if cache == "present":
        # Once the cache has been checked the flattener must not depend on the file; a version
        # that still hands the path to _pfb_flatten_bandpass reads these ones and fails below.
        for path in untouched:
            np.save(path, np.ones(axis.coarse_channel_width))
    rng = np.random.default_rng(476)
    for dtype in (np.float32, np.float64):
        channel = rng.normal(1000.0, 30.0, size=(16, axis.coarse_channel_width)).astype(dtype)
        expected = _pfb_flatten_bandpass(channel, response_path=run_path)
        flattened = flatten(channel)
        assert flattened.dtype == expected.dtype
        np.testing.assert_array_equal(flattened, expected)
        assert not np.array_equal(flattened, channel)


def test_pfb_with_one_coarse_channel_falls_back_to_the_spline_as_a_run_does(synthetic_cadence):
    config, _, axis, _, _ = synthetic_cadence
    config.inference.bandpass_method = "pfb"
    one_channel = replace(axis, n_coarse_channels=1)

    flatten, method, warning = location_probe.select_bandpass_flattener(config, one_channel)

    assert method == "spline"
    assert warning == (
        "PFB flattening needs at least two complete coarse channels; falling back to spline"
    )
    assert flatten.func.__name__ == "_spline_flatten_bandpass"
    assert flatten.keywords == {"spl_order": config.inference.spline_order}


def test_unknown_bandpass_method_is_refused(synthetic_cadence):
    # Reachable only through a hand-edited saved configuration; a run refuses it too.
    config, _, axis, _, _ = synthetic_cadence
    config.inference.bandpass_method = "median"
    with pytest.raises(ValueError, match="Unknown bandpass_method 'median'"):
        location_probe.select_bandpass_flattener(config, axis)


@pytest.mark.parametrize("refuses", [False, True], ids=["passes-through", "propagates-refusal"])
def test_load_scoring_assets_uses_shared_calibrator_loader(tmp_path, monkeypatch, caplog, refuses):
    from aetherscan import inference, models, seeding  # noqa: PLC0415
    from aetherscan.latent_variants import fit_probability_calibrator  # noqa: PLC0415

    encoder_path, rf_path, config_path = (
        str(tmp_path / name)
        for name in ("encoder.keras", "random_forest_test.joblib", "config.json")
    )
    for path in (encoder_path, rf_path, config_path):
        Path(path).touch()
    config = object.__new__(Config)
    vars(config).update(deepcopy(vars(get_config())))
    config.rf.calibration_active = True
    config.rf.calibration_method = "sigmoid"
    strategy = SimpleNamespace(scope=nullcontext, num_replicas_in_sync=1)
    monkeypatch.setattr(seeding, "seed_tensorflow", Mock())
    monkeypatch.setattr(inference.tf.keras.models, "load_model", Mock())
    monkeypatch.setattr(inference, "_derive_encode_model", Mock())
    monkeypatch.setattr(
        models, "RandomForestModel", lambda: SimpleNamespace(load=Mock(), model=object())
    )
    load_probability_calibrator = inference.load_probability_calibrator
    calibrator = None

    def record_calibrator(*args):
        nonlocal calibrator
        calibrator = load_probability_calibrator(*args)
        return calibrator

    refusal = ValueError("calibrator refused")
    load = Mock(side_effect=refusal if refuses else record_calibrator)
    monkeypatch.setattr(inference, "load_probability_calibrator", load)

    if refuses:
        with pytest.raises(ValueError) as refused:
            location_probe.load_scoring_assets(
                encoder_path, rf_path, config_path, config, strategy=strategy
            )
        assert refused.value is refusal
    else:
        path = tmp_path / "rf_calibrator_test.joblib"
        fitted = fit_probability_calibrator(np.array([0.1, 0.9]), np.array([0, 1]), min_isotonic=3)
        joblib.dump(fitted, path)
        with caplog.at_level(logging.INFO, logger=inference.__name__):
            assets = location_probe.load_scoring_assets(
                encoder_path, rf_path, config_path, config, strategy=strategy
            )
        assert assets.calibrator is calibrator
        assert (
            caplog.record_tuples.count(
                (
                    inference.__name__,
                    logging.INFO,
                    f"Loaded probability calibrator (sigmoid) from {path}",
                )
            )
            == 1
        )
    load.assert_called_once_with(rf_path, config)
    assert load.call_args.args[1] is config


def test_scoring_seeds_tensorflow_for_the_cadence_before_it_encodes(
    synthetic_cadence, probe_cli, monkeypatch
):
    # #476: two identical probe runs differed in the third decimal while TensorFlow was left
    # unseeded. The call must stay identical to a run's per-cadence seeding in inference.py,
    # seed_tensorflow(root_seed, False, 1, cadence_key); nothing else pins the two together.
    from aetherscan import seeding  # noqa: PLC0415

    _, paths, _, _, _ = synthetic_cadence
    cli, command, _ = probe_cli
    events = []
    assets = location_probe.load_scoring_assets()
    encode = assets.encoder_runner._distributed_encode

    def recording_encode(stamps):
        events.append("encode")
        return encode(stamps)

    assets.encoder_runner._distributed_encode = recording_encode
    monkeypatch.setattr(seeding, "seed_tensorflow", lambda *args: events.append(args))
    monkeypatch.setattr(sys, "argv", command)

    assert cli["main"]() == 0
    assert events == [(11, False, 1, seeding.cadence_content_key(paths)), "encode"]


@pytest.mark.parametrize("cache", ["missing", "wrong"])
def test_cli_gives_the_runs_numbers_without_a_usable_pfb_cache(
    synthetic_cadence, probe_cli, monkeypatch, capsys, cache
):
    # A run writes the PFB response it computes and reads it back. The read-only probe must
    # not switch method when that file is absent or stale: same response, same numbers (#476).
    from aetherscan.pfb import gen_coarse_channel_response  # noqa: PLC0415

    config, _, axis, _, _ = synthetic_cadence
    config.inference.bandpass_method = "pfb"
    taps = config.inference.pfb_taps_per_channel
    response_path = (
        Path(config.data_path)
        / "cache"
        / "pfb"
        / f"pfb_response_w{axis.coarse_channel_width}_c{axis.n_coarse_channels}_t{taps}.npy"
    )
    cli, command, output = probe_cli
    monkeypatch.setattr(sys, "argv", command)

    response_path.parent.mkdir(parents=True)
    np.save(
        response_path,
        gen_coarse_channel_response(axis.coarse_channel_width, axis.n_coarse_channels, taps),
    )
    assert cli["main"]() == 0
    with_cache = capsys.readouterr()
    csv_with_cache = output.read_bytes()
    assert with_cache.err == ""
    assert "bandpass=pfb," in with_cache.out

    if cache == "missing":
        response_path.unlink()
        reason = str(FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(response_path)))
    else:
        np.save(response_path, np.ones(axis.coarse_channel_width))
        reason = "it differs from the configured response"
    left_behind = response_path.read_bytes() if response_path.exists() else None

    assert cli["main"]() == 0
    without_cache = capsys.readouterr()
    assert without_cache.err == (
        f"WARNING: PFB response cache is not usable at {response_path} ({reason}); "
        "using the same response computed in memory and leaving the cache as it is\n"
    )
    assert without_cache.out == with_cache.out
    assert output.read_bytes() == csv_with_cache
    # Read-only: the cache is neither created nor repaired.
    assert (response_path.read_bytes() if response_path.exists() else None) == left_behind


def test_cli_prints_stamp_traceback_and_keeps_other_rows(
    synthetic_cadence, probe_cli, monkeypatch, capsys
):
    _, paths, axis, _, _ = synthetic_cadence
    # Invalidate one OFF observation in the edge stamp only.
    with h5py.File(paths[1], "r+") as handle:
        handle["data"][:, 0, :4] = -100
    third_frequency = axis.fch1 + axis.foff * 1600
    cli, command, output = probe_cli
    monkeypatch.setattr(
        sys, "argv", [*command, "--traceback", "--frequency-mhz", str(third_frequency)]
    )

    assert cli["main"]() == 0
    captured = capsys.readouterr()
    error = "ValueError: Stamp failed production log-normalization validation"
    assert captured.err.startswith("Traceback (most recent call last):\n")
    assert captured.err.endswith(f"{error}\n")
    assert f"stamp stage failed — {error}" in captured.out
    frequencies = [axis.fch1, axis.fch1 + axis.foff * 1400, third_frequency]
    lines = captured.out.splitlines()
    table_header = next(
        index for index, line in enumerate(lines) if line.startswith("Frequency MHz")
    )
    printed_rows = [line.split()[0] for line in lines[table_header + 2 : table_header + 5]]
    assert printed_rows == [f"{frequency:.9f}" for frequency in frequencies]
    with output.open(newline="") as handle:
        assert [row["status"] for row in csv.DictReader(handle)] == ["error", "ok", "ok"]


@pytest.mark.parametrize("value", [16.0, 6.0, None, True, 0, -1])
@pytest.mark.parametrize(
    ("argument", "field"),
    [
        ("num_observations", "data.num_observations"),
        ("time_bins", "data.time_bins"),
        ("stamp_width", "inference.stamp_width"),
        ("width_bin", "data.width_bin"),
        ("downsample_factor", "data.downsample_factor"),
    ],
)
def test_model_geometry_errors_requires_positive_integer_dimensions(argument, field, value):
    dimensions = {
        "num_observations": 6,
        "time_bins": 16,
        "stamp_width": 4096,
        "width_bin": 4096,
        "downsample_factor": 8,
    }
    dimensions[argument] = value
    assert list(location_probe.model_geometry_errors(**dimensions)) == [
        f"{field} must be a positive integer, got {value!r}"
    ]
