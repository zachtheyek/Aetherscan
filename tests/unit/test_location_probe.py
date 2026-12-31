"""Check location-probe reader parity and the CLI that uses it."""

from __future__ import annotations

import csv
import errno
import logging
import os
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


def test_cli_csv_reader_parity(synthetic_cadence, probe_cli, capsys):
    _, paths, _, _, reader = synthetic_cadence
    original = {path: array.copy() for path, array in reader.arrays.items()}
    cli, command, output = probe_cli
    args = cli["build_parser"]().parse_args([*command[1:], "--frequency-mhz", "-1"])
    cli["_run"](args)
    disk_csv = output.read_bytes()
    disk_stdout = capsys.readouterr().out
    rows = list(csv.DictReader(disk_csv.decode().splitlines()))
    assert [row["status"] for row in rows] == ["ok", "ok", "error"]
    assert all(np.isfinite(float(row["mc_mean"])) for row in rows[:2])

    cli["_run"](args, reader=reader)
    assert output.read_bytes() == disk_csv
    assert capsys.readouterr().out == disk_stdout
    for path in paths:
        np.testing.assert_array_equal(
            reader.arrays[path].view(np.uint32), original[path].view(np.uint32)
        )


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
