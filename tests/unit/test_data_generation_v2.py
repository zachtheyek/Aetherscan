"""Native shard replay, session isolation and v2 training call-site regressions."""

from __future__ import annotations

import contextlib
import csv
import importlib
import json
import multiprocessing
import os
import pickle
import runpy
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from weakref import ref

import numpy as np
import pytest
from skimage.transform import downscale_local_mean

import aetherscan.data_generation_v2 as generation_v2
from aetherscan.backgrounds import TOOL_VERSION, assign_partitions, load_background_shards
from aetherscan.config import get_config
from aetherscan.data_generation_v2 import (
    PARTITIONS,
    BackgroundPool,
    DataGeneratorV2,
    GenerationV2,
    _PlateReader,
    generate_round_v2,
    init_v2_worker,
    open_background_pool,
    partition_rows,
    spooled_background_pool,
)
from aetherscan.normalization import invert, normalize
from aetherscan.round_data import (
    RoundDataPaths,
    load_round_arrays,
    prepare_round_data_dir,
    validate_done_manifest,
)
from aetherscan.run_state import config_fingerprint
from aetherscan.seeding import STREAM_RF, derive_rng
from aetherscan.signal_model import (
    InjectionSpec,
    SignalParams,
    StampGeometry,
    line_power_for_snr,
    render_signal,
    tracks_coincide,
)


def write_shards(root, n_sessions=16, n_per_session=2, invalid=False, *, uniform_noise=False):
    """Use known Gaussian noise and both channel orientations on native plates."""
    root.mkdir()
    rng = np.random.default_rng(19)
    manifest = {
        "tool_version": TOOL_VERSION,
        "complete": True,
        "catalog_sha256": "a" * 64,
        "shards": [],
    }
    for session in range(n_sessions):
        name = f"session_{session}"
        rows = []
        scale = 10.0 ** (2 * (session % 4) - 2)
        factors = np.ones(6) if uniform_noise else np.array([0.4, 8, 1, 2, 3, 50])
        noise = scale * factors
        sigma = noise[None, :, None, None]
        array = rng.normal(32 * sigma, sigma, (n_per_session, 6, 16, 4096)).astype(np.float32)
        for row in range(n_per_session):
            info = {
                "plate_id": f"{session * n_per_session + row:064x}",
                "source_id": name,
                "partition_group": name,
                "partition_stratum": "L",
                "session": name,
                "band": "L",
                "foff_hz": 2.79 if session % 2 else -2.79,
                "tsamp_s": 15.0 if session % 2 else 20.0,
                "observation_start_mjd": json.dumps([60000 + i * 330 / 86400 for i in range(6)]),
                "noise_std": json.dumps(noise.tolist()),
                "category": "hit" if row % 2 else "random",
            }
            if invalid and session == 0 and row == 0:
                info["noise_std"] = "[1,1,1,0,1,1]"
                info["observation_start_mjd"] = "[60000,null,60001,60002,60003,60004]"
                array[row, 0] = 0
                array[row, 1, 0, 0] = -1
                array[row, 1, 0, 1] = np.nan
            if invalid and row == 0:
                if session == 1:
                    info["foff_hz"] = 0
                    info["tsamp_s"] = ""
                elif session == 2:
                    info["observation_start_mjd"] = json.dumps(
                        [60000 + i * 100 / 86400 for i in range(6)]
                    )
                elif session == 3:
                    info["observation_start_mjd"] = json.dumps([60000] * 6)
            rows.append(info)
        np.save(root / f"{name}.npy", array)
        with (root / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        manifest["shards"].append(
            {
                "npy": f"{name}.npy",
                "csv": f"{name}.csv",
                "sha256": {f"{name}.npy": f"{session:064x}", f"{name}.csv": f"{session + 1:064x}"},
            }
        )
    (root / "manifest.json").write_text(json.dumps(manifest))


@pytest.fixture
def prepared(tmp_path):
    directory = tmp_path / "backgrounds"
    write_shards(directory, invalid=True)
    config = get_config()
    config.training.generator = "v2"
    config.data.background_dir = str(directory)
    config.data.normalization = "cadence_minmax_log"
    config.training.num_samples_beta_vae = 80
    config.training.num_samples_rf = 80
    config.training.signal_injection_chunk_size = 80
    config.training.data_gen_task_size = 7
    return config, GenerationV2.from_config(config)


def read_records(paths, name):
    return np.load(paths.injection_paths[name], allow_pickle=False)


def _recreate_signal(signal):
    return SignalParams(
        signal["f0_hz"],
        signal["drift_hz_s"],
        signal["fwhm_hz"],
        signal["line_snr"],
        tuple(signal["panel_amplitude"]),
        signal["kind"].decode(),
        signal["matched_snr"],
    )


def _file_bytes(paths):
    return {file.name: file.read_bytes() for file in Path(paths.round_dir).iterdir()}


def _metadata_geometry(info):
    starts = np.asarray(json.loads(info.observation_start_mjd))
    return StampGeometry(
        6, 16, 4096, info.foff_hz, info.tsamp_s, tuple((starts - starts[0]) * 86400)
    )


def _average_panels(stamp):
    return np.stack([downscale_local_mean(panel, (1, 8)) for panel in stamp])


def test_round_bytes_invariant_to_workers(prepared, tmp_path):
    _, settings = prepared
    rounds = tmp_path / "rounds"
    first = RoundDataPaths.for_round(str(rounds), 1)
    generate_round_v2(settings, first, 80, 30, 270, 1)
    original = _file_bytes(first)
    with (
        spooled_background_pool(settings.background) as spool,
        multiprocessing.get_context("spawn").Pool(
            4, initializer=init_v2_worker, initargs=(spool,)
        ) as pool,
    ):
        generate_round_v2(replace(settings, task_size=11), first, 80, 30, 270, 1, pool=pool)
    assert _file_bytes(first) == original


def test_relaunch_regenerates_seeded_round_bytes(prepared, tmp_path):
    _, settings = prepared
    rounds = tmp_path / "rounds"
    first = RoundDataPaths.for_round(str(rounds), 1)
    other = RoundDataPaths.for_round(str(rounds), 2)
    generate_round_v2(settings, first, 80, 30, 270, 1)
    original = _file_bytes(first)
    generate_round_v2(replace(settings, seed=42), other, 80, 30, 270, 1)
    assert Path(other.main_path).read_bytes() != original["main.npy"]

    # A relaunch retains completed rounds for inspection and cleans the pending round and RF.
    rf = rounds / "rf"
    rf.mkdir()
    prepare_round_data_dir(
        str(rounds),
        start_round=2,
        expected_array_dtype=settings.array_dtype,
        expected_normalization=settings.normalization,
        expected_v2=True,
    )
    assert _file_bytes(first) == original
    assert not Path(other.round_dir).exists()
    assert not rf.exists()
    prepare_round_data_dir(
        str(rounds), start_round=1, expected_normalization=settings.normalization, expected_v2=True
    )
    assert not Path(first.round_dir).exists()
    generate_round_v2(settings, first, 80, 30, 270, 1)
    assert _file_bytes(first) == original


def test_workers_get_the_pool_by_path(prepared):
    # Initializer arguments larger than a pipe buffer (64 KiB on Linux) make a spawn-started
    # pool start its workers one at a time, each waiting for the previous one's imports. A
    # real pool is far larger, so workers are given a path instead of the object.
    _, settings = prepared
    plate = next(iter(settings.background.indices.values()))[0]
    plates = [replace(plate, index=i, plate_id=f"plate-{i}") for i in range(3000)]
    background = replace(settings.background, indices={(0, "random"): plates})
    assert len(pickle.dumps(background)) > 65536
    with spooled_background_pool(background) as spool:
        assert len(pickle.dumps((spool, None))) < 4096
        with open(spool, "rb") as stream:
            assert pickle.load(stream) == background
    assert not Path(spool).exists()


def test_v2_worker_leaves_sigterm_to_the_kernel(prepared, monkeypatch):
    """The default action, also in a worker forked from a process with a Python-level handler:
    such a handler can be lost by a thread about to sleep on the task queue's lock (#524)."""
    import signal  # noqa: PLC0415

    import aetherscan.data_generation_v2 as generation  # noqa: PLC0415

    _, settings = prepared
    monkeypatch.setattr(generation, "_reader", None)  # the initializer sets it; undone after
    before = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    signal.signal(signal.SIGTERM, lambda signum, frame: None)  # what a fork inherits
    try:
        with spooled_background_pool(settings.background) as spool:
            init_v2_worker(spool)
        assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL
        assert signal.getsignal(signal.SIGINT) is signal.SIG_IGN
    finally:
        for sig, handler in before.items():
            # getsignal() gives None for a handler that was not set from Python.
            signal.signal(sig, handler if handler is not None else signal.SIG_DFL)


def test_injection_replay_and_calibration(prepared, tmp_path):
    config, settings = prepared
    paths = RoundDataPaths(str(tmp_path / "round"), 1)
    manifest = generate_round_v2(settings, paths, 80, 30, 270, 1)
    assert manifest["rejection_counts"] == {
        "invalid_foff": 1,
        "invalid_noise_std": 1,
        "invalid_start": 1,
        "invalid_tsamp": 1,
        "negative_pixels": 1,
        "nonfinite_pixels": 1,
        "nonincreasing_starts": 1,
        "overlapping_observations": 1,
        "zero_observation": 1,
    }

    arrays, metadata = load_background_shards(config.data.background_dir)
    lookup = dict(zip(metadata.plate_id, metadata.itertuples(index=False), strict=True))
    assignment, _ = assign_partitions(metadata)
    plates = {p.plate_id: p for group in settings.background.indices.values() for p in group}
    round_data = load_round_arrays(paths)
    assert list(np.unique(round_data["labels"], return_counts=True)[1]) == [20] * 4
    assert list(read_records(paths, "true")["n_signals"]) == [1] * 40 + [2] * 40
    assert list(read_records(paths, "false")["n_signals"]) == [0] * 40 + [1] * 40
    for name in ("main", "true", "false"):
        records = read_records(paths, name)
        assert records.dtype["band"] == np.dtype("S16")
        np.testing.assert_array_equal(records["partition"], round_data["partition"])
        for row, record in enumerate(records):
            plate_id = record["plate_id"].decode()
            info = lookup[plate_id]
            plate = plates[plate_id]
            geometry = _metadata_geometry(info)
            reference = np.median(json.loads(info.noise_std))
            assert plate.geometry == geometry
            assert record["noise_ref"] == reference
            assert PARTITIONS[record["partition"]] == assignment[info.session]
            assert record["category"].decode() == info.category
            assert record["band"].decode() == info.band
            signals = record["signals"][: record["n_signals"]]
            injected = arrays[plate.shard][plate.row].copy()
            for signal in signals:
                if signal["kind"] == b"eti":
                    np.testing.assert_array_equal(signal["panel_amplitude"], [1, 0, 1, 0, 1, 0])
                elif name != "main":
                    assert signal["kind"] == b"rfi_all"
                    np.testing.assert_array_equal(signal["panel_amplitude"], np.ones(6))
                assert signal["line_power"] == pytest.approx(
                    line_power_for_snr(signal["line_snr"], reference, 16), rel=1e-12, abs=0
                )
                rendered = render_signal(_recreate_signal(signal), geometry, signal["line_power"])
                injected = (injected + rendered).astype(np.float32)
            if len(signals) == 2:
                assert not tracks_coincide(*map(_recreate_signal, signals), geometry, 0, 0)
            replay, _ = normalize(settings.normalization, _average_panels(injected))
            stored = round_data["concatenated" if name == "main" else name][row]
            np.testing.assert_array_equal(replay.astype(np.float16), stored)


@pytest.mark.parametrize("snr_definition", ["matched", "line"])
def test_matched_snr_measured_at_model_resolution(prepared, tmp_path, snr_definition):
    _, settings = prepared
    directory = tmp_path / "gaussian"
    write_shards(directory, uniform_noise=True)
    background = open_background_pool(str(directory), 8, 4096)
    spec = replace(
        settings.spec,
        snr_definition=snr_definition,
        matched_downsample=1 if snr_definition == "line" else 8,
    )
    settings = replace(settings, spec=spec, background=background, array_dtype="float32")
    paths = RoundDataPaths(str(tmp_path / "gaussian_round"), 1)
    generate_round_v2(settings, paths, 80, 30, 270, 1)
    records = read_records(paths, "main")
    arrays, metadata = load_background_shards(directory)
    lookup = {info.plate_id: info for info in metadata.itertuples(index=False)}
    plates = {p.plate_id: p for group in background.indices.values() for p in group}
    data = load_round_arrays(paths)
    linear = invert(
        settings.normalization, data["concatenated"].astype(np.float64), data["lognorm"]
    )
    kinds_seen = {1: set(), 2: set()}
    for row, record in enumerate(records):
        signals = record["signals"][: record["n_signals"]]
        if not len(signals):
            continue
        key = record["plate_id"].decode()
        plate, info = plates[key], lookup[key]
        sigma = json.loads(info.noise_std)[0]
        noise_averaged = sigma / np.sqrt(8)
        residual = linear[row] - _average_panels(arrays[plate.shard][plate.row])
        geometry = _metadata_geometry(info)
        templates = np.stack(
            [
                _average_panels(render_signal(_recreate_signal(signal), geometry, 1.0))
                for signal in signals
            ]
        )
        measured = np.zeros((len(signals), 6))
        for obs in range(6):
            design = templates[:, obs].reshape(len(signals), -1).T
            norms = np.linalg.norm(design, axis=0)
            active = norms > 0
            if active.any():
                # Fit both unit-norm tracks jointly: each coefficient is its matched S/N.
                measured[active, obs] = np.linalg.lstsq(
                    design[:, active] / norms[active],
                    residual[obs].ravel() / noise_averaged,
                    rcond=None,
                )[0]
        for signal, per_obs in zip(signals, measured, strict=True):
            kind = signal["kind"]
            kinds_seen[len(signals)].add(kind)
            active_snr = (
                per_obs[::2] if kind == b"rfi_weak_off" else per_obs[signal["panel_amplitude"] > 0]
            )
            # A unit matched filter has noise standard deviation 1. Subtracting the
            # actual Gaussian draw cancels it, so allow 1% of that sigma for rounding.
            np.testing.assert_allclose(active_snr.mean(), signal["matched_snr"], rtol=0, atol=0.01)
    for kinds in kinds_seen.values():
        assert b"eti" in kinds and any(kind.startswith(b"rfi_") for kind in kinds)


@pytest.fixture(scope="module")
def manifest_case(tmp_path_factory):
    directory = tmp_path_factory.mktemp("v2_manifest")
    write_shards(directory / "shards")
    settings = GenerationV2(
        background=open_background_pool(str(directory / "shards"), 8, 4096),
        spec=InjectionSpec(),
        downsample=8,
        normalization="cadence_minmax_log",
        train_fraction=0.8,
        period=20,
        hit_fraction=0.5,
        chunk_size=80,
        task_size=7,
        workers=1,
        array_dtype="float16",
        seed=11,
    )
    paths = RoundDataPaths.for_round(str(directory), 1)
    generate_round_v2(settings, paths, 80, 30, 270, 1)
    return settings, paths


_REQUEST_KEYS = (
    "generator_version",
    "injection_spec",
    "clustering_override",
    "background",
    "rejection_counts",
    "rejected_plates_sha256",
    "partition_period",
    "partition_fractions",
    "hit_fraction",
    "snr",
    "snr_base",
    "snr_range",
    "downsample_factor",
    "seed",
    "seed_round",
    "chunk_size",
    "round_seed",
)


@pytest.mark.parametrize("field", _REQUEST_KEYS)
def test_manifest_refuses_each_changed_request_field(manifest_case, field):
    settings, paths = manifest_case
    request = settings.request(paths, 30, 270, 1)
    assert field in request
    assert set(request) == set(_REQUEST_KEYS)
    assert validate_done_manifest(
        paths,
        80,
        settings.array_dtype,
        expected_normalization=settings.normalization,
        expected_v2=request,
    )
    changed = {**request, field: {"changed": field}}
    assert (
        validate_done_manifest(
            paths,
            80,
            settings.array_dtype,
            expected_normalization=settings.normalization,
            expected_v2=changed,
        )
        is None
    )


def test_manifest_covers_generator_normalisation_and_sidecars(prepared, tmp_path):
    _, settings = prepared
    paths = RoundDataPaths(str(tmp_path / "round"), 1)
    manifest = generate_round_v2(settings, paths, 80, 30, 270, 1)
    assert manifest["rejected_plates"] == settings.background.rejected
    assert manifest["rejected_plates"]
    assert "rejected_plates" not in settings.request(paths, 30, 270, 1)
    assert settings.validate(paths, 80, 30, 270, 1)
    rejected = {**settings.background.rejected, "invalid_foff": ["f" * 64]}
    changed = replace(settings, background=replace(settings.background, rejected=rejected))
    assert changed.request(paths, 30, 270, 1)["rejection_counts"] == manifest["rejection_counts"]
    assert changed.validate(paths, 80, 30, 270, 1) is None
    assert (
        replace(settings, normalization="observation_minmax_log").validate(paths, 80, 30, 270, 1)
        is None
    )
    assert validate_done_manifest(paths, expected_normalization=settings.normalization) is None
    np.save(paths.partition_path, np.zeros(80, dtype=np.uint8))
    assert settings.validate(paths, 80, 30, 270, 1) is None


def test_rejected_plate_digest_is_independent_of_order():
    pool = BackgroundPool((), {}, {"first": ["a", "b"], "second": ["c"]}, {})
    reordered = replace(pool, rejected={"second": ["c"], "first": ["b", "a"]})
    assert reordered.rejected_plates_sha256 == pool.rejected_plates_sha256


@pytest.mark.parametrize("fraction", [0.0, 0.25, 1.0])
def test_realised_hit_fraction(prepared, tmp_path, fraction):
    _, settings = prepared
    paths = RoundDataPaths(str(tmp_path / "hits"), 1)
    generate_round_v2(replace(settings, hit_fraction=fraction), paths, 160, 30, 270, 1)
    hits = sum(
        np.count_nonzero(read_records(paths, name)["category"] == b"hit")
        for name in ("main", "true", "false")
    )
    size = 3 * 160
    # Five binomial standard deviations across all three arrays. Endpoints are exact.
    assert abs(hits - size * fraction) <= 5 * np.sqrt(size * fraction * (1 - fraction))


def test_rf_partitions_trimming_curriculum_and_legacy_indices(prepared, tmp_path):
    from aetherscan.train import (  # noqa: PLC0415
        TrainingPipeline,
        _rf_evaluation_indices,
        _training_indices,
    )

    config, settings = prepared
    config.training.num_training_rounds = 3
    config.training.curriculum_schedule = "linear"
    pipeline = TrainingPipeline.__new__(TrainingPipeline)
    pipeline.config = config
    pipeline._v2_generation = settings
    assert [pipeline._calculate_curriculum_snr(i) for i in range(3)] == [
        (30, 270),
        (16.75, 283.25),
        (3.5, 296.5),
    ]
    base, span = pipeline._rf_snr_range()
    paths = RoundDataPaths(str(tmp_path / "rf"), 0)
    generate_round_v2(settings, paths, 80, base, span, 4)
    data = load_round_arrays(paths)
    partition = data["partition"]
    np.testing.assert_array_equal(np.bincount(partition), [56, 12, 12])
    train, val, n_train, n_val = _training_indices(
        data["labels"], partition, 0.8, 10, 7, np.random.default_rng(11)
    )
    assert (len(train), len(val), n_train, n_val) == (50, 21, 56, 24)
    np.testing.assert_array_equal(partition[train], 0)
    assert (partition[val] != 0).all()
    rf_indices = _rf_evaluation_indices(
        len(val), partition[val], 0.50, 0.25, derive_rng(11, STREAM_RF, 1)
    )
    selection, calibration, test, rule = rf_indices
    assert rule == "session_partition"
    np.testing.assert_array_equal(np.sort(np.concatenate(rf_indices[:3])), np.arange(len(val)))
    np.testing.assert_array_equal(partition[val[test]], 2)
    np.testing.assert_array_equal(partition[val[np.r_[selection, calibration]]], 1)
    _, metadata = load_background_shards(config.data.background_dir)
    sessions = dict(zip(metadata.plate_id, metadata.session, strict=True))
    records = read_records(paths, "main")
    session_sets = [
        {sessions[key.decode()] for key in records["plate_id"][partition == part]}
        for part in range(3)
    ]
    assert all(session_sets[i].isdisjoint(session_sets[j]) for i in range(3) for j in range(i))
    old = _rf_evaluation_indices(37, None, 0.50, 0.25, derive_rng(11, STREAM_RF, 1))
    expected = derive_rng(11, STREAM_RF, 1).permutation(37)
    for actual, wanted in zip(
        old[:3], (expected[:18], expected[18:27], expected[27:]), strict=True
    ):
        np.testing.assert_array_equal(actual, wanted)
    with pytest.raises(ValueError, match="assigns no rows"):
        partition_rows(80, 2, 0.8, True)


def test_startup_and_legacy_fingerprint(prepared):
    config, _ = prepared
    current = config.to_dict()
    other = config.to_dict()
    other["training"]["hit_fraction"] = 0.75
    assert config_fingerprint(current) != config_fingerprint(other)
    current["training"]["generator"] = other["training"]["generator"] = "legacy"
    assert config_fingerprint(current) == config_fingerprint(other)
    config.training.injection_spec = dict(config.to_dict()["training"]["injection_spec"])
    config.training.injection_spec["matched_downsample"] = 1
    with pytest.raises(ValueError, match="matched_downsample 1.*downsample_factor 8"):
        GenerationV2.from_config(config)
    config.data.normalization = "legacy_split"
    with pytest.raises(ValueError, match="--background-dir <dir> --normalization"):
        GenerationV2.from_config(config)


def test_spawned_producer_generates_encoder_and_forest(prepared, tmp_path, monkeypatch):
    from unittest.mock import Mock  # noqa: PLC0415

    from aetherscan.round_data import RoundDataProducer  # noqa: PLC0415
    from aetherscan.train import TrainingPipeline  # noqa: PLC0415

    config, settings = prepared
    settings = replace(settings, workers=2)
    record_stage = Mock()
    monkeypatch.setattr("aetherscan.round_data.record_stage", record_stage)
    base_dir = tmp_path / "overlap"
    base_dir.mkdir()
    paths = RoundDataPaths.for_round(str(base_dir), 1)
    forest = RoundDataPaths(str(base_dir / "rf"), 0)
    encoder_expected = RoundDataPaths.for_round(str(tmp_path / "direct"), 1)
    forest_expected = RoundDataPaths(str(tmp_path / "direct" / "rf"), 0)
    encoder_manifest = generate_round_v2(settings, encoder_expected, 80, 30, 270, 1)
    forest_manifest = generate_round_v2(settings, forest_expected, 80, 3.5, 296.5, 2)
    db = Mock()
    # The producer's arguments come from the method the round loop calls, so the v2 side
    # of that mapping is what runs here. The v2 path reads the settings object, the sample
    # count, the directory, the database and the tag from it, plus the array dtype and the
    # normalization — the request loop's validate_done_manifest checks those two on both
    # branches, so the repeat request below (the reuse short-circuit) pins them.
    pipeline = TrainingPipeline.__new__(TrainingPipeline)
    pipeline.config = config
    pipeline.db = db
    pipeline._round_data_base_dir = str(base_dir)
    producer = RoundDataProducer(**pipeline._round_producer_kwargs(settings))
    producer.start()
    try:
        producer.request_generation(1, 30, 270)
        assert producer.await_round(1) == encoder_manifest
        producer.request_generation(2, 3.5, 296.5, dir_name="rf", n_samples=80)
        assert producer.await_round(2) == forest_manifest
        assert db.write_injection_stats_bulk.call_count == 16
        producer.request_generation(1, 30, 270)
        assert producer.await_round(1) == encoder_manifest
    finally:
        producer.shutdown()
    assert db.write_injection_stats_bulk.call_count == 16
    assert record_stage.call_count == 2
    assert _file_bytes(paths) == _file_bytes(encoder_expected)
    assert _file_bytes(forest) == _file_bytes(forest_expected)
    records = read_records(paths, "main")
    matched = next(
        row
        for row in db.write_injection_stats_bulk.call_args_list[2].args[0]
        if row["stat_name"] == "eti_snr" and row["sample_index"] == 0
    )
    assert matched["value"] == records["signals"][40, 0]["matched_snr"]


@pytest.mark.parametrize("phase", ["idle", "generating"])
def test_sigterm_to_the_producer_removes_the_spool_and_its_workers(
    prepared, tmp_path, monkeypatch, phase
):
    # The v2 workers reach the backgrounds through a spool file that the producer owns. A
    # producer that is told to stop (the manager's close, or the parent's death) must take
    # the file and its workers with it. Written by the independent reviewer of the restack;
    # it fails when the handler does not close the spool.
    import time  # noqa: PLC0415
    from unittest.mock import Mock  # noqa: PLC0415

    import psutil  # noqa: PLC0415

    from aetherscan.round_data import RoundDataProducer  # noqa: PLC0415

    _, settings = prepared
    settings = replace(settings, workers=2)
    spool_dir = tmp_path / "spool"
    spool_dir.mkdir()
    monkeypatch.setenv("TMPDIR", str(spool_dir))  # the spawned producer's mkstemp follows it
    monkeypatch.setattr("aetherscan.round_data.record_stage", Mock())
    base_dir = tmp_path / "overlap"
    base_dir.mkdir()
    producer = RoundDataProducer(
        base_dir=str(base_dir),
        n_samples=800,
        shm_name=None,
        background_shape=(),
        background_dtype="float32",
        n_processes=2,
        width_bin=512,
        num_observations=6,
        time_bins=16,
        chunk_size=80,
        task_size=7,
        freq_resolution=2.79,
        time_resolution=18,
        db=Mock(),
        tag="test-v2",
        array_dtype="float16",
        normalization=settings.normalization,
        v2=settings,
    )
    producer.start()
    workers = []
    try:
        process = psutil.Process(producer._process.pid)
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            spools = list(spool_dir.glob("aetherscan_background_pool_*"))
            workers = [
                child
                for child in process.children(recursive=True)
                if "resource_tracker" not in " ".join(child.cmdline())
            ]
            if spools and len(workers) >= 2:
                break
            time.sleep(0.2)
        assert spools and len(workers) >= 2, "the producer's pool never came up"
        if phase == "generating":
            producer.request_generation(1, 30, 270)
            time.sleep(1.0)
        producer._process.terminate()
        producer._process.join(30)
        assert producer._process.exitcode is not None, "the producer ignored SIGTERM"
        time.sleep(1.0)
        assert list(spool_dir.glob("aetherscan_background_pool_*")) == []

        def still_running(worker):
            # Exited is not running, whether reported as a zombie or as dead (#649; keep in
            # step with round_data._EXITED_STATUSES); and a worker may vanish between the
            # two looks.
            try:
                return worker.is_running() and worker.status() not in (
                    psutil.STATUS_ZOMBIE,
                    psutil.STATUS_DEAD,
                )
            except psutil.NoSuchProcess:
                return False

        assert [worker.pid for worker in workers if still_running(worker)] == []
    finally:
        for worker in workers:
            with contextlib.suppress(psutil.Error):
                worker.kill()
        producer.shutdown(timeout=5)


def test_v2_cli_overrides_and_training_only_config(prepared, tmp_path):
    from aetherscan.cli import (  # noqa: PLC0415
        apply_args_to_config,
        apply_saved_config,
        setup_argument_parser,
    )

    config, _ = prepared
    config.training.generator = "legacy"
    spec_path = tmp_path / "override.json"
    spec_path.write_text('{"fwhm_max_hz": 50}')
    args = setup_argument_parser().parse_args(
        [
            "train",
            "--generator",
            "v2",
            "--background-dir",
            config.data.background_dir,
            "--normalization",
            "observation_minmax_log",
            "--injection-spec",
            str(spec_path),
        ]
    )
    apply_args_to_config(args)
    assert config.training.generator == "v2"
    assert config.training.injection_spec["fwhm_max_hz"] == 50
    assert config.training.injection_spec["version"] == 2
    saved = tmp_path / "saved.json"
    saved.write_text(json.dumps(config.to_dict()))
    config.training.generator = "legacy"
    config.training.injection_spec = None
    config.data.background_dir = None
    apply_saved_config(str(saved))
    assert config.training.generator == "legacy"
    assert config.training.injection_spec is None
    assert config.data.background_dir is None
    assert config.data.normalization == "observation_minmax_log"


def test_train_entrypoint_uses_v2_before_legacy_background_loader(prepared, monkeypatch):
    from unittest.mock import Mock  # noqa: PLC0415

    from aetherscan import main  # noqa: PLC0415

    config, _ = prepared
    strategy = object()
    preprocessor = Mock(side_effect=AssertionError("the legacy background loader was invoked"))
    train = Mock()
    monkeypatch.setattr(main, "setup_gpu_strategy", lambda: strategy)
    monkeypatch.setattr(main, "DataPreprocessor", preprocessor)
    monkeypatch.setattr(main, "run_training_pipeline", train)
    monkeypatch.setattr(main, "_post_benchmark_report", Mock())
    monkeypatch.setattr(main, "_report_final_training_status", Mock())
    main.train_command()
    assert isinstance(train.call_args.kwargs["background_data"], GenerationV2)
    assert train.call_args.kwargs["strategy"] is strategy
    assert config.training.generator == "v2"
    preprocessor.assert_not_called()

    config.data.background_dir = None
    train.reset_mock()
    with pytest.raises(SystemExit, match="1"):
        main.train_command()
    train.assert_not_called()


def test_trimming_uses_only_supplied_rng():
    from aetherscan.train import _training_indices  # noqa: PLC0415

    partition = partition_rows(80, 20, 0.8, True)
    labels = np.repeat("true_only_eti", len(partition))
    global_before = np.random.get_state()
    first = _training_indices(labels, partition, 0.8, 10, 7, np.random.default_rng(11))
    again = _training_indices(labels, partition, 0.8, 10, 7, np.random.default_rng(11))
    other = _training_indices(labels, partition, 0.8, 10, 7, np.random.default_rng(92))
    global_after = np.random.get_state()
    assert global_before[0] == global_after[0]
    np.testing.assert_array_equal(global_before[1], global_after[1])
    assert global_before[2:] == global_after[2:]
    for actual, repeated, changed in zip(first[:2], again[:2], other[:2], strict=True):
        np.testing.assert_array_equal(actual, repeated)
        assert not np.array_equal(actual, changed)


def _rewrite_shard_table(path, change):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    change(rows)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def test_pool_refuses_session_spanning_two_partitions(prepared):
    config, _ = prepared
    directory = Path(config.data.background_dir)
    _, metadata = load_background_shards(directory)
    assignments, _ = assign_partitions(metadata)
    train = next(group for group, part in assignments.items() if part == "train")
    val = next(group for group, part in assignments.items() if part == "validation")
    _rewrite_shard_table(directory / f"{val}.csv", lambda rows: rows[0].update(session=train))
    with pytest.raises(ValueError, match=f"Session '{train}' spans partitions"):
        open_background_pool(str(directory), 8, 4096)


def test_metadata_column_missing_in_one_shard_is_reported(prepared):
    config, _ = prepared
    directory = Path(config.data.background_dir)

    def drop_session(rows):
        for row in rows:
            del row["session"]

    _rewrite_shard_table(directory / "session_0.csv", drop_session)
    with pytest.raises(ValueError, match="session_0.csv is missing metadata columns: session"):
        open_background_pool(str(directory), 8, 4096)


def test_band_limit_is_in_utf8_bytes(prepared):
    config, _ = prepared
    directory = Path(config.data.background_dir)
    _rewrite_shard_table(directory / "session_4.csv", lambda rows: rows[0].update(band="é" * 9))
    with pytest.raises(ValueError, match="band exceeds 16 UTF-8 bytes"):
        open_background_pool(str(directory), 8, 4096)


@pytest.mark.parametrize("plate_id", ["a" * 65, "é"])
def test_plate_id_must_fit_in_record(prepared, plate_id):
    config, _ = prepared
    directory = Path(config.data.background_dir)
    _rewrite_shard_table(
        directory / "session_4.csv", lambda rows: rows[0].update(plate_id=plate_id)
    )
    with pytest.raises(ValueError, match="plate_id .* must fit in 64 ASCII bytes") as error:
        open_background_pool(str(directory), 8, 4096)
    assert repr(plate_id) in str(error.value)


def test_compiler_pixel_checks_skip_only_the_pixel_scan(prepared, caplog):
    config, settings = prepared
    directory = Path(config.data.background_dir)
    caplog.set_level("INFO", logger="aetherscan.data_generation_v2")
    open_background_pool(str(directory), 8, 4096)
    assert "Background pixel checks took" in caplog.text
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["plate_checks"] = {"version": 2}
    manifest_path.write_text(json.dumps(manifest))
    trusted = open_background_pool(str(directory), 8, 4096)
    assert "Trusting compiler plate checks version 2; skipping pixel scan" in caplog.text
    pixel_reasons = {"nonfinite_pixels", "negative_pixels", "zero_observation"}
    assert trusted.rejected == {
        reason: plates
        for reason, plates in settings.background.rejected.items()
        if reason not in pixel_reasons
    }


@pytest.mark.parametrize(
    ("width", "dtype", "reported"),
    [(32, np.float32, r"\(2, 6, 16, 32\) float32"), (4096, np.float64, r"4096\) float64")],
)
def test_trusted_compiler_shards_still_require_shape_and_dtype(prepared, width, dtype, reported):
    config, _ = prepared
    directory = Path(config.data.background_dir)
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["plate_checks"] = {"version": 1}
    manifest_path.write_text(json.dumps(manifest))
    np.save(directory / "session_0.npy", np.zeros((2, 6, 16, width), dtype=dtype))
    with pytest.raises(ValueError, match=f"Expected a float32 .* shard, got .*{reported}$"):
        open_background_pool(str(directory), 8, 4096)


def test_a_set_with_more_shards_than_the_file_limit_opens(tmp_path):
    """#552: start-up held every shard open at once, and the first full-size set (1,200
    shards) met the default limit of 1,024 open files. Here the limit leaves room for about
    ten descriptors and the set has 24 shards."""
    resource = pytest.importorskip("resource")
    listing = next((path for path in ("/proc/self/fd", "/dev/fd") if os.path.isdir(path)), None)
    if listing is None:
        pytest.skip("no descriptor listing on this platform")
    importlib.import_module("pandas")  # the loader imports it lazily; not under the lowered limit
    shards = 24
    directory = tmp_path / "many"
    write_shards(directory, n_sessions=shards, n_per_session=1)
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    # The limit is on descriptor NUMBERS: choose it so that ten numbers below it are free
    # (eleven, in fact: the listing counts its own descriptor, which is closed by now).
    taken = sorted(int(name) for name in os.listdir(listing) if name.isdigit())
    limit = next(n for n in range(10, 65536) if n - sum(fd < n for fd in taken) == 10)
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (limit, hard))
        background = open_background_pool(str(directory), 8, 4096)
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
    assert len(background.paths) == shards
    assert sum(len(plates) for plates in background.indices.values()) == shards


def test_startup_refuses_a_shard_replaced_after_its_rows_were_counted(tmp_path, monkeypatch):
    """Start-up counts each shard's rows in the loader and opens the shard again to read it.
    A shard swapped in between for one of another length would pair pixels with the wrong
    metadata rows; it is refused."""
    directory = tmp_path / "set"
    write_shards(directory, n_sessions=6, n_per_session=2)
    loader = generation_v2.load_background_shards

    def replace_one_after_loading(root):
        result = loader(root)
        victim = Path(root) / "session_3.npy"
        np.save(victim, np.load(victim)[:1])
        return result

    monkeypatch.setattr(generation_v2, "load_background_shards", replace_one_after_loading)
    with pytest.raises(
        ValueError, match=r"session_3\.npy has a row count of 1 where the loaded compile had 2"
    ):
        open_background_pool(str(directory), 8, 4096)


def test_startup_has_at_most_two_shards_open_at_once(tmp_path, monkeypatch):
    directory = tmp_path / "many"
    write_shards(directory, n_sessions=12, n_per_session=1)
    opened, most = [], [0]
    load = np.load

    def tracking(path, *args, **kwargs):
        array = load(path, *args, **kwargs)
        opened[:] = [alive for alive in opened if alive() is not None]
        opened.append(ref(array))
        most[0] = max(most[0], len(opened))
        return array

    monkeypatch.setattr(np, "load", tracking)
    open_background_pool(str(directory), 8, 4096)
    # Two at the moment the loop moves on: the shard just finished and the one just opened.
    assert 1 <= most[0] <= 2


def test_plate_reader_releases_least_recently_used_map_and_has_no_cycle(tmp_path):
    path = str(tmp_path / "shard.npy")
    np.save(path, np.zeros(1, dtype=np.float32))
    reader = _PlateReader(BackgroundPool((path,) * 9, {}, {}, {}))
    first = ref(reader.open_shard(0))
    second = ref(reader.open_shard(1))
    for index in range(2, 8):
        reader.open_shard(index)
    assert reader.open_shard(0) is first()
    reader.open_shard(8)
    assert first() is not None
    assert second() is None
    reader_ref = ref(reader)
    del reader
    assert reader_ref() is None
    assert first() is None


@pytest.mark.parametrize("initial,final", [(20, 30), (30, 0), (300, 20), (30, float("nan"))])
def test_startup_recognises_invalid_snr_curricula(prepared, initial, final):
    config, _ = prepared
    config.training.v2_snr_min_initial = initial
    config.training.v2_snr_min_final = final
    with pytest.raises(ValueError, match="v2_snr_min_final <= v2_snr_min_initial < snr_max"):
        GenerationV2.from_config(config)


def test_startup_rejects_unbalanced_chunk_period(prepared):
    config, _ = prepared
    config.training.signal_injection_chunk_size = 40
    with pytest.raises(ValueError, match="chunk_size 40.*partition_period 20.*such as 80"):
        GenerationV2.from_config(config)


@pytest.mark.parametrize("field", ["num_samples_beta_vae", "num_samples_rf"])
def test_startup_rejects_unbalanced_partial_chunk(prepared, field):
    config, _ = prepared
    config.training.signal_injection_chunk_size = 160
    setattr(config.training, field, 244)
    with pytest.raises(ValueError, match=f"{field} 244.*trailing chunk of 84.*{field} 240"):
        GenerationV2.from_config(config)


@pytest.mark.parametrize("round_idx", [0, 1])
def test_aligned_partial_chunk_covers_the_same_partitions_in_each_quarter(
    prepared, tmp_path, round_idx
):
    config, _ = prepared
    config.training.signal_injection_chunk_size = 160
    config.training.num_samples_beta_vae = config.training.num_samples_rf = 240
    settings = GenerationV2.from_config(config)
    paths = RoundDataPaths.for_round(str(tmp_path), round_idx)
    generate_round_v2(settings, paths, 240, 30, 270, 1)
    quarters = np.load(paths.partition_path)[160:].reshape(4, 20)
    expected = partition_rows(20, 20, settings.train_fraction, rf=round_idx == 0)
    np.testing.assert_array_equal(quarters, np.tile(expected, (4, 1)))
    labels = np.load(paths.labels_path)[160:].reshape(4, 20)
    subtypes = ["false_no_signal", "false_with_rfi", "true_only_eti", "true_eti_rfi"]
    np.testing.assert_array_equal(labels, np.tile(subtypes, (20, 1)).T)


@pytest.mark.parametrize(("flags", "period"), [([], 16), (["--partition-period", "8"], 8)])
def test_v2_benchmark_args_pass_generation_preflight(prepared, monkeypatch, flags, period):
    config, _ = prepared
    benchmark = Path(__file__).resolve().parents[2] / "benchmarks" / "bench_datagen.py"
    monkeypatch.syspath_prepend(str(benchmark.parent))
    monkeypatch.setattr(
        sys, "argv", [str(benchmark), "--background-dir", config.data.background_dir, *flags]
    )
    from_config = GenerationV2.from_config

    def stop_after_preflight(benchmark_config):
        settings = from_config(benchmark_config)
        assert settings.chunk_size == 4096
        assert settings.period == period
        raise RuntimeError("v2 benchmark preflight passed")

    monkeypatch.setattr(GenerationV2, "from_config", staticmethod(stop_after_preflight))
    with pytest.raises(RuntimeError, match="^v2 benchmark preflight passed$"):
        runpy.run_path(str(benchmark), run_name="__main__")


def test_training_fingerprint_allows_moving_background_dir(prepared):
    config, settings = prepared
    original = config.to_dict()
    original["training"]["background_identity"] = settings.background.identity
    moved = {**original, "data": {**original["data"], "background_dir": "/new/location"}}
    assert config_fingerprint(moved) == config_fingerprint(original)
    moved["training"] = {**original["training"], "background_identity": {"catalog_sha256": "new"}}
    assert config_fingerprint(moved) != config_fingerprint(original)


def test_cli_help_and_legacy_config_without_scientific_dependencies():
    command = """
import runpy
import sys

sys.path.insert(0, 'src')
def check_science_import(event, arguments):
    if event == 'import' and arguments[0].split('.')[0] in {'numpy', 'scipy'}:
        raise AssertionError(f'unexpected import: {arguments[0]}')
sys.addaudithook(check_science_import)
from aetherscan.config import init_config
config = init_config()
assert config.training.injection_spec is None
assert 'numpy' not in sys.modules and 'scipy' not in sys.modules
# Bypass the existing numpy-derived RF seed to isolate legacy spec serialization.
config.resolved_rf_seed = lambda: 17
assert config.to_dict()['training']['injection_spec'] is None
sys.argv = ['utils/print_cli_help.py', 'train']
runpy.run_path(sys.argv[0], run_name='__main__')
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", command], check=False, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert "usage: train" in result.stdout


def test_generate_round_reports_uninitialized_manager(monkeypatch):
    """get_manager() only warns on a missing instance, so the call site owns the hard failure."""
    monkeypatch.setattr("aetherscan.manager.get_manager", lambda: None)
    generator = DataGeneratorV2(None, None, "tag")
    with pytest.raises(ValueError, match="get_manager\\(\\) returned None"):
        generator.generate_round(None, 1, 10.0, 5.0, 0)


def test_v2_module_import_without_tensorflow():
    command = """
import sys

sys.path.insert(0, 'src')
sys.modules['tensorflow'] = None
import aetherscan.data_generation_v2
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", command], check=False, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
