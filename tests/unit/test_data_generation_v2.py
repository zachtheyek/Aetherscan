"""Native shard replay, session isolation and v2 training call-site regressions."""

from __future__ import annotations

import csv
import json
import multiprocessing
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from skimage.transform import downscale_local_mean

from aetherscan.backgrounds import assign_partitions, load_background_shards
from aetherscan.config import get_config
from aetherscan.data_generation_v2 import (
    PARTITIONS,
    GenerationV2,
    generate_round_v2,
    init_v2_worker,
    partition_rows,
)
from aetherscan.normalization import normalize
from aetherscan.round_data import RoundDataPaths, load_round_arrays, validate_done_manifest
from aetherscan.run_state import config_fingerprint
from aetherscan.seeding import STREAM_RF, derive_rng
from aetherscan.signal_model import SignalParams, StampGeometry, render_signal, tracks_coincide


def write_shards(root, n_sessions=16, n_per_session=2, invalid=False):
    root.mkdir()
    rng = np.random.default_rng(19)
    manifest = {"catalog_sha256": "a" * 64, "shards": []}
    for session in range(n_sessions):
        name = f"session_{session}"
        rows = []
        array = rng.uniform(19, 21, (n_per_session, 6, 16, 4096)).astype(np.float32)
        for row in range(n_per_session):
            info = {
                "plate_id": f"{session * n_per_session + row:064x}",
                "source_id": name,
                "partition_group": name,
                "partition_stratum": "L",
                "session": name,
                "band": "L",
                "foff_hz": -2.79,
                "tsamp_s": 18.0,
                "observation_start_mjd": json.dumps([60000 + i * 330 / 86400 for i in range(6)]),
                "noise_std": "[1,1,1,1,1,1]",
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


def test_deterministic_round_and_injection_replay(prepared, tmp_path):
    config, settings = prepared
    first, second, third = [RoundDataPaths(str(tmp_path / str(i)), 1) for i in range(3)]
    manifest = generate_round_v2(settings, first, 80, 30, 270, 1)
    with multiprocessing.get_context("spawn").Pool(
        4, initializer=init_v2_worker, initargs=(settings.background,)
    ) as pool:
        generate_round_v2(replace(settings, task_size=11), second, 80, 30, 270, 1, pool=pool)
    generate_round_v2(replace(settings, seed=42), third, 80, 30, 270, 1)
    for file in Path(first.round_dir).iterdir():
        assert file.read_bytes() == (Path(second.round_dir) / file.name).read_bytes(), file
    assert Path(first.main_path).read_bytes() != Path(third.main_path).read_bytes()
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
    round_data = load_round_arrays(first)
    assert list(np.unique(round_data["labels"], return_counts=True)[1]) == [20] * 4
    assert list(read_records(first, "true")["n_signals"]) == [1] * 40 + [2] * 40
    assert list(read_records(first, "false")["n_signals"]) == [0] * 40 + [1] * 40
    for name in ("main", "true", "false"):
        records = read_records(first, name)
        np.testing.assert_array_equal(records["partition"], round_data["partition"])
        for row, record in enumerate(records):
            plate_id = record["plate_id"].decode()
            plate = plates[plate_id]
            assert PARTITIONS[record["partition"]] == assignment[lookup[plate_id].session]
            assert record["category"].decode() == plate.category
            signals = record["signals"][: record["n_signals"]]
            for signal in signals:
                if signal["kind"] == b"eti":
                    np.testing.assert_array_equal(signal["panel_amplitude"], [1, 0, 1, 0, 1, 0])
                elif name != "main":
                    assert signal["kind"] == b"rfi_all"
                    np.testing.assert_array_equal(signal["panel_amplitude"], np.ones(6))
            if len(signals) == 2:
                assert not tracks_coincide(*map(_recreate_signal, signals), plate.geometry, 0, 0)
            if len(signals) != 1:
                continue
            signal = signals[0]
            native = arrays[plate.shard][plate.row]
            rendered = render_signal(_recreate_signal(signal), plate.geometry, signal["line_power"])
            injected = (native + rendered).astype(np.float32)
            averaged = np.stack([downscale_local_mean(panel, (1, 8)) for panel in injected])
            replay, _ = normalize(settings.normalization, averaged)
            stored = round_data["concatenated" if name == "main" else name][row]
            np.testing.assert_array_equal(replay.astype(np.float16), stored)


def test_matched_snr_measured_at_model_resolution(prepared, tmp_path):
    _, settings = prepared
    spec = replace(settings.spec, snr_definition="line", matched_downsample=1)
    settings = replace(settings, spec=spec)
    paths = RoundDataPaths(str(tmp_path / "line"), 1)
    generate_round_v2(settings, paths, 80, 30, 270, 1)
    records = read_records(paths, "main")
    geom = StampGeometry(6, 16, 4096, -2.79, 18.0, (0, 330, 660, 990, 1320, 1650))
    flat = np.full((6, 16, 4096), 20.0, dtype=np.float32)
    for record in records[40:60]:
        (signal,) = record["signals"][:1]
        injected = flat + render_signal(_recreate_signal(signal), geom, signal["line_power"])
        diff = (injected - flat).reshape(6, 16, 512, 8).mean(axis=-1)
        measured = (np.linalg.norm(diff[::2].reshape(3, -1), axis=1) * np.sqrt(8)).mean()
        # MJD starts are round-tripped through the shard CSV, so allow 1 ppm.
        np.testing.assert_allclose(measured, signal["matched_snr"], rtol=1e-6)


def test_manifest_covers_request_and_sidecars(prepared, tmp_path):
    _, settings = prepared
    paths = RoundDataPaths(str(tmp_path / "round"), 1)
    generate_round_v2(settings, paths, 80, 30, 270, 1)
    assert settings.validate(paths, 80, 30, 270, 1)
    for variant in (
        replace(settings, seed=2),
        replace(settings, spec=replace(settings.spec, fwhm_max_hz=100)),
        replace(settings, background=replace(settings.background, identity={"shards": ["other"]})),
        replace(settings, normalization="observation_minmax_log"),
    ):
        assert variant.validate(paths, 80, 30, 270, 1) is None
    assert settings.validate(paths, 80, 25, 275, 1) is None
    assert settings.validate(paths, 80, 30, 270, 2) is None
    assert validate_done_manifest(paths, expected_normalization=settings.normalization) is None
    np.save(paths.partition_path, np.zeros(80, dtype=np.uint8))
    assert settings.validate(paths, 80, 30, 270, 1) is None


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


def test_spawned_producer_reuses_round_and_republishes_stats(prepared, tmp_path):
    from unittest.mock import Mock  # noqa: PLC0415

    from aetherscan.round_data import RoundDataProducer  # noqa: PLC0415

    _, settings = prepared
    settings = replace(settings, workers=1, seed=None)
    base_dir = tmp_path / "overlap"
    base_dir.mkdir()
    paths = RoundDataPaths.for_round(str(base_dir), 1)
    manifest = generate_round_v2(settings, paths, 80, 30, 270, 1)
    db = Mock()
    producer = RoundDataProducer(
        base_dir=str(base_dir),
        n_samples=80,
        shm_name=None,
        background_shape=(),
        background_dtype="float32",
        n_processes=1,
        width_bin=512,
        num_observations=6,
        time_bins=16,
        chunk_size=80,
        task_size=7,
        freq_resolution=2.79,
        time_resolution=18,
        db=db,
        tag="test-v2",
        array_dtype="float16",
        normalization=settings.normalization,
        v2=settings,
    )
    producer.start()
    try:
        producer.request_generation(1, 30, 270)
        assert producer.await_round(1) == manifest
    finally:
        producer.shutdown()
    assert db.write_injection_stats_bulk.call_count == 8
    records = read_records(paths, "main")
    matched = next(
        row
        for row in db.write_injection_stats_bulk.call_args_list[2].args[0]
        if row["stat_name"] == "eti_snr" and row["sample_index"] == 0
    )
    assert matched["value"] == records["signals"][40, 0]["matched_snr"]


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
