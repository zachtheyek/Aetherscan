from __future__ import annotations

import json
from contextlib import suppress
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from aetherscan import inference, main, run_state, seeding
from aetherscan.cli import apply_saved_config, collect_validation_errors, setup_argument_parser
from aetherscan.config import get_config
from aetherscan.db import init_db
from aetherscan.manager import init_manager
from aetherscan.preprocessing import (
    CadenceGroup,
    CadenceResult,
    DataPreprocessor,
    LoadedInferenceData,
    PendingCadence,
)


def _stub_pipeline(db=None):
    pipeline = inference.InferencePipeline.__new__(inference.InferencePipeline)
    pipeline.config, pipeline.db = get_config(), db
    pipeline.config.beta_vae.latent_dim = 1
    pipeline.num_observations, pipeline.latent_dim = 6, 1
    pipeline.encoder = object()
    pipeline._distributed_encode = lambda x: (x.reshape(-1, 1), np.full_like(x.reshape(-1, 1), -2))

    def predict(features):
        proba = np.clip(0.91 + features[:, 0].astype(np.float64) * 0.1, 0.0, 1.0)
        return np.column_stack([1 - proba, proba])

    pipeline.rf_model = SimpleNamespace(model=SimpleNamespace(predict_proba=predict))
    pipeline.calibrator = None
    pipeline._reference_reservoir = inference.ReferenceCloudReservoir(10)
    if db is None:
        pipeline._write_inference_results = lambda **kwargs: int(kwargs["predictions"].sum())
    return pipeline


def test_catalog_positions_and_alone_persist_same_science_rows(tmp_path, monkeypatch):
    init_manager()
    db = init_db()
    tag = get_config().checkpoint.save_tag = "test_catalog_positions"
    seed_calls = []
    monkeypatch.setattr(inference, "seed_tensorflow", lambda *args: seed_calls.append(args))
    x = np.repeat(np.array([[0.86], [0.97]], dtype=np.float32), 6, axis=1)
    paths = [f"obs{i}.h5" for i in range(6)]
    group = CadenceGroup(
        key=("T",), h5_paths=paths, csv_path="large.csv", expected_obs=6, is_valid=True
    )
    stamps = tmp_path / "stamps.npy"
    np.save(stamps, x)
    meta = tmp_path / "stamps.json"
    meta.write_text(json.dumps({"h5_paths": paths, "stamp_starts": [20, 70]}))
    result = CadenceResult(str(stamps), paths, group.key, len(x), str(meta))
    pipeline = _stub_pipeline(db)
    rows = []
    for index, csv in [(1, "large.csv"), (12, "reordered.csv"), (0, "alone.csv")]:
        unit = PendingCadence(replace(group, csv_path=csv), str(stamps), index)
        main._infer_cadence(
            pipeline, unit, result, "test", LoadedInferenceData(x, np.arange(2), 2, 0)
        )
        [manifest] = db.query_inference_cadences(tag=tag, status="inferred")
        assert json.loads(manifest["confidence_summary"])["decision_score"] == "deterministic"
        live = db.query_inference_result(
            tag=tag,
            columns=[
                "snippet_index",
                "confidence",
                "screening_proba",
                "mc_mean",
                "mc_std",
                "latent_vector",
            ],
        )
        rows.append(sorted(live, key=lambda row: row["snippet_index"]))

    assert len(set(seed_calls)) == 1
    assert len(rows[0]) == 2 and rows[0] == rows[1] == rows[2]
    assert all(row["mc_mean"] is not None and row["mc_std"] > 0 for row in rows[0])


def test_mc_stats_for_same_stamp_ignore_other_rows(tmp_path):
    pipeline = _stub_pipeline()
    x = np.repeat(np.array([[0.6], [0.8], [0.95]], dtype=np.float32), 6, axis=1)
    stamps = tmp_path / "stamps.npy"
    np.save(stamps, x)

    def score(indices):
        return pipeline.run_inference(
            x[indices], str(stamps), snippet_indices=np.array(indices), n_file_rows=len(x)
        )

    original = score([0, 1, 2])
    for subset in ([1], [2, 1], [2, 1, 0]):
        actual = score(subset)
        for key in ("mc_mean", "mc_std"):
            np.testing.assert_array_equal(actual[key], original[key][subset])


def test_both_rules_and_float32_boundary():
    boundary = np.float32(0.99)
    above = np.nextafter(boundary, np.float32(1))
    screening = np.array([boundary, above, above, 0.2], dtype=np.float32)
    mc_means = np.array([above, boundary, 0.8, np.nan], dtype=np.float32)
    screened = np.array([True, True, True, False])
    assert inference.summarize_confidences(screening, 0.99)["n_above_threshold"] == 2
    for rule, expected in [("deterministic", [0, 1, 1, 0]), ("mc_mean", [1, 0, 0, 0])]:
        score, passed = inference.decide_candidates(rule, screening, screened, mc_means, 0.99)
        np.testing.assert_array_equal(passed, expected)
        assert inference.summarize_confidences(score, 0.99)["n_above_threshold"] == sum(expected)


@pytest.mark.parametrize("screen", [0.5, 1.0])
def test_zero_draws_persists_null_uncertainty(monkeypatch, tmp_path, screen):
    config = get_config()
    config.inference.mc_draws = 0
    config.inference.screening_threshold = screen
    db = SimpleNamespace(rows=[])
    db.write_inference_result = lambda **kwargs: db.rows.append(kwargs)
    pipeline = _stub_pipeline(db)
    x = np.ones((1, 6), dtype=np.float32)
    stamps = tmp_path / "stamps.npy"
    np.save(stamps, x)
    monkeypatch.setattr(
        inference, "_batched_mc_scores", lambda *args: pytest.fail("unexpected sampling")
    )
    result = pipeline.run_inference(x, str(stamps))
    [row] = db.rows
    assert result["n_candidates"] == 1
    assert row["mc_mean"] is None and row["mc_std"] is None
    assert pipeline.finalize_reference_cloud() is None


@pytest.mark.parametrize("saved_rule", [None, "mc_mean"])
def test_apply_saved_decision_rule(tmp_path, caplog, saved_rule):
    config = get_config()
    if saved_rule is None:
        config.inference.decision_score = "mc_mean"
    saved = tmp_path / "saved.json"
    saved.write_text(
        json.dumps({"inference": {} if saved_rule is None else {"decision_score": saved_rule}})
    )
    apply_saved_config(str(saved))
    assert config.to_dict()["inference"]["decision_score"] == (saved_rule or "deterministic")
    messages = [
        record.message
        for record in caplog.records
        if record.levelname == "WARNING" and record.name == "aetherscan.cli"
    ]
    if saved_rule is None:
        [message] = messages
        for text in (
            "predates",
            "deterministic",
            "v1.2.0",
            "Monte-Carlo mean",
            "--decision-score mc_mean",
        ):
            assert text in message


def test_cache_fingerprint_scopes_and_seed_version(monkeypatch):
    config = get_config()
    baseline = config.to_dict()
    config.inference.decision_score = "mc_mean"
    legacy = config.to_dict()
    assert run_state.preprocessing_config_fingerprint(baseline) == (
        run_state.preprocessing_config_fingerprint(legacy)
    )
    baseline_hash = run_state.inference_config_fingerprint(baseline)
    assert baseline_hash != run_state.inference_config_fingerprint(legacy)
    for field in ("screening_threshold", "classification_threshold", "mc_draws"):
        changed = {**baseline, "inference": {**baseline["inference"], field: 0}}
        assert baseline_hash != run_state.inference_config_fingerprint(changed)
        assert run_state.preprocessing_config_fingerprint(baseline) == (
            run_state.preprocessing_config_fingerprint(changed)
        )
    monkeypatch.setattr(seeding, "INFERENCE_SEED_VERSION", 99)
    assert baseline_hash != run_state.inference_config_fingerprint(baseline)


@pytest.mark.parametrize(
    ("rule", "screen", "draws", "errors"),
    [
        ("deterministic", "1", "0", set()),
        ("mc_mean", "1", "0", {"inference.screening_threshold", "inference.mc_draws"}),
        ("mc_mean", "0.5", "1", set()),
    ],
)
def test_cli_validates_screen_and_draw_limits_by_rule(rule, screen, draws, errors):
    args = setup_argument_parser().parse_args(
        [
            "inference",
            "--decision-score",
            rule,
            "--screening-threshold",
            screen,
            "--mc-draws",
            draws,
        ]
    )
    fields = {err.field for err in collect_validation_errors(args, num_replicas=None)}
    assert fields & {"inference.screening_threshold", "inference.mc_draws"} == errors


def test_reference_cloud_is_identical_after_reordering_and_splitting(tmp_path):
    config = get_config()
    config.output_path = str(tmp_path)
    x = np.repeat(np.linspace(-8, -5, 12, dtype=np.float32)[:, None], 6, axis=1)
    rows = np.arange(12)
    cadence_keys = [11, 22]
    cfg = get_config().inference
    cfg.screening_threshold = 0.55

    def build(groups):
        pipeline = _stub_pipeline()
        pipeline._reference_reservoir = inference.ReferenceCloudReservoir(5)
        for cadence_key, subset in groups:
            pipeline.run_inference(
                x[subset],
                "unused.npy",
                cadence_key=cadence_key,
                snippet_indices=subset,
                n_file_rows=len(x),
                stamp_starts=list(range(8, 8 + len(x))),
            )
        return (tmp_path / pipeline.finalize_reference_cloud()).read_bytes()

    expected = build([(cadence_keys[0], rows), (cadence_keys[1], rows)])
    assert expected == build(
        [(cadence_keys[1], rows[::-1]), (cadence_keys[0], rows[::2]), (cadence_keys[0], rows[1::2])]
    )


def test_encoder_tail_uses_the_same_per_replica_shape(monkeypatch):
    pipeline = _stub_pipeline()
    pipeline.num_replicas, pipeline.per_replica_inf_batch_size = 1, 32
    pipeline.strategy = SimpleNamespace(
        experimental_distribute_values_from_function=lambda f: f(
            SimpleNamespace(replica_id_in_sync_group=0)
        ),
        experimental_local_results=lambda value: (value,),
    )
    monkeypatch.setattr(inference.tf, "convert_to_tensor", np.asarray)
    batch_shapes = []

    def encode(batch):
        batch_shapes.append(batch.shape)
        posterior = batch.reshape(-1, 1)
        result = SimpleNamespace(numpy=lambda: posterior)
        return result, result

    pipeline._encode_step = encode
    data = np.arange(33 * 6, dtype=np.float32).reshape(33, 6)
    all_means, _ = inference.InferencePipeline._distributed_encode(pipeline, data)
    one_mean, _ = inference.InferencePipeline._distributed_encode(pipeline, data[-1:])
    np.testing.assert_array_equal(one_mean, all_means[-6:])
    assert batch_shapes == [(32, 6)] * 3


@pytest.mark.parametrize("stamp_starts", [None, [100, 500, 900]])
def test_mc_for_original_stamp_survives_earlier_loader_rejection(tmp_path, stamp_starts):
    init_manager()
    init_db()
    config = get_config()
    config.data.width_bin = 64
    config.data.downsample_factor = 8
    pipeline = _stub_pipeline()

    def encode(data):
        posterior = data.mean(axis=(2, 3)).reshape(-1, 1)
        return posterior, np.full_like(posterior, -2)

    pipeline._distributed_encode = encode
    stamps = np.random.default_rng(461).uniform(1, 10, size=(3, 6, 16, 8)).astype(np.float32)
    path = str(tmp_path / "stamps.npy")
    preprocessor = DataPreprocessor()

    def score():
        np.save(path, stamps)
        loaded = preprocessor.load_inference_data(path, parallel=False)
        return pipeline.run_inference(
            loaded.data,
            path,
            cadence_key=461,
            stamp_starts=stamp_starts,
            snippet_indices=loaded.snippet_indices,
            n_file_rows=loaded.n_file_rows,
        )

    unfiltered = score()
    stamps[0, 0, 0, 0] = np.nan
    filtered = score()
    np.testing.assert_array_equal(unfiltered["snippet_indices"], [0, 1, 2])
    np.testing.assert_array_equal(filtered["snippet_indices"], [1, 2])
    for key in ("screening_probas", "mc_mean", "mc_std", "proba_true"):
        np.testing.assert_array_equal(filtered[key], unfiltered[key][1:])
    assert np.isfinite(filtered["mc_mean"]).all()


@pytest.mark.parametrize("stamp_starts", [[10], [10, -2], [10.5, 22], [[10], [22]]])
def test_invalid_stamp_starts_are_permanent(stamp_starts):
    pipeline = _stub_pipeline()
    data = np.ones((2, 6), dtype=np.float32)
    with pytest.raises(inference.PermanentCadenceInferenceError, match="stamp_starts"):
        pipeline.run_inference(data, "stamps.npy", cadence_key=461, stamp_starts=stamp_starts)


@pytest.mark.parametrize("replicas", [1, 2])
@pytest.mark.parametrize("n_samples", [1, 3, 7, 11])
def test_replica_tail_matches_previous_padding(monkeypatch, replicas, n_samples):
    pipeline = _stub_pipeline()
    per_replica = 4
    pipeline.num_replicas, pipeline.per_replica_inf_batch_size = replicas, per_replica
    data = np.arange(n_samples * 6, dtype=np.float32).reshape(n_samples, 6)
    delivered = []
    tf = inference.tf
    cpu_strategy = None
    if hasattr(tf.config, "list_physical_devices"):
        physical = tf.config.list_physical_devices("CPU")
        if physical and not tf.config.get_logical_device_configuration(physical[0]):
            # Other tests may have initialized TensorFlow already.
            with suppress(RuntimeError):
                tf.config.set_logical_device_configuration(
                    physical[0], [tf.config.LogicalDeviceConfiguration() for _ in range(2)]
                )
        logical = tf.config.list_logical_devices("CPU")
        if len(logical) >= replicas:
            cpu_strategy = tf.distribute.MirroredStrategy(
                devices=[device.name for device in logical[:replicas]]
            )
    if cpu_strategy is None:
        monkeypatch.setattr(tf, "convert_to_tensor", np.asarray)

    def distribute(fn):
        if cpu_strategy is not None:
            batch = cpu_strategy.experimental_distribute_values_from_function(fn)
            delivered.extend(
                value.numpy() for value in cpu_strategy.experimental_local_results(batch)
            )
            return batch
        batch = tuple(fn(SimpleNamespace(replica_id_in_sync_group=i)) for i in range(replicas))
        delivered.extend(batch)
        return batch

    pipeline.strategy = SimpleNamespace(
        experimental_distribute_values_from_function=distribute,
        experimental_local_results=(
            cpu_strategy.experimental_local_results if cpu_strategy is not None else tuple
        ),
    )

    def encode(batch):
        if cpu_strategy is not None:

            def posterior(rows):
                values = tf.reshape(rows, (-1, 1))
                return values * 2, values + 1

            return cpu_strategy.run(posterior, args=(batch,))
        means = tuple(
            SimpleNamespace(numpy=lambda rows=rows: rows.reshape(-1, 1) * 2) for rows in batch
        )
        variances = tuple(
            SimpleNamespace(numpy=lambda rows=rows: rows.reshape(-1, 1) + 1) for rows in batch
        )
        return means, variances

    pipeline._encode_step = encode
    actual = inference.InferencePipeline._distributed_encode(pipeline, data)
    previous_batches = []
    global_rows = per_replica * replicas
    for start in range(0, n_samples, global_rows):
        step = data[start : start + global_rows]
        if len(step) < global_rows:
            padding = data[np.arange(global_rows - len(step)) % n_samples]
            step = np.concatenate([step, padding])
        previous_batches.extend(np.split(step, replicas))
    np.testing.assert_array_equal(delivered, previous_batches)
    previous_latents = np.concatenate(previous_batches).reshape(-1, 1)[: n_samples * 6]
    np.testing.assert_array_equal(actual[0], previous_latents * 2)
    np.testing.assert_array_equal(actual[1], previous_latents + 1)
