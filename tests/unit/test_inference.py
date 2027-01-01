"""Unit tests for aetherscan.inference: the bucketed numpy-slice encode path (#298 I2+I4 —
order preservation, tail padding/truncation, bounded trace shapes), the batched MC cascade
(#298 I8), and the confidence-summary math backing the inference_cadences manifest."""

from __future__ import annotations

import logging
import types
from contextlib import nullcontext
from pathlib import Path
from pickle import UnpicklingError
from unittest.mock import Mock

import joblib
import numpy as np
import pytest
import tensorflow as tf

from aetherscan import inference
from aetherscan.benchmark import current_stage
from aetherscan.config import get_config
from aetherscan.inference import (
    InferencePipeline,
    PermanentCadenceInferenceError,
    ReferenceCloudReservoir,
    _batched_mc_scores,
    load_probability_calibrator,
    summarize_confidences,
)
from aetherscan.latent_variants import (
    INVALID_CALIBRATOR,
    apply_probability_calibrator,
    build_variant_features,
    fit_probability_calibrator,
)
from aetherscan.manager.manager import ResourceManager, ShutdownRequested
from aetherscan.seeding import reference_cloud_priorities


def _make_data(n: int) -> np.ndarray:
    # Give every sample a unique signature so padding/ordering is verifiable
    return np.arange(n, dtype=np.float32)[:, None, None, None] * np.ones(
        (n, 6, 4, 8), dtype=np.float32
    )


class TestDeriveEncodeModel:
    """#301 E6 + #305 pass-2: the encode-only submodel drops the discarded Sampling head;
    the head-count guard checks the SOURCE encoder (3 heads) and falls back to the full
    encoder for any other count, instead of the [:2] slice silently taking the wrong two."""

    def _fake_encoder(self, n_outputs: int):
        inp = tf.keras.Input(shape=(4,))
        outs = [tf.keras.layers.Dense(2, name=f"h{i}")(inp) for i in range(n_outputs)]
        return tf.keras.Model(inp, outs if n_outputs != 1 else outs[0])

    def test_three_head_encoder_yields_two_output_submodel(self):
        from aetherscan.inference import _derive_encode_model  # noqa: PLC0415

        enc = self._fake_encoder(3)  # [z_mean, z_log_var, z]
        sub = _derive_encode_model(enc)
        assert sub is not enc
        assert len(sub.outputs) == 2  # sampling head dropped

    @pytest.mark.parametrize("n_outputs", [2, 4])
    def test_wrong_head_count_falls_back_to_full_encoder(self, n_outputs):
        # A 2-head OR a 4-head encoder must fall back loudly (not mis-slice): the guard the
        # first attempt checked on the DERIVED model missed the 4-head add-a-head case.
        from aetherscan.inference import _derive_encode_model  # noqa: PLC0415

        enc = self._fake_encoder(n_outputs)
        assert _derive_encode_model(enc) is enc


def _bare_pipeline(per_replica_batch: int, latent_dim: int = 1) -> InferencePipeline:
    """Minimal pipeline wired for _distributed_encode on the default (CPU) strategy."""
    config = get_config()
    config.data.time_bins = 4
    config.data.width_bin = 64
    config.data.downsample_factor = 8  # encode reshape width: 64 // 8 = 8

    pipeline = InferencePipeline.__new__(InferencePipeline)
    pipeline.config = config
    pipeline.strategy = tf.distribute.get_strategy()
    pipeline.num_replicas = 1
    pipeline.encoder = _StubEncoder()
    pipeline.latent_dim = latent_dim
    pipeline.num_observations = 6
    pipeline.per_replica_inf_batch_size = per_replica_batch
    pipeline._encode_step = None
    return pipeline


class TestDistributedEncodeSlicing:
    """#298 I2 option (b): the numpy-slice encode must return exactly the real snippets'
    latent rows, in snippet-major order, with the same encode shape for the tail."""

    def _signatures(self, z_mean: np.ndarray, n: int) -> None:
        # _StubEncoder emits each observation's mean power == the snippet's signature value
        np.testing.assert_allclose(z_mean[:, 0], np.repeat(np.arange(n, dtype=np.float32), 6))

    @pytest.mark.parametrize("n_samples", [1, 3, 16, 21, 47])
    def test_all_real_rows_in_order_no_padding_leak(self, n_samples):
        pipeline = _bare_pipeline(per_replica_batch=16)
        z_mean, z_log_var = pipeline._distributed_encode(_make_data(n_samples))
        assert z_mean.shape == (n_samples * 6, 1)
        assert z_log_var.shape == (n_samples * 6, 1)
        self._signatures(z_mean, n_samples)

    def test_multi_step_full_buckets_then_partial(self):
        # 40 samples at per-replica 16: two full steps (16, 16) + one padded step (8 -> 16)
        pipeline = _bare_pipeline(per_replica_batch=16)
        z_mean, _ = pipeline._distributed_encode(_make_data(40))
        assert z_mean.shape == (240, 1)
        self._signatures(z_mean, 40)

    @pytest.mark.parametrize("quiet", [False, True])
    def test_progress_line_follows_quiet(self, quiet, caplog):
        pipeline = _bare_pipeline(per_replica_batch=16)
        caplog.set_level(logging.DEBUG, logger=inference.__name__)
        pipeline._distributed_encode(_make_data(3), quiet=quiet)
        [record] = [r for r in caplog.records if r.getMessage().startswith("Encoded ")]
        assert record.levelno == (logging.DEBUG if quiet else logging.INFO)

    def test_zero_samples_raises_in_run_inference(self):
        pipeline = _bare_pipeline(per_replica_batch=16)
        pipeline.rf_model = _RecordingRF()
        pipeline.calibrator = None
        pipeline._reference_reservoir = ReferenceCloudReservoir(capacity=0)
        pipeline._write_inference_results = lambda **kwargs: 0
        with pytest.raises(PermanentCadenceInferenceError, match="Not enough samples"):
            pipeline.run_inference(
                data=np.zeros((0, 6, 4, 8), dtype=np.float32), npy_path="/fake.npy"
            )

    @pytest.mark.parametrize("invalid_index", [-1, 3])
    def test_run_inference_rejects_out_of_range_stamp_indices(self, invalid_index):
        pipeline = _bare_pipeline(per_replica_batch=16)
        pipeline.rf_model = _RecordingRF()
        pipeline._distributed_encode = lambda data, **_: pytest.fail(
            "Invalid indices reached encoding"
        )
        with pytest.raises(
            PermanentCadenceInferenceError, match=r"Original stamp indices must be in \[0, 3\)"
        ):
            pipeline.run_inference(
                data=_make_data(2),
                npy_path="/fake.npy",
                snippet_indices=np.array([1, invalid_index]),
                n_file_rows=3,
            )

    def test_run_inference_rejects_duplicate_stamp_indices(self):
        pipeline = _bare_pipeline(per_replica_batch=16)
        pipeline.rf_model = _RecordingRF()
        pipeline._distributed_encode = lambda data, **_: pytest.fail(
            "Duplicate indices reached encoding"
        )
        with pytest.raises(
            PermanentCadenceInferenceError, match="Duplicate original stamp indices"
        ):
            pipeline.run_inference(
                data=_make_data(3),
                npy_path="/fake.npy",
                snippet_indices=np.array([1, 0, 1]),
                n_file_rows=3,
            )


class _StubEncoder:
    """Keras-encoder stand-in usable inside the tf.function encode step: one latent
    dimension per observation carrying the observation's mean power. _make_data gives
    sample i the constant value i, so every latent row is traceable to its snippet."""

    def __call__(self, reshaped, training=False):
        z = tf.reduce_mean(reshaped, axis=[1, 2])  # (batch * 6, 4, 8, 1) -> (batch * 6, 1)
        return z, z, z


class _RecordingRF:
    """predict_proba stub recording how many feature rows reached the classifier. Since
    #282 the pipeline calls rf_model.model.predict_proba with CADENCE-level variant
    features, so the stub exposes itself as its own .model."""

    def __init__(self):
        self.n_rows_seen: int | None = None
        self.model = self

    def predict_proba(self, features):
        self.n_rows_seen = features.shape[0]
        return np.full((features.shape[0], 2), [0.7, 0.3])  # P(true)=0.3: never a candidate


class TestLatentPaddingRowTruncation:
    """run_inference must drop the encoded padding rows before the RF sees them
    (inference.py: latents = latents[: n_samples * self.num_observations]) — the
    encoder-side half of the tail-drop fix, complementing the dataset-padding tests above."""

    def test_encoded_padding_rows_are_dropped(self):
        config = get_config()
        config.data.time_bins = 4
        config.data.width_bin = 64
        config.data.downsample_factor = 8  # encode reshape width: 64 // 8 = 8

        # Bypass __init__ (which loads real models); wire only what run_inference touches.
        pipeline = InferencePipeline.__new__(InferencePipeline)
        pipeline.config = config
        pipeline.strategy = tf.distribute.get_strategy()
        pipeline.num_replicas = 1
        pipeline.encoder = _StubEncoder()
        pipeline.rf_model = _RecordingRF()
        pipeline.latent_dim = 1
        pipeline.num_observations = 6
        pipeline.per_replica_inf_batch_size = 2  # global batch 2: n=5 pads to 6
        pipeline.calibrator = None
        pipeline._reference_reservoir = ReferenceCloudReservoir(capacity=0)
        pipeline._encode_step = None
        # DB writes are covered elsewhere; keep this test on the truncation seam.
        pipeline._write_inference_results = lambda **kwargs: 0

        data = _make_data(5)
        results = pipeline.run_inference(data=data, npy_path="/fake/cadence.npy", cadence_key=12)

        # 5 samples pad to 6 -> 36 latent rows encoded; only the 30 real ones survive, and
        # since #282 the RF consumes CADENCE-level variant features: one row per snippet.
        assert pipeline.rf_model.n_rows_seen == 5
        assert results["latents"].shape == (5 * 6, 1)
        assert results["n_cadence_snippets"] == 5
        assert results["n_processed"] == 5
        # Row signatures prove the survivors are the real snippets in snippet-major order
        # (the dropped tail re-encoded sample 0 and would have carried signature 0.0).
        np.testing.assert_allclose(
            results["latents"][:, 0], np.repeat(np.arange(5, dtype=np.float32), 6)
        )


class TestSummarizeConfidences:
    def test_summary_math(self):
        proba = np.linspace(0.0, 1.0, 101)  # p50 = 0.5, p01 = 0.01, ... exactly
        summary = summarize_confidences(proba, threshold=0.9)

        assert summary["n"] == 101
        assert summary["threshold"] == 0.9
        assert summary["n_above_threshold"] == 10  # 0.91 .. 1.00 (strictly above)
        assert summary["mean"] == pytest.approx(0.5)
        assert summary["min"] == 0.0
        assert summary["max"] == 1.0
        assert summary["quantiles"]["p50"] == pytest.approx(0.5)
        assert summary["quantiles"]["p01"] == pytest.approx(0.01)
        assert summary["quantiles"]["p99"] == pytest.approx(0.99)
        assert list(summary["quantiles"]) == ["p01", "p05", "p25", "p50", "p75", "p95", "p99"]

    def test_single_value(self):
        summary = summarize_confidences(np.array([0.42]), threshold=0.5)
        assert summary["n"] == 1
        assert summary["n_above_threshold"] == 0
        assert all(v == pytest.approx(0.42) for v in summary["quantiles"].values())

    def test_json_serializable(self):
        import json  # noqa: PLC0415

        summary = summarize_confidences(np.random.default_rng(1).random(50), threshold=0.99)
        round_tripped = json.loads(json.dumps(summary))
        assert round_tripped == summary  # plain floats/ints only, no numpy scalars

    def test_threshold_boundary_is_strict(self):
        # Matches the RF prediction rule: prediction = proba > threshold, not >=
        summary = summarize_confidences(np.array([0.99, 0.991]), threshold=0.99)
        assert summary["n_above_threshold"] == 1

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="at least one confidence"):
            summarize_confidences(np.array([]), threshold=0.5)


class TestBatchedMcScores:
    """Stacked MC must reproduce one scoring call per draw and per stamp."""

    NUM_OBS, LATENT_DIM = 4, 2

    def _tiny_rf(self, n_features):
        import types  # noqa: PLC0415

        from sklearn.ensemble import RandomForestClassifier  # noqa: PLC0415

        rng = np.random.default_rng(5)
        features = rng.standard_normal((80, n_features))
        labels = (features[:, 0] > 0).astype(int)
        model = RandomForestClassifier(n_estimators=67, max_depth=4, random_state=0, n_jobs=1).fit(
            features, labels
        )
        return types.SimpleNamespace(model=model)

    def _blocks(self, n):
        rng = np.random.default_rng(9)
        base = self.NUM_OBS * self.LATENT_DIM
        mean_flat = rng.standard_normal((n, base)).astype(np.float32)
        logvar_flat = (rng.standard_normal((n, base)) - 2.0).astype(np.float32)
        return mean_flat, logvar_flat

    def _reference_loop(
        self, rf, calibrator, variant, mean_flat, logvar_flat, active_dims, draws, seed
    ):
        from aetherscan.seeding import stamp_mc_noise  # noqa: PLC0415

        identities = self._ids(len(mean_flat))
        noise = stamp_mc_noise(seed, identities, draws, mean_flat.shape[1])
        out = np.empty((len(mean_flat), draws))
        for row, (mean, logvar) in enumerate(zip(mean_flat, logvar_flat, strict=True)):
            for draw in range(draws):
                sample = mean + np.exp(0.5 * logvar) * noise[row, draw]
                feats = build_variant_features(
                    variant, sample[None], logvar[None], self.NUM_OBS, self.LATENT_DIM, active_dims
                )
                out[row, draw] = apply_probability_calibrator(
                    calibrator, rf.model.predict_proba(feats)[:, 1]
                )[0]
        return out

    @staticmethod
    def _ids(n):
        return np.column_stack([np.full(n, 100, dtype=np.uint64), np.arange(n, dtype=np.uint64)])

    @pytest.mark.parametrize("variant", ["z_mean", "z_mean_obs_logvar"])
    def test_matches_per_draw_loop(self, variant):
        base = self.NUM_OBS * self.LATENT_DIM
        n_features = base if variant == "z_mean" else base + self.NUM_OBS
        rf = self._tiny_rf(n_features)
        mean_flat, logvar_flat = self._blocks(12)

        expected = self._reference_loop(rf, None, variant, mean_flat, logvar_flat, None, 8, 77)
        actual = _batched_mc_scores(
            rf,
            None,
            variant,
            mean_flat,
            logvar_flat,
            self.NUM_OBS,
            self.LATENT_DIM,
            None,
            8,
            77,
            self._ids(len(mean_flat)),
        )
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
        assert actual.shape == (12, 8)

    def test_matches_with_calibrator(self, monkeypatch):
        from aetherscan import inference  # noqa: PLC0415

        base = self.NUM_OBS * self.LATENT_DIM
        rf = self._tiny_rf(base)
        mean_flat, logvar_flat = self._blocks(10)
        cal_rng = np.random.default_rng(3)
        calibrator = fit_probability_calibrator(
            cal_rng.random(200), (cal_rng.random(200) > 0.5).astype(int), min_isotonic=50
        )

        expected = self._reference_loop(
            rf, calibrator, "z_mean", mean_flat, logvar_flat, None, 6, 21
        )
        args = (
            rf,
            calibrator,
            "z_mean",
            mean_flat,
            logvar_flat,
            self.NUM_OBS,
            self.LATENT_DIM,
            None,
            6,
            21,
            self._ids(len(mean_flat)),
        )
        actual = _batched_mc_scores(*args)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)

        rf.model.n_jobs = 8
        monkeypatch.setattr(inference, "_FOREST_PREDICTION_BLOCK_ROWS", 13)
        np.testing.assert_array_equal(_batched_mc_scores(*args), actual)


def _reservoir_ids(cadence, n):
    return np.column_stack([np.full(n, cadence, dtype=np.uint64), np.arange(n, dtype=np.uint64)])


class TestReferenceCloudReservoir:
    """#282 (reworked by #401): order-independent bottom-k reservoir over pass-1 rejects —
    membership is a pure function of the offered (key, row) content, never arrival order."""

    def _batch(self, n, offset=0, key_seed=0):
        keys = np.random.default_rng(key_seed).integers(0, 2**53, size=n, dtype=np.uint64)
        mean = np.arange(n * 4, dtype=np.float32).reshape(n, 4) + offset
        log_var = np.full((n, 4), -2.0, dtype=np.float32)
        screening = np.linspace(0, 0.4, n).astype(np.float32)
        return keys, mean, log_var, screening, _reservoir_ids(key_seed, n)

    def test_fills_to_capacity_then_stays_bounded(self):
        reservoir = ReferenceCloudReservoir(capacity=5)
        reservoir.offer(*self._batch(3, key_seed=1))
        reservoir.offer(*self._batch(10, offset=100, key_seed=2))
        mean, log_var, screening, _ = reservoir.arrays()
        assert mean.shape == (5, 4) and log_var.shape == (5, 4) and screening.shape == (5,)
        assert reservoir.seen == 13

    def test_keeps_exactly_the_smallest_keys(self):
        reservoir = ReferenceCloudReservoir(capacity=3)
        keys = np.array([9, 1, 5, 3, 7], dtype=np.uint64)
        mean = np.arange(5, dtype=np.float32).reshape(5, 1)
        log_var = np.zeros((5, 1), dtype=np.float32)
        screening = np.arange(5, dtype=np.float32) / 10
        reservoir.offer(keys, mean, log_var, screening, _reservoir_ids(0, len(keys)))
        mean_rows, _, screening_vals, _ = reservoir.arrays()
        # Bottom-3 keys are 1, 3, 5 -> rows 1, 3, 2, returned key-ascending
        np.testing.assert_array_equal(mean_rows[:, 0], [1.0, 3.0, 2.0])
        np.testing.assert_allclose(screening_vals, [0.1, 0.3, 0.2], atol=1e-6)

    def test_membership_is_arrival_order_independent(self):
        # The #401 property completion-order consumption relies on: offering the same
        # cadence batches in ANY order yields byte-identical arrays()
        batches = [self._batch(7, offset=10 * i, key_seed=i) for i in range(5)]

        def build(order):
            reservoir = ReferenceCloudReservoir(capacity=4)
            for i in order:
                reservoir.offer(*batches[i])
            return reservoir.arrays()

        forward = build(range(5))
        reversed_ = build(reversed(range(5)))
        shuffled = build([2, 0, 4, 1, 3])
        for a, b in ((forward, reversed_), (forward, shuffled)):
            np.testing.assert_array_equal(a[0], b[0])
            np.testing.assert_array_equal(a[1], b[1])
            np.testing.assert_array_equal(a[2], b[2])

    def test_zero_capacity_collects_nothing(self):
        reservoir = ReferenceCloudReservoir(capacity=0)
        reservoir.offer(*self._batch(6))
        _, _, screening, _ = reservoir.arrays()
        assert len(screening) == 0

    def test_selection_is_frozen(self):
        # GOLDEN test: pins the exact bottom-k selection for a fixed key sequence. A
        # same-input-twice comparison cannot catch a refactor that changes the selection
        # rule — both sides would drift together — so the surviving rows are frozen here.
        # Regenerate the goldens ONLY for a deliberate, documented selection change
        # (the #401 rework that replaced the sequential algorithm-R goldens was one).
        reservoir = ReferenceCloudReservoir(capacity=3)
        for chunk in range(4):
            keys = np.random.default_rng(100 + chunk).integers(0, 2**53, size=5, dtype=np.uint64)
            mean = (np.arange(5, dtype=np.float32) + 10 * chunk).reshape(5, 1)
            log_var = np.full((5, 1), -2.0, dtype=np.float32)
            screening = (np.arange(5, dtype=np.float32) + 10 * chunk) / 100.0
            reservoir.offer(
                keys, mean, log_var, screening.astype(np.float32), _reservoir_ids(chunk, len(keys))
            )
        mean_rows, _, screening_vals, _ = reservoir.arrays()
        assert reservoir.seen == 20
        np.testing.assert_array_equal(mean_rows[:, 0], [3.0, 20.0, 32.0])
        np.testing.assert_allclose(screening_vals, [0.03, 0.2, 0.32], atol=1e-6)


def _none_scoring_error() -> str:
    # The interpreter's own text for the missing call, so that the tests below do not
    # pin a CPython message.
    try:
        None.predict_proba  # noqa: B018
    except AttributeError as e:
        return f"AttributeError: {e}"
    raise AssertionError("None has no predict_proba")


_NONE_SCORING_ERROR = _none_scoring_error()


@pytest.fixture
def calibrator_artifacts(tmp_path):
    config = get_config()
    config.rf.calibration_active = True
    config.rf.calibration_method = "sigmoid"
    rf_path = str(tmp_path / "random_forest_test.joblib")
    path = tmp_path / "rf_calibrator_test.joblib"
    fitted = fit_probability_calibrator(np.array([0.1, 0.9]), np.array([0, 1]), min_isotonic=3)
    return config, rf_path, path, fitted


class TestLoadProbabilityCalibrator:
    def test_inactive_skips_disk_access(self, calibrator_artifacts, monkeypatch):
        config, rf_path, _, _ = calibrator_artifacts
        config.rf.calibration_active = False
        with monkeypatch.context() as patch:
            exists = Mock()
            load = Mock()
            patch.setattr(inference.os.path, "exists", exists)
            patch.setattr(inference.joblib, "load", load)
            result = load_probability_calibrator(rf_path, config)
        assert result is None
        exists.assert_not_called()
        load.assert_not_called()

    def test_missing_calibrator(self, calibrator_artifacts):
        config, rf_path, path, _ = calibrator_artifacts
        with pytest.raises(FileNotFoundError) as missing:
            load_probability_calibrator(rf_path, config)
        assert str(missing.value) == (
            f"config records an active probability calibrator (sigmoid) but {path} does not "
            "exist — refusing to score uncalibrated (train/serve mismatch)"
        )

    def test_truncated_calibrator(self, calibrator_artifacts):
        config, rf_path, path, fitted = calibrator_artifacts
        joblib.dump(fitted, path)
        path.write_bytes(path.read_bytes()[:2])  # Keep the pickle protocol marker only.
        with pytest.raises(ValueError) as refused:
            load_probability_calibrator(rf_path, config)
        assert str(refused.value) == f"Refusing to score: {path}: EOFError"
        assert isinstance(refused.value.__cause__, EOFError)

    def test_non_pickle_calibrator_includes_error_type_and_message(self, calibrator_artifacts):
        config, rf_path, path, _ = calibrator_artifacts
        path.write_bytes(b"hello world\n")
        with pytest.raises(ValueError) as refused:
            load_probability_calibrator(rf_path, config)
        cause = refused.value.__cause__
        assert isinstance(cause, UnpicklingError)
        assert str(cause)
        assert str(refused.value) == f"Refusing to score: {path}: UnpicklingError: {cause}"

    def test_missing_companion_file_is_read_error(self, calibrator_artifacts, monkeypatch):
        config, rf_path, path, fitted = calibrator_artifacts
        joblib.dump(fitted, path)
        error = FileNotFoundError("companion file missing")
        monkeypatch.setattr(inference.joblib, "load", Mock(side_effect=error))
        with pytest.raises(ValueError) as refused:
            load_probability_calibrator(rf_path, config)
        assert str(refused.value) == f"Refusing to score: {path}: FileNotFoundError: {error}"
        assert refused.value.__cause__ is error

    def test_read_error_includes_original_message(self, calibrator_artifacts, monkeypatch):
        config, rf_path, path, _ = calibrator_artifacts
        error = OSError(" read failed ")
        monkeypatch.setattr(inference.joblib, "load", Mock(side_effect=error))
        with pytest.raises(ValueError) as refused:
            load_probability_calibrator(rf_path, config)
        assert str(refused.value) == f"Refusing to score: {path}: OSError: read failed"
        assert refused.value.__cause__ is error

    @pytest.mark.parametrize(
        ("payload", "problem"),
        [
            ([], INVALID_CALIBRATOR),
            ({"method": "sigmoid"}, INVALID_CALIBRATOR),
            (
                {"method": "sigmoid", "model": None},
                "not a usable probability calibrator: its model could not map a probability "
                f"({_NONE_SCORING_ERROR})",
            ),
        ],
        ids=["list", "missing-model", "missing-scoring-call"],
    )
    def test_refuses_invalid_calibrator(self, calibrator_artifacts, payload, problem):
        config, rf_path, path, _ = calibrator_artifacts
        joblib.dump(payload, path)
        with pytest.raises(ValueError) as refused:
            load_probability_calibrator(rf_path, config)
        assert str(refused.value) == f"Refusing to score: {path}: {problem}"

    def test_reports_calibrator_probe_failure(self, calibrator_artifacts, monkeypatch):
        config, rf_path, path, fitted = calibrator_artifacts
        joblib.dump(fitted, path)
        error = RuntimeError("model cannot score")
        monkeypatch.setattr(type(fitted["model"]), "predict_proba", Mock(side_effect=error))

        with pytest.raises(ValueError) as refused:
            load_probability_calibrator(rf_path, config)
        assert str(refused.value) == (
            f"Refusing to score: {path}: not a usable probability calibrator: "
            "its model could not map a probability (RuntimeError: model cannot score)"
        )

    def test_refuses_method_mismatch(self, calibrator_artifacts):
        config, rf_path, path, fitted = calibrator_artifacts
        config.rf.calibration_method = "isotonic"
        joblib.dump(fitted, path)
        with pytest.raises(ValueError) as refused:
            load_probability_calibrator(rf_path, config)
        assert str(refused.value) == (
            f"Refusing to score: {path}: calibrator method 'sigmoid' does not match the "
            "recorded 'isotonic'"
        )

    @pytest.mark.parametrize("recorded", ["sigmoid", None], ids=["matching", "unrecorded"])
    def test_returns_calibrator(self, calibrator_artifacts, caplog, recorded):
        config, rf_path, path, fitted = calibrator_artifacts
        config.rf.calibration_method = recorded
        joblib.dump(fitted, path)
        with caplog.at_level(logging.INFO, logger=inference.__name__):
            loaded = load_probability_calibrator(rf_path, config)
        assert loaded["method"] == "sigmoid"
        inputs = np.array([[0.1], [0.9]])
        np.testing.assert_array_equal(
            loaded["model"].predict_proba(inputs), fitted["model"].predict_proba(inputs)
        )
        assert caplog.record_tuples == [
            (
                inference.__name__,
                logging.INFO,
                f"Loaded probability calibrator (sigmoid) from {path}",
            )
        ]

    def test_shutdown_during_load_takes_precedence(self, calibrator_artifacts, monkeypatch):
        config, rf_path, path, _ = calibrator_artifacts
        error = OSError("read failed")
        with monkeypatch.context() as patch:

            def stop_during_load(load_path):
                assert load_path == str(path)
                patch.setattr(
                    ResourceManager, "_instance", types.SimpleNamespace(_signal_exit_status=143)
                )
                raise error

            patch.setattr(inference.joblib, "load", stop_during_load)
            with pytest.raises(ShutdownRequested) as stopped:
                load_probability_calibrator(rf_path, config)
        assert stopped.value.args == (143,)
        assert stopped.value.__cause__ is error


@pytest.mark.parametrize("valid", [False, True], ids=["refuses-invalid", "loads-valid"])
def test_init_models_checks_probability_calibrator(
    calibrator_artifacts, monkeypatch, caplog, valid
):
    config, rf_path, path, fitted = calibrator_artifacts
    encoder_path = path.with_name("encoder.keras")
    encoder_path.touch()
    Path(rf_path).touch()
    pipeline = InferencePipeline.__new__(InferencePipeline)
    pipeline.config = config
    pipeline.strategy = types.SimpleNamespace(scope=nullcontext)
    monkeypatch.setattr(inference.tf.keras.models, "load_model", Mock())
    monkeypatch.setattr(inference, "_derive_encode_model", Mock())
    monkeypatch.setattr(
        inference, "RandomForestModel", lambda: types.SimpleNamespace(load=Mock(), model=object())
    )

    joblib.dump(fitted if valid else {"method": "sigmoid", "model": None}, path)
    if not valid:
        with pytest.raises(ValueError) as refused:
            pipeline.init_models(str(encoder_path), rf_path)
        assert str(refused.value) == (
            f"Refusing to score: {path}: not a usable probability calibrator: "
            f"its model could not map a probability ({_NONE_SCORING_ERROR})"
        )
        return

    with caplog.at_level(logging.INFO, logger=inference.__name__):
        pipeline.init_models(str(encoder_path), rf_path)
    assert pipeline.calibrator["method"] == "sigmoid"
    inputs = np.array([[0.1], [0.9]])
    np.testing.assert_array_equal(
        pipeline.calibrator["model"].predict_proba(inputs), fitted["model"].predict_proba(inputs)
    )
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


class TestRfFeatureLayoutGuard:
    """#282/#318 hardening: init_models fails loud on a config↔RF mismatch via three checks —
    feature COUNT (n_features_in_), variant IDENTITY (aetherscan_latent_variant_ — same-width
    variants z/z_mean/z_aug make the count check silent), and active-dims IDENTITY
    (aetherscan_active_dims_, z_mean_logvar_active only). Each no-ops when its signal is absent."""

    def _pipeline(
        self, variant, active_dims, n_features, recorded_variant=None, recorded_active_dims=None
    ):
        config = get_config()
        config.data.num_observations = 6
        config.beta_vae.latent_dim = 8
        config.rf.latent_variant = variant
        config.rf.active_dims = active_dims
        pipeline = InferencePipeline.__new__(InferencePipeline)
        pipeline.config = config
        model = types.SimpleNamespace()
        if n_features is not None:
            model.n_features_in_ = n_features
        if recorded_variant is not None:
            model.aetherscan_latent_variant_ = recorded_variant
        if recorded_active_dims is not None:
            model.aetherscan_active_dims_ = recorded_active_dims
        pipeline.rf_model = types.SimpleNamespace(model=model)
        return pipeline

    def test_matching_count_passes(self):
        # z_mean at num_obs=6, latent_dim=8 -> 6*8 = 48 features. No variant/active-dims stamp, so
        # this is also the stampless v1.0.0 no-op path: checks 2-3 skip, only the count is enforced.
        self._pipeline("z_mean", list(range(8)), 48)._check_rf_feature_layout()

    def test_mismatched_count_raises(self):
        # config declares z_mean (48) but the loaded forest carries z_mean_logvar (96) features
        pipeline = self._pipeline("z_mean", list(range(8)), 96)
        with pytest.raises(ValueError, match="feature-count mismatch"):
            pipeline._check_rf_feature_layout()

    def test_absent_n_features_is_a_noop(self):
        # an unfitted/stub forest without n_features_in_ -> the guard skips silently
        self._pipeline("z_mean", list(range(8)), None)._check_rf_feature_layout()

    def test_matching_variant_stamp_passes(self):
        # forest stamped with the same variant the config declares -> passes
        self._pipeline(
            "z_mean", list(range(8)), 48, recorded_variant="z_mean"
        )._check_rf_feature_layout()

    def test_mismatched_variant_stamp_raises(self):
        # SAME width (z and z_mean are both 48) so the count check passes, but the #318 identity
        # stamp catches the confusion the count check cannot
        pipeline = self._pipeline("z_mean", list(range(8)), 48, recorded_variant="z")
        with pytest.raises(ValueError, match="latent-variant mismatch"):
            pipeline._check_rf_feature_layout()

    def test_matching_active_dims_passes(self):
        # z_mean_logvar_active: 48 + num_obs(6)*len([0,1,2])=3 -> 66 features; stamp agrees -> passes
        self._pipeline(
            "z_mean_logvar_active",
            [0, 1, 2],
            66,
            recorded_variant="z_mean_logvar_active",
            recorded_active_dims=[0, 1, 2],
        )._check_rf_feature_layout()

    def test_mismatched_active_dims_raises(self):
        # SAME variant and SAME length (both 3 dims -> 66 features) so checks 1-2 pass, but the
        # active-dim SETS differ ([0,1,2] vs [5,6,7]) -> different log_var columns -> raise
        pipeline = self._pipeline(
            "z_mean_logvar_active",
            [0, 1, 2],
            66,
            recorded_variant="z_mean_logvar_active",
            recorded_active_dims=[5, 6, 7],
        )
        with pytest.raises(ValueError, match="active-dims mismatch"):
            pipeline._check_rf_feature_layout()

    def test_reordered_active_dims_passes(self):
        # Same SET, different order ([2,0,1] vs [0,1,2]): _active_logvar_columns sorts, so the
        # columns are identical -> the set-wise (sorted) compare must NOT false-trip
        self._pipeline(
            "z_mean_logvar_active",
            [0, 1, 2],
            66,
            recorded_variant="z_mean_logvar_active",
            recorded_active_dims=[2, 0, 1],
        )._check_rf_feature_layout()

    def test_active_dims_drift_ignored_for_nonactive_variant(self):
        # z_mean does NOT use active_dims for its columns, so a stamped/config active-dims drift is
        # irrelevant and must be ignored (the check is scoped to z_mean_logvar_active). Count = 48.
        self._pipeline(
            "z_mean",
            list(range(8)),
            48,
            recorded_variant="z_mean",
            recorded_active_dims=[5, 6, 7],
        )._check_rf_feature_layout()


class TestReservoirCadenceCount:
    def test_reference_snapshot_duplicate_offer_is_a_noop(self):
        reservoir = ReferenceCloudReservoir(capacity=5)
        mean = np.zeros((4, 2), dtype=np.float32)
        log_var = np.zeros((4, 2), dtype=np.float32)
        screening = np.zeros(4, dtype=np.float32)
        for cadence in (2, 0, 1):
            ids = _reservoir_ids(cadence, len(mean))
            keys = reference_cloud_priorities(11, cadence, ids[:, 1])
            reservoir.offer(keys, mean, log_var, screening, ids)
        before = reservoir.arrays()
        ids = _reservoir_ids(2, len(mean))
        keys = reference_cloud_priorities(11, 2, ids[:, 1])
        reservoir.offer(keys, mean + 1, log_var, screening, ids)
        for actual, expected in zip(reservoir.arrays(), before, strict=True):
            np.testing.assert_array_equal(actual, expected)
        assert reservoir.cadences_offered == 3
        assert reservoir.seen == 12


@pytest.fixture
def snapshot_pipeline(monkeypatch):
    config = get_config()
    config.checkpoint.save_tag = "reference_test"
    config.inference.reference_cloud_size = 5
    config.inference.mc_draws = 3
    config.beta_vae.latent_dim = 1

    def models(pipeline, **kwargs):
        pipeline.encoder = object()
        pipeline.calibrator = None
        model = types.SimpleNamespace(
            predict_proba=lambda features: np.column_stack(
                (1 - np.abs(np.sin(features[:, 0])), np.abs(np.sin(features[:, 0])))
            )
        )
        pipeline.rf_model = types.SimpleNamespace(model=model)

    def scores(config, model, calibrator, mean, logvar, identities):
        screening = np.zeros(len(mean), dtype=np.float32)
        screened = np.full(len(mean), identities[0, 0] == 4)
        return inference.StampScores(
            screening, screening, screened, screening, screening, screening, screened
        )

    def encode(self, data, **_):
        mean = data[:, 0, 0, 0].repeat(self.num_observations).reshape(-1, 1)
        return mean, np.full_like(mean, -1)

    monkeypatch.setattr(inference, "get_db", object)
    monkeypatch.setattr(inference, "seed_tensorflow", lambda *args: None)
    monkeypatch.setattr(InferencePipeline, "init_models", models)
    monkeypatch.setattr(InferencePipeline, "_distributed_encode", encode)
    monkeypatch.setattr(InferencePipeline, "_write_inference_results", lambda *args, **kwargs: 0)
    monkeypatch.setattr(inference, "score_stamps", scores)
    return lambda: InferencePipeline(strategy=types.SimpleNamespace(num_replicas_in_sync=1))


def _score_snapshot_cadence(pipeline, key):
    return pipeline.run_inference(_make_data(4) + key, f"cadence-{key}.npy", cadence_key=key)


def test_reference_snapshot_round_trip(snapshot_pipeline):
    reservoir = snapshot_pipeline()._reference_reservoir
    means = np.arange(10, dtype=np.float32).reshape(5, 2)
    tied_ids = np.tile(np.array([1, 2], dtype=np.uint64), (5, 1))
    reservoir.offer(
        np.full(5, 2**63 + 7, dtype=np.uint64), means, -means, means[:, 0] / 10, tied_ids
    )
    reservoir.offer(
        np.array([1], dtype=np.uint64), means[:1], -means[:1], np.zeros(1), _reservoir_ids(9, 1)
    )
    reservoir.save()
    loaded = ReferenceCloudReservoir.load(get_config())
    for actual, expected in zip(loaded.arrays(), reservoir.arrays(), strict=True):
        np.testing.assert_array_equal(actual, expected)
    assert loaded.seen == reservoir.seen == 6
    assert loaded.covered == reservoir.covered == {1, 9}

    # The next two evictions distinguish the original insertion order of exact ties
    # from the order those tied rows occupy in the saved heap.
    for sample in (reservoir, loaded):
        sample.offer(
            np.array([2, 3], dtype=np.uint64),
            means[:2],
            -means[:2],
            np.zeros(2),
            _reservoir_ids(3, 2),
        )
    for actual, expected in zip(loaded.arrays(), reservoir.arrays(), strict=True):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("split", [0, 1, 3])
def test_reference_snapshot_seeded_cloud_arrays_match(snapshot_pipeline, split):
    config = get_config()
    config.checkpoint.save_tag = "one_pass"
    one_pass = snapshot_pipeline()
    for key in (1, 2, 3, 4):
        _score_snapshot_cadence(one_pass, key)
    expected = one_pass.finalize_reference_cloud()

    config.checkpoint.save_tag = "resumed"
    resumed = snapshot_pipeline()
    order = (3, 4, 2, 1)
    for key in order[:split]:
        _score_snapshot_cadence(resumed, key)
    resumed = snapshot_pipeline()
    for key in order[split:]:
        _score_snapshot_cadence(resumed, key)
    assert snapshot_pipeline()._reference_reservoir.cadences_offered == 4
    with np.load(resumed.finalize_reference_cloud()) as actual, np.load(expected) as baseline:
        assert set(actual.files) == set(baseline.files)
        for field in baseline.files:
            np.testing.assert_array_equal(actual[field], baseline[field], err_msg=field)


def test_reference_snapshot_unseeded_keeps_coverage(snapshot_pipeline):
    get_config().reproducibility.seed = None
    first = snapshot_pipeline()
    _score_snapshot_cadence(first, 1)
    _score_snapshot_cadence(first, 4)
    resumed = snapshot_pipeline()
    _score_snapshot_cadence(resumed, 2)
    assert resumed._reference_reservoir.covered == {1, 2, 4}
    with np.load(resumed.finalize_reference_cloud()) as cloud:
        assert int(cloud["n_contributing_cadences"]) == 3


def test_reference_snapshot_waits_for_cadence_completion(snapshot_pipeline):
    pipeline = snapshot_pipeline()
    reservoir = pipeline._reference_reservoir
    data = _make_data(4)
    pipeline.run_inference(
        data[:2], "split.npy", cadence_key=1, n_file_rows=4, completes_cadence=False
    )
    assert reservoir.seen == 2
    assert reservoir.covered == set()
    assert not list(Path(get_config().output_path).glob("inference_reference_cloud_state_*"))
    pipeline.run_inference(
        data[2:], "split.npy", cadence_key=1, n_file_rows=4, snippet_indices=np.arange(2, 4)
    )
    restored = ReferenceCloudReservoir.load(get_config())
    assert restored.seen == 4
    assert restored.covered == {1}
    with np.load(pipeline.finalize_reference_cloud()) as saved:
        split_cloud = dict(saved)
    get_config().checkpoint.save_tag = "reference_unsplit"
    unsplit = snapshot_pipeline()
    unsplit.run_inference(data, "split.npy", cadence_key=1)
    with np.load(unsplit.finalize_reference_cloud()) as saved:
        assert set(saved.files) == set(split_cloud)
        for field in saved.files:
            np.testing.assert_array_equal(saved[field], split_cloud[field], err_msg=field)


def test_reference_snapshot_save_refuses_open_split(snapshot_pipeline):
    pipeline = snapshot_pipeline()
    _score_snapshot_cadence(pipeline, 2)
    reservoir = pipeline._reference_reservoir
    snapshot = Path(reservoir.snapshot_path)
    previous = snapshot.read_bytes()
    pipeline.run_inference(_make_data(2), "split.npy", cadence_key=1, completes_cadence=False)

    with pytest.raises(ValueError, match="cadence 1 is still open"):
        reservoir.save()
    assert snapshot.read_bytes() == previous


def test_reference_snapshot_offers_covered_cadence_to_reservoir(snapshot_pipeline, monkeypatch):
    pipeline = snapshot_pipeline()
    _score_snapshot_cadence(pipeline, 1)
    reservoir = pipeline._reference_reservoir
    offer = reservoir.offer
    offered = []

    def record(*args, **kwargs):
        offered.append((kwargs["cadence_key"], current_stage()))
        return offer(*args, **kwargs)

    monkeypatch.setattr(reservoir, "offer", record)
    saves = []
    monkeypatch.setattr(reservoir, "save", lambda: saves.append(1))
    _score_snapshot_cadence(pipeline, 1)
    # The reservoir update is timed in the same leaf as the snapshot write.
    [(cadence_key, stage)] = offered
    assert cadence_key == 1
    assert stage.endswith("reference_cloud_snapshot")
    assert reservoir.seen == 4
    # The reservoir declined a cadence it already covers, so nothing is written again.
    assert saves == []


def test_reference_reservoir_offer_says_whether_it_took_the_rows():
    reservoir = ReferenceCloudReservoir(4)
    keys = np.array([5, 6], dtype=np.uint64)
    rows = np.zeros((2, 3), dtype=np.float32)
    probas = np.zeros(2, dtype=np.float32)
    identities = np.array([[7, 0], [7, 1]], dtype=np.uint64)
    assert reservoir.offer(keys, rows, rows, probas, identities) is True
    assert reservoir.offer(keys, rows, rows, probas, identities) is False
    assert reservoir.seen == 2
    with pytest.raises(TypeError, match="unsigned integers, got float64"):
        reservoir.offer(keys.astype(np.float64), rows, rows, probas, identities + 1)
    assert reservoir.covered == {7}
    assert ReferenceCloudReservoir(0).offer(keys, rows, rows, probas, identities) is False


@pytest.mark.parametrize(("pending", "other"), [(1, 3), (4, 2)])
def test_reference_snapshot_rejects_interleaved_cadences(snapshot_pipeline, pending, other):
    pipeline = snapshot_pipeline()
    _score_snapshot_cadence(pipeline, 2)
    reservoir = pipeline._reference_reservoir
    snapshot = Path(reservoir.snapshot_path)
    original = snapshot.read_bytes()
    pipeline.run_inference(_make_data(2), "split.npy", cadence_key=pending, completes_cadence=False)
    seen = reservoir.seen

    with pytest.raises(
        ValueError,
        match=rf"Cadence {pending} is still open\. A split cadence must be completed "
        rf"before another one is offered\.",
    ):
        _score_snapshot_cadence(pipeline, other)
    assert snapshot.read_bytes() == original
    assert reservoir.covered == {2}
    assert reservoir.seen == seen


def test_reference_snapshot_read_error_preserves_file(snapshot_pipeline, monkeypatch):
    _score_snapshot_cadence(snapshot_pipeline(), 1)
    [path] = Path(get_config().output_path).glob("inference_reference_cloud_state_*.npz")
    original = path.read_bytes()

    def fail_read(*args, **kwargs):
        raise OSError("transient snapshot read error")

    with monkeypatch.context() as patch:
        patch.setattr(np, "load", fail_read)
        with pytest.raises(OSError, match="transient snapshot read error"):
            snapshot_pipeline()
    assert path.read_bytes() == original
    assert not path.with_suffix(".npz.refused").exists()
    assert snapshot_pipeline()._reference_reservoir.covered == {1}


def test_reference_snapshot_refusal_rename_failure_is_recoverable(
    snapshot_pipeline, monkeypatch, caplog
):
    _score_snapshot_cadence(snapshot_pipeline(), 1)
    [path] = Path(get_config().output_path).glob("inference_reference_cloud_state_*.npz")
    path.write_bytes(b"not an npz")
    replace = inference.os.replace

    def fail_refusal(src, dst):
        if str(dst).endswith(".refused"):
            raise OSError("refusal rename denied")
        return replace(src, dst)

    monkeypatch.setattr(inference.os, "replace", fail_refusal)
    caplog.clear()
    resumed = snapshot_pipeline()
    assert not resumed._reference_reservoir.covered
    assert path.read_bytes() == b"not an npz"
    [warning] = [r.message for r in caplog.records if r.levelname == "WARNING"]
    assert "refusal rename denied" in warning and "will be overwritten" in warning
    _score_snapshot_cadence(resumed, 2)
    assert snapshot_pipeline()._reference_reservoir.covered == {2}


def test_reference_snapshot_large_seed_round_trips(snapshot_pipeline):
    get_config().reproducibility.seed = 2**64
    _score_snapshot_cadence(snapshot_pipeline(), 1)
    reservoir = snapshot_pipeline()._reference_reservoir
    assert reservoir.covered == {1}
    assert reservoir.seen == 4
    with np.load(reservoir.snapshot_path, allow_pickle=False) as snapshot:
        assert snapshot["root_seed"].item() == str(2**64)


@pytest.mark.parametrize("refusal", ["unreadable", "truncated", "capacity", "seed", "fingerprint"])
def test_reference_snapshot_refuses_unusable_state(snapshot_pipeline, caplog, refusal):
    pipeline = snapshot_pipeline()
    _score_snapshot_cadence(pipeline, 1)
    [path] = Path(get_config().output_path).glob("inference_reference_cloud_state_*.npz")
    if refusal == "unreadable":
        path.write_bytes(b"not an npz")
    elif refusal == "truncated":
        path.write_bytes(path.read_bytes()[:-22])
    else:
        with np.load(path) as snapshot:
            fields = dict(snapshot)
        field = {"capacity": "capacity", "seed": "root_seed", "fingerprint": "config_fingerprint"}
        fields[field[refusal]] = "abcdef" if refusal == "fingerprint" else 999
        np.savez(path, **fields)

    rejected = path.read_bytes()
    refused = path.with_suffix(".npz.refused")
    refused.write_bytes(b"previous refusal")
    caplog.clear()
    resumed = snapshot_pipeline()
    assert resumed._reference_reservoir.seen == 0
    assert not path.exists()
    assert refused.read_bytes() == rejected
    warnings = [r.message for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1
    assert "Refused reference-cloud snapshot" in warnings[0]
    assert str(refused) in warnings[0]
    if refusal == "unreadable":
        assert "Cannot load" in warnings[0]
    elif refusal == "truncated":
        assert "File is not a zip file" in warnings[0]
    else:
        assert field[refusal] in warnings[0]
    _score_snapshot_cadence(resumed, 2)
    assert resumed._reference_reservoir.covered == {2}
    assert path.is_file()
    assert refused.read_bytes() == rejected


def test_forest_parallel_prediction_is_exact_across_workers_and_blockings(monkeypatch):
    from sklearn.ensemble import RandomForestClassifier  # noqa: PLC0415

    from aetherscan import inference  # noqa: PLC0415

    rng = np.random.default_rng(447)
    # Exercise conversion from float64, non-contiguous input and produce mixed leaf probabilities.
    features = rng.normal(size=(4097, 16))[:, ::2]
    forest = RandomForestClassifier(n_estimators=67, max_depth=5, random_state=449, n_jobs=1)
    forest.fit(features[:400], features[:400, 0] > features[:400, 1])
    expected = forest.predict_proba(features)
    validate = forest._validate_X_predict
    validations = []

    def validate_features(rows):
        validations.append(rows)
        return validate(rows)

    monkeypatch.setattr(forest, "_validate_X_predict", validate_features)
    baseline = None
    for block_size in (707, 1291):
        monkeypatch.setattr(inference, "_FOREST_PREDICTION_BLOCK_ROWS", block_size, raising=False)
        for jobs in (1, 2, 8, 32):
            validations.clear()
            forest.n_jobs = jobs
            actual = inference._predict_forest_proba(forest, features)
            assert forest.n_jobs == jobs
            [validated] = validations
            assert validated.shape == features.shape
            assert validated.dtype == np.float32 and validated.flags.c_contiguous
            np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
            if baseline is None:
                baseline = actual
            else:
                np.testing.assert_array_equal(actual, baseline)


def test_forest_scorer_rejects_sparse_features():
    from scipy.sparse import csr_matrix  # noqa: PLC0415
    from sklearn.ensemble import RandomForestClassifier  # noqa: PLC0415

    from aetherscan.inference import _predict_forest_proba  # noqa: PLC0415

    with pytest.raises(TypeError, match="requires dense features"):
        _predict_forest_proba(RandomForestClassifier(), csr_matrix([[0, 1]]))


def test_empty_reference_cloud_offer_is_a_noop():
    reservoir = ReferenceCloudReservoir(capacity=4)
    empty = np.empty((0, 2))
    reservoir.offer(
        np.empty(0, dtype=np.uint64), empty, empty, np.empty(0), empty.astype(np.uint64)
    )
    assert reservoir.seen == reservoir.cadences_offered == 0
    assert all(len(values) == 0 for values in reservoir.arrays())


def test_forest_scorer_rejects_multi_output():
    from sklearn.ensemble import RandomForestClassifier  # noqa: PLC0415

    from aetherscan.inference import _predict_forest_proba  # noqa: PLC0415

    features = np.array([[0, 0], [1, 1]], dtype=np.float32)
    forest = RandomForestClassifier(n_estimators=2).fit(features, features)
    with pytest.raises(TypeError, match="multi-output forest"):
        _predict_forest_proba(forest, features)


@pytest.mark.parametrize("quiet", [False, True])
def test_run_inference_forwards_quiet_to_the_encoder(snapshot_pipeline, monkeypatch, caplog, quiet):
    calls = []

    def encode(self, data, **kwargs):
        calls.append(kwargs)
        mean = data[:, 0, 0, 0].repeat(self.num_observations).reshape(-1, 1)
        return mean, np.full_like(mean, -1)

    monkeypatch.setattr(InferencePipeline, "_distributed_encode", encode)
    pipeline = snapshot_pipeline()
    caplog.set_level(logging.DEBUG, logger=inference.__name__)
    pipeline.run_inference(_make_data(3), "quiet.npy", cadence_key=2, quiet=quiet)
    assert calls == [{"quiet": quiet}]
    levels = {
        record.levelno
        for record in caplog.records
        if record.getMessage().startswith(("Running inference on", "Running Random Forest"))
    }
    assert levels == {logging.DEBUG if quiet else logging.INFO}


def test_discard_open_cadence_restores_reservoir(snapshot_pipeline):
    pipeline = snapshot_pipeline()
    reservoir = pipeline._reference_reservoir
    _score_snapshot_cadence(pipeline, 9)
    before = reservoir.arrays()
    seen = reservoir.seen
    pipeline.discard_open_cadence()
    pipeline.run_inference(_make_data(5), "split.npy", cadence_key=1, completes_cadence=False)
    assert reservoir.seen == seen + 5
    pipeline.discard_open_cadence()
    assert reservoir.seen == seen
    assert reservoir.covered == {9}
    for actual, expected in zip(reservoir.arrays(), before, strict=True):
        np.testing.assert_array_equal(actual, expected)
    _score_snapshot_cadence(pipeline, 3)
    assert reservoir.covered == {9, 3}
    assert reservoir.seen == seen + 4


def test_complete_split_cadence_matches_unsplit(snapshot_pipeline):
    config = get_config()
    data = _make_data(7)
    pipeline = snapshot_pipeline()
    reservoir = pipeline._reference_reservoir
    for indices in np.array_split(np.arange(len(data)), 3):
        pipeline.run_inference(
            data[indices],
            "split.npy",
            cadence_key=1,
            n_file_rows=len(data),
            snippet_indices=indices,
            completes_cadence=False,
        )
    assert reservoir.covered == set()
    assert not Path(reservoir.snapshot_path).exists()

    pipeline.complete_split_cadence(1)
    pipeline.discard_open_cadence()
    restored_split = ReferenceCloudReservoir.load(config)
    config.checkpoint.save_tag = "reference_unsplit"
    unsplit = snapshot_pipeline()
    unsplit.run_inference(data, "split.npy", cadence_key=1)
    restored_unsplit = ReferenceCloudReservoir.load(config)
    for actual in (reservoir, restored_split, restored_unsplit):
        assert actual.seen == unsplit._reference_reservoir.seen == len(data)
        assert actual.covered == unsplit._reference_reservoir.covered == {1}
        for array, expected in zip(
            actual.arrays(), unsplit._reference_reservoir.arrays(), strict=True
        ):
            np.testing.assert_array_equal(array, expected)


def test_failed_split_snapshot_save_discards_its_cadence(snapshot_pipeline, monkeypatch):
    pipeline = snapshot_pipeline()
    _score_snapshot_cadence(pipeline, 9)
    reservoir = pipeline._reference_reservoir
    before = reservoir.arrays()
    seen = reservoir.seen
    snapshot = Path(reservoir.snapshot_path)
    before_bytes = snapshot.read_bytes()

    pipeline.run_inference(_make_data(5), "split.npy", cadence_key=1, completes_cadence=False)
    assert reservoir.seen == seen + 5
    # The failure is inside the real save(), after it has started: the backup must last
    # until the snapshot has been written.
    with monkeypatch.context() as patch:
        patch.setattr(np, "savez", Mock(side_effect=OSError("disk full")))
        with pytest.raises(OSError, match="disk full"):
            pipeline.complete_split_cadence(1)
    assert reservoir.covered == {9, 1}
    pipeline.discard_open_cadence()

    assert reservoir.seen == seen
    assert reservoir.covered == {9}
    for actual, expected in zip(reservoir.arrays(), before, strict=True):
        np.testing.assert_array_equal(actual, expected)
    assert snapshot.read_bytes() == before_bytes

    _score_snapshot_cadence(pipeline, 3)
    restored = ReferenceCloudReservoir.load(get_config())
    assert restored.seen == seen + 4
    assert restored.covered == {9, 3}
    assert 1 not in restored.arrays()[-1][:, 0]


@pytest.mark.parametrize("release", ["save", "discard_open_cadence"])
def test_reservoir_refuses_another_cadence_until_split_snapshot_resolved(tmp_path, release):
    reservoir = ReferenceCloudReservoir(4)
    reservoir.snapshot_path = str(tmp_path / "snapshot.npz")
    keys = np.array([1], dtype=np.uint64)
    rows = np.ones((1, 2), dtype=np.float32)
    probas = np.zeros(1, dtype=np.float32)
    assert reservoir.offer(keys, rows, rows, probas, _reservoir_ids(1, 1), completes_cadence=False)
    assert reservoir.offer(
        keys[:0], rows[:0], rows[:0], probas[:0], _reservoir_ids(1, 0), cadence_key=1
    )
    before = reservoir.arrays()
    assert not reservoir.offer(keys, rows, rows, probas, _reservoir_ids(1, 1))
    with pytest.raises(ValueError, match="Cadence 1 awaits its snapshot"):
        reservoir.offer(keys, rows, rows, probas, _reservoir_ids(2, 1))
    assert reservoir.seen == 1
    assert reservoir.covered == {1}
    for actual, expected in zip(reservoir.arrays(), before, strict=True):
        np.testing.assert_array_equal(actual, expected)

    getattr(reservoir, release)()
    assert reservoir.offer(keys, rows, rows, probas, _reservoir_ids(2, 1))
    expected_coverage = {1, 2} if release == "save" else {2}
    assert reservoir.covered == expected_coverage
    assert reservoir.seen == len(expected_coverage)


def test_split_inference_accumulates_stage_durations(snapshot_pipeline, monkeypatch):
    pipeline = snapshot_pipeline()
    ticks = iter(range(18))
    monkeypatch.setattr(inference, "time", types.SimpleNamespace(perf_counter=lambda: next(ticks)))
    timer = Mock(side_effect=AssertionError("accumulated stages must not write individual rows"))
    monkeypatch.setattr(inference, "stage_timer", timer)

    totals = {}
    for index in range(2):
        pipeline.run_inference(
            _make_data(2),
            "split.npy",
            cadence_key=2,
            snippet_indices=np.arange(2 * index, 2 * index + 2),
            n_file_rows=4,
            completes_cadence=False,
            stage_totals=totals,
        )
    pipeline.complete_split_cadence(2, stage_totals=totals)
    assert totals == {"encode": 2, "rf": 2, "reference_cloud_snapshot": 3, "db_write": 2}
    timer.assert_not_called()
