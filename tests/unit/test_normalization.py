"""The normalization contract at the transform and pipeline boundaries."""

from __future__ import annotations

import tracemalloc
from functools import partial
from inspect import Parameter, signature

import numpy as np
import pytest

from aetherscan import data_generation, normalization, preprocessing
from aetherscan.config import LEGACY_NORMALIZATION, get_config
from aetherscan.normalization import (
    TRANSFORM_VERSIONS,
    TRANSFORMS,
    invert,
    normalize,
    normalize_for_training,
)

_NAMES = ("observation_minmax_log", "cadence_minmax_log", "observation_robust_log")


def test_transform_versions_cover_every_mode():
    assert set(TRANSFORM_VERSIONS) == set(TRANSFORMS) | {LEGACY_NORMALIZATION}


def test_create_false_requires_normalization():
    assert signature(data_generation.create_false).parameters["normalization"].default is (
        Parameter.empty
    )


def _reference(name, cadence):
    logged = np.log(cadence.astype(np.float64) + 1e-10)
    values, params = [], []
    for panel in logged:
        population = logged if name == "cadence_minmax_log" else panel
        if name == "observation_robust_log":
            center = np.median(population)
            scale = 1.4826 * np.median(np.abs(population - center)) or 1.0
            lo, hi = np.arcsinh(10 / 3), np.arcsinh(100)
            y = np.clip((np.arcsinh((panel - center) / (3 * scale)) + lo) / (lo + hi), 0, 1)
        else:
            center = population.min()
            scale = population.max() - center
            y = (panel - center) / (scale or 1.0)
        values.append(y)
        params.append((center, scale))
    return np.array(values), np.array(params)


@pytest.mark.parametrize("name", _NAMES)
def test_forward_and_inverse_against_reference(name):
    rng = np.random.default_rng(74)
    cadences = rng.uniform(0.1, 9, size=(2, 3, 6, 5, 32))
    cadences[0, 0, 0] = 2.0
    cadences[0, 0, 1, 0, 0] = 0
    assert set(TRANSFORMS) == set(_NAMES)
    transformed, params = TRANSFORMS[name](cadences)
    assert transformed.shape == cadences.shape
    assert params.shape == (2, 3, 6, 2)
    assert transformed.dtype == params.dtype == np.float32
    assert 0 <= transformed.min() <= transformed.max() <= 1
    for index in np.ndindex(2, 3):
        expected, expected_params = _reference(name, cadences[index])
        np.testing.assert_allclose(transformed[index], expected, atol=3e-7)
        np.testing.assert_allclose(params[index], expected_params, atol=2e-6)
    keep = (transformed > 0) & (transformed < 1) if name.endswith("robust_log") else ...
    np.testing.assert_allclose(
        invert(name, transformed, params)[keep], cadences[keep], rtol=6e-6, atol=1e-15
    )


def test_robust_noise_line_and_gain():
    rng = np.random.default_rng(13)
    power = np.exp(rng.normal(2, 0.3, size=(6, 16, 512))).astype(np.float32)
    name = "observation_robust_log"
    before, _ = normalize(name, power)
    changed = power.copy()
    changed[0, :, 33] = 1e9
    after, _ = normalize(name, changed)
    np.testing.assert_array_equal(after[1:], before[1:])
    assert np.max(np.abs(after[0, :, 33] - before[0, :, 33])) > 0.3
    mask = np.arange(power.shape[-1]) != 33
    # The line touches 16 / 8192 pixels. The covered example allows a few millipoints
    # for the resulting median/MAD shifts, much less than the line response itself.
    np.testing.assert_allclose(after[0, :, mask], before[0, :, mask], atol=0.003, rtol=0)
    changed = power.copy()
    changed[0] *= 1e7
    after, _ = normalize(name, changed)
    # Float32 log/median rounding grows with the gain's offset in log space.
    np.testing.assert_allclose(after, before, atol=2e-6, rtol=0)

    lo, hi = np.arcsinh(10 / 3), np.arcsinh(100)
    band = (np.arcsinh(np.array([-3, 3]) / 3) + lo) / (lo + hi)
    assert np.mean((before >= band[0]) & (before <= band[1])) > 0.995
    constant, params = normalize(name, np.full((6, 5, 32), 4))
    np.testing.assert_array_equal(params[:, 1], 1)
    np.testing.assert_allclose(constant, lo / (lo + hi), atol=6e-8)


def test_legacy_inverse_preserves_the_traversal_pair():
    values = np.arange(24, dtype=np.float32).reshape((2, 3, 4)) / 24
    pair = (14.2132112, 2.3898978)
    np.testing.assert_array_equal(
        invert("legacy_split", values, pair), np.exp(values * pair[1] + pair[0])
    )


def test_legacy_inverse_broadcasts_observation_pairs():
    values = np.arange(48, dtype=np.float32).reshape((2, 3, 2, 4)) / 48
    pairs = np.arange(12, dtype=np.float32).reshape((2, 3, 2)) / 10
    expected = np.empty_like(values)
    for index in np.ndindex(values.shape[:2]):
        minimum, span = pairs[index]
        expected[index] = np.exp(values[index] * span + minimum)
    np.testing.assert_array_equal(invert("legacy_split", values, pairs), expected)


@pytest.mark.parametrize("mode", (*_NAMES, LEGACY_NORMALIZATION))
def test_inverse_of_saturated_decode_is_finite(mode):
    power = np.array([[[0, np.finfo(np.float32).max]]], dtype=np.float32)
    _, params = normalize_for_training(mode, power)
    decoded = np.array([[[0, 1]]], dtype=np.float32)
    with np.errstate(all="raise"):
        restored = invert(mode, decoded, params)
    assert np.isfinite(restored).all()
    assert restored[0, 0, 1] > restored[0, 0, 0]


@pytest.mark.parametrize("mode", _NAMES)
def test_named_inverse_clips_decodes_to_the_forward_domain(mode):
    power = np.array([[[1, 3, 9, 27]]], dtype=np.float32)
    _, params = normalize(mode, power)
    decoded = np.array([[[-1, 0, 1, 2]]], dtype=np.float32)
    with np.errstate(all="raise"):
        restored = invert(mode, decoded, params)
        np.testing.assert_array_equal(restored, invert(mode, decoded.clip(0, 1), params))


@pytest.fixture
def adversarial_powers():
    rng = np.random.default_rng(14)
    powers = rng.uniform(1, 2, (2, 6, 16, 64)).astype(np.float32)
    powers *= np.array([50, 3, 400, 1, 9, 0.2], dtype=np.float32)[None, :, None, None]
    powers[0, 3] = 7 + rng.normal(0, 1e-6, size=(16, 64))
    powers[1] *= 1e6
    powers[1, 5] = 4.0
    return powers


@pytest.mark.parametrize("leading_shape", [(6,), (2, 3)])
@pytest.mark.parametrize("inplace", [False, True])
def test_robust_scratch_limit_is_bit_identical(
    adversarial_powers, leading_shape, inplace, monkeypatch
):
    cadence_shape = adversarial_powers.shape[1:]
    powers = np.tile(adversarial_powers, (3, 1, 1, 1))
    powers *= np.arange(1, 7, dtype=np.float32)[:, None, None, None]
    powers[0, 0, :, 30] += 1e6
    powers[4, 1, :, :40] = 0
    powers = powers.reshape(*leading_shape, *cadence_shape)
    cadence_bytes = adversarial_powers[0].nbytes
    mode = "observation_robust_log"
    monkeypatch.setattr(normalization, "_ROBUST_SCRATCH_BYTES", 7 * cadence_bytes)
    expected, expected_params = normalize(mode, powers)

    for limit in (1, 4 * cadence_bytes):
        monkeypatch.setattr(normalization, "_ROBUST_SCRATCH_BYTES", limit)
        source = powers.copy()
        actual, params = normalize(mode, source, inplace=inplace)
        assert np.shares_memory(actual, source) == inplace
        np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
        np.testing.assert_array_equal(params.view(np.uint32), expected_params.view(np.uint32))


def test_robust_inplace_scratch_is_bounded(monkeypatch):
    limit = 256 * 1024
    # Allow 94 KiB for returned parameter pairs and up to 98 KiB for reductions and overhead.
    margin = 192 * 1024
    monkeypatch.setattr(normalization, "_ROBUST_SCRATCH_BYTES", limit)
    powers = np.random.default_rng(13).random((2000, 6, 4, 32), dtype=np.float32)

    tracemalloc.start()
    try:
        result, _ = normalize("observation_robust_log", powers, inplace=True)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert result is powers
    assert peak <= limit + margin


def test_robust_loader_handles_a_chunk_without_valid_stamps():
    chunk = np.zeros((2, 6, 16, 64), dtype=np.float32)
    result, valid = preprocessing._log_norm_chunk_vectorized(chunk, "observation_robust_log")
    assert result.shape == (0, 6, 16, 64)
    assert not valid.any()


@pytest.mark.parametrize("mode", (*_NAMES, "legacy_split"))
def test_generator_and_all_inference_paths(mode, tmp_path, monkeypatch, adversarial_powers):
    def inject(data, snr, *_args):
        cadence = data.copy()
        if snr == 10:
            cadence[:, 30] += 9000
        else:
            cadence[:, 31] += 50000
        return cadence

    monkeypatch.setattr(data_generation, "_inject_drawn_signal", inject)
    cases = (
        (partial(data_generation.create_false, inject=False), False, False),
        (data_generation.create_false, True, False),
        (data_generation.create_true_single, False, True),
        (partial(data_generation.create_true_double, dynamic_range=2), True, True),
    )
    generated, raw_stamps, sidecars = [], [], []
    for power in adversarial_powers:
        for create, rfi, eti in cases:
            result, info = create(
                power[None], 10 if rfi else 20, 0, 64, 2.8, 18.0, normalization=mode
            )
            raw = power.astype(np.float64) if rfi or eti else power.copy()
            if rfi:
                raw[:, :, 30] += 9000
            if eti:
                raw[::2, :, 31] += 50000
            generated.append(result)
            raw_stamps.append(raw)
            sidecars.append(info["lognorm_params"])

    config = get_config()
    monkeypatch.setattr(config.data, "normalization", mode)
    monkeypatch.setattr(config.data, "width_bin", 128)
    monkeypatch.setattr(config.data, "downsample_factor", 2)
    monkeypatch.setattr(config.data, "inference_background_load_chunk_size", 3)
    monkeypatch.setattr(config.manager, "n_processes", 1)
    preprocessor = object.__new__(preprocessing.DataPreprocessor)
    preprocessor.config = config

    batch = np.asarray(raw_stamps, dtype=np.float32)
    monkeypatch.setattr(preprocessing, "_GLOBAL_CHUNK_DATA", batch)
    workers = np.stack([preprocessing._lognorm_worker((i, mode)) for i in range(len(batch))])
    downsampled = tmp_path / "downsampled.npy"
    np.save(downsampled, batch)
    full_width = tmp_path / "full_width.npy"
    np.save(full_width, np.repeat(batch, 2, axis=-1))
    # The one-worker parallel route takes the configured chunks (3 + 3 + 2).
    for parallel, path in ((True, downsampled), (False, downsampled), (False, full_width)):
        loaded = preprocessor.load_inference_data(parallel=parallel, override_filepaths=[str(path)])
        assert loaded.dtype == workers.dtype == np.float32
        np.testing.assert_array_equal(loaded.view(np.uint32), workers.view(np.uint32))

    params = np.stack(sidecars)
    assert params.dtype == np.float32
    generated = np.stack(generated)
    if mode == "legacy_split":

        def master(values):
            logged = np.log(values + 1e-10)
            shifted = logged - float(logged.min())
            span = float(shifted.max())
            return shifted / span if span > 0 else shifted

        expected = np.array([[master(panel) for panel in raw] for raw in raw_stamps])
        np.testing.assert_array_equal(generated.view(np.uint64), expected.view(np.uint64))
        expected_inference = np.stack([master(raw) for raw in batch])
        np.testing.assert_array_equal(workers.view(np.uint32), expected_inference.view(np.uint32))
        assert not np.array_equal(generated.astype(np.float32), workers)
    else:
        assert generated.dtype == np.float32
        np.testing.assert_array_equal(generated.view(np.uint32), workers.view(np.uint32))
        np.testing.assert_array_equal(params, normalize(mode, batch)[1])
