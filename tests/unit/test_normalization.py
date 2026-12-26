"""The normalization contract at the transform and pipeline boundaries."""

from __future__ import annotations

import numpy as np
import pytest

from aetherscan import data_generation, preprocessing
from aetherscan.config import get_config
from aetherscan.normalization import TRANSFORMS, invert, normalize

_NAMES = ("observation_minmax_log", "cadence_minmax_log", "observation_robust_log")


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


@pytest.mark.parametrize("mode", (*_NAMES, "legacy_split"))
def test_generator_and_all_inference_paths(mode, tmp_path, monkeypatch):
    rng = np.random.default_rng(14)
    power = rng.uniform(1, 2, (6, 16, 64)).astype(np.float32)
    power *= np.array([10, 200, 3, 15, 100, 2], dtype=np.float32)[:, None, None]
    injected = power.astype(np.float64)
    injected[0, :, 30] += 9000

    def inject(data, *_args):
        cadence = data.copy()
        cadence[:16, 30] += 9000
        return cadence, {}, False

    monkeypatch.setattr(data_generation, "new_cadence", inject)
    generated, info = data_generation.create_true_single(
        power[None], 10, 5, 64, 2.8, 18.0, normalization=mode
    )
    config = get_config()
    monkeypatch.setattr(config.data, "normalization", mode)
    monkeypatch.setattr(config.data, "width_bin", 128)
    monkeypatch.setattr(config.data, "downsample_factor", 2)
    preprocessor = object.__new__(preprocessing.DataPreprocessor)
    preprocessor.config = config

    batch = injected[None].astype(np.float32)
    monkeypatch.setattr(preprocessing, "_GLOBAL_CHUNK_DATA", batch)
    worker = preprocessing._lognorm_worker((0, mode))
    downsampled = tmp_path / "downsampled.npy"
    np.save(downsampled, batch)
    full_width = tmp_path / "full_width.npy"
    np.save(full_width, np.repeat(batch, 2, axis=-1))
    sequential = preprocessor.load_inference_data(
        parallel=False, override_filepaths=[str(downsampled)]
    )
    full = preprocessor.load_inference_data(parallel=False, override_filepaths=[str(full_width)])

    np.testing.assert_array_equal(worker, sequential[0])
    np.testing.assert_array_equal(worker, full[0])
    assert info["lognorm_params"].dtype == np.float32
    if mode == "legacy_split":

        def master(values):
            logged = np.log(values + 1e-10)
            shifted = logged - float(logged.min())
            return shifted / float(shifted.max())

        np.testing.assert_array_equal(generated, [master(p) for p in injected])
        np.testing.assert_array_equal(worker, master(batch[0]))
        assert not np.array_equal(generated.astype(np.float32), worker)
    else:
        assert generated.dtype == np.float32
        np.testing.assert_array_equal(generated, worker)
        np.testing.assert_array_equal(info["lognorm_params"], normalize(mode, injected)[1])
