"""Versioned normalization of linear-power cadences."""

from __future__ import annotations

from functools import partial

import numpy as np

from aetherscan.config import LEGACY_NORMALIZATION
from aetherscan.config import TRANSFORM_VERSIONS as TRANSFORM_VERSIONS  # noqa: PLC0414

_EPSILON = 1e-10
_C_LO = np.arcsinh(np.float32(10 / 3))
_C_HI = np.arcsinh(np.float32(100))


def log_norm(
    data: np.ndarray, return_params: bool = False
) -> np.ndarray | tuple[np.ndarray, tuple[float, float]]:
    """Normalize one array as in legacy training, retaining its original arithmetic."""
    data = np.log(data + _EPSILON)
    minimum = float(data.min())
    data = data - minimum
    span = float(data.max())
    if span > 0:
        data = data / span
    if return_params:
        return data, (minimum, span)
    return data


def _log_power(cadence: np.ndarray, inplace: bool) -> np.ndarray:
    if inplace:
        data = np.asarray(cadence, dtype=np.float32, order="C")
    else:
        data = np.array(cadence, dtype=np.float32, order="C", copy=True)
    data += np.float32(_EPSILON)
    np.log(data, out=data)
    return data


def _named_minmax(
    cadence: np.ndarray, *, axes: tuple[int, ...], inplace: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    data = _log_power(cadence, inplace)
    minimum = data.min(axis=axes, keepdims=True)
    data -= minimum
    span = data.max(axis=axes, keepdims=True)
    np.divide(data, span, out=data, where=span > 0)
    params = np.stack((minimum[..., 0, 0], span[..., 0, 0]), axis=-1)
    if len(axes) == 3:
        params = np.repeat(params, data.shape[-3], axis=-2)
    return data, params


def _observation_robust_log(
    cadence: np.ndarray, *, inplace: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Express excess power relative to each observation's noise floor and noise scale.

    Bright lines no longer set the scale for the rest of the cadence. Removing gain
    differences between pointings preserves relative ON/OFF line strength in noise units.
    Gain invariance is approximate below about 1e-6 because of the log epsilon. Arcsinh
    leaves the noise in a fixed, approximately linear range and compresses bright features
    up to the clip at 300 noise units.
    """
    data = _log_power(cadence, inplace)
    axes = (-2, -1)
    # Partitioning can reorder pixels. Reuse one scratch array for both median reductions.
    work = data.copy()
    center = np.median(work, axis=axes, overwrite_input=True, keepdims=True)
    data -= center
    np.abs(data, out=work)
    scale = np.median(work, axis=axes, overwrite_input=True, keepdims=True)
    del work
    scale *= np.float32(1.4826)
    scale[scale == 0] = 1

    data /= scale
    data /= np.float32(3)
    np.arcsinh(data, out=data)
    data += _C_LO
    data /= _C_LO + _C_HI
    np.clip(data, 0, 1, out=data)
    params = np.stack((center[..., 0, 0], scale[..., 0, 0]), axis=-1)
    return data, params


TRANSFORMS = {
    "observation_minmax_log": partial(_named_minmax, axes=(-2, -1)),
    "cadence_minmax_log": partial(_named_minmax, axes=(-3, -2, -1)),
    "observation_robust_log": _observation_robust_log,
}


def normalize(
    name: str, cadence: np.ndarray, *, inplace: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Return float32 values in [0, 1] and float32 pairs per observation.

    The final three axes are observations, time and frequency. With inplace=True a
    contiguous float32 input may be overwritten.
    """
    return TRANSFORMS[name](cadence, inplace=inplace)


def normalize_for_training(mode: str, cadence: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Normalize one assembled training cadence, preserving the legacy panel path."""
    if mode != LEGACY_NORMALIZATION:
        return normalize(mode, cadence)

    final = np.empty(cadence.shape, dtype=np.float64)
    params = np.empty((len(cadence), 2), dtype=np.float32)
    for i, panel in enumerate(cadence):
        final[i], params[i] = log_norm(panel, return_params=True)
    return final, params


def normalize_for_inference(mode: str, cadence: np.ndarray, *, inplace: bool = False) -> np.ndarray:
    """Normalize one or more inference stamps using the saved model's mode."""
    name = "cadence_minmax_log" if mode == LEGACY_NORMALIZATION else mode
    return normalize(name, cadence, inplace=inplace)[0]


def invert(
    name: str, normalised: np.ndarray, params: np.ndarray | tuple[float, float]
) -> np.ndarray:
    """Recover approximate linear power for display; clipped robust values lose information."""
    legacy = name == LEGACY_NORMALIZATION
    if legacy and np.ndim(params) == 1:
        # Preserve the historical traversal's epsilon-shifted display intensities.
        minimum, span = params
        return np.exp(normalised * span + minimum)

    if not legacy and name not in TRANSFORMS:
        raise KeyError(name)
    pairs = np.asarray(params, dtype=None if legacy else np.float32)
    center, scale = pairs[..., 0, None, None], pairs[..., 1, None, None]
    if name == "observation_robust_log":
        normalised = np.float32(3) * np.sinh(normalised * (_C_LO + _C_HI) - _C_LO)
    linear = np.exp(normalised * scale + center)
    return linear if legacy else np.maximum(linear - np.float32(_EPSILON), 0)
