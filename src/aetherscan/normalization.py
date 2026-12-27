"""Versioned normalization of linear-power cadences."""

from __future__ import annotations

from functools import partial
from math import prod

import numpy as np

from aetherscan.config import LEGACY_NORMALIZATION
from aetherscan.config import TRANSFORM_VERSIONS as TRANSFORM_VERSIONS  # noqa: PLC0414

_EPSILON = 1e-10
_C_LO = np.arcsinh(np.float32(10 / 3))
_C_HI = np.arcsinh(np.float32(100))
_ROBUST_SCRATCH_BYTES = 256 * 1024**2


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
    cadence_shape = data.shape[-3:]
    rows = data.reshape(prod(data.shape[:-3]), *cadence_shape)
    params = np.empty((len(rows), cadence_shape[0], 2), dtype=np.float32)
    row_bytes = prod(cadence_shape) * data.itemsize
    block_rows = max(1, _ROBUST_SCRATCH_BYTES // max(1, row_bytes))
    # Median partitioning reorders pixels. Reuse one work buffer for both reductions
    # and across blocks, with room for at least one complete cadence.
    work = np.empty_like(rows[:block_rows])
    axes = (-2, -1)
    for start in range(0, len(rows), block_rows):
        stop = start + block_rows
        block = rows[start:stop]
        scratch = work[: len(block)]
        np.copyto(scratch, block)
        center = np.median(scratch, axis=axes, overwrite_input=True, keepdims=True)
        block -= center
        np.abs(block, out=scratch)
        scale = np.median(scratch, axis=axes, overwrite_input=True, keepdims=True)
        scale *= np.float32(1.4826)
        scale[scale == 0] = 1

        block /= scale
        block /= np.float32(3)
        np.arcsinh(block, out=block)
        block += _C_LO
        block /= _C_LO + _C_HI
        np.clip(block, 0, 1, out=block)
        params[start:stop, :, 0] = center[..., 0, 0]
        params[start:stop, :, 1] = scale[..., 0, 0]
    return data, params.reshape(*data.shape[:-2], 2)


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


def _finite_exp(log_power: np.ndarray) -> np.ndarray:
    # log(max) can round up in the working dtype, so leave one ulp before exponentiating.
    limit = np.log(np.finfo(log_power.dtype).max)
    return np.exp(np.minimum(log_power, np.nextafter(limit, limit.dtype.type(-np.inf))))


def invert(
    name: str, normalised: np.ndarray, params: np.ndarray | tuple[float, float]
) -> np.ndarray:
    """Recover approximate linear power, bounding named decodes and exponent overflow."""
    legacy = name == LEGACY_NORMALIZATION
    if legacy and np.ndim(params) == 1:
        # Preserve the historical traversal's epsilon-shifted display intensities.
        minimum, span = params
        return _finite_exp(normalised * span + minimum)

    if not legacy and name not in TRANSFORMS:
        raise KeyError(name)
    pairs = np.asarray(params, dtype=None if legacy else np.float32)
    center, scale = pairs[..., 0, None, None], pairs[..., 1, None, None]
    if name == "observation_robust_log":
        decoded = np.clip(np.asarray(normalised, dtype=np.float64), 0, 1)
        z = 3 * np.sinh(decoded * float(_C_LO + _C_HI) - float(_C_LO))
        # Below the epsilon floor the inverse is zero, so skip underflow in exp. The `<=`
        # below already routes the floor to zero, so no further clamp is needed. Float64
        # is deliberate: with the bounded exponent it is what keeps the result finite.
        log_power = z * scale + center
        floor = np.log(_EPSILON)
        linear = _finite_exp(np.maximum(log_power, floor))
        return np.where(log_power <= floor, 0, linear - _EPSILON)
    if not legacy:
        normalised = np.clip(normalised, 0, 1)
    linear = _finite_exp(normalised * scale + center)
    return linear if legacy else np.maximum(linear - np.float32(_EPSILON), 0)
