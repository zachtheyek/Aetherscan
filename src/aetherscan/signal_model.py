"""Draw and render narrowband signals on a cadence's native frequency and time axes.

A line has a Gaussian power profile of intrinsic FWHM and a centre that drifts
linearly in real time, including observation gaps. Each pixel receives the
integral over its channel box averaged over the row's exposure. Line power is
the total signal power per row before channelisation, smearing or band loss.

For one observation, snr = sqrt(n_rows) * line_power / noise_std, where noise_std
is the native per-row, per-channel standard deviation. This is the matched
de-Doppler S/N of an unresolved channel-centred tone and agrees with setigen's
intensity convention for that case. A cadence uses one reference noise level
and line power, scaled by the signal's amplitude in each observation.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from itertools import pairwise
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import erf

logger = logging.getLogger(__name__)

MIN_FWHM_HZ = 1e-9
_FWHM_PER_SIGMA = 2 * math.sqrt(2 * math.log(2))
_INV_SQRT_PI = 1 / math.sqrt(math.pi)
_SMALL_SMEAR = 0.04
_TAIL_SIGMA = 8.0
_ON_ONLY = (1.0, 0.0, 1.0, 0.0, 1.0, 0.0)


@dataclass(frozen=True)
class StampGeometry:
    """The native grid, with observation starts in seconds from the first start."""

    n_obs: int
    n_rows: int
    n_chan: int
    df_hz: float
    dt_s: float
    obs_start_s: tuple[float, ...]

    def __post_init__(self) -> None:
        counts = (self.n_obs, self.n_rows, self.n_chan)
        if any(not isinstance(count, (int, np.integer)) or count < 1 for count in counts):
            raise ValueError("Observation, row and channel counts must be positive integers")
        if not all(math.isfinite(step) and step > 0 for step in (self.df_hz, self.dt_s)):
            raise ValueError("Channel width and row duration must be finite and positive")
        starts = tuple(self.obs_start_s)
        if len(starts) != self.n_obs or starts[0] != 0 or not all(map(math.isfinite, starts)):
            raise ValueError("Provide one finite start per observation, beginning at zero")
        duration = self.n_rows * self.dt_s
        if any(end < start + duration for start, end in pairwise(starts)):
            raise ValueError("Observations cannot overlap")
        object.__setattr__(self, "obs_start_s", starts)


def observation_starts_from_gaps(
    gaps_s: Sequence[float], n_rows: int, dt_s: float
) -> tuple[float, ...]:
    """Return starts from end-to-start gaps, with the first observation at zero."""
    if n_rows < 1 or not math.isfinite(dt_s) or dt_s <= 0:
        raise ValueError("Row count and duration must be positive")
    starts = [0.0]
    duration = n_rows * dt_s
    for gap in gaps_s:
        if not math.isfinite(gap) or gap < 0:
            raise ValueError("Gaps must be finite and non-negative")
        starts.append(starts[-1] + duration + gap)
    return tuple(starts)


@dataclass(frozen=True)
class SignalParams:
    """A linear track with f0 measured in Hz from the centre of channel zero."""

    f0_hz: float
    drift_hz_s: float
    fwhm_hz: float
    snr: float
    panel_amplitude: tuple[float, ...]
    kind: str

    def __post_init__(self) -> None:
        if not all(map(math.isfinite, (self.f0_hz, self.drift_hz_s, self.fwhm_hz, self.snr))):
            raise ValueError("Signal parameters must be finite")
        if self.fwhm_hz < MIN_FWHM_HZ or self.snr < 0:
            raise ValueError(f"FWHM must be at least {MIN_FWHM_HZ:g} Hz and S/N non-negative")
        amplitude = tuple(self.panel_amplitude)
        if any(not math.isfinite(value) or value < 0 for value in amplitude):
            raise ValueError("Panel amplitudes must be finite and non-negative")
        object.__setattr__(self, "panel_amplitude", amplitude)


def line_power_for_snr(snr: float, noise_std: float, n_rows: int) -> float:
    """Return constant line power from the per-observation S/N and native noise."""
    return snr * noise_std / math.sqrt(n_rows)


def robust_noise_std(array: ArrayLike) -> float:
    """Return the population standard deviation after five median-based 3-sigma clips."""
    values = np.asanyarray(array, dtype=np.float64)
    if np.ma.isMaskedArray(values):
        values = values.compressed()
    values = values[np.isfinite(values)]
    for _ in range(5):
        if values.size == 0:
            return math.nan
        centre = np.median(values)
        std = np.std(values)
        within = (values >= centre - 3 * std) & (values <= centre + 3 * std)
        if within.all():
            return float(std)
        values = values[within]
    return float(values.std()) if values.size else math.nan


def _row_start_s(geometry: StampGeometry) -> NDArray[np.float64]:
    return np.asarray(geometry.obs_start_s)[:, None] + geometry.dt_s * np.arange(geometry.n_rows)


def track_hz(params: SignalParams, geometry: StampGeometry) -> NDArray[np.float64]:
    """Return the centre frequency at both ends of every row in Hz."""
    start = _row_start_s(geometry)
    times = np.stack((start, start + geometry.dt_s), axis=-1)
    return params.f0_hz + params.drift_hz_s * times


def track_channels(params: SignalParams, geometry: StampGeometry) -> NDArray[np.float64]:
    """Return each row's start and end centre frequency in fractional channel units."""
    return track_hz(params, geometry) / geometry.df_hz


def _check_panels(params: SignalParams, geometry: StampGeometry) -> None:
    if len(params.panel_amplitude) != geometry.n_obs:
        raise ValueError("Provide one panel amplitude per observation")


def _erf_antiderivative(z: NDArray[np.float64]) -> NDArray[np.float64]:
    gaussian = np.square(z)
    np.negative(gaussian, out=gaussian)
    np.exp(gaussian, out=gaussian)
    gaussian *= _INV_SQRT_PI
    value = erf(z)
    value *= z
    gaussian += value
    return gaussian


def _smeared_cdf(offset: NDArray[np.float64], smear: float, scale: float) -> NDArray[np.float64]:
    """Evaluate the CDF at offsets from the lower endpoint of the row's track."""
    if smear < _SMALL_SMEAR * scale:
        # Average erf about the midpoint through fourth order in h, the half-smear
        # in units of scale. This also covers zero smear exactly.
        z = (offset - smear / 2) / scale
        value = erf(z)
        if smear:
            h2 = (smear / (2 * scale)) ** 2
            z2 = np.square(z)
            correction = -(2 / 3) + (h2 / 15) * (3 - 2 * z2)
            value += (_INV_SQRT_PI * h2) * correction * z * np.exp(-z2)
        value *= 0.5
        value += 0.5
        return value

    # Within eight sigma of the sweep, the terms are at most of order smear/scale.
    # Clip distant offsets to keep subtraction of the linear tails well-conditioned.
    # In the limit of vanishing width, F(z) tends to |z| here and the CDF is a
    # clipped ramp, giving the box overlap when differenced at the channel edges.
    tail = (_TAIL_SIGMA / math.sqrt(2)) * scale
    bounded = np.clip(offset, -tail, smear + tail)
    value = _erf_antiderivative(bounded / scale)
    value -= _erf_antiderivative((bounded - smear) / scale)
    value *= 0.5 * scale / smear
    value += 0.5
    return value


def fraction_in_band(params: SignalParams, geometry: StampGeometry) -> NDArray[np.float64]:
    """Return geometric in-band line power fractions per observation, including OFFs."""
    smear = params.drift_hz_s * geometry.dt_s
    low = params.f0_hz + params.drift_hz_s * _row_start_s(geometry) + min(0, smear)
    edges = geometry.df_hz * (np.array([0, geometry.n_chan]) - 0.5)
    scale = params.fwhm_hz / _FWHM_PER_SIGMA * math.sqrt(2)
    cdf = _smeared_cdf(edges - low[..., None], abs(smear), scale)
    return np.clip((cdf[..., 1] - cdf[..., 0]).mean(axis=1), 0, 1)


def add_signal(
    stamp: NDArray[np.float32] | NDArray[np.float64],
    params: SignalParams,
    geometry: StampGeometry,
    line_power: float,
) -> None:
    """Add only the track's local pixel windows to a native float32 or float64 stamp."""
    shape = (geometry.n_obs, geometry.n_rows, geometry.n_chan)
    if stamp.shape != shape or stamp.dtype.type not in (np.float32, np.float64):
        raise ValueError(f"Expected a float32 or float64 stamp of shape {shape}")
    _check_panels(params, geometry)
    if not math.isfinite(line_power) or line_power < 0:
        raise ValueError("Line power must be finite and non-negative")
    if line_power == 0:
        return

    amplitude = np.asarray(params.panel_amplitude)
    active = np.flatnonzero(amplitude)
    if active.size == 0:
        return
    rows = np.arange(geometry.n_rows)
    start_s = np.asarray(geometry.obs_start_s)[active, None] + geometry.dt_s * rows
    drift_step = params.drift_hz_s * geometry.dt_s
    low = params.f0_hz + params.drift_hz_s * start_s + min(0, drift_step)
    smear = abs(drift_step)
    sigma = params.fwhm_hz / _FWHM_PER_SIGMA
    df = geometry.df_hz
    padding = _TAIL_SIGMA * sigma

    # Use a common window size but a separate first channel per active row.
    first = np.floor((low - padding) / df + 0.5).clip(0, geometry.n_chan).astype(np.intp)
    width = min(geometry.n_chan, math.ceil((smear + 2 * padding) / df) + 2)
    edges = first[..., None] + np.arange(width + 1)
    offsets = (edges - 0.5) * df - low[..., None]
    cdf = _smeared_cdf(offsets, smear, sigma * math.sqrt(2))
    power = cdf[..., 1:] - cdf[..., :-1]
    np.maximum(power, 0, out=power)
    power *= (amplitude[active] * line_power)[:, None, None]
    channels = edges[..., :-1]
    obs_index = active[:, None, None]
    row_index = rows[None, :, None]
    if first.max() + width <= geometry.n_chan:
        if stamp.flags.c_contiguous:
            indices = (obs_index * geometry.n_rows + row_index) * geometry.n_chan + channels
            stamp.ravel()[indices] += power
        else:
            stamp[obs_index, row_index, channels] += power
    else:
        inside = channels < geometry.n_chan
        obs_index, row_index, channels = np.broadcast_arrays(obs_index, row_index, channels)
        stamp[obs_index[inside], row_index[inside], channels[inside]] += power[inside]


def render_signal(
    params: SignalParams, geometry: StampGeometry, line_power: float
) -> NDArray[np.float64]:
    """Render the signal alone into a new float64 stamp at native resolution."""
    stamp = np.zeros((geometry.n_obs, geometry.n_rows, geometry.n_chan), dtype=np.float64)
    add_signal(stamp, params, geometry, line_power)
    return stamp


@dataclass(frozen=True)
class InjectionSpec:
    """Versioned distributions for synthetic narrowband signals and observation gaps."""

    version: int = 2
    drift_mixture: tuple[tuple[float, float, float], ...] = (
        (0.4, -4.0, 4.0),
        (0.3, -1.0, 1.0),
        (0.3, -0.2, 0.2),
    )
    fwhm_min_hz: float = 1.0
    fwhm_max_hz: float = 200.0
    snr_min: float = 8.0
    snr_max: float = 150.0
    gap_min_s: float = 20.0
    gap_max_s: float = 60.0
    edge_margin_hz: float | None = None
    rfi_probabilities: tuple[float, float, float] = (0.6, 0.25, 0.15)
    rfi_amplitude_range: tuple[float, float] = (0.7, 1.3)
    rfi_partial_on_probability: float = 0.5
    rfi_weak_off_range: tuple[float, float] = (0.2, 0.6)
    max_drift_attempts: int = 100

    def __post_init__(self) -> None:
        if self.version != 2:
            raise ValueError("Unsupported injection spec version")
        if not isinstance(self.max_drift_attempts, int) or self.max_drift_attempts < 1:
            raise ValueError("Maximum drift attempts must be a positive integer")
        if self.edge_margin_hz is not None and (
            not math.isfinite(self.edge_margin_hz) or self.edge_margin_hz < 0
        ):
            raise ValueError("Edge margin must be finite and non-negative")
        mixture = tuple(tuple(item) for item in self.drift_mixture)
        for component in mixture:
            if len(component) != 3 or not (
                math.isfinite(component[1])
                and math.isfinite(component[2])
                and component[1] <= component[2]
            ):
                raise ValueError("Drift components must be (weight, low, high) with finite bounds")
        _check_probabilities(tuple(component[0] for component in mixture))
        object.__setattr__(self, "drift_mixture", mixture)

        probabilities = tuple(self.rfi_probabilities)
        if len(probabilities) != 3:
            raise ValueError("Provide three RFI pattern probabilities")
        _check_probabilities(probabilities)
        object.__setattr__(self, "rfi_probabilities", probabilities)
        if not 0 < self.rfi_partial_on_probability < 1:
            raise ValueError("Partial RFI activation probability must lie within (0, 1)")

        amplitude_range = tuple(self.rfi_amplitude_range)
        weak_off_range = tuple(self.rfi_weak_off_range)
        for label, bounds, minimum in (
            ("FWHM", (self.fwhm_min_hz, self.fwhm_max_hz), MIN_FWHM_HZ),
            ("S/N", (self.snr_min, self.snr_max), math.nextafter(0, 1)),
            ("Gap", (self.gap_min_s, self.gap_max_s), 0.0),
            ("RFI amplitude", amplitude_range, math.nextafter(0, 1)),
            ("Weak OFF factor", weak_off_range, math.nextafter(0, 1)),
        ):
            if len(bounds) != 2 or not (minimum <= bounds[0] <= bounds[1] < math.inf):
                raise ValueError(f"{label} bounds must be finite, ordered and at least {minimum:g}")
        if weak_off_range[1] > 1:
            raise ValueError("Weak OFF factors cannot exceed 1")
        object.__setattr__(self, "rfi_amplitude_range", amplitude_range)
        object.__setattr__(self, "rfi_weak_off_range", weak_off_range)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the spec to plain values, including its version."""
        return asdict(self)

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> InjectionSpec:
        """Load the spec, restoring tuples if its sequences came from JSON."""
        return cls(**values)

    def draw_gaps(self, rng: np.random.Generator, n_obs: int = 6) -> tuple[float, ...]:
        """Draw n_obs minus one independent gaps, in cadence order."""
        if n_obs < 1:
            raise ValueError("Observation count must be positive")
        return tuple(rng.uniform(self.gap_min_s, self.gap_max_s, size=n_obs - 1))


def _check_probabilities(probabilities: tuple[float, ...]) -> None:
    if any(not 0 <= p <= 1 for p in probabilities) or not math.isclose(
        sum(probabilities), 1.0, rel_tol=0, abs_tol=1e-12
    ):
        raise ValueError("Probabilities must be non-negative and sum to one")


def _log_uniform(rng: np.random.Generator, low: float, high: float) -> float:
    value = math.exp(rng.uniform(math.log(low), math.log(high)))
    return min(max(value, low), high)


def draw_signal(
    rng: np.random.Generator, spec: InjectionSpec, geometry: StampGeometry, family: str
) -> SignalParams:
    """Draw width, S/N, panel pattern, drift attempts, then start frequency.

    For RFI, draw the pattern index first. All-panel RFI then draws six factors
    in observation order. Partial RFI draws six activation variates per attempt
    until accepted, then one factor per active panel in order. Weak-OFF RFI
    draws one common OFF factor. ETI consumes no draws for its pattern.
    Each drift attempt draws a component index then one offset within its
    bounds in Hz/s. Geometry already contains observation timing.
    """
    if geometry.n_obs != len(_ON_ONLY):
        raise ValueError("The injection spec's panel patterns require six observations")
    if family not in ("eti", "rfi"):
        raise ValueError("Signal family must be 'eti' or 'rfi'")
    fwhm = _log_uniform(rng, spec.fwhm_min_hz, spec.fwhm_max_hz)
    snr = _log_uniform(rng, spec.snr_min, spec.snr_max)
    amplitude = _ON_ONLY
    kind = "eti"
    if family == "rfi":
        pattern = rng.choice(3, p=spec.rfi_probabilities)
        kind = ("rfi_all", "rfi_partial", "rfi_weak_off")[pattern]
        if pattern == 0:
            amplitude = tuple(rng.uniform(*spec.rfi_amplitude_range, size=geometry.n_obs))
        elif pattern == 1:
            mask = rng.random(geometry.n_obs) < spec.rfi_partial_on_probability
            while not mask.any() or np.array_equal(mask, _ON_ONLY):
                mask = rng.random(geometry.n_obs) < spec.rfi_partial_on_probability
            values = np.zeros(geometry.n_obs)
            values[mask] = rng.uniform(*spec.rfi_amplitude_range, size=np.count_nonzero(mask))
            amplitude = tuple(values)
        else:
            weak = rng.uniform(*spec.rfi_weak_off_range)
            amplitude = (1.0, weak) * 3
            snr = max(snr, spec.snr_min / weak)
            if snr * weak < spec.snr_min:
                snr = math.nextafter(snr, math.inf)

    active = np.flatnonzero(amplitude)
    start = geometry.obs_start_s[active[0]]
    end = geometry.obs_start_s[active[-1]] + geometry.n_rows * geometry.dt_s
    margin = spec.edge_margin_hz
    if margin is None:
        margin = 3 * fwhm / _FWHM_PER_SIGMA + 2 * geometry.df_hz
    band_low = -0.5 * geometry.df_hz + margin
    band_high = (geometry.n_chan - 0.5) * geometry.df_hz - margin
    weights = tuple(component[0] for component in spec.drift_mixture)
    for _ in range(spec.max_drift_attempts):
        component = rng.choice(len(weights), p=weights)
        _, low, high = spec.drift_mixture[component]
        drift = rng.uniform(low, high)
        f0_min = band_low - min(drift * start, drift * end)
        f0_max = band_high - max(drift * start, drift * end)
        if f0_min <= f0_max:
            return SignalParams(rng.uniform(f0_min, f0_max), drift, fwhm, snr, amplitude, kind)
    raise ValueError(f"Signal track did not fit after {spec.max_drift_attempts} drift attempts")


def tracks_coincide(
    a: SignalParams,
    b: SignalParams,
    geometry: StampGeometry,
    min_separation_hz: float,
    max_fraction: float,
) -> bool:
    """Count shared rows whose centres approach within the threshold during the exposure."""
    _check_panels(a, geometry)
    _check_panels(b, geometry)
    if not math.isfinite(min_separation_hz) or min_separation_hz < 0 or not 0 <= max_fraction <= 1:
        raise ValueError("Require non-negative finite separation and a max fraction in [0, 1]")
    shared = (np.asarray(a.panel_amplitude) > 0) & (np.asarray(b.panel_amplitude) > 0)
    if not shared.any():
        return False
    start = _row_start_s(geometry)[shared]
    slope = a.drift_hz_s - b.drift_hz_s
    before = (a.f0_hz - b.f0_hz) + slope * start
    after = before + slope * geometry.dt_s
    separation = np.maximum(0, np.maximum(np.minimum(before, after), -np.maximum(before, after)))
    return bool(np.mean(separation < min_separation_hz) > max_fraction)
