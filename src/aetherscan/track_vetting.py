"""Measure and classify native-resolution narrowband tracks."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import median_filter
from scipy.special import stdtr

from aetherscan.signal_model import StampGeometry

_MAD = 1.4826
# Three limits on what is used, taken from float32 whatever dtype carries the cadence:
# no sample above its largest number in magnitude and a channel mean of at least its
# smallest normal number (else the channel is unusable), and no gain-corrected
# residual above its largest number (else the row is). They keep data that cannot be
# power spectra away from the arithmetic; they are not a proof against overflow.
_SAMPLE_MAX = float(np.finfo(np.float32).max)
_SAMPLE_TINY = float(np.finfo(np.float32).tiny)
_EARTH_ROTATION = 7.2921150e-5**3 * 6.378137e6 / 299792458


def _finite(value: float | None) -> bool:
    return value is not None and math.isfinite(value)


def _shown(value: float | None) -> float | str:
    """A quantity as a reason prints it."""
    return value if _finite(value) else "unavailable"


def _json(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_json(item) for item in value]
    if isinstance(value, np.generic):
        return _json(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


@dataclass(frozen=True)
class VettingParams:
    """Search and calibration controls."""

    baseline_block: int = 64
    baseline_smooth_blocks: int = 9
    noise_block: int = 256
    widths: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64)
    max_drift_hz_s: float = 4.0
    curvature_factor: float = 5.0
    position_slack_channels: float = 2.0
    node_drift_steps: int = 2
    exclusion_channels: int = 150
    alpha_on: float = 0.01
    alpha_off: float = 0.01
    alpha_marginal: float = 0.05
    min_tiles: int = 100
    max_tiles: int = 400
    max_tracks: int = 5
    max_passes: int = 10
    min_rows_fraction: float = 0.75
    limit_gate: float = 4.5
    min_on_tiles: int = 80
    clutter_gate: float = 1.5

    def __post_init__(self) -> None:
        if not math.isfinite(self.limit_gate) or self.limit_gate <= 0:
            raise ValueError("Provide a finite positive thermal limit gate")
        if not math.isfinite(self.clutter_gate) or self.clutter_gate <= 0:
            raise ValueError("Provide a finite positive surroundings clutter gate")
        counts = (
            self.baseline_block,
            self.baseline_smooth_blocks,
            self.noise_block,
            self.min_tiles,
            self.min_on_tiles,
            self.max_tiles,
            self.max_tracks,
            self.max_passes,
            *self.widths,
        )
        if not self.widths or any(not isinstance(n, (int, np.integer)) or n < 1 for n in counts):
            raise ValueError("Provide positive integer block sizes, widths, tile and track limits")
        if self.baseline_smooth_blocks % 2 == 0 or self.noise_block < 2:
            raise ValueError(
                "Provide an odd baseline smoothing window and a noise block of at least two channels"
            )
        if not 4 <= self.min_on_tiles <= self.max_tiles:
            raise ValueError("Require 4 <= min_on_tiles <= max_tiles")
        if not 4 <= self.min_tiles <= self.max_tiles:
            raise ValueError("Require 4 <= min_tiles <= max_tiles")
        if any(
            not isinstance(n, (int, np.integer)) or n < 0
            for n in (self.node_drift_steps, self.exclusion_channels)
        ):
            raise ValueError("Provide non-negative integer node drift and exclusion bounds")
        if any(
            not math.isfinite(x) or x < 0
            for x in (self.max_drift_hz_s, self.curvature_factor, self.position_slack_channels)
        ):
            raise ValueError("Provide finite non-negative drift, curvature and position bounds")
        if not (0 < self.alpha_on < 1 and 0 < self.alpha_off <= self.alpha_marginal < 1):
            raise ValueError(
                "Provide positive alpha thresholds below one, with alpha_off <= alpha_marginal"
            )
        if not 0 < self.min_rows_fraction <= 1:
            raise ValueError("Require min_rows_fraction in (0, 1]")
        object.__setattr__(self, "widths", tuple(sorted(set(self.widths))))

    def to_dict(self) -> dict[str, Any]:
        return _json(asdict(self))


_DEFAULT = VettingParams()


@dataclass(frozen=True)
class ObservationVetting:
    """Measurement and evidence from one observation."""

    role: str
    status: str
    statistic: float | None = None
    p_value: float | None = None
    chance_fraction: float | None = None
    n_tiles: int = 0
    frequency_hz: float | None = None
    offset_hz: float | None = None
    drift_hz_s: float | None = None
    width_channels: int | None = None
    width_hz: float | None = None
    power: float | None = None
    power_error: float | None = None
    power_ratio: float | None = None
    power_ratio_error: float | None = None
    upper_limit: float | None = None
    background_power: float | None = None
    aperture_fraction: float = 0.0
    model_frequency_hz: float | None = None
    model_drift_hz_s: float | None = None
    drift_offset_hz_s: float | None = None
    fixed_track_p_value: float | None = None
    fixed_track_tiles: int = 0
    fixed_track_chance_fraction: float | None = None
    window_status: str | None = None
    reasons: tuple[str, ...] = ()
    reference_spread_sigma: float | None = None
    upper_limit_thermal: float | None = None
    control_to_thermal: float | None = None
    surroundings_to_thermal: float | None = None
    presence_estimate: str | None = None
    absence_estimate: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return _json(asdict(self))


@dataclass(frozen=True)
class SeedExcess:
    """First-pass excess for an independently searched ON observation."""

    observation: int
    frequency_hz: float
    drift_hz_s: float
    width_channels: int
    width_hz: float
    statistic: float


@dataclass(frozen=True)
class TrackVetting:
    """Measurements and review tier for one discovered family."""

    tier: str
    reasons: tuple[str, ...]
    in_search: bool
    frequency_hz: float
    drift_hz_s: float
    drift_change_hz_s2: float | None
    seed_observation: int
    off_status: str
    off_joint_p_value: float | None
    max_off_power_ratio: float | None
    max_off_upper_limit: float | None
    observations: tuple[ObservationVetting, ...]
    fixed_track_p_value: float | None
    decision_tests: tuple[str, ...]
    mean_on_observations: tuple[int, ...]
    joint_tiles: int
    fixed_track_tiles: int
    joint_chance_fraction: float | None
    fixed_track_chance_fraction: float | None

    def to_dict(self) -> dict[str, Any]:
        return _json(asdict(self))


@dataclass(frozen=True)
class Candidate:
    """Sky coordinates at the event reference time and inclusive match tolerances."""

    frequency_hz: float
    frequency_tolerance_hz: float
    drift_hz_s: float | None = None
    drift_tolerance_hz_s: float | None = None
    epoch_s: float | None = None

    def __post_init__(self):
        if not all(
            math.isfinite(v)
            for v in (
                self.frequency_hz,
                self.frequency_tolerance_hz,
                self.drift_tolerance_hz_s or 0.0,
                self.epoch_s or 0.0,
            )
        ):
            raise ValueError("Candidate coordinates and tolerances must be finite")
        if min(self.frequency_tolerance_hz, self.drift_tolerance_hz_s or 0.0) < 0 or (
            self.drift_hz_s is not None and not math.isfinite(self.drift_hz_s)
        ):
            raise ValueError("Provide nonnegative tolerances and a finite candidate drift")


@dataclass(frozen=True)
class EventVetting:
    """Review record for a native-resolution candidate search."""

    t_ref_s: float | None
    params: VettingParams
    tier: str
    reasons: tuple[str, ...]
    tracks: tuple[TrackVetting, ...] = ()
    strongest_excess: tuple[SeedExcess, ...] = ()
    n_passes: int = 0
    stopped_because: str = "unusable_observations"
    method_version: int = 5
    candidate: Candidate | None = None
    matched_track: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return _json(asdict(self))


@dataclass
class _Panel:
    r: NDArray
    z: NDArray
    rows: NDArray
    usable: NDArray
    peeled: NDArray
    reasons: tuple[str, ...]
    bandpass: NDArray | None = None
    reference_cache: dict | None = field(default=None, init=False)
    peel_history: list[_Cell] = field(default_factory=list)


def _low_scale(values: NDArray, median: float) -> float:
    below = values[values < median]
    return float(_MAD * np.median(median - below)) if below.size else 0.0


def _bandpass(spectrum: NDArray, usable: NDArray, params: VettingParams) -> NDArray:
    block = params.baseline_block
    count = max(1, spectrum.size // block)
    last = (count - 1) * block
    medians = np.full(count, np.nan)
    valid = usable[:last].reshape(-1, block).any(axis=1)
    if valid.any():
        medians[np.flatnonzero(valid)] = np.nanmedian(
            spectrum[:last].reshape(-1, block)[valid], axis=1
        )
    if usable[last:].any():
        medians[-1] = np.nanmedian(spectrum[last:])
    half = params.baseline_smooth_blocks // 2
    padded = np.pad(medians, half, constant_values=np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(padded, params.baseline_smooth_blocks)
    known = np.isfinite(windows).any(axis=1)
    centers = (np.arange(count) + 0.5) * block - 0.5
    centers[-1] = (last + spectrum.size - 1) / 2
    return np.interp(np.flatnonzero(usable), centers[known], np.nanmedian(windows[known], axis=1))


def _relative_scale(z: NDArray, usable: NDArray, params: VettingParams) -> NDArray:
    width = min(params.noise_block, z.shape[1])
    starts = np.arange(0, z.shape[1] - width + 1, max(1, width // 2))
    if starts[-1] + width != z.shape[1]:
        starts = np.append(starts, z.shape[1] - width)
    rho = np.zeros(starts.size)
    check = np.arange(starts.size)
    if usable.all():
        blocks = np.lib.stride_tricks.sliding_window_view(z, width, axis=1)
        values = blocks[:, starts].transpose(1, 0, 2).reshape(starts.size, -1)
        half = values.shape[1] // 2
        middle = ((values.shape[1] - 1) // 2, half)
        lower = ((half - 1) // 2, half // 2)
        ranked = np.partition(values, (*middle, *lower), axis=1)
        medians = ranked[:, middle].mean(axis=1)
        continuous = (values < medians[:, None]).sum(axis=1) == half
        rho[continuous] = _MAD * (medians - ranked[:, lower].mean(axis=1))[continuous]
        check = np.flatnonzero(~continuous)
    for i in check:
        start = starts[i]
        block = z[:, start : start + width][:, usable[start : start + width]]
        rho[i] = _low_scale(block, float(np.median(block))) if block.size else 0
    good = np.isfinite(rho) & (rho > 0)
    if not good.any():
        raise ValueError("no positive local noise scale")
    return np.interp(
        np.arange(z.shape[1]), starts[good] + (width - 1) / 2, rho[good] / np.median(rho[good])
    )


def _flatten(raw: NDArray, masked: NDArray, params: VettingParams) -> _Panel:
    with np.errstate(over="ignore"):  # An overflowed mean is not finite: unusable.
        spec = raw.mean(axis=0, dtype=np.float64)
    peak = np.abs(raw).max(axis=0)
    usable = ~masked & np.isfinite(spec) & (spec >= _SAMPLE_TINY) & (peak <= _SAMPLE_MAX)
    # The reason names three kinds among the unusable channels; masked channels and
    # those with a non-finite sample are in the total only, and a channel with a
    # sample above the range is counted there whatever its mean.
    in_range = ~masked & (peak <= _SAMPLE_MAX)
    kinds = (
        (~masked & np.isfinite(peak) & (peak > _SAMPLE_MAX), "a sample above the float32 range"),
        (in_range & (spec <= 0), "a time mean that is not positive"),
        (
            in_range & (spec > 0) & (spec < _SAMPLE_TINY),
            "a positive time mean below the smallest normal float32 number",
        ),
    )
    detail = ", ".join(f"{np.count_nonzero(m)} with {what}" for m, what in kinds if m.any())
    detail = f" (including {detail})" if detail else ""
    if not usable.any():
        raise ValueError(f"all {raw.shape[1]} channels are unusable{detail}")
    shape = _bandpass(np.where(usable, spec, np.nan), usable, params)
    if not np.isfinite(shape).all() or (shape <= 0).any():
        raise ValueError("no finite positive bandpass shape")
    pixels = raw[:, usable] if not usable.all() else raw
    normalized = pixels / shape
    median = np.median(normalized, axis=1, keepdims=True)
    deviations = np.abs(normalized - median)
    near = deviations <= 4 * _MAD * np.median(deviations, axis=1, keepdims=True)
    gain = np.sum(np.where(near, normalized, 0), axis=1) / np.maximum(near.sum(axis=1), 1)
    valid = np.isfinite(normalized).all(axis=1) & np.isfinite(gain) & (gain > 0)
    flat = normalized[valid] / gain[valid, None] - 1
    sigma = _MAD * np.median(np.abs(flat - np.median(flat, axis=1, keepdims=True)), axis=1)
    good_noise = np.isfinite(sigma) & (sigma > 0) & (np.abs(flat) <= _SAMPLE_MAX).all(axis=1)
    rows = np.flatnonzero(valid)[good_noise]
    reasons = []
    if not usable.all():
        reasons.append(f"{np.count_nonzero(~usable)} unusable channels{detail}.")
    if rows.size < raw.shape[0]:
        missing = np.setdiff1d(np.arange(raw.shape[0]), rows) + 1
        reasons.append(f"Unusable rows (1-based): {', '.join(map(str, missing))}.")
    if rows.size < math.ceil(params.min_rows_fraction * raw.shape[0]):
        raise ValueError(f"only {rows.size} usable rows; {' '.join(reasons)}")
    r = np.zeros(raw.shape)
    z = np.zeros(raw.shape)
    r[np.ix_(rows, usable)] = flat[good_noise]
    z[rows] = r[rows] / sigma[good_noise, None]
    z /= _relative_scale(z[rows], usable, params)
    bandpass = np.ones(raw.shape[1])
    bandpass[usable] = shape
    panel = _Panel(r, z, rows, usable, np.zeros(raw.shape, dtype=bool), tuple(reasons), bandpass)
    panel.reference_cache = {}
    return panel


def _round(values):
    return np.floor(values + 0.5).astype(np.intp)


def _fractions(n: int) -> NDArray:
    return (np.arange(n) + 0.5) / n - 0.5


def _shifts(grid: NDArray, panel: _Panel) -> NDArray:
    return _round(grid[:, None] * _fractions(panel.z.shape[0])[panel.rows])


@dataclass(frozen=True)
class _Cell:
    channel: float
    drift: int
    width: int
    z: float
    scan_p: float = 1.0


def _centroid(panel: _Panel, c: int, n: int, w: int) -> float:
    offsets = np.arange(-(w // 2) - 1, w - w // 2 + 1)
    cols = c + _shifts(np.array([n]), panel).T + offsets
    in_band = (cols >= 0) & (cols < panel.z.shape[1])
    cols = cols.clip(0, panel.z.shape[1] - 1)
    rows = panel.rows[:, None]
    weights = (
        np.where(in_band & ~panel.peeled[rows, cols], panel.r[rows, cols], 0)
        .sum(axis=0)
        .clip(min=0)
    )
    return float(c + weights @ offsets / weights.sum()) if weights.any() else float(c)


def _seed(panel: _Panel, grid: NDArray, lo: int, hi: int, widths: tuple[int, ...]) -> _Cell | None:
    channels = np.arange(lo, hi)
    usable = panel.usable[channels]
    if not usable.any():
        return None
    best = None
    maxima = []
    n_cells = 0
    for i, w, d in _scores(panel, grid, channels, widths, seed=True):
        scores = d[0]
        valid = np.isfinite(scores) & usable
        values = scores[valid]
        if values.size < 4:
            continue
        median = float(np.median(values))
        scale = _low_scale(values, median)
        if scale <= 0:
            continue
        z = (values - median) / scale
        j = int(z.argmax())
        c = int(channels[valid][j])
        key = (z[j], -abs(grid[i]), -c, -w)
        if best is None or key > best[0]:
            best = key, c, int(grid[i]), w
        blocks = z.size // 16
        if blocks:
            maxima.extend(z[: 16 * blocks].reshape(blocks, 16).max(axis=1))
        n_cells += len(z)
    if best is None:
        return None
    key, c, n, w = best
    prob = _gumbel(key[0], np.asarray(maxima)) if len(maxima) >= 4 else None
    scan_p = min(1.0, prob * max(1, n_cells / 16)) if prob is not None else 1.0
    return _Cell(_centroid(panel, c, n, w), n, w, key[0], scan_p)


def _footprint(shifts: NDArray, half: int, width: int) -> tuple[NDArray, NDArray, int]:
    left = shifts.min(axis=0) - half - width // 2
    right = shifts.max(axis=0) + half + width - width // 2
    return left, right, int((right - left).max())


def _clear(panel: _Panel, centers: NDArray, left: NDArray, right: NDArray) -> NDArray:
    if panel.usable.all() and not panel.peeled.any():
        return (centers + left.min() >= 0) & (centers + right.max() <= panel.z.shape[1])
    bad = ~panel.usable | panel.peeled[panel.rows]
    count = np.pad(np.cumsum(bad, axis=1), ((0, 0), (1, 0)))
    rows = np.arange(len(panel.rows))[:, None]
    starts = centers + left[:, None]
    stops = centers + right[:, None]
    inside = (starts >= 0) & (stops <= panel.z.shape[1])
    return (
        inside
        & (
            count[rows, starts.clip(0, panel.z.shape[1])]
            == count[rows, stops.clip(0, panel.z.shape[1])]
        )
    ).all(axis=0)


def _tiles(
    panel: _Panel,
    c: int,
    h: int,
    shifts: NDArray,
    width: int,
    params: VettingParams,
    stride_floor: int = 0,
) -> tuple[NDArray, int]:
    left, right, stride = _footprint(shifts, h, width)
    stride = max(stride, stride_floor)
    n_chan = panel.z.shape[1]
    margin = width + int(abs(shifts).max())
    exclusion = params.exclusion_channels + h + width
    first = (exclusion + h) // stride + 1
    steps = np.arange(first, n_chan // stride + 2)
    centers = c + (stride * steps[:, None] * np.array([-1, 1])).ravel()
    centers = centers[(centers - h >= margin) & (centers + h < n_chan - margin)]
    if not panel.usable.all():
        bad_channels = np.pad(np.cumsum(~panel.usable), (1, 0))
        centers = centers[bad_channels[centers - h] == bad_channels[centers + h + 1]]
    centers = centers[_clear(panel, centers, left, right)][: params.max_tiles]
    needed = 2 * (margin + h + (first + math.ceil(params.min_tiles / 2) - 1) * stride) + 1
    if centers.size < params.min_tiles:
        needed = max(needed, n_chan + stride * (params.min_tiles - centers.size))
    return centers, needed


def _gumbel(stat: float, tiles: NDArray) -> float | None:
    if not math.isfinite(stat):
        return None
    ordered = np.sort(tiles)
    q = (np.arange(ordered.size) + 0.5) / ordered.size
    g = -np.log(-np.log(q))
    slopes = []
    for lo, hi in ((0.1, 0.5), (0.5, 0.9)):
        take = (q >= lo) & (q <= hi)
        if take.sum() < 2:
            return None
        x = g[take] - g[take].mean()
        slopes.append(x @ ordered[take] / (x @ x))
    beta = min(slopes)
    if not math.isfinite(beta) or beta <= 0:
        return None
    mu = np.median(ordered) + math.log(math.log(2)) * beta
    return float(-np.expm1(-np.exp(np.clip(-(stat - mu) / beta, -745, 700))))


@dataclass(frozen=True)
class _Test:
    cell: _Cell | None = None
    p: float | None = None
    chance: float | None = None
    tiles: int = 0
    reason: str = ""
    offsets: NDArray | None = None
    reference: NDArray | None = None
    absence_stat: float | None = None
    absence_p: float | None = None
    absence_reference: NDArray | None = None


def _aligned(panel, shifts, lo, hi):
    """Gain-corrected, track-aligned row samples. Missing pixels carry no weight."""
    key = ("raw",)
    cache = panel.reference_cache
    if cache is not None and key in cache:
        raw, noise = cache[key]
    else:
        shape = panel.bandpass if panel.bandpass is not None else 1
        raw = (1 + panel.r[panel.rows]) * shape
        # Local empirical scale for comparing residuals across a varying bandpass.
        med = np.median(raw, axis=0)
        noise = median_filter(np.median(abs(raw - med), axis=0), size=33, mode="nearest")
        noise = np.where(noise > 0, noise, 1)
        if cache is not None:
            cache[key] = raw, noise
    cols = np.arange(lo, hi)[None, :] + shifts[:, None]
    idx = cols.clip(0, raw.shape[1] - 1)
    valid = (cols == idx) & panel.usable[idx] & ~panel.peeled[panel.rows[:, None], idx]
    samples = raw[np.arange(len(shifts))[:, None], idx]
    return samples, valid, noise[lo:hi]


def _collapse(samples, valid):
    """Winsorize at Tukey's inner fences, estimated along the time axis.

    Up to a quarter of the rows can be arbitrarily bright or dim without
    forcing the estimate with them. Target and translations use the same mask.
    """
    complete = valid.all()
    if complete:
        count = len(samples)
        k = count // 4
        ranks = (k, count - 1 - k)
        low, high = np.partition(samples, ranks, axis=0)[list(ranks)]
    else:
        count = valid.sum(axis=0)
        k = count // 4
        ordered = np.sort(np.where(valid, samples, np.inf), axis=0)
        low = np.take_along_axis(ordered, k[None], axis=0)[0]
        high = np.take_along_axis(ordered, np.maximum(count - 1 - k, 0)[None], axis=0)[0]
        low = np.where(count, low, 0)
        high = np.where(count, high, 0)
    fence = 1.5 * (high - low)
    clipped = np.clip(samples, low - fence, high + fence)
    if complete:
        return clipped.mean(axis=0)
    return np.where(valid, clipped, 0).sum(axis=0) / np.maximum(1, count)


def _prefix(values):
    return np.r_[0.0, np.cumsum(values)]


def _reference_geometry(w, matched, smear=0):
    gap = max(8, w)
    inner = min(gap - 1, max(5, math.ceil(w / 2)))
    near = matched + math.ceil(smear)
    gap = max(gap, near + inner)
    span = max(33, 3 * math.ceil(8 * w / 3))
    return gap, span, near, inner


_ESTIMATE_NAMES = ("s12", "s13", "s23", "left", "right", "nearest", "clearance", "floor")


def _envelope(spectrum, valid, starts, w, matched, seed=False, smear=0):
    """Six local levels from three ring pairs and the nearest flanks at aperture left edges."""
    gap, span, near, inner = _reference_geometry(w, matched, smear)
    if seed:
        # The seed uses only S12, so its rings need no clearance for N.
        gap = max(8, w)
    sums = _prefix(np.where(valid, spectrum, 0))
    counts = _prefix(valid)

    def average(start, length):
        a = start.clip(0, spectrum.size)
        b = (start + length).clip(0, spectrum.size)
        n = counts[b] - counts[a]
        supported = (a == start) & (b == start + length) & (n > 0)
        return np.divide(sums[b] - sums[a], n, out=np.full(a.shape, np.nan), where=supported)

    # Bound each of three sub-block means about their median. Estimate the
    # clipping scale from non-overlapping groups in this aligned spectrum.
    part = span // 3
    groups = average(np.arange(0, len(spectrum) - part + 1, part), part)
    groups = groups[np.isfinite(groups)]
    # Adjacent equal-size groups remove a smooth slope from the estimated
    # noise. Their difference has twice the variance of one group.
    differences = np.diff(groups)
    scatter = (
        np.median(abs(differences - np.median(differences))) / math.sqrt(2)
        if differences.size
        else 0.0
    )

    def block(start):
        a, b, c = (average(start + j * part, part) for j in range(3))
        lower = np.minimum(a, b)
        upper = np.maximum(a, b)
        mid = np.maximum(lower, np.minimum(upper, c))
        return (
            mid
            + (
                np.clip(a - mid, -3 * scatter, 3 * scatter)
                + np.clip(b - mid, -3 * scatter, 3 * scatter)
                + np.clip(c - mid, -3 * scatter, 3 * scatter)
            )
            / 3
        )

    rings = range(2 if seed else 3)
    left = np.stack([block(starts - gap - (j + 1) * span) for j in rings])
    right = np.stack([block(starts + w + gap + j * span) for j in rings])
    dist = w / 2 + gap + (np.arange(3) + 0.5) * span
    m = dist**2 + (span**2 - 1) / 12
    pair = (left + right) / 2
    if seed:
        return ((m[1] * pair[0] - m[0] * pair[1]) / (m[1] - m[0]))[None, :]
    est = [(m[k] * pair[j] - m[j] * pair[k]) / (m[k] - m[j]) for j, k in ((0, 1), (0, 2), (1, 2))]
    weights = 1 / 3 - dist.mean() * (dist - dist.mean()) / sum((dist - dist.mean()) ** 2)
    est.extend([np.sum(weights[:, None] * side, axis=0) for side in (left, right)])
    est.append((average(starts - near - inner, inner) + average(starts + w + near, inner)) / 2)
    return np.stack(est)


def _scores(panel, grid, channels, widths, seed=False):
    """One aligned spectrum per drift; one six-reference array per width."""
    shifts = _shifts(grid, panel)
    # Grid rates are channel displacements over the complete exposure.
    # Use the physical row integration time even when some rows are missing.
    smears = np.ceil(abs(grid) / panel.r.shape[0]).astype(int)
    gap, span, _, _ = _reference_geometry(max(widths), max(widths), smears.max())
    if seed:
        gap = max(8, *widths)
    reach = gap + 3 * span + max(widths)
    lo = max(0, int(channels[0]) - reach)
    hi = min(panel.r.shape[1], int(channels[-1]) + reach + 1)
    dense = not seed and panel.r.shape[1] <= 16384
    centers = np.arange(panel.r.shape[1]) if dense else channels
    if dense:
        lo, hi = 0, panel.r.shape[1]
    cache = panel.reference_cache
    maps = cache.setdefault("window_maps", {}) if dense and cache is not None else {}
    for i, shift in enumerate(shifts):
        smear = int(smears[i])
        samples = None
        for w in widths:
            key = (tuple(shift), w, max(widths), smear)
            if key in maps:
                yield i, w, maps[key][:, channels]
                continue
            if samples is None:
                samples, valid, noise = _aligned(panel, shift, lo, hi)
                spectrum = _collapse(samples, valid)
                sums = _prefix(spectrum)
                n = _prefix(valid.all(axis=0))
            starts = centers - lo - w // 2
            left = starts.clip(0, len(spectrum))
            right = (starts + w).clip(0, len(spectrum))
            y = (sums[right] - sums[left]) / w
            est = _envelope(
                spectrum, valid.any(axis=0), starts, w, w if seed else max(widths), seed, smear
            )
            d = (y - est) / noise[centers - lo]
            d[:, n[right] - n[left] != w] = np.nan
            if dense and cache is not None:
                if len(maps) >= max(1, 16 * 1024**2 // d.nbytes):
                    maps.pop(next(iter(maps)))
                maps[key] = d
            yield i, w, d[:, channels] if dense else d


def _window(
    panel: _Panel,
    channel: float,
    n: float,
    h: int,
    drift_slack: int,
    widths: tuple[int, ...],
    limit: int,
    params: VettingParams,
    stride_floor: int = 0,
) -> _Test:
    c = int(_round(channel))
    n = int(_round(n))
    grid = np.arange(max(-limit, n - drift_slack), min(limit, n + drift_slack) + 1)
    if not grid.size:
        return _Test(reason="Predicted drift is outside the drift grid.")
    if not 0 <= c < panel.z.shape[1]:
        return _Test(reason="Predicted frequency is outside the slice.")
    grid = grid[np.argsort(abs(grid), kind="stable")]
    shifts = _shifts(grid, panel)
    left, right, _ = _footprint(shifts, h, max(widths))
    if not _clear(panel, np.array([c]), left, right)[0]:
        rows = panel.peeled[panel.rows]
        overlaps_peel = any(
            row[max(0, c + a) : c + b].any() for row, a, b in zip(rows, left, right, strict=True)
        )
        if not overlaps_peel:
            return _Test(reason="Window intersects missing pixels or the stamp edge.")
        _, cc = np.nonzero(rows)
        dist = int(np.min(abs(cc - c))) if cc.size else 0
        low, high = math.ceil(params.position_slack_channels), h - 1
        clear_half = None
        while low <= high:
            half = (low + high) // 2
            left, right, _ = _footprint(shifts, half, max(widths))
            if _clear(panel, np.array([c]), left, right)[0]:
                clear_half = half
                low = half + 1
            else:
                high = half - 1
        if clear_half is None:
            if panel.peel_history:
                nearest = min(abs(c - node.channel) for node in panel.peel_history)
                return _Test(
                    reason=f"Track could not be tested beside a neighbouring masked track {nearest:.1f} channels from the prediction."
                )
            return _Test(
                reason=f"Track could not be tested: missing pixels or neighbouring track (nearest peeled pixel {dist} channels from prediction)."
            )
        h = clear_half
    centers, needed = _tiles(panel, c, h, shifts, max(widths), params, stride_floor)
    count = centers.size
    if count < params.min_tiles:
        return _Test(
            tiles=count,
            reason=f"Only {count} reference tiles clear of masks and stamp edges; pass a slice of at least {needed} channels.",
        )
    target = np.arange(max(0, c - h), min(panel.z.shape[1], c + h + 1))
    refs = (centers[:, None] + np.arange(-h, h + 1)).ravel()
    channels, inverse = np.unique(np.r_[target, refs], return_inverse=True)
    ti, ri = inverse[: len(target)], inverse[len(target) :]
    # First maximize each single-estimate statistic on each translated tile.
    # Scale widths for integrated noise, then calibrate the entire bank maximum.
    controls = np.full((6, count), -np.inf)
    best = None
    absence = -np.inf
    for i, w, d in _scores(panel, grid, channels, widths):
        if not np.isfinite(d[:, ti]).all():
            core = math.ceil(params.position_slack_channels)
            if panel.peeled.any() and h > core:
                return _window(
                    panel, channel, n, core, drift_slack, widths, limit, params, stride_floor
                )
            return _Test(
                reason="Window reference intersects missing or peeled pixels or the stamp edge."
            )
        z = d * math.sqrt(w)
        tile = z[:, ri].reshape(6, count, -1).max(axis=2)
        controls = np.maximum(controls, tile)
        signal = z[:, ti].min(axis=0)
        j = int(signal.argmax())
        key = (signal[j], -abs(grid[i]), -target[j], -w)
        if best is None or key > best[0]:
            best = key, int(target[j]), int(grid[i]), w
        absence = max(absence, z[:, ti].max())
    if best is None:
        return _Test(reason="No positive control scatter.")
    good = np.isfinite(controls).all(axis=0)
    count = int(good.sum())
    if count < params.min_tiles:
        return _Test(
            tiles=count,
            reason=f"Only {count} complete reference tiles after masks and stamp edges.",
        )
    controls = controls[:, good]
    tiles = controls[np.argmax(_scatter(controls))]
    key, cpeak, drift, width = best
    zero = np.median(tiles)
    error = _scatter(tiles)
    if not error > 0:
        return _Test(tiles=count, reason="No scatter in window controls.")
    tiles = (tiles - zero) / error
    peak = (key[0] - zero) / error
    absence = (absence - zero) / error
    cell = _Cell(_centroid(panel, cpeak, drift, width), drift, width, peak)
    probability = _gumbel(peak, tiles)
    return _Test(
        cell,
        probability,
        float(np.mean(tiles >= peak)),
        count,
        "" if probability is not None else "Degenerate window controls.",
        centers[good] - c,
        tiles,
        absence,
        _gumbel(absence, tiles),
    )


def _matched(widths: tuple[int, ...], w: int) -> tuple[int, ...]:
    return tuple(candidate for candidate in widths if w <= 2 * candidate and candidate <= 2 * w)


@dataclass(frozen=True)
class _Search:
    times: NDArray
    search: tuple[int, int]
    df: float
    duration: float
    jerk: float
    limit: int
    params: VettingParams

    @property
    def delta(self) -> float:
        return self.df / self.duration


def _family(panels: list[_Panel | None], on: tuple[int, ...], context: _Search):
    params = context.params
    on_params = replace(params, min_tiles=params.min_on_tiles)
    cutoff = params.alpha_on / (len(on) * (len(on) - 1))
    seeds = {}
    for a in on:
        reach = math.ceil(params.max_drift_hz_s * abs(context.times[a]) / context.df)
        lo = max(0, context.search[0] - reach)
        hi = min(panels[a].z.shape[1], context.search[1] + reach)
        seed = _seed(panels[a], np.arange(-context.limit, context.limit + 1), lo, hi, params.widths)
        if seed is not None:
            seeds[a] = seed
    best = None
    pending = {}
    tested_seeds = set()
    blocked = []
    for a, seed in seeds.items():
        members = {a: seed}
        tests = {}
        error = max(params.node_drift_steps, math.ceil(1.5 * seed.width))
        widths = _matched(params.widths, seed.width)
        for k in on:
            if k == a:
                continue
            dt = context.times[k] - context.times[a]
            walk = dt / context.duration
            channel = seed.channel + seed.drift * walk
            position_half = math.ceil(
                params.position_slack_channels
                + error * abs(walk)
                + 0.5 * context.jerk * dt**2 / context.df
            )
            drift_half = error + math.ceil(context.jerk * abs(dt) / context.delta)
            test = _window(
                panels[k],
                channel,
                seed.drift,
                position_half,
                drift_half,
                widths,
                context.limit,
                on_params,
            )
            tests[k] = test
            if "neighbouring" in test.reason:
                blocked.append(f"Observation {k + 1}: {test.reason}")
            if test.p is not None and test.p <= cutoff:
                members[k] = test.cell
        if all(t.p is not None for t in tests.values()):
            tested_seeds.add(a)
        if len(members) == 1 and a not in tested_seeds:
            pending[a] = tests
        key = (len(members), seed.z, -a)
        if best is None or key > best[0]:
            best = key, a, members, tests
    return seeds, (*best, tested_seeds, blocked, pending) if best else None


@dataclass(frozen=True)
class _Model:
    coefficients: NDArray
    scale: float
    nodes: NDArray
    inverse: NDArray

    def evaluate(self, times: NDArray) -> tuple[NDArray, NDArray]:
        x = times / self.scale
        derivative = np.arange(1, self.coefficients.size) * self.coefficients[1:]
        return np.polynomial.polynomial.polyval(
            x, self.coefficients
        ), np.polynomial.polynomial.polyval(x, derivative) / self.scale

    @property
    def acceleration(self) -> float | None:
        return (
            float(2 * self.coefficients[2] / self.scale**2) if self.coefficients.size == 3 else None
        )

    def window(self, time: float, search: _Search) -> tuple[int, int]:
        basis = (time / self.scale) ** np.arange(self.coefficients.size)
        weights = basis @ self.inverse
        amp = round(float(np.abs(weights).sum()), 12)
        position = math.ceil(search.params.position_slack_channels * max(1, amp))
        drift = 2
        if self.coefficients.size == 2:
            distances = time - self.nodes
            if distances.size == 2:
                curve = abs(distances[0] * distances[1])
            else:
                curve = np.abs(weights) @ distances**2
            position += math.ceil(0.5 * search.jerk * curve / search.df)
            drift += math.ceil(search.jerk * np.abs(distances).max() / search.delta)
        return position, drift


def _fit(times: NDArray, channels: NDArray, context: _Search) -> tuple[_Model, str]:
    scale = float(np.abs(times).max())
    degree = min(2, times.size - 1)
    reason = ""
    for order in range(degree, 0, -1):
        design = (times[:, None] / scale) ** np.arange(order + 1)
        inverse = np.linalg.pinv(design)
        coefficients = inverse @ ((channels - channels[0]) * context.df)
        coefficients[0] += channels[0] * context.df
        model = _Model(coefficients, scale, times, inverse)
        if model.acceleration is None or abs(model.acceleration) <= context.jerk:
            return model, reason
        reason = "Fitted curvature exceeds the allowance; using a straight line."
    raise AssertionError("A family requires at least two distinct observation times")


_STATUS_ORDER = ("present", "marginal", "undetermined", "absent")


def _off_status(windows, single_fixed, params, combined):
    joint, fixed_sum = combined
    k = len(windows)
    n = 2 * k + 2 * (k >= 2)

    def classify(test):
        if not _finite(test.p):
            return "undetermined"
        if test.p <= params.alpha_off / n:
            return "present"
        if test.reason and test.absence_p is None:
            return "undetermined"
        absence = test.absence_p if test.absence_p is not None else test.p
        if not _finite(absence):
            return "undetermined"
        return "marginal" if absence <= params.alpha_marginal / n else "absent"

    window_states = {i: classify(test) for i, test in windows.items()}
    fixed_states = {i: classify(test) for i, test in single_fixed.items()}
    singles = {
        i: min((window_states[i], fixed_states[i]), key=_STATUS_ORDER.index) for i in windows
    }
    states = {"window": window_states.values(), "single_fixed": fixed_states.values()}
    if k >= 2:
        states.update(joint=(classify(joint),), fixed_sum=(classify(fixed_sum),))
    status = min(
        (v for values in states.values() for v in values),
        key=_STATUS_ORDER.index,
        default="undetermined",
    )
    decisions = tuple(
        name
        for name, values in states.items()
        if status in values and status in ("present", "marginal")
    )
    return status, decisions, singles, window_states


def _scatter(values):
    """Normal-equivalent MAD for the control statistic in the fitted tail model."""
    return _MAD * np.median(abs(values - np.median(values, axis=-1, keepdims=True)), axis=-1)


def _combine(tests, params, fixed=False):
    values = [t for t in tests if t.reference is not None]
    minimum = 1 if fixed and len(tests) == 1 else 2
    if len(values) < minimum:
        return _Test(reason="Insufficient measured observations.")
    offsets = values[0].offsets
    for t in values[1:]:
        offsets = np.intersect1d(offsets, t.offsets)
    if len(offsets) < params.min_tiles:
        return _Test(reason=f"Only {len(offsets)} shared reference positions.")
    ref = np.zeros(len(offsets))
    absence_ref = np.zeros(len(offsets))
    for t in values:
        order = np.argsort(t.offsets)
        indices = order[np.searchsorted(t.offsets[order], offsets)]
        ref += t.reference[indices]
        absence_ref += (t.absence_reference if t.absence_reference is not None else t.reference)[
            indices
        ]
    stat = sum(t.cell.z for t in values)

    def tail(value, ref):
        if len(ref) < params.min_tiles or not np.isfinite(value):
            return None
        if fixed:
            sd = _scatter(ref)
            return (
                float(
                    stdtr(
                        len(ref) - 1, (np.median(ref) - value) / (sd * math.sqrt(1 + 1 / len(ref)))
                    )
                )
                if sd > 0
                else None
            )
        return _gumbel(value, ref)

    prob = tail(stat, ref)
    absence = sum(t.absence_stat if t.absence_stat is not None else t.cell.z for t in values)
    absence_prob = tail(absence, absence_ref[np.isfinite(absence_ref)])
    return _Test(
        p=prob,
        absence_p=absence_prob,
        chance=float(np.mean(ref >= stat)),
        tiles=len(ref),
        reason=""
        if prob is not None and absence_prob is not None
        else "Insufficient or degenerate shared reference distribution.",
    )


@dataclass
class _Power:
    power: float | None = None
    error: float | None = None
    background: float | None = None
    fraction: float = 0
    test: _Test = _Test()
    reason: str = ""
    limit_power: float | None = None
    limit_error: float | None = None
    spread: float | None = None
    thermal: float | None = None
    control_error: float | None = None
    surroundings_to_thermal: float | None = None
    presence_estimate: str | None = None
    absence_estimate: str | None = None


def _thermal_error(panel, starts, pattern, w, shape):
    """Thermal standard error in aperture-power units, from fixed-frequency time series."""
    radius = max(16, w)
    lo = max(0, starts.min() - radius)
    hi = min(panel.r.shape[1], starts.max() + w + radius)
    cols = np.flatnonzero(panel.usable[lo:hi]) + lo
    if not cols.size:
        return None
    # Uniformly sample the local footprint, including the two flanks.
    cols = cols[np.linspace(0, cols.size - 1, min(96, cols.size), dtype=int)]
    masks, multiplicities = np.unique(pattern.T, axis=0, return_counts=True)
    variance = 0.0
    rng = np.random.default_rng(0)
    for mask, multiplicity in zip(masks, multiplicities, strict=True):
        n = int(mask.sum())
        if n == 0:
            continue
        rows = panel.rows[mask]
        clear = cols[~panel.peeled[np.ix_(rows, cols)].any(axis=0)]
        if n < 2 or clear.size < 3:
            return None
        pixels = panel.r[np.ix_(rows, clear)]
        if panel.bandpass is not None:
            pixels = (1 + pixels) * panel.bandpass[clear] / shape
        # Each bootstrap column stays at one physical frequency. Its static
        # level cancels in the variance, even across a discontinuity.
        indices = rng.integers(n, size=(n, 64, len(clear)))
        draws = pixels[indices, np.arange(len(clear))]
        estimates = _collapse(draws, np.ones(draws.shape, dtype=bool))
        var = estimates.var(axis=0, ddof=1) * n / (n - 1)
        groups = np.array_split(var, min(9, len(var)))
        local = np.median([group.mean() for group in groups])
        weight = w * n / pattern.sum()
        variance += multiplicity * weight**2 * local
    # An overflowed variance is no measurement: nothing may be divided by it.
    return math.sqrt(variance) if 0 < variance < math.inf else None


def _surroundings_to_thermal(panel, spectrum, valid, start, origin, w, geometry, pattern, thermal):
    """Largest channel-scale IQR across ring pairs, in collapsed-channel thermal errors."""
    if not _finite(thermal) or thermal <= 0:
        return None
    gap, span, near, inner = geometry
    # Center each flank separately. Pool the short nearest flanks with the inner
    # ring so one isolated line in five nearest channels cannot dominate the gate.
    by_ring = []
    errors = {}
    for j in range(3):
        blocks = [(gap + j * span, span)]
        if j == 0:
            blocks.append((near, inner))
        residuals = []
        for offset, length in blocks:
            for first in (origin - offset - length, origin + w + offset):
                cols = np.arange(first, first + length)
                cols = cols[valid[:, cols].any(axis=0)]
                if not len(cols):
                    return None
                levels = spectrum[cols] - np.median(spectrum[cols])
                if pattern.all() and valid[:, cols].all():
                    residuals.extend(levels * math.sqrt(w) / thermal)
                    continue
                masks, inverse = np.unique(valid[:, cols].T, axis=0, return_inverse=True)
                for i, mask in enumerate(masks):
                    key = mask.tobytes()
                    if key not in errors:
                        if (pattern == mask[:, None]).all():
                            errors[key] = thermal / math.sqrt(w)
                        else:
                            errors[key] = _thermal_error(panel, start, mask[:, None], 1, 1.0)
                    if errors[key] is None:
                        return None
                    residuals.extend(levels[inverse == i] / errors[key])
        # Require four channel values for the two empirical quartiles.
        if len(residuals) < 4:
            return None
        q25, q75 = np.percentile(residuals, (25, 75))
        by_ring.append((q75 - q25) / 1.3489795)
    # A ring that is not a number must not hide behind the others (`max` would skip it).
    worst = float(np.max(by_ring))
    return worst if math.isfinite(worst) else None


def _absence_levels(spectrum, valid, starts, w, geometry):
    """Clearance mean and raw pooled floor at the target and its translations."""
    gap, span, near, inner = geometry

    def channels(offsets):
        indices = starts[:, None] + np.r_[-offsets[::-1], w - 1 + offsets]
        return np.where(valid[indices], spectrum[indices], np.nan)

    clearance = channels(np.arange(1, near + 1))
    count = np.isfinite(clearance).sum(axis=1)
    level = np.divide(
        np.nansum(clearance, axis=1), count, out=np.full(len(count), np.nan), where=count > 0
    )
    blocks = channels(np.r_[near + 1 : near + inner + 1, gap + 1 : gap + span + 1])
    # Rows have some support in these blocks whenever the six-estimate envelope exists.
    quantile = np.quantile if np.isfinite(blocks).all() else np.nanquantile
    return np.stack((level, quantile(blocks, 0.2, axis=1)))


def _aperture(panel, c, n, w, params, matched_width, position_error, curvature=0.0):
    phase = _fractions(panel.r.shape[0])[panel.rows]
    start = _round(c + phase * (n + 0.5 * curvature * phase) - (w - 1) / 2)
    origin = int(_round(c - (w - 1) / 2))
    size = panel.r.shape[1]
    samples, valid, noise = _aligned(panel, start - origin, 0, size)
    spectrum = _collapse(samples, valid)
    cols = origin + np.arange(w)
    if cols.min() < 0 or cols.max() >= size:
        return _Power(reason="Model aperture intersects the stamp edge.")
    pattern = valid[:, cols]
    fraction = pattern.sum() / (panel.r.shape[0] * w)
    if fraction < 0.75:
        return _Power(fraction=fraction, reason="Less than 75% usable model aperture.")
    smear = (abs(n) + 0.5 * abs(curvature)) / panel.r.shape[0]
    geometry = _reference_geometry(w, matched_width, smear)
    gap, span, _, _ = geometry
    reach = gap + 3 * span
    offsets = w * np.arange(-size // w, size // w + 1)
    offsets = offsets[
        (abs(offsets) > max(params.exclusion_channels + w, reach + w))
        & (origin + offsets >= 0)
        & (origin + w + offsets <= size)
    ]
    offsets = offsets[np.argsort(abs(offsets), kind="stable")]
    shifts = np.r_[0, offsets]
    starts = origin + shifts
    est = _envelope(spectrum, valid.any(axis=0), starts, w, matched_width, smear=smear)
    good = np.isfinite(est).all(axis=0)
    if not good[0]:
        return _Power(
            fraction=fraction, reason="Model reference intersects missing pixels or the stamp edge."
        )
    # The same surviving aperture pixels and temporal trim at every translation.
    accepted = []
    for j in range(0, len(starts), params.max_tiles):
        pos = starts[j : j + params.max_tiles, None] + np.arange(w)
        ok = (valid[:, pos] | ~pattern[:, None, :]).all(axis=(0, 2))
        accepted.extend(j + np.flatnonzero(ok & good[j : j + params.max_tiles]))
        if len(accepted) > params.max_tiles:
            break
    selected = np.asarray(accepted[: params.max_tiles + 1], dtype=int)
    if len(selected) - 1 < params.min_tiles:
        return _Power(
            fraction=fraction, reason=f"Only {len(selected) - 1} complete model-aperture controls."
        )
    pos = starts[selected, None] + np.arange(w)
    weights = pattern.sum(axis=0) / pattern.sum() * w
    y = (
        _collapse(samples[:, pos], np.broadcast_to(pattern[:, None, :], samples[:, pos].shape))
        @ weights
    )
    # Work in restored gain units for the envelope, then in target flattened
    # units for the record. Scale translated powers to the target noise.
    shape = panel.bandpass[int(_round(c))] if panel.bandpass is not None else 1.0
    unit = noise[pos].mean(axis=1)
    extra = _absence_levels(spectrum, valid.any(axis=0), starts[selected], w, geometry)
    levels = np.vstack((est[:, selected], extra))
    residual = (y - w * levels) / shape * (unit[0] / unit)
    # Each residual has its own control zero. For F this is precisely the
    # upward correction to the raw percentile, expressed in target power units.
    controls = residual[:, 1:]
    if np.isfinite(controls).all():
        centered = residual - np.median(controls, axis=1, keepdims=True)
        scales = _MAD * np.median(abs(centered[:, 1:]), axis=1)
    else:
        centered = np.full_like(residual, np.nan)
        scales = np.full(len(residual), np.nan)
        for i, row in enumerate(residual):
            values = row[1:][np.isfinite(row[1:])]
            if len(values) >= params.min_tiles:
                zero = np.median(values)
                centered[i] = row - zero
                scales[i] = _MAD * np.median(abs(values - zero))
    valid_scales = np.isfinite(scales)
    if not (valid_scales[:6] & (scales[:6] > 0)).any():
        return _Power(fraction=fraction, reason="No scatter in model-aperture controls.")
    target = centered[:, 0]
    usable_estimates = np.isfinite(target) & valid_scales
    if not usable_estimates[:6].all():
        return _Power(
            fraction=fraction, reason="Incomplete presence estimates at target or controls."
        )
    widest = int(np.argmax(scales[:6]))
    ref = centered[widest, 1:]
    error = scales[widest]
    point = target[0]
    high = target[:6].min()
    complete = usable_estimates.all()
    widest_absence = int(np.argmax(scales)) if complete else widest
    absence_ref = centered[widest_absence, 1:] if complete else np.full_like(ref, np.nan)
    low = target.max() if complete else None
    test = _Test(
        _Cell(c, 0, w, high),
        offsets=shifts[selected[1:]],
        reference=ref,
        absence_stat=low,
        absence_reference=absence_ref,
    )
    shift = max(1, math.ceil(position_error))
    moved = [spectrum[(cols + sign * shift).clip(0, size - 1)] @ weights for sign in (-1, 1)]
    capture = max(abs(v - y[0]) for v in moved) * position_error / (shift * shape)
    thermal = _thermal_error(panel, start, pattern, w, shape)
    clutter = _surroundings_to_thermal(
        panel,
        spectrum,
        valid,
        start,
        origin,
        w,
        geometry,
        pattern,
        thermal * shape if thermal is not None else None,
    )
    return _Power(
        point,
        math.hypot(error, capture),
        y[0] / shape - w - point,
        fraction,
        test,
        limit_power=low,
        presence_estimate=_ESTIMATE_NAMES[np.argmin(target[:6])],
        absence_estimate=_ESTIMATE_NAMES[np.argmax(target)] if complete else None,
        limit_error=math.hypot(scales[widest_absence], capture) if complete else None,
        spread=np.ptp(target[:6]) / error,
        reason="" if complete else "Missing clearance or floor at target or controls.",
        thermal=thermal,
        surroundings_to_thermal=clutter,
        control_error=scales[widest_absence] if complete else None,
    )


def _has_measured_power(record: ObservationVetting) -> bool:
    return _finite(record.power) and _finite(record.power_error) and record.power_error > 0


def _on_mean(records: list[ObservationVetting], members) -> tuple[list[int], float | None]:
    """ON members with a measured power, and their mean power if finite and positive."""
    measured = [k for k in members if _has_measured_power(records[k])]
    mean = float(np.mean([records[k].power for k in measured])) if measured else 0
    return measured, mean if math.isfinite(mean) and mean > 0 else None


def _contrast(
    records: list[ObservationVetting], members: dict[int, _Cell], off: tuple[int, ...], powers=None
):
    members, mean = _on_mean(records, members)
    if mean is None:
        for k in off:
            records[k] = replace(
                records[k], reasons=(*records[k].reasons, "No positive measured mean ON power.")
            )
        return records
    try:
        error = math.sqrt(sum(records[k].power_error ** 2 for k in members)) / len(members)
    except OverflowError:  # No error of the mean: every limit below is unavailable.
        error = math.inf
    for k in off:
        r = records[k]
        if not _finite(r.power):
            continue
        ratio = r.power / mean
        if not _finite(ratio):
            continue
        ratio_error = (
            math.hypot(r.power_error, ratio * error) / mean if _finite(r.power_error) else None
        )
        power = powers[k] if powers else None
        thermal = power.thermal if power else None
        limit_power = power.limit_power if power else r.power
        limit_error = (
            power.limit_error if power and power.limit_error is not None else r.power_error
        )
        upper = None
        if _finite(limit_power) and _finite(limit_error):
            limit_ratio = limit_power / mean
            if _finite(limit_ratio):
                upper = (
                    max(0, limit_ratio)
                    + 1.645 * math.hypot(limit_error, limit_ratio * error) / mean
                )
        units = (
            upper * mean / thermal if _finite(upper) and _finite(thermal) and thermal > 0 else None
        )
        records[k] = replace(
            r,
            power_ratio=ratio,
            power_ratio_error=ratio_error if _finite(ratio_error) else None,
            upper_limit=upper if _finite(upper) else None,
            upper_limit_thermal=units if _finite(units) else None,
        )
    return records


def _measure(panels, roles, errors, seed_index, members, on_tests, off, context, channel0):
    params = context.params
    indices = list(members)
    model, fallback = _fit(
        context.times[indices], np.array([members[k].channel for k in indices]), context
    )
    frequency, drift = model.evaluate(context.times)
    width = sorted(node.width for node in members.values())[len(members) // 2]
    off_widths = _matched(params.widths, width)
    windows = {k: model.window(context.times[k], context) for k in off}
    stride = max(
        (2 * h + max(off_widths) + drift_slack + 1 for h, drift_slack in windows.values()),
        default=1,
    )
    tests = {
        k: _window(
            panels[k],
            frequency[k] / context.df,
            drift[k] / context.delta,
            *windows[k],
            off_widths,
            context.limit,
            params,
            stride,
        )
        for k in off
        if panels[k] is not None
    }
    for k in off:
        tests.setdefault(k, _Test(reason=errors.get(k, "")))
    aperture = max(node.width for node in members.values())
    node_errors = np.array([members[k].width / max(1, members[k].z) for k in indices])
    powers = {}
    for k, panel in enumerate(panels):
        if panel is not None:
            weights = (context.times[k] / model.scale) ** np.arange(
                len(model.coefficients)
            ) @ model.inverse
            uncertainty = np.linalg.norm(weights * node_errors)
            powers[k] = _aperture(
                panel,
                frequency[k] / context.df,
                drift[k] / context.delta,
                aperture,
                params,
                max(off_widths),
                uncertainty,
                (model.acceleration or 0.0) * context.duration**2 / context.df,
            )
    samples = {k: powers[k].test if k in powers else _Test() for k in off}
    single_fixed = {k: _combine([sample], params, True) for k, sample in samples.items()}
    joint_test = _combine(tests.values(), params) if len(off) >= 2 else _Test()
    fixed = _combine(samples.values(), params, True) if len(off) >= 2 else _Test()
    off_status, decisions, states, window_states = _off_status(
        tests, single_fixed, params, (joint_test, fixed)
    )
    tier = (
        "off_counterpart"
        if off_status == "present"
        else "on_only"
        if off_status == "absent" and len(members) == roles.count("ON")
        else "on_only_incomplete"
    )
    records = []
    measured = dict(members)
    reasons = [fallback] if fallback else []
    for name, t in (("joint window", joint_test), ("fixed-track", fixed)):
        if t.reason:
            reasons.append(f"OFF observations {tuple(k + 1 for k in off)} {name}: {t.reason}")
    for k, role in enumerate(roles):
        if panels[k] is None:
            reasons.append(f"{errors[k]} Window and model aperture unavailable.")
            records.append(ObservationVetting(role, "unusable", reasons=(errors[k],)))
            continue
        test = tests.get(k, on_tests.get(k, _Test()))
        if role == "ON":
            status = (
                "seed"
                if k == seed_index
                else "confirmed"
                if k in members
                else "undetermined"
                if test.p is None
                else "not_confirmed"
            )
        else:
            status = states[k]
            if window_states[k] == "present":
                measured[k] = test.cell
            elif status == "present":
                measured[k] = _Cell(
                    frequency[k] / context.df, int(_round(drift[k] / context.delta)), aperture, 0
                )
        node = test.cell if role == "OFF" else measured.get(k)
        power = powers[k]
        single = single_fixed.get(k, _Test())
        notes = tuple(
            v for v in (*panels[k].reasons, test.reason, power.reason, single.reason) if v
        )
        for label, reason in (
            ("window", test.reason),
            ("model aperture", power.reason),
            ("single fixed-track", single.reason),
        ):
            if reason:
                reasons.append(f"Observation {k + 1} {role} {label}: {reason}")
        records.append(
            ObservationVetting(
                role,
                status,
                node.z if status == "seed" else test.cell.z if test.cell else None,
                test.p,
                test.chance,
                test.tiles,
                channel0 + node.channel * context.df if node else None,
                node.channel * context.df - frequency[k] if node else None,
                node.drift * context.delta if node else None,
                node.width if node else None,
                node.width * context.df if node else None,
                power.power,
                power.error,
                reference_spread_sigma=power.spread,
                control_to_thermal=power.control_error / power.thermal
                if role == "OFF"
                and _finite(power.control_error)
                and _finite(power.thermal)
                and power.thermal > 0
                else None,
                presence_estimate=power.presence_estimate if role == "OFF" else None,
                absence_estimate=power.absence_estimate if role == "OFF" else None,
                surroundings_to_thermal=power.surroundings_to_thermal if role == "OFF" else None,
                background_power=power.background,
                aperture_fraction=power.fraction,
                model_frequency_hz=channel0 + frequency[k],
                model_drift_hz_s=drift[k],
                drift_offset_hz_s=node.drift * context.delta - drift[k] if node else None,
                window_status=window_states.get(k),
                fixed_track_p_value=single.p,
                fixed_track_tiles=single.tiles,
                fixed_track_chance_fraction=single.chance,
                reasons=notes,
            )
        )
    records = _contrast(records, members, off, powers)
    measured_on, on_mean = _on_mean(records, members)
    mean_members = tuple(sorted(measured_on))
    if tier != "off_counterpart":
        if not any(_finite(records[k].power_ratio) for k in off):
            reasons.append(
                "No measured positive mean ON power."
                if on_mean is None
                else "No OFF power ratio measured."
            )
            tier = "on_only_incomplete"
        for k in off:
            limit = records[k].upper_limit
            if not _finite(limit) or limit >= 1:
                tier = "on_only_incomplete"
                reasons.append(
                    f"Observation {k + 1} OFF upper limit {_shown(limit)} "
                    "does not exclude the mean ON power."
                )
            units = records[k].upper_limit_thermal
            if not _finite(units) or units > params.limit_gate:
                tier = "on_only_incomplete"
                reasons.append(
                    f"Observation {k + 1} OFF upper limit in thermal errors {_shown(units)}, "
                    f"control/thermal error {_shown(records[k].control_to_thermal)} "
                    f"(gate {params.limit_gate:g})."
                )
            clutter = records[k].surroundings_to_thermal
            if not _finite(clutter) or clutter > params.clutter_gate:
                tier = "on_only_incomplete"
                reasons.append(
                    f"Observation {k + 1} OFF surroundings_to_thermal {_shown(clutter)} "
                    f"(gate {params.clutter_gate:g})."
                )
        # Last, so that a family the gates have already demoted keeps its record as it was:
        # a family that would be ON-only needs a measured power in every ON member.
        unmeasured = [k for k in sorted(members) if k not in mean_members]
        if tier == "on_only" and unmeasured:
            tier = "on_only_incomplete"
            reasons.extend(
                f"Observation {k + 1} ON power or positive power error unavailable."
                for k in unmeasured
            )
    f, d = model.evaluate(np.array([0.0]))
    in_search = context.search[0] <= f[0] / context.df < context.search[1]
    track = TrackVetting(
        tier,
        tuple(reasons),
        bool(in_search),
        float(channel0 + f[0]),
        float(d[0]),
        model.acceleration,
        seed_index,
        off_status,
        joint_test.p,
        max((records[k].power_ratio for k in off if _finite(records[k].power_ratio)), default=None),
        max((records[k].upper_limit for k in off if _finite(records[k].upper_limit)), default=None),
        tuple(records),
        fixed.p,
        decisions,
        mean_members,
        joint_test.tiles,
        fixed.tiles,
        joint_test.chance,
        fixed.chance,
    )
    return track, measured


def _peel(panel: _Panel, cell: _Cell) -> None:
    center = cell.channel + cell.drift * _fractions(panel.z.shape[0])
    reach = cell.width / 2 + max(2, cell.width)
    channels = np.arange(panel.z.shape[1])
    inside = np.abs(channels - center[:, None]) <= reach
    if panel.reference_cache is not None:
        panel.reference_cache.clear()
    panel.peel_history.append(cell)
    panel.peeled |= inside
    panel.z[inside] = 0


def vet_event(
    cadence: NDArray[np.float32] | NDArray[np.float64],
    geometry: StampGeometry,
    channel0_frequency_hz: float,
    search: tuple[int, int],
    params: VettingParams = _DEFAULT,
    *,
    candidate: Candidate | None = None,
    on_observations: Sequence[int] = (0, 2, 4),
    masked_channels: NDArray[np.bool_] | None = None,
) -> EventVetting:
    """Find narrowband track families in a native-resolution cadence."""
    shape = (geometry.n_obs, geometry.n_rows, geometry.n_chan)
    if cadence.shape != shape or cadence.dtype.type not in (np.float32, np.float64):
        raise ValueError(f"Provide a float32 or float64 cadence of shape {shape}")
    on = tuple(sorted(on_observations))
    if len(set(on)) < 2:
        raise ValueError("Provide at least two distinct ON observations")
    if len(set(on)) != len(on) or any(
        not isinstance(k, (int, np.integer)) or not 0 <= k < geometry.n_obs for k in on
    ):
        raise ValueError("Provide unique ON observation indices within the cadence")
    if (
        len(search) != 2
        or not all(isinstance(k, (int, np.integer)) for k in search)
        or not 0 <= search[0] < search[1] <= geometry.n_chan
    ):
        raise ValueError("Provide a nonempty half-open search range within the slice")
    masked = (
        np.zeros(geometry.n_chan, dtype=bool)
        if masked_channels is None
        else np.asarray(masked_channels)
    )
    if masked.shape != (geometry.n_chan,) or masked.dtype != np.bool_:
        raise ValueError(f"Provide a boolean masked_channels array of shape ({geometry.n_chan},)")
    df = abs(geometry.df_hz)
    if geometry.df_hz < 0:
        cadence = cadence[..., ::-1]
        masked = masked[::-1]
        search = (geometry.n_chan - search[1], geometry.n_chan - search[0])
        channel0_frequency_hz -= (geometry.n_chan - 1) * df
    sky = channel0_frequency_hz + (sum(search) - 1) / 2 * df
    if not math.isfinite(sky) or sky <= 0:
        raise ValueError("Provide a channel-zero frequency giving a finite positive sky frequency")
    duration = geometry.n_rows * geometry.dt_s
    midpoints = np.asarray(geometry.obs_start_s) + duration / 2
    jerk = params.curvature_factor * _EARTH_ROTATION * sky
    roles = tuple("ON" if k in on else "OFF" for k in range(geometry.n_obs))
    panels = []
    errors = {}
    notes = []
    for k, raw in enumerate(cadence):
        try:
            panel = _flatten(np.ascontiguousarray(raw), masked, params)
        except ValueError as error:
            panel = None
            errors[k] = f"Observation {k + 1} ({roles[k]}) unusable: {error}"
        panels.append(panel)
        if panel is None:
            notes.append(errors[k])
        else:
            notes.extend(f"Observation {k + 1} ({roles[k]}): {reason}" for reason in panel.reasons)
    usable_on = tuple(k for k in on if panels[k] is not None)
    ref = float(midpoints[list(on)].mean())
    if candidate is not None:
        candidate = replace(
            candidate,
            epoch_s=ref if candidate.epoch_s is None else candidate.epoch_s,
            drift_tolerance_hz_s=2 * df / duration
            if candidate.drift_tolerance_hz_s is None
            else candidate.drift_tolerance_hz_s,
        )
    if len(usable_on) < 2:
        return EventVetting(
            ref,
            params,
            "unmeasurable",
            (*notes, "Fewer than two usable ON observations."),
            candidate=candidate,
        )
    max_time = abs(midpoints - ref).max()
    with np.errstate(over="ignore", invalid="ignore"):
        reach = params.max_drift_hz_s * (max_time + duration / 2) / df
        curve = params.position_slack_channels + 0.5 * jerk * max_time**2 / df
    if not (math.isfinite(reach) and math.isfinite(curve)):
        raise ValueError(
            "Provide a drift range, curvature factor and cadence whose slice reach is finite"
        )
    required = (
        search[1] - search[0] + 2 * (math.ceil(reach) + math.ceil(curve) + max(params.widths))
    )
    if geometry.n_chan < required:
        raise ValueError(
            f"Provide at least {required} channels for this search, drift range and cadence"
        )
    context = _Search(
        midpoints - ref,
        search,
        df,
        duration,
        jerk,
        math.floor(params.max_drift_hz_s * duration / df),
        params,
    )
    off = tuple(k for k in range(geometry.n_obs) if k not in on)
    tracks = []
    pending_tracks = []
    strongest = ()
    stopped = "max_passes"
    for pass_number in range(1, params.max_passes + 1):
        seeds, winner = _family(panels, usable_on, context)
        if pass_number == 1:
            strongest = tuple(
                SeedExcess(
                    k,
                    channel0_frequency_hz + seed.channel * df,
                    seed.drift * context.delta,
                    seed.width,
                    seed.width * df,
                    seed.z,
                )
                for k, seed in seeds.items()
            )
        if winner is not None:
            for k, tests in winner[6].items():
                seed = seeds[k]
                rate = seed.drift * context.delta
                channel = seed.channel - rate * context.times[k] / df
                freq = channel0_frequency_hz + channel * df
                if candidate:
                    if (
                        abs(freq + rate * (candidate.epoch_s - ref) - candidate.frequency_hz)
                        > candidate.frequency_tolerance_hz
                    ):
                        continue
                    if (
                        candidate.drift_hz_s is not None
                        and abs(rate - candidate.drift_hz_s) > candidate.drift_tolerance_hz_s
                    ):
                        continue
                elif (tracks or winner[0][0] >= 2) and seed.scan_p > 0.05 / len(usable_on):
                    continue
                why = tuple(
                    f"Observation {i + 1} ON confirmation: {t.reason}"
                    for i, t in tests.items()
                    if t.p is None
                )
                obs = tuple(
                    ObservationVetting(
                        role,
                        "unusable"
                        if panels[i] is None
                        else "seed"
                        if i == k
                        else "not_confirmed"
                        if i in tests and tests[i].p is not None
                        else "undetermined",
                        statistic=seed.z if i == k else None,
                        frequency_hz=channel0_frequency_hz + seed.channel * df if i == k else None,
                        drift_hz_s=rate if i == k else None,
                        width_channels=seed.width if i == k else None,
                        width_hz=seed.width * df if i == k else None,
                        p_value=tests[i].p if i in tests else None,
                        n_tiles=tests[i].tiles if i in tests else 0,
                        reasons=(errors[i],)
                        if panels[i] is None
                        else (tests[i].reason,)
                        if i in tests and tests[i].reason
                        else (),
                    )
                    for i, role in enumerate(roles)
                )
                pending_tracks.append(
                    TrackVetting(
                        tier="on_only_incomplete",
                        reasons=why,
                        in_search=bool(search[0] <= channel < search[1]),
                        frequency_hz=freq,
                        drift_hz_s=rate,
                        drift_change_hz_s2=None,
                        seed_observation=k,
                        off_status="undetermined",
                        off_joint_p_value=None,
                        max_off_power_ratio=None,
                        max_off_upper_limit=None,
                        observations=obs,
                        fixed_track_p_value=None,
                        decision_tests=(),
                        mean_on_observations=(),
                        joint_tiles=0,
                        fixed_track_tiles=0,
                        joint_chance_fraction=None,
                        fixed_track_chance_fraction=None,
                    )
                )
        if winner is None or winner[0][0] < 2:
            if winner is None:
                stopped = "no_seeds"
                break
            notes.extend(winner[5])
            notes.extend(test.reason for test in winner[3].values() if test.reason)
            if context.limit:
                notes.append(
                    f"No ON family confirmed on the drift grid through ±{context.limit * context.delta:g} Hz/s."
                )
            retry = [k for k in winner[4] if seeds[k].scan_p <= 0.05 / len(usable_on)]
            if not retry:
                stopped = "no_outstanding_tested_seed"
                break
            for k in retry:
                _peel(panels[k], seeds[k])
            continue
        _, seed_index, members, tests, _, _, _ = winner
        track, measured = _measure(
            panels, roles, errors, seed_index, members, tests, off, context, channel0_frequency_hz
        )
        tracks.append(track)
        if sum(t.in_search for t in tracks) >= params.max_tracks:
            stopped = "max_tracks"
            break
        for k, cell in measured.items():
            _peel(panels[k], cell)
    for provisional in sorted(
        pending_tracks, key=lambda t: -t.observations[t.seed_observation].statistic
    ):
        k = provisional.seed_observation
        seed = provisional.observations[k]
        # A rejected projection from this seed can still have been confirmed
        # from another ON. Compare the measured nodes at the seed's own epoch.
        represented = False
        for track in tracks:
            node = track.observations[k]
            if node.status in ("confirmed", "seed") and (
                abs(node.frequency_hz - seed.frequency_hz)
                <= df
                * max(
                    params.position_slack_channels,
                    min(node.width_channels, seed.width_channels) / 2,
                )
                and abs(node.drift_hz_s - seed.drift_hz_s)
                <= context.delta
                * max(params.node_drift_steps, math.ceil(1.5 * seed.width_channels))
            ):
                represented = True
                break
            if (
                abs(provisional.frequency_hz - track.frequency_hz)
                <= params.position_slack_channels * df
                and abs(provisional.drift_hz_s - track.drift_hz_s)
                <= params.node_drift_steps * context.delta
            ):
                represented = True
                break
        if not represented:
            tracks.append(provisional)
            notes.extend(provisional.reasons)
    tiers = ("on_only", "off_counterpart", "on_only_incomplete", "no_track")
    tier = min(
        (track.tier for track in tracks if track.in_search), key=tiers.index, default="no_track"
    )
    match = None
    if candidate is not None:
        dt = candidate.epoch_s - ref

        def distance(track):
            return abs(
                track.frequency_hz
                + dt * (track.drift_hz_s + 0.5 * (track.drift_change_hz_s2 or 0) * dt)
                - candidate.frequency_hz
            )

        eligible = [
            i
            for i, t in enumerate(tracks)
            if t.in_search
            and distance(t) <= candidate.frequency_tolerance_hz
            and (
                candidate.drift_hz_s is None
                or abs(t.drift_hz_s + (t.drift_change_hz_s2 or 0) * dt - candidate.drift_hz_s)
                <= candidate.drift_tolerance_hz_s
            )
        ]
        match = min(
            eligible,
            key=lambda i: (tracks[i] in pending_tracks, distance(tracks[i])),
            default=None,
        )
        tier = tracks[match].tier if match is not None else "no_track"
        if match is None:
            notes.append("No in-search family matches the supplied candidate.")
    return EventVetting(
        ref,
        params,
        tier,
        tuple(dict.fromkeys(notes)),
        tuple(tracks),
        strongest,
        pass_number,
        stopped,
        candidate=candidate,
        matched_track=match,
    )
