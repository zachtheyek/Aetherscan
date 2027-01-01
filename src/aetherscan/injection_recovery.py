"""Measure narrowband injection recovery with production inference proposals."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import multiprocessing
import os
import signal
import tempfile
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from itertools import pairwise, product
from typing import TYPE_CHECKING, Any

import numpy as np

from aetherscan import location_probe as probe
from aetherscan import tile_grid
from aetherscan.receiver_bands import (
    RECEIVER_BANDS,
    band_label,
    extent_skipped,
    skipped_index_intervals,
)
from aetherscan.signal_model import (
    _FWHM_PER_SIGMA,
    _TAIL_SIGMA,
    InjectionSpec,
    SignalParams,
    SignalPlacementError,
    StampGeometry,
    draw_signal,
    line_power_for_snr,
    matched_snr_per_obs,
    render_signal,
    track_channels,
)

if TYPE_CHECKING:
    from pathlib import Path

    from aetherscan.config import Config
    from aetherscan.inference import StampScores

    HitTask = tuple[str, int, "Overlay | None", bool]
    HitResult = tuple[list[tuple], np.ndarray | None]
    HitExecutor = Callable[[list[HitTask]], Iterator[HitResult]]
    HitBlocks = dict[tuple[str, int], list[tuple]]
    StampScorer = Callable[
        [np.ndarray, list[int], Config, list[str]], tuple[StampScores, np.ndarray]
    ]

logger = logging.getLogger(__name__)

VERSION = 4
ON = (0, 2, 4)


class InvalidCadenceError(ValueError):
    """A cadence cannot support physical signal rendering."""


class ObservationReadError(OSError):
    """A path-qualified input error that can cross a multiprocessing boundary."""

    def __init__(self, path: str, detail: str) -> None:
        super().__init__(path, detail)
        self.path = path
        self.detail = detail

    def __str__(self) -> str:
        return f"{self.path}: {self.detail}"


class CheckedReader:
    """Attach the observation path even when an underlying reader omits it."""

    def __init__(self, reader: probe.LocationReader) -> None:
        self.reader = reader

    def read_coarse_channel(
        self, path: str, time_bins: int, coarse_channel: int, coarse_width: int
    ) -> np.ndarray:
        try:
            data = self.reader.read_coarse_channel(path, time_bins, coarse_channel, coarse_width)
        except (OSError, KeyError) as exc:
            raise ObservationReadError(path, str(exc)) from exc
        if data.shape != (time_bins, coarse_width):
            raise ObservationReadError(path, f"short coarse-channel read with shape {data.shape}")
        return data

    def read_span(
        self, paths: list[str], time_bins: int, start: int, end: int
    ) -> Iterator[np.ndarray]:
        spans = iter(self.reader.read_span(paths, time_bins, start, end))
        for path in paths:
            try:
                data = next(spans)
            except (OSError, KeyError, StopIteration) as exc:
                raise ObservationReadError(path, str(exc)) from exc
            if data.shape != (time_bins, end - start):
                raise ObservationReadError(path, f"short span read with shape {data.shape}")
            yield data


@dataclass(frozen=True)
class Overlay:
    start: int
    power: np.ndarray  # (observation, time, frequency), float64


def _add_power(raw: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Require every delta to be >= 0, then round or saturate to the native dtype."""
    if not np.all(delta >= 0):
        raise ValueError("Injected power must be non-negative")
    if not np.issubdtype(raw.dtype, np.integer):
        return (raw + delta).astype(raw.dtype)
    # Use exact integer addition even for 64-bit input. In unsigned coordinates
    # the remaining room up to saturation is representable for signed input too.
    limits = np.iinfo(raw.dtype)
    unsigned = np.dtype(f"u{raw.dtype.itemsize}")
    base = raw.astype(unsigned)
    if limits.min < 0:
        base ^= unsigned.type(-limits.min)
    downs = np.floor(delta)
    room = np.bitwise_not(base)
    # Keep out-of-range floats out of the integer conversion altogether.
    in_range = downs < float(1 << limits.bits)
    increments = np.zeros(raw.shape, dtype=unsigned)
    increments[in_range] = downs[in_range].astype(unsigned)
    # HDF5 truncates towards zero. A positive fractional part on a still
    # negative sum contributes one more integer unit.
    if limits.min < 0:
        zero = unsigned.type(-limits.min)
        increments += in_range & (raw < 0) & (increments < zero - base) & (delta > downs)
    result = base + np.where(in_range, np.minimum(increments, room), room)
    if limits.min < 0:
        result ^= unsigned.type(-limits.min)
    return result.astype(raw.dtype)


class InjectingReader:
    """Apply the same native-dtype overlay independently of the read interval."""

    def __init__(
        self, reader: probe.LocationReader, paths: list[str], overlays: Iterable[Overlay]
    ) -> None:
        self.reader = reader
        self.observation = {path: index for index, path in enumerate(paths)}
        self.overlays = tuple(overlays)

    def _apply(self, path: str, raw: np.ndarray, start: int) -> np.ndarray:
        panel = self.observation[path]
        output = raw
        for overlay in self.overlays:
            low = max(start, overlay.start)
            high = min(start + raw.shape[1], overlay.start + overlay.power.shape[2])
            if low >= high:
                continue
            delta = overlay.power[panel, : raw.shape[0], low - overlay.start : high - overlay.start]
            changed = delta != 0
            if not changed.any():
                continue
            if output is raw:
                output = raw.copy()
            region = output[:, low - start : high - start]
            region[changed] = _add_power(region[changed], delta[changed])
        return output

    def read_coarse_channel(
        self, path: str, time_bins: int, coarse_channel: int, coarse_width: int
    ) -> np.ndarray:
        raw = self.reader.read_coarse_channel(path, time_bins, coarse_channel, coarse_width)
        return self._apply(path, raw, coarse_channel * coarse_width)

    def read_span(
        self, paths: list[str], time_bins: int, start: int, end: int
    ) -> Iterator[np.ndarray]:
        spans = self.reader.read_span(paths, time_bins, start, end)
        for path, raw in zip(paths, spans, strict=True):
            yield self._apply(path, raw, start)


@dataclass(frozen=True, order=True)
class Cell:
    kind: str
    snr: float
    drift: tuple[float, float]
    width: tuple[float, float]


@dataclass(frozen=True)
class Request:
    cell: Cell
    trial: int


@dataclass(frozen=True)
class Cadence:
    band: str
    key: dict[str, str]
    paths: tuple[str, ...]

    @property
    def identity(self) -> str:
        return hashlib.sha256(json_line(self.paths).encode()).hexdigest()


@dataclass(frozen=True)
class Injection:
    request: Request
    channel: int
    reference: int
    params: SignalParams
    plate_start: int
    noise_ref: float
    line_power: float
    geometry: StampGeometry
    lo: int
    hi: int

    def render(self) -> Overlay:
        """Render this placement when its pass is ready for energy detection."""
        power = render_signal(self.params, self.geometry, self.line_power)
        return Overlay(self.plate_start + self.lo, power[:, :, self.lo : self.hi].copy())


def _canonical_number(value: float) -> int | float:
    # NOTE: rng_for hashes cell numbers for each injection, and record grouping uses the
    # same encoding. Integer-valued numbers must serialize as integers regardless of spelling.
    # Using float(value) for all numbers would change every draw of the default grid.
    integer = int(value)
    return integer if value == integer else float(value)


def grid(
    spec: InjectionSpec,
    snrs: Sequence[float],
    drift_edges: Sequence[float],
    width_edges: Sequence[float],
    kinds: Sequence[str],
) -> list[Cell]:
    """Use signed drift cells, keeping exactly zero in its own cell."""
    bound = max(abs(edge) for _, low, high in spec.drift_mixture for edge in (low, high))
    if (
        not snrs
        or any(not spec.snr_min <= value <= spec.snr_max for value in snrs)
        or len(set(kinds)) != len(kinds)
        or set(kinds) - {"eti", "rfi_all"}
    ):
        raise ValueError("Use distinct eti/rfi_all kinds and S/N values within the injection spec")
    if (
        len(drift_edges) < 2
        or drift_edges[0] != 0
        or not 0 < drift_edges[1] <= 0.2
        or drift_edges[-1] != bound
        or not all(a < b for a, b in pairwise(drift_edges))
    ):
        raise ValueError(f"Drift edges must increase from 0 through a slow bin to {bound:g} Hz/s")
    if (
        len(width_edges) < 2
        or width_edges[0] != spec.fwhm_min_hz
        or width_edges[-1] != spec.fwhm_max_hz
        or not all(a < b for a, b in pairwise(width_edges))
    ):
        raise ValueError("Width edges must increase over the full FWHM range of the spec")
    drift_edges = [_canonical_number(value) for value in drift_edges]
    positive = [(math.nextafter(a, b), b) for a, b in pairwise(drift_edges)]
    positive[0] = (positive[0][0], math.nextafter(drift_edges[1], 0))
    if len(positive) > 1:
        positive[1] = (drift_edges[1], positive[1][1])
    # NOTE: Keep the zero-drift float literals separate from edge canonicalization.
    # Existing records encode the zero-drift cell as [0.0,0.0].
    drift = [(-high, -low) for low, high in reversed(positive)] + [(0.0, 0.0)] + positive
    widths = pairwise(_canonical_number(value) for value in width_edges)
    snr_values = sorted({_canonical_number(value) for value in snrs})
    return sorted(Cell(*values) for values in product(kinds, snr_values, drift, widths))


def rng_for(seed: int, *key: object) -> np.random.Generator:
    digest = hashlib.sha256(json_line(key).encode()).digest()
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=tuple(digest)))


def schedule(
    cadences: list[Cadence], cells: list[Cell], count: int, seed: int
) -> dict[str, list[Request]]:
    """Allocate exactly count requests per cell and band before attempting any reads."""
    by_band = defaultdict(list)
    for cadence in sorted(cadences, key=lambda item: item.identity):
        by_band[cadence.band].append(cadence.identity)
    requests = {cadence.identity: [] for cadence in cadences}
    for band, identities in by_band.items():
        for cell in cells:
            order = rng_for(seed, band, asdict(cell)).permutation(identities)
            for index in range(count):
                requests[str(order[index % len(order)])].append(Request(cell, index))
    return requests


def _no_grid_bandpass(_channel: np.ndarray) -> np.ndarray:
    raise RuntimeError("The tile grid does not flatten the bandpass")


def open_cadence(cadence: Cadence, config: Config) -> tuple[probe.ProbeContext, StampGeometry]:
    import h5py  # noqa: PLC0415

    from aetherscan.backgrounds import _observation_starts  # noqa: PLC0415
    from aetherscan.preprocessing import (  # noqa: PLC0415
        read_observation_geometry,
        resolve_cadence_geometry,
    )

    paths = list(cadence.paths)
    if len(paths) != 6 or len(set(paths)) != 6:
        raise InvalidCadenceError("Expected six distinct observations in ABACAD order")
    observations, dtypes = [], {}
    for path in paths:
        try:
            observations.append(read_observation_geometry(path))
            with h5py.File(path, "r") as handle:
                dtypes[path] = handle["data"].dtype
        except (OSError, KeyError, ValueError) as exc:
            raise ObservationReadError(path, str(exc)) from exc
    settings = config.inference
    axis = resolve_cadence_geometry(
        observations,
        time_bins=config.data.time_bins,
        bandwidth_mhz=settings.coarse_channel_bandwidth_mhz,
        width_override=settings.coarse_channel_width,
        detection_window_size=settings.detection_window_size,
    )
    mjd = _observation_starts(observations)
    if any(
        not math.isclose(float(header["tsamp"]), axis.tsamp, rel_tol=1e-9)
        for _, header, _ in observations
    ):
        raise InvalidCadenceError("Observation integration durations differ")
    try:
        time = StampGeometry(
            6,
            config.data.time_bins,
            axis.nchans,
            axis.foff * 1e6,
            axis.tsamp,
            tuple((value - mjd[0]) * 86400 for value in mjd),
        )
    except ValueError as exc:
        raise InvalidCadenceError(str(exc)) from exc
    if settings.proposal == "tile_grid":
        flattener, method = _no_grid_bandpass, "none"
    else:
        flattener, method, _ = probe.select_bandpass_flattener(config, axis)
    reader = CheckedReader(probe.HDF5LocationReader())
    band = band_label(cadence.band)
    skipped_intervals = (
        skipped_index_intervals(band, axis.fch1, axis.foff, axis.nchans)
        if settings.skip_receiver_regions
        else ()
    )
    if settings.skip_receiver_regions and band not in RECEIVER_BANDS:
        # Nothing is left out for this cadence, so its pair with the setting off is identical:
        # say why, or a mistyped --band reads as "the setting changes nothing".
        logger.warning(f"Unknown receiver band {band!r}; no receiver regions skipped")
    context = probe.ProbeContext(
        paths,
        axis,
        config,
        flattener,
        method,
        dtypes,
        reader,
        skipped_intervals=skipped_intervals,
        band=band,
    )
    return context, time


def _support(params: SignalParams, geometry: StampGeometry) -> tuple[int, int]:
    track = track_channels(params, geometry)[np.asarray(params.panel_amplitude) > 0]
    tail = _TAIL_SIGMA * params.fwhm_hz / (_FWHM_PER_SIGMA * abs(geometry.df_hz))
    return math.floor(track.min() - tail) - 1, math.ceil(track.max() + tail) + 2


def place_injection(
    context: probe.ProbeContext,
    time: StampGeometry,
    spec: InjectionSpec,
    request: Request,
    rng: np.random.Generator,
) -> tuple[Injection | None, str]:
    from aetherscan.backgrounds import _plate_noise  # noqa: PLC0415

    cell = request.cell
    settings = context.config.inference
    stamp_width = settings.stamp_width
    offset = int(stamp_width * settings.overlap_fraction) if settings.overlap_search else 0
    margin = stamp_width + abs(offset)
    coarse_width = context.axis.coarse_channel_width
    # DC interpolation reads [dc-3, dc+2]; leave those samples as background too.
    dc = coarse_width // 2
    usable = [(0, dc - 3), (dc + 3, coarse_width)]
    restricted = replace(
        spec,
        drift_mixture=((1.0, *cell.drift),),
        fwhm_min_hz=cell.width[0],
        fwhm_max_hz=cell.width[1],
        snr_min=cell.snr,
        snr_max=cell.snr,
        rfi_probabilities=(1.0, 0.0, 0.0),
    )
    reference_time = (time.obs_start_s[-1] + time.n_rows * time.dt_s) / 2
    channels = rng.permutation(context.axis.n_coarse_channels)
    reason = "no_track_fit"
    for attempt in range(spec.max_drift_attempts):
        channel = int(channels[attempt % len(channels)])
        low, high = usable[int(rng.integers(2))]
        base = channel * coarse_width
        side = replace(time, n_chan=high - low)
        try:
            params = draw_signal(rng, restricted, side, "eti" if cell.kind == "eti" else "rfi")
        except SignalPlacementError:
            continue
        ref = low + round((params.f0_hz + params.drift_hz_s * reference_time) / time.df_hz)
        if not margin <= ref < coarse_width - margin:
            continue
        # Match generation v2 on a native-width reference plate. Real emitted
        # stamps can use a different averaging phase or omit part of the track.
        plate_start = ref - stamp_width // 2
        plate = replace(time, n_chan=stamp_width)
        params = replace(params, f0_hz=params.f0_hz + (low - plate_start) * time.df_hz)
        lo, hi = _support(params, plate)
        if (
            not 0 <= lo < hi <= stamp_width
            or not low <= plate_start + lo < plate_start + hi <= high
        ):
            continue
        matched = matched_snr_per_obs(params, plate, downsample=spec.matched_downsample)
        mean = float(matched[np.asarray(params.panel_amplitude) > 0].mean())
        if spec.snr_definition == "matched":
            factor = cell.snr / mean
            params = replace(params, snr=params.snr * factor, matched_snr=mean * factor)
        else:
            params = replace(params, matched_snr=mean)
        start = base + plate_start
        background = np.asarray(
            list(
                context.reader.read_span(context.h5_paths, time.n_rows, start, start + stamp_width)
            ),
            dtype=np.float32,
        )
        error, noise = _plate_noise(background)
        if error:
            reason = f"background_{error}"
            continue
        noise_ref = float(np.median(noise))
        line_power = line_power_for_snr(params.snr, noise_ref, time.n_rows)
        return Injection(
            request,
            channel,
            base + ref,
            params,
            start,
            noise_ref,
            line_power,
            plate,
            lo,
            hi,
        ), ""
    return None, reason


def pack_passes(injections: list[Injection], channels_per_pass: int) -> Iterator[list[Injection]]:
    by_channel = defaultdict(list)
    for injection in injections:
        by_channel[injection.channel].append(injection)
    for depth in range(max(map(len, by_channel.values()), default=0)):
        level = [items[depth] for items in by_channel.values() if depth < len(items)]
        for start in range(0, len(level), channels_per_pass):
            yield level[start : start + channels_per_pass]


def _channel_hits(context: probe.ProbeContext, task: HitTask) -> HitResult:
    from aetherscan.preprocessing import hits_from_k2  # noqa: PLC0415

    path, channel, overlay, keep_k2 = task
    settings = context.config.inference
    if overlay is not None:
        reader = InjectingReader(context.reader, context.h5_paths, (overlay,))
        context = replace(context, reader=reader, energy_cache={})
    k2 = probe.energy_k2(context, path, channel)
    # Workers never retain the complete cadence's window arrays.
    context.energy_cache.pop((path, channel))
    return (
        hits_from_k2(
            k2,
            channel * context.axis.coarse_channel_width,
            settings.detection_step_size,
            settings.stat_threshold,
        ),
        k2 if keep_k2 else None,
    )


_worker_context: probe.ProbeContext


def _init_worker(context: probe.ProbeContext) -> None:
    global _worker_context  # noqa: PLW0603
    # The parent handles Ctrl-C and terminates the pool.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    _worker_context = context


def _worker_hits(task: HitTask) -> HitResult:
    return _channel_hits(_worker_context, task)


@contextmanager
def energy_pool(context: probe.ProbeContext, workers: int) -> Iterator[HitExecutor]:
    if workers == 1:
        yield lambda tasks: (_channel_hits(context, task) for task in tasks)
        return

    # The encoder can initialize CUDA before a later cadence opens its pool.
    pool = multiprocessing.get_context("spawn").Pool(
        workers, initializer=_init_worker, initargs=(context,)
    )
    try:
        yield lambda tasks: pool.imap(_worker_hits, tasks, chunksize=1)
    finally:
        pool.terminate()
        pool.join()


def collect_hits(
    context: probe.ProbeContext,
    execute: HitExecutor,
    overlays: dict[int, Overlay] | None,
    keep_channels: Collection[int],
) -> tuple[HitBlocks, dict[tuple[str, int], np.ndarray]]:
    """Collect ordered file-major hit blocks, and k² only for requested diagnostics."""
    channels = range(context.axis.n_coarse_channels) if overlays is None else sorted(overlays)
    tasks = [
        (
            context.h5_paths[observation],
            channel,
            None if overlays is None else overlays[channel],
            channel in keep_channels,
        )
        for observation in ON
        for channel in channels
        if context.searches_coarse_channel(channel)
    ]
    blocks, cache = {}, {}
    for (path, channel, _, _), (hits, k2) in zip(tasks, execute(tasks), strict=True):
        blocks[path, channel] = hits
        if k2 is not None:
            cache[path, channel] = k2
    return blocks, cache


def placed_starts(
    context: probe.ProbeContext, baseline_hits: HitBlocks, changed_hits: HitBlocks | None = None
) -> list[int]:
    from aetherscan.preprocessing import (  # noqa: PLC0415
        DataPreprocessor,
        filter_skipped_stamps,
        stamp_starts_from_hits,
    )

    replacements = changed_hits or {}
    all_hits = [hit for key, block in baseline_hits.items() for hit in replacements.get(key, block)]
    settings = context.config.inference
    merged = DataPreprocessor._deduplicate_hits(all_hits, settings.stamp_width)
    stamps = stamp_starts_from_hits(
        merged,
        settings.stamp_width,
        settings.overlap_search,
        settings.overlap_fraction,
        context.axis.nchans,
    )
    return [
        start
        for start, _, _ in filter_skipped_stamps(
            stamps, settings.stamp_width, context.skipped_intervals
        )
    ]


def covering_starts(starts: list[int] | np.ndarray, reference: int, width: int) -> list[int]:
    from bisect import bisect_left, bisect_right  # noqa: PLC0415

    covering = starts[bisect_left(starts, reference - width + 1) : bisect_right(starts, reference)]
    return covering.tolist() if isinstance(covering, np.ndarray) else covering


def stamp_scores(
    context: probe.ProbeContext, starts: Iterable[int], scorer: StampScorer, batch_size: int
) -> dict[int, dict[str, Any]]:
    """Score every distinct requested start; duplicate production rows share their score/key."""
    unique = sorted(set(starts))
    width = context.config.inference.stamp_width
    results = {}
    for offset in range(0, len(unique), batch_size):
        prepared, valid = [], []
        for start in unique[offset : offset + batch_size]:
            try:
                stamp = probe.prepare_stamp(context, start, start + width)
            except ValueError as exc:
                results[start] = {
                    "start": start,
                    "valid": False,
                    "error": str(exc),
                    "raw_rf_probability": None,
                    "screening_probability": None,
                    "mc_mean": None,
                    "mc_std": None,
                    "screen_pass": False,
                    "mc_pass": False,
                    "decision_probability": None,
                    "is_candidate": False,
                }
            else:
                prepared.append(stamp)
                valid.append(start)
        if not valid:
            continue
        scores, mc_pass = scorer(np.stack(prepared), valid, context.config, context.h5_paths)
        for index, start in enumerate(valid):
            results[start] = {
                "start": start,
                "valid": True,
                "error": None,
                "raw_rf_probability": finite(scores.raw[index]),
                "screening_probability": finite(scores.screening[index]),
                "screen_pass": bool(scores.screened[index]),
                "mc_mean": finite(scores.mc_mean[index]),
                "mc_std": finite(scores.mc_std[index]),
                "mc_pass": bool(mc_pass[index]),
                "decision_probability": finite(scores.decision[index]),
                "is_candidate": bool(scores.candidates[index]),
            }
    return results


def finite(value: float | np.floating) -> float | None:
    return float(value) if math.isfinite(value) else None


def verdict(
    raw: probe.ProbeResult | None,
    starts: list[int],
    scores: dict[int, dict[str, Any]],
    reference: int,
    skipped_intervals: Sequence[tuple[int, int]] = (),
) -> dict[str, Any]:
    stamps = [{**scores[start], "reference_offset": reference - start} for start in starts]
    candidate = any(stamp["is_candidate"] for stamp in stamps)
    raw_hit = None if raw is None else raw.ed_would_propose
    if candidate:
        stage = "candidate"
    elif not starts and extent_skipped(skipped_intervals, reference, reference):
        stage = "skipped_region"
    elif not starts and raw is None:
        stage = "no_tile"
    elif not starts:
        stage = "absorbed" if raw_hit else "no_raw_hit"
    elif not any(stamp["valid"] for stamp in stamps):
        stage = "invalid_stamp"
    elif any(stamp["screen_pass"] for stamp in stamps):
        stage = "failed_decision"
    else:
        stage = "screened_out"
    return {
        "raw_hit": raw_hit,
        "proposal_max_k2": None if raw is None else finite(raw.proposal_max_k2),
        "proposed": bool(starts),
        "covering_starts": starts,
        "candidate": candidate,
        "stamps": stamps,
        "attribution": stage,
    }


def measure_pass(
    context: probe.ProbeContext,
    execute: HitExecutor,
    baseline_hits: HitBlocks,
    baseline_starts: list[int],
    injections: list[Injection],
    scorer: StampScorer,
    batch_size: int,
) -> tuple[list[dict[str, Any]], list[int], probe.ProbeContext]:
    """Return isolated curves and the joint pass for a physical-file cross-check."""
    if len({item.channel for item in injections}) != len(injections):
        raise ValueError("Each injection in a pass must occupy a different coarse channel")
    overlays = {item.channel: item.render() for item in injections}
    changes, cache = collect_hits(context, execute, overlays, overlays)
    joint_starts = placed_starts(context, baseline_hits, changes)
    injected = replace(
        context,
        reader=InjectingReader(context.reader, context.h5_paths, overlays.values()),
        energy_cache=cache,
    )
    width = context.config.inference.stamp_width
    isolated_covers, joint_covers, baseline_covers, raw, baseline_raw = [], [], [], [], []
    for item in injections:
        frequency = context.axis.fch1 + context.axis.foff * item.reference
        raw.append(probe.prepare_location(injected, frequency, proposal_only=True))
        baseline_raw.append(probe.prepare_location(context, frequency, proposal_only=True))
        changed = {key: hits for key, hits in changes.items() if key[1] == item.channel}
        isolated = placed_starts(context, baseline_hits, changed)
        isolated_covers.append(covering_starts(isolated, item.reference, width))
        joint_covers.append(covering_starts(joint_starts, item.reference, width))
        baseline_covers.append(covering_starts(baseline_starts, item.reference, width))
    clean_scores = stamp_scores(
        context, (start for starts in baseline_covers for start in starts), scorer, batch_size
    )
    scores = stamp_scores(
        injected,
        (
            start
            for covers in (isolated_covers, joint_covers)
            for starts in covers
            for start in starts
        ),
        scorer,
        batch_size,
    )
    results = [
        {
            "injected": verdict(hit, alone, scores, item.reference, context.skipped_intervals),
            "joint": verdict(hit, joint, scores, item.reference, context.skipped_intervals),
            "baseline": verdict(
                clean, baseline, clean_scores, item.reference, context.skipped_intervals
            ),
        }
        for item, hit, clean, alone, joint, baseline in zip(
            injections,
            raw,
            baseline_raw,
            isolated_covers,
            joint_covers,
            baseline_covers,
            strict=True,
        )
    ]
    return results, joint_starts, injected


def measure_grid_pass(
    context: probe.ProbeContext,
    grid_starts: np.ndarray,
    injections: list[Injection],
    scorer: StampScorer,
    batch_size: int,
) -> list[dict[str, Any]]:
    """Score the tiles covering the pass's references with and without its overlays."""
    if len({item.channel for item in injections}) != len(injections):
        raise ValueError("Each injection in a pass must occupy a different coarse channel")
    overlays = {item.channel: item.render() for item in injections}
    injected = replace(
        context,
        reader=InjectingReader(context.reader, context.h5_paths, overlays.values()),
        energy_cache={},
    )
    width = context.config.inference.stamp_width
    covers = [covering_starts(grid_starts, item.reference, width) for item in injections]
    starts = {start for covering in covers for start in covering}
    clean_scores = stamp_scores(context, starts, scorer, batch_size)
    scores = stamp_scores(injected, starts, scorer, batch_size)
    results = []
    for item, covering in zip(injections, covers, strict=True):
        recovered = verdict(None, covering, scores, item.reference, context.skipped_intervals)
        baseline = verdict(None, covering, clean_scores, item.reference, context.skipped_intervals)
        # Equal by construction, and its own object down to the stamps.
        results.append({"injected": recovered, "joint": deepcopy(recovered), "baseline": baseline})
    return results


def measure_cadence(
    cadence: Cadence,
    context: probe.ProbeContext,
    time: StampGeometry,
    requests: Iterable[Request],
    spec: InjectionSpec,
    seed: int,
    workers: int,
    max_channels: int,
    scorer: StampScorer,
    batch_size: int,
) -> dict[str, Any]:
    placements, misses = [], []
    for request in requests:
        rng = rng_for(seed, cadence.identity, asdict(request))
        injection, reason = place_injection(context, time, spec, request, rng)
        if injection is None:
            misses.append({"cell": asdict(request.cell), "trial": request.trial, "reason": reason})
        else:
            placements.append(injection)
    records = []
    if placements:
        settings = context.config.inference
        grid_mode = settings.proposal == "tile_grid"
        # The grid needs no hits: no energy-detection pool is started for it.
        with nullcontext() if grid_mode else energy_pool(context, workers) as execute:
            if grid_mode:
                width = settings.stamp_width
                stride = tile_grid.tile_stride(context.config)
                grid_starts = tile_grid.tile_starts(context.axis.nchans, width, stride)
                if settings.skip_receiver_regions:
                    grid_starts = tile_grid.searchable_starts(
                        grid_starts, context.axis.fch1, context.axis.foff, width, context.band
                    )
            else:
                channels = {item.channel for item in placements}
                blocks, cache = collect_hits(context, execute, None, channels)
                context.energy_cache.update(cache)
                baseline_starts = placed_starts(context, blocks)
            for pass_index, injections in enumerate(pack_passes(placements, max_channels)):
                if grid_mode:
                    results = measure_grid_pass(
                        context, grid_starts, injections, scorer, batch_size
                    )
                else:
                    # Keep only the records so the injecting reader dies before the next pass.
                    results = measure_pass(
                        context, execute, blocks, baseline_starts, injections, scorer, batch_size
                    )[0]
                for item, result in zip(injections, results, strict=True):
                    records.append(
                        {
                            "band": cadence.band,
                            "cadence": cadence.key,
                            "paths": cadence.paths,
                            "cadence_identity": cadence.identity,
                            "cell": asdict(item.request.cell),
                            "trial": item.request.trial,
                            "pass": pass_index,
                            "coarse_channel": item.channel,
                            "reference_bin": item.reference,
                            "reference_frequency_mhz": context.axis.fch1
                            + item.reference * context.axis.foff,
                            "plate_start_bin": item.plate_start,
                            "signal": item.params.to_dict(),
                            "noise_ref": item.noise_ref,
                            "line_power": item.line_power,
                            "geometry": asdict(item.geometry),
                            "bandpass": None if grid_mode else context.bandpass_method,
                            **result,
                        }
                    )
                    if settings.skip_receiver_regions:
                        records[-1]["reference_in_skipped_region"] = extent_skipped(
                            context.skipped_intervals, item.reference, item.reference
                        )
    return {"records": records, "misses": misses, "skip": None}


def json_line(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"


def atomic_lines(path: Path, lines: Iterable[str]) -> None:
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
    ) as output:
        temporary = output.name
        try:
            output.writelines(lines)
            output.flush()
            os.fsync(output.fileno())
            output.close()
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)


def checkpointed(
    output: Path,
    provenance: dict[str, Any],
    cadences: list[Cadence],
    measure: Callable[[Cadence], dict[str, Any]],
) -> Iterator[tuple[Cadence, dict[str, Any]]]:
    """Persist complete cadence results and yield them in canonical output order."""
    directory = output / "checkpoints"
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / "run.json"
    encoded = json_line(provenance)
    previous = manifest.read_text(encoding="utf-8") if manifest.exists() else None
    if previous is None and any(path.is_file() for path in directory.glob("*.json")):
        raise ValueError(f"Checkpoints without a run manifest in {directory}")
    if previous is not None and previous != encoded:
        old, new = json.loads(previous), json.loads(encoded)
        old_inputs, new_inputs = old.pop("inputs", {}), new.pop("inputs", {})
        # A path can appear or be repaired before its first successful read.
        # Preserve the original input fingerprints for results we will reuse.
        completed_paths = {
            path
            for cadence in cadences
            if (directory / f"{cadence.identity}.json").exists()
            for path in cadence.paths
        }
        # Record grouping and sampling use the grid's JSON encoding, where 10 and 10.0
        # differ; everything else is compared by value.
        if (
            old != new
            or json_line(old.get("grid")) != json_line(new.get("grid"))
            or any(old_inputs.get(p) != new_inputs.get(p) for p in completed_paths)
        ):
            raise ValueError("Resume inputs differ from the run saved in this output directory")
    if previous != encoded:
        atomic_lines(manifest, [encoded])
    read_failures = {}
    for cadence in cadences:
        path = directory / f"{cadence.identity}.json"
        if not path.exists():
            outcome = measure(cadence)
            if outcome["skip"] and outcome["skip"].get("path"):
                read_failures[cadence.identity] = outcome
            else:
                atomic_lines(path, [json_line(outcome)])
    for cadence in sorted(cadences, key=lambda item: item.identity):
        path = directory / f"{cadence.identity}.json"
        if cadence.identity in read_failures:
            yield cadence, read_failures[cadence.identity]
        else:
            yield cadence, json.loads(path.read_text(encoding="utf-8"))


def interval(hits: int, total: int) -> dict[str, Any]:
    from scipy.stats import binomtest  # noqa: PLC0415

    limits = binomtest(hits, total).proportion_ci(method="exact") if total else (None, None)
    return {
        "count": hits,
        "total": total,
        "rate": hits / total if total else None,
        "ci95": list(limits),
    }


def summarize(
    records: Iterable[dict[str, Any]],
    bands: Iterable[str],
    cells: Iterable[Cell],
    requested: int,
    provenance: dict[str, Any],
    skips: list[dict[str, Any]],
    misses: list[dict[str, Any]],
    not_sampled: Iterable[dict[str, Any]] = (),
) -> dict[str, Any]:
    by_cell = defaultdict(list)
    for record in records:
        by_cell[record["band"], json_line(record["cell"])].append(record)
    rows = []
    skip_receiver_regions = (
        provenance.get("config", {}).get("inference", {}).get("skip_receiver_regions", False)
    )
    for band, cell in product(sorted(bands), cells):
        key = asdict(cell)
        items = by_cell[band, json_line(key)]
        n = len(items)
        proposed = sum(item["injected"]["proposed"] for item in items)
        candidates = sum(item["injected"]["candidate"] for item in items)
        baseline = sum(item["baseline"]["candidate"] for item in items)
        net = sum(
            item["injected"]["candidate"] and not item["baseline"]["candidate"] for item in items
        )
        interactions = Counter(
            field
            for item in items
            for field in ("proposed", "candidate")
            if item["injected"][field] != item["joint"][field]
        )
        attribution = Counter(item["injected"]["attribution"] for item in items)
        rows.append(
            {
                "band": band,
                **key,
                "requested": requested,
                "measured": n,
                "missing": requested - n,
                "proposed": interval(proposed, n),
                "candidate": interval(candidates, n),
                "candidate_given_proposed": interval(candidates, proposed),
                "baseline_candidate": interval(baseline, n),
                "net_candidate": interval(net, n),
                "attribution": dict(attribution),
                "interactions": {
                    "either": sum(
                        any(
                            item["injected"][key] != item["joint"][key]
                            for key in ("proposed", "candidate")
                        )
                        for item in items
                    ),
                    "proposed": interactions["proposed"],
                    "candidate": interactions["candidate"],
                },
            }
        )
        if skip_receiver_regions:
            rows[-1]["candidate_given_searched"] = interval(
                candidates, n - attribution["skipped_region"]
            )
    read_errors = defaultdict(list)
    for skip in skips:
        if skip.get("path"):
            read_errors[skip["path"]].append(skip["detail"])
    return {
        "provenance": provenance,
        "cells": rows,
        "skipped_cadences": skips,
        "not_sampled_cadences": list(not_sampled),
        "placement_misses": misses,
        "read_errors": dict(read_errors),
    }
