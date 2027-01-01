"""Preprocess and score a requested sky frequency in a single cadence."""

from __future__ import annotations

import functools
import math
import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

from aetherscan.receiver_bands import extent_skipped

if TYPE_CHECKING:
    from numpy import dtype
    from numpy.typing import NDArray

    from aetherscan.config import Config
    from aetherscan.inference import InferencePipeline, StampScores
    from aetherscan.models import RandomForestModel
    from aetherscan.preprocessing import CadenceGeometry


class LocationReader(Protocol):
    """Read native power as (time, fine channels) arrays, which may be views.

    Build a new ProbeContext when the data change because each context has its own k² cache.
    """

    def read_coarse_channel(
        self, path: str, time_bins: int, coarse_channel: int, coarse_width: int
    ) -> NDArray[Any]:
        """Return one coarse channel in the dataset's dtype."""
        ...

    def read_span(
        self, paths: list[str], time_bins: int, start: int, end: int
    ) -> Iterator[NDArray[Any]]:
        """Yield one native-dtype array per path, in order, over [start, end)."""
        ...


class HDF5LocationReader:
    """Read the original probe slices with h5py's default chunk cache."""

    def read_coarse_channel(
        self, path: str, time_bins: int, coarse_channel: int, coarse_width: int
    ) -> NDArray[Any]:
        import h5py  # noqa: PLC0415
        import hdf5plugin  # noqa: F401, PLC0415  # NOTE: Register bitshuffle for standalone reads.

        start = coarse_channel * coarse_width
        end = start + coarse_width
        with h5py.File(path, "r") as handle:
            return handle["data"][:time_bins, 0, start:end]

    def read_span(
        self, paths: list[str], time_bins: int, start: int, end: int
    ) -> Iterator[NDArray[Any]]:
        import h5py  # noqa: PLC0415
        import hdf5plugin  # noqa: F401, PLC0415  # NOTE: Register bitshuffle for standalone reads.

        for path in paths:
            with h5py.File(path, "r") as handle:
                stamp = handle["data"][:time_bins, 0, start:end]
            yield stamp


@dataclass
class ProbeResult:
    """All preprocessing and scoring results for one requested frequency."""

    requested_frequency_mhz: float
    resolved_frequency_mhz: float
    frequency_offset_hz: float
    absolute_bin: int
    coarse_channel: int
    bin_in_coarse: int
    stamp_start_bin: int
    stamp_end_bin: int
    stamp_clamped: bool
    on_max_k2: list[float]
    ed_max_k2: float
    ed_would_propose: bool
    normalized_stamp: NDArray[Any] | None
    proposal_max_k2: float = float("nan")
    proposal_scan_lo_exclusive: int = -1
    proposal_scan_hi_inclusive: int = -1
    status: str = "ok"
    error: str = ""
    raw_rf_probability: float = float("nan")
    screening_probability: float = float("nan")
    screen_pass: bool = False
    mc_mean: float = float("nan")
    mc_std: float = float("nan")
    mc_pass: bool = False
    decision_probability: float = float("nan")
    is_candidate: bool = False
    plot_path: str = ""
    error_traceback: str = ""
    receiver_band: str = ""
    in_skipped_region: bool = False
    # Cascade only. ed_covered: some detection window that the search evaluates has a kept,
    # in-bounds placement covering the bin (geometry alone, whatever the window's
    # statistic). left_out_by_skipping: there is none, and there would be one with
    # receiver-region skipping off.
    ed_covered: bool = False
    left_out_by_skipping: bool = False


@dataclass
class ScoringAssets:
    """Loaded encoder, forest wrapper, and optional probability calibrator."""

    encoder_runner: InferencePipeline
    rf_model: RandomForestModel
    calibrator: dict[str, Any] | None


@dataclass
class ProbeContext:
    """Cadence settings, each file's power dtype, and a per-context k² cache.

    Build a new context whenever the data behind the reader change.
    """

    h5_paths: list[str]
    axis: CadenceGeometry
    config: Config
    bandpass_flatten: Callable[[NDArray[Any]], NDArray[Any]]
    bandpass_method: str
    data_dtypes: Mapping[str, dtype[Any]]
    reader: LocationReader = field(default_factory=HDF5LocationReader)
    energy_cache: dict[tuple[str, int], NDArray[Any]] = field(default_factory=dict)
    # NOTE: the cache holds statistics already masked for these intervals, and
    # dataclasses.replace shares it: a context derived with other intervals needs its own.
    skipped_intervals: tuple[tuple[int, int], ...] = ()
    band: str = ""

    def __post_init__(self) -> None:
        missing = [path for path in self.h5_paths if path not in self.data_dtypes]
        if missing:
            raise ValueError(f"data_dtypes is missing an entry for observation(s): {missing}")

    def searches_coarse_channel(self, channel: int) -> bool:
        width = self.axis.coarse_channel_width
        return not extent_skipped(
            self.skipped_intervals, channel * width, (channel + 1) * width - 1
        )


def model_geometry_errors(
    num_observations: int,
    time_bins: int,
    stamp_width: int,
    width_bin: int,
    downsample_factor: int,
) -> Iterator[str]:
    """Yield the reasons the supplied dimensions cannot be used with the model."""
    dimensions = (
        ("data.downsample_factor", downsample_factor),
        ("data.num_observations", num_observations),
        ("data.time_bins", time_bins),
        ("inference.stamp_width", stamp_width),
        ("data.width_bin", width_bin),
    )
    valid = [type(value) is int and value > 0 for _, value in dimensions]
    valid_factor, valid_observations, valid_time, valid_stamp, valid_width = valid
    for (name, value), is_valid in zip(dimensions, valid, strict=True):
        if not is_valid:
            yield f"{name} must be a positive integer, got {value!r}"

    if valid_observations and valid_time and (num_observations != 6 or time_bins != 16):
        yield (
            "The production six-observation, 16-time-bin model geometry is required; "
            f"saved config declares ({num_observations}, {time_bins})"
        )
    if valid_stamp and valid_width and stamp_width != width_bin:
        yield (
            f"Saved config mismatch: inference.stamp_width={stamp_width} "
            f"but data.width_bin={width_bin}"
        )
    if valid_stamp and valid_factor and stamp_width % downsample_factor:
        yield (
            f"stamp_width={stamp_width} is not divisible by downsample_factor={downsample_factor}"
        )
    if valid_width and valid_factor:
        final_width = width_bin // downsample_factor
        if final_width != 512:
            yield (
                f"Saved config produces {final_width} frequency bins, but the deployed encoder "
                "contract requires 512"
            )


def validate_config(config: Config) -> None:
    """Check the probe model geometry and scoring contract."""
    # The probe stops at the first rule that is broken; CLI validation reports all of them.
    message = next(
        model_geometry_errors(
            config.data.num_observations,
            config.data.time_bins,
            config.inference.stamp_width,
            config.data.width_bin,
            config.data.downsample_factor,
        ),
        None,
    )
    if message is not None:
        raise ValueError(message)

    settings = config.inference
    if settings.decision_score not in ("deterministic", "mc_mean"):
        raise ValueError(f"Unknown decision score {settings.decision_score!r}")
    if not isinstance(settings.mc_draws, int) or settings.mc_draws < int(
        settings.decision_score == "mc_mean"
    ):
        raise ValueError(f"Invalid mc_draws={settings.mc_draws} for {settings.decision_score}")
    if (
        settings.decision_score == "mc_mean"
        and settings.screening_threshold > settings.classification_threshold
    ):
        raise ValueError(
            f"screening_threshold={config.inference.screening_threshold} exceeds "
            f"classification_threshold={config.inference.classification_threshold}"
        )


def resolve_geometry(h5_paths: list[str], config: Config) -> CadenceGeometry:
    """Resolve and log the shared frequency grid and coarse channels from the HDF5 headers."""
    missing_paths = [path for path in h5_paths if not os.path.isfile(path)]
    if missing_paths:
        raise FileNotFoundError(f"Observation file(s) not found: {missing_paths}")

    from aetherscan.preprocessing import (  # noqa: PLC0415
        log_cadence_geometry,
        read_observation_geometry,
        resolve_cadence_geometry,
    )

    geometry = resolve_cadence_geometry(
        [read_observation_geometry(path) for path in h5_paths],
        time_bins=config.data.time_bins,
        bandwidth_mhz=config.inference.coarse_channel_bandwidth_mhz,
        width_override=config.inference.coarse_channel_width,
        detection_window_size=config.inference.detection_window_size,
    )
    log_cadence_geometry("Probe cadence", geometry, h5_paths, config.data.time_bins)
    return geometry


def resolve_data_dtypes(h5_paths: list[str]) -> dict[str, dtype[Any]]:
    """Return the dtype of each observation's data dataset, keyed by path.

    A reader must return each file's samples in that file's dtype: the cascade's arithmetic
    follows the dtype, so anything else would change the numbers without an error.
    """
    import h5py  # noqa: PLC0415

    dtypes = {}
    for path in h5_paths:
        with h5py.File(path, "r") as handle:
            dtypes[path] = handle["data"].dtype
    return dtypes


def select_bandpass_flattener(
    config: Config, axis: CadenceGeometry
) -> tuple[Callable[[NDArray[Any]], NDArray[Any]], str, str]:
    """Return the flattener, the method used, and a note when something needs saying.

    With the PFB method the probe divides by the same passband response as a run: the array
    that the run's cache file is checked against. It reads the cache only to say when the file
    is missing or does not hold that response, and never writes it; the division always uses
    the array in memory, so the file cannot change between the check and the use. The numbers
    are a run's either way. The response is computed in every probe that takes this path,
    cache or not: at GBT scale a large FFT with a transient of tens of GB (once per process
    and geometry; `gen_coarse_channel_response` keeps its last results). Fewer than two
    complete coarse channels fall back to the spline, as in a run. A geometry for which the
    response cannot be computed (an odd coarse-channel width, fewer than one tap) raises, as
    in a run; it no longer falls back to the spline.
    """
    import numpy as np  # noqa: PLC0415

    from aetherscan.pfb import equalize_passband, gen_coarse_channel_response  # noqa: PLC0415
    from aetherscan.preprocessing import _spline_flatten_bandpass  # noqa: PLC0415

    method = config.inference.bandpass_method
    # The read-only probe never creates or repairs the PFB cache.
    n_coarse_channels = axis.n_coarse_channels
    if method == "pfb" and n_coarse_channels >= 2:
        width = axis.coarse_channel_width
        taps = config.inference.pfb_taps_per_channel
        response_path = os.path.join(
            config.data_path,
            "cache",
            "pfb",
            f"pfb_response_w{width}_c{n_coarse_channels}_t{taps}.npy",
        )
        # Read-only and shared, as the generator returns it.
        expected = gen_coarse_channel_response(width, n_coarse_channels, taps)
        try:
            cached = np.load(response_path, mmap_mode="r", allow_pickle=False)
            usable = np.array_equal(cached, expected)
            reason = "" if usable else "it differs from the configured response"
        except Exception as exc:
            usable, reason = False, str(exc)
        note = ""
        if not usable:
            note = (
                f"PFB response cache is not usable at {response_path} ({reason}); "
                "using the same response computed in memory and leaving the cache as it is"
            )
        # A run divides by its cache file, which it has checked against this array and
        # rewritten if it differed (#476).
        return functools.partial(equalize_passband, response=expected), "pfb", note
    warning = ""
    if method == "pfb":
        warning = (
            "PFB flattening needs at least two complete coarse channels; falling back to spline"
        )
    elif method != "spline":
        raise ValueError(f"Unknown bandpass_method {method!r}; expected 'pfb' or 'spline'")
    return (
        functools.partial(
            _spline_flatten_bandpass,
            spl_order=config.inference.spline_order,
        ),
        "spline",
        warning,
    )


def frequency_bin(axis: CadenceGeometry, frequency_mhz: float) -> tuple[int, float, float]:
    """Return the nearest bin, its center in MHz, and the center-minus-request offset in Hz."""
    fractional_bin = (frequency_mhz - axis.fch1) / axis.foff
    absolute_bin = int(math.floor(fractional_bin + 0.5))
    if not 0 <= absolute_bin < axis.nchans:
        low = min(axis.fch1, axis.fch1 + axis.foff * (axis.nchans - 1))
        high = max(axis.fch1, axis.fch1 + axis.foff * (axis.nchans - 1))
        raise ValueError(
            f"Frequency {frequency_mhz:.9f} MHz lies outside the h5 bin-center range "
            f"[{low:.9f}, {high:.9f}] MHz"
        )
    resolved = axis.fch1 + axis.foff * absolute_bin
    return absolute_bin, resolved, (resolved - frequency_mhz) * 1e6


def _stamp_bounds(center_bin: int, stamp_width: int, nchans: int) -> tuple[int, int, bool]:
    if nchans < stamp_width:
        raise ValueError(f"nchans={nchans} is smaller than configured stamp_width={stamp_width}")
    requested_start = center_bin - stamp_width // 2
    start = min(max(requested_start, 0), nchans - stamp_width)
    return start, start + stamp_width, start != requested_start


def energy_k2(context: ProbeContext, h5_path: str, coarse_channel: int) -> NDArray[Any]:
    """Return the cached, read-only k² array for one observation's coarse channel."""
    from aetherscan.preprocessing import (  # noqa: PLC0415
        _remove_dc_spike,
        _sliding_normality_k2,
        mask_skipped_windows,
    )

    if h5_path not in context.data_dtypes:
        raise ValueError(f"{h5_path} is not one of this context's observations")
    cache_key = (h5_path, coarse_channel)
    if cache_key in context.energy_cache:
        return context.energy_cache[cache_key]

    config = context.config
    width = context.axis.coarse_channel_width
    channel = context.reader.read_coarse_channel(
        h5_path, config.data.time_bins, coarse_channel, width
    )
    if channel.shape != (config.data.time_bins, width):
        raise ValueError(
            f"{h5_path} coarse channel {coarse_channel} yielded shape {channel.shape}; "
            f"expected ({config.data.time_bins}, {width})"
        )
    if channel.dtype != context.data_dtypes[h5_path]:
        raise ValueError(
            f"{h5_path} coarse channel {coarse_channel} yielded dtype {channel.dtype}; "
            f"expected {context.data_dtypes[h5_path]}"
        )

    # NOTE: mirrors _energy_detect_channel_worker: read, in-place DC removal, configured
    # bandpass flattening, then the vectorized sliding normality statistic. Copy the
    # channel so DC removal leaves reader-owned arrays intact.
    channel = channel.copy()
    _remove_dc_spike(channel, width, 1)
    flattened = context.bandpass_flatten(channel)
    k2 = _sliding_normality_k2(
        flattened,
        config.inference.detection_window_size,
        config.inference.detection_step_size,
    )
    if context.skipped_intervals:
        mask_skipped_windows(
            k2,
            coarse_channel * width,
            config.inference.detection_window_size,
            config.inference.detection_step_size,
            context.skipped_intervals,
        )
    k2.setflags(write=False)
    context.energy_cache[cache_key] = k2
    return k2


def _max_k2_in_stamp(
    k2: NDArray[Any],
    coarse_channel: int,
    coarse_width: int,
    step_size: int,
    stamp_start: int,
    stamp_end: int,
) -> float:
    import numpy as np  # noqa: PLC0415

    window_starts = coarse_channel * coarse_width + np.arange(len(k2)) * step_size
    in_stamp = (window_starts >= stamp_start) & (window_starts < stamp_end) & np.isfinite(k2)
    if not np.any(in_stamp):
        return float("nan")
    return float(np.max(k2[in_stamp]))


def _proposal_scan_bounds(
    absolute_bin: int, stamp_width: int, overlap_bins: int
) -> tuple[int, int]:
    """The scan ENVELOPE: hit positions that could place a covering stamp, bounds ignored.

    A stamp placed for hit ``h`` at offset ``o`` covers ``[h + o - half, h + o - half +
    stamp_width)``; the union over ``o ∈ {-overlap, 0, +overlap}`` puts every candidate hit in
    ``(L + half - stamp_width - overlap, L + half + overlap]`` (exclusive low, inclusive high;
    the low edge matches the extraction width, one bin wider than ``L - half`` at odd widths).
    A hit in the envelope is NECESSARY but not sufficient — the per-offset mask in
    _max_k2_for_proposal additionally applies production's in-bounds placement test. These
    bounds are what the CSV reports as ed_proposal_scan_{lo_exclusive,hi_inclusive}.
    """
    half = stamp_width // 2
    return (
        absolute_bin + half - stamp_width - overlap_bins,
        absolute_bin + half + overlap_bins,
    )


def _max_k2_for_proposal(
    k2: NDArray[Any],
    coarse_channel: int,
    coarse_width: int,
    step_size: int,
    absolute_bin: int,
    stamp_width: int,
    offsets: list[int],
    nchans: int,
    skipped_intervals: Sequence[tuple[int, int]] = (),
) -> float:
    """Max k² over hit positions with at least one IN-BOUNDS production placement covering L.

    Production places a stamp per offset o at ``[h + o - half, h + o + half)`` and drops any
    placement failing ``start >= 0 and end <= nchans`` (mirrors preprocessing's placement +
    bounds test). A hit proposes the location iff SOME offset both covers L and stays in
    bounds — modelling the bounds here removes the out-of-bounds term from the YES caveat at
    every config, and can only strengthen the NO. With receiver-region skipping, production
    also drops a placement that lies wholly inside one skipped run, so it is left out here.
    """
    import numpy as np  # noqa: PLC0415

    half = stamp_width // 2
    window_starts = coarse_channel * coarse_width + np.arange(len(k2)) * step_size
    covering = np.zeros(len(k2), dtype=bool)
    for offset in offsets:
        # Production extracts [start, start + stamp_width) with start = h + o - half, so
        # coverage of L is h in (L + half - stamp_width - o, L + half - o] — identical to
        # (L - half - o, L + half - o] at even widths, one bin wider at odd ones.
        covers = (window_starts > absolute_bin + half - stamp_width - offset) & (
            window_starts <= absolute_bin + half - offset
        )
        in_bounds = (window_starts >= half - offset) & (window_starts <= nchans - half - offset)
        start = window_starts + offset - half
        for low, high in skipped_intervals:
            in_bounds &= ~((start >= low) & (start + stamp_width - 1 <= high))
        covering |= covers & in_bounds
    covering &= np.isfinite(k2)
    if not np.any(covering):
        return float("nan")
    return float(np.max(k2[covering]))


def _covered_by_an_evaluated_window(
    channels: Sequence[int],
    coarse_width: int,
    window_size: int,
    step_size: int,
    absolute_bin: int,
    stamp_width: int,
    offsets: list[int],
    nchans: int,
    skipped_intervals: Sequence[tuple[int, int]],
) -> bool:
    """Whether a detection window that the search evaluates has a kept, in-bounds placement
    covering the bin. Geometry only: a window whose statistic is undefined still counts,
    which the proposal statistic cannot tell apart from a window that is not evaluated."""
    import numpy as np  # noqa: PLC0415

    from aetherscan.preprocessing import (  # noqa: PLC0415
        detection_window_count,
        mask_skipped_windows,
    )

    for channel in channels:
        evaluated = np.ones(detection_window_count(coarse_width, window_size, step_size))
        mask_skipped_windows(
            evaluated, channel * coarse_width, window_size, step_size, skipped_intervals
        )
        covered = _max_k2_for_proposal(
            evaluated,
            channel,
            coarse_width,
            step_size,
            absolute_bin,
            stamp_width,
            offsets,
            nchans,
            skipped_intervals,
        )
        if math.isfinite(covered):
            return True
    return False


def extract_stamp(context: ProbeContext, start: int, end: int) -> NDArray[Any]:
    """Read a cadence stamp over [start, end), downsampling when configured."""
    import numpy as np  # noqa: PLC0415
    from skimage.transform import downscale_local_mean  # noqa: PLC0415

    config = context.config
    factor = config.data.downsample_factor if config.inference.store_downsampled_stamps else 1
    raw = np.empty(
        (config.data.num_observations, config.data.time_bins, (end - start) // factor),
        dtype=np.float32,
    )
    # Match cache extraction: average in the HDF5 dtype before storing as float32.
    spans = context.reader.read_span(context.h5_paths, config.data.time_bins, start, end)
    for observation, (h5_path, stamp) in enumerate(zip(context.h5_paths, spans, strict=True)):
        if stamp.shape != (config.data.time_bins, end - start):
            raise ValueError(f"{h5_path} yielded a short stamp with shape {stamp.shape}")
        if stamp.dtype != context.data_dtypes[h5_path]:
            raise ValueError(
                f"{h5_path} stamp yielded dtype {stamp.dtype}; "
                f"expected {context.data_dtypes[h5_path]}"
            )
        raw[observation] = downscale_local_mean(stamp, (1, factor)) if factor > 1 else stamp
    return raw


def normalize_stamp(raw_stamp: NDArray[Any], config: Config) -> NDArray[Any]:
    """Apply the model's normalization, downsampling first if the stamp is at native resolution."""
    import numpy as np  # noqa: PLC0415

    from aetherscan.preprocessing import (  # noqa: PLC0415
        _downsample_cadence,
        _log_norm_chunk_vectorized,
    )

    downsampled = raw_stamp
    if not config.inference.store_downsampled_stamps:
        factor = config.data.downsample_factor
        downsampled = _downsample_cadence(raw_stamp, factor, config.data.width_bin // factor)
        if downsampled is None:
            raise ValueError("Stamp failed the production validity filter")
    # Apply the saved model's transform, as the inference loader does.
    normalized, valid = _log_norm_chunk_vectorized(
        downsampled[np.newaxis, ...], config.data.normalization
    )
    if len(normalized) != 1 or not bool(valid[0]):
        raise ValueError("Stamp failed production log-normalization validation")
    return normalized[0]


def prepare_stamp(context: ProbeContext, start: int, end: int) -> NDArray[Any]:
    """Read and normalize an exact stamp interval, independent of its proposal."""
    return normalize_stamp(extract_stamp(context, start, end), context.config)


def prepare_location(
    context: ProbeContext,
    frequency_mhz: float,
    *,
    capture_traceback: bool = False,
    proposal_only: bool = False,
) -> ProbeResult:
    """Run the cascade for one frequency, up to the normalized stamp that scoring needs.

    A failure before the stamp stage propagates: a frequency outside the band or in an
    incomplete trailing coarse channel, a band narrower than one stamp, a reader that returns
    the wrong shape or dtype, or whatever the reader itself raises. If only the stamp stage
    fails, returns a result with status="error" and the bin and energy-detection fields intact.
    With proposal_only, stop before extracting the displayed, location-centered stamp.
    """
    import numpy as np  # noqa: PLC0415

    config = context.config
    absolute_bin, resolved_frequency, offset_hz = frequency_bin(context.axis, frequency_mhz)
    coarse_width = context.axis.coarse_channel_width
    coarse_channel, bin_in_coarse = divmod(absolute_bin, coarse_width)
    complete_coarse_channels = context.axis.n_coarse_channels
    if coarse_channel >= complete_coarse_channels:
        raise ValueError(
            f"Frequency {frequency_mhz:.9f} MHz falls in incomplete trailing coarse channel "
            f"{coarse_channel}; production processes only {complete_coarse_channels} complete channels"
        )

    stamp_start, stamp_end, stamp_clamped = _stamp_bounds(
        absolute_bin,
        config.inference.stamp_width,
        context.axis.nchans,
    )
    # The PROPOSAL question scans every hit position whose production stamp — center or
    # ±overlap offset when overlap_search is on — would cover the requested location:
    # "no" is sound given the same bandpass method (any covering, in-bounds center must beat
    # the threshold — the mask models production's placement bounds test); "yes" remains an
    # upper bound w.r.t. dedup absorption alone, which is not replayed.
    # ed_max_k2 (the displayed number) stays the IN-STAMP max — that is what the waterfall
    # panel shows.
    overlap_bins = (
        int(config.inference.overlap_fraction * config.inference.stamp_width)
        if config.inference.overlap_search
        else 0
    )
    placement_offsets = [-overlap_bins, 0, overlap_bins] if overlap_bins else [0]
    # The envelope interval is what the CSV reports; the per-offset mask above is finer
    # (it also applies production's in-bounds placement test).
    scan_lo, scan_hi = _proposal_scan_bounds(
        absolute_bin, config.inference.stamp_width, overlap_bins
    )
    # The channel list serves BOTH scans (the proposal mask over (scan_lo, scan_hi] and the
    # in-stamp max over [stamp_start, stamp_end)), so its range is the union of the two —
    # structural rather than leaning on overlap_bins >= 1 to keep the stamp inside the
    # envelope; at every default-config run it is the identical list.
    band_channels = [
        channel
        for channel in range(
            max(min(scan_lo + 1, stamp_start), 0) // coarse_width,
            max(scan_hi, stamp_end - 1) // coarse_width + 1,
        )
        if 0 <= channel < complete_coarse_channels
    ]
    scan_channels = [
        channel for channel in band_channels if context.searches_coarse_channel(channel)
    ]
    on_max_k2 = []
    proposal_maxima = []
    for observation in (0, 2, 4):
        stamp_maxima, cover_maxima = [], []
        for channel in scan_channels:
            k2 = energy_k2(context, context.h5_paths[observation], channel)
            stamp_maxima.append(
                _max_k2_in_stamp(
                    k2,
                    channel,
                    coarse_width,
                    config.inference.detection_step_size,
                    stamp_start,
                    stamp_end,
                )
            )
            cover_maxima.append(
                _max_k2_for_proposal(
                    k2,
                    channel,
                    coarse_width,
                    config.inference.detection_step_size,
                    absolute_bin,
                    config.inference.stamp_width,
                    placement_offsets,
                    context.axis.nchans,
                    context.skipped_intervals,
                )
            )
        finite = [value for value in stamp_maxima if math.isfinite(value)]
        on_max_k2.append(max(finite, default=float("nan")))
        finite_cover = [value for value in cover_maxima if math.isfinite(value)]
        proposal_maxima.append(max(finite_cover, default=float("nan")))
    finite_maxima = [value for value in on_max_k2 if math.isfinite(value)]
    ed_max_k2 = max(finite_maxima, default=float("nan"))
    finite_proposal = [value for value in proposal_maxima if math.isfinite(value)]
    proposal_max_k2 = max(finite_proposal, default=float("nan"))
    ed_would_propose = bool(
        math.isfinite(proposal_max_k2) and proposal_max_k2 > config.inference.stat_threshold
    )
    # Whether the search looks at the location at all is geometry, not statistics: a window
    # it evaluates whose statistic is undefined is still a window it evaluates.
    geometry = (
        coarse_width,
        config.inference.detection_window_size,
        config.inference.detection_step_size,
        absolute_bin,
        config.inference.stamp_width,
        placement_offsets,
        context.axis.nchans,
    )
    ed_covered = _covered_by_an_evaluated_window(
        scan_channels, *geometry, context.skipped_intervals
    )
    left_out_by_skipping = not ed_covered and _covered_by_an_evaluated_window(
        band_channels, *geometry, ()
    )

    # Stamp extraction/normalization failures keep the bin + ED diagnostics already
    # computed above — exactly the row shape the where-did-it-drop-out use case needs.
    status, error, error_traceback, normalized_stamp = "ok", "", "", None
    try:
        if not proposal_only:
            normalized_stamp = prepare_stamp(context, stamp_start, stamp_end)
            if not np.isfinite(normalized_stamp).all():
                raise ValueError("Normalized stamp contains non-finite values")
    except Exception as exc:
        if capture_traceback:
            import traceback  # noqa: PLC0415

            error_traceback = traceback.format_exc()
        status, error, normalized_stamp = "error", f"{type(exc).__name__}: {exc}", None
    return ProbeResult(
        status=status,
        error=error,
        error_traceback=error_traceback,
        requested_frequency_mhz=frequency_mhz,
        resolved_frequency_mhz=resolved_frequency,
        frequency_offset_hz=offset_hz,
        absolute_bin=absolute_bin,
        coarse_channel=coarse_channel,
        bin_in_coarse=bin_in_coarse,
        stamp_start_bin=stamp_start,
        stamp_end_bin=stamp_end,
        stamp_clamped=stamp_clamped,
        on_max_k2=on_max_k2,
        ed_max_k2=ed_max_k2,
        ed_would_propose=ed_would_propose,
        proposal_max_k2=proposal_max_k2,
        proposal_scan_lo_exclusive=scan_lo,
        proposal_scan_hi_inclusive=scan_hi,
        normalized_stamp=normalized_stamp,
        receiver_band=context.band,
        in_skipped_region=extent_skipped(context.skipped_intervals, absolute_bin, absolute_bin),
        ed_covered=ed_covered,
        left_out_by_skipping=left_out_by_skipping,
    )


def _validate_rf_layout(rf_model: RandomForestModel, config: Config) -> None:
    from aetherscan.latent_variants import variant_feature_count  # noqa: PLC0415

    declared_variant = config.rf.latent_variant
    expected_features = variant_feature_count(
        declared_variant,
        config.data.num_observations,
        config.beta_vae.latent_dim,
        config.rf.active_dims,
    )
    forest = rf_model.model
    actual_features = getattr(forest, "n_features_in_", None)
    if actual_features is not None and actual_features != expected_features:
        raise ValueError(
            f"RF feature-count mismatch: forest expects {actual_features}, but config variant "
            f"{declared_variant!r} with active_dims={config.rf.active_dims} builds "
            f"{expected_features}"
        )

    # NOTE: mirrors inference.py:413-458, including the persisted variant/active-dim stamps
    # that catch same-width config/forest mismatches which sklearn cannot detect.
    recorded_variant = getattr(forest, "aetherscan_latent_variant_", None)
    if recorded_variant is not None and recorded_variant != declared_variant:
        raise ValueError(
            f"RF latent-variant mismatch: forest stamp is {recorded_variant!r}, but saved "
            f"config declares {declared_variant!r}"
        )
    recorded_active_dims = getattr(forest, "aetherscan_active_dims_", None)
    if (
        recorded_active_dims is not None
        and declared_variant == "z_mean_logvar_active"
        and sorted(recorded_active_dims) != sorted(config.rf.active_dims or [])
    ):
        raise ValueError(
            f"RF active-dims mismatch: forest stamp is {list(recorded_active_dims)}, but "
            f"saved config declares {list(config.rf.active_dims or [])}"
        )


def load_scoring_assets(
    encoder_path: str, rf_path: str, config_path: str, config: Config, *, strategy: Any = None
) -> ScoringAssets:
    """Load the encoder, the forest and its calibrator when active, for the production encode path.

    Raises FileNotFoundError when an artifact file is missing. Raises ValueError when the RF
    layout disagrees with the config or the calibrator is unreadable, invalid, or has the wrong
    method for the saved config.
    """
    import tensorflow as tf  # noqa: PLC0415

    # Importing the models package registers the serialized Sampling layer before keras load.
    from aetherscan import models as aetherscan_models  # noqa: PLC0415
    from aetherscan.inference import (  # noqa: PLC0415
        InferencePipeline,
        _derive_encode_model,
        load_probability_calibrator,
    )

    missing = [path for path in (encoder_path, rf_path, config_path) if not os.path.isfile(path)]
    if missing:
        raise FileNotFoundError(f"Artifact file(s) not found: {missing}")

    from aetherscan.seeding import seed_tensorflow  # noqa: PLC0415

    seed_tensorflow(config.reproducibility.seed, config.reproducibility.tf_deterministic_ops, 1)
    if strategy is None:
        strategy = tf.distribute.get_strategy()
    with strategy.scope():
        encoder = tf.keras.models.load_model(encoder_path)
        encode_model = _derive_encode_model(encoder)

    # Build only the attributes used by _distributed_encode. Calling InferencePipeline's
    # constructor would initialize the DB and reference-cloud state, which this read-only
    # utility deliberately excludes. The unmodified production encoder method still owns
    # bucketing, replica distribution, padding, and output ordering.
    encoder_runner = InferencePipeline.__new__(InferencePipeline)
    encoder_runner.config = config
    encoder_runner.strategy = strategy
    encoder_runner.num_replicas = strategy.num_replicas_in_sync
    encoder_runner.encoder = encoder
    encoder_runner._encode_model = encode_model
    encoder_runner.latent_dim = config.beta_vae.latent_dim
    encoder_runner.num_observations = config.data.num_observations
    encoder_runner.per_replica_inf_batch_size = config.inference.per_replica_batch_size
    encoder_runner._encode_step = None

    rf_model = aetherscan_models.RandomForestModel()
    rf_model.load(rf_path)
    _validate_rf_layout(rf_model, config)

    return ScoringAssets(
        encoder_runner=encoder_runner,
        rf_model=rf_model,
        calibrator=load_probability_calibrator(rf_path, config),
    )


def score_prepared_stamps(
    stamps: NDArray[Any],
    starts: list[int],
    assets: ScoringAssets,
    config: Config,
    h5_paths: list[str],
    *,
    force_mc: bool = False,
) -> tuple[StampScores, NDArray[Any]]:
    """Score normalized stamps under the production cadence/start identities."""
    import numpy as np  # noqa: PLC0415

    from aetherscan.inference import _above_threshold, score_stamps  # noqa: PLC0415
    from aetherscan.models import prepare_latent_features  # noqa: PLC0415
    from aetherscan.seeding import cadence_content_key, seed_tensorflow  # noqa: PLC0415

    num_observations = config.data.num_observations
    cadence_key = cadence_content_key(h5_paths)
    seed_tensorflow(config.reproducibility.seed, False, 1, cadence_key)
    z_mean, z_log_var = assets.encoder_runner._distributed_encode(stamps)
    identities = np.asarray([(cadence_key, start) for start in starts], dtype=np.uint64)
    scores = score_stamps(
        config,
        assets.rf_model,
        assets.calibrator,
        prepare_latent_features(z_mean, num_observations, dtype=np.float32),
        prepare_latent_features(z_log_var, num_observations, dtype=np.float32),
        identities,
        force_mc=force_mc,
    )
    mc_pass = _above_threshold(scores.mc_mean, config.inference.classification_threshold)
    return scores, mc_pass


def score_locations(
    results: list[ProbeResult], assets: ScoringAssets, config: Config, h5_paths: list[str]
) -> None:
    """Score a location identically alone or with other locations in the same probe."""
    import numpy as np  # noqa: PLC0415

    unscorable = [index for index, result in enumerate(results) if result.normalized_stamp is None]
    if unscorable:
        raise ValueError(
            f"score_locations requires a normalized stamp; results {unscorable} have none"
        )
    scores, mc_pass = score_prepared_stamps(
        np.stack([result.normalized_stamp for result in results]),
        [result.stamp_start_bin for result in results],
        assets,
        config,
        h5_paths,
        force_mc=True,
    )
    for index, result in enumerate(results):
        result.raw_rf_probability = float(scores.raw[index])
        result.screening_probability = float(scores.screening[index])
        result.screen_pass = bool(scores.screened[index])
        result.mc_mean = float(scores.mc_mean[index])
        result.mc_std = float(scores.mc_std[index])
        result.mc_pass = bool(mc_pass[index])
        result.decision_probability = float(scores.decision[index])
        result.is_candidate = bool(scores.candidates[index])
