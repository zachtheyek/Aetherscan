# TODO: add logging to background loading & downsampling
# TODO: update docstring once preprocessing.py complete
"""
Data preprocessing for Aetherscan Pipeline
Handles data loading, downsampling, log-normalization for both training & inference
Uses multiprocessing and shared memory to process data in parallel
"""

from __future__ import annotations

import contextlib
import csv
import functools
import gc
import hashlib
import json
import logging
import math
import os
import re
import signal
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from multiprocessing.pool import Pool
from multiprocessing.shared_memory import SharedMemory
from threading import Lock

import h5py

# NOTE: come back to this later (why noqa: F401? what's the difference between h5py & hdf5plugin?)
import hdf5plugin  # noqa: F401  # registers bitshuffle codec with h5py at import time
import numpy as np
from scipy import interpolate, stats
from skimage.transform import downscale_local_mean

from aetherscan import tile_grid
from aetherscan.benchmark import stage_timer
from aetherscan.config import get_config
from aetherscan.db import get_db, get_machine_name
from aetherscan.db.db import DatabaseWriteError
from aetherscan.display_tag import display_tag
from aetherscan.logger import init_worker_logging
from aetherscan.manager import get_manager
from aetherscan.manager.manager import raise_if_shutdown_requested
from aetherscan.normalization import normalize_for_inference
from aetherscan.owned_tmp import owned_tmp_path, sweep_abandoned_tmps
from aetherscan.pfb import (
    edge_mid_band_slices,
    ensure_pfb_response,
    equalize_passband,
    gen_coarse_channel_response,
)
from aetherscan.receiver_bands import (
    band_label,
    extent_skipped,
    region_record,
    region_record_matches,
    skipped_index_intervals,
    unknown_band_message,
)
from aetherscan.run_state import inference_config_fingerprint, preprocessing_config_fingerprint

logger = logging.getLogger(__name__)

# NOTE: find a way to avoid using global refs (store under manager.py maybe?)
# NOTE: is there any room to use asyncio & load all chunks simultaneously?
# Global variable to store chunk data for multiprocessing workers
# This avoids serialization overhead when passing data between workers
_GLOBAL_SHM = None
_GLOBAL_CHUNK_DATA = None
_GLOBAL_SHAPE = None
_GLOBAL_DTYPE = None

# PFB static-response sanity check: warn when the median flattened (divided-by-H) edge/mid
# power ratio deviates from 1.0 by more than this. ~0.10 is a provisional threshold — the
# residual still carries the analog-frontend tilt, whose legitimate baseline is only fixed by
# the deferred pfb_taps-vs-backend characterization — so the warning stays informational
# (#180 bounds the response-model error itself at ~1e-5, so H is not the confounder).
_PFB_RESIDUAL_FLATNESS_TOL = 0.10
# Fixed log-spaced bin edges for the energy-detection statistic summary histograms
# accumulated by _energy_detect_channel_worker. The edges are identical for every channel /
# file / cadence, so per-channel counts combine by plain addition; the range spans sub-noise
# k2 values (~1e-3) through extreme RFI statistics (~1e9) at 10 bins per decade. Consumed by
# inference_viz.plot_ed_stat_distributions via each cadence's metadata JSON.
ED_STAT_HIST_EDGES = np.logspace(-3.0, 9.0, 121)
# Coarse channels sampled (evenly across the band) by the opt-in bandpass overlay debug plot.
_BANDPASS_SAMPLE_CHANNELS = 3
# The PFB static-response sanity check samples more channels and takes a median (not a mean),
# so a single RFI-heavy channel doesn't skew the statistic.
_PFB_MISMATCH_SAMPLE_CHANNELS = 9
# Target bin count for _decimate_for_plot: spectrum lines in the bandpass debug/viz figures
# are reduced to at most 2 * this many points (a min/max pair per bin) before plotting.
_PLOT_MAX_POINTS_PER_LINE = 4096
# HDF5 chunk-cache sizing for read paths that revisit chunks (stamp extraction, the PFB
# residual check). h5py's default cache is 1 MiB — smaller than one decompressed bitshuffle
# chunk at BL scale (~4 MiB for (1, 1, 1048576) float32), and HDF5 never caches a chunk
# larger than the cache, so every access re-decompresses from scratch. _chunk_cache_kwargs
# sizes the cache from the file's actual chunk layout: 4 chunk-column time-stripes resident,
# capped here. rdcc_nslots is a prime ~100x the resident-chunk count (HDF5 guidance);
# rdcc_w0=0 evicts fully-read chunks first, matching the monotonic start-sorted read order.
_CHUNK_CACHE_STRIPES = 4
_CHUNK_CACHE_MAX_NBYTES = 512 * 1024**2
_CHUNK_CACHE_NSLOTS = 10007
# Stamp-extraction task granularity: target this many tasks per pool worker. At 1 task per
# worker (the old ceil(n_processes / n_files) split -> 36 near-equal tasks on 32 workers)
# the stage quantizes to two waves — a full wave plus a small remainder wave that idles
# ~44% of worker-seconds. ~4 tasks/worker keeps the tail to ~1/4 of one task length while
# each task still spans enough contiguous sorted stamps for chunk-cache reuse to pay.
_EXTRACT_TASKS_PER_WORKER = 4
# Cap on one coalesced extraction read (#301): overlapping/abutting stamp windows (the
# overlap_search triplets abut at offset stamp_width // 2) are fetched as ONE wide h5
# read and sliced, instead of re-reading the shared span per stamp. 2**20 bins bounds the
# wide float32 buffer at ~64 MiB per worker (16 time rows) even across an RFI comb whose
# windows chain for a whole coarse channel.
_COALESCE_MAX_BINS = 2**20
# Fixed per-cadence bin count for the pre-binned hit-frequency histograms stored in the
# metadata sidecar (#301): the raw per-hit frequency lists ran ~19 MB of JSON on an
# RFI-dense cadence (~117 GB over the full catalog) and forced the viz suite to hold every
# cadence's floats in RAM. 8192 bins over the file band keeps the rebinned hit-spectrum
# figure visually identical (fine-bin width ≪ the figure's global bin width) at ~20-50 KB.
_HIT_HIST_BINS = 8192
# Decimation budget for the bandpass envelopes persisted per cadence (#301): the viz
# figure renders ~2,100 px wide, so 1,024 min/max pairs per line lose nothing visually,
# and the stored envelopes spare the figure its ~114 s of cold /datag channel re-reads.
_ENVELOPE_MAX_POINTS = 1024


def _chunk_cache_kwargs(h5_path: str, time_bins: int) -> dict:
    """
    h5py.File open kwargs sizing the HDF5 chunk cache to the file's actual chunk layout.

    Reads the 'data' dataset's chunk shape and returns {rdcc_nbytes, rdcc_nslots, rdcc_w0}
    sized to hold _CHUNK_CACHE_STRIPES full chunk-column time-stripes (the set of chunks one
    stamp read touches is ceil(time_bins / chunk_time) chunks per column). Returns {} — the
    h5py defaults — for contiguous datasets, layouts the default cache already covers, or any
    inspection failure, so callers degrade gracefully on non-BL chunk layouts.
    """
    try:
        with h5py.File(h5_path, "r") as hf:
            dset = hf["data"]
            chunks = dset.chunks
            if not chunks:
                return {}
            chunk_nbytes = int(np.prod(chunks)) * dset.dtype.itemsize
    except Exception as e:
        logger.warning(f"Could not inspect chunk layout of {h5_path} ({e}); using default cache")
        return {}

    stripe_nbytes = math.ceil(time_bins / chunks[0]) * chunk_nbytes
    rdcc_nbytes = min(_CHUNK_CACHE_STRIPES * stripe_nbytes, _CHUNK_CACHE_MAX_NBYTES)
    if rdcc_nbytes <= 1024**2:
        return {}
    return {"rdcc_nbytes": rdcc_nbytes, "rdcc_nslots": _CHUNK_CACHE_NSLOTS, "rdcc_w0": 0.0}


def _init_worker(shm_name, shape, dtype):
    """
    Worker pool initializer: attach to the named shared-memory block and set up logging.

    Passing the shm_name/shape/dtype through the pool initializer (rather than per-task args)
    avoids re-serializing the whole array on every map() call. The worker takes SIGTERM with
    the default action (see below); its mapping of the shared memory goes with the process, and
    the main process is responsible for unlinking the shared memory afterwards (handled by
    ResourceManager).
    """
    global _GLOBAL_SHM, _GLOBAL_CHUNK_DATA, _GLOBAL_SHAPE, _GLOBAL_DTYPE

    # Initialize worker logging
    init_worker_logging()

    # Attach to existing shared memory block
    _GLOBAL_SHM = SharedMemory(name=shm_name)

    # Ignore SIGINT (Ctrl+C) in workers - let manager from parent handle cleanup coordination
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    # SIGTERM keeps its default action, set explicitly because a forked worker inherits its
    # parent's Python-level handler. A handler written in Python only runs when the main
    # thread returns to the interpreter, and a worker waiting for the task queue's lock
    # (SemLock.acquire, asleep in sem_wait) looks at signals only if that call is
    # interrupted: a SIGTERM that lands just before the thread goes to sleep is recorded and
    # never acted on, and Pool.terminate() then joins that worker for good (#524, measured:
    # 2 of 1,500 shutdowns). With the default action the kernel ends the worker whatever it
    # is doing. Nothing is lost: the mapping and the descriptor of the shared memory go with
    # the process, and only its creator unlinks it.
    signal.signal(signal.SIGTERM, signal.SIG_DFL)

    # Create numpy array view of shared memory (no copy!)
    _GLOBAL_CHUNK_DATA = np.ndarray(shape, dtype=dtype, buffer=_GLOBAL_SHM.buf)
    _GLOBAL_SHAPE = shape
    _GLOBAL_DTYPE = dtype


def _init_plain_worker():
    """
    Set up logging and signal handling for energy detection, stamp extraction, and tile reads.
    Ignore SIGINT so the parent's ResourceManager coordinates shutdown. Restore default
    SIGTERM so forked workers terminate even when they inherit the parent's handler.
    Tile workers then attach shared buffers owned and unlinked by the main process.
    """
    signal.signal(signal.SIGUSR2, signal.SIG_IGN)
    init_worker_logging()
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    # Marks this process as a pool worker: gates the per-worker h5 handle cache, which must
    # never engage on the parent's (multi-threaded) sequential path — see _cached_h5_file
    global _IN_POOL_WORKER
    _IN_POOL_WORKER = True


def _format_array_size(nbytes: int) -> str:
    """Adaptive array-size label (#398): MB below 0.1 GB so small-but-real arrays never
    print as 0.0, GB above so RFI-dense monsters stay readable at a glance."""
    if nbytes < 1e8:
        return f"{nbytes / 1e6:.1f} MB"
    return f"{nbytes / 1e9:.2f} GB"


def _downsample_cadence(cadence, downsample_factor: int, final_width: int):
    """
    Downsample one cadence's 6 observations, or return None for an invalid cadence
    (NaN/Inf, non-positive max, or any negative value — power spectra are non-negative by
    construction, and a negative value would log-norm to NaN downstream, #400). Pure function of its arguments — the thread-safe core
    shared by the pool worker (which resolves its cadence from _GLOBAL_CHUNK_DATA) and the
    sequential path (which passes the row directly, so it never touches the module global
    and stays safe on the multi-threaded prefetch side — #298 review note).
    """
    # Skip invalid cadences
    if (
        np.any(np.isnan(cadence))
        or np.any(np.isinf(cadence))
        or np.max(cadence) <= 0
        or np.min(cadence) < 0
    ):
        return None

    # Downsample each observation separately
    downsampled_cadence = np.zeros((6, 16, final_width), dtype=np.float32)

    for obs_idx in range(6):
        downsampled_cadence[obs_idx] = downscale_local_mean(
            cadence[obs_idx], (1, downsample_factor)
        ).astype(np.float32)

    return downsampled_cadence


# NOTE: come back to this later
def _downsample_worker(args):
    """
    Downsample one cadence's 6 observations in parallel.

    args is a (cadence_idx, downsample_factor, final_width) tuple — the cadence itself is
    pulled from _GLOBAL_CHUNK_DATA to avoid pickling it across the pool boundary. Returns the
    downsampled cadence of shape (6, 16, final_width), or None if the source cadence contained
    NaN/Inf, had non-positive max, or carried any negative value (treated as invalid, #400).
    """
    cadence_idx, downsample_factor, final_width = args

    if _GLOBAL_CHUNK_DATA is None:
        logger.warning("No global chunk data available")
        return None

    return _downsample_cadence(_GLOBAL_CHUNK_DATA[cadence_idx], downsample_factor, final_width)


def _lognorm_worker(args: tuple[int, str]) -> np.ndarray | None:
    """
    Log-normalize one already-downsampled cadence in parallel.

    Counterpart to _downsample_worker for stamps that were downsampled at extraction time
    (see _extract_stamps_worker): the stored .npy is already at final width, so loading only
    needs normalization. Args carries the cadence index and normalization mode. The cadence
    itself is pulled from _GLOBAL_CHUNK_DATA to avoid pickling it across the pool boundary.
    Returns a normalized float32 cadence of shape (6, time_bins, final_width), or None if the
    source cadence contained NaN/Inf, had non-positive max, or carried any negative value
    (treated as invalid, matching _downsample_worker; the negative clause is #400's
    NaN-poisoning guard, load-bearing like _log_norm_chunk_vectorized's).
    """
    cadence_idx, normalization = args

    if _GLOBAL_CHUNK_DATA is None:
        logger.warning("No global chunk data available")
        return None

    cadence = _GLOBAL_CHUNK_DATA[cadence_idx]

    # Skip invalid cadences (same validity rule as _downsample_worker)
    if (
        np.any(np.isnan(cadence))
        or np.any(np.isinf(cadence))
        or np.max(cadence) <= 0
        or np.min(cadence) < 0
    ):
        return None

    return normalize_for_inference(normalization, cadence)


def _log_norm_chunk_vectorized(
    chunk: np.ndarray, normalization: str
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize valid stamps in one batch, pinned bit for bit against
    `_lognorm_worker` by `TestLogNormChunkVectorized` under the legacy mode and by
    `test_generator_and_all_inference_paths` for every mode.

    The negative-value rule (#400) is load-bearing in both paths. A pixel below the
    log epsilon's negative bound becomes NaN, and observation_robust_log's median
    propagates that NaN to its entire observation.
    """
    reduce_axes = (1, 2, 3)
    finite = np.isfinite(chunk).all(axis=reduce_axes)
    maxes = chunk.max(axis=reduce_axes)
    mins = chunk.min(axis=reduce_axes)
    with np.errstate(invalid="ignore"):
        valid = finite & (maxes > 0) & (mins >= 0)

    # Advanced indexing yields a fresh array safe for in-place normalization.
    return normalize_for_inference(normalization, chunk[valid], inplace=True), valid


# NOTE: come back to this later (mirrors preprocess_fine.py:72-75 from the reference implementation)
def _remove_dc_spike(
    block_data: np.ndarray, coarse_channel_width: int, n_coarse_channels: int
) -> None:
    """
    Interpolate over the 2-bin DC spike at the center of each coarse channel, in place.

    block_data has shape (time_bins, n_coarse_channels * coarse_channel_width); the channel
    layout is contiguous so the spike sits at i * coarse_channel_width + coarse_channel_width//2
    for each i.
    """
    half_chan = coarse_channel_width // 2
    for i in range(n_coarse_channels):
        dc_ind = i * coarse_channel_width + half_chan
        # The two replacements are asymmetric on purpose: dc_ind pulls from
        # (+1, -3) and dc_ind-1 from (+2, -2). This matches the reference
        # implementation byte-for-byte (FX196/SETI-Energy-Detection
        # preprocess_fine.py:72-75) — the bins immediately around the spike
        # are themselves contaminated, so the offsets reach across the spike
        # to clean neighbors on both sides.
        block_data[:, dc_ind] = (block_data[:, dc_ind + 1] + block_data[:, dc_ind - 3]) / 2
        block_data[:, dc_ind - 1] = (block_data[:, dc_ind + 2] + block_data[:, dc_ind - 2]) / 2


# NOTE: come back to this later (mirrors utils.py:17-22 from the reference implementation.)
def _fit_channel_bandpass(
    integrated_channel: np.ndarray, channel_width: int, spl_order: int
) -> np.ndarray:
    """
    Fit a spline bandpass to a time-integrated coarse channel and evaluate it at every bin.

    integrated_channel is a 1-D array of shape (channel_width,). spl_order controls the number
    of interior knots (higher = finer fit). Returns the per-bin bandpass fit of the same shape.
    """
    x = np.arange(channel_width)
    # Interior knots must lie strictly inside (x[0], x[-1]); knots[1:] drops the
    # leading 0, which satisfies that constraint for the default config
    # (channel_width=1048576, spl_order=16). A pathological config with very
    # small channel_width relative to spl_order could produce a knots array
    # that violates the constraint — splrep would raise then. The defaults
    # used in InferenceConfig are safe.
    knots = np.arange(0, channel_width, channel_width // spl_order + 1)
    spl = interpolate.splrep(x, integrated_channel, t=knots[1:])
    return interpolate.splev(x, spl)


def _spline_flatten_bandpass(channel: np.ndarray, spl_order: int) -> np.ndarray:
    """
    Spline bandpass flattener (--bandpass-method spline): fit a spline to the time-integrated
    coarse channel and subtract it from every time row. channel has shape
    (time_bins, coarse_channel_width); returns the float64 residuals of the same shape.

    Bandpass flattening is a pluggable stage: _process_cadence obtains a picklable callable via
    DataPreprocessor._get_bandpass_flattener() and ships it to the pool workers, so a flattener
    only needs to be a module-level function with the same (channel) -> flattened contract
    (see _pfb_flatten_bandpass for the other implementation).
    """
    integrated_channel = np.mean(channel, axis=0)
    fit = _fit_channel_bandpass(integrated_channel, channel.shape[1], spl_order)
    return channel - fit


# maxsize=4 bounds memory if a long-lived worker sees several response paths (unlikely in
# production — one per run — but plausible across a long test session).
@functools.lru_cache(maxsize=4)
def _load_pfb_response(response_path: str) -> np.ndarray:
    """
    Load (and per-process cache) a PFB passband response written by
    DataPreprocessor._ensure_pfb_response_file. The array is marked read-only because the
    cache shares it across every call in the process.
    """
    response = np.load(response_path)
    response.setflags(write=False)
    return response


def _flattened_edge_mid_ratio_banded(
    h5_path: str,
    channel_index: int,
    response: np.ndarray,
    width: int,
    time_bins: int,
    open_kwargs: dict | None = None,
) -> float:
    """
    Edge/mid power ratio of one coarse channel AFTER flattening by the static response H.

    Reads only the bands edge_mid_power_ratio actually evaluates (edge_mid_band_slices:
    the outermost width // 16 bins each side plus a central band of the same width) as
    native float32 and time-integrates each immediately — ~10x less I/O than the
    full-channel float64 read of _read_despiked_channel, and no fp64 blowup, which is what
    keeps the per-file sanity check cheap at GBT scale. The DC spike (2 bins at
    width // 2) sits inside the mid band; its interpolation (_remove_dc_spike) is linear,
    so it commutes with the time mean and is replicated on the integrated slice. Matches
    edge_mid_power_ratio(equalize_passband(channel, response).mean(axis=0)) on the
    despiked full read, up to float32-read rounding (pinned by a unit test).

    Module-level (not a DataPreprocessor method) so the pool-side _pfb_ratio_worker can
    share the exact same body (#298 I6) — both venues must produce identical ratios.
    """
    start = channel_index * width
    left, mid, right = edge_mid_band_slices(width)
    # Widen the mid slice so the DC-spike interpolation sources (up to 3 bins around
    # width // 2, see _remove_dc_spike) are always present. The min(width) bound is
    # defensive documentation: at any real width the center+3 widening cannot reach the
    # channel end (mid.stop < width for width >= 16), so the clamp never bites in practice.
    lo = max(0, min(mid.start, width // 2 - 3))
    hi = min(width, max(mid.stop, width // 2 + 3))
    # The three band reads all live in the same chunk-column stripe; a sized chunk cache
    # (computed once per file by the caller) decompresses each chunk once instead of once
    # per band read.
    with h5py.File(h5_path, "r", **(open_kwargs or {})) as hf:
        data = hf["data"]
        left_int = data[:time_bins, 0, start + left.start : start + left.stop].mean(axis=0)
        right_int = data[:time_bins, 0, start + right.start : start + right.stop].mean(axis=0)
        mid_int = data[:time_bins, 0, start + lo : start + hi].mean(axis=0)
    dc = width // 2 - lo
    mid_int[dc] = (mid_int[dc + 1] + mid_int[dc - 3]) / 2
    mid_int[dc - 1] = (mid_int[dc + 2] + mid_int[dc - 2]) / 2
    mid_int = mid_int[mid.start - lo : mid.stop - lo]

    # Same divide-by-H (with equalize_passband's defensive floor) as the real flattener;
    # per-bin division commutes with the time mean, so integrating first is equivalent.
    floor = np.maximum(response, 1e-10)
    edge = 0.5 * (float((left_int / floor[left]).mean()) + float((right_int / floor[right]).mean()))
    return edge / float((mid_int / floor[mid]).mean())


def _pfb_ratio_worker(args: tuple) -> float:
    """
    Pool worker for the PFB residual-flatness check (#298 I6): one sampled channel's
    flattened edge/mid power ratio. The static response arrives as its content-addressed
    sidecar PATH — _load_pfb_response caches the ~8 MB array per worker process, and the
    sidecar was np.array_equal-verified against the generated response in the parent, so
    pool-side ratios are bit-identical to the old parent-side computation.
    """
    h5_path, channel_index, width, time_bins, response_path, open_kwargs = args
    return _flattened_edge_mid_ratio_banded(
        h5_path, channel_index, _load_pfb_response(response_path), width, time_bins, open_kwargs
    )


def _pfb_flatten_bandpass(channel: np.ndarray, response_path: str) -> np.ndarray:
    """
    PFB static-equalization bandpass flattener (--bandpass-method pfb, the default): divide the
    channel by the instrument's precomputed polyphase-filterbank passband response instead of
    fitting a spline per channel per file. channel has shape (time_bins, coarse_channel_width);
    returns the equalized float64 channel of the same shape.

    The response is computed ONCE, in the parent process, and shipped to pool workers as the
    path of a small sidecar .npy (see _ensure_pfb_response_file) rather than as generation
    parameters: at GBT scale, generating the response is an ~n_chans-point FFT with a
    tens-of-GB transient, and every pool worker running that concurrently on its first task
    would exhaust the node's memory. Workers just read the ~8 MB file, cached per process by
    _load_pfb_response.

    # NOTE: the spline path *subtracts* its fit while this path *divides* by H, so equalized
    # channels keep their DC offset and a bin-dependent scale. That asymmetry is fine for
    # detection: the D'Agostino-Pearson normality statistic is built from skewness and
    # kurtosis, which are central moments (location cancels) normalized by powers of the
    # variance (scale cancels), so flattening the bandpass *shape* is all that matters.
    # The spline-vs-PFB detection comparison in the PR body is the empirical arbiter.
    """
    return equalize_passband(channel, _load_pfb_response(response_path))


def _decimate_for_plot(
    y: np.ndarray, max_points: int = _PLOT_MAX_POINTS_PER_LINE
) -> tuple[np.ndarray, np.ndarray]:
    """
    Reduce a long 1-D line to at most 2 * max_points (x, y) points for plotting, via a per-bin
    min/max envelope: each of max_points equal bins contributes its extremes at their true
    indices, so narrowband features (RFI spikes, hits) survive where a plain stride would
    usually miss them. At GBT scale this turns each ~1M-point matplotlib line in the bandpass
    figures into ~8k points. Returns (x_indices, values); inputs already at or below the
    budget pass through unchanged. Unpack into ax.plot(*_decimate_for_plot(y), ...).
    """
    y = np.asarray(y)
    n = y.shape[0]
    if n <= 2 * max_points:
        return np.arange(n), y
    bin_size = -(-n // max_points)  # ceil division
    # Edge-pad the tail bin; padded positions duplicate y[-1], and any argmin/argmax landing
    # there is clipped back to n - 1 below, so no synthetic value can be selected.
    padded = np.pad(y, (0, bin_size * max_points - n), mode="edge")
    binned = padded.reshape(max_points, bin_size)
    offsets = np.arange(max_points) * bin_size
    pairs = np.stack([offsets + binned.argmin(axis=1), offsets + binned.argmax(axis=1)], axis=1)
    # np.unique dedupes + keeps ascending order: a constant-valued bin has argmin==argmax, which
    # would otherwise emit the same (idx, y) point twice; deduping halves those bins for free.
    idx = np.unique(np.minimum(np.sort(pairs, axis=1).reshape(-1), n - 1))
    return idx, y[idx]


def detection_window_count(width: int, window_size: int, step_size: int) -> int:
    """Number of detection windows in a coarse channel of `width` fine channels: the
    historical loop `range(0, width - window_size, step_size)`. A window that would end
    exactly at the channel's last bin is not one of them."""
    return len(range(0, width - window_size, step_size))


def _sliding_normality_k2(channel: np.ndarray, window_size: int, step_size: int) -> np.ndarray:
    """
    D'Agostino-Pearson normality statistic (k2) for every sliding window across one coarse
    channel, computed in closed form from per-block power sums instead of a per-window Python
    loop over scipy.stats.normaltest (which was the #1 cost of inference preprocessing).

    channel has shape (time_bins, width). Window j covers columns
    [j*step_size, j*step_size + window_size) — the same windows as the historical loop
    `range(0, width - window_size, step_size)` — and each window's sample is the flattened
    (time_bins, window_size) slice, so n = time_bins * window_size is constant across windows.
    Returns a float64 array of shape (n_windows,) whose entries match
    `scipy.stats.normaltest(window.flatten()).statistic` (unit tests pin the equivalence to
    rtol=1e-9); windows with zero variance yield NaN, matching scipy's behavior of returning
    NaN rather than a spurious statistic.

    Derivation: normaltest = skewtest.Z**2 + kurtosistest.Z**2 where both Z transforms are
    elementwise closed forms in (n, m2, m3, m4). The central moments come from per-block raw
    power sums S1..S4 accumulated in float64: blocks are sized so that every window is an
    exact run of adjacent blocks (block = step_size when step divides window — the fast
    path — else gcd(window, step)), window sums are length-(window//block) moving sums over
    the block sums, and m2/m3/m4 follow from the standard raw-to-central-moment identities.
    Raw-moment differencing loses precision when |mean| >> std, so the channel mean is
    subtracted up front (central moments are shift-invariant); bandpass-subtracted residuals
    are near-zero-mean anyway, and the rtol=1e-9 unit-test gate is the arbiter.
    """
    time_bins, width = channel.shape
    n = time_bins * window_size  # samples per window (scalar across all windows)
    if n < 8:
        # Mirror scipy.stats.skewtest's minimum-sample requirement
        raise ValueError(f"normality test requires >= 8 samples per window, got {n}")
    n_windows = detection_window_count(width, window_size, step_size)
    if n_windows <= 0:
        return np.empty(0, dtype=np.float64)

    # astype always copies, so the in-place shift below can't mutate the caller's array.
    # Shift-invariance guard: subtracting the channel mean leaves every central moment
    # mathematically unchanged while keeping the S2/n - mean**2 style differencing below
    # well conditioned even when the residuals carry a DC offset.
    data = channel.astype(np.float64)
    data -= data.mean()

    # Per-column power sums over the time axis, accumulated row by row so temporaries stay at
    # (width,) rather than (time_bins, width) x 3.
    # NOTE: the Python-level loop over time_bins rows is deliberate — it caps peak memory at a
    # few (width,) float64 vectors per worker. With the default time_bins=16 the loop overhead
    # is negligible; if time_bins ever grows large, vectorize via (channel**k).sum(axis=0).
    p1 = np.zeros(width, dtype=np.float64)
    p2 = np.zeros(width, dtype=np.float64)
    p3 = np.zeros(width, dtype=np.float64)
    p4 = np.zeros(width, dtype=np.float64)
    for t in range(time_bins):
        row = data[t]
        row2 = row * row
        p1 += row
        p2 += row2
        p3 += row2 * row
        p4 += row2 * row2

    # Aggregate columns into block sums. The fast path (step divides window — the default
    # config: window 256, step 128) uses step-sized blocks; the general path falls back to
    # gcd-sized blocks so windows are still exact runs of adjacent blocks.
    block = step_size if window_size % step_size == 0 else math.gcd(window_size, step_size)
    edges = np.arange(0, width, block)
    blocks_per_window = window_size // block
    blocks_per_step = step_size // block
    # When block does not divide width (non-power-of-2 geometries), np.add.reduceat emits a
    # short trailing block spanning the ragged tail [edges[-1], width). No in-range window ever
    # reaches it — every window ends at a multiple of block that is < width, hence <= edges[-1]
    # — but drop it explicitly so a partial sum can never leak into a window and silently
    # corrupt k2. width // block == number of full blocks (== len(edges) when block divides
    # width, so this is a no-op there); slicing to it keeps every window sum exact.
    n_full_blocks = width // block

    def _window_sums(col_sums: np.ndarray) -> np.ndarray:
        block_sums = np.add.reduceat(col_sums, edges)[:n_full_blocks]
        # Moving sum of blocks_per_window adjacent blocks, sampled every blocks_per_step
        # blocks — one entry per window, no long cumulative accumulation (precision).
        view = np.lib.stride_tricks.sliding_window_view(block_sums, blocks_per_window)
        return view[::blocks_per_step].sum(axis=-1)[:n_windows]

    s1 = _window_sums(p1)
    s2 = _window_sums(p2)
    s3 = _window_sums(p3)
    s4 = _window_sums(p4)

    # Raw power sums -> central moments (float64 throughout)
    mean = s1 / n
    m2 = s2 / n - mean**2
    m3 = s3 / n - 3.0 * mean * (s2 / n) + 2.0 * mean**3
    m4 = s4 / n - 4.0 * mean * (s3 / n) + 6.0 * mean**2 * (s2 / n) - 3.0 * mean**4

    # Z transforms transcribed from scipy.stats._stats_py::skewtest / kurtosistest with
    # scalar n, so every n-dependent constant is computed once. Variable names follow scipy.
    with np.errstate(all="ignore"):
        # Zero-variance windows can't support either test; scipy returns NaN there (and a
        # tiny negative m2 from float cancellation would otherwise fabricate a huge k2).
        degenerate = m2 <= 0.0
        m2 = np.where(degenerate, np.nan, m2)

        # --- skewtest: Z1 from g1 = m3 / m2**1.5
        b2 = m3 / m2**1.5
        y = b2 * math.sqrt(((n + 1) * (n + 3)) / (6.0 * (n - 2)))
        beta2 = (
            3.0
            * (n**2 + 27 * n - 70)
            * (n + 1)
            * (n + 3)
            / ((n - 2.0) * (n + 5) * (n + 7) * (n + 9))
        )
        w2 = -1 + math.sqrt(2 * (beta2 - 1))
        delta = 1 / math.sqrt(0.5 * math.log(w2))
        alpha = math.sqrt(2.0 / (w2 - 1))
        y = np.where(y == 0, 1.0, y)
        z1 = delta * np.log(y / alpha + np.sqrt((y / alpha) ** 2 + 1))

        # --- kurtosistest: Z2 from b2 = m4 / m2**2
        b2k = m4 / m2**2
        e = 3.0 * (n - 1) / (n + 1)
        varb2 = 24.0 * n * (n - 2) * (n - 3) / ((n + 1) * (n + 1.0) * (n + 3) * (n + 5))
        x = (b2k - e) / math.sqrt(varb2)
        sqrtbeta1 = (
            6.0
            * (n * n - 5 * n + 2)
            / ((n + 7) * (n + 9))
            * math.sqrt((6.0 * (n + 3) * (n + 5)) / (n * (n - 2) * (n - 3)))
        )
        a = 6.0 + 8.0 / sqrtbeta1 * (2.0 / sqrtbeta1 + math.sqrt(1 + 4.0 / (sqrtbeta1**2)))
        term1 = 1 - 2 / (9.0 * a)
        denom = 1 + x * math.sqrt(2 / (a - 4.0))
        term2 = np.sign(denom) * np.where(
            denom == 0.0, np.nan, np.power((1 - 2.0 / a) / np.abs(denom), 1 / 3.0)
        )
        z2 = (term1 - term2) / math.sqrt(2 / (9.0 * a))

        k2 = z1 * z1 + z2 * z2

    return k2


# Per-worker cache of read-only h5py handles for the fused ED tasks (#298 rider): each
# worker used to open/close the same 3 ON files once per coarse channel — ~2,859
# open/close cycles per cadence against a network filesystem. Small LRU (the current
# cadence's ON files plus slack); read-only input files, so a held handle can never go
# stale, and handles die with the worker process. ED reads visit each chunk exactly once,
# so the h5py default chunk cache on these handles is irrelevant (extraction, which DOES
# revisit chunks, opens its own rdcc-sized handles — see _extract_stamps_worker).
# POOL WORKERS ONLY (_IN_POOL_WORKER, set by _init_plain_worker): in sequential mode the
# ED chain runs on the parent's prefetch thread(s), and h5py File objects must not be
# shared across threads — the sequential path keeps its per-call open/close.
_H5_HANDLE_CACHE: OrderedDict = OrderedDict()
_H5_HANDLE_CACHE_MAX = 4
_IN_POOL_WORKER = False


def _cached_h5_file(h5_path: str):
    handle = _H5_HANDLE_CACHE.get(h5_path)
    if handle is not None and handle.id.valid:
        _H5_HANDLE_CACHE.move_to_end(h5_path)
        return handle
    handle = h5py.File(h5_path, "r")
    _H5_HANDLE_CACHE[h5_path] = handle
    while len(_H5_HANDLE_CACHE) > _H5_HANDLE_CACHE_MAX:
        _, evicted = _H5_HANDLE_CACHE.popitem(last=False)
        with contextlib.suppress(Exception):
            evicted.close()
    return handle


def mask_skipped_windows(
    k2: np.ndarray,
    start: int,
    window_size: int,
    step_size: int,
    intervals: Sequence[tuple[int, int]],
) -> None:
    """Mask wholly skipped detection windows in place, preserving hit indices."""
    for low, high in intervals:
        first = max(0, -((start - low) // step_size))
        stop = (high - start - window_size + 1) // step_size + 1
        if first < stop:
            # NOTE: retain window indices for hit frequencies and mask the histogram too.
            k2[first:stop] = np.nan


def _energy_detect_channel_worker(args: tuple) -> tuple[list[tuple], np.ndarray, np.ndarray | None]:
    """
    Fused worker: run the complete energy-detection chain for one coarse channel — read the
    channel's h5 slice, remove the DC spike, flatten the bandpass, and threshold the vectorized
    normality statistic. Returns (hits, stat_hist, integrated): hits is a small list of
    (absolute_fine_channel_index, statistic, pvalue) tuples; stat_hist is the histogram of
    *all* finite window statistics (not just hits) over the fixed ED_STAT_HIST_EDGES bins, so
    the parent can cheaply accumulate the full per-file statistic distribution for the
    visualization suite; integrated is the despiked channel's time-integrated spectrum
    (float64, only when want_spectrum — the parent turns the few sampled channels' spectra
    into the persisted bandpass envelopes, #301, sparing the viz suite its cold h5 re-reads).
    The bulky (time_bins, coarse_channel_width) intermediates never leave
    the worker, so no shared memory or per-block parent arrays are needed.

    args is (h5_path, channel_index, coarse_channel_width, time_bins, bandpass_flatten,
    window_size, step_size, stat_threshold, want_spectrum, skipped_intervals).
    bandpass_flatten is a picklable callable (channel) -> residuals (see
    _spline_flatten_bandpass). skipped_intervals holds the inclusive fine-channel index runs
    of the receiver's skipped regions (empty: nothing is left out); a window that lies wholly
    inside one run is neither a hit nor counted in stat_hist. Each worker opens its own
    h5py.File since h5py file handles are fork-unsafe to share.
    """
    (
        h5_path,
        channel_index,
        coarse_channel_width,
        time_bins,
        bandpass_flatten,
        window_size,
        step_size,
        stat_threshold,
        want_spectrum,
        skipped_intervals,
    ) = args

    start = channel_index * coarse_channel_width
    end = (channel_index + 1) * coarse_channel_width
    if _IN_POOL_WORKER:
        channel = _cached_h5_file(h5_path)["data"][:time_bins, 0, start:end]
    else:
        # Sequential mode runs on the parent's prefetch thread(s) — h5py handles must not
        # be shared across threads, so keep the per-call open/close there
        with h5py.File(h5_path, "r") as hf:
            channel = hf["data"][:time_bins, 0, start:end]

    # In-place DC spike removal. The spike sits at the channel center and the interpolation
    # offsets reach at most ±3 bins around it (see _remove_dc_spike), so per-channel
    # processing touches exactly the same bins as the historical block-based path — the
    # offsets can never cross a coarse-channel boundary.
    _remove_dc_spike(channel, coarse_channel_width, 1)

    # float64 accumulation matches the viz path this replaces (_read_despiked_channel
    # casts to float64 before integrating); one mean over the already-resident channel.
    integrated = channel.mean(axis=0, dtype=np.float64) if want_spectrum else None

    residuals = bandpass_flatten(channel)

    k2 = _sliding_normality_k2(residuals, window_size, step_size)
    mask_skipped_windows(k2, start, window_size, step_size, skipped_intervals)

    # Summary histogram over all finite window statistics — a handful of numpy ops on ~1e4
    # values, negligible next to the k2 computation itself. Out-of-range values are clipped
    # onto the fixed edges so counts are never silently dropped.
    finite = k2[np.isfinite(k2)]
    stat_hist, _ = np.histogram(
        np.clip(finite, ED_STAT_HIST_EDGES[0], ED_STAT_HIST_EDGES[-1]), bins=ED_STAT_HIST_EDGES
    )

    return hits_from_k2(k2, start, step_size, stat_threshold), stat_hist, integrated


def hits_from_k2(
    k2: np.ndarray, start: int, step_size: int, stat_threshold: float
) -> list[tuple[int, float, float]]:
    """Convert above-threshold energy windows to production hit tuples."""
    hit_windows = np.nonzero(k2 > stat_threshold)[0]
    if hit_windows.size == 0:
        return []

    # p-values are only stored in metadata, so chi2.sf runs on the (small) hit subset only
    pvalues = stats.chi2.sf(k2[hit_windows], 2)
    return [
        (start + int(j) * step_size, float(k2[j]), float(p))
        for j, p in zip(hit_windows, pvalues, strict=True)
    ]


def stamp_starts_from_hits(
    merged_hits: list[tuple[int, float, float]],
    stamp_width: int,
    overlap_search: bool,
    overlap_fraction: float,
    n_chans: int,
) -> list[tuple[int, float, float]]:
    """Place in-bounds production stamps in extraction order."""
    # Build the stamp centers (optionally including overlap offsets)
    stamp_centers: list[tuple[int, float, float]] = []
    offsets = [0]
    if overlap_search:
        offset_mag = int(overlap_fraction * stamp_width)
        offsets = [-offset_mag, 0, offset_mag]

    half = stamp_width // 2
    for hit in merged_hits:
        abs_idx, stat, pval = hit
        for offset in offsets:
            center = abs_idx + offset
            start = center - half
            end = center + half
            if start < 0 or end > n_chans:
                continue
            stamp_centers.append((start, stat, pval))

    # Sort stamps by start index before extraction. With overlap_search the raw
    # order is hit-interleaved (hit1-off, hit1, hit1+off, hit2-off, ...), so
    # neighboring hits can produce out-of-order starts. Reads against
    # bitshuffle-compressed .h5 files are dominated by chunk decompression cost;
    # sequential start order gives the OS / hdf5 chunk cache a chance to reuse a
    # decompressed chunk across adjacent stamps instead of redecompressing it.
    stamp_centers.sort(key=lambda s: s[0])
    return stamp_centers


def filter_skipped_stamps(
    stamps: list[tuple[int, float, float]], stamp_width: int, intervals: Sequence[tuple[int, int]]
) -> list[tuple[int, float, float]]:
    """Keep stamps whose closed frequency extents are searchable, in extraction order."""
    if not intervals:
        return stamps
    return [
        stamp
        for stamp in stamps
        if not extent_skipped(intervals, stamp[0], stamp[0] + stamp_width - 1)
    ]


def _coalesce_stamp_groups(stamp_starts, stamp_width: int) -> list[list[int]]:
    """Group indices of start-sorted stamps whose read windows overlap or abut, so each
    group pays one wide h5 read (#301). A group is capped at _COALESCE_MAX_BINS total
    span to bound the wide buffer. Disjoint windows stay singleton groups — the read
    pattern is then exactly the historical per-stamp one."""
    if not len(stamp_starts):
        # Unreachable from the extract-task construction (chunks are never empty), but a
        # bare [0] seed group would index-error on any future empty caller
        return []
    groups: list[list[int]] = []
    current = [0]
    for i in range(1, len(stamp_starts)):
        fits = stamp_starts[i] + stamp_width - stamp_starts[current[0]] <= _COALESCE_MAX_BINS
        if stamp_starts[i] <= stamp_starts[current[-1]] + stamp_width and fits:
            current.append(i)
        else:
            groups.append(current)
            current = [i]
    groups.append(current)
    return groups


def _extract_stamps_worker(args: tuple) -> None:
    """Fill one (obs_file, stamp-range) slice of the memmap-backed cadence .npy.

    Each worker opens its own hdf5 handle and its own r+ view of the shared .npy, then
    copies a stamp_width-wide window (over the first `time_bins` rows, polarization 0) around
    each hit. Overlapping/abutting windows (the overlap_search triplets abut at offset
    stamp_width // 2) are fetched as one coalesced wide read and sliced per stamp —
    byte-identical values, ~one read instead of three over an RFI comb (#301). When
    downsample_factor > 1 each stamp is downsampled along frequency with
    downscale_local_mean before writing, so the memmap stores width
    stamp_width // downsample_factor — this is the same operation load_inference_data used to
    apply after the fact, moved to extraction time to cut storage by the same factor. Tasks
    address disjoint output regions — distinct obs_idx and/or non-overlapping stamp indices —
    so concurrent writes from the pool never collide. `stamp_starts` is the contiguous,
    start-sorted slice for this task; `base_idx` is its offset into the full stamp list so the
    worker writes to the correct absolute rows. `open_kwargs` is the chunk-cache sizing
    computed ONCE per obs file in the parent (#301 — each task used to re-open the file just
    to inspect its chunk layout; same hoist as the PFB-check tasks).

    NOTE: no out.flush() before the memmap closes (#301). flush() msync(MS_SYNC)s the ENTIRE
    multi-GB mapping once per task (~132 tasks/cadence), serializing writeback into worker
    time; closing the mapping leaves the dirty pages to the kernel's async writeback with
    identical read coherence (unified page cache). Crash durability is unchanged — the
    os.replace publication never fsynced the data pages anyway, and an unpublished tmp is
    re-extracted by design.
    """
    (
        npy_path,
        obs_idx,
        obs_h5,
        stamp_starts,
        base_idx,
        time_bins,
        stamp_width,
        downsample_factor,
        open_kwargs,
    ) = args
    out = np.lib.format.open_memmap(npy_path, mode="r+")
    try:
        # Chunk-cache sizing is what makes the caller's start-sorted stamp order pay off:
        # with the h5py default (1 MiB) a BL-scale bitshuffle chunk never fits, so every
        # stamp re-decompresses its full chunk stripe; sized from the actual layout, each
        # chunk decompresses once per task (see _chunk_cache_kwargs).
        with h5py.File(obs_h5, "r", **(open_kwargs or {})) as hf:
            dset = hf["data"]
            for group in _coalesce_stamp_groups(stamp_starts, stamp_width):
                group_start = stamp_starts[group[0]]
                group_end = stamp_starts[group[-1]] + stamp_width
                wide = dset[:time_bins, 0, group_start:group_end]
                for local_i in group:
                    offset = stamp_starts[local_i] - group_start
                    stamp = wide[:, offset : offset + stamp_width]
                    if downsample_factor > 1:
                        stamp = downscale_local_mean(stamp, (1, downsample_factor)).astype(
                            np.float32
                        )
                    out[base_idx + local_i, obs_idx] = stamp
    finally:
        del out


# NOTE: come back to this later
# def _drop_side_channels(
#     block_data: np.ndarray, side_channel_count: int, coarse_channel_width: int
# ) -> None:
#     """Zero out the leading/trailing side_channel_count coarse channels of a block.
#     Reserved for future use — leave as-is until the energy-profile criterion is defined."""
#     pass


@dataclass
class CadenceGroup:
    """One cadence's worth of observations grouped from a CSV."""

    key: tuple  # The group-by column values
    h5_paths: list[str]  # Observation .h5 paths, in row order
    csv_path: str  # Source CSV
    expected_obs: int
    is_valid: bool  # True iff len(h5_paths) == expected_obs


@dataclass(frozen=True)
class CadenceGeometry:
    """Resolved geometry in the first observation's frequency coordinates."""

    coarse_channel_width: int
    n_coarse_channels: int
    nchans: int
    fch1: float
    foff: float
    tsamp: float | None
    rows_available: tuple[int, ...]
    fch1_offsets_mhz: tuple[float, ...]
    width_disagreements: tuple[str, ...]
    nfpc_disagreements: tuple[str, ...]


class TileDirectoryError(ValueError):
    """An energy-detection run was given a directory that holds a tile-grid run's files."""


class CadenceSkipError(ValueError):
    """An expected preprocessing skip with a machine-readable reason."""

    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = reason


def read_observation_geometry(path: str) -> tuple[str, dict, tuple[int, ...]]:
    """Read an observation's header and shape without loading sample data."""
    with h5py.File(path, "r") as hf:
        data = hf.get("data")
        if not isinstance(data, h5py.Dataset) or data.shape is None:
            raise CadenceSkipError("invalid_observation", f"{path} has no usable 'data' dataset")
        return path, dict(data.attrs), data.shape


def _observation_file_stats(paths: list[str]) -> list[dict[str, int | float]]:
    return [{"size": stat.st_size, "mtime": stat.st_mtime} for stat in map(os.stat, paths)]


def observation_file_identities(paths: list[str]) -> list[list[int]]:
    return [[stat.st_ino, stat.st_size, stat.st_mtime_ns] for stat in map(os.stat, paths)]


def refusal_provenance_matches(paths: list[str], recorded_json: str | None) -> bool:
    """Confirm that a saved refusal describes the current, accessible observations."""
    if not recorded_json:
        return False
    try:
        recorded = json.loads(recorded_json)
        return (
            isinstance(recorded, dict)
            and recorded.get("h5_paths") == paths
            and recorded.get("h5_file_stats") == _observation_file_stats(paths)
        )
    except (OSError, ValueError, TypeError):
        return False


def _header_coarse_widths(
    header: dict, nchans: int, foff: float, bandwidth_mhz: float
) -> tuple[int | None, int | None]:
    """Return the valid header and bandwidth-derived widths independently."""
    try:
        nfpc = float(header.get("nfpc", 0))
    except (ValueError, TypeError, OverflowError):
        nfpc = 0.0
    header_width = None
    if nfpc.is_integer() and nfpc > 0 and nchans % int(nfpc) == 0:
        header_width = int(nfpc)
    estimate = bandwidth_mhz / abs(foff)
    if math.isfinite(estimate) and estimate > 0:
        width = round(estimate)
        if width > 0 and nchans % width == 0 and abs(width - estimate) / estimate < 1e-4:
            return header_width, width
    return header_width, None


def resolve_cadence_geometry(
    observations: list[tuple[str, dict, tuple[int, ...]]],
    *,
    time_bins: int,
    bandwidth_mhz: float,
    width_override: int | None = None,
    detection_window_size: int | None = None,
) -> CadenceGeometry:
    """Resolve one shared tiling from ordered observation headers and shapes."""
    # Missing datasets, unusable shapes, and invalid or unreadable axes belong to
    # invalid_observation. Only disagreement between usable file grids is grid_mismatch.
    if not observations:
        raise CadenceSkipError("invalid_observation", "cadence has no observations")
    grids: list[tuple[int, float, float]] = []
    for path, header, shape in observations:
        if len(shape) != 3:
            raise CadenceSkipError(
                "invalid_observation",
                f"expected rank 3 (time, polarization, frequency) 'data'; {path} has shape {shape}",
            )
        if shape[1] < 1:
            raise CadenceSkipError("invalid_observation", f"{path} has no polarization 0")
        try:
            nchans = int(header.get("nchans", shape[-1]))
            fch1, foff = float(header["fch1"]), float(header["foff"])
        except (KeyError, ValueError, TypeError, OverflowError) as exc:
            raise CadenceSkipError(
                "invalid_observation", f"{path} has an invalid grid: {exc}"
            ) from exc
        if nchans <= 0 or not math.isfinite(fch1) or not math.isfinite(foff) or foff == 0:
            raise CadenceSkipError("invalid_observation", f"{path} has an invalid frequency grid")
        if shape[-1] < nchans:
            raise CadenceSkipError(
                "invalid_observation",
                f"{path} has {shape[-1]} frequency channels < its {nchans}-channel read window",
            )
        grids.append((nchans, fch1, foff))

    nchans, fch1, foff = grids[0]
    start_offsets = tuple(start - fch1 for _, start, _ in grids)
    steps = [grid[2] for grid in grids]
    # A subtraction at GHz-scale fch1 can round a half-bin offset slightly upwards.
    tolerance = 0.5 * min(map(abs, steps)) + max(math.ulp(start) for _, start, _ in grids)
    if (
        any(grid[0] != nchans for grid in grids)
        or not math.isclose(min(steps), max(steps), rel_tol=1e-9)
        or any(
            abs(offset) > tolerance or abs(offset + (step - foff) * (nchans - 1)) > tolerance
            for offset, step in zip(start_offsets, steps, strict=True)
        )
    ):
        details = "; ".join(
            f"{path} (nchans={count}, fch1={start}, foff={step})"
            for (path, _, _), (count, start, step) in zip(observations, grids, strict=True)
        )
        raise CadenceSkipError(
            "grid_mismatch",
            f"observation frequency grids differ. Both ends of each grid must be within "
            f"half a fine bin of the reference: {details}",
        )

    rows_available = tuple(shape[0] for _, _, shape in observations)
    short = [
        f"{path} has only {shape[0]} time bins"
        for path, _, shape in observations
        if shape[0] < time_bins
    ]
    if short:
        raise CadenceSkipError(
            "short_observation",
            f"every observation needs >= {time_bins} time bins; {'; '.join(short)}",
        )

    widths = []
    nfpc_disagreements = []
    for (path, header, _), (count, _, step) in zip(observations, grids, strict=True):
        nfpc, derived = _header_coarse_widths(header, count, step, bandwidth_mhz)
        if nfpc is not None and derived is not None and nfpc != derived:
            nfpc_disagreements.append(
                f"{path}: header nfpc {nfpc} disagrees with bandwidth-derived width {derived}"
            )
        widths.append(nfpc if nfpc is not None else derived)
    width = (widths[0] or 0) if width_override is None else width_override
    problem = None
    if width_override is None and (width == 0 or any(w != width for w in widths)):
        problem = "no shared fine-channel width"
    elif not 0 < width <= nchans:
        problem = f"nchans={nchans} cannot supply coarse width {width}"
    elif nchans % width:
        problem = f"coarse-channel width {width} does not divide nchans={nchans} exactly"
    elif width % 2:
        problem = f"coarse-channel width must be even, got {width}"
    elif detection_window_size is not None and width < detection_window_size:
        problem = (
            f"coarse-channel width {width} is smaller than the detection window "
            f"({detection_window_size} fine channels). "
            f"Set --detection-window-size below {width} and keep --detection-step-size compatible"
        )

    if problem is not None:
        details = []
        for (path, header, _), (count, _, step), file_width in zip(
            observations, grids, widths, strict=True
        ):
            nfpc_detail = f", nfpc={header['nfpc']}" if "nfpc" in header else ""
            details.append(f"{path} (nchans={count}, foff={step} MHz{nfpc_detail}): {file_width}")
        if width_override is not None:
            problem += f". Requested width override (--coarse-channel-width): {width_override}"
        raise CadenceSkipError(
            "unresolved_channelisation",
            f"{problem}. Assumed coarse-channel bandwidth: {bandwidth_mhz} MHz. "
            f"Per-file headers and resolved widths: {'; '.join(details + nfpc_disagreements)}. "
            f"Use --coarse-channel-width N if you know the fine-channel count per coarse channel.",
        )

    tsamp = observations[0][1].get("tsamp")
    return CadenceGeometry(
        coarse_channel_width=width,
        n_coarse_channels=nchans // width,
        nchans=nchans,
        fch1=fch1,
        foff=foff,
        tsamp=float(tsamp) if tsamp is not None else None,
        rows_available=rows_available,
        fch1_offsets_mhz=start_offsets,
        width_disagreements=tuple(
            f"{path}: {value}"
            for (path, _, _), value in zip(observations, widths, strict=True)
            if value is not None and value != width
        ),
        nfpc_disagreements=tuple(nfpc_disagreements),
    )


def log_cadence_geometry(
    label: str, geometry: CadenceGeometry, paths: list[str], time_bins: int
) -> None:
    """Log cadence geometry differences and time-row truncation."""
    for disagreement in geometry.nfpc_disagreements:
        logger.warning(f"{label}: {disagreement}; using nfpc as the file width")
    if geometry.width_disagreements:
        logger.warning(
            f"{label}: coarse-channel width override {geometry.coarse_channel_width} "
            f"(--coarse-channel-width or runtime config) disagrees with the file widths "
            f"({'; '.join(geometry.width_disagreements)})"
        )
    offsets = [
        f"{path}: {offset * 1e6:+.6g} Hz"
        for path, offset in zip(paths, geometry.fch1_offsets_mhz, strict=True)
        if offset
    ]
    if offsets:
        logger.info(f"{label}: accepted fch1 offsets from {paths[0]} ({'; '.join(offsets)})")
    if any(rows > time_bins for rows in geometry.rows_available):
        logger.info(
            f"{label}: using the first {time_bins} time rows; "
            f"rows available in file order: {geometry.rows_available}"
        )


# NOTE: come back to this later (what does metadata_path store exactly?)
@dataclass
class CadenceResult:
    """Output of processing one cadence."""

    npy_path: str
    h5_paths: list[str]  # Same as in CadenceGroup
    key: tuple  # Same as in CadenceGroup
    # Number of extracted stamp rows or planned tiles, recorded as n_stamps on the
    # preprocessed manifest row. The raw detection count is metadata's n_raw_hits.
    n_hits: int
    metadata_path: str  # Sibling .json with stamp or tile provenance
    # True iff THIS run's _process_cadence wrote the .npy (False on the resume path).
    # Stamp-cache pruning (#302) only ever deletes freshly-extracted stamps, so a run
    # resumed over a handed-over cache can never destroy it.
    freshly_extracted: bool = False
    tile_geometry: tuple[int, float, float] | None = None  # Planned nchans, fch1, foff.

    @property
    def cadence_identity(self) -> str:
        return DataPreprocessor.cadence_identity(self.h5_paths)


# NOTE: come back to this later
@dataclass
class CadenceHit:
    """A single energy detection hit on an ON-source observation."""

    fine_channel: int  # absolute fine-channel index into the full spectrum
    statistic: float  # D'Agostino-Pearson statistic
    pvalue: float
    frequency_mhz: float = field(default=float("nan"))


@dataclass
class PendingCadence:
    """One unit of preprocessing work: a valid cadence group plus its target .npy path."""

    group: CadenceGroup
    npy_path: str
    # 1-based position in plan_cadences() output (CSV order, so stable across resumed
    # attempts) — the short label used in this cadence's pipeline_stages span names
    index: int = 0
    # Why the latest process_pending_cadence call produced nothing for this unit (a skip
    # reason such as "no_searchable_tiles"), None otherwise. Units are planned afresh for
    # every attempt, so this is that attempt's own outcome, not a manifest row's.
    skip_reason: str | None = None


def catalog_stamp_starts(metadata: dict, n_file_rows: int) -> list[int]:
    """Require one start-channel key for each original row in a catalog stamp file."""
    starts = metadata.get("stamp_starts")
    if starts is None:
        raise ValueError("missing stamp_starts")
    if not isinstance(starts, list):
        raise ValueError("stamp_starts must be a list of fine-channel indices")
    if len(starts) != n_file_rows:
        raise ValueError(
            f"stamp_starts has length {len(starts)}; the stamp file's row count is {n_file_rows}"
        )
    return starts


def cascade_receiver_record_error(record: object, band: str) -> str | None:
    """Return the reason a cascade receiver record cannot be reused or scored."""
    if not region_record_matches(record, band):
        return "receiver_regions does not match the configured receiver band"
    total = record.get("n_coarse_channels")
    skipped = record.get("n_skipped_coarse_channels")
    if type(total) is not int or type(skipped) is not int or not 0 <= skipped < total:
        return "receiver_regions has invalid coarse channel counts"
    return None


def _cadence_key_values(key: tuple, group_by_cols: list[str]) -> dict:
    # strict=False: a malformed key/cols pairing degrades to sparse provenance rather than
    # aborting the cadence
    return {str(col).strip().lower(): val for col, val in zip(group_by_cols, key, strict=False)}


def derive_cadence_provenance(key: tuple, group_by_cols: list[str], metadata: dict) -> dict:
    """
    Map one cadence's group-by key and stamp metadata JSON onto the observational-provenance
    fields of the inference_results table.

    key and group_by_cols come from the CadenceGroup (values zipped positionally onto column
    names, matched case-insensitively so 'Target'/'target' both resolve); metadata is the
    per-cadence JSON written by _process_cadence. Returns a dict with keys target, session,
    band, cadence_id (stripped catalogue text or None), timestamp_observed (the header's tstart,
    when present), h5_path (first observation of the cadence), and stamp_frequencies_mhz (the
    per-stamp center frequencies, one per snippet row in the .npy).
    """
    key_map = _cadence_key_values(key, group_by_cols)

    raw_cadence_id = key_map.get("cadence id")
    cadence_id = (str(raw_cadence_id).strip() or None) if raw_cadence_id is not None else None

    header = metadata.get("header") or {}
    timestamp_observed: float | None = None
    if "tstart" in header:
        try:
            timestamp_observed = float(header["tstart"])
        except (TypeError, ValueError):
            logger.warning(f"Could not parse header tstart {header['tstart']!r} as float")

    h5_paths = metadata.get("h5_paths") or []

    return {
        "target": key_map.get("target"),
        "session": key_map.get("session"),
        "band": key_map.get("band"),
        "cadence_id": cadence_id,
        "timestamp_observed": timestamp_observed,
        "h5_path": h5_paths[0] if h5_paths else None,
        "stamp_frequencies_mhz": metadata.get("stamp_frequencies_mhz"),
    }


# NOTE: come back to this later (add sorting functionality to sort rows in csv after grouping, e.g. via timestamp metadata from filenames? edge case where multiple 6-cadence observations of the same target & with the same grouping params, but differed by time, e.g. t=X to t=X+ε, then t=Y to t=Y+σ, for some small numbers ε and σ, and where X and Y are far apart from each other. add a way to distinguish these cases from problematic cases where we actually want to invalidate a cadence with a weird number of grouped observations, e.g. if multiple of 6 and enough of a gap between X and Y, then count as separate cadences?)
def group_observations_from_csv(
    csv_path: str,
    group_by_cols: list[str],
    h5_path_col: str,
    expected_obs: int = 6,
    *,
    split_node_streams: bool = False,
) -> tuple[list[CadenceGroup], list[CadenceGroup]]:
    """
    Group rows of a CSV into cadences and return (valid_groups, flagged_groups).

    Rows are grouped by the joint value of group_by_cols and assumed to be already ordered
    correctly within each group in the source CSV. expected_obs (typically 6) is the required
    number of observations per cadence; groups with the wrong count are returned in
    flagged_groups rather than valid_groups. When split_node_streams is enabled, oversized
    groups can yield one cadence per backend node if every row has a node prefix and every
    node has exactly expected_obs rows. The stripped Cadence ID must be nonempty, and every
    qualified stream key must be distinct from that CSV's keys with stripped identifiers
    and from previously issued stream keys.

    Raises FileNotFoundError if csv_path doesn't exist, and KeyError if any column in
    group_by_cols + [h5_path_col] is missing from the CSV header.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    required_cols = list(group_by_cols) + [h5_path_col]

    groups: OrderedDict[tuple, list[str]] = OrderedDict()

    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        available = reader.fieldnames or []

        # NOTE: come back to this later (does this fail for all if one csv has missing columns, or does it skip the invalid csvs and continue processing the valid ones? is proper downstream checkpointing implemented in the latter case?)
        missing = [c for c in required_cols if c not in available]
        if missing:
            raise KeyError(
                f"CSV {csv_path} is missing required column(s): {missing}. "
                f"Available columns: {available}"
            )

        for row_idx, row in enumerate(reader, start=1):
            key = tuple(row[c] for c in group_by_cols)
            h5_path = row[h5_path_col]
            # A ragged row (fewer fields than the header) makes csv.DictReader fill the path
            # with None; an empty/whitespace-only cell is just as unusable. Skip such rows
            # loudly instead of grouping them under a None/empty path, which would otherwise
            # only surface much later as a cryptic failure when the .h5 is opened.
            if h5_path is None or not str(h5_path).strip():
                logger.warning(
                    f"CSV {csv_path}: data row {row_idx} (key={key}) has a missing/empty "
                    f"'{h5_path_col}' value ({h5_path!r}); skipping row"
                )
                continue
            groups.setdefault(key, []).append(h5_path)

    valid: list[CadenceGroup] = []
    flagged: list[CadenceGroup] = []
    cadence_id_index = None
    taken_keys: set[tuple] = set()
    if split_node_streams:
        column_indices = {col.strip().lower(): i for i, col in enumerate(group_by_cols)}
        cadence_id_index = column_indices.get("cadence id")
        if cadence_id_index is not None:
            taken_keys = {
                (
                    *key[:cadence_id_index],
                    (key[cadence_id_index] or "").strip(),
                    *key[cadence_id_index + 1 :],
                )
                for key in groups
            }
    split_groups = split_streams = 0

    for key, h5_paths in groups.items():
        if split_node_streams and expected_obs > 0 and len(h5_paths) > expected_obs:
            node_paths: dict[str, list[str]] = {}
            missing_prefix = 0
            for h5_path in h5_paths:
                # NOTE: digits only. The first count for #434 used `blc[0-9o]+`; no node
                # token of the production catalog (36,559 rows) has a letter, so the
                # stricter form is deliberate.
                match = re.match(r"^(blc[0-9]+)_", os.path.basename(h5_path))
                if match:
                    node_paths.setdefault(match[1], []).append(h5_path)
                else:
                    missing_prefix += 1

            cadence_id = ""
            collision = None
            if cadence_id_index is not None:
                cadence_id = (key[cadence_id_index] or "").strip()
                if (
                    cadence_id
                    and missing_prefix == 0
                    and all(len(paths) == expected_obs for paths in node_paths.values())
                ):
                    streams = {}
                    for node, paths in node_paths.items():
                        stream_id = f"{cadence_id}-{node}"
                        stream_key = (
                            *key[:cadence_id_index],
                            stream_id,
                            *key[cadence_id_index + 1 :],
                        )
                        streams[stream_key] = paths
                    collision = next(
                        (stream_key for stream_key in streams if stream_key in taken_keys), None
                    )
                    if collision is None:
                        taken_keys.update(streams)
                        valid.extend(
                            CadenceGroup(stream_key, paths, csv_path, expected_obs, True)
                            for stream_key, paths in streams.items()
                        )
                        split_groups += 1
                        split_streams += len(streams)
                        continue

            if node_paths:
                details = [
                    f"{node}: {len(paths)} row{'' if len(paths) == 1 else 's'}"
                    for node, paths in node_paths.items()
                ]
                if missing_prefix:
                    details.append(
                        f"{missing_prefix} file{'' if missing_prefix == 1 else 's'} "
                        "without a node prefix"
                    )
                if cadence_id_index is None:
                    details.append("the grouping columns have no Cadence ID column")
                elif not cadence_id:
                    details.append("the Cadence ID value is blank")
                if collision is not None:
                    details.append(
                        f"qualified key {collision} is already used by another cadence "
                        "of this catalog"
                    )
                logger.warning(
                    f"Cadence group {key} in {csv_path}: flagged and skipped. Could not split "
                    f"node streams ({', '.join(details)})"
                )

        is_valid = len(h5_paths) == expected_obs
        cg = CadenceGroup(
            key=key,
            h5_paths=h5_paths,
            csv_path=csv_path,
            expected_obs=expected_obs,
            is_valid=is_valid,
        )
        (valid if is_valid else flagged).append(cg)

    if flagged:
        sample = [(g.key, len(g.h5_paths)) for g in flagged[:5]]
        logger.warning(
            f"Found {len(flagged)} cadence group(s) in {csv_path} with obs count != "
            f"{expected_obs}; flagged and skipped. First {len(sample)}: {sample}"
        )

    split_summary = (
        f", split {split_groups} group(s) into {split_streams} node stream(s)"
        if split_node_streams
        else ""
    )
    logger.info(
        f"Grouped {csv_path}: {len(valid)} valid cadence(s), {len(flagged)} flagged "
        f"(expected_obs={expected_obs}){split_summary}"
    )

    return valid, flagged


class NoInferenceDataError(ValueError):
    """The requested stamp file could not be loaded. The caller may retry.

    NOTE: InvalidInferenceDataError subclasses this and is NOT retryable. A handler must test
    the subclass first; a bare `except NoInferenceDataError` also catches permanent failures.
    """


class InvalidInferenceDataError(NoInferenceDataError):
    """The requested stamp file has invalid geometry or no rows to score."""


@dataclass
class LoadedInferenceData:
    """Normalized snippets and their zero-based row indices in one stamp file."""

    data: np.ndarray
    snippet_indices: np.ndarray
    n_file_rows: int
    n_rejected: int


class DataPreprocessor:
    """Data preprocessor"""

    def __init__(self):
        """
        Initialize preprocessor
        """
        self.config = get_config()
        if self.config is None:
            raise ValueError("get_config() returned None")

        # TODO: add db writes for inference
        self.db = get_db()
        if self.db is None:
            raise ValueError("get_db() returned None")

        self.manager = get_manager()
        if self.manager is None:
            raise ValueError("get_manager() returned None")

        # Persistent worker pool for energy detection + stamp extraction, shared across all
        # cadences of a run (see start/stop_energy_detection_pool)
        self._ed_pool: Pool | None = None
        self._swept_cache_dirs: set[str] = set()
        self._unknown_receiver_bands: set[str] = set()
        self._unknown_receiver_bands_lock = Lock()

        # npy_paths THIS process freshly extracted (#302 disk-leak fix): survives the
        # in-process retry loop because the preprocessor outlives it. A cadence this run
        # extracted then resumes on a later attempt (its stamps were kept because its
        # inference stage failed) is still prunable — unlike a genuinely handed cache,
        # which this process never extracted and so is absent from the set.
        self._extracted_this_run: set[str] = set()

    # NOTE: come back to this later
    def close(self):
        """Explicitly close the multiprocessing pool and shared memory"""
        # if hasattr(self, "pool") and self.pool is not None:
        #     self.manager.close_pool(self.pool)
        #     self.pool = None
        #
        # if hasattr(self, "shm") and self.shm is not None:
        #     self.manager.close_shared_memory(self.shm)
        #     self.shm = None

        # Defense-in-depth: ensure the persistent energy-detection pool is torn down even if a
        # caller forgot to call stop_energy_detection_pool(). No-op when no pool was started.
        self.stop_energy_detection_pool()

        logger.info("DataPreprocessor closed")

    # NOTE: shared resources currently created & destroyed within function itself. think about abstractions once preprocessing.py is complete
    def load_train_data(self) -> np.ndarray:
        """
        Load and preprocess training data into an array of shape (n, 6, 16, width_bin_downsampled).

        Uses a multiprocessing pool over shared memory to downsample cadences in parallel.
        Log-normalization is deferred to data_generation.py (training-side log-norm runs
        per-sample after injection), unlike load_inference_data which applies it here.
        """
        logger.info(f"Loading backgrounds from {self.config.data_path} for training")

        downsample_factor = self.config.data.downsample_factor
        final_width = self.config.data.width_bin // downsample_factor

        num_target_backgrounds = self.config.data.num_target_backgrounds
        chunk_size = self.config.data.background_load_chunk_size
        max_chunks = self.config.data.max_chunks_per_file
        n_processes = self.config.manager.n_processes
        chunks_per_worker = self.config.manager.chunks_per_worker

        logger.info(f"Target backgrounds: {num_target_backgrounds}")
        logger.info(f"Processing chunks of: {chunk_size}")
        logger.info(f"Final resolution: {final_width}")

        all_backgrounds = []  # NOTE: preallocate this as empty ndarray?

        for filename in self.config.data.train_files:
            filepath = self.config.get_training_file_path(filename)

            if not os.path.exists(filepath):
                logger.warning(f"File not found: {filepath}")
                continue

            logger.info(f"Processing {filename}...")

            try:
                # Use read-only memory mapping to avoid loading full file into memory
                # That is, insted of loading the whole file from disk to memory synchronously
                # The OS' virtual memory manager establishes a virtual address space pointer
                # from the file's location on disk to the virtual memory of the Python process
                # This allows us to lazy load the data on-demand page-by-page using page fault
                # Benefits of this approach include: reduced startup latency,
                # efficient memory usage (since the memory allocated for the mapped array does not
                # count towards the Python process' heap memory usage, allowing us to raise the
                # ceiling up to our OS' virtual memory limits, which is typically constrained by
                # free disk space and our system's address space, rather than physical RAM),
                # and optimized access patterns (spatial locality since data is loaded in pages,
                # and shared memory for multiprocess/multithreaded programs)
                raw_data = np.load(filepath, mmap_mode="r")

            except Exception as e:
                logger.error(f"Error loading {filename}: {e}")
                continue

            # Apply subset parameters if specified in config
            start, end = self.config.get_file_subset(filename)
            if start is not None or end is not None:
                raw_data = raw_data[start:end]

            logger.info(f"  Raw data shape: {raw_data.shape}")

            # Divide background into equal chunks, then cutoff if exceeds max_chunks
            n_backgrounds_total = raw_data.shape[0]
            n_chunks = min(max_chunks, (n_backgrounds_total + chunk_size - 1) // chunk_size)

            for chunk_idx in range(n_chunks):
                logger.info(f"Processing {filename}: chunk {chunk_idx + 1}/{n_chunks}")

                chunk_start = chunk_idx * chunk_size
                chunk_end = min((chunk_idx + 1) * chunk_size, n_backgrounds_total)

                # Load chunk into memory
                chunk_data = np.array(raw_data[chunk_start:chunk_end])

                # NOTE: is this access pattern the most efficient (least pickling)? see _downsample_worker()'s docstring on pulling the cadence from the shared-memory global to avoid per-cadence pickling
                # NOTE: currently, loading the backgrounds takes WAY more time than processing the backgrounds
                # Prepare arguments for downsampling (just indices, not data - data is in global state)
                n_cadences = min(chunk_data.shape[0], num_target_backgrounds - len(all_backgrounds))
                args_list = [
                    (
                        i,
                        downsample_factor,
                        final_width,
                    )  # Just pass the chunk index, not the full cadence data
                    for i in range(n_cadences)
                ]

                # NOTE: do we need to create & destroy the pool every chunk? or just the shared memory & pass new references in? is there a differenc?
                if n_processes > 1:
                    # Create shared memory block for chunk data
                    chunk_shm = self.manager.create_shared_memory(
                        size=chunk_data.nbytes,
                        name=f"DataPreproc_{filename}_chunk_{chunk_idx}",  # NOTE: come back to this later
                    )

                    # Copy chunk data into shared memory
                    shared_chunk = np.ndarray(
                        chunk_data.shape,
                        dtype=chunk_data.dtype,
                        buffer=chunk_shm.buf,  # NOTE: what is self.shm.buf?
                    )
                    shared_chunk[:] = chunk_data[:]

                    # Create pool using shared memory reference
                    chunk_pool = self.manager.create_pool(
                        n_processes=n_processes,
                        name=f"DataPreproc_{filename}_chunk_{chunk_idx}",  # NOTE: come back to this later
                        initializer=_init_worker,
                        initargs=(chunk_shm.name, chunk_data.shape, chunk_data.dtype),
                    )

                    # Calculate optimal chunksize for load balancing
                    try:
                        n_workers = chunk_pool._processes
                    except AttributeError:
                        n_workers = n_processes
                    # NOTE: should we use separate chunks_per_worker? how to benchmark?
                    chunksize = max(1, n_cadences // (n_workers * chunks_per_worker))
                    # TEST: does return order matter?
                    results = chunk_pool.map(_downsample_worker, args_list, chunksize=chunksize)
                    # results = chunk_pool.imap(_downsample_worker, args_list, chunksize=chunksize)
                    # results = chunk_pool.imap_unordered(
                    #     _downsample_worker, args_list, chunksize=chunksize
                    # )

                else:
                    # Sequential processing
                    logger.info("DataPreprocessor running in sequential mode (n_processes=1)")

                    chunk_shm = None
                    chunk_pool = None

                    # Set global variable manually since no initializer ran
                    global _GLOBAL_CHUNK_DATA
                    shared_chunk = chunk_data
                    _GLOBAL_CHUNK_DATA = shared_chunk

                    results = [_downsample_worker(args) for args in args_list]

                # NOTE: is there a more efficient/elegant way to do this (e.g. with list comprehension/slicing)?
                # Collect valid results (filter out None from invalid cadences)
                for result in results:
                    if result is not None:
                        all_backgrounds.append(result)
                        if len(all_backgrounds) >= num_target_backgrounds:
                            break

                # Clear chunk data & shared resources
                del chunk_data, shared_chunk
                if chunk_shm:
                    self.manager.close_shared_memory(chunk_shm)
                    chunk_shm = None
                if chunk_pool:
                    self.manager.close_pool(chunk_pool)
                    chunk_pool = None
                del chunk_shm, chunk_pool
                # Release the module-global staging reference (#298 rider) — same leak as
                # the inference loader: the local dels above don't clear the global name
                _GLOBAL_CHUNK_DATA = None
                gc.collect()

            # Clear raw_data reference
            del raw_data
            gc.collect()

        if len(all_backgrounds) == 0:
            raise ValueError("No data loaded successfully")

        # Stack all_backgrounds together
        background_array = np.array(all_backgrounds, dtype=np.float32)

        # Clear all_backgrounds reference
        del all_backgrounds
        gc.collect()

        # Sanity check: print descriptive stats
        min_val = np.min(background_array)
        max_val = np.max(background_array)
        mean_val = np.mean(background_array)

        logger.info(f"Total backgrounds loaded: {background_array.shape[0]}")
        logger.info(f"Background array shape: {background_array.shape}")
        logger.info(f"Background value range: [{min_val:.6f}, {max_val:.6f}]")
        logger.info(f"Background mean: {mean_val:.6f}")
        # Array nbytes, not process memory (#398): the old "Memory usage" label plus %.2f GB
        # floored small-but-real arrays to a broken-looking "0.00 GB". Adaptive unit: MB
        # keeps tiny arrays visible, GB keeps the 65 GB monsters readable (review note)
        logger.info(f"Background array size: {_format_array_size(background_array.nbytes)}")
        logger.info(f"Background data ready at {background_array.shape[3]} resolution")

        return background_array

    # NOTE: shared resources currently created & destroyed within function itself. think about abstractions once preprocessing.py is complete
    # NOTE: calculate intensity statistics to overlay with training distributions (C' vs C)?
    def load_inference_data(self, filepath: str, parallel: bool = True) -> LoadedInferenceData:
        """
        Load one stamp file into an array of shape (n, 6, 16, width_bin_downsampled).
        Each kept row carries its original index before subsetting or validity filtering.
        The row count covers the full file, and the rejection count covers only rows tested
        by the validity filter.

        Each file's stored width decides its path: files already at the downsampled width
        (written by _extract_stamps_worker with store_downsampled_stamps enabled) only need
        per-cadence log-normalization, which runs vectorized in the pool workers; legacy
        full-width files (width_bin, e.g. stamps preprocessed before downsample-at-extraction
        landed) keep the historical downsample-then-log-norm behavior.

        parallel=False routes every chunk through the sequential in-process branch (no chunk
        pool, no shared memory) regardless of manager.n_processes. The streaming per-cadence
        path (main._prefetch_cadence) uses this: it loads exactly one already-downsampled
        cadence .npy whose per-cadence work is a cheap vectorized log-norm, while the
        persistent energy-detection pool is already busy at full n_processes width — forking
        a second n_processes pool for that would double-subscribe the CPU. THREAD CONTRACT
        (#298): parallel=False may be called from prefetch_depth CONCURRENT threads, so
        neither sequential branch may touch module-global state — the vectorized log-norm
        path is pure, and the legacy downsample path passes rows to _downsample_cadence
        directly (never via _GLOBAL_CHUNK_DATA, which stays a pool-worker-only mechanism).
        """
        logger.info(f"Loading inference stamps from {filepath}")

        downsample_factor = self.config.data.downsample_factor
        width_bin = self.config.data.width_bin
        normalization = self.config.data.normalization
        final_width = width_bin // downsample_factor

        chunk_size = self.config.data.inference_background_load_chunk_size
        n_processes = self.config.manager.n_processes
        chunks_per_worker = self.config.manager.chunks_per_worker

        logger.info(f"Processing chunks of: {chunk_size}")
        logger.info(f"Final resolution: {final_width}")

        global _GLOBAL_CHUNK_DATA
        # Per-chunk float32 blocks of already-normalized cadences, concatenated once at the
        # end (#298 I5) — replaces the per-cadence list whose final np.array() restack
        # re-copied every row through a Python loop.
        all_blocks: list[np.ndarray] = []
        index_blocks: list[np.ndarray] = []

        filename = os.path.basename(filepath)
        if not os.path.exists(filepath):
            raise NoInferenceDataError(f"Stamp file {filepath}: file not found")

        logger.info(f"Processing {filename}...")

        try:
            # Use read-only memory mapping to avoid loading full file into memory
            # That is, insted of loading the whole file from disk to memory synchronously
            # The OS' virtual memory manager establishes a virtual address space pointer
            # from the file's location on disk to the virtual memory of the Python process
            # This allows us to lazy load the data on-demand page-by-page using page fault
            # Benefits of this approach include: reduced startup latency,
            # efficient memory usage (since the memory allocated for the mapped array does not
            # count towards the Python process' heap memory usage, allowing us to raise the
            # ceiling up to our OS' virtual memory limits, which is typically constrained by
            # free disk space and our system's address space, rather than physical RAM),
            # and optimized access patterns (spatial locality since data is loaded in pages,
            # and shared memory for multiprocess/multithreaded programs)
            raw_data = np.load(filepath, mmap_mode="r")

        except Exception as e:
            raise NoInferenceDataError(f"Could not load stamp file {filepath}: {e}") from e

        if raw_data.ndim != 4:
            raise InvalidInferenceDataError(
                f"Stamp file {filepath} has ndim {raw_data.ndim} (shape {raw_data.shape}), "
                "expected 4 (n, 6, time_bins, width)"
            )

        # Apply subset parameters while retaining original file offsets.
        file_rows = raw_data.shape[0]
        start, end = self.config.get_file_subset(filename)
        row_offset = slice(start, end).indices(file_rows)[0]
        if start is not None or end is not None:
            raw_data = raw_data[start:end]

        logger.info(f"  Raw data shape: {raw_data.shape}")

        # Everything downstream casts to float32; a non-float input (e.g. integer power
        # counts) was previously coerced silently. Surface the coercion loudly — the values
        # are unchanged, but the dtype change is worth naming so a mis-typed catalog is
        # visible rather than hidden.
        if not np.issubdtype(raw_data.dtype, np.floating):
            logger.warning(
                f"  {filename} has non-float dtype {raw_data.dtype}; coercing to float32"
            )

        # Branch on the stored width: already-downsampled stamps (written by
        # _extract_stamps_worker) only need log-norm; legacy full-width files keep the
        # historical downsample-then-log-norm path.
        stored_width = raw_data.shape[-1]
        if stored_width == final_width:
            already_downsampled = True
            logger.info(f"  {filename} stored at final width {final_width}: log-norm only")
        elif stored_width == width_bin:
            already_downsampled = False
            logger.info(f"  {filename} stored at full width {width_bin}: downsample + log-norm")
        else:
            raise InvalidInferenceDataError(
                f"Stamp file {filepath} has unsupported stored width {stored_width}; "
                f"expected full width {width_bin} or downsampled width {final_width}"
            )

        # Divide background into equal chunks, then cutoff if exceeds max_chunks
        n_cadences_total = raw_data.shape[0]
        n_rejected = 0
        rejected_examples: list[int] = []
        # One chunk per already-downsampled file on the sequential path (#301): the
        # chunking bounds the SHM block on the pooled path and RAM on legacy
        # full-width loads, but here it only split one cadence's stamps into blocks
        # that then paid a full-array np.concatenate re-copy at the end — peak
        # transient is ~2x the array either way.
        effective_chunk_size = chunk_size
        if already_downsampled and not parallel:
            effective_chunk_size = max(chunk_size, n_cadences_total)
        n_chunks = (n_cadences_total + effective_chunk_size - 1) // effective_chunk_size

        for chunk_idx in range(n_chunks):
            logger.info(f"Processing {filename}: chunk {chunk_idx + 1}/{n_chunks}")

            chunk_start = chunk_idx * effective_chunk_size
            chunk_end = min((chunk_idx + 1) * effective_chunk_size, n_cadences_total)

            # Load chunk into memory
            chunk_data = np.array(raw_data[chunk_start:chunk_end])

            # NOTE: is this access pattern the most efficient (least pickling)? see _downsample_worker()'s docstring on pulling the cadence from the shared-memory global to avoid per-cadence pickling
            # NOTE: currently, loading the backgrounds takes WAY more time than processing the backgrounds
            # Prepare arguments (just indices, not data - data is in global state).
            # Downsampled files fold log-norm into the workers (resolving the old
            # "downsample & log-norm simultaneously" TODO); legacy files downsample in
            # the workers and log-norm in-process below, exactly as before.
            n_cadences = chunk_data.shape[0]
            if already_downsampled:
                worker_fn = _lognorm_worker
                args_list = [(i, normalization) for i in range(n_cadences)]
            else:
                worker_fn = _downsample_worker
                args_list = [(i, downsample_factor, final_width) for i in range(n_cadences)]

            # NOTE: do we need to create & destroy the pool every chunk? or just the shared memory & pass new references in? is there a differenc?
            if parallel and n_processes > 1:
                # Create shared memory block for chunk data
                chunk_shm = self.manager.create_shared_memory(
                    size=chunk_data.nbytes,
                    name=f"DataPreproc_{filename}_chunk_{chunk_idx}",  # NOTE: come back to this later
                )

                # Copy chunk data into shared memory
                shared_chunk = np.ndarray(
                    chunk_data.shape,
                    dtype=chunk_data.dtype,
                    buffer=chunk_shm.buf,  # NOTE: what is self.shm.buf?
                )
                shared_chunk[:] = chunk_data[:]

                # Create pool using shared memory reference
                chunk_pool = self.manager.create_pool(
                    n_processes=n_processes,
                    name=f"DataPreproc_{filename}_chunk_{chunk_idx}",  # NOTE: come back to this later
                    initializer=_init_worker,
                    initargs=(chunk_shm.name, chunk_data.shape, chunk_data.dtype),
                )

                # Calculate optimal chunksize for load balancing
                try:
                    n_workers = chunk_pool._processes
                except AttributeError:
                    n_workers = n_processes
                # NOTE: should we use separate chunks_per_worker? how to benchmark?
                chunksize = max(1, n_cadences // (n_workers * chunks_per_worker))
                # TEST: does return order matter?
                results = chunk_pool.map(worker_fn, args_list, chunksize=chunksize)

            elif already_downsampled:
                # Sequential + already-downsampled — the streaming per-cadence path:
                # vectorized log-norm over the whole chunk (#298 I5), bit-identical per
                # element to mapping _lognorm_worker (see _log_norm_chunk_vectorized),
                # without the per-stamp Python loop and without staging the chunk in
                # the module global at all.
                logger.info(
                    f"DataPreprocessor running vectorized sequential log-norm "
                    f"(parallel={parallel}, n_processes={n_processes})"
                )

                chunk_shm = None
                chunk_pool = None
                shared_chunk = None
                results = None
                normalized, valid_mask = _log_norm_chunk_vectorized(chunk_data, normalization)

            else:
                # Sequential processing (legacy full-width files). Rows are passed to
                # the downsample core DIRECTLY — never via _GLOBAL_CHUNK_DATA: this
                # branch runs on the caller's thread, and the streaming loop calls
                # load_inference_data(parallel=False) from prefetch_depth concurrent
                # threads, where a module-global staging slot would race (#298 review
                # note). The global stays a pool-worker-only mechanism.
                logger.info(
                    f"DataPreprocessor running in sequential mode "
                    f"(parallel={parallel}, n_processes={n_processes})"
                )

                chunk_shm = None
                chunk_pool = None
                shared_chunk = None

                results = [
                    _downsample_cadence(chunk_data[i], downsample_factor, final_width)
                    for i, _, _ in args_list
                ]

            if results is not None:
                valid_mask = np.array([result is not None for result in results], dtype=bool)
                chunk_cadences = [
                    result
                    if already_downsampled
                    else normalize_for_inference(normalization, result)
                    for result in results
                    if result is not None
                ]
                normalized = (
                    np.array(chunk_cadences, dtype=np.float32)
                    if chunk_cadences
                    else np.empty((0, *chunk_data.shape[1:-1], final_width), dtype=np.float32)
                )
                del chunk_cadences

            first_row = row_offset + chunk_start
            kept_rows = np.flatnonzero(valid_mask) + first_row
            n_rejected += len(valid_mask) - len(kept_rows)
            if len(kept_rows) < len(valid_mask) and len(rejected_examples) < 10:
                examples = np.flatnonzero(~valid_mask)[: 10 - len(rejected_examples)]
                rejected_examples.extend((examples + first_row).tolist())
            all_blocks.append(normalized)
            index_blocks.append(kept_rows)
            del normalized, results

            # Clear chunk data & shared resources. No gc.collect() here or below:
            # everything freed on these paths is refcount-managed (ndarrays, SHM
            # handles), and each full collection costs ~0.3 s with TF loaded — the
            # streaming loop calls this once per cadence (#298 I7).
            del chunk_data, shared_chunk
            if chunk_shm:
                self.manager.close_shared_memory(chunk_shm)
                chunk_shm = None
            if chunk_pool:
                self.manager.close_pool(chunk_pool)
                chunk_pool = None
            del chunk_shm, chunk_pool
            # Release the module-global staging reference (#298 rider): it otherwise
            # pins the last chunk (~6-10 GB of stamps) in the main process for the
            # whole encode/RF phase, until the next cadence's load overwrites it
            _GLOBAL_CHUNK_DATA = None

        if n_rejected:
            more = " (first 10 shown)" if n_rejected > len(rejected_examples) else ""
            logger.warning(
                f"Load-time validity filter rejected {n_rejected} of "
                f"{n_cadences_total} loaded row(s) in {filepath} "
                f"(file rows {row_offset}–{row_offset + n_cadences_total - 1}): "
                f"original rows {rejected_examples}{more} "
                f"(NaN/Inf, non-positive max, or negative values)"
            )

        # Clear raw_data reference
        del raw_data

        if not all_blocks:
            raise InvalidInferenceDataError(
                f"Stamp file {filepath} has no rows to score in the selected slice "
                f"({file_rows} rows in the file)"
            )

        # One contiguous float32 array (every cadence is downsampled + log-normalized by
        # now); the single-block case — the streaming loop's, always — is returned as-is
        # rather than paying a full concatenate copy
        cadence_array = all_blocks[0] if len(all_blocks) == 1 else np.concatenate(all_blocks)

        # Clear all_blocks reference
        del all_blocks

        # Normalization spot-check on the first cadence only (#400): the old full-array
        # min/max/mean triple was 3 extra passes over up-to-65 GB arrays at peak allocation
        # (~15-20% of the streaming load stage). Validity filtering checks raw input power,
        # and normalization should land in [0, 1]. A finite input can still overflow when
        # cast to float32. NaN propagates through the reductions and fails the bounds check.
        spot = cadence_array[:1]
        if spot.size:
            spot_min = np.min(spot)
            spot_max = np.max(spot)
            if not (spot_min >= 0.0 and spot_max <= 1.0):
                raise InvalidInferenceDataError(
                    f"Stamp file {filepath} failed the normalization check "
                    f"(min {spot_min}, max {spot_max})"
                )

        logger.info(f"Total cadences loaded: {cadence_array.shape[0]}")
        logger.info(f"Cadence array shape: {cadence_array.shape}")
        # Array nbytes, not process memory (#398): the old "Memory usage" label plus %.2f GB
        # floored small-but-real arrays to a broken-looking "0.00 GB". Adaptive unit: MB
        # keeps tiny arrays visible, GB keeps the 65 GB monsters readable (review note)
        logger.info(f"Cadence array size: {_format_array_size(cadence_array.nbytes)}")
        logger.info(f"Cadence data ready at {cadence_array.shape[3]} resolution")

        snippet_indices = (
            index_blocks[0] if len(index_blocks) == 1 else np.concatenate(index_blocks)
        )
        return LoadedInferenceData(cadence_array, snippet_indices, file_rows, n_rejected)

    def start_energy_detection_pool(self) -> None:
        """
        Create the persistent worker pool used for energy detection and stamp extraction.

        One pool serves every cadence of the run (no per-block or per-cadence pool churn).
        Call from the main thread before any cadence processing starts — forking from the main
        thread before background threads spin up avoids inheriting mid-operation locks — and
        pair with stop_energy_detection_pool() when the run is done. No-op when a pool already
        exists or n_processes == 1 (sequential mode).
        """
        if self._ed_pool is not None:
            return
        n_processes = self.config.manager.n_processes
        if n_processes > 1:
            self._ed_pool = self.manager.create_pool(
                n_processes=n_processes,
                name="DataPreproc_energy_detection",
                initializer=_init_plain_worker,
            )

    def stop_energy_detection_pool(self) -> None:
        """Close the persistent energy-detection pool (no-op if never started)."""
        if self._ed_pool is not None:
            self.manager.close_pool(self._ed_pool)
            self._ed_pool = None

    def plan_cadences(self) -> list[PendingCadence]:
        """
        Group every CSV in config.data.inference_files into per-cadence work units without
        processing anything. Returns one PendingCadence (valid group + target .npy path) per
        distinct valid cadence, in CSV order — the unit list the streaming inference loop
        iterates. Cadences whose content identity (ordered h5 path list) repeats across the
        run's CSVs are planned once (first occurrence wins, #412); a truncated-digest
        collision between two DIFFERENT cadences raises ValueError rather than silently
        dropping one.
        """
        inference_files = self.config.data.inference_files
        if not inference_files:
            logger.warning("plan_cadences() called with no inference_files configured")
            return []

        # Output directory resolution (#298 I3, content-addressed by #412): an explicit
        # --preprocess-output-dir is used as-is (shared across CSVs); otherwise every CSV
        # shares the ED-FINGERPRINT-scoped default {data_path}/cache/stamps/ed_<hash12>/.
        # The directory carries the ED fingerprint (a fail-safe denylist — see
        # run_state.preprocessing_config_fingerprint). The filename hashes the ordered h5
        # paths and, when receiver-region skipping is enabled, also the label and its
        # receiver table entry. Renamed/subset/superset catalogs with the same inputs hit
        # the same entries. Separating receiver variants keeps their stamp files and sidecars
        # from replacing each other. The resume guard verifies the sidecar's inputs and
        # per-file (size, mtime), so re-staged files can be re-extracted at the same path.
        # Scores stay tag-scoped in the DB.
        explicit_output_dir = self.config.inference.preprocess_output_dir
        tile_proposal = self.config.inference.proposal == "tile_grid"
        if tile_proposal:
            fingerprint = inference_config_fingerprint(self.config.to_dict())
            base_dir = explicit_output_dir or os.path.join(self.config.data_path, "cache", "tiles")
            tag = self.config.checkpoint.save_tag
            # One path component: the tag names a directory of its own.
            if (
                not isinstance(tag, str)
                or not re.fullmatch(r"[A-Za-z0-9_.-]+", tag)
                or tag in {".", ".."}
            ):
                raise ValueError(f"A tile-grid run needs a safe save tag, got {tag!r}")
            run_display_tag = display_tag(tag, get_machine_name())
            output_dir = os.path.join(base_dir, run_display_tag, f"run_{fingerprint[:12]}")
            marker = os.path.join(output_dir, ".tile_grid")
            try:
                foreign = os.path.lexists(output_dir) and (
                    not os.path.isdir(output_dir)
                    or (not os.path.isfile(marker) and bool(os.listdir(output_dir)))
                )
            except OSError as e:
                # A directory that cannot be listed cannot be shown to be this run's.
                raise ValueError(f"Tile directory {output_dir} cannot be checked: {e}") from e
            if foreign:
                raise ValueError(
                    f"Tile directory {output_dir} holds files that are not a tile-grid run's"
                )
        else:
            ed_fingerprint = preprocessing_config_fingerprint(self.config.to_dict())
            output_dir = explicit_output_dir or os.path.join(
                self.config.data_path, "cache", "stamps", f"ed_{ed_fingerprint[:12]}"
            )
            if os.path.lexists(os.path.join(output_dir, ".tile_grid")):
                raise TileDirectoryError(
                    f"Output directory {output_dir} holds a tile-grid run's files"
                )
            os.makedirs(output_dir, exist_ok=True)
            logger.info(f"Stamp cache directory: {output_dir}")
            self._sweep_cache_dir_once(output_dir)

        group_by_cols = self.config.inference.cadence_group_by_cols
        h5_path_col = self.config.inference.cadence_h5_path_col
        expected_obs = self.config.inference.cadence_expected_obs

        units: list[PendingCadence] = []
        planned_npy_paths: dict[str, CadenceGroup] = {}
        planned_bands: dict[str, tuple[str, CadenceGroup]] = {}
        skip_receiver_regions = self.config.inference.skip_receiver_regions

        for csv_filename in inference_files:
            csv_path = self.config.get_inference_file_path(csv_filename)
            logger.info(f"Processing inference CSV: {csv_path}")

            try:
                valid_groups, flagged_groups = group_observations_from_csv(
                    csv_path=csv_path,
                    group_by_cols=group_by_cols,
                    h5_path_col=h5_path_col,
                    expected_obs=expected_obs,
                    split_node_streams=True,
                )
            except (FileNotFoundError, KeyError) as e:
                logger.error(f"Failed to group CSV {csv_path}: {e}")
                continue

            logger.info(
                f"CSV {csv_filename}: {len(valid_groups)} valid, {len(flagged_groups)} flagged"
            )

            for group in valid_groups:
                band = (
                    band_label(_cadence_key_values(group.key, group_by_cols).get("band"))
                    if skip_receiver_regions
                    else None
                )
                receiver_record = (
                    region_record(band) if band is not None and not tile_proposal else None
                )
                npy_path = os.path.join(
                    output_dir, self._cadence_npy_filename(group.h5_paths, receiver_record)
                )
                if band is not None:
                    identity = self.cadence_identity(group.h5_paths)
                    first_band, first_group = planned_bands.setdefault(identity, (band, group))
                    if band != first_band:
                        raise ValueError(
                            f"Duplicate cadence {group.key} at {npy_path} has conflicting "
                            f"receiver bands {first_band!r} in {first_group.csv_path} "
                            f"and {band!r} in {group.csv_path}"
                        )
                if tile_proposal and os.path.lexists(npy_path):
                    raise ValueError(
                        f"Tile path {npy_path} already exists. The directory holds stamp "
                        f"files of an energy-detection run."
                    )
                # Dedupe by content identity (#412): overlapping catalogs in one run can
                # list the SAME cadence (same ordered h5 files) more than once. Letting two
                # units share one npy_path would double the work and let pruning race the
                # duplicate's prefetch — plan the first occurrence only. Compare the h5 lists,
                # not just the 48-bit digest: a truncated-hash collision between two DIFFERENT
                # cadences must never silently drop one of them.
                planned = planned_npy_paths.get(npy_path)
                if planned is not None:
                    if list(planned.h5_paths) == list(group.h5_paths):
                        logger.info(
                            f"Skipping duplicate cadence {group.key} from {csv_filename}: an "
                            f"identical cadence (same ordered h5 files) is already planned "
                            f"this run ({npy_path})"
                        )
                        continue
                    raise ValueError(
                        f"Stamp cache filename collision at {npy_path}: cadence "
                        f"{group.key} from {csv_filename} hashes to the same 12-hex name as "
                        f"an already-planned cadence over DIFFERENT .h5 files. Widen "
                        f"_cadence_npy_filename's digest prefix rather than dropping a "
                        f"cadence."
                    )
                planned_npy_paths[npy_path] = group
                units.append(PendingCadence(group=group, npy_path=npy_path, index=len(units) + 1))

        if tile_proposal and units:
            os.makedirs(output_dir, exist_ok=True)
            with contextlib.suppress(FileExistsError), open(marker, "xb"):
                pass
            logger.info(
                f"Tile cache directory: {output_dir} (scoped by display tag and fingerprint)"
            )
            self._sweep_cache_dir_once(output_dir)
        logger.info(
            f"Planned {len(units)} cadence work unit(s) across {len(inference_files)} CSV(s)"
        )
        return units

    def process_pending_cadence(self, unit: PendingCadence) -> CadenceResult | None:
        """
        Resume or process one cadence. Returns a CadenceResult for a fresh or cached
        stamp file or for a tile grid planned from observation headers. Cadence-local
        refusals and failures are logged and return None. Fatal database failures
        propagate to the inference command.
        """
        group, npy_path = unit.group, unit.npy_path
        unit.skip_reason = None
        config = get_config()
        if config is None:
            raise ValueError("get_config() returned None")
        tile_proposal = config.inference.proposal == "tile_grid"
        if not tile_proposal and os.path.exists(npy_path):
            # Resume path: rebuild a minimal CadenceResult from the existing file
            metadata_path = self.cadence_metadata_path(npy_path)
            try:
                existing = np.load(npy_path, mmap_mode="r")
                n_hits = existing.shape[0]
                del existing
            except Exception as e:
                raise_if_shutdown_requested(e)
                logger.warning(
                    f"Existing .npy at {npy_path} could not be inspected ({e}); "
                    f"reprocessing cadence"
                )
                # Fall through (no return) to the _process_cadence call below so a
                # corrupted .npy gets regenerated rather than silently skipped.
            else:
                if self._resume_provenance_ok(group, npy_path, metadata_path, n_hits):
                    logger.info(
                        f"Skipping cadence {group.key}: {npy_path} already exists ({n_hits} hits)"
                    )
                    return CadenceResult(
                        npy_path=npy_path,
                        h5_paths=group.h5_paths,
                        key=group.key,
                        n_hits=n_hits,
                        metadata_path=metadata_path,
                        # Prunable iff THIS process extracted it (a failed-then-retried
                        # cadence of this run), not if it is a handed cache (#302 leak fix)
                        freshly_extracted=npy_path in self._extracted_this_run,
                    )
                # Guard failed: fall through and reprocess (the atomic tmp -> os.replace
                # publication overwrites the mismatched artifact)

        # Catch the skip inside the umbrella span so the timer records its actual outcome.
        metadata: dict[str, str] = {}
        h5_file_stats = None
        with stage_timer(f"inference.preprocess_cadence_{unit.index:03d}", metadata=metadata):
            try:
                # Capture the files before opening their headers for either stamps or a refusal.
                h5_file_identities = (
                    observation_file_identities(group.h5_paths) if tile_proposal else None
                )
                h5_file_stats = _observation_file_stats(group.h5_paths)
                if h5_file_identities is not None:
                    return self._plan_tile_cadence(
                        group,
                        npy_path,
                        h5_file_stats=h5_file_stats,
                        h5_file_identities=h5_file_identities,
                    )
                return self._process_cadence(group, npy_path, h5_file_stats=h5_file_stats)
            except DatabaseWriteError:
                raise
            except CadenceSkipError as skip:
                raise_if_shutdown_requested(skip)
                reason = skip.reason
                log = (
                    logger.info
                    if reason
                    in {
                        "no_hits",
                        "no_in_bounds_stamps",
                        "no_searchable_tiles",
                        "no_searchable_channels",
                    }
                    else logger.warning
                )
                log(f"Cadence {group.key}: skipping ({reason}): {skip}")
            except Exception as e:
                raise_if_shutdown_requested(e)
                reason = "preprocessing_error"
                logger.exception(f"Failed to process cadence {group.key}: {e}")
                metadata["error"] = f"{type(e).__name__}: {e}"
            metadata.update(
                status="failed" if reason == "preprocessing_error" else "skipped", reason=reason
            )

        unit.skip_reason = reason
        tag = self.config.checkpoint.save_tag
        if tag:
            self.db.mark_superseded("inference_results", tag, npy_path=npy_path)
            self.db.mark_superseded("inference_cadences", tag, npy_path=npy_path)
        self.db.write_inference_cadence(
            npy_path=npy_path,
            status=f"skipped_{reason}",
            tag=tag,
            csv_path=group.csv_path,
            cadence_key=group.key,
            cadence_identity=self.cadence_identity(group.h5_paths),
            confidence_summary=(
                {"h5_paths": group.h5_paths, "h5_file_stats": h5_file_stats}
                if h5_file_stats is not None
                else None
            ),
            config_fingerprint=inference_config_fingerprint(self.config.to_dict()),
        )
        return None

    def _resume_provenance_ok(
        self, group: CadenceGroup, npy_path: str, metadata_path: str, n_file_rows: int
    ) -> bool:
        """
        Provenance guard on stamp reuse (#298 I3, extended by #412): an existing .npy is
        trusted only when its sidecar metadata's h5_paths match this cadence's files, its
        recorded ed_config_fingerprint (when present) matches the current config's, and its
        recorded per-file (size, mtime) (when present) still match the h5 files on disk —
        the last closes the blind spot where an h5 re-staged/repaired AT THE SAME PATH would
        silently serve stale stamps (size/mtime live only in the sidecar, never in the cache
        key, so a benign re-stage re-extracts in place rather than churning keys). With the
        content-addressed default directory the h5_paths + fingerprint checks verify exactly
        what the key encodes; they are also what protects an EXPLICIT
        --preprocess-output-dir against reusing another catalog's stamps. A missing or
        unreadable sidecar or a mismatched stamp_starts list triggers re-extraction.
        A readable sidecar missing an optional provenance field or an un-stat-able h5 (for
        example an archived raw file) skips that check. Paths, fingerprint, and file-stat
        mismatches also trigger re-extraction.
        """
        try:
            with open(metadata_path) as f:
                metadata = json.load(f)
            if not isinstance(metadata, dict):
                raise ValueError("expected a JSON object")
            catalog_stamp_starts(metadata, n_file_rows)
        except (OSError, ValueError) as e:
            logger.warning(
                f"Cadence {group.key}: could not read stamp sidecar {metadata_path} "
                f"for {npy_path} ({e}); reprocessing instead of reusing"
            )
            return False

        recorded_h5_paths = metadata.get("h5_paths")
        if recorded_h5_paths is not None and list(recorded_h5_paths) != list(group.h5_paths):
            logger.warning(
                f"Cadence {group.key}: existing stamps at {npy_path} were extracted from "
                f"DIFFERENT .h5 files than this cadence's; reprocessing instead of reusing"
            )
            return False

        recorded_fingerprint = metadata.get("ed_config_fingerprint")
        if recorded_fingerprint is not None:
            current = preprocessing_config_fingerprint(self.config.to_dict())
            if recorded_fingerprint != current:
                logger.warning(
                    f"Cadence {group.key}: existing stamps at {npy_path} were written under "
                    f"a DIFFERENT energy-detection config; reprocessing instead of reusing"
                )
                return False

        settings = self.config.inference
        if settings.skip_receiver_regions:
            band = band_label(
                _cadence_key_values(group.key, settings.cadence_group_by_cols).get("band")
            )
            receiver_error = cascade_receiver_record_error(metadata.get("receiver_regions"), band)
            if receiver_error is not None:
                logger.warning(
                    f"Cadence {group.key}: existing stamps at {npy_path} have unusable receiver "
                    f"provenance for band {band!r} ({receiver_error}); "
                    f"reprocessing instead of reusing"
                )
                return False

        recorded_stats = metadata.get("h5_file_stats")
        if recorded_stats is not None:
            # The try contains type-level malformation (a non-list value, non-dict
            # entries): a foreign or hand-edited sidecar must degrade to a warn +
            # re-extract, never crash the streaming loop (this call site sits outside
            # process_pending_cadence's containment).
            try:
                if len(recorded_stats) != len(group.h5_paths):
                    logger.warning(
                        f"Cadence {group.key}: sidecar for {npy_path} records "
                        f"{len(recorded_stats)} h5_file_stats entries for "
                        f"{len(group.h5_paths)} files (malformed); reprocessing instead of "
                        f"reusing"
                    )
                    return False
                unverifiable: list[str] = []
                for h5_path, recorded in zip(group.h5_paths, recorded_stats, strict=True):
                    try:
                        stat = os.stat(h5_path)
                    except OSError:
                        # Cannot verify is not "verified stale": the raw h5 may be
                        # legitimately unreachable (archived, or no raw-data bind in this
                        # container) while the cached stamps are exactly what a warm
                        # re-score needs — skip this file's check, don't invalidate.
                        # Aggregated to ONE warning per cadence below: unreachable raws
                        # are the STEADY STATE of a no-raw-bind re-score run, and 6
                        # warnings x every cadence would flood the log (and Slack).
                        unverifiable.append(h5_path)
                        continue
                    if stat.st_size != recorded.get("size") or stat.st_mtime != recorded.get(
                        "mtime"
                    ):
                        logger.warning(
                            f"Cadence {group.key}: {h5_path} changed on disk since its "
                            f"stamps were extracted (size/mtime mismatch — re-staged or "
                            f"repaired?); reprocessing instead of reusing stamps at "
                            f"{npy_path}"
                        )
                        return False
                if unverifiable:
                    logger.warning(
                        f"Cadence {group.key}: {len(unverifiable)}/{len(group.h5_paths)} h5 "
                        f"file(s) could not be stat'd (first: {unverifiable[0]}); reusing "
                        f"stamps at {npy_path} without (size, mtime) verification for those "
                        f"files"
                    )
            except (TypeError, AttributeError) as e:
                logger.warning(
                    f"Cadence {group.key}: sidecar for {npy_path} has malformed "
                    f"h5_file_stats ({e}); reprocessing instead of reusing"
                )
                return False
        return True

    # NOTE: come back to this later (based on docstring, we're processing cadences sequentially. if so, any way to parallelize?)
    def find_hits(self) -> list[CadenceResult]:
        """
        Convert raw .h5 cadence observations into (n_hits, 6, 16, stored_width) .npy snippets,
        returning one CadenceResult per successfully processed (or already cached) cadence.

        Driven by CSVs in config.data.inference_files. Each CSV is grouped into cadences via
        plan_cadences() and processed sequentially over one persistent worker pool. Within each
        cadence, energy detection runs on ON-source files (positions 0, 2, 4 in ABACAD); stamps
        are then extracted from all 6 observations at the hit frequencies. Each cadence is
        checkpointed to disk as soon as its .npy is ready, and on retry, cadences whose output
        already exists are skipped.

        The streaming inference path in main.py drives plan_cadences() /
        process_pending_cadence() directly instead (so preprocessing of cadence i+1 can overlap
        inference of cadence i); this wrapper preserves the batch contract for callers that
        want every cadence preprocessed up front.
        """
        units = self.plan_cadences()
        if not units:
            return []

        results: list[CadenceResult] = []
        self.start_energy_detection_pool()
        try:
            for unit in units:
                cadence_result = self.process_pending_cadence(unit)
                if cadence_result is not None:
                    results.append(cadence_result)
        finally:
            self.stop_energy_detection_pool()

        logger.info(f"find_hits completed: {len(results)} cadence .npy files available")
        return results

    @staticmethod
    def cadence_identity(h5_paths: list[str]) -> str:
        """
        Full SHA-256 hex digest of the JSON-encoded, ordered h5 path list (#412).

        Order is part of the identity — ABACAD order is scientifically meaningful, so the
        same files listed in a different order are a different cadence and must miss.
        The catalog's name and the group key appear nowhere (the sidecar keeps them as
        human-readable provenance), so renamed/subset catalogs over the same files
        resolve to the same entry.
        """
        return hashlib.sha256(json.dumps(list(h5_paths)).encode()).hexdigest()

    @staticmethod
    def _cadence_npy_filename(h5_paths: list[str], receiver_record: dict | None = None) -> str:
        """Name stamps by cadence identity and, when supplied, applied receiver provenance."""
        identity = DataPreprocessor.cadence_identity(h5_paths)
        if receiver_record is not None:
            key = json.dumps([identity, receiver_record], sort_keys=True)
            identity = hashlib.sha256(key.encode()).hexdigest()
        return f"{identity[:12]}.npy"

    @staticmethod
    def cadence_metadata_path(npy_path: str) -> str:
        """Return the sibling .json path for a cadence's metadata. Public: the streaming
        loop (main.py) and the viz suite derive metadata paths for resume-skipped cadences
        whose CadenceResult was never rebuilt."""
        return os.path.splitext(npy_path)[0] + ".json"

    @staticmethod
    def _to_json_safe(obj):
        """
        Coerce h5py / numpy values into JSON-native types.

        h5py attributes can be bytes, numpy scalars, or numpy arrays — none of
        which json.dump handles by default. Walk the structure once and
        convert leaf nodes; everything else passes through.
        """
        if isinstance(obj, dict):
            return {str(k): DataPreprocessor._to_json_safe(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [DataPreprocessor._to_json_safe(v) for v in obj]
        if isinstance(obj, bytes):
            return obj.decode("utf-8", errors="replace")
        if isinstance(obj, np.ndarray):
            return DataPreprocessor._to_json_safe(obj.tolist())
        if isinstance(obj, (np.integer, np.floating, np.bool_)):
            return obj.item()
        return obj

    def _warn_unknown_receiver_band(self, band: str) -> None:
        with self._unknown_receiver_bands_lock:
            if band not in self._unknown_receiver_bands:
                self._unknown_receiver_bands.add(band)
                logger.warning(unknown_band_message(band))

    def _plan_tile_cadence(
        self,
        group: CadenceGroup,
        npy_path: str,
        *,
        h5_file_stats: list[dict[str, int | float]],
        h5_file_identities: list[list[int]],
    ) -> CadenceResult:
        """Publish the tile grid and its provenance without reading or writing pixels."""
        cadence_start_time = time.time()
        settings = self.config.inference
        time_bins = self.config.data.time_bins
        observations = [read_observation_geometry(path) for path in group.h5_paths]
        geometry = resolve_cadence_geometry(
            observations,
            time_bins=time_bins,
            bandwidth_mhz=settings.coarse_channel_bandwidth_mhz,
            width_override=settings.coarse_channel_width,
            detection_window_size=settings.detection_window_size,
        )
        log_cadence_geometry(f"Cadence {group.key}", geometry, group.h5_paths, time_bins)

        stamp_width = settings.stamp_width
        stride = tile_grid.tile_stride(self.config)
        starts = tile_grid.tile_starts(geometry.nchans, stamp_width, stride)
        n_tiles = len(starts)
        if not n_tiles:
            raise CadenceSkipError(
                "no_in_bounds_stamps",
                f"band has {geometry.nchans} channels for a stamp width of {stamp_width}",
            )
        receiver_regions = None
        if settings.skip_receiver_regions:
            band = band_label(
                _cadence_key_values(group.key, settings.cadence_group_by_cols).get("band")
            )
            n_grid_tiles = n_tiles
            starts = tile_grid.searchable_starts(
                starts, geometry.fch1, geometry.foff, stamp_width, band
            )
            n_tiles = len(starts)
            n_skipped_tiles = n_grid_tiles - n_tiles
            receiver_regions = tile_grid.receiver_region_record(band, n_grid_tiles, n_skipped_tiles)
            if not receiver_regions["known_band"]:
                self._warn_unknown_receiver_band(band)
            logger.info(
                f"Cadence {group.key}: skipped {n_skipped_tiles} of {n_grid_tiles} grid tiles "
                f"for receiver band {band!r}"
            )
            if not n_tiles:
                raise CadenceSkipError("no_searchable_tiles", "no grid tiles remain to search")
        factor = self.config.data.downsample_factor if settings.store_downsampled_stamps else 1
        metadata = {
            "key": group.key,
            "csv_path": group.csv_path,
            "h5_paths": group.h5_paths,
            "h5_file_stats": h5_file_stats,
            "h5_file_identities": h5_file_identities,
            "header": observations[0][1],
            "geometry": {
                "coarse_channel_width": geometry.coarse_channel_width,
                "n_coarse_channels": geometry.n_coarse_channels,
                "nchans": geometry.nchans,
                "fch1": geometry.fch1,
                "foff": geometry.foff,
                "tsamp": geometry.tsamp,
                "rows_available": geometry.rows_available,
                "fch1_offsets_mhz": geometry.fch1_offsets_mhz,
            },
            "stamp_starts": starts.tolist(),
            "stamp_width": stamp_width,
            "stored_width": stamp_width // factor,
            "downsample_factor_applied": factor,
            # NOTE: main._load_cadence_provenance recomputes these with the same expression
            # and compares exactly: keep the order of operations the same in both places.
            "stamp_frequencies_mhz": [
                float(geometry.fch1 + geometry.foff * (start + stamp_width // 2))
                for start in starts
            ],
            "overlap_search": settings.overlap_search,
            "overlap_fraction": settings.overlap_fraction if settings.overlap_search else None,
            "proposal": "tile_grid",
            "tile_stride": stride,
            "n_tiles": n_tiles,
            "inference_config_fingerprint": inference_config_fingerprint(self.config.to_dict()),
        }
        if receiver_regions is not None:
            metadata["receiver_regions"] = receiver_regions
        metadata_path = self.cadence_metadata_path(npy_path)
        with owned_tmp_path(metadata_path) as tmp_metadata_path:
            with open(tmp_metadata_path, "w") as f:
                json.dump(self._to_json_safe(metadata), f, separators=(",", ":"))
            os.replace(tmp_metadata_path, metadata_path)

        self.db.write_inference_cadence(
            npy_path=npy_path,
            status="preprocessed",
            tag=self.config.checkpoint.save_tag,
            csv_path=group.csv_path,
            cadence_key=group.key,
            cadence_identity=self.cadence_identity(group.h5_paths),
            n_stamps=n_tiles,
            duration_s=time.time() - cadence_start_time,
        )
        return CadenceResult(
            npy_path,
            group.h5_paths,
            group.key,
            n_tiles,
            metadata_path,
            tile_geometry=(geometry.nchans, geometry.fch1, geometry.foff),
        )

    # NOTE: come back to this later (does a cadence snippet get created if only 1 of the ON observations crosses the threshold, or all 3? should probably be all 3 as of now since models are trained on signals that don't yet drift out of frame?)
    def _process_cadence(
        self,
        group: CadenceGroup,
        npy_path: str,
        *,
        h5_file_stats: list[dict[str, int | float]] | None = None,
    ) -> CadenceResult:
        """
        Run energy detection on one cadence and write its stamp .npy at the given absolute
        npy_path. Raises CadenceSkipError when the cadence cannot produce stamps.

        Energy detection runs only on ON-source observations (positions 0, 2, 4 in ABACAD order);
        the hits found there define the frequency slices that get extracted from all 6
        observations. group is assumed to be a validated CadenceGroup with len(h5_paths) ==
        expected_obs. Each coarse channel is one fused task (read -> DC spike -> bandpass
        flatten -> vectorized threshold) on the persistent pool from
        start_energy_detection_pool(); only the small per-channel hit lists cross the process
        boundary, so no blocks, block-sized shared memory, or per-stage pools exist anymore.
        """
        # coarse_channel_log_interval is a progress-logging chunk size only (None -> n_processes);
        # actual parallelism is the persistent pool's worker count.
        log_interval = self.config.inference.coarse_channel_log_interval
        window_size = self.config.inference.detection_window_size
        step_size = self.config.inference.detection_step_size
        stat_threshold = self.config.inference.stat_threshold
        stamp_width = self.config.inference.stamp_width
        overlap_search = self.config.inference.overlap_search
        overlap_fraction = self.config.inference.overlap_fraction
        store_downsampled = self.config.inference.store_downsampled_stamps
        downsample_factor = self.config.data.downsample_factor if store_downsampled else 1
        time_bins = self.config.data.time_bins
        n_processes = self.config.manager.n_processes

        # Use the pre-read snapshot (#412) so a mid-extraction re-stage cannot certify
        # stamps or a refusal against different bytes the next time the cadence runs.
        if h5_file_stats is None:
            h5_file_stats = _observation_file_stats(group.h5_paths)

        observations = [read_observation_geometry(path) for path in group.h5_paths]
        geometry = resolve_cadence_geometry(
            observations,
            time_bins=time_bins,
            bandwidth_mhz=self.config.inference.coarse_channel_bandwidth_mhz,
            width_override=self.config.inference.coarse_channel_width,
            detection_window_size=window_size,
        )
        log_cadence_geometry(f"Cadence {group.key}", geometry, group.h5_paths, time_bins)
        header = observations[0][1]
        on_source_paths = [group.h5_paths[i] for i in (0, 2, 4)]
        primary_h5 = on_source_paths[0]
        n_chans, fch1, foff = geometry.nchans, geometry.fch1, geometry.foff
        coarse_channel_width = geometry.coarse_channel_width
        n_coarse_total = geometry.n_coarse_channels
        kept_channels: Sequence[int] = range(n_coarse_total)
        skipped_intervals: tuple[tuple[int, int], ...] = ()
        receiver_regions = None
        settings = self.config.inference
        if settings.skip_receiver_regions:
            band = band_label(
                _cadence_key_values(group.key, settings.cadence_group_by_cols).get("band")
            )
            receiver_regions = region_record(band)
            if not receiver_regions["known_band"]:
                self._warn_unknown_receiver_band(band)
            skipped_intervals = skipped_index_intervals(band, fch1, foff, n_chans)
            kept_channels = [
                ch
                for ch in kept_channels
                if not extent_skipped(
                    skipped_intervals,
                    ch * coarse_channel_width,
                    (ch + 1) * coarse_channel_width - 1,
                )
            ]
            n_skipped = n_coarse_total - len(kept_channels)
            receiver_regions.update(
                n_coarse_channels=n_coarse_total, n_skipped_coarse_channels=n_skipped
            )
            logger.info(
                f"Cadence {group.key}: skipped {n_skipped} of {n_coarse_total} coarse channels "
                f"for receiver band {band!r}"
            )
            if not kept_channels:
                raise CadenceSkipError(
                    "no_searchable_channels", "no coarse channels remain to search"
                )
        n_kept = len(kept_channels)

        logger.info(
            f"Cadence {group.key}: n_chans={n_chans}, coarse channels={n_coarse_total}, "
            f"coarse channel width={coarse_channel_width}, ON-source files={len(on_source_paths)}"
        )

        # The flattener depends on the file's actual coarse count (PFB folds
        # adjacent-channel leakage), so it can only be built once n_coarse_total is known.
        bandpass_flatten = self._get_bandpass_flattener(n_coarse_total, coarse_channel_width)
        pfb_active = bandpass_flatten.func is _pfb_flatten_bandpass

        if self.config.inference.bandpass_debug_plot:
            try:
                self._plot_bandpass_overlay(
                    primary_h5,
                    n_coarse_total,
                    coarse_channel_width,
                    bandpass_flatten,
                    channels=kept_channels,
                )
            except Exception as e:
                logger.error(f"Cadence {group.key}: bandpass overlay plot failed: {e}")

        cadence_start_time = time.time()

        # Aggregate hits across all ON-source files, plus the per-ON-file summary histogram
        # of every window statistic (for the ed_stat_distributions figure)
        all_hits: list[tuple] = []  # (abs_idx, stat, p)
        stat_hists = np.zeros((len(on_source_paths), len(ED_STAT_HIST_EDGES) - 1), dtype=np.int64)

        # One fused, ORDERED, file-major imap over all three ON files (#298 I6): the old
        # one-drained-imap-per-file shape paid three straggler tails per cadence and left
        # the pool idle between files. Ordered iteration makes all_hits assembly
        # byte-identical to the per-file loops (file 0's channels, then file 1's, ...),
        # and the task position recovers the ON-file index for the per-file histograms.
        # The per-file read_ed_on{1..3} spans collapse into one read_ed span.
        logger.info(
            f"Cadence {group.key}: running energy detection on "
            f"{len(on_source_paths)} ON-source files x {n_kept} coarse channels"
        )
        # Progress-log points per ON file (#301): an explicit coarse_channel_log_interval
        # keeps the historical every-N-channels cadence; the None default logs at ~25%
        # milestones instead of every n_processes channels — the per-channel progress
        # lines were a measured 62% of a run's total log volume, all Slack-bound
        # (~594k lines over a full catalog).
        if log_interval is not None:
            step = max(1, log_interval)
            progress_points = set(range(step, n_kept + 1, step)) | {n_kept}
        else:
            progress_points = {max(1, (n_kept * q) // 4) for q in (1, 2, 3, 4)}
        with stage_timer("read_ed"):
            # Residual-flatness sanity check — primary ON file only (the static response is
            # a property of the backend, shared by every file). Runs ON THE POOL alongside
            # energy detection (#298 I6): the serial parent-side version idled all workers
            # for its ~27 chunk-stripe band reads; the median + warning still land once per
            # cadence, after the ED drain below.
            pfb_check = (
                self._start_pfb_response_check(
                    primary_h5,
                    n_coarse_total,
                    coarse_channel_width,
                    bandpass_flatten,
                    channels=kept_channels,
                )
                if pfb_active
                else None
            )

            # The few channels whose despiked integrated spectra feed the persisted
            # bandpass envelopes (#301) — primary ON file only, same sampling as the
            # figure this replaces; the spectra ride back with the ED results, so no
            # extra h5 reads happen at all
            envelope_channels = set(
                self._sample_channel_indices(n_coarse_total, channels=kept_channels)
            )
            tasks = [
                (
                    on_h5,
                    ch,
                    coarse_channel_width,
                    time_bins,
                    bandpass_flatten,
                    window_size,
                    step_size,
                    stat_threshold,
                    on_h5 == primary_h5 and ch in envelope_channels,
                    skipped_intervals,
                )
                for on_h5 in on_source_paths
                for ch in kept_channels
            ]

            if self._ed_pool is not None:
                # imap (ordered, chunksize 1) keeps every worker busy across the whole
                # cadence while results stream back for progress logging
                channel_hits_iter = self._ed_pool.imap(_energy_detect_channel_worker, tasks)
            else:
                if n_processes > 1:
                    logger.info(
                        "Energy detection running sequentially: no persistent pool "
                        "started (call start_energy_detection_pool() to parallelize)"
                    )
                channel_hits_iter = map(_energy_detect_channel_worker, tasks)

            integrated_by_channel: dict[int, np.ndarray] = {}
            for done, (channel_hits, channel_hist, integrated) in enumerate(channel_hits_iter):
                on_source_idx, channel_position = divmod(done, n_kept)
                file_done = channel_position + 1
                all_hits.extend(channel_hits)
                stat_hists[on_source_idx] += channel_hist
                if integrated is not None:
                    integrated_by_channel[kept_channels[channel_position]] = integrated
                if file_done in progress_points:
                    logger.info(
                        f"  Coarse channel {file_done}/{n_kept} of ON-source "
                        f"{on_source_idx + 1}/{len(on_source_paths)}"
                    )

            if pfb_check is not None:
                self._finish_pfb_response_check(pfb_check, primary_h5)

        # Persisted bandpass envelopes (#301): decimated raw/flattened/overlay lines per
        # sampled channel, computed from the spectra that rode back with ED. Viz-only —
        # a failure degrades one figure, never the cadence.
        bandpass_envelopes = None
        try:
            bandpass_envelopes = self._build_bandpass_envelopes(
                integrated_by_channel, bandpass_flatten, pfb_active
            )
        except Exception as e:
            logger.warning(f"Cadence {group.key}: bandpass envelope computation failed ({e})")

        logger.info(f"Cadence {group.key}: {len(all_hits)} raw hits across ON-source files")

        # NOTE: come back to this later (what's the trade-off for doing dedup vs not? e.g. lower storage & compute, but higher FNR or lower DR sensitivity?)
        # Deduplicate: greedy merge of any pair within stamp_width // 2
        with stage_timer("dedup"):
            merged_hits = self._deduplicate_hits(all_hits, stamp_width)
        logger.info(
            f"Cadence {group.key}: {len(merged_hits)} hits after deduplication "
            f"(stamp_width={stamp_width})"
        )

        if not merged_hits:
            raise CadenceSkipError("no_hits", "no hits survived")

        stamp_centers = stamp_starts_from_hits(
            merged_hits, stamp_width, overlap_search, overlap_fraction, n_chans
        )
        stamp_centers = filter_skipped_stamps(stamp_centers, stamp_width, skipped_intervals)
        if not stamp_centers:
            raise CadenceSkipError("no_in_bounds_stamps", "no valid in-bounds stamps")

        # Extract stamps into a memmap-backed .npy so worker processes can fill disjoint
        # (obs_file, stamp-range) slices in parallel. The previous sequential per-file loop
        # over all 6 observations (single-threaded reads + bitshuffle chunk decompression)
        # was the dominant, GPU-idle cost of CSV inference.
        #
        # Stamps are downsampled along frequency at extraction time (downsample_factor > 1,
        # the store_downsampled_stamps default), so the stored width is stamp_width //
        # downsample_factor — an ~8x storage cut at defaults that also removes the separate
        # downsample pass from load_inference_data.
        #
        # Atomicity is unchanged: the memmap is written to a .tmp sibling and we os.replace()
        # it onto the canonical name only after every worker finishes, so the resume path
        # (which treats npy_path's existence as proof of a complete write) still holds.
        n_stamps = len(stamp_centers)
        stored_width = stamp_width // downsample_factor
        directory, filename = os.path.split(npy_path)
        sweep_abandoned_tmps(
            directory, stem=os.path.splitext(filename)[0], context=f"Cadence {group.key}: "
        )
        with owned_tmp_path(npy_path, suffix=".npy") as tmp_npy_path:
            # NOTE: np.lib.format.open_memmap is a semi-public numpy API (stable across 1.x and
            # documented via np.lib.format); revisit if a future numpy bump moves it
            memmap = np.lib.format.open_memmap(
                tmp_npy_path,
                mode="w+",
                dtype=np.float32,
                shape=(n_stamps, len(group.h5_paths), time_bins, stored_width),
            )
            memmap.flush()
            del memmap  # header + full-size file are on disk; workers reopen it in r+ mode

            stamp_starts = [start for start, _, _ in stamp_centers]
            # Split each obs file's (already start-sorted) stamps into contiguous chunks so more
            # than len(h5_paths) workers can run, while keeping each worker's reads sequential to
            # preserve the hdf5 chunk-cache reuse that the sort above buys us. Oversubscribe to
            # ~_EXTRACT_TASKS_PER_WORKER tasks per worker so the stage's final wave is a fraction
            # of one task instead of doubling the makespan (see the constant's rationale).
            chunks_per_file = max(
                1, -(-(_EXTRACT_TASKS_PER_WORKER * n_processes) // len(group.h5_paths))
            )  # ceil div
            chunk_size = max(1, -(-n_stamps // chunks_per_file))  # ceil div
            # Chunk-cache kwargs are a pure function of each file's layout — computed once per
            # obs file here instead of once per task in the workers (#301: ~2 redundant
            # network-FS open/inspect cycles x ~132 tasks per cadence; the same hoist the
            # PFB-check tasks already used)
            cache_kwargs = {
                obs_h5: _chunk_cache_kwargs(obs_h5, time_bins) for obs_h5 in group.h5_paths
            }
            tasks = [
                (
                    tmp_npy_path,
                    obs_idx,
                    obs_h5,
                    stamp_starts[base : base + chunk_size],
                    base,
                    time_bins,
                    stamp_width,
                    downsample_factor,
                    cache_kwargs[obs_h5],
                )
                for obs_idx, obs_h5 in enumerate(group.h5_paths)
                for base in range(0, n_stamps, chunk_size)
            ]

            with stage_timer("extract"):
                if self._ed_pool is not None and len(tasks) > 1:
                    # Reuse the persistent energy-detection pool — extraction workers are plain
                    # (no shared memory), so the same pool serves both stages without churn.
                    # imap_unordered: workers write disjoint absolute rows (base_idx offsets),
                    # so completion order is irrelevant and stragglers backfill immediately.
                    for _ in self._ed_pool.imap_unordered(_extract_stamps_worker, tasks):
                        pass
                else:
                    for task in tasks:
                        _extract_stamps_worker(task)

                os.replace(tmp_npy_path, npy_path)

        metadata_path = self.cadence_metadata_path(npy_path)
        # Per-stamp frequency = center bin's frequency, computed from header's fch1/foff
        half = stamp_width // 2
        stamp_freqs_mhz = [float(fch1 + foff * (start + half)) for start, _, _ in stamp_centers]
        stamp_stats = [float(s) for _, s, _ in stamp_centers]
        stamp_pvals = [float(p) for _, _, p in stamp_centers]

        # Pre-binned hit-frequency histograms (#301): a fixed per-cadence grid spanning
        # the file band, fine enough (_HIT_HIST_BINS) that the viz suite's rebinning onto
        # its global axis is visually exact. The exact raw-hit min/max ride along so the
        # figure reproduces the historical axis bounds. merged_hits is non-empty here and
        # all_hits ⊇ merged_hits, so the min/max are well-defined.
        raw_freq_values = np.array([fch1 + foff * idx for idx, _, _ in all_hits])
        merged_freq_values = np.array([fch1 + foff * idx for idx, _, _ in merged_hits])
        band_lo = min(fch1, fch1 + foff * n_chans)
        band_hi = max(fch1, fch1 + foff * n_chans)
        band_edges = np.linspace(band_lo, band_hi, _HIT_HIST_BINS + 1)
        hit_spectrum_hist = {
            "freq_lo": float(band_lo),
            "freq_hi": float(band_hi),
            "n_bins": _HIT_HIST_BINS,
            "raw_counts": np.histogram(raw_freq_values, bins=band_edges)[0].tolist(),
            "merged_counts": np.histogram(merged_freq_values, bins=band_edges)[0].tolist(),
            "raw_freq_min": float(raw_freq_values.min()),
            "raw_freq_max": float(raw_freq_values.max()),
        }

        metadata = {
            "key": group.key,
            "csv_path": group.csv_path,
            "h5_paths": group.h5_paths,
            # Per-file (size, mtime) snapshotted before this cadence's first h5 read
            # (#412), aligned with h5_paths — compared by the resume guard so an h5
            # re-staged/repaired at the same path re-extracts instead of silently serving
            # stale stamps. Sidecar-only: keeping these OUT of the cache key means a
            # benign re-stage never churns keys.
            "h5_file_stats": h5_file_stats,
            "header": header,
            "geometry": {
                "coarse_channel_width": coarse_channel_width,
                "n_coarse_channels": n_coarse_total,
                "nchans": n_chans,
                "fch1": fch1,
                "foff": foff,
                "tsamp": geometry.tsamp,
                "rows_available": geometry.rows_available,
                "fch1_offsets_mhz": geometry.fch1_offsets_mhz,
            },
            "stamp_starts": [int(start) for start, _, _ in stamp_centers],
            "stamp_width": stamp_width,
            "stored_width": stored_width,
            "downsample_factor_applied": downsample_factor,
            "stamp_frequencies_mhz": stamp_freqs_mhz,
            "stamp_statistics": stamp_stats,
            "stamp_pvalues": stamp_pvals,
            "overlap_search": overlap_search,
            "overlap_fraction": overlap_fraction if overlap_search else None,
            # Energy-detection provenance for the visualization suite: the all-window
            # statistic histograms (per ON file, fixed log-spaced bins) and the pre-binned
            # hit-frequency histograms (hit spectrum + funnel figures). Raw per-hit
            # frequency lists are no longer stored (#301 — this discharges the old
            # pre-binning NOTE): they ran ~19 MB of JSON on an RFI-dense cadence and had
            # exactly one consumer, the hit-spectrum figure, which now rebins
            # hit_spectrum_hist instead. The post-dedup merged list stays (small, the
            # scientifically meaningful set); raw counts survive in n_raw_hits + the
            # histogram.
            "ed_stat_hist": {
                "bin_edges": [float(e) for e in ED_STAT_HIST_EDGES],
                "counts_per_on_file": stat_hists.tolist(),
            },
            "n_raw_hits": len(all_hits),
            "n_merged_hits": len(merged_hits),
            "hit_spectrum_hist": hit_spectrum_hist,
            "merged_hit_frequencies_mhz": [float(fch1 + foff * idx) for idx, _, _ in merged_hits],
            "bandpass_envelopes": bandpass_envelopes,
            # The ED config these stamps were produced under (#298 I3) — checked by the
            # resume guard before an existing .npy is reused
            "ed_config_fingerprint": preprocessing_config_fingerprint(self.config.to_dict()),
        }
        if receiver_regions is not None:
            metadata["receiver_regions"] = receiver_regions
        # Per-run-unique tmp + compact separators (#298 I3 + rider): the metadata sidecar
        # shares the cross-run cache directory (same clobber race as the .npy tmp), and
        # indent=2 over the 1e4-1e5-float hit lists cost ~0.5-1.5 s per cadence ON THE
        # PREFETCH CRITICAL PATH for purely cosmetic whitespace.
        with owned_tmp_path(metadata_path) as tmp_metadata_path:
            with open(tmp_metadata_path, "w") as f:
                json.dump(self._to_json_safe(metadata), f, separators=(",", ":"))
            os.replace(tmp_metadata_path, metadata_path)

        # NOTE: the full gc.collect() that used to run here sat on the PREFETCH thread's
        # critical path (once per cadence, ~0.3 s with TF loaded, GIL held against the
        # encode feed) and freed nothing refcounting doesn't (#298 I7)

        # Record the stage transition in the inference_cadences run manifest. Written only
        # when preprocessing actually ran (the resume path never re-writes it); a crash
        # between the os.replace above and this write just loses an informational row —
        # resume keys off the .npy's existence, and the 'inferred' row keys off inference.
        self.db.write_inference_cadence(
            npy_path=npy_path,
            status="preprocessed",
            tag=self.config.checkpoint.save_tag,
            csv_path=group.csv_path,
            cadence_key=group.key,
            cadence_identity=self.cadence_identity(group.h5_paths),
            n_stamps=n_stamps,
            duration_s=time.time() - cadence_start_time,
        )

        logger.info(
            f"Cadence {group.key}: wrote {n_stamps} stamps -> "
            f"{npy_path} (metadata: {metadata_path})"
        )

        # Record for the disk-leak guard: a later retry attempt that resumes this .npy
        # (kept because this attempt's inference failed) is still this run's work to prune
        self._extracted_this_run.add(npy_path)
        return CadenceResult(
            npy_path=npy_path,
            h5_paths=group.h5_paths,
            key=group.key,
            n_hits=n_stamps,
            metadata_path=metadata_path,
            freshly_extracted=True,
        )

    def _get_bandpass_flattener(
        self, num_coarse_channels: int, width: int
    ) -> Callable[[np.ndarray], np.ndarray]:
        """
        Return the configured bandpass-flattening callable for energy detection.

        The callable takes one coarse channel of shape (time_bins, coarse_channel_width) and
        returns the flattened channel; it must be picklable (a functools.partial over a
        module-level function) so pool workers can receive it in their task args.

        num_coarse_channels is the *file's* actual coarse-channel count
        (n_chans // coarse_channel_width) — the PFB response folds adjacent-channel leakage,
        so it depends on how many coarse channels the recording actually has. Files with a
        single coarse channel can't support the fold and fall back to the spline flattener
        with a warning.
        """
        method = self.config.inference.bandpass_method
        if method == "pfb":
            if num_coarse_channels >= 2:
                response_path = self._ensure_pfb_response_file(
                    width,
                    num_coarse_channels,
                    self.config.inference.pfb_taps_per_channel,
                )
                return functools.partial(_pfb_flatten_bandpass, response_path=response_path)
            logger.warning(
                "bandpass_method='pfb' requires >= 2 coarse channels to fold adjacent-channel "
                f"leakage, but this file has {num_coarse_channels}; falling back to the "
                "spline flattener for this cadence"
            )
        elif method != "spline":
            raise ValueError(f"Unknown bandpass_method {method!r}; expected 'pfb' or 'spline'")
        return functools.partial(
            _spline_flatten_bandpass, spl_order=self.config.inference.spline_order
        )

    def _sweep_cache_dir_once(self, cache_dir: str) -> None:
        """Reclaim abandoned temporaries in a cache directory, once per preprocessor: this is
        what finds one lying next to a file that later runs find complete and never rewrite."""
        if cache_dir not in self._swept_cache_dirs:
            sweep_abandoned_tmps(cache_dir)
            self._swept_cache_dirs.add(cache_dir)

    def _ensure_pfb_response_file(
        self, fine_per_coarse: int, num_coarse_channels: int, taps_per_channel: int
    ) -> str:
        """Return the strictly verified PFB cache file for inference workers."""
        cache_dir = os.path.join(self.config.data_path, "cache", "pfb")
        self._sweep_cache_dir_once(cache_dir)
        path, _ = ensure_pfb_response(
            cache_dir,
            fine_per_coarse,
            num_coarse_channels,
            taps_per_channel,
        )
        return path

    @staticmethod
    def _sample_channel_indices(
        n_coarse_total: int,
        num: int = _BANDPASS_SAMPLE_CHANNELS,
        *,
        channels: Sequence[int] | None = None,
    ) -> list[int]:
        """Pick up to `num` coarse-channel indices evenly across the band."""
        if channels is None:
            channels = range(n_coarse_total)
        num = min(num, len(channels))
        return sorted({channels[int(i)] for i in np.linspace(0, len(channels) - 1, num=num)})

    def _read_despiked_channel(self, h5_path: str, channel_index: int, width: int) -> np.ndarray:
        """Read one coarse channel as float64 with the DC spike interpolated away — the same
        preparation the energy-detection workers apply before bandpass flattening."""
        time_bins = self.config.data.time_bins
        start = channel_index * width
        with h5py.File(h5_path, "r") as hf:
            channel = hf["data"][:time_bins, 0, start : start + width].astype(np.float64)
        _remove_dc_spike(channel, width, 1)
        return channel

    def _flattened_edge_mid_ratio(
        self,
        h5_path: str,
        channel_index: int,
        response: np.ndarray,
        open_kwargs: dict | None = None,
    ) -> float:
        """Config-bound wrapper over _flattened_edge_mid_ratio_banded (the module-level body
        is shared with the pool-side _pfb_ratio_worker, #298 I6)."""
        return _flattened_edge_mid_ratio_banded(
            h5_path,
            channel_index,
            response,
            response.size,
            self.config.data.time_bins,
            open_kwargs,
        )

    def _build_bandpass_envelopes(
        self,
        integrated_by_channel: dict[int, np.ndarray],
        bandpass_flatten: functools.partial,
        pfb_active: bool,
    ) -> list[dict] | None:
        """Decimated raw/flattened/overlay integrated-spectrum lines for the sampled coarse
        channels, persisted in the metadata sidecar (#301) so the bandpass-flattening viz
        figure renders from ~KB of stored points instead of re-reading (cold) coarse
        channels from the .h5 at viz time (measured 114 s = 74% of a cached rerun's viz
        span). Exact w.r.t. the figure's own math: the PFB divide and the spline
        subtraction both commute with the time mean, and the workers integrate in float64
        over the same despiked channel the figure would read."""
        if not integrated_by_channel:
            return None
        envelopes: list[dict] = []
        for ch in sorted(integrated_by_channel):
            raw_int = np.asarray(integrated_by_channel[ch], dtype=np.float64)
            if pfb_active:
                response = _load_pfb_response(bandpass_flatten.keywords["response_path"])
                flat_int = raw_int / np.maximum(response, 1e-10)
                overlay = response * (float(raw_int @ response) / float(response @ response))
                overlay_label = "scaled PFB response H"
            else:
                overlay = _fit_channel_bandpass(
                    raw_int, raw_int.shape[0], self.config.inference.spline_order
                )
                flat_int = raw_int - overlay
                overlay_label = "spline fit"
            entry: dict = {"channel": int(ch), "overlay_label": overlay_label}
            for name, line in (("raw", raw_int), ("flat", flat_int), ("overlay", overlay)):
                idx, values = _decimate_for_plot(np.asarray(line), _ENVELOPE_MAX_POINTS)
                entry[name] = {"idx": [int(i) for i in idx], "values": [float(v) for v in values]}
            envelopes.append(entry)
        return envelopes

    def _warn_on_pfb_response_mismatch(
        self,
        h5_path: str,
        n_coarse_total: int,
        width: int,
        *,
        channels: Sequence[int] | None = None,
    ) -> None:
        """
        Residual-flatness sanity check of the static PFB response against the recording (after
        the bliss `validate` flag): flatten several coarse channels — sampled evenly across the
        band — with the active response H, and log an INFORMATIONAL warning once per file
        (never per channel) when the median flattened edge/mid power ratio deviates from 1.0
        by more than _PFB_RESIDUAL_FLATNESS_TOL.

        This directly measures the operational question — does dividing by H actually flatten
        the data? — so, unlike the raw-vs-pure-ratio comparison it replaced, the
        analog-frontend passband tilt contributes only a small residual baseline rather than
        the entire statistic (and #180's characterization bounds the response-model error at
        ~1e-5, so H itself is not a confounder). The residual still includes that frontend
        tilt and any edge RFI, so a moderate deviation can be benign and the threshold stays
        provisional/informational until the deferred pfb_taps-vs-backend characterization
        fixes the legitimate baseline; a LARGE or CONSISTENT deviation (across many files) is
        the actionable signal of a wrong --pfb-taps-per-channel. Only the edge and mid bands
        of each sampled channel are read (see _flattened_edge_mid_ratio), keeping the check
        cheap; it runs on the cadence's primary ON file only, since the response is a static
        property of the backend shared by every file.
        """
        try:
            response = gen_coarse_channel_response(
                width, n_coarse_total, self.config.inference.pfb_taps_per_channel
            )
            open_kwargs = _chunk_cache_kwargs(h5_path, time_bins=self.config.data.time_bins)
            ratios = [
                self._flattened_edge_mid_ratio(h5_path, ch, response, open_kwargs)
                for ch in self._sample_channel_indices(
                    n_coarse_total, _PFB_MISMATCH_SAMPLE_CHANNELS, channels=channels
                )
            ]
        except Exception as e:
            logger.warning(f"PFB static-response sanity check failed for {h5_path}: {e}")
            return

        self._log_pfb_ratio_verdict(ratios, h5_path)

    def _start_pfb_response_check(
        self,
        h5_path: str,
        n_coarse_total: int,
        width: int,
        bandpass_flatten: functools.partial,
        *,
        channels: Sequence[int] | None = None,
    ):
        """
        Run the residual-flatness check on the worker pool instead of the parent (#298 I6):
        submit one small task per sampled channel via map_async and return the handle for
        _finish_pfb_response_check. The parent-side serial version idled every worker for
        its ~27 chunk-stripe band reads; pool-side, the reads overlap energy detection and
        the warning semantics are unchanged (same per-cadence cadence, same median of
        bit-identical ratios). Falls back to the synchronous check (returning None) when no
        pool exists; a failure to start is logged and swallowed — the check is
        informational and must never fail the cadence.
        """
        if self._ed_pool is None:
            self._warn_on_pfb_response_mismatch(h5_path, n_coarse_total, width, channels=channels)
            return None
        try:
            time_bins = self.config.data.time_bins
            response_path = bandpass_flatten.keywords["response_path"]
            open_kwargs = _chunk_cache_kwargs(h5_path, time_bins)
            tasks = [
                (h5_path, ch, width, time_bins, response_path, open_kwargs)
                for ch in self._sample_channel_indices(
                    n_coarse_total, _PFB_MISMATCH_SAMPLE_CHANNELS, channels=channels
                )
            ]
            return self._ed_pool.map_async(_pfb_ratio_worker, tasks)
        except Exception as e:
            logger.warning(f"PFB static-response sanity check failed to start for {h5_path}: {e}")
            return None

    def _finish_pfb_response_check(self, pfb_check, h5_path: str) -> None:
        """Collect the pool-side ratios (all tasks have drained by the time the fused ED
        imap completes) and emit the same once-per-file verdict as the synchronous check."""
        try:
            ratios = pfb_check.get()
        except Exception as e:
            logger.warning(f"PFB static-response sanity check failed for {h5_path}: {e}")
            return
        self._log_pfb_ratio_verdict(ratios, h5_path)

    def _log_pfb_ratio_verdict(self, ratios: list[float], h5_path: str) -> None:
        """Median the sampled flattened edge/mid ratios and warn once per file when the
        deviation from 1.0 exceeds _PFB_RESIDUAL_FLATNESS_TOL (informational — see
        _warn_on_pfb_response_mismatch's docstring for the interpretation contract)."""
        taps = self.config.inference.pfb_taps_per_channel
        # Median (not mean) so a single RFI-heavy sampled channel doesn't skew the statistic.
        median = float(np.median(ratios))
        deviation = abs(median - 1.0)
        if deviation > _PFB_RESIDUAL_FLATNESS_TOL:
            logger.warning(
                f"{h5_path}: median flattened edge/mid power ratio {median:.3f} deviates from "
                f"1.0 by {deviation:.1%} after dividing by the static PFB response "
                f"(residual-flatness sanity check — informational). The residual also reflects "
                f"analog-frontend tilt and edge RFI the response does not model, so a moderate "
                f"deviation can be benign. Investigate a large or consistent deviation across "
                f"many files: it may mean --pfb-taps-per-channel (currently {taps}) is wrong "
                f"for this backend, in which case --bandpass-method spline is the data-driven "
                f"fallback."
            )

    def _plot_bandpass_overlay(
        self,
        h5_path: str,
        n_coarse_total: int,
        width: int,
        bandpass_flatten: Callable[[np.ndarray], np.ndarray],
        *,
        channels: Sequence[int] | None = None,
    ) -> None:
        """
        Opt-in debug artifact (--bandpass-debug-plot): for a few coarse channels sampled evenly
        across the band of the cadence's primary ON-source file, plot the time-integrated
        spectrum raw vs flattened, overlaying the model being removed (the scaled PFB response
        H, or the spline fit). Saved under {output_path}/plots/inference/{save_tag}/. Deliberately
        minimal — PR-08's inference visualization suite formalizes this figure.

        Uses matplotlib's object-oriented Figure API rather than pyplot: _process_cadence runs
        on the streaming-inference prefetch thread, and pyplot's global figure registry is not
        thread-safe.
        """
        from matplotlib.figure import Figure  # noqa: PLC0415

        pfb_active = bandpass_flatten.func is _pfb_flatten_bandpass
        sampled = self._sample_channel_indices(n_coarse_total, channels=channels)

        fig = Figure(figsize=(14, 3.2 * len(sampled)))
        axes = fig.subplots(len(sampled), 2, squeeze=False)
        for row, ch in enumerate(sampled):
            channel = self._read_despiked_channel(h5_path, ch, width)
            raw = channel.mean(axis=0)
            flat = np.asarray(bandpass_flatten(channel)).mean(axis=0)
            if pfb_active:
                response = gen_coarse_channel_response(
                    width, n_coarse_total, self.config.inference.pfb_taps_per_channel
                )
                # Least-squares scale so the unit-peak response overlays the raw spectrum
                overlay = response * (float(raw @ response) / float(response @ response))
                overlay_label = "scaled PFB response H"
            else:
                overlay = _fit_channel_bandpass(raw, width, self.config.inference.spline_order)
                overlay_label = "spline fit"

            ax_raw, ax_flat = axes[row]
            # Decimated to a min/max envelope: full-resolution lines are ~1M points each at
            # GBT scale, which makes rendering slow and memory-heavy for no visual gain.
            ax_raw.plot(
                *_decimate_for_plot(raw), lw=0.6, color="tab:blue", label="raw integrated spectrum"
            )
            ax_raw.plot(
                *_decimate_for_plot(overlay),
                lw=1.2,
                ls="--",
                color="tab:orange",
                label=overlay_label,
            )
            ax_raw.set_ylabel(f"coarse channel {ch}\nintegrated power")
            ax_flat.plot(
                *_decimate_for_plot(flat),
                lw=0.6,
                color="tab:green",
                label="flattened integrated spectrum",
            )
            if row == 0:
                ax_raw.legend(loc="upper right", fontsize=8)
                ax_flat.legend(loc="upper right", fontsize=8)
            if row == len(sampled) - 1:
                ax_raw.set_xlabel("fine channel (within coarse channel)")
                ax_flat.set_xlabel("fine channel (within coarse channel)")

        method = "pfb" if pfb_active else "spline"
        fig.suptitle(f"Bandpass flattening overlay ({method}): {os.path.basename(h5_path)}")
        fig.tight_layout()

        tag = self.config.checkpoint.save_tag
        display_tag_value = display_tag(tag, get_machine_name())
        save_dir = os.path.join(self.config.output_path, "plots", "inference", display_tag_value)
        os.makedirs(save_dir, exist_ok=True)
        # Named after the plotted ON file (matching the suptitle), not the stamp .npy: the
        # #412 content-addressed stamp basename is an opaque hash, useless to the human this
        # debug artifact exists for.
        stem = os.path.splitext(os.path.basename(h5_path))[0]
        out_path = os.path.join(save_dir, f"bandpass_overlay_{stem}_{display_tag_value}.png")
        # No close/registry bookkeeping needed: an OO-API Figure is garbage-collected
        fig.savefig(out_path, dpi=120)
        logger.info(f"Saved bandpass overlay debug plot: {out_path}")

    # NOTE: come back to this later (what's the trade-off for doing dedup vs not? e.g. lower storage & compute, but higher FNR or lower DR sensitivity?)
    @staticmethod
    def _deduplicate_hits(hits: list[tuple], stamp_width: int) -> list[tuple]:
        """
        Greedy merge of hits whose centers are within stamp_width // 2,
        keeping the one with the higher statistic.
        """
        if not hits:
            return []
        # Stable argsort on the center index alone — the identical permutation to the old
        # sorted(key=lambda h: h[0]) (stability preserves input order on ties), without
        # comparing ~1e6 Python tuples on RFI-dense cadences (#298 rider; this runs
        # serially on the prefetch critical path)
        centers = np.fromiter((h[0] for h in hits), dtype=np.int64, count=len(hits))
        sorted_hits = [hits[i] for i in np.argsort(centers, kind="stable")]
        half = stamp_width // 2
        merged: list[tuple] = [sorted_hits[0]]
        for h in sorted_hits[1:]:
            prev = merged[-1]
            if h[0] - prev[0] < half:
                if h[1] > prev[1]:
                    merged[-1] = h
            else:
                merged.append(h)
        return merged
