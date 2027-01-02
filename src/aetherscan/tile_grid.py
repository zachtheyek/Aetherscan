"""Place, read, and normalize blocks of tiles on the absolute fine-channel grid."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from itertools import pairwise
from typing import TYPE_CHECKING, Any

from aetherscan.receiver_bands import RECEIVER_BANDS, is_skipped

if TYPE_CHECKING:
    import numpy as np

    from aetherscan.config import Config
    from aetherscan.location_probe import LocationReader, ProbeContext


TILE_BLOCK_BYTES = 2**30


def _default_reader() -> LocationReader:
    from aetherscan.location_probe import HDF5LocationReader  # noqa: PLC0415

    return HDF5LocationReader()


@dataclass
class TileSource:
    """Observation files and the input contract for reading blocks of tiles."""

    h5_paths: list[str]
    config: Config
    data_dtypes: Mapping[str, np.dtype[Any]]
    reader: LocationReader = field(default_factory=_default_reader)


def block_tile_count(config: Config, step: int) -> int:
    """Fit whole encoder steps in the stored tile budget, with at least one step."""
    if step <= 0:
        raise ValueError(f"step must be positive, got {step}")
    width = config.inference.stamp_width
    if config.inference.store_downsampled_stamps:
        width //= config.data.downsample_factor
    tile_bytes = config.data.num_observations * config.data.time_bins * width * 4
    return max(step, (TILE_BLOCK_BYTES // tile_bytes) // step * step)


def grid_stride(
    stamp_width: int,
    overlap_search: bool,
    overlap_fraction: float,
    downsample_factor: int,
    store_downsampled: bool,
) -> int:
    """Return the grid step, falling back to the stamp width for a zero offset."""
    stride = (int(overlap_fraction * stamp_width) or stamp_width) if overlap_search else stamp_width
    if not 0 < stride <= stamp_width or (store_downsampled and stride % downsample_factor):
        raise ValueError(
            f"Invalid tile stride {stride} from inference.stamp_width={stamp_width}, "
            f"inference.overlap_fraction={overlap_fraction}, "
            f"and data.downsample_factor={downsample_factor}: "
            "stride must be positive, at most the stamp width (a wider stride leaves gaps), "
            "and divisible by the factor for downsampled storage"
        )
    return stride


def tile_stride(config: Config) -> int:
    """Return the grid step using the cascade's overlap offset when configured."""
    settings = config.inference
    return grid_stride(
        settings.stamp_width,
        settings.overlap_search,
        settings.overlap_fraction,
        config.data.downsample_factor,
        settings.store_downsampled_stamps,
    )


def tile_starts(nchans: int, stamp_width: int, stride: int) -> np.ndarray:
    """Return absolute starts of the grid's fully contained tiles.

    When the band's length is not a multiple of the stride, the channels after the last
    tile (fewer than one stride) lie in no tile.
    """
    import numpy as np  # noqa: PLC0415

    if stamp_width <= 0 or stride <= 0:
        raise ValueError(f"stamp_width and stride must be positive, got {stamp_width} and {stride}")
    return np.arange(0, nchans - stamp_width + 1, stride, dtype=np.int64)


def searchable_starts(
    starts: np.ndarray, fch1: float, foff: float, width: int, band: str
) -> np.ndarray:
    """Keep tiles whose closed frequency extents are searchable in the receiver band."""
    import numpy as np  # noqa: PLC0415

    kept = []
    for start in starts:
        first = fch1 + foff * start
        last = fch1 + foff * (start + width - 1)
        if not is_skipped(band, min(first, last), max(first, last)):
            kept.append(start)
    return np.asarray(kept, dtype=starts.dtype)


def receiver_region_record(band: str, n_grid_tiles: int, n_skipped_tiles: int) -> dict:
    """Describe the receiver filter and its tile counts in sidecar JSON types."""
    receiver = RECEIVER_BANDS.get(band)
    return {
        "band": band,
        "known_band": receiver is not None,
        "range_mhz": list(receiver["range_mhz"]) if receiver is not None else None,
        "notches_mhz": (
            [list(notch) for notch in receiver["notches_mhz"]] if receiver is not None else []
        ),
        "n_grid_tiles": n_grid_tiles,
        "n_skipped_tiles": n_skipped_tiles,
    }


def tile_blocks(starts: np.ndarray, block_tiles: int, stride: int) -> Iterator[range]:
    """Return index ranges of consecutive tiles, breaking blocks at gaps."""
    import numpy as np  # noqa: PLC0415

    if block_tiles <= 0:
        raise ValueError(f"block_tiles must be positive, got {block_tiles}")
    boundaries = [0, *(np.flatnonzero(np.diff(starts) != stride) + 1).tolist(), len(starts)]
    return (
        range(start, min(start + block_tiles, end))
        for first, end in pairwise(boundaries)
        for start in range(first, end, block_tiles)
    )


def check_tile_starts(starts: np.ndarray, config: Config) -> None:
    """Check the increasing starts and shared downsampling phase needed to read tiles."""
    import numpy as np  # noqa: PLC0415

    width = config.inference.stamp_width
    factor = config.data.downsample_factor if config.inference.store_downsampled_stamps else 1
    start = int(starts[0]) if len(starts) else 0
    if np.any(starts[1:] <= starts[:-1]):
        raise ValueError("Tile starts must be strictly increasing")
    if width % factor or np.any((starts - start) % factor):
        raise ValueError(
            f"Tile starts must share one downsampling phase: the stamp width {width} and every "
            f"start's offset from the first must be divisible by {factor}"
        )


def read_tile_block(context: ProbeContext | TileSource, starts: np.ndarray) -> np.ndarray:
    """Read a slice of the grid produced with ``tile_stride``, once per file."""
    import numpy as np  # noqa: PLC0415

    config = context.config
    # Refuse before the block buffer is allocated or anything is read,
    # and an empty block like any other.
    check_tile_starts(starts, config)
    width = config.inference.stamp_width
    time_bins = config.data.time_bins
    factor = config.data.downsample_factor if config.inference.store_downsampled_stamps else 1
    stored_width = width // factor
    raw = np.empty(
        (len(starts), config.data.num_observations, time_bins, stored_width), dtype=np.float32
    )
    if not len(starts):
        return raw

    start = int(starts[0])
    end = int(starts[-1]) + width
    for observation, path in enumerate(context.h5_paths):
        (span,) = context.reader.read_span([path], time_bins, start, end)
        _write_file_tiles(
            raw[:, observation], span, starts, width, factor, path, context.data_dtypes[path]
        )
        # Release this file's span before the next file is read: held together, the two
        # would add a second span to the reading peak.
        del span
    return raw


def _write_file_tiles(
    out: np.ndarray,
    span: np.ndarray,
    starts: np.ndarray,
    width: int,
    factor: int,
    path: str,
    expected_dtype: np.dtype,
) -> None:
    """Check one file's span and copy its tiles into that observation's rows."""
    from skimage.transform import downscale_local_mean  # noqa: PLC0415

    time_bins, stored_width = out.shape[1:]
    start = int(starts[0])
    if span.shape != (time_bins, int(starts[-1]) + width - start):
        raise ValueError(f"{path} yielded a short tile span with shape {span.shape}")
    if span.dtype != expected_dtype:
        raise ValueError(f"{path} tile span yielded dtype {span.dtype}; expected {expected_dtype}")
    # All starts share the same downsampling phase. Average in the original dtype.
    if factor > 1:
        span = downscale_local_mean(span, (1, factor))
    for index, offset in enumerate((starts - start) // factor):
        out[index] = span[:, offset : offset + stored_width]


def normalize_tile_block(raw: np.ndarray, config: Config) -> tuple[np.ndarray, np.ndarray]:
    """Normalize a block like production does and say which of its tiles were valid.

    Returns ``(normalized, valid)``. ``valid`` is a mask over the input block. ``normalized``
    holds the valid tiles only, in order: one entry per True in ``valid``, not one per input
    tile. The start of ``normalized[i]`` is ``starts[valid][i]``.
    """
    return normalize_tiles(
        raw,
        normalization=config.data.normalization,
        store_downsampled=config.inference.store_downsampled_stamps,
        downsample_factor=config.data.downsample_factor,
        width_bin=config.data.width_bin,
    )


def normalize_tiles(
    raw: np.ndarray,
    *,
    normalization: str,
    store_downsampled: bool,
    downsample_factor: int,
    width_bin: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply the production validity and normalization rules with explicit settings."""
    import numpy as np  # noqa: PLC0415

    from aetherscan.preprocessing import (  # noqa: PLC0415
        _downsample_cadence,
        _log_norm_chunk_vectorized,
    )

    if not store_downsampled:
        final_width = width_bin // downsample_factor
        downsampled = np.empty((*raw.shape[:-1], final_width), dtype=np.float32)
        for index, tile in enumerate(raw):
            cadence = _downsample_cadence(tile, downsample_factor, final_width)
            # A zero row keeps the index and fails the production positive-max check.
            downsampled[index] = 0 if cadence is None else cadence
        raw = downsampled
    return _log_norm_chunk_vectorized(raw, normalization)
