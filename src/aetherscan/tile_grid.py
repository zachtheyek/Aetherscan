"""Place, read, and normalize blocks of tiles on the absolute fine-channel grid."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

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


def tile_stride(config: Config) -> int:
    """Return the grid step using the cascade's overlap offset when configured.

    An offset of zero channels means no overlap, as it does for the location probe's
    placements: the step is then the stamp width.
    """
    settings = config.inference
    width = settings.stamp_width
    fraction = settings.overlap_fraction
    factor = config.data.downsample_factor
    stride = (int(fraction * width) or width) if settings.overlap_search else width
    if not 0 < stride <= width or (settings.store_downsampled_stamps and stride % factor):
        raise ValueError(
            f"Invalid tile stride {stride} from inference.stamp_width={width}, "
            f"inference.overlap_fraction={fraction}, and data.downsample_factor={factor}: "
            "stride must be positive, at most the stamp width (a wider stride leaves gaps), "
            "and divisible by the factor for downsampled storage"
        )
    return stride


def tile_starts(nchans: int, stamp_width: int, stride: int) -> np.ndarray:
    """Return absolute starts of the grid's fully contained tiles.

    When the band's length is not a multiple of the stride, the channels after the last
    tile (fewer than one stride) lie in no tile.
    """
    import numpy as np  # noqa: PLC0415

    if stamp_width <= 0 or stride <= 0:
        raise ValueError(f"stamp_width and stride must be positive, got {stamp_width} and {stride}")
    return np.arange(0, nchans - stamp_width + 1, stride, dtype=np.int64)


def tile_blocks(n_tiles: int, block_tiles: int) -> Iterator[range]:
    """Return consecutive ranges into the tile grid, refusing a block size that covers none."""
    if block_tiles <= 0:
        raise ValueError(f"block_tiles must be positive, got {block_tiles}")
    return (
        range(start, min(start + block_tiles, n_tiles)) for start in range(0, n_tiles, block_tiles)
    )


def read_tile_block(context: ProbeContext | TileSource, starts: np.ndarray) -> np.ndarray:
    """Read a slice of the grid produced with ``tile_stride``, once per file."""
    import numpy as np  # noqa: PLC0415
    from skimage.transform import downscale_local_mean  # noqa: PLC0415

    config = context.config
    width = config.inference.stamp_width
    time_bins = config.data.time_bins
    factor = config.data.downsample_factor if config.inference.store_downsampled_stamps else 1
    stored_width = width // factor
    # Refuse before the block buffer is allocated or anything is read,
    # and an empty block like any other.
    start = int(starts[0]) if len(starts) else 0
    if np.any(np.diff(starts) <= 0):
        raise ValueError("Tile starts must be strictly increasing")
    if width % factor or np.any((starts - start) % factor):
        raise ValueError(
            f"Tile starts must share one downsampling phase: the stamp width {width} and every "
            f"start's offset from the first must be divisible by {factor}"
        )
    raw = np.empty(
        (len(starts), config.data.num_observations, time_bins, stored_width), dtype=np.float32
    )
    if not len(starts):
        return raw

    end = int(starts[-1]) + width
    offsets = (starts - start) // factor
    for observation, path in enumerate(context.h5_paths):
        (span,) = context.reader.read_span([path], time_bins, start, end)
        if span.shape != (time_bins, end - start):
            raise ValueError(f"{path} yielded a short tile span with shape {span.shape}")
        if span.dtype != context.data_dtypes[path]:
            raise ValueError(
                f"{path} tile span yielded dtype {span.dtype}; expected {context.data_dtypes[path]}"
            )
        # All starts share the same downsampling phase. Average in the original dtype.
        if factor > 1:
            span = downscale_local_mean(span, (1, factor))
        for index, offset in enumerate(offsets):
            raw[index, observation] = span[:, offset : offset + stored_width]
    return raw


def normalize_tile_block(raw: np.ndarray, config: Config) -> tuple[np.ndarray, np.ndarray]:
    """Normalize a block like production does and say which of its tiles were valid.

    Returns ``(normalized, valid)``. ``valid`` is a mask over the input block. ``normalized``
    holds the valid tiles only, in order: one entry per True in ``valid``, not one per input
    tile. The start of ``normalized[i]`` is ``starts[valid][i]``.
    """
    import numpy as np  # noqa: PLC0415

    from aetherscan.preprocessing import (  # noqa: PLC0415
        _downsample_cadence,
        _log_norm_chunk_vectorized,
    )

    if not config.inference.store_downsampled_stamps:
        factor = config.data.downsample_factor
        final_width = config.data.width_bin // factor
        downsampled = np.empty((*raw.shape[:-1], final_width), dtype=np.float32)
        for index, tile in enumerate(raw):
            cadence = _downsample_cadence(tile, factor, final_width)
            # A zero row keeps the index and fails the production positive-max check.
            downsampled[index] = 0 if cadence is None else cadence
        raw = downsampled
    return _log_norm_chunk_vectorized(raw, config.data.normalization)
