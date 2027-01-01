"""Pin grid coverage and block I/O to the cascade location probe."""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, call

import h5py
import numpy as np
import pytest

from aetherscan import location_probe, tile_grid
from aetherscan.config import get_config
from aetherscan.receiver_bands import is_skipped

STAMP_WIDTH = 4096
COARSE_WIDTH = 7680


@pytest.fixture
def config():
    defaults = get_config()
    return SimpleNamespace(
        data=replace(defaults.data, width_bin=STAMP_WIDTH, downsample_factor=8),
        inference=replace(defaults.inference, stamp_width=STAMP_WIDTH),
    )


@pytest.mark.parametrize(
    ("overlap", "fraction", "stored", "expected"),
    [
        (True, 0.5, True, 2048),
        (False, 0.5, True, 4096),
        (True, 0.501, True, None),
        # An offset of zero channels is no overlap, as for the probe's placements.
        (True, 0.0, True, 4096),
        (True, 0.0, False, 4096),
        (True, 0.0001, True, 4096),
        (True, 0.501, False, 2052),
        # 0.3 x 4096 = 1228.8: truncated like the cascade's flank offset, not rounded.
        (True, 0.3, False, 1228),
        # A stride wider than the stamp would leave channels between tiles.
        (True, 1.5, True, None),
        (True, 1.5, False, None),
        (True, 1.0, True, 4096),
    ],
)
def test_tile_stride(config, overlap, fraction, stored, expected):
    config.inference.overlap_search = overlap
    config.inference.overlap_fraction = fraction
    config.inference.store_downsampled_stamps = stored
    if expected is None:
        with pytest.raises(ValueError) as error:
            tile_grid.tile_stride(config)
        for setting in (
            "inference.stamp_width",
            "inference.overlap_fraction",
            "data.downsample_factor",
        ):
            assert setting in str(error.value)
    else:
        assert tile_grid.tile_stride(config) == expected


@pytest.mark.parametrize("nchans", [3 * STAMP_WIDTH, 3 * STAMP_WIDTH + 137])
def test_tile_starts(nchans):
    stride = STAMP_WIDTH // 2
    starts = tile_grid.tile_starts(nchans, STAMP_WIDTH, stride)
    assert starts.dtype == np.int64
    np.testing.assert_array_equal(starts, [0, 2048, 4096, 6144, 8192])
    assert starts[-1] + STAMP_WIDTH <= nchans < starts[-1] + stride + STAMP_WIDTH
    if nchans % stride == 0:
        quarter = STAMP_WIDTH // 4
        covered = np.zeros(nchans, dtype=bool)
        for start in starts:
            covered[start + quarter : start + 3 * quarter] = True
        assert covered[quarter : nchans - quarter].all()


def test_tile_starts_empty_for_short_band():
    assert tile_grid.tile_starts(STAMP_WIDTH - 1, STAMP_WIDTH, STAMP_WIDTH // 2).size == 0


@pytest.mark.parametrize(("width", "stride"), [(STAMP_WIDTH, 0), (STAMP_WIDTH, -2048), (0, 2048)])
def test_tile_starts_rejects_a_grid_that_cannot_advance(width, stride):
    with pytest.raises(ValueError, match="must be positive"):
        tile_grid.tile_starts(3 * STAMP_WIDTH, width, stride)


@pytest.mark.parametrize(
    ("band", "fch1", "foff"),
    [("L", 1080.0, 5.0), ("S", 2400.0, -5.0), ("C", 3860.0, 5.0), ("K", 1080.0, 5.0)],
)
def test_searchable_starts_matches_planner_rule(band, fch1, foff):
    width = 6
    starts = tile_grid.tile_starts(60, width, 4).astype(np.int32)
    kept = []
    for start in starts:
        first = fch1 + foff * start
        last = fch1 + foff * (start + width - 1)
        if not is_skipped(band, min(first, last), max(first, last)):
            kept.append(start)
    if band == "K":
        assert len(kept) == len(starts)
    else:
        assert 0 < len(kept) < len(starts)
    actual = tile_grid.searchable_starts(starts, fch1, foff, width, band)
    np.testing.assert_array_equal(actual, kept)
    assert actual.dtype == starts.dtype


@pytest.mark.parametrize("n_tiles", [0, 1, 4, 11, 12])
@pytest.mark.parametrize("block_tiles", [1, 4, 20])
def test_tile_blocks_without_gaps(n_tiles, block_tiles):
    starts = 4 * np.arange(n_tiles)
    assert list(tile_grid.tile_blocks(starts, block_tiles, 4)) == [
        range(i, min(i + block_tiles, n_tiles)) for i in range(0, n_tiles, block_tiles)
    ]


def test_tile_blocks_split_at_each_gap():
    starts = np.array([0, 4, 12, 16, 20, 24, 32, 36, 40, 44, 48])
    blocks = list(tile_grid.tile_blocks(starts, 4, 4))
    assert blocks == [range(0, 2), range(2, 6), range(6, 10), range(10, 11)]
    assert [i for block in blocks for i in block] == list(range(len(starts)))
    for block in blocks:
        assert len(block) <= 4
        assert np.all(np.diff(starts[block.start : block.stop]) == 4)


@pytest.mark.parametrize("block_tiles", [0, -1])
def test_tile_blocks_rejects_a_block_size_that_covers_nothing(block_tiles):
    # At the call, not at the first iteration: a negative step would yield no block at all.
    with pytest.raises(ValueError, match="block_tiles must be positive"):
        tile_grid.tile_blocks(np.arange(11), block_tiles, 1)


@pytest.fixture
def cadence(tmp_path, config):
    return make_mixed_tile_cadence(tmp_path, config)


def make_mixed_tile_cadence(tmp_path, config):
    rng = np.random.default_rng(451)
    nchans = 2 * COARSE_WIDTH
    time_bins = config.data.time_bins
    paths = []
    for index, dtype in enumerate([np.float32, np.float64] * 3):
        path = str(tmp_path / f"obs{index}.h5")
        with h5py.File(path, "w") as handle:
            data = handle.create_dataset("data", (time_bins + 1, 2, nchans), dtype=dtype)
            data.attrs.update(nchans=nchans, nfpc=COARSE_WIDTH, fch1=8421.0, foff=-2.8e-6)
            data[:time_bins, 0, :] = rng.chisquare(4, (time_bins, nchans)) * (index + 1)
            data[time_bins, 0, :] = -10
            data[:, 1, :] = -20
        paths.append(path)
    return location_probe.ProbeContext(
        paths,
        location_probe.resolve_geometry(paths, config),
        config,
        lambda power: power,
        "spline",
        location_probe.resolve_data_dtypes(paths),
    )


@pytest.mark.parametrize("overlap", [True, False], ids=["overlap", "abut"])
@pytest.mark.parametrize("stored", [True, False], ids=["downsampled", "native"])
def test_read_tile_block_matches_extract_stamp(cadence, overlap, stored):
    config = cadence.config
    config.inference.overlap_search = overlap
    config.inference.overlap_fraction = 0.5
    config.inference.store_downsampled_stamps = stored
    stride = tile_grid.tile_stride(config)
    coarse_width = cadence.axis.coarse_channel_width
    assert coarse_width % stride != 0
    starts = tile_grid.tile_starts(cadence.axis.nchans, STAMP_WIDTH, stride)
    middle = starts[1:-1]
    assert middle[0] > 0
    assert any(start < coarse_width < start + STAMP_WIDTH for start in middle)
    assert list(cadence.data_dtypes.values()) == [np.dtype("float32"), np.dtype("float64")] * 3

    reader = Mock(wraps=cadence.reader)
    counted = replace(cadence, reader=reader)
    stored_width = STAMP_WIDTH // config.data.downsample_factor if stored else STAMP_WIDTH
    for block in (starts, middle):
        reader.reset_mock()
        actual = tile_grid.read_tile_block(counted, block)
        assert reader.read_span.call_args_list == [
            call([path], config.data.time_bins, block[0], block[-1] + STAMP_WIDTH)
            for path in cadence.h5_paths
        ]
        assert actual.shape == (len(block), 6, config.data.time_bins, stored_width)
        assert actual.dtype == np.float32
        for actual_tile, start in zip(actual, map(int, block), strict=True):
            expected = location_probe.extract_stamp(cadence, start, start + STAMP_WIDTH)
            np.testing.assert_array_equal(actual_tile.view(np.uint32), expected.view(np.uint32))


@pytest.mark.parametrize("starts", [[0, 2048], []], ids=["two", "empty"])
def test_read_tile_block_rejects_a_width_off_the_downsampling_factor(cadence, starts):
    # The whole span is averaged at once: a width that is not a multiple of the factor would
    # be padded at the span's end only, unlike a stamp averaged on its own. An empty block is
    # refused like any other.
    config = cadence.config
    config.inference.stamp_width = STAMP_WIDTH - 4
    reader = Mock(wraps=cadence.reader)
    with pytest.raises(ValueError, match="one downsampling phase"):
        tile_grid.read_tile_block(replace(cadence, reader=reader), np.array(starts, dtype=np.int64))
    reader.read_span.assert_not_called()


@pytest.mark.parametrize("stored", [True, False], ids=["downsampled", "native"])
def test_read_tile_block_of_no_tiles(cadence, stored):
    config = cadence.config
    config.inference.store_downsampled_stamps = stored
    reader = Mock(wraps=cadence.reader)
    raw = tile_grid.read_tile_block(replace(cadence, reader=reader), np.array([], dtype=np.int64))
    width = STAMP_WIDTH // config.data.downsample_factor if stored else STAMP_WIDTH
    assert raw.shape == (0, config.data.num_observations, config.data.time_bins, width)
    assert raw.dtype == np.float32
    reader.read_span.assert_not_called()


@pytest.mark.parametrize(
    ("starts", "message"),
    [
        ([0, 2048, 2051], "one downsampling phase"),
        ([2048, 0], "strictly increasing"),
        ([0, 0], "strictly increasing"),
    ],
    ids=["misaligned", "decreasing", "repeated"],
)
def test_read_tile_block_rejects_starts_off_the_grid(cadence, starts, message):
    # A start off the downsampling phase would be floored onto a neighbouring bin, and a
    # start out of order would ask the files for a negative or oversized span.
    reader = Mock(wraps=cadence.reader)
    with pytest.raises(ValueError, match=message):
        tile_grid.read_tile_block(replace(cadence, reader=reader), np.array(starts))
    reader.read_span.assert_not_called()


@pytest.mark.parametrize("fault", ["short", "dtype"])
def test_read_tile_block_rejects_bad_span(cadence, monkeypatch, fault):
    bad_path = cadence.h5_paths[-1]
    read_span = cadence.reader.read_span

    def bad_reader(paths, time_bins, start, end):
        for path, span in zip(paths, read_span(paths, time_bins, start, end), strict=True):
            if path == bad_path:
                yield span[:, :-1] if fault == "short" else span.astype(np.float32)
            else:
                yield span

    monkeypatch.setattr(cadence.reader, "read_span", bad_reader)
    with pytest.raises(ValueError) as error:
        tile_grid.read_tile_block(cadence, np.array([0, STAMP_WIDTH]))
    assert bad_path in str(error.value)
    assert fault in str(error.value)


@pytest.mark.parametrize(
    "mode", ["legacy_split", "observation_minmax_log", "observation_robust_log"]
)
@pytest.mark.parametrize("stored", [True, False], ids=["downsampled", "native"])
@pytest.mark.parametrize("invalid", ["negative", "nonfinite", "zero"])
def test_normalize_tile_block_matches_prepare_stamp(cadence, mode, stored, invalid):
    config = cadence.config
    config.data.normalization = mode
    config.inference.store_downsampled_stamps = stored
    starts = np.array([0, STAMP_WIDTH, 2 * STAMP_WIDTH], dtype=np.int64)
    start = int(starts[1])
    if invalid == "zero":
        for path in cadence.h5_paths:
            with h5py.File(path, "r+") as handle:
                handle["data"][:, 0, start : start + STAMP_WIDTH] = 0
    else:
        with h5py.File(cadence.h5_paths[0], "r+") as handle:
            factor = config.data.downsample_factor
            if invalid == "negative":
                # In native storage the negative sample would disappear into a positive mean.
                handle["data"][0, 0, start : start + factor] = -1 if stored else 4
                handle["data"][0, 0, start] = -1
            else:
                handle["data"][0, 0, start] = np.inf

    raw = tile_grid.read_tile_block(cadence, starts)
    before = raw.view(np.uint32).copy()
    normalized, valid = tile_grid.normalize_tile_block(raw, config)
    assert valid.dtype == np.bool_
    np.testing.assert_array_equal(valid, [True, False, True])
    np.testing.assert_array_equal(raw.view(np.uint32), before)
    with pytest.raises(ValueError, match="valid"):
        location_probe.prepare_stamp(cadence, start, start + STAMP_WIDTH)
    assert normalized.dtype == np.float32
    for actual, start in zip(normalized, map(int, starts[valid]), strict=True):
        expected = location_probe.prepare_stamp(cadence, start, start + STAMP_WIDTH)
        np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


def test_import_without_tensorflow():
    process = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.modules['tensorflow'] = sys.modules['numpy'] = None; "
            "import aetherscan.tile_grid; "
            "assert 'aetherscan.preprocessing' not in sys.modules; "
            "assert 'skimage' not in sys.modules",
        ],
        env={**os.environ, "PYTHONPATH": "src"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert process.returncode == 0, process.stderr


@pytest.mark.parametrize(
    ("stored", "step", "expected"), [(True, 1280, 5120), (False, 1280, 1280), (True, 6000, 6000)]
)
def test_block_tile_count(config, stored, step, expected):
    config.inference.store_downsampled_stamps = stored
    assert tile_grid.block_tile_count(config, step) == expected


def test_block_tile_count_refuses_zero_step(config):
    with pytest.raises(ValueError, match="step must be positive"):
        tile_grid.block_tile_count(config, 0)


def test_tile_source_matches_probe_context(cadence):
    source = tile_grid.TileSource(cadence.h5_paths, cadence.config, cadence.data_dtypes)
    starts = np.array([0, 2048])
    actual = tile_grid.read_tile_block(source, starts)
    expected = tile_grid.read_tile_block(cadence, starts)
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


def test_block_tile_count_when_one_tile_exceeds_budget(config, monkeypatch):
    monkeypatch.setattr(tile_grid, "TILE_BLOCK_BYTES", 1)
    assert tile_grid.block_tile_count(config, step=1280) == 1280
