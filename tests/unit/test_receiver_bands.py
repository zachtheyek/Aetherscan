"""The shared receiver table and its closed-interval boundaries."""

from __future__ import annotations

import os
import subprocess
import sys
from fractions import Fraction
from itertools import combinations_with_replacement

import pytest

from aetherscan import candidate_events, receiver_bands
from aetherscan.receiver_bands import (
    band_label,
    extent_skipped,
    is_skipped,
    receiver_status,
    skipped_index_intervals,
)


def test_import_uses_only_stdlib():
    process = subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            "import sys; before = set(sys.modules); import aetherscan.receiver_bands; "
            "assert 'numpy' not in sys.modules; "
            "extra = {name for name in set(sys.modules) - before "
            "if name.split('.')[0] not in sys.stdlib_module_names}; "
            "assert extra <= {'aetherscan', 'aetherscan.receiver_bands'}, extra",
        ],
        env={**os.environ, "PYTHONPATH": "src"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert process.returncode == 0, process.stderr


@pytest.mark.parametrize(("value", "label"), [(None, ""), ("", ""), ("  ", ""), (" l ", "L")])
def test_band_label(value, label):
    assert band_label(value) == label


def test_reports_share_receiver_table():
    assert candidate_events.RECEIVER_BANDS is receiver_bands.RECEIVER_BANDS


@pytest.mark.parametrize(
    ("band", "range_lo", "range_hi", "notch_lo", "notch_hi"),
    [("L", 1100, 1900, 1200, 1340), ("S", 1700, 2800, 2300, 2360)],
)
def test_receiver_edges(band, range_lo, range_hi, notch_lo, notch_hi):
    range_flag = {"kind": "receiver_range", "range_mhz": (range_lo, range_hi)}
    notch_flag = {"kind": "receiver_notch", "notch_mhz": (notch_lo, notch_hi)}
    cases = [
        (range_lo - 1, range_lo - 0.01, "outside", range_flag),
        (range_lo - 1, range_lo, "in_range", None),
        (range_hi, range_hi + 1, "in_range", None),
        (range_hi + 0.01, range_hi + 1, "outside", range_flag),
        (notch_lo - 1, notch_lo, "in_range", None),
        (notch_hi, notch_hi + 1, "in_range", None),
        (notch_lo, notch_lo + 1, "notch", notch_flag),
        (notch_hi - 1, notch_hi, "notch", notch_flag),
        (notch_lo, notch_hi, "notch", notch_flag),
        (notch_lo - 1, notch_hi + 1, "in_range", None),
    ]
    for low, high, status, flag in cases:
        assert receiver_status(band, low, high) == (status, flag)
        assert is_skipped(band, low, high) is (status in {"outside", "notch"})


@pytest.mark.parametrize(
    ("band", "low", "high", "status"),
    [
        ("C", 3950, 3950, "in_range"),
        ("C", 3890, 3895, "outside"),
        ("C", 8010, 8020, "outside"),
        ("X", 7900, 7910, "in_range"),
        ("X", 7780, 7790, "outside"),
        ("X", 12310, 12320, "outside"),
    ],
)
def test_receiver_status_for_bands_without_notches(band, low, high, status):
    assert receiver_status(band, low, high)[0] == status


@pytest.mark.parametrize("band", ["", "K"])
def test_unknown_band_skips_nothing(band):
    bounds = (1220, 1260)
    assert receiver_status(band, *bounds) == ("unknown", None)
    assert not is_skipped(band, *bounds)


@pytest.mark.parametrize("band", ["L", "S", "C", "X", "K", ""])
@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("offset", [0, 0.25])
def test_skipped_intervals_match_scalar_for_every_extent(band, direction, offset):
    receiver = receiver_bands.RECEIVER_BANDS.get(band, receiver_bands.RECEIVER_BANDS["L"])
    low, high = receiver["range_mhz"]
    grids = [(low - 10, 10, int((high - low) / 10) + 3)]
    for left, right in (receiver["range_mhz"], *receiver["notches_mhz"]):
        grids.extend((edge - 1, 0.25, 9) for edge in (left, right))
    for first, step, size in grids:
        fch1 = first + offset * step + ((size - 1) * step if direction < 0 else 0)
        foff = direction * step
        intervals = skipped_index_intervals(band, fch1, foff, size)
        for a, b in combinations_with_replacement(range(size), 2):
            bounds = sorted((fch1 + foff * a, fch1 + foff * b))
            assert extent_skipped(intervals, a, b) == is_skipped(band, *bounds)


@pytest.mark.parametrize("band", ["L", "S", "C", "X", "K"])
@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("offset", [Fraction(0), Fraction(1, 4)])
def test_skipped_intervals_at_large_indices_against_rationals(band, direction, offset):
    receiver = receiver_bands.RECEIVER_BANDS.get(band, receiver_bands.RECEIVER_BANDS["L"])
    lower, upper = map(Fraction, receiver["range_mhz"])
    notches = [tuple(map(Fraction, notch)) for notch in receiver["notches_mhz"]]
    pivot = 2**31
    foff = direction * Fraction(1, 2**20)
    for edge in (lower, upper, *(edge for notch in notches for edge in notch)):
        fch1 = edge - foff * (pivot + offset)
        intervals = skipped_index_intervals(band, float(fch1), float(foff), pivot + 5)
        for a, b in combinations_with_replacement(range(pivot - 4, pivot + 5), 2):
            low, high = sorted((fch1 + foff * a, fch1 + foff * b))
            expected = band != "K" and (
                high < lower or low > upper or any(x <= low <= high <= y for x, y in notches)
            )
            assert extent_skipped(intervals, a, b) == expected
