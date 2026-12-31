"""The shared receiver table and its closed-interval boundaries."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from aetherscan import candidate_events, receiver_bands
from aetherscan.receiver_bands import band_label, is_skipped, receiver_status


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
