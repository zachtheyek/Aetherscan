"""Receiver ranges and notch filters for searches and candidate reports."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from typing import Any, TypedDict


class ReceiverBand(TypedDict):
    range_mhz: tuple[float, float]
    notches_mhz: tuple[tuple[float, float], ...]


# Range unions and notch limits in MHz from Price et al. 2020 (Table 1, §§2.3, 6),
# Lebofsky et al. 2019 (Table 6, Figs. 11–12), Enriquez et al. 2017, and Ma et al. 2023
# (Methods). See the citations in docs/CANDIDATE_EVENTS.md.
RECEIVER_BANDS: dict[str, ReceiverBand] = {
    "L": {"range_mhz": (1100.0, 1900.0), "notches_mhz": ((1200.0, 1340.0),)},
    "S": {"range_mhz": (1700.0, 2800.0), "notches_mhz": ((2300.0, 2360.0),)},
    "C": {"range_mhz": (3900.0, 8000.0), "notches_mhz": ()},
    "X": {"range_mhz": (7800.0, 12300.0), "notches_mhz": ()},
}
RECEIVER_BANDS_SOURCE = (
    "Price et al. 2020, AJ 159, 86 (arXiv:1906.07750); "
    "Lebofsky et al. 2019, PASP 131, 124505 (arXiv:1906.07391); "
    "Enriquez et al. 2017, ApJ 849, 104 (arXiv:1709.03491); "
    "Ma et al. 2023, Nat. Astron. 7, 492 (arXiv:2301.12670)"
)


def band_label(value: str | None) -> str:
    """Normalize a catalogue band label for the receiver table."""
    return (value or "").strip().upper()


def receiver_status(band: str, low: float, high: float) -> tuple[str, dict[str, Any] | None]:
    """Place the closed extent [low, high] relative to its receiver.

    Returns the status and, for an extent entirely outside the range or entirely inside
    one notch, the flag that says so.
    """
    receiver = RECEIVER_BANDS.get(band)
    if receiver is None:
        return "unknown", None
    range_low, range_high = receiver["range_mhz"]
    if high < range_low or low > range_high:
        return "outside", {"kind": "receiver_range", "range_mhz": (range_low, range_high)}
    for notch_low, notch_high in receiver["notches_mhz"]:
        if notch_low <= low and high <= notch_high:
            return "notch", {"kind": "receiver_notch", "notch_mhz": (notch_low, notch_high)}
    return "in_range", None


def is_skipped(band: str, low: float, high: float) -> bool:
    """Return whether the whole closed extent falls in a skipped region."""
    return receiver_status(band, low, high)[0] in {"outside", "notch"}


def skipped_index_intervals(
    band: str, fch1: float, foff: float, nchans: int
) -> tuple[tuple[int, int], ...]:
    """Find the inclusive fine-index interval for each skipped receiver region."""
    receiver = RECEIVER_BANDS.get(band)
    if receiver is None:
        return ()

    indices = range(nchans) if foff >= 0 else range(nchans - 1, -1, -1)

    def frequency(index: int) -> float:
        return fch1 + foff * index

    range_low, range_high = receiver["range_mhz"]
    spans = [
        (0, bisect_left(indices, range_low, key=frequency)),
        (bisect_right(indices, range_high, key=frequency), nchans),
    ]
    spans.extend(
        (
            bisect_left(indices, notch_low, key=frequency),
            bisect_right(indices, notch_high, key=frequency),
        )
        for notch_low, notch_high in receiver["notches_mhz"]
    )
    # NOTE: even adjacent spans must stay separate, since one region must contain the extent.
    return tuple(
        (min(indices[start], indices[stop - 1]), max(indices[start], indices[stop - 1]))
        for start, stop in spans
        if start < stop
    )


def extent_skipped(intervals: Sequence[tuple[int, int]], first: int, last: int) -> bool:
    """Return whether one skipped receiver region contains the entire extent."""
    return any(low <= first <= last <= high for low, high in intervals)


def unknown_band_message(band: str) -> str:
    """The one wording for a band label the receiver table does not know."""
    return f"Unknown receiver band {band!r}; no receiver regions skipped"


def region_record(band: str) -> dict:
    """Describe the applied receiver table entry in sidecar JSON types."""
    receiver = RECEIVER_BANDS.get(band)
    return {
        "band": band,
        "known_band": receiver is not None,
        "range_mhz": list(receiver["range_mhz"]) if receiver is not None else None,
        "notches_mhz": (
            [list(notch) for notch in receiver["notches_mhz"]] if receiver is not None else []
        ),
    }


def region_record_matches(record: object, band: str) -> bool:
    """Check the shared receiver provenance independently of proposal-specific counts."""
    return (
        isinstance(record, dict)
        and type(record.get("known_band")) is bool
        and all(
            key in record and record[key] == value for key, value in region_record(band).items()
        )
    )
