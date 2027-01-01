"""Group candidate stamps and publish a read-only event catalogue."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
import os
import sqlite3
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, TypedDict

from aetherscan.candidate_triage import (
    frequency_excluded,
    normalized_frequency_ranges,
    survey_ood_scores,
    training_ood_scores,
)
from aetherscan.display_tag import display_tag as make_display_tag

logger = logging.getLogger(__name__)

KNOWN_RFI_BANDS: list[tuple[str, float, float]] = [
    ("GPS L1", 1574.4, 1576.4),
    ("GPS L2", 1226.6, 1228.6),
    ("GPS L5", 1175.4, 1177.5),
    ("GLONASS L1", 1598.0, 1606.0),
    ("GLONASS L2", 1242.0, 1249.0),
    ("Iridium", 1616.0, 1626.5),
]


class _ReceiverBand(TypedDict):
    range_mhz: tuple[float, float]
    notches_mhz: tuple[tuple[float, float], ...]


# Range unions and notch limits in MHz from Price et al. 2020 (Table 1, §§2.3, 6),
# Lebofsky et al. 2019 (Table 6, Figs. 11–12), Enriquez et al. 2017, and Ma et al. 2023
# (Methods). See the citations in docs/CANDIDATE_EVENTS.md.
RECEIVER_BANDS: dict[str, _ReceiverBand] = {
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

_EVENT_FIELDS = [
    "event_id",
    "rank",
    "rank_triage",
    "cadence_identity",
    "identity_source",
    "target",
    "session",
    "band",
    "catalog_cadence_id",
    "timestamp_observed",
    "h5_path",
    "first_channel",
    "last_channel",
    "span_channels",
    "freq_lo_mhz",
    "freq_hi_mhz",
    "span_khz",
    "frequency_mhz",
    "anchor_source",
    "n_stamps",
    "n_center_stamps",
    "n_ed_hits",
    "confidence",
    "confidence_min",
    "survey_ood_distance",
    "survey_ood_percentile",
    "survey_ood_distance_max",
    "mc_std",
    "mc_mean",
    "mc_std_max",
    "screening_proba",
    "training_ood_distance",
    "training_ood_percentile",
    "ed_statistic_max",
    "npy_path",
    "representative_snippet_index",
    "member_snippet_indices",
    "n_interference_flags",
    "recurs_on_independent_targets",
    "recurrence_n_targets",
    "recurrence_n_targets_exact",
    "recurrence_n_cadences",
    "recurrence_group",
    "recurrence_targets",
    "recurrence_event_ids",
    "known_allocations",
    "excluded_by_report_filter",
    "receiver_band_status",
    "interference_flags",
    "vetting_status",
    "vetting_tier",
    "vetting_error",
    "track_frequency_mhz",
    "track_drift_hz_s",
    "track_off_status",
    "track_max_off_upper_limit",
    "other_families_n",
    "other_families_off_counterpart",
    "other_families_same_drift",
    "vetting_method_version",
    "vetting_record",
    "figure",
]
_MEMBER_FIELDS = [
    "npy_path",
    "snippet_index",
    "start_channel",
    "frequency_mhz",
    "confidence",
    "survey_ood_distance",
    "survey_ood_percentile",
    "mc_std",
    "mc_mean",
    "screening_proba",
    "training_ood_distance",
    "training_ood_percentile",
    "k2",
    "is_center_stamp",
    "excluded_by_report_filter",
]
_ROW_NUMBERS = ("frequency_mhz", "confidence", "mc_std", "mc_mean", "screening_proba")
_RANK_KEYS = [
    "-confidence",
    "-survey_ood_distance_or_0",
    "mc_std_missing_last",
    "freq_lo_mhz",
    "cadence_identity",
    "first_channel_or_minus_1",
    "representative_snippet_index",
    "event_id",
]

_Row = dict[str, Any]
_Scores = dict[tuple[str, int], tuple[float, float]]
_StampFields = tuple[int, float | None, float]
_Range = tuple[float, float]


class ReportPublishError(OSError):
    """A staged report file could not be replaced."""


@dataclass
class _Grid:
    width: int
    fch1: float
    foff: float
    nchans: int
    source: str
    copies: dict[int, tuple[int, bool]]
    # A tile-grid sidecar: every tile of a regular grid, with no detection behind any of them.
    tile: bool = False

    def frequency(self, channel: int) -> float:
        return self.fch1 + self.foff * channel


@dataclass
class _Stamp:
    row: _Row
    member: _Row
    identity: str
    identity_source: str
    grid: _Grid | None
    # Whether the stamp's sidecar is a tile grid's, known even when its geometry is not usable.
    tile: bool = False

    @property
    def start(self) -> int:
        return self.member["start_channel"]

    @property
    def stop(self) -> int:
        assert self.grid is not None
        return self.start + self.grid.width

    @property
    def copy(self) -> tuple[int, bool] | None:
        return self.grid.copies.get(self.member["snippet_index"]) if self.grid else None


@dataclass
class _Extent:
    event: _Row
    low: float
    high: float
    target: str

    def padded(self, padding: float) -> _Range:
        return self.low - padding, self.high + padding


def _read_json(path: Path) -> _Row:
    with path.open(encoding="utf-8") as file:
        document = json.load(file)
    if not isinstance(document, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return document


def _load_sidecar(path: Path) -> _Row | None:
    try:
        return _read_json(path)
    except (OSError, ValueError):
        return None


def _cadence_identity(h5_paths: list[str]) -> str:
    return hashlib.sha256(json.dumps(list(h5_paths)).encode()).hexdigest()


def _copy_starts(
    hit: int, width: int, overlap_search: bool, overlap_fraction: float, nchans: int
) -> list[tuple[int, bool]]:
    """Place the in-bounds copies of one hit as preprocessing does."""
    half = width // 2
    offset = int(overlap_fraction * width) if overlap_search else 0
    offsets = [(-offset, False), (0, True), (offset, False)] if overlap_search else [(0, True)]
    return [
        (hit + shift - half, is_center)
        for shift, is_center in offsets
        if hit + shift - half >= 0 and hit + shift + half <= nchans
    ]


def _finite_number(value: object) -> bool:
    try:
        return type(value) in (float, int) and math.isfinite(value)
    except OverflowError:
        return False


def _frequencies_agree(actual: float, expected: float) -> bool:
    return math.isfinite(actual) and (
        abs(actual - expected) <= 4 * max(math.ulp(actual), math.ulp(expected))
    )


def _read_grid(sidecar: _Row, source: str) -> _Grid | None:
    geometry = sidecar.get(source)
    if not isinstance(geometry, Mapping):
        return None
    try:
        fch1, foff, nchans = geometry["fch1"], geometry["foff"], geometry["nchans"]
        width = sidecar["stamp_width"]
        if (
            type(width) is not int
            or width <= 0
            or type(nchans) is not int
            or nchans <= 0
            or not _finite_number(fch1)
            or not _finite_number(foff)
            or foff == 0
        ):
            return None
        end_offset = foff * (nchans + 1)
        if not _finite_number(fch1 + end_offset) or not _finite_number(end_offset * 1000):
            return None
        overlap = sidecar["overlap_search"]
        fraction = sidecar["overlap_fraction"]
        if type(overlap) is not bool or (
            (overlap or fraction is not None) and not _finite_number(fraction)
        ):
            return None
        tile = _is_tile_sidecar(sidecar)
        frequencies = None if tile else sidecar.get("merged_hit_frequencies_mhz")
        if not isinstance(frequencies, list):
            frequencies = []
        placements: dict[int, list[tuple[int, bool]]] = defaultdict(list)
        for frequency in frequencies:
            if not _finite_number(frequency):
                continue
            hit = round((frequency - fch1) / foff)
            for start, is_center in _copy_starts(hit, width, overlap, fraction or 0, nchans):
                placements[start].append((hit, is_center))
        # Extraction sorts stably by start, preserving merged-hit order at duplicate starts.
        indices: dict[int, list[int]] = defaultdict(list)
        for index, start in enumerate(sidecar["stamp_starts"]):
            if type(start) is int and start in placements:
                indices[start].append(index)
        copies = {
            index: copy
            for start, slots in indices.items()
            if len(slots) == len(placements[start])
            for index, copy in zip(slots, placements[start], strict=True)
        }
        return _Grid(width, float(fch1), float(foff), nchans, source, copies, tile)
    except (KeyError, TypeError, ValueError, OverflowError):
        return None


def _select_grid(
    sidecar: _Row, fields: list[_StampFields | None]
) -> tuple[_Grid | None, str | None]:
    problem = "sidecar_unusable"
    valid = [stamp for stamp in fields if stamp is not None]
    for source in ("geometry", "header"):
        grid = _read_grid(sidecar, source)
        if grid is None:
            continue
        half = grid.width // 2
        extent = grid.width if grid.tile else 2 * half
        if all(
            start + extent <= grid.nchans
            and _frequencies_agree(grid.frequency(start + half), expected)
            for start, _, expected in valid
        ):
            return grid, None
        problem = "geometry_mismatch"
    return None, problem


def _check_number(row: _Row, column: str, value: float | None, *, required: bool = False) -> None:
    if value is None and not required:
        return
    if not (isinstance(value, int) or isinstance(value, float) and math.isfinite(value)):
        raise ValueError(
            f"Invalid {column}={value!r} for tag {row.get('tag')!r}, "
            f"npy_path {row['npy_path']!r}, snippet_index {row['snippet_index']}"
        )


def _is_tile_sidecar(sidecar: _Row) -> bool:
    return sidecar.get("proposal") == "tile_grid"


def _sidecar_stamp(sidecar: _Row, index: int) -> _StampFields | None:
    if index < 0:
        return None
    # A tile-grid sidecar lists every tile of a regular grid: a tile has no detection
    # statistic, and that is not a defect of the sidecar.
    tile = _is_tile_sidecar(sidecar)
    try:
        start = sidecar["stamp_starts"][index]
        k2 = None if tile else sidecar["stamp_statistics"][index]
        expected = sidecar["stamp_frequencies_mhz"][index]
    except (IndexError, KeyError, TypeError):
        return None
    if (
        type(start) is not int
        or start < 0
        or not _finite_number(start)
        or not (tile or _finite_number(k2))
        or not _finite_number(expected)
    ):
        return None
    return start, k2, expected


def _stamp(
    row: _Row,
    identity: str,
    source: str,
    fields: _StampFields | None,
    grid: _Grid | None,
    grid_problem: str | None,
    survey: _Scores,
    training: _Scores,
    *,
    tile: bool = False,
) -> tuple[_Stamp, str | None]:
    numbers = {field: row.get(field) for field in _ROW_NUMBERS}
    for field, value in numbers.items():
        _check_number(row, field, value, required=field == "confidence")

    start = k2 = None
    problem = "sidecar_unusable" if fields is None else grid_problem
    if fields is not None and grid is not None:
        actual = numbers["frequency_mhz"]
        if actual is not None and _frequencies_agree(actual, fields[2]):
            start, k2, _ = fields
        else:
            problem = "frequency_mismatch"
    if problem:
        grid = None
    key = (row["npy_path"], int(row["snippet_index"]))
    copy = grid.copies.get(key[1]) if grid else None
    s_dist, s_pct = survey.get(key, (None, None))
    t_dist, t_pct = training.get(key, (None, None))
    member = {
        "npy_path": key[0],
        "snippet_index": key[1],
        "start_channel": start,
        "k2": k2,
        "is_center_stamp": bool(copy[1]) if copy else None,
        "survey_ood_distance": s_dist if _finite_number(s_dist) else None,
        "survey_ood_percentile": s_pct if _finite_number(s_pct) else None,
        "training_ood_distance": t_dist if _finite_number(t_dist) else None,
        "training_ood_percentile": t_pct if _finite_number(t_pct) else None,
        **numbers,
    }
    return _Stamp(row, member, identity, source, grid, tile), problem


def _groups(stamps: list[_Stamp]) -> Iterator[list[_Stamp]]:
    stamps.sort(key=lambda s: (s.start, s.stop, s.member["snippet_index"], s.member["npy_path"]))
    members: list[_Stamp] = []
    running_stop = -1
    for stamp in stamps:
        if stamp.start > running_stop and members:
            yield members
            members = []
        members.append(stamp)
        running_stop = max(running_stop, stamp.stop)
    if members:
        yield members


def representative_key(member: _Row) -> tuple:
    """Order event members for representative selection and display."""
    return (
        -member["confidence"],
        -(member["survey_ood_distance"] or 0),
        math.inf if member["mc_std"] is None else member["mc_std"],
        0 if member["is_center_stamp"] else 1,
        member["start_channel"],
        member["snippet_index"],
    )


def _rank_key(event: _Row) -> tuple:
    return (
        -event["confidence"],
        -(event["survey_ood_distance"] or 0),
        math.inf if event["mc_std"] is None else event["mc_std"],
        math.inf if event["freq_lo_mhz"] is None else event["freq_lo_mhz"],
        event["cadence_identity"],
        -1 if event["first_channel"] is None else event["first_channel"],
        event["representative_snippet_index"],
        event["event_id"],
    )


def _anchor(stamps: Iterable[_Stamp]) -> tuple[int, str]:
    centers = []
    stamp_centers = []
    flank_hits: set[int] = set()
    for stamp in stamps:
        grid = stamp.grid
        assert grid is not None
        stamp_centers.append(stamp.start + grid.width // 2)
        if (copy := stamp.copy) is not None:
            hit, is_center = copy
            if is_center:
                centers.append(hit)
            else:
                flank_hits.add(hit)
    if centers:
        return min(centers), "center_stamp"
    if flank_hits:
        return min(flank_hits), "flank_hit_ambiguous" if len(flank_hits) > 1 else "flank_hit"
    return min(stamp_centers), "stamp_center"


def _event(stamps: list[_Stamp]) -> _Row:
    rep = min(stamps, key=lambda stamp: representative_key(stamp.member))
    members = [stamp.member for stamp in stamps]
    scores = rep.member
    first = last = span = high = span_khz = None
    frequency = low = scores["frequency_mhz"]
    anchor_source = "database"
    stats = {member["k2"] for member in members if member["k2"] is not None}
    ed_max = max(stats, default=None)
    hits = set()
    attributed_stats = set()
    unattributed_stats = set()
    for stamp in stamps:
        if (copy := stamp.copy) is not None:
            hits.add(copy[0])
            attributed_stats.add(stamp.member["k2"])
        elif (stat := stamp.member["k2"]) is not None:
            unattributed_stats.add(stat)
    unattributed_stats -= attributed_stats
    if rep.grid is None:
        event_key = [rep.identity, "stamp", Path(scores["npy_path"]).name, scores["snippet_index"]]
        if rep.tile:
            event_key.append("tile_grid")
    else:
        first = stamps[0].start
        last = max(stamp.stop for stamp in stamps)
        span = last - first
        low, high = sorted((rep.grid.frequency(first), rep.grid.frequency(last)))
        span_khz = 1000 * abs(rep.grid.foff) * span
        event_key = [rep.identity, rep.grid.fch1, rep.grid.foff, rep.grid.width, first, last]
        if rep.tile:
            # Tiles have geometry without a statistic: the event is anchored at the centre
            # of the tile that represents it, and is not the event an energy-detection run
            # would report over the same channels.
            channel, anchor_source = rep.start + rep.grid.width // 2, "tile_center"
            event_key.append("tile_grid")
        else:
            channel, anchor_source = _anchor(
                stamp for stamp in stamps if stamp.member["k2"] == ed_max
            )
        frequency = rep.grid.frequency(channel)
    for column, value in (
        ("freq_lo_mhz", low),
        ("freq_hi_mhz", high),
        ("span_khz", span_khz),
        ("frequency_mhz", frequency),
        ("timestamp_observed", rep.row.get("timestamp_observed")),
    ):
        _check_number(rep.row, column, value)
    digest = hashlib.sha256(json.dumps(event_key).encode()).hexdigest()[:16]
    event = dict.fromkeys(_EVENT_FIELDS)
    event.update(
        event_id=f"ev{digest}",
        cadence_identity=rep.identity,
        identity_source=rep.identity_source,
        first_channel=first,
        last_channel=last,
        span_channels=span,
        freq_lo_mhz=low,
        freq_hi_mhz=high,
        span_khz=span_khz,
        frequency_mhz=frequency,
        anchor_source=anchor_source,
        n_stamps=len(members),
        # Both counts are empty for an event made of tiles, with or without usable geometry:
        # no detection ran, which is not "no hits", and no tile is a hit's centre copy.
        n_center_stamps=(
            None if rep.tile else sum(bool(member["is_center_stamp"]) for member in members)
        ),
        n_ed_hits=None if rep.tile else len(hits) + len(unattributed_stats),
        confidence_min=min(member["confidence"] for member in members),
        ed_statistic_max=ed_max,
        representative_snippet_index=scores["snippet_index"],
        member_snippet_indices=[member["snippet_index"] for member in members],
        members=members,
    )
    for field in (
        "target",
        "session",
        "band",
        "catalog_cadence_id",
        "timestamp_observed",
        "h5_path",
    ):
        event[field] = rep.row.get(field)
    for field in (
        "confidence",
        "survey_ood_distance",
        "survey_ood_percentile",
        "mc_std",
        "mc_mean",
        "screening_proba",
        "training_ood_distance",
        "training_ood_percentile",
        "npy_path",
    ):
        event[field] = scores[field]
    for field in ("survey_ood_distance", "mc_std"):
        event[f"{field}_max"] = max(
            (member[field] for member in members if member[field] is not None), default=None
        )
    return event


def _target(event: _Row) -> str:
    name = (event["target"] or "").strip().casefold()
    return "" if name in ("unknown", "?") else name


def _extent(event: _Row) -> _Extent | None:
    high = event["freq_hi_mhz"]
    if high is not None:
        return _Extent(event, event["freq_lo_mhz"], high, _target(event))
    frequency = event["frequency_mhz"]
    if frequency is not None:
        return _Extent(event, frequency, frequency, _target(event))
    return None


def _receiver_band(event: _Row) -> str:
    """Return the event's catalogue band label as the receiver table spells it."""
    return (event.get("band") or "").strip().upper()


def _receiver_status(band: str, low: float, high: float) -> tuple[str, dict[str, Any] | None]:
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


def _maximum_counts(bounds: list[_Range], identities: list[str]) -> Iterator[int]:
    """Sweep closed intervals after merging each identity, then query their peak counts."""
    merged: dict[str, _Range] = {}
    starts: dict[float, int] = defaultdict(int)
    ends: dict[float, int] = defaultdict(int)
    for (low, high), identity in zip(bounds, identities, strict=True):
        if not identity:
            continue
        previous = merged.get(identity)
        if previous is not None:
            if low <= previous[1]:
                merged[identity] = previous[0], max(previous[1], high)
                continue
            starts[previous[0]] += 1
            ends[previous[1]] += 1
        merged[identity] = low, high
    for low, high in merged.values():
        starts[low] += 1
        ends[high] += 1

    coordinates = sorted({edge for bound in bounds for edge in bound})
    positions = {edge: i for i, edge in enumerate(coordinates)}
    size = len(coordinates)
    # A segment tree over endpoint counts, including queries' own endpoints.
    peaks = [0] * (2 * size)
    active = 0
    for i, coordinate in enumerate(coordinates, size):
        active += starts.get(coordinate, 0)
        peaks[i] = active
        active -= ends.get(coordinate, 0)
    for i in range(size - 1, 0, -1):
        peaks[i] = max(peaks[2 * i], peaks[2 * i + 1])
    for low, high in bounds:
        left, right = positions[low] + size, positions[high] + size + 1
        peak = 0
        while left < right:
            if left % 2:
                peak = max(peak, peaks[left])
                left += 1
            if right % 2:
                right -= 1
                peak = max(peak, peaks[right])
            left //= 2
            right //= 2
        yield peak


def _set_group_id(extents: list[_Extent], low: float, high: float) -> None:
    # NOTE: Two named targets is also the recurrence flag's floor (min_targets >= 2), so a
    # flagged event's group is always published. Raise one only together with the other.
    if len({extent.target for extent in extents if extent.target}) < 2:
        return
    digest = hashlib.sha256(json.dumps([repr(low), repr(high)]).encode()).hexdigest()[:12]
    for extent in extents:
        extent.event["recurrence_group"] = f"rg{digest}"


def _assign_groups(extents: list[_Extent], padded: list[_Range]) -> None:
    group: list[_Extent] = []
    low = high = -math.inf
    for extent, (start, stop) in zip(extents, padded, strict=True):
        if start > high or not group:
            if group:
                _set_group_id(group, low, high)
            group = []
            low, high = start, stop
        group.append(extent)
        high = max(high, stop)
    if group:
        _set_group_id(group, low, high)


def _group_records(events: list[_Row], padding: float) -> list[_Row]:
    members: dict[str, list[_Extent]] = defaultdict(list)
    for event in events:
        group = event["recurrence_group"]
        if group is not None and (extent := _extent(event)) is not None:
            members[group].append(extent)
    records = []
    for group, extents in members.items():
        targets = sorted({extent.target for extent in extents if extent.target})
        records.append(
            {
                "group_id": group,
                "freq_lo_mhz": min(extent.low for extent in extents) - padding,
                "freq_hi_mhz": max(extent.high for extent in extents) + padding,
                "targets": targets,
                "event_ids": sorted(extent.event["event_id"] for extent in extents),
            }
        )
    return sorted(records, key=lambda group: (group["freq_lo_mhz"], group["group_id"]))


def _different_targets(extents: list[_Extent], direction: int) -> list[int]:
    size = len(extents)
    positions = [size if direction == 1 else -1] * size
    order = range(size - 2, -1, -1) if direction == 1 else range(1, size)
    for i in order:
        neighbor = i + direction
        positions[i] = (
            neighbor if extents[i].target != extents[neighbor].target else positions[neighbor]
        )
    return positions


def _evidence(
    extents: list[_Extent], index: int, window: float, left: list[int], right: list[int]
) -> list[int]:
    own = extents[index]
    sampled = []
    for direction, jumps in ((-1, left), (1, right)):
        position = index + direction
        found = 0
        for _ in range(32):
            if not 0 <= position < len(extents):
                break
            other = extents[position]
            if other.target == own.target:
                position = jumps[position]
                continue
            gap = max(0, own.low - other.high, other.low - own.high)
            # NOTE: Evidence deliberately uses the gap, while counts and groups use padded
            # overlap. Rounding low - w/2 and high + w/2 can make the tests differ in the
            # last bit. The guide describes the effect. Keep both tests unless a boundary
            # change is intended.
            if other.target and gap <= window:
                sampled.append((gap, other.event["event_id"], position))
                found += 1
                if found == 5:
                    break
            position += direction
    return [position for _, _, position in sorted(sampled)[:5]]


def _detection(event: _Row, member: _Row) -> _Row:
    return {
        "npy_path": member["npy_path"],
        "snippet_index": member["snippet_index"],
        "cadence_identity": event["cadence_identity"],
        "start_channel": member["start_channel"],
    }


def _representative_detection(extent: _Extent) -> _Row:
    event = extent.event
    member = next(
        member
        for member in event["members"]
        if member["snippet_index"] == event["representative_snippet_index"]
        and member["npy_path"] == event["npy_path"]
    )
    return _detection(event, member)


def _annotate_recurrence(extents: list[_Extent], window: float, min_targets: int) -> None:
    extents.sort(key=lambda extent: (extent.low, extent.high, extent.event["event_id"]))
    padded = [extent.padded(window / 2) for extent in extents]
    _assign_groups(extents, padded)
    targets = [extent.target for extent in extents]
    counts = _maximum_counts(padded, targets)
    exact = _maximum_counts([(extent.low, extent.high) for extent in extents], targets)
    cadences = _maximum_counts(padded, [extent.event["cadence_identity"] for extent in extents])
    left, right = _different_targets(extents, -1), _different_targets(extents, 1)
    detections = [_representative_detection(extent) for extent in extents]
    for i, (extent, count, exact_count, cadence_count) in enumerate(
        zip(extents, counts, exact, cadences, strict=True)
    ):
        event = extent.event
        sample = _evidence(extents, i, window, left, right)
        event_ids = [extents[position].event["event_id"] for position in sample]
        names = {targets[position] for position in sample}
        if extent.target:
            names.add(extent.target)
        target_sample = sorted(names)
        event.update(
            recurrence_n_targets=count,
            recurrence_n_targets_exact=exact_count,
            recurrence_n_cadences=cadence_count,
            recurs_on_independent_targets=count >= min_targets,
            recurrence_targets=target_sample,
            recurrence_event_ids=event_ids,
        )
        if count >= min_targets:
            event["flags"].append(
                {
                    "kind": "recurrence",
                    "window_mhz": window,
                    "min_targets": min_targets,
                    "recurrence_n_targets": count,
                    "recurrence_n_targets_exact": exact_count,
                    "recurrence_n_cadences": cadence_count,
                    "recurrence_group": event["recurrence_group"],
                    "targets": target_sample,
                    "event_ids": event_ids,
                    "detections": [detections[position] for position in sample],
                }
            )


def _annotate_interference(
    events: list[_Row], window: float, min_targets: int, ranges: list[_Range]
) -> int:
    extents = []
    for event in events:
        event.update(
            recurs_on_independent_targets=False,
            recurrence_group=None,
            recurrence_targets=[],
            recurrence_event_ids=[],
            known_allocations=[],
            excluded_by_report_filter=False,
            receiver_band_status="unknown",
            flags=[],
        )
        for member in event["members"]:
            member["excluded_by_report_filter"] = frequency_excluded(
                member["frequency_mhz"], ranges
            )
        if (extent := _extent(event)) is not None:
            extents.append(extent)

    _annotate_recurrence(extents, window, min_targets)
    for extent in extents:
        event = extent.event
        bands = sorted(
            (name, low, high)
            for name, low, high in KNOWN_RFI_BANDS
            if extent.low <= high and low <= extent.high
        )
        overlaps = [
            (low, high) for low, high in ranges if extent.low <= high and low <= extent.high
        ]
        event["known_allocations"] = [name for name, _, _ in bands]
        event["excluded_by_report_filter"] = bool(overlaps)
        for kind, field, hits in (
            ("allocation", "bands", bands),
            ("exclusion", "ranges", overlaps),
        ):
            if hits:
                event["flags"].append(
                    {
                        "kind": kind,
                        field: hits,
                        "event_ids": [event["event_id"]],
                        "detections": [_detection(event, member) for member in event["members"]],
                    }
                )
        band = _receiver_band(event)
        event["receiver_band_status"], flag = _receiver_status(band, extent.low, extent.high)
        if flag is not None:
            event["flags"].append(
                {
                    **flag,
                    "band": band,
                    "event_ids": [event["event_id"]],
                    "detections": [_detection(event, member) for member in event["members"]],
                }
            )
    for event in events:
        event["flags"].sort(key=lambda flag: flag["kind"])
        event["interference_flags"] = [flag["kind"] for flag in event["flags"]]
        event["n_interference_flags"] = len(event["flags"])
    return len(events) - len(extents)


def _check_interference_parameters(window: float, min_targets: int) -> None:
    if not math.isfinite(window) or window <= 0:
        raise ValueError("--recurrence-window-mhz must be positive and finite")
    if min_targets < 2:
        raise ValueError("--min-targets must be at least 2")


def build_candidate_events(
    rows: list[_Row],
    identities: dict[str, str],
    *,
    stamp_dir: str | Path | None = None,
    survey: _Scores | None = None,
    training: _Scores | None = None,
    recurrence_window_mhz: float = 0.2,
    min_targets: int = 3,
    exclusion_ranges: Sequence[Sequence[float]] | None = None,
) -> tuple[list[_Row], dict[str, int]]:
    """Build ranked event records and integrity counts for one tag."""
    _check_interference_parameters(recurrence_window_mhz, min_targets)
    ranges = normalized_frequency_ranges(exclusion_ranges)
    survey, training = survey or {}, training or {}
    counts = {
        "stamps": len(rows),
        "events": 0,
        "sidecar_unusable": 0,
        "frequency_mismatch": 0,
        "geometry_mismatch": 0,
        "cadences_without_hit_list": 0,
    }
    by_path: dict[str, list[_Row]] = defaultdict(list)
    for row in rows:
        by_path[row["npy_path"]].append(row)
    by_sidecar: dict[Path, list[_Row]] = defaultdict(list)
    original_paths: dict[str, str] = {}
    for npy_path, candidates in by_path.items():
        original = Path(npy_path)
        stamp_path = original
        if stamp_dir is not None:
            previous = original_paths.setdefault(original.name, npy_path)
            if previous != npy_path:
                raise ValueError(f"--stamp-dir cannot distinguish {previous!r} and {npy_path!r}")
            stamp_path = Path(stamp_dir) / original.name
        by_sidecar[stamp_path.with_suffix(".json").resolve()].extend(candidates)

    buckets: dict[tuple[str, float, float, int, bool], list[_Stamp]] = defaultdict(list)
    grid_cadences: dict[str, set[str]] = {"geometry": set(), "header": set()}
    cadences_without_hit_list: set[str] = set()
    events = []
    for path, candidates in by_sidecar.items():
        sidecar = _load_sidecar(path) or {}
        # A tile-grid sidecar has no hit list by design and is not counted as lacking one.
        has_hit_list = isinstance(
            sidecar.get("merged_hit_frequencies_mhz"), list
        ) or _is_tile_sidecar(sidecar)
        h5_paths = sidecar.get("h5_paths")
        fallback = (
            _cadence_identity(h5_paths)
            if isinstance(h5_paths, list)
            and h5_paths
            and all(isinstance(item, str) and item for item in h5_paths)
            else None
        )
        fields = [_sidecar_stamp(sidecar, int(row["snippet_index"])) for row in candidates]
        grid, grid_problem = _select_grid(sidecar, fields)
        for row, stamp_fields in zip(candidates, fields, strict=True):
            if (identity := identities.get(row["npy_path"])) is not None:
                source = "manifest"
            elif fallback is not None:
                identity, source = fallback, "sidecar"
            else:
                identity, source = Path(row["npy_path"]).name, "stamp_file_name"
            stamp, problem = _stamp(
                row,
                identity,
                source,
                stamp_fields,
                grid,
                grid_problem,
                survey,
                training,
                tile=_is_tile_sidecar(sidecar),
            )
            if problem:
                counts[problem] += 1
                events.append(_event([stamp]))
            else:
                assert stamp.grid is not None
                key = (
                    identity,
                    stamp.grid.fch1,
                    stamp.grid.foff,
                    stamp.grid.width,
                    stamp.grid.tile,
                )
                buckets[key].append(stamp)
                grid_cadences[stamp.grid.source].add(identity)
                if not has_hit_list:
                    cadences_without_hit_list.add(identity)
    for key in sorted(buckets):
        events.extend(_event(group) for group in _groups(buckets[key]))
    missing = _annotate_interference(events, recurrence_window_mhz, min_targets, ranges)
    counts["events_without_frequency"] = missing
    receiver_statuses = Counter(event["receiver_band_status"] for event in events)
    # The count is about the label alone: an event of a known band without a frequency has
    # the status "unknown" too and is counted under events_without_frequency.
    counts["events_with_unknown_band"] = sum(
        _receiver_band(event) not in RECEIVER_BANDS for event in events
    )
    events.sort(key=_rank_key)
    for rank, event in enumerate(events):
        event["rank_triage"] = rank
    events.sort(key=lambda event: bool(event["interference_flags"]))
    for rank, event in enumerate(events):
        event["rank"] = rank
    counts["events"] = len(events)
    counts["cadences_without_hit_list"] = len(cadences_without_hit_list)
    counts.update({f"{source}_cadences": len(used) for source, used in grid_cadences.items()})
    logger.info(
        f"Candidate events: {len(events)} event(s), {len(rows)} stamp(s), "
        f"{counts['sidecar_unusable']} unusable sidecar row(s), "
        f"{counts['frequency_mismatch']} frequency mismatch(es), "
        f"{counts['geometry_mismatch']} geometry mismatch(es), "
        f"{missing} event(s) without frequency"
    )
    logger.info(
        f"Candidate events: receiver band status: {receiver_statuses['in_range']} in_range, "
        f"{receiver_statuses['outside']} outside, {receiver_statuses['notch']} notch, "
        f"{receiver_statuses['unknown']} unknown"
    )
    return events, counts


def _load_candidates(path: Path, tag: str) -> tuple[list[_Row], dict[str, str]]:
    uri = f"{path.absolute().as_uri()}?mode=ro"
    try:
        return _read_candidates(uri, tag)
    except sqlite3.OperationalError as exc:
        # NOTE: Match SQLite's "attempt to write a readonly database" on Python 3.10.
        # Use sqlite_errorcode once Python 3.10 is no longer supported.
        if str(exc) != "attempt to write a readonly database":
            raise
    logger.warning(
        f"Candidate events: reading {path} as it is on disk with immutable SQLite. "
        "A run must not write this database at the same time."
    )
    return _read_candidates(f"{uri}&immutable=1", tag)


def _read_candidates(uri: str, tag: str) -> tuple[list[_Row], dict[str, str]]:
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("BEGIN")
        rows = [
            dict(row)
            for row in conn.execute(
                "SELECT * FROM inference_results "
                "WHERE tag = ? AND prediction = 1 AND superseded = 0",
                (tag,),
            )
        ]
        identities: dict[str, str] = {}
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(inference_cadences)")}
        if rows and "cadence_identity" in columns:
            for path_value, identity in conn.execute(
                "SELECT DISTINCT npy_path, cadence_identity FROM inference_cadences "
                "WHERE tag = ? AND superseded = 0 AND cadence_identity IS NOT NULL",
                (tag,),
            ):
                if identities.setdefault(path_value, identity) != identity:
                    raise ValueError(f"Conflicting cadence identities for {path_value} in {tag}")
    return rows, identities


def _write_csv(path: Path, fields: list[str], rows: Iterable[_Row]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(fields)
        for row in rows:
            values = (row[field] for field in fields)
            writer.writerow(
                repr(value)
                if isinstance(value, float)
                else json.dumps(value, allow_nan=False)
                if isinstance(value, list)
                else value
                for value in values
            )


def _stamp_rows(events: list[_Row]) -> Iterator[_Row]:
    for event in events:
        representative = (event["npy_path"], event["representative_snippet_index"])
        for member in event["members"]:
            yield {
                "event_id": event["event_id"],
                "rank": event["rank"],
                "is_representative": (member["npy_path"], member["snippet_index"])
                == representative,
                **member,
            }


def _events_for_figures(events: list[_Row], figures: int, event_ids: Sequence[str]) -> list[_Row]:
    counts = Counter(event["event_id"] for event in events)
    for event_id in event_ids:
        if event_id not in counts:
            raise ValueError(f"Unknown event identifier {event_id!r}")
    requested = set(event_ids)
    wanted = [
        event for event in events if event["rank"] < figures or event["event_id"] in requested
    ]
    shared = sorted({event["event_id"] for event in wanted if counts[event["event_id"]] > 1})
    if shared:
        identifiers = ", ".join(shared[:5])
        if len(shared) > 5:
            identifiers += f" (and {len(shared) - 5} more)"
        logger.warning(
            f"Candidate events: skipping figures for {len(shared)} shared event identifier(s): "
            f"{identifiers}"
        )
    return [event for event in wanted if counts[event["event_id"]] == 1]


def write_candidate_event_report(
    save_tag: str,
    *,
    db_path: str | Path | None = None,
    out_dir: str | Path | None = None,
    stamp_dir: str | Path | None = None,
    reference_cloud: str | Path | None = None,
    display_tag: str | None = None,
    recurrence_window_mhz: float = 0.2,
    min_targets: int = 3,
    exclusion_ranges: Sequence[Sequence[float]] | None = None,
    figures: int = 0,
    event_ids: Sequence[str] = (),
    run_config: Mapping[str, Any] | None = None,
) -> tuple[Path, Path, Path] | None:
    """Write the event reports and optional figures using the run config or its saved snapshot."""
    from aetherscan.config import LEGACY_NORMALIZATION, get_config, init_config  # noqa: PLC0415

    if figures < 0:
        raise ValueError("--figures must be non-negative")
    _check_interference_parameters(recurrence_window_mhz, min_targets)
    ranges = normalized_frequency_ranges(exclusion_ranges)
    config = get_config() or init_config()
    output = Path(config.output_path)
    rows, identities = _load_candidates(
        Path(db_path) if db_path is not None else output / "db" / "aetherscan.db", save_tag
    )
    if not rows:
        if event_ids:
            raise ValueError(f"Unknown event identifier {event_ids[0]!r}")
        return None
    for row in rows:
        for field in (*_ROW_NUMBERS, "timestamp_observed"):
            _check_number(row, field, row.get(field), required=field == "confidence")

    name = display_tag
    if name is None:
        from aetherscan.db import get_machine_name  # noqa: PLC0415

        name = make_display_tag(save_tag, get_machine_name())
    destination = Path(out_dir) if out_dir is not None else output / "plots" / "inference" / name
    cloud = (
        Path(reference_cloud)
        if reference_cloud is not None
        else output / f"inference_reference_cloud_{name}.npz"
    )
    snapshot = output / f"config_{name}.json"
    snapshot_warning = None
    settings = run_config
    if settings is None:
        try:
            settings = _read_json(snapshot)
        except FileNotFoundError:
            settings = {}
            snapshot_warning = (
                f"Candidate events: configuration snapshot not found at {snapshot}. "
                "Training OOD columns are empty."
            )
        except (OSError, ValueError) as exc:
            settings = {}
            snapshot_warning = (
                f"Candidate events: configuration snapshot unreadable at {snapshot} ({exc}). "
                "Training OOD columns are empty."
            )
    inference = settings.get("inference") or {}
    if exclusion_ranges is not None:
        exclusion_source = "cli"
    elif snapshot_warning is None:
        exclusion_source = "run_config"
        try:
            ranges = normalized_frequency_ranges(inference.get("report_exclude_frequency_ranges"))
        except ValueError as exc:
            source = "the run configuration" if run_config is not None else str(snapshot)
            logger.error(f"Ignoring malformed report_exclude_frequency_ranges in {source}: {exc}")
            ranges = []
    else:
        exclusion_source = "none"
    training_config = inference.get("config_path")
    model_path = (settings.get("paths") or {}).get("model_path") or config.model_path
    cloud_found = cloud.is_file()
    survey = survey_ood_scores(rows, str(cloud)) if cloud_found else {}
    training = (
        training_ood_scores(rows, model_path, training_config) if snapshot_warning is None else {}
    )

    events, counts = build_candidate_events(
        rows,
        identities,
        stamp_dir=stamp_dir,
        survey=survey,
        training=training,
        recurrence_window_mhz=recurrence_window_mhz,
        min_targets=min_targets,
        exclusion_ranges=ranges,
    )
    selected = _events_for_figures(events, figures, event_ids) if figures or event_ids else []
    if selected:
        # NOTE: Keep this import deferred so candidate_events imports without NumPy or
        # matplotlib. candidate_figures also imports this module at module scope.
        from aetherscan.candidate_figures import render_event_figures  # noqa: PLC0415

        data = settings.get("data")
        if not isinstance(data, Mapping):
            data = {}
        normalization = data.get("normalization", LEGACY_NORMALIZATION)
        if snapshot_warning is not None or not isinstance(normalization, str) or not normalization:
            normalization = config.data.normalization
            notice = f"Using the current configuration's display normalization ({normalization})."
            if snapshot_warning is None:
                source = (
                    f"configuration snapshot {snapshot}"
                    if run_config is None
                    else "the run configuration"
                )
                snapshot_warning = (
                    f"Candidate events: no display normalization in {source}. {notice}"
                )
            else:
                snapshot_warning = f"{snapshot_warning} {notice}"
        figure_paths = dict(
            render_event_figures(
                selected, name, destination, normalization=normalization, stamp_dir=stamp_dir
            )
        )
        for event in selected:
            if path := figure_paths[event["event_id"]]:
                event["figure"] = Path(path).relative_to(destination).as_posix()

    report = {
        "schema_version": 1,
        "tag": save_tag,
        "parameters": {
            "link_rule": "same cadence identity, overlapping or abutting native channel ranges",
            "ranking_key": ["has_interference_flag", *_RANK_KEYS],
            "recurrence_window_mhz": recurrence_window_mhz,
            "min_targets": min_targets,
            "known_rfi_bands": KNOWN_RFI_BANDS,
            "receiver_bands": RECEIVER_BANDS,
            "receiver_bands_source": RECEIVER_BANDS_SOURCE,
            "exclusion_ranges": ranges,
            "exclusion_ranges_source": exclusion_source,
            "inputs": {
                "manifest_identities": bool(identities),
                "usable_sidecar_rows": len(rows)
                > counts["sidecar_unusable"] + counts["geometry_mismatch"],
                "survey_ood_scores": bool(survey),
                "training_ood_scores": bool(training),
            },
        },
        "counts": counts,
        "recurrence_groups": _group_records(events, recurrence_window_mhz / 2),
        "events": events,
    }
    destination.mkdir(parents=True, exist_ok=True)
    event_csv = destination / f"candidate_events_{name}.csv"
    event_json = destination / f"candidate_events_{name}.json"
    stamp_csv = destination / f"candidate_event_stamps_{name}.csv"
    paths = event_csv, event_json, stamp_csv
    with TemporaryDirectory(dir=destination, prefix=".candidate-events-") as temporary:
        staging = Path(temporary)
        _write_csv(staging / event_csv.name, _EVENT_FIELDS, events)
        with (staging / event_json.name).open("w", encoding="utf-8", newline="") as file:
            json.dump(report, file, sort_keys=True, allow_nan=False, indent=2)
            file.write("\n")
        _write_csv(
            staging / stamp_csv.name,
            ["event_id", "rank", "is_representative", *_MEMBER_FIELDS],
            _stamp_rows(events),
        )
        for path in (event_csv, stamp_csv, event_json):
            try:
                os.replace(staging / path.name, path)
            except OSError as exc:
                raise ReportPublishError(
                    f"Could not replace {path}: {exc}. Files in {destination} may be from "
                    "different runs of the command. Running the command again repairs them."
                ) from exc
    if not cloud_found:
        logger.warning(
            f"Candidate events: reference cloud not found at {cloud}. Survey OOD columns are empty."
        )
    if snapshot_warning is not None:
        logger.warning(snapshot_warning)
    flagged = sum(event["n_interference_flags"] > 0 for event in events)
    figures_written = sum(bool(event["figure"]) for event in events)
    logger.info(
        f"Candidate event list saved to {destination}: "
        f"{len(events)} event(s), {flagged} flagged, {figures_written} figure(s)"
    )
    return paths
