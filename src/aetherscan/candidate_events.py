"""Group candidate stamps and publish a read-only event catalogue."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
import os
import sqlite3
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from aetherscan.candidate_triage import survey_ood_scores, training_ood_scores
from aetherscan.display_tag import display_tag as make_display_tag

logger = logging.getLogger(__name__)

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
_StampFields = tuple[int, float, float]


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

    def frequency(self, channel: int) -> float:
        return self.fch1 + self.foff * channel


@dataclass
class _Stamp:
    row: _Row
    member: _Row
    identity: str
    identity_source: str
    grid: _Grid | None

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
        frequencies = sidecar.get("merged_hit_frequencies_mhz")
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
        return _Grid(width, float(fch1), float(foff), nchans, source, copies)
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
        if all(
            start + 2 * half <= grid.nchans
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


def _sidecar_stamp(sidecar: _Row, index: int) -> _StampFields | None:
    if index < 0:
        return None
    try:
        start = sidecar["stamp_starts"][index]
        k2 = sidecar["stamp_statistics"][index]
        expected = sidecar["stamp_frequencies_mhz"][index]
    except (IndexError, KeyError, TypeError):
        return None
    if (
        type(start) is not int
        or start < 0
        or not _finite_number(start)
        or not _finite_number(k2)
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
    return _Stamp(row, member, identity, source, grid), problem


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


def _representative_key(stamp: _Stamp) -> tuple:
    member = stamp.member
    return (
        -member["confidence"],
        -(member["survey_ood_distance"] or 0),
        math.inf if member["mc_std"] is None else member["mc_std"],
        0 if member["is_center_stamp"] else 1,
        stamp.start,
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
    rep = min(stamps, key=_representative_key)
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
        extent = ["stamp", Path(scores["npy_path"]).name, scores["snippet_index"]]
    else:
        first = stamps[0].start
        last = max(stamp.stop for stamp in stamps)
        span = last - first
        low, high = sorted((rep.grid.frequency(first), rep.grid.frequency(last)))
        span_khz = 1000 * abs(rep.grid.foff) * span
        channel, anchor_source = _anchor(stamp for stamp in stamps if stamp.member["k2"] == ed_max)
        frequency = rep.grid.frequency(channel)
        extent = [first, last]
    for column, value in (
        ("freq_lo_mhz", low),
        ("freq_hi_mhz", high),
        ("span_khz", span_khz),
        ("frequency_mhz", frequency),
        ("timestamp_observed", rep.row.get("timestamp_observed")),
    ):
        _check_number(rep.row, column, value)
    digest = hashlib.sha256(json.dumps([rep.identity, *extent]).encode()).hexdigest()[:16]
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
        n_center_stamps=sum(bool(member["is_center_stamp"]) for member in members),
        n_ed_hits=len(hits) + len(unattributed_stats),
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


def build_candidate_events(
    rows: list[_Row],
    identities: dict[str, str],
    *,
    stamp_dir: str | Path | None = None,
    survey: _Scores | None = None,
    training: _Scores | None = None,
) -> tuple[list[_Row], dict[str, int]]:
    """Build ranked event records and integrity counts for one tag."""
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

    buckets: dict[tuple[str, float, float, int], list[_Stamp]] = defaultdict(list)
    grid_cadences: dict[str, set[str]] = {"geometry": set(), "header": set()}
    cadences_without_hit_list: set[str] = set()
    events = []
    for path, candidates in by_sidecar.items():
        sidecar = _load_sidecar(path) or {}
        has_hit_list = isinstance(sidecar.get("merged_hit_frequencies_mhz"), list)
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
                row, identity, source, stamp_fields, grid, grid_problem, survey, training
            )
            if problem:
                counts[problem] += 1
                events.append(_event([stamp]))
            else:
                assert stamp.grid is not None
                key = (identity, stamp.grid.fch1, stamp.grid.foff, stamp.grid.width)
                buckets[key].append(stamp)
                grid_cadences[stamp.grid.source].add(identity)
                if not has_hit_list:
                    cadences_without_hit_list.add(identity)
    for key in sorted(buckets):
        events.extend(_event(group) for group in _groups(buckets[key]))
    events.sort(key=_rank_key)
    for rank, event in enumerate(events):
        event["rank"] = event["rank_triage"] = rank
    counts["events"] = len(events)
    counts["cadences_without_hit_list"] = len(cadences_without_hit_list)
    counts.update({f"{source}_cadences": len(used) for source, used in grid_cadences.items()})
    logger.info(
        f"Candidate events: {len(events)} event(s), {len(rows)} stamp(s), "
        f"{counts['sidecar_unusable']} unusable sidecar row(s), "
        f"{counts['frequency_mismatch']} frequency mismatch(es), "
        f"{counts['geometry_mismatch']} geometry mismatch(es)"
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


def write_candidate_event_report(
    save_tag: str,
    *,
    db_path: str | Path | None = None,
    out_dir: str | Path | None = None,
    stamp_dir: str | Path | None = None,
    reference_cloud: str | Path | None = None,
    display_tag: str | None = None,
) -> tuple[Path, Path, Path] | None:
    """Write the event CSV, event JSON and stamp CSV for one tag."""
    from aetherscan.config import get_config, init_config  # noqa: PLC0415

    config = get_config() or init_config()
    output = Path(config.output_path)
    rows, identities = _load_candidates(
        Path(db_path) if db_path is not None else output / "db" / "aetherscan.db", save_tag
    )
    if not rows:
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
    try:
        saved = _read_json(snapshot)
    except FileNotFoundError:
        saved = {}
        snapshot_warning = (
            f"Candidate events: configuration snapshot not found at {snapshot}. "
            "Training OOD columns are empty."
        )
    except (OSError, ValueError) as exc:
        saved = {}
        snapshot_warning = (
            f"Candidate events: configuration snapshot unreadable at {snapshot} ({exc}). "
            "Training OOD columns are empty."
        )
    training_config = (saved.get("inference") or {}).get("config_path")
    model_path = (saved.get("paths") or {}).get("model_path") or config.model_path
    cloud_found = cloud.is_file()
    survey = survey_ood_scores(rows, str(cloud)) if cloud_found else {}
    training = (
        training_ood_scores(rows, model_path, training_config) if snapshot_warning is None else {}
    )

    events, counts = build_candidate_events(
        rows, identities, stamp_dir=stamp_dir, survey=survey, training=training
    )
    report = {
        "schema_version": 1,
        "tag": save_tag,
        "parameters": {
            "link_rule": "same cadence identity, overlapping or abutting native channel ranges",
            "ranking_key": _RANK_KEYS,
            "inputs": {
                "manifest_identities": bool(identities),
                "usable_sidecar_rows": len(rows)
                > counts["sidecar_unusable"] + counts["geometry_mismatch"],
                "survey_ood_scores": bool(survey),
                "training_ood_scores": bool(training),
            },
        },
        "counts": counts,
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
    return paths
