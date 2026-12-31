"""Exercise native-channel event geometry and deterministic ranking."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from aetherscan import candidate_events as events
from aetherscan.candidate_triage import triage_sort_rows

FCH1 = 1500.0
FOFF = -0.001
WIDTH = 8


def _freq(channel: int) -> float:
    return FCH1 + FOFF * channel


def _sidecar(
    path: Path,
    *,
    starts: list[int],
    hits: list[int],
    stats: list[float] | None = None,
    h5_paths: list[str] | None = None,
    overlap: bool = True,
    fraction: float = 0.5,
) -> list[dict[str, Any]]:
    frequencies = [_freq(start + WIDTH // 2) for start in starts]
    path.with_suffix(".json").write_text(
        json.dumps(
            {
                "geometry": {"fch1": FCH1, "foff": FOFF, "nchans": 256},
                "stamp_starts": starts,
                "stamp_width": WIDTH,
                "stamp_statistics": stats if stats is not None else [10.0] * len(starts),
                "stamp_frequencies_mhz": frequencies,
                "merged_hit_frequencies_mhz": [_freq(hit) for hit in hits],
                "h5_paths": h5_paths if h5_paths is not None else [f"/telescope/{path.stem}.h5"],
                "overlap_search": overlap,
                "overlap_fraction": fraction if overlap else None,
            }
        ),
        encoding="utf-8",
    )
    return [_row(path, i, frequency) for i, frequency in enumerate(frequencies)]


def _row(path: Path, index: int, frequency: float) -> dict[str, Any]:
    return {
        "npy_path": str(path),
        "snippet_index": index,
        "confidence": 0.95,
        "frequency_mhz": frequency,
        "target": "target",
    }


@pytest.mark.parametrize(
    ("starts", "hits", "stats", "extents", "hit_counts"),
    [
        ([12, 16], [20], [10, 10], [(12, 24)], [1]),
        ([12, 20], [20], [10, 10], [(12, 28)], [1]),
        ([16, 16], [20], [10, 10], [(16, 24)], [1]),
        ([12, 21], [16, 25], [10, 20], [(12, 20), (21, 29)], [1, 1]),
        ([4, 12, 20], [8, 16, 24], [10, 20, 30], [(4, 28)], [3]),
    ],
)
def test_event_sweep(
    tmp_path: Path,
    starts: list[int],
    hits: list[int],
    stats: list[float],
    extents: list[tuple[int, int]],
    hit_counts: list[int],
) -> None:
    rows = _sidecar(tmp_path / "cadence.npy", starts=starts, hits=hits, stats=stats)
    result, counts = events.build_candidate_events(rows[::-1], {})
    result.sort(key=lambda event: event["first_channel"])
    assert [(entry["first_channel"], entry["last_channel"]) for entry in result] == extents
    assert [entry["n_ed_hits"] for entry in result] == hit_counts
    assert sorted(index for entry in result for index in entry["member_snippet_indices"]) == list(
        range(len(rows))
    )
    assert counts["stamps"] == len(rows)


def test_ranges_link_only_within_a_cadence(tmp_path: Path) -> None:
    first, second, alias = (tmp_path / name for name in ("first.npy", "second.npy", "alias.npy"))
    rows = _sidecar(first, starts=[12], hits=[16])
    rows += _sidecar(second, starts=[12], hits=[16])
    rows += _sidecar(alias, starts=[20], hits=[24])
    manifest = {str(first): "one", str(second): "two", str(alias): "one"}
    result, _ = events.build_candidate_events(rows, manifest)
    assert {entry["cadence_identity"]: entry["n_stamps"] for entry in result} == {
        "one": 2,
        "two": 1,
    }


def test_event_chain_exceeds_the_read_coalescer_limit(tmp_path: Path) -> None:
    path = tmp_path / "wide.npy"
    width = 2**19
    starts = [0, width, 2 * width]
    centers = [_freq(start + width // 2) for start in starts]
    path.with_suffix(".json").write_text(
        json.dumps(
            {
                "stamp_starts": starts,
                "stamp_width": width,
                "stamp_frequencies_mhz": centers,
                "stamp_statistics": [10, 20, 30],
                "merged_hit_frequencies_mhz": centers,
                "geometry": {"fch1": FCH1, "foff": FOFF, "nchans": 3 * width},
                "overlap_search": False,
                "overlap_fraction": None,
            }
        ),
        encoding="utf-8",
    )
    (event,), _ = events.build_candidate_events(
        [_row(path, i, frequency) for i, frequency in enumerate(centers)], {}
    )
    assert event["span_channels"] == 3 * width > 2**20
    assert event["n_ed_hits"] == 3


@pytest.mark.parametrize(
    ("confidences", "distances", "spreads", "starts", "representative"),
    [
        ([0.97, 0.96], [1, 2], [0.5, 0.0], [12, 16], 0),
        ([0.97, 0.97], [2, 1], [0.5, 0.0], [12, 16], 0),
        ([0.97, 0.97], [1, 1], [0.0, None], [12, 16], 0),
        ([0.97, 0.97], [1, 1], [None, None], [12, 16], 1),
        ([0.97, 0.97], [1, 1], [None, None], [12, 20], 0),
        ([0.97, 0.97], [1, 1], [None, None], [16, 16], 0),
    ],
)
def test_representative_key(
    tmp_path: Path,
    confidences: list[float],
    distances: list[float],
    spreads: list[float | None],
    starts: list[int],
    representative: int,
) -> None:
    path = tmp_path / "cadence.npy"
    rows = _sidecar(path, starts=starts, hits=[20])
    for i, row in enumerate(rows):
        row.update(confidence=confidences[i], mc_std=spreads[i], target=f"target {i}")
    survey = {(str(path), i): (distance, 75.0) for i, distance in enumerate(distances)}
    training = {(str(path), i): (i + 1.0, 30.0) for i in range(len(rows))}
    (event,), _ = events.build_candidate_events(rows[::-1], {}, survey=survey, training=training)
    assert event["representative_snippet_index"] == representative
    assert event["target"] == f"target {representative}"
    assert event["confidence_min"] == min(confidences)
    assert event["survey_ood_distance"] == distances[representative]
    assert event["survey_ood_distance_max"] == max(distances)
    assert event["mc_std_max"] == max(
        (spread for spread in spreads if spread is not None), default=None
    )
    assert event["training_ood_distance"] == representative + 1


@pytest.mark.parametrize(
    ("starts", "hits", "stats", "fraction", "channel", "source", "n_centers"),
    [
        ([12, 16], [20], [25, 25], 0.5, 20, "center_stamp", 1),
        ([13, 15], [20], [25, 25], 0.5, 17, "stamp_center", 0),
        ([12, 16], [20], [30, 25], 0.5, 20, "flank_hit", 1),
        ([20, 20], [20, 28], [25, 25], 0.5, 20, "flank_hit_ambiguous", 0),
        ([14, 16], [20], [30, 25], 0.25, 20, "flank_hit", 1),
        ([12, 20], [16, 24], [25, 25], 0.5, 16, "center_stamp", 2),
        ([12, 20], [12, 28], [25, 25], 0.5, 12, "flank_hit_ambiguous", 0),
        ([12, 20], [20], [25, 25], 0.5, 20, "flank_hit", 0),
        ([12, 20], [12, 28], [25, 30], 0.5, 28, "flank_hit", 0),
    ],
)
def test_anchor(
    tmp_path: Path,
    starts: list[int],
    hits: list[int],
    stats: list[float],
    fraction: float,
    channel: int,
    source: str,
    n_centers: int,
) -> None:
    rows = _sidecar(
        tmp_path / "cadence.npy", starts=starts, hits=hits, stats=stats, fraction=fraction
    )
    (event,), _ = events.build_candidate_events(rows, {})
    assert event["frequency_mhz"] == _freq(channel)
    assert event["anchor_source"] == source
    assert event["n_center_stamps"] == n_centers
    assert event["ed_statistic_max"] == max(stats)
    assert event["freq_lo_mhz"] == _freq(max(starts) + WIDTH)
    assert event["freq_hi_mhz"] == _freq(min(starts))
    assert event["span_khz"] == max(starts) + WIDTH - min(starts)


def test_event_id_depends_on_identity_and_extent(tmp_path: Path) -> None:
    site_a, site_b = tmp_path / "a.npy", tmp_path / "renamed.npy"
    h5_paths = ["/remote/target A.h5", "/remote/target B.h5"]
    rows = _sidecar(site_a, starts=[12, 16], hits=[20], h5_paths=h5_paths)
    moved = _sidecar(site_b, starts=[12, 16], hits=[20], h5_paths=h5_paths)
    for row in rows:
        row.update(tag="run-a")
    for row in moved:
        row.update(tag="run-b", target="other", session="elsewhere", catalog_cadence_id="c2")
    (first,), _ = events.build_candidate_events(rows, {})
    (second,), _ = events.build_candidate_events(moved[::-1], {})
    (shorter,), _ = events.build_candidate_events(moved[1:], {})
    identity = hashlib.sha256(json.dumps(h5_paths).encode()).hexdigest()
    digest = hashlib.sha256(json.dumps([identity, 12, 24]).encode()).hexdigest()[:16]
    assert first["event_id"] == second["event_id"] == f"ev{digest}"
    assert shorter["event_id"] != first["event_id"]


def test_integrity_singletons_and_identity_sources(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    missing = tmp_path / "missing.npy"
    bad = tmp_path / "bad.npy"
    bad.with_suffix(".json").write_text("{", encoding="utf-8")
    present = tmp_path / "present.npy"
    rows = _sidecar(present, starts=[12, 16, 20], hits=[20])
    rows[0]["frequency_mhz"] = math.nextafter(rows[0]["frequency_mhz"], math.inf)
    rows[1]["frequency_mhz"] += 0.001
    rows.extend([_row(missing, 2, 1500), _row(missing, 1, 1500), _row(bad, 0, 1501)])
    with caplog.at_level(logging.INFO, logger=events.__name__):
        result, counts = events.build_candidate_events(rows, {str(present): "known"})
    assert counts == {
        "stamps": 6,
        "events": 5,
        "sidecar_unusable": 3,
        "frequency_mismatch": 1,
        "geometry_mismatch": 0,
        "cadences_without_hit_list": 0,
        "geometry_cadences": 1,
        "header_cadences": 0,
    }
    assert "3 unusable sidecar row(s), 1 frequency mismatch(es)" in caplog.text
    assert result[0]["n_stamps"] == 2
    for event in result[1:]:
        assert event["n_stamps"] == 1
        assert all(
            event[field] is None
            for field in (
                "first_channel",
                "last_channel",
                "span_channels",
                "freq_hi_mhz",
                "span_khz",
            )
        )
        assert (
            event["freq_lo_mhz"] == event["frequency_mhz"] == event["members"][0]["frequency_mhz"]
        )
        assert event["anchor_source"] == "database"
    assert result[1]["identity_source"] == "manifest"
    same_file = result[2:4]
    assert [entry["representative_snippet_index"] for entry in same_file] == [1, 2]
    for entry in same_file:
        assert entry["identity_source"] == "stamp_file_name"
        index = entry["representative_snippet_index"]
        extent = [missing.name, "stamp", missing.name, index]
        digest = hashlib.sha256(json.dumps(extent).encode()).hexdigest()[:16]
        assert entry["event_id"] == f"ev{digest}"
    moved, _ = events.build_candidate_events([_row(tmp_path / "move" / missing.name, 1, 1500)], {})
    renamed, _ = events.build_candidate_events([_row(tmp_path / "renamed.npy", 1, 1500)], {})
    assert moved[0]["event_id"] == same_file[0]["event_id"]
    assert renamed[0]["event_id"] != same_file[0]["event_id"]


@pytest.mark.parametrize(("overlap", "fraction"), [(False, 0.25), (True, 0.25), (True, 0.5)])
def test_copy_starts_match_preprocessing(
    tmp_path: Path,
    overlap: bool,
    fraction: float,
) -> None:
    from aetherscan.preprocessing import stamp_starts_from_hits  # noqa: PLC0415

    hit_channels = [2, 12, 24, 253]
    hits = [(channel, float(i), 0.0) for i, channel in enumerate(hit_channels)]
    actual = sorted(
        (start, statistic, 0.0)
        for channel, statistic, _ in hits
        for start, _ in events._copy_starts(channel, WIDTH, overlap, fraction, 256)
    )
    expected = stamp_starts_from_hits(hits, WIDTH, overlap, fraction, 256)
    assert actual == expected
    rows = _sidecar(
        tmp_path / "cadence.npy",
        starts=[start for start, _, _ in expected],
        hits=hit_channels,
        overlap=overlap,
        fraction=fraction,
    )
    result, _ = events.build_candidate_events(rows, {})
    centered = {
        member["start_channel"]
        for event in result
        for member in event["members"]
        if member["is_center_stamp"]
    }
    assert centered == {
        start for start, _, _ in stamp_starts_from_hits(hits, WIDTH, False, fraction, 256)
    }


def test_digest_matches_preprocessing(tmp_path: Path) -> None:
    from aetherscan.preprocessing import DataPreprocessor  # noqa: PLC0415

    paths = ["/telescope/λ.h5", "/telescope/obs 2.h5"]
    rows = _sidecar(tmp_path / "cadence.npy", starts=[0], hits=[4], h5_paths=paths)
    (entry,), _ = events.build_candidate_events(rows, {})
    assert entry["identity_source"] == "sidecar"
    assert entry["cadence_identity"] == DataPreprocessor.cadence_identity(paths)
    assert entry["cadence_identity"] != DataPreprocessor.cadence_identity(paths[::-1])


def test_each_sidecar_parsed_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "cadence.npy"
    rows = _sidecar(path, starts=[0, 4, 8], hits=[8])
    rows = [dict(row, npy_path=f"/old/root/{path.name}") for row in rows]
    real_loader = events._load_sidecar
    calls = []

    def load(sidecar: Path) -> dict[str, Any] | None:
        calls.append(sidecar)
        return real_loader(sidecar)

    monkeypatch.setattr(events, "_load_sidecar", load)
    result, _ = events.build_candidate_events(rows, {}, stamp_dir=tmp_path)
    assert calls == [path.with_suffix(".json")]
    assert result[0]["n_stamps"] == 3


def test_import_without_tensorflow() -> None:
    process = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.modules['tensorflow'] = sys.modules['numpy'] = None; "
            "import aetherscan.candidate_events; "
            "assert 'aetherscan.preprocessing' not in sys.modules; "
            "assert 'aetherscan.db' not in sys.modules",
        ],
        env={**os.environ, "PYTHONPATH": "src"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert process.returncode == 0, process.stderr


def test_singleton_ranking_matches_triage(tmp_path: Path) -> None:
    path = tmp_path / "missing.npy"
    rows = [_row(path, index, 1500) for index in range(4)]
    for row, spread in zip(rows, (None, 0.01, 0.0, 0.01), strict=True):
        row["mc_std"] = spread
    survey = {(str(path), 3): (1.0, 90.0)}
    result, _ = events.build_candidate_events(rows, {}, survey=survey)
    expected = [row["snippet_index"] for row in triage_sort_rows(rows, survey)]
    assert expected == [3, 2, 1, 0]
    assert [event["representative_snippet_index"] for event in result] == expected


def test_ranking_breaks_frequency_ties_by_cadence(tmp_path: Path) -> None:
    a = tmp_path / "a.npy"
    z = tmp_path / "z.npy"
    rows = [_row(z, 0, 1500), _row(a, 1, 1500)]
    result, _ = events.build_candidate_events(rows, {str(a): "a", str(z): "z"})
    assert [event["cadence_identity"] for event in result] == ["a", "z"]


def test_ranking_breaks_cadence_ties_by_first_channel(tmp_path: Path) -> None:
    a = tmp_path / "a.npy"
    b = tmp_path / "b.npy"
    rows_a = _sidecar(a, starts=[0, 8], hits=[8, 12])
    rows_b = _sidecar(b, starts=[32], hits=[36])
    for path, rows, starts, base in (
        (a, rows_a, [0, 8], 1500.0),
        (b, rows_b, [32], 1503.0),
    ):
        sidecar = path.with_suffix(".json")
        data = json.loads(sidecar.read_text(encoding="utf-8"))
        data["geometry"].update(fch1=base, foff=-0.125)
        data["stamp_frequencies_mhz"] = [base - (start + 4) * 0.125 for start in starts]
        for row, frequency in zip(rows, data["stamp_frequencies_mhz"], strict=True):
            row["frequency_mhz"] = frequency
        sidecar.write_text(json.dumps(data), encoding="utf-8")
    result, _ = events.build_candidate_events(rows_b + rows_a[1:], {str(a): "same", str(b): "same"})
    assert result[0]["freq_lo_mhz"] == result[1]["freq_lo_mhz"]
    assert [event["first_channel"] for event in result] == [8, 32]


def test_singleton_id_distinguishes_files_with_same_cadence(tmp_path: Path) -> None:
    paths = [tmp_path / name for name in ("a.npy", "b.npy")]
    rows = [_row(path, 0, 1500) for path in paths]
    identities = {str(path): "same" for path in paths}
    first, _ = events.build_candidate_events(rows, identities)
    second, _ = events.build_candidate_events(rows[::-1], identities)
    expected = {
        "ev" + hashlib.sha256(json.dumps(["same", "stamp", path.name, 0]).encode()).hexdigest()[:16]
        for path in paths
    }
    assert {event["event_id"] for event in first} == expected
    assert first == second


def test_overlapping_stamps_of_different_widths_stay_separate(tmp_path: Path) -> None:
    rows = []
    for index, (start, width) in enumerate(((10, 24), (12, 4), (24, 8))):
        path = tmp_path / f"{index}.npy"
        (row,) = _sidecar(path, starts=[start], hits=[start + width // 2], overlap=False)
        sidecar = path.with_suffix(".json")
        data = json.loads(sidecar.read_text(encoding="utf-8"))
        data["stamp_width"] = width
        row["frequency_mhz"] = _freq(start + width // 2)
        data["stamp_frequencies_mhz"] = [row["frequency_mhz"]]
        sidecar.write_text(json.dumps(data), encoding="utf-8")
        rows.append(row)
    result, _ = events.build_candidate_events(rows, {row["npy_path"]: "same" for row in rows})
    assert sorted((e["first_channel"], e["last_channel"], e["n_stamps"]) for e in result) == [
        (10, 34, 1),
        (12, 16, 1),
        (24, 32, 1),
    ]


def test_groups_keeps_furthest_stop_for_mixed_widths() -> None:
    wide = events._Grid(24, FCH1, FOFF, 256, "geometry", {})
    narrow = events._Grid(4, FCH1, FOFF, 256, "geometry", {})
    stamps = [
        events._Stamp(
            row={},
            member={"start_channel": start, "snippet_index": index, "npy_path": "stamps.npy"},
            identity="same",
            identity_source="manifest",
            grid=grid,
        )
        for index, (start, grid) in enumerate(((10, wide), (12, narrow), (24, narrow)))
    ]
    assert list(events._groups(stamps[::-1])) == [stamps]


def test_anchor_uses_duplicate_start_occurrence(tmp_path: Path) -> None:
    rows = _sidecar(tmp_path / "cadence.npy", starts=[12, 16, 20, 20, 24, 28], hits=[28, 20])
    (later_hit,), _ = events.build_candidate_events(rows[2:3], {})
    (earlier_hit,), _ = events.build_candidate_events(rows[3:4], {})
    assert (later_hit["frequency_mhz"], later_hit["anchor_source"]) == (_freq(28), "flank_hit")
    assert (earlier_hit["frequency_mhz"], earlier_hit["anchor_source"]) == (_freq(20), "flank_hit")


def test_anchor_uses_placement_for_odd_width(tmp_path: Path) -> None:
    path = tmp_path / "odd.npy"
    rows = _sidecar(path, starts=[12, 16, 20], hits=[20])
    sidecar = path.with_suffix(".json")
    data = json.loads(sidecar.read_text(encoding="utf-8"))
    data["stamp_width"] = 9
    sidecar.write_text(json.dumps(data), encoding="utf-8")
    (event,), _ = events.build_candidate_events(rows[:1], {})
    assert (event["last_channel"], event["frequency_mhz"], event["anchor_source"]) == (
        21,
        _freq(20),
        "flank_hit",
    )


def test_nonfinite_ood_scores_are_missing(tmp_path: Path) -> None:
    path = tmp_path / "cadence.npy"
    rows = _sidecar(path, starts=[12, 16], hits=[20])
    survey = {(str(path), 0): (math.nan, 25.0), (str(path), 1): (2.0, math.inf)}
    training = {(str(path), 0): (4.0, -math.inf), (str(path), 1): (math.inf, 75.0)}
    (event,), _ = events.build_candidate_events(rows, {}, survey=survey, training=training)
    first, second = event["members"]
    assert (first["survey_ood_distance"], first["survey_ood_percentile"]) == (None, 25.0)
    assert (first["training_ood_distance"], first["training_ood_percentile"]) == (4.0, None)
    assert (second["survey_ood_distance"], second["survey_ood_percentile"]) == (2.0, None)
    assert (second["training_ood_distance"], second["training_ood_percentile"]) == (None, 75.0)
    assert event["survey_ood_distance_max"] == 2.0


def test_sidecar_grid_with_overflowing_bounds_is_unusable(tmp_path: Path) -> None:
    path = tmp_path / "overflow.npy"
    rows = _sidecar(path, starts=[0], hits=[4], overlap=False)
    metadata = path.with_suffix(".json")
    data = json.loads(metadata.read_text(encoding="utf-8"))
    base, offset = -1.5e308, 4e307
    frequency = base + offset * 4
    data["geometry"].update(fch1=base, foff=offset)
    data["merged_hit_frequencies_mhz"] = data["stamp_frequencies_mhz"] = [frequency]
    rows[0]["frequency_mhz"] = frequency
    metadata.write_text(json.dumps(data), encoding="utf-8")
    (event,), counts = events.build_candidate_events(rows, {})
    assert counts["sidecar_unusable"] == 1
    assert event["anchor_source"] == "database"
    assert event["freq_hi_mhz"] is None
    assert event["frequency_mhz"] == frequency


@pytest.mark.parametrize("component", ["fch1", "foff"])
def test_overlapping_stamps_of_different_frequency_grids_stay_separate(
    tmp_path: Path,
    component: str,
) -> None:
    first, second = (tmp_path / name for name in ("first.npy", "second.npy"))
    rows = _sidecar(first, starts=[12], hits=[16])
    second_rows = _sidecar(second, starts=[16], hits=[20])
    metadata = second.with_suffix(".json")
    data = json.loads(metadata.read_text(encoding="utf-8"))
    data["geometry"][component] *= 2
    base, offset = (data["geometry"][field] for field in ("fch1", "foff"))
    frequency = base + offset * 20
    data["merged_hit_frequencies_mhz"] = data["stamp_frequencies_mhz"] = [frequency]
    metadata.write_text(json.dumps(data), encoding="utf-8")
    second_rows[0]["frequency_mhz"] = frequency
    rows += second_rows

    result, _ = events.build_candidate_events(rows, {str(first): "same", str(second): "same"})
    assert {entry["cadence_identity"] for entry in result} == {"same"}
    assert sorted((e["first_channel"], e["last_channel"], e["n_stamps"]) for e in result) == [
        (12, 20, 1),
        (16, 24, 1),
    ]


def test_nonfinite_hit_frequency_preserves_grouping_and_known_copies(tmp_path: Path) -> None:
    path = tmp_path / "cadence.npy"
    rows = _sidecar(
        path,
        starts=[12, 16, 20, 20, 24, 28, 32, 36, 40],
        hits=[20, 28, 40],
        stats=[10, 10, 10, 20, 20, 20, 30, 30, 30],
    )
    metadata = path.with_suffix(".json")
    data = json.loads(metadata.read_text(encoding="utf-8"))
    data["merged_hit_frequencies_mhz"][1] = math.nan
    metadata.write_text(json.dumps(data), encoding="utf-8")

    (event,), counts = events.build_candidate_events(rows, {})
    assert counts["sidecar_unusable"] == counts["cadences_without_hit_list"] == 0
    assert event["n_stamps"] == 9
    assert [m["snippet_index"] for m in event["members"] if m["is_center_stamp"]] == [1, 7]
    assert event["n_ed_hits"] == 3
    assert (event["frequency_mhz"], event["anchor_source"]) == (_freq(40), "center_stamp")
    # The missing hit shares this start. The remaining possible copy cannot identify either row.
    (unattributed,), _ = events.build_candidate_events(rows[2:3], {})
    assert (unattributed["frequency_mhz"], unattributed["anchor_source"]) == (
        _freq(24),
        "stamp_center",
    )


def test_distinct_hits_with_equal_statistics_are_counted(tmp_path: Path) -> None:
    rows = _sidecar(tmp_path / "cadence.npy", starts=[12, 16, 20, 24, 28, 32], hits=[20, 32])
    (event,), _ = events.build_candidate_events(rows, {})
    assert event["n_ed_hits"] == 2
    assert event["ed_statistic_max"] == 10.0


def test_ood_lookup_uses_integer_snippet_index(tmp_path: Path) -> None:
    path = tmp_path / "cadence.npy"
    (row,) = _sidecar(path, starts=[12], hits=[16])
    row["snippet_index"] = "0"
    key = (str(path), 0)
    (event,), _ = events.build_candidate_events(
        [row], {}, survey={key: (2.0, 30.0)}, training={key: (4.0, 50.0)}
    )
    assert event["representative_snippet_index"] == 0
    assert (event["survey_ood_distance"], event["training_ood_distance"]) == (2.0, 4.0)
