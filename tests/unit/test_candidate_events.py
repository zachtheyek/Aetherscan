"""Exercise native-channel event geometry and deterministic ranking."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import math
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from aetherscan import candidate_events as events
from aetherscan import candidate_figures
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


def _tile_sidecar(path: Path, *, stride: int, nchans: int = 256) -> list[dict[str, Any]]:
    """Write the sidecar of a tile-grid cadence and return one row per tile of its grid."""
    starts = list(range(0, nchans - WIDTH + 1, stride))
    frequencies = [_freq(start + WIDTH // 2) for start in starts]
    path.with_suffix(".json").write_text(
        json.dumps(
            {
                "geometry": {"fch1": FCH1, "foff": FOFF, "nchans": nchans},
                "stamp_starts": starts,
                "stamp_width": WIDTH,
                "stamp_frequencies_mhz": frequencies,
                "h5_paths": [f"/telescope/{path.stem}.h5"],
                "overlap_search": stride < WIDTH,
                "overlap_fraction": stride / WIDTH if stride < WIDTH else None,
                "proposal": "tile_grid",
                "tile_stride": stride,
                "n_tiles": len(starts),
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


@pytest.mark.parametrize(
    ("stride", "tiles", "extents", "sizes"),
    [
        # Half-width steps: neighbouring candidate tiles overlap and form one event.
        (4, [3, 4, 5, 9], [(12, 28), (36, 44)], [3, 1]),
        # Full-width steps: neighbouring candidate tiles abut, and still form one event.
        (8, [2, 3, 6], [(16, 32), (48, 56)], [2, 1]),
        # The tile between two candidates is not one: at half-width steps the two abut, and
        # join. Two tiles between them leave a gap.
        (4, [3, 5], [(12, 28)], [2]),
        (4, [3, 6], [(12, 20), (24, 32)], [1, 1]),
    ],
)
def test_tile_grid_candidates_form_events(
    tmp_path: Path,
    stride: int,
    tiles: list[int],
    extents: list[tuple[int, int]],
    sizes: list[int],
) -> None:
    grid = _tile_sidecar(tmp_path / "cadence.npy", stride=stride)
    rows = [dict(grid[index]) for index in tiles]
    # The second candidate has the highest score and represents its event.
    rows[1]["confidence"] = 0.99
    result, counts = events.build_candidate_events(rows[::-1], {})
    result.sort(key=lambda event: event["first_channel"])
    assert [(entry["first_channel"], entry["last_channel"]) for entry in result] == extents
    assert [entry["n_stamps"] for entry in result] == sizes
    assert counts["sidecar_unusable"] == counts["cadences_without_hit_list"] == 0
    assert counts["geometry_cadences"] == 1 and counts["events"] == len(extents)
    for entry in result:
        # A tile has no detection statistic: nothing is counted as a hit, and the anchor
        # is the centre of the tile that represents the event.
        assert entry["anchor_source"] == "tile_center"
        assert entry["n_ed_hits"] is None and entry["ed_statistic_max"] is None
        assert entry["n_center_stamps"] is None
        representative = entry["representative_snippet_index"]
        assert entry["frequency_mhz"] == _freq(representative * stride + WIDTH // 2)
        for member in entry["members"]:
            assert member["k2"] is None and member["is_center_stamp"] is None
            assert member["start_channel"] == member["snippet_index"] * stride
    owner = next(entry for entry in result if tiles[1] in entry["member_snippet_indices"])
    assert owner["representative_snippet_index"] == tiles[1]
    assert owner["confidence"] == 0.99
    lines = candidate_figures.event_annotation(owner).splitlines()
    assert any(line.endswith("(tile_center)") for line in lines)
    assert any(line.startswith("stamps:") and "| hits: n/a" in line for line in lines)


@pytest.mark.parametrize("damage", ["index", "start", "frequency"])
def test_tile_grid_sidecar_rows_can_still_be_unusable(tmp_path: Path, damage: str) -> None:
    path = tmp_path / "cadence.npy"
    grid = _tile_sidecar(path, stride=4)
    row = dict(grid[3])
    sidecar = json.loads(path.with_suffix(".json").read_text())
    if damage == "index":
        row["snippet_index"] = len(grid) + 5
    elif damage == "start":
        sidecar["stamp_starts"][3] = "12"
    else:
        sidecar["stamp_frequencies_mhz"][3] = None
    path.with_suffix(".json").write_text(json.dumps(sidecar))
    [entry], counts = events.build_candidate_events([row], {})
    assert counts["sidecar_unusable"] == 1
    assert entry["first_channel"] is None and entry["anchor_source"] == "database"
    # No detection ran for a tile, whether or not its geometry can be used: the count is
    # empty, not zero. (A detected stamp without geometry keeps the zero it always had.)
    assert entry["n_ed_hits"] is None and entry["ed_statistic_max"] is None
    assert entry["n_center_stamps"] is None


_ABSENT = object()


@pytest.mark.parametrize(
    "proposal", [_ABSENT, None, "energy_detection", "tile", "TILE_GRID", True, 1, ["tile_grid"]]
)
def test_a_statistic_is_still_required_outside_a_tile_grid(tmp_path: Path, proposal: Any) -> None:
    # Only the exact marker makes a sidecar a tile grid's.
    path = tmp_path / "cadence.npy"
    rows = _sidecar(path, starts=[12, 16], hits=[20])
    sidecar = json.loads(path.with_suffix(".json").read_text())
    del sidecar["stamp_statistics"]
    if proposal is not _ABSENT:
        sidecar["proposal"] = proposal
    path.with_suffix(".json").write_text(json.dumps(sidecar))
    result, counts = events.build_candidate_events(rows, {})
    assert counts["sidecar_unusable"] == 2
    assert all(entry["first_channel"] is None for entry in result)


def test_a_tile_sidecar_ignores_detection_fields(tmp_path: Path) -> None:
    # A tile sidecar that also carries statistics and a hit list (it never does): the marker
    # decides, and nothing of a detection is read into the events.
    path = tmp_path / "cadence.npy"
    grid = _tile_sidecar(path, stride=8)
    sidecar = json.loads(path.with_suffix(".json").read_text())
    sidecar["stamp_statistics"] = [50.0] * len(grid)
    sidecar["merged_hit_frequencies_mhz"] = sidecar["stamp_frequencies_mhz"]
    path.with_suffix(".json").write_text(json.dumps(sidecar))
    result, counts = events.build_candidate_events([dict(grid[2]), dict(grid[3])], {})
    [entry] = result
    assert (entry["first_channel"], entry["last_channel"]) == (16, 32)
    assert entry["anchor_source"] == "tile_center"
    assert entry["n_ed_hits"] is None and entry["ed_statistic_max"] is None
    assert entry["n_center_stamps"] is None
    assert all(m["k2"] is None and m["is_center_stamp"] is None for m in entry["members"])
    assert counts["sidecar_unusable"] == counts["cadences_without_hit_list"] == 0


@pytest.mark.parametrize(("tile_index", "same_extent"), [(3, False), (2, True)])
def test_tiles_and_detected_stamps_of_one_cadence_do_not_join(
    tmp_path: Path, tile_index: int, same_extent: bool
) -> None:
    # A report over rows of both kinds for one cadence (two runs' files read together): a
    # detected stamp at [16, 24) and a tile that abuts it or covers the same channels.
    detected, tiles = tmp_path / "detected.npy", tmp_path / "tiles.npy"
    rows = _sidecar(detected, starts=[16], hits=[20])
    rows.append(dict(_tile_sidecar(tiles, stride=8)[tile_index]))
    manifest = {str(detected): "one", str(tiles): "one"}
    result, counts = events.build_candidate_events(rows, manifest)
    by_anchor = {entry["anchor_source"]: entry for entry in result}
    assert set(by_anchor) == {"center_stamp", "tile_center"}
    assert counts["events"] == 2 and counts["sidecar_unusable"] == 0
    assert by_anchor["center_stamp"]["n_ed_hits"] == 1
    assert by_anchor["center_stamp"]["ed_statistic_max"] == 10.0
    assert by_anchor["tile_center"]["n_ed_hits"] is None
    assert all(entry["n_stamps"] == 1 for entry in result)
    extents = {(entry["first_channel"], entry["last_channel"]) for entry in result}
    assert (len(extents) == 1) is same_extent
    assert len({entry["event_id"] for entry in result}) == 2


def test_an_event_identifier_of_detected_stamps_is_what_it_was(tmp_path: Path) -> None:
    # The identifier of an energy-detection event does not depend on the tile marker's
    # existence: it is the digest of the same key as before.
    path = tmp_path / "cadence.npy"
    [entry], _ = events.build_candidate_events(_sidecar(path, starts=[16], hits=[20]), {})
    key = [entry["cadence_identity"], FCH1, FOFF, WIDTH, 16, 24]
    assert entry["event_id"] == "ev" + hashlib.sha256(json.dumps(key).encode()).hexdigest()[:16]
    tile_path = tmp_path / "tiles.npy"
    [tile], _ = events.build_candidate_events([dict(_tile_sidecar(tile_path, stride=8)[2])], {})
    tile_key = [tile["cadence_identity"], FCH1, FOFF, WIDTH, 16, 24, "tile_grid"]
    assert tile["event_id"] == (
        "ev" + hashlib.sha256(json.dumps(tile_key).encode()).hexdigest()[:16]
    )


def test_events_without_geometry_keep_the_kinds_apart(tmp_path: Path) -> None:
    # Two runs keep a cadence's files under the same name in their own directories. With both
    # sidecars unusable, a detected stamp and a tile with the same index still get their own
    # identifiers; the detected stamp's is the one it always had.
    (tmp_path / "ed").mkdir()
    (tmp_path / "tiles").mkdir()
    detected, tiles = tmp_path / "ed" / "cadence.npy", tmp_path / "tiles" / "cadence.npy"
    rows = _sidecar(detected, starts=[16], hits=[20])[:1]
    rows.append(dict(_tile_sidecar(tiles, stride=8)[0]))
    for path in (detected, tiles):
        sidecar = json.loads(path.with_suffix(".json").read_text())
        sidecar["stamp_frequencies_mhz"][0] = None
        path.with_suffix(".json").write_text(json.dumps(sidecar))
    manifest = {str(detected): "one", str(tiles): "one"}
    result, counts = events.build_candidate_events(rows, manifest)
    assert counts["sidecar_unusable"] == 2
    assert all(entry["first_channel"] is None for entry in result)
    by_path = {entry["members"][0]["npy_path"]: entry["event_id"] for entry in result}
    assert len(set(by_path.values())) == 2
    key = ["one", "stamp", "cadence.npy", 0]
    assert by_path[str(detected)] == (
        "ev" + hashlib.sha256(json.dumps(key).encode()).hexdigest()[:16]
    )


def test_a_detected_stamp_without_geometry_still_counts_zero_hits(tmp_path: Path) -> None:
    path = tmp_path / "cadence.npy"
    rows = _sidecar(path, starts=[16], hits=[20])
    sidecar = json.loads(path.with_suffix(".json").read_text())
    sidecar["stamp_frequencies_mhz"][0] = None
    path.with_suffix(".json").write_text(json.dumps(sidecar))
    [entry], counts = events.build_candidate_events(rows, {})
    assert counts["sidecar_unusable"] == 1 and entry["first_channel"] is None
    assert entry["n_ed_hits"] == 0


def test_a_tile_event_is_anchored_on_the_grid_not_on_the_database_frequency(
    tmp_path: Path,
) -> None:
    # The row's frequency may differ from the grid's by rounding and still agree with it; the
    # event's frequency is the grid's value at the centre of the representative tile.
    path = tmp_path / "cadence.npy"
    row = dict(_tile_sidecar(path, stride=8)[2])
    exact = _freq(2 * 8 + WIDTH // 2)
    row["frequency_mhz"] = math.nextafter(exact, math.inf)
    assert row["frequency_mhz"] != exact
    [entry], counts = events.build_candidate_events([row], {})
    assert counts["sidecar_unusable"] == counts["frequency_mismatch"] == 0
    assert entry["anchor_source"] == "tile_center"
    assert entry["frequency_mhz"] == exact


def test_a_detected_stamp_keeps_the_cascade_bounds_check(tmp_path: Path) -> None:
    # The same odd width as below, for a detected stamp: its check is twice the half width,
    # as it always was, so this stamp keeps its geometry (and its last channel runs one past
    # the band, which is the cascade's own convention and not this change's to alter).
    path = tmp_path / "cadence.npy"
    width, nchans, start = 7, 32, 26
    frequency = _freq(start + width // 2)
    path.with_suffix(".json").write_text(
        json.dumps(
            {
                "geometry": {"fch1": FCH1, "foff": FOFF, "nchans": nchans},
                "stamp_starts": [start],
                "stamp_width": width,
                "stamp_statistics": [10.0],
                "stamp_frequencies_mhz": [frequency],
                "merged_hit_frequencies_mhz": [],
                "h5_paths": ["/telescope/cadence.h5"],
                "overlap_search": False,
                "overlap_fraction": None,
            }
        ),
        encoding="utf-8",
    )
    [entry], counts = events.build_candidate_events([_row(path, 0, frequency)], {})
    assert counts["geometry_mismatch"] == counts["sidecar_unusable"] == 0
    assert (entry["first_channel"], entry["last_channel"]) == (start, start + width)
    key = [entry["cadence_identity"], FCH1, FOFF, width, start, start + width]
    assert entry["event_id"] == "ev" + hashlib.sha256(json.dumps(key).encode()).hexdigest()[:16]


def test_a_tile_must_fit_the_band(tmp_path: Path) -> None:
    # An odd width: the cascade's check (twice the half width) would let the last channel
    # run one past the band. A tile is checked at its full width.
    path = tmp_path / "cadence.npy"
    width, nchans, start = 7, 32, 26
    frequency = _freq(start + width // 2)
    path.with_suffix(".json").write_text(
        json.dumps(
            {
                "geometry": {"fch1": FCH1, "foff": FOFF, "nchans": nchans},
                "stamp_starts": [start],
                "stamp_width": width,
                "stamp_frequencies_mhz": [frequency],
                "h5_paths": ["/telescope/cadence.h5"],
                "overlap_search": False,
                "overlap_fraction": None,
                "proposal": "tile_grid",
            }
        ),
        encoding="utf-8",
    )
    [entry], counts = events.build_candidate_events([_row(path, 0, frequency)], {})
    assert counts["geometry_mismatch"] == 1
    assert entry["first_channel"] is None and entry["anchor_source"] == "database"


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
    assert min(event["members"], key=events.representative_key)["snippet_index"] == representative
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


def test_event_id_depends_on_identity_grid_and_extent(tmp_path: Path) -> None:
    site_a, site_b = tmp_path / "a.npy", tmp_path / "renamed.npy"
    h5_paths = ["/remote/target A.h5", "/remote/target B.h5"]
    rows = _sidecar(site_a, starts=[12, 16], hits=[20], h5_paths=h5_paths)
    moved = _sidecar(site_b, starts=[12, 16], hits=[20], h5_paths=h5_paths)
    for path, fch1 in ((site_a, 1500), (site_b, 1500.0)):
        metadata = path.with_suffix(".json")
        data = json.loads(metadata.read_text(encoding="utf-8"))
        data["header"] = data.pop("geometry")
        data["header"]["fch1"] = fch1
        metadata.write_text(json.dumps(data), encoding="utf-8")
    for row in rows:
        row.update(tag="run-a")
    for row in moved:
        row.update(tag="run-b", target="other", session="elsewhere", catalog_cadence_id="c2")
    (first,), _ = events.build_candidate_events(rows, {})
    (second,), _ = events.build_candidate_events(moved[::-1], {})
    (shorter,), _ = events.build_candidate_events(moved[1:], {})
    identity = hashlib.sha256(json.dumps(h5_paths).encode()).hexdigest()
    event_key = [identity, FCH1, FOFF, WIDTH, 12, 24]
    digest = hashlib.sha256(json.dumps(event_key).encode()).hexdigest()[:16]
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
        "events_without_frequency": 0,
        "events_with_unknown_band": 5,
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
            "import sys; sys.modules['tensorflow'] = sys.modules['numpy'] = "
            "sys.modules['matplotlib'] = None; "
            "import aetherscan.candidate_events; "
            "assert 'aetherscan.candidate_figures' not in sys.modules; "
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


def test_geometryless_singletons_share_id_for_same_basename_and_index(tmp_path: Path) -> None:
    paths = [tmp_path / directory / "same.npy" for directory in ("a", "b")]
    rows = [_row(path, 0, frequency) for path, frequency in zip(paths, (1400, 1500), strict=True)]
    result, _ = events.build_candidate_events(rows, {})
    assert [event["first_channel"] for event in result] == [None, None]
    digest = hashlib.sha256(b'["same.npy", "stamp", "same.npy", 0]').hexdigest()[:16]
    assert [event["event_id"] for event in result] == [f"ev{digest}"] * 2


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
    second_rows = _sidecar(second, starts=[12], hits=[16])
    metadata = second.with_suffix(".json")
    data = json.loads(metadata.read_text(encoding="utf-8"))
    data["geometry"][component] *= 2
    base, offset = (data["geometry"][field] for field in ("fch1", "foff"))
    frequency = base + offset * 16
    data["merged_hit_frequencies_mhz"] = data["stamp_frequencies_mhz"] = [frequency]
    metadata.write_text(json.dumps(data), encoding="utf-8")
    second_rows[0]["frequency_mhz"] = frequency
    rows += second_rows

    result, _ = events.build_candidate_events(rows, {str(first): "same", str(second): "same"})
    assert {entry["cadence_identity"] for entry in result} == {"same"}
    assert sorted((e["first_channel"], e["last_channel"], e["n_stamps"]) for e in result) == [
        (12, 20, 1),
        (12, 20, 1),
    ]
    assert len({event["event_id"] for event in result}) == len(result)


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


def _oracle_counts(bounds: list[tuple[float, float]], identities: list[str]) -> list[int]:
    points = {edge for bound in bounds for edge in bound}
    counts = {
        point: len(
            {
                key
                for (lo, hi), key in zip(bounds, identities, strict=False)
                if key and lo <= point <= hi
            }
        )
        for point in points
    }
    return [max(count for point, count in counts.items() if lo <= point <= hi) for lo, hi in bounds]


def _event_records(
    bounds: list[tuple[float, float]], targets: list[str], cadences: list[str]
) -> list[dict[str, Any]]:
    return [
        {
            "event_id": f"ev{i:03}",
            "target": target,
            "frequency_mhz": low,
            "freq_lo_mhz": low,
            "freq_hi_mhz": high if low != high else None,
            "cadence_identity": cadence,
            "npy_path": f"{cadence}.npy",
            "representative_snippet_index": i,
            "members": [
                {
                    "npy_path": f"{cadence}.npy",
                    "snippet_index": i,
                    "start_channel": None,
                    "frequency_mhz": low,
                }
            ],
        }
        for i, ((low, high), target, cadence) in enumerate(
            zip(bounds, targets, cadences, strict=False)
        )
    ]


def _oracle_evidence(
    ordered: list[int],
    i: int,
    bounds: list[tuple[float, float]],
    targets: list[str],
    window: float,
) -> list[str]:
    low, high = bounds[i]
    position = ordered.index(i)
    sample = []
    for side in (ordered[:position][::-1], ordered[position + 1 :]):
        visits = 0
        collected = 0
        in_own_run = False
        for j in side:
            own_target = targets[j] == targets[i]
            if in_own_run and own_target:
                continue
            in_own_run = own_target
            visits += 1
            if visits > 32:
                break
            other_low, other_high = bounds[j]
            gap = max(0, low - other_high, other_low - high)
            if not own_target and targets[j] and gap <= window:
                sample.append((gap, f"ev{j:03}"))
                collected += 1
                if collected == 5:
                    break
    return [event_id for _, event_id in sorted(sample)[:5]]


def test_recurrence_counts_and_evidence_match_oracles() -> None:
    rng = random.Random(489)
    window = 0.25
    pad = window / 2
    for case in range(300):
        bounds = []
        for _ in range(rng.randint(2, 32)):
            start = 1500 + rng.randrange(30) / 8
            bounds.append((start, start + rng.randrange(7) / 8))
        # These two point extents meet only at their padded ends.
        bounds[:2] = [(1500.0, 1500.0), (1500.25, 1500.25)]
        names = ["Alpha", "Beta"] + [
            rng.choice((" alpha ", "Beta", "C", "Unknown", "", " ? ")) for _ in bounds[2:]
        ]
        if case % 10 == 0:
            bounds.extend([(1500.125, 1500.125)] * 50)
            names.extend(["ALPHA"] * 50)
        normalized = [name.strip().casefold() for name in names]
        targets = ["" if name in ("unknown", "?") else name for name in normalized]
        cadences = [str(rng.randrange(14)) for _ in bounds]
        catalogue = _event_records(bounds, names, cadences)
        shuffled = rng.sample(catalogue, len(catalogue))
        events._annotate_interference(shuffled, window, 3, [])
        padded = [(lo - pad, hi + pad) for lo, hi in bounds]
        assert [event["recurrence_n_targets"] for event in catalogue] == _oracle_counts(
            padded, targets
        )
        assert [event["recurrence_n_targets_exact"] for event in catalogue] == _oracle_counts(
            bounds, targets
        )
        assert [event["recurrence_n_cadences"] for event in catalogue] == _oracle_counts(
            padded, cadences
        )
        ordered = sorted(range(len(bounds)), key=lambda i: (*bounds[i], catalogue[i]["event_id"]))
        by_id = {
            event["event_id"]: target for event, target in zip(catalogue, targets, strict=True)
        }
        for i, event in enumerate(catalogue):
            expected_ids = _oracle_evidence(ordered, i, bounds, targets, window)
            assert event["recurrence_event_ids"] == expected_ids
            sample = {targets[i], *(by_id[event_id] for event_id in expected_ids)}
            assert event["recurrence_targets"] == sorted(sample - {""})


def test_recurrence_target_sample_names_detections_beyond_half_window() -> None:
    bounds = [(1575.0, 1575.0), (1575.18, 1575.18), (1575.19, 1575.19)]
    catalogue = _event_records(bounds, ["A", "B", "C"], ["1", "2", "3"])
    events._annotate_interference(catalogue, 0.2, 3, [])

    event = catalogue[0]
    flag = next(flag for flag in event["flags"] if flag["kind"] == "recurrence")
    assert event["recurrence_n_targets"] == flag["recurrence_n_targets"] == 3
    assert event["recurrence_event_ids"] == flag["event_ids"] == ["ev001", "ev002"]
    assert event["recurrence_targets"] == flag["targets"] == ["a", "b", "c"]


def test_crowded_recurrence_group_keeps_the_full_target_list() -> None:
    targets = [f"target{i:03}" for i in range(300)]
    names = [*targets, " TARGET000 "]
    catalogue = _event_records([(1500.0, 1500.0)] * len(names), names, names)
    events._annotate_interference(catalogue, 0.2, 3, [])

    (group,) = events._group_records(catalogue, 0.1)
    assert group["targets"] == targets
    assert group["event_ids"] == sorted(event["event_id"] for event in catalogue)
    for event in catalogue:
        assert event["recurrence_group"] == group["group_id"]
        assert event["recurrence_n_targets"] == len(targets)
        assert len(event["recurrence_targets"]) == 6
        (flag,) = event["flags"]
        assert flag["targets"] == event["recurrence_targets"]


def test_recurrence_group_lists_known_targets_only() -> None:
    names = ["alpha", "beta", "gamma", " Unknown ", "?", ""]
    catalogue = _event_records([(1500.0, 1500.0)] * len(names), names, names)
    events._annotate_interference(catalogue, 0.2, 3, [])

    (group,) = events._group_records(catalogue, 0.1)
    # An event of unknown target belongs to the group and is not a target of it.
    assert group["targets"] == ["alpha", "beta", "gamma"]
    assert group["event_ids"] == sorted(event["event_id"] for event in catalogue)


def test_evidence_jumps_long_run_but_stops_at_visit_limit() -> None:
    bounds = [(1500.0, 1500.0)] * 70 + [(1500.125, 1500.125)]
    catalogue = _event_records(bounds, ["same"] * 70 + ["other"], ["one"] * len(bounds))
    events._annotate_interference(catalogue, 0.25, 2, [])
    assert catalogue[0]["recurrence_event_ids"] == ["ev070"]

    bounds = [(1500.0, 1600.0)] + [(1510.0 + i, 1510.0 + i) for i in range(60)]
    bounds.append((1600.0, 1600.0))
    names = ["wide"] + ["observer"] * 60 + ["own"]
    catalogue = _event_records(bounds, names, ["one"] * len(bounds))
    events._annotate_interference(catalogue, 0.25, 2, [])
    assert catalogue[-1]["recurrence_n_targets"] == 2
    assert (
        catalogue[-1]["recurrence_event_ids"]
        == _oracle_evidence(list(range(len(bounds))), len(bounds) - 1, bounds, names, 0.25)
        == []
    )
    assert catalogue[-1]["recurrence_targets"] == ["own"]


def test_recurrence_across_the_standalone_reports_fixed_bins(tmp_path: Path) -> None:
    path = Path(__file__).resolve().parents[2] / "utils" / "candidate_rfi_report.py"
    spec = importlib.util.spec_from_file_location("standalone_candidate_rfi_report", path)
    assert spec is not None and spec.loader is not None
    report = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(report)
    rows = [
        _row(tmp_path / f"{i}.npy", 0, freq)
        for i, freq in enumerate((1575.199, 1575.2005, 1575.201))
    ]
    for i, row in enumerate(rows):
        row["target"] = f"target {i}"
    assert [entry["n_targets"] for entry in report.coincidence_bins(rows, 0.2, 1)] == [2, 1]
    assert report.coincidence_bins(rows, 0.2, 3) == []
    catalogue, _ = events.build_candidate_events(rows, {})
    assert all(event["recurs_on_independent_targets"] for event in catalogue)
    assert all(event["recurrence_n_targets"] == 3 for event in catalogue)
    assert all(event["recurrence_n_targets_exact"] == 1 for event in catalogue)


def test_target_identity_window_and_threshold(tmp_path: Path) -> None:
    frequencies = [1500.0, 1500.0, 1500.25, 1500.25]
    rows = [_row(tmp_path / f"{i}.npy", 0, freq) for i, freq in enumerate(frequencies)]
    for row, target in zip(rows, (" Straße ", "STRASSE", "b", " Unknown "), strict=True):
        row["target"] = target
    for window, threshold, count, flagged in (
        (0.249, 2, 1, False),
        (0.25, 2, 2, True),
        (0.251, 3, 2, False),
    ):
        catalogue, _ = events.build_candidate_events(
            rows, {}, recurrence_window_mhz=window, min_targets=threshold
        )
        assert {event["recurrence_n_targets"] for event in catalogue} == {count}
        assert {event["recurrence_n_targets_exact"] for event in catalogue} == {1}
        assert {event["recurs_on_independent_targets"] for event in catalogue} == {flagged}
        assert {event["recurrence_n_cadences"] for event in catalogue} == (
            {2} if count == 1 else {4}
        )
        assert {tuple(event["recurrence_targets"]) for event in catalogue} == (
            {("strasse",), ("b",)} if count == 1 else {("b", "strasse")}
        )


def test_recurrence_group_chain_does_not_inflate_counts() -> None:
    bounds = [(1500.0, 1500.0), (1500.25, 1500.25), (1500.5, 1500.5)]
    catalogue = _event_records(bounds, ["a", "b", "c"], ["1", "2", "3"])
    events._annotate_interference(catalogue, 0.25, 3, [])
    assert len({event["recurrence_group"] for event in catalogue}) == 1
    assert all(event["recurrence_n_targets"] == 2 for event in catalogue)
    assert not any(event["recurs_on_independent_targets"] for event in catalogue)


def test_rank_places_unflagged_first_then_preserves_triage_order(tmp_path: Path) -> None:
    rows = [
        _row(tmp_path / f"{i}.npy", 0, frequency)
        for i, frequency in enumerate((1500.0, 1575.0, 1620.0))
    ]
    for row, confidence in zip(rows, (0.8, 0.9, 1.0), strict=True):
        row["confidence"] = confidence
    catalogue, _ = events.build_candidate_events(rows, {}, exclusion_ranges=[(1619.0, 1621.0)])
    assert [event["frequency_mhz"] for event in catalogue] == [1500.0, 1620.0, 1575.0]
    assert [event["n_interference_flags"] for event in catalogue] == [0, 2, 1]
    assert [event["rank"] for event in catalogue] == [0, 1, 2]
    assert [event["rank_triage"] for event in catalogue] == [2, 0, 1]


def test_build_candidate_events_rejects_invalid_exclusion_ranges() -> None:
    with pytest.raises(ValueError) as exc_info:
        events.build_candidate_events([], {}, exclusion_ranges=[(1.0, 1.0)])
    assert str(exc_info.value) == "frequency range (1.0, 1.0) must have start < end"


def test_interference_flags_are_sorted_with_all_three_kinds() -> None:
    catalogue = _event_records([(1575.0, 1575.0)] * 3, ["A", "B", "C"], ["1", "2", "3"])
    events._annotate_interference(catalogue, 0.2, 3, [(1575.0, 1575.001)])

    for event in catalogue:
        assert event["interference_flags"] == ["allocation", "exclusion", "recurrence"]
        assert [flag["kind"] for flag in event["flags"]] == event["interference_flags"]


def test_receiver_band_table() -> None:
    # Range unions and notch limits from Price et al. (2020), Table 1 and §§2.3, 6,
    # Lebofsky et al. (2019), Table 6 and Figs. 11–12, Enriquez et al. (2017), and
    # Ma et al. (2023), Methods. See the citations in docs/CANDIDATE_EVENTS.md.
    assert events.RECEIVER_BANDS == {
        "L": {"range_mhz": (1100, 1900), "notches_mhz": ((1200, 1340),)},
        "S": {"range_mhz": (1700, 2800), "notches_mhz": ((2300, 2360),)},
        "C": {"range_mhz": (3900, 8000), "notches_mhz": ()},
        "X": {"range_mhz": (7800, 12300), "notches_mhz": ()},
    }
    # A notch lies inside its range: the status rule tests the range first, and an event
    # cannot be both outside the range and inside a notch.
    for band in events.RECEIVER_BANDS.values():
        range_low, range_high = band["range_mhz"]
        for notch_low, notch_high in band["notches_mhz"]:
            assert range_low <= notch_low < notch_high <= range_high
    # Floats, like the allocation table beside them in the report's parameters.
    for band in events.RECEIVER_BANDS.values():
        for bounds in (band["range_mhz"], *band["notches_mhz"]):
            assert [type(bound) for bound in bounds] == [float, float]


@pytest.mark.parametrize(
    ("event", "label"),
    [({"band": " l "}, "L"), ({"band": "C"}, "C"), ({"band": None}, ""), ({}, "")],
)
def test_receiver_band_label(event: dict, label: str) -> None:
    assert events._receiver_band(event) == label


def test_receiver_status_with_more_than_one_notch(monkeypatch: pytest.MonkeyPatch) -> None:
    notches = ((1200.0, 1340.0), (1500.0, 1510.0))
    monkeypatch.setitem(
        events.RECEIVER_BANDS, "L", {"range_mhz": (1100.0, 1900.0), "notches_mhz": notches}
    )
    for low, high, notch in [(1210, 1220, notches[0]), (1500, 1510, notches[1])]:
        assert events._receiver_status("L", low, high) == (
            "notch",
            {"kind": "receiver_notch", "notch_mhz": notch},
        )
    # Between the notches, across one of them, and across both.
    for low, high in [(1400, 1450), (1490, 1505), (1150, 1600)]:
        assert events._receiver_status("L", low, high) == ("in_range", None)
    assert events._receiver_status("L", 1000, 1050) == (
        "outside",
        {"kind": "receiver_range", "range_mhz": (1100.0, 1900.0)},
    )
    assert events._receiver_status("K", 1210, 1220) == ("unknown", None)


@pytest.mark.parametrize(
    ("band", "low", "high", "status"),
    [
        ("L", 1450, 1500, "in_range"),
        ("L", 900, 1000, "outside"),
        ("L", 1900.001, 1900.01, "outside"),
        ("L", 1090, 1110, "in_range"),
        ("L", 1890, 1910, "in_range"),
        ("L", 1900, 1900.01, "in_range"),
        ("L", 1099.99, 1100, "in_range"),
        ("L", 1220, 1260, "notch"),
        ("L", 1200, 1200.01, "notch"),
        ("L", 1339.99, 1340, "notch"),
        ("L", 1199.99, 1200.01, "in_range"),
        ("L", 1339.99, 1340.01, "in_range"),
        # An extent that contains a whole notch is not inside it.
        ("L", 1150, 1400, "in_range"),
        ("S", 2250, 2400, "in_range"),
        ("S", 1750, 1760, "in_range"),
        ("S", 1680, 1690, "outside"),
        ("S", 2810, 2820, "outside"),
        ("S", 1690, 1710, "in_range"),
        ("S", 2790, 2810, "in_range"),
        ("S", 2300, 2360, "notch"),
        ("S", 2299, 2301, "in_range"),
        ("S", 2359, 2361, "in_range"),
        ("C", 3950, 3950, "in_range"),
        ("C", 3890, 3895, "outside"),
        ("C", 8010, 8020, "outside"),
        ("C", 3890, 3910, "in_range"),
        ("C", 7990, 8010, "in_range"),
        ("X", 7900, 7910, "in_range"),
        ("X", 7780, 7790, "outside"),
        ("X", 12310, 12320, "outside"),
        ("X", 7790, 7810, "in_range"),
        ("X", 12290, 12310, "in_range"),
        (" l ", 1220, 1220, "notch"),
        ("L", 1920, 1920, "outside"),
        ("K", 1220, 1220, "unknown"),
        ("", 1220, 1220, "unknown"),
        (None, 1220, 1220, "unknown"),
    ],
)
def test_receiver_band_status(band: str | None, low: float, high: float, status: str) -> None:
    catalogue = _event_records([(low, high)], ["A"], ["1"])
    (event,) = catalogue
    if band is not None:
        event["band"] = band
    events._annotate_interference(catalogue, 0.2, 3, [])
    assert event["receiver_band_status"] == status
    assert [kind for kind in event["interference_flags"] if kind.startswith("receiver_")] == {
        "outside": ["receiver_range"],
        "notch": ["receiver_notch"],
    }.get(status, [])


def test_receiver_flags_share_sorted_interference_evidence() -> None:
    catalogue = _event_records(
        [(1227, 1227)] * 3 + [(3800, 3800)], ["A", "B", "C", "D"], ["1", "2", "3", "4"]
    )
    notch, *_, outside = catalogue
    notch["band"] = " l "
    outside["band"] = "C"
    notch["members"].append(dict(notch["members"][0], snippet_index=4, start_channel=12))

    events._annotate_interference(catalogue, 0.2, 3, [(1226, 1228)])

    assert notch["interference_flags"] == [
        "allocation",
        "exclusion",
        "receiver_notch",
        "recurrence",
    ]
    assert [flag["kind"] for flag in notch["flags"]] == notch["interference_flags"]
    assert notch["n_interference_flags"] == 4
    assert notch["flags"][2] == {
        "kind": "receiver_notch",
        "band": "L",
        "notch_mhz": (1200, 1340),
        "event_ids": ["ev000"],
        "detections": [
            {
                "npy_path": "1.npy",
                "snippet_index": 0,
                "cadence_identity": "1",
                "start_channel": None,
            },
            {"npy_path": "1.npy", "snippet_index": 4, "cadence_identity": "1", "start_channel": 12},
        ],
    }
    assert outside["interference_flags"] == ["receiver_range"]
    assert outside["n_interference_flags"] == 1
    assert outside["flags"] == [
        {
            "kind": "receiver_range",
            "band": "C",
            "range_mhz": (3900, 8000),
            "event_ids": ["ev003"],
            "detections": [
                {
                    "npy_path": "4.npy",
                    "snippet_index": 3,
                    "cadence_identity": "4",
                    "start_channel": None,
                }
            ],
        }
    ]


def test_receiver_flags_rank_after_all_unflagged_events(tmp_path: Path) -> None:
    rows = [
        dict(_row(tmp_path / f"{i}.npy", 0, frequency), band="L", confidence=confidence)
        for i, (frequency, confidence) in enumerate(
            [(2000, 0.99), (1250, 0.98), (1450, 0.8), (1500, 0.7)]
        )
    ]
    catalogue, counts = events.build_candidate_events(rows, {})
    assert [event["rank_triage"] for event in catalogue] == [2, 3, 0, 1]
    assert [event["interference_flags"] for event in catalogue] == [
        [],
        [],
        ["receiver_range"],
        ["receiver_notch"],
    ]
    assert counts["events_with_unknown_band"] == 0
