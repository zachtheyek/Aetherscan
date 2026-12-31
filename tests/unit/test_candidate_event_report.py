"""Test the standalone event report on a small read-only SQLite catalogue."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
import os
import random
import re
import socket
import sqlite3
import stat
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from aetherscan import candidate_events
from aetherscan.candidate_events import write_candidate_event_report
from aetherscan.candidate_triage import frequency_excluded
from aetherscan.config import LEGACY_NORMALIZATION, get_config
from aetherscan.display_tag import display_tag

TAG = "inf_20261231_120000"
NAME = display_tag(TAG, socket.gethostname())


def _db(
    path: Path,
    rows: list[tuple],
    manifest: list[tuple],
    *,
    legacy: bool = False,
    nullable_confidence: bool = False,
    wal: bool = False,
) -> None:
    with closing(sqlite3.connect(path)) as conn, conn:
        if wal:
            assert conn.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        confidence = "REAL" if nullable_confidence else "REAL NOT NULL"
        conn.executescript(f"""
            CREATE TABLE inference_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL NOT NULL, npy_path TEXT NOT NULL, snippet_index INTEGER NOT NULL,
                prediction INTEGER NOT NULL, confidence {confidence}, latent_vector TEXT,
                target TEXT, session TEXT, cadence_id INTEGER, band TEXT, frequency_mhz REAL,
                timestamp_observed REAL, h5_path TEXT, tag TEXT, metadata TEXT,
                superseded INTEGER DEFAULT 0, screening_proba REAL, mc_mean REAL, mc_std REAL,
                catalog_cadence_id TEXT
            );
            CREATE TABLE inference_cadences (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL NOT NULL, tag TEXT, csv_path TEXT, cadence_key TEXT,
                npy_path TEXT NOT NULL, status TEXT NOT NULL, n_stamps INTEGER,
                n_candidates INTEGER, confidence_summary TEXT, duration_s REAL,
                config_fingerprint TEXT, superseded INTEGER DEFAULT 0
            );
        """)
        if not legacy:
            conn.execute("ALTER TABLE inference_cadences ADD cadence_identity TEXT")
            conn.executemany(
                "INSERT INTO inference_cadences "
                "(timestamp, tag, npy_path, status, cadence_identity, superseded) "
                "VALUES (0, ?, ?, ?, ?, ?)",
                manifest,
            )
        else:
            conn.executemany(
                "INSERT INTO inference_cadences (timestamp, tag, npy_path, status, superseded) "
                "VALUES (0, ?, ?, ?, ?)",
                [(tag, npy, status, superseded) for tag, npy, status, _, superseded in manifest],
            )
        conn.executemany(
            "INSERT INTO inference_results "
            "(timestamp, npy_path, snippet_index, frequency_mhz, tag, prediction, superseded, "
            "confidence, latent_vector, target, mc_std) VALUES (0, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )


def _frequency(start: int) -> float:
    return 1400.0 + (start + 4) * 0.001


def _sidecar(local: Path, name: str, starts: list[int]) -> str:
    (local / name).with_suffix(".json").write_text(
        json.dumps(
            {
                "geometry": {"fch1": 1400.0, "foff": 0.001, "nchans": 512},
                "h5_paths": [f"/telescope/{name}.h5"],
                "stamp_width": 8,
                "stamp_starts": starts,
                "stamp_frequencies_mhz": [_frequency(start) for start in starts],
                "stamp_statistics": [15.0] * len(starts),
                "merged_hit_frequencies_mhz": [_frequency(starts[0])],
                "overlap_search": True,
                "overlap_fraction": 0.5,
            }
        ),
        encoding="utf-8",
    )
    return f"/cluster/stamps/{name}.npy"


def _row(
    npy: str,
    index: int,
    start: int,
    *,
    latent: str = "[1.0]",
    tag: str = TAG,
    prediction: int = 1,
    superseded: int = 0,
) -> tuple:
    return (
        npy,
        index,
        _frequency(start),
        tag,
        prediction,
        superseded,
        0.9,
        latent,
        f"target {index}",
        0.1,
    )


def _cli(*args: str, output: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "utils/candidate_event_report.py", *args],
        env={**os.environ, "AETHERSCAN_OUTPUT_PATH": str(output)},
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.fixture
def event_figure_run(tmp_path: Path):
    starts = [0, 24, 48, 72]
    remote = _sidecar(tmp_path, "figures", starts)
    pixels = np.arange(1, 4 * 6 * 4 * 8 + 1, dtype=np.float32).reshape(4, 6, 4, 8)
    np.save(tmp_path / "figures.npy", pixels)
    rows = [_row(remote, index, start) for index, start in enumerate(starts)]
    manifest = [(TAG, remote, "inferred", "figures", 0)]
    db = tmp_path / "figures.db"
    _db(db, rows, manifest)
    _db(tmp_path / "reverse.db", rows[::-1], manifest)
    output = Path(get_config().output_path)
    (output / f"config_{NAME}.json").write_text(
        json.dumps(
            {
                "data": {"normalization": "cadence_minmax_log"},
                "inference": {"report_exclude_frequency_ranges": [[1400.002, 1400.006]]},
            }
        ),
        encoding="utf-8",
    )
    return db, output


def test_report_records_ranked_and_explicit_figures(tmp_path, event_figure_run, monkeypatch):
    from aetherscan import candidate_figures  # noqa: PLC0415

    db, _ = event_figure_run
    normalizations = []
    real_render = candidate_figures.render_event_figures

    def render(*args, normalization, **kwargs):
        normalizations.append(normalization)
        return real_render(*args, normalization=normalization, **kwargs)

    monkeypatch.setattr(candidate_figures, "render_event_figures", render)

    def report(name, database=db, **options):
        paths = write_candidate_event_report(
            TAG,
            db_path=database,
            out_dir=tmp_path / name,
            stamp_dir=tmp_path,
            min_targets=5,
            **options,
        )
        assert paths is not None
        return paths

    paths = report("ranked", figures=2)
    events = json.loads(paths[1].read_text(encoding="utf-8"))["events"]
    assert [event["rank_triage"] for event in events] == [1, 2, 3, 0]
    expected = [f"events/candidate_event_{event['event_id']}_{NAME}.png" for event in events[:2]]
    assert [event["figure"] for event in events] == [*expected, None, None]
    with paths[0].open(newline="", encoding="utf-8") as file:
        assert [row["figure"] for row in csv.DictReader(file)] == [*expected, "", ""]
    assert {
        str(p.relative_to(paths[0].parent)) for p in paths[0].parent.glob("events/*.png")
    } == set(expected)
    stale = paths[0].parent / "events" / "candidate_event_old.png"
    stale.touch()
    previous = [path.read_bytes() for path in paths]
    for name, database in (("ranked", db), ("shuffled", tmp_path / "reverse.db")):
        assert [path.read_bytes() for path in report(name, database, figures=2)] == previous
    assert stale.is_file()
    explicit = report("explicit", event_ids=[events[-1]["event_id"]])
    explicit_events = json.loads(explicit[1].read_text(encoding="utf-8"))["events"]
    assert [event["event_id"] for event in explicit_events if event["figure"]] == [
        events[-1]["event_id"]
    ]
    assert (explicit[0].parent / explicit_events[-1]["figure"]).is_file()
    assert [p.read_bytes() for p in report("zero", figures=0)] == [
        p.read_bytes() for p in report("default")
    ]
    assert not (tmp_path / "zero" / "events").exists()
    assert not (tmp_path / "default" / "events").exists()
    assert normalizations == ["cadence_minmax_log"] * 4
    with pytest.raises(ValueError, match="unknown-id"):
        report("invalid", figures=2, event_ids=["unknown-id"])
    assert not (tmp_path / "invalid").exists()
    assert normalizations == ["cadence_minmax_log"] * 4


@pytest.mark.parametrize(
    ("snapshot_contents", "expected", "warning"),
    [
        ('{"data": {}}', LEGACY_NORMALIZATION, None),
        ('{"data": {"normalization": "cadence_minmax_log"}}', "cadence_minmax_log", None),
        (None, "observation_robust_log", "configuration snapshot not found"),
        ("{", "observation_robust_log", "configuration snapshot unreadable"),
    ],
    ids=["legacy", "configured", "missing-snapshot", "unreadable-snapshot"],
)
def test_report_display_normalization(
    tmp_path, event_figure_run, monkeypatch, caplog, snapshot_contents, expected, warning
):
    from aetherscan import candidate_figures  # noqa: PLC0415

    db, output = event_figure_run
    monkeypatch.setattr(get_config().data, "normalization", "observation_robust_log")
    snapshot = output / f"config_{NAME}.json"
    if snapshot_contents is None:
        snapshot.unlink()
    else:
        snapshot.write_text(snapshot_contents, encoding="utf-8")
    cloud = output / f"inference_reference_cloud_{NAME}.npz"
    np.savez(cloud, latent_mean=np.array([[0.0], [0.1], [0.2]]))
    calls = []

    def render(events, tag, directory, *, normalization, stamp_dir):
        calls.append(normalization)
        return [(event["event_id"], None) for event in events]

    monkeypatch.setattr(candidate_figures, "render_event_figures", render)
    write_candidate_event_report(
        TAG, db_path=db, out_dir=tmp_path / "report", stamp_dir=tmp_path, figures=1
    )
    assert calls == [expected]
    warnings = [record.message for record in caplog.records if record.levelno >= logging.WARNING]
    if warning is None:
        assert warnings == []
    else:
        (message,) = warnings
        assert warning in message
        assert (
            "Using the current configuration's display normalization (observation_robust_log)."
            in message
        )


def test_report_uses_supplied_run_config_instead_of_snapshot(
    tmp_path, event_figure_run, monkeypatch
):
    from aetherscan import candidate_figures  # noqa: PLC0415

    db, output = event_figure_run
    snapshot = output / f"config_{NAME}.json"
    real_read = candidate_events._read_json
    calls = []

    def read(path):
        assert path != snapshot
        return real_read(path)

    def training(rows, model_path, config_path):
        calls.append((model_path, config_path))
        return {}

    def render(events, tag, directory, *, normalization, stamp_dir):
        calls.append(normalization)
        return [(event["event_id"], None) for event in events]

    monkeypatch.setattr(candidate_events, "_read_json", read)
    monkeypatch.setattr(candidate_events, "training_ood_scores", training)
    monkeypatch.setattr(candidate_figures, "render_event_figures", render)
    ranges = [[1400.026, 1400.03]]
    run_config = {
        "inference": {"report_exclude_frequency_ranges": ranges, "config_path": "train.json"},
        "paths": {"model_path": "/run/models"},
        "data": {"normalization": "observation_minmax_log"},
    }
    paths = write_candidate_event_report(
        TAG,
        db_path=db,
        out_dir=tmp_path / "report",
        stamp_dir=tmp_path,
        figures=1,
        run_config=run_config,
    )
    assert paths is not None
    parameters = json.loads(paths[1].read_text(encoding="utf-8"))["parameters"]
    assert parameters["exclusion_ranges"] == ranges
    assert parameters["exclusion_ranges_source"] == "run_config"
    assert calls == [("/run/models", "train.json"), "observation_minmax_log"]


def test_shared_event_ids_get_no_figures(tmp_path, caplog):
    paths = [tmp_path / folder / "same.npy" for folder in ("a", "b")]
    unique = tmp_path / "unique.npy"
    for pixels in [*paths, unique]:
        pixels.parent.mkdir(exist_ok=True)
        np.save(pixels, np.ones((1, 6, 4, 8), dtype=np.float32))
    db = tmp_path / "duplicates.db"
    _db(
        db,
        [
            _row(str(path), 0, start)
            for path, start in zip([paths[0], unique, paths[1]], [0, 24, 48], strict=True)
        ],
        [],
    )
    out = tmp_path / "ranked"
    report = write_candidate_event_report(TAG, db_path=db, out_dir=out, figures=2)
    assert report is not None
    first, second, third = json.loads(report[1].read_text(encoding="utf-8"))["events"]
    shared = first["event_id"]
    assert shared == third["event_id"] and shared != second["event_id"]
    assert first["figure"] is None and third["figure"] is None
    assert list((out / "events").iterdir()) == [out / second["figure"]]
    with report[0].open(newline="", encoding="utf-8") as file:
        assert [row["figure"] for row in csv.DictReader(file)] == ["", second["figure"], ""]
    warning = f"Candidate events: skipping figures for 1 shared event identifier(s): {shared}"
    assert [
        (r.levelno, r.message) for r in caplog.records if "shared event identifier" in r.message
    ] == [(logging.WARNING, warning)]
    caplog.clear()
    explicit = tmp_path / "explicit"
    write_candidate_event_report(TAG, db_path=db, out_dir=explicit, event_ids=[shared])
    assert not (explicit / "events").exists()
    assert [
        (r.levelno, r.message) for r in caplog.records if "shared event identifier" in r.message
    ] == [(logging.WARNING, warning)]


def test_report_does_not_warn_about_unselected_shared_event_ids(tmp_path, caplog):
    unique = tmp_path / "unique.npy"
    np.save(unique, np.ones((1, 6, 4, 8), dtype=np.float32))
    db = tmp_path / "duplicates.db"
    _db(
        db,
        [
            _row(str(unique), 0, 0),
            _row(str(tmp_path / "a" / "shared.npy"), 0, 24),
            _row(str(tmp_path / "b" / "shared.npy"), 0, 48),
        ],
        [],
    )
    cloud = tmp_path / "cloud.npz"
    np.savez(cloud, latent_mean=np.array([[0.0], [0.1], [0.2]]))
    out = tmp_path / "report"
    paths = write_candidate_event_report(
        TAG,
        db_path=db,
        out_dir=out,
        reference_cloud=cloud,
        figures=1,
        run_config={},
    )
    assert paths is not None
    first, second, third = json.loads(paths[1].read_text(encoding="utf-8"))["events"]
    assert second["event_id"] == third["event_id"] != first["event_id"]
    assert (out / first["figure"]).is_file()
    assert second["figure"] is None and third["figure"] is None
    assert not [record.message for record in caplog.records if record.levelno >= logging.WARNING]


def test_shared_event_id_warning_lists_first_five_in_order(caplog):
    identifiers = [f"ev{i}" for i in range(7, 0, -1)]
    events = [{"event_id": event_id, "rank": rank} for rank, event_id in enumerate(identifiers * 2)]
    assert candidate_events._events_for_figures(events, 0, identifiers[:-1]) == []
    assert [(record.levelno, record.message) for record in caplog.records] == [
        (
            logging.WARNING,
            "Candidate events: skipping figures for 6 shared event identifier(s): "
            "ev2, ev3, ev4, ev5, ev6 (and 1 more)",
        )
    ]


def test_report_publishes_with_one_failed_figure(tmp_path, event_figure_run, caplog):
    db, _ = event_figure_run
    pixels = tmp_path / "figures.npy"
    stamps = np.load(pixels)
    np.save(pixels, stamps[:2])
    out = tmp_path / "report"
    caplog.set_level(logging.INFO, logger=candidate_events.__name__)
    paths = write_candidate_event_report(
        TAG,
        db_path=db,
        out_dir=out,
        stamp_dir=tmp_path,
        min_targets=5,
        figures=2,
    )
    assert paths is not None
    assert all(path.is_file() for path in paths)
    events = json.loads(paths[1].read_text(encoding="utf-8"))["events"]
    assert [event["representative_snippet_index"] for event in events[:2]] == [1, 2]
    figure = events[0]["figure"]
    assert figure and list((out / "events").iterdir()) == [out / figure]
    assert [event["figure"] for event in events] == [figure, None, None, None]
    with paths[0].open(newline="", encoding="utf-8") as file:
        assert [row["figure"] for row in csv.DictReader(file)] == [figure, "", "", ""]
    assert [
        (record.levelno, record.message)
        for record in caplog.records
        if record.message.startswith("Candidate event list saved to ")
    ] == [
        (logging.INFO, f"Candidate event list saved to {out}: 4 event(s), 1 flagged, 1 figure(s)")
    ]


def test_cli_writes_ranked_and_repeatable_event_figures(tmp_path, event_figure_run):
    db, output = event_figure_run
    first_args = (
        "--save-tag",
        TAG,
        "--db-path",
        str(db),
        "--stamp-dir",
        str(tmp_path),
        "--min-targets",
        "5",
    )
    out = tmp_path / "figures"
    expected_paths = [
        str(out / f"candidate_events_{NAME}.csv"),
        str(out / f"candidate_events_{NAME}.json"),
        str(out / f"candidate_event_stamps_{NAME}.csv"),
    ]
    result = _cli(*first_args, "--out-dir", str(out), "--figures", "1", output=output)
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == expected_paths
    events = json.loads((out / f"candidate_events_{NAME}.json").read_text(encoding="utf-8"))[
        "events"
    ]
    assert [event["rank"] for event in events if event["figure"]] == [0]
    selected = [event["event_id"] for event in events[-2:]]
    result = _cli(
        *first_args,
        "--out-dir",
        str(out),
        "--event-id",
        selected[0],
        "--event-id",
        selected[1],
        output=output,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == expected_paths
    events = json.loads((out / f"candidate_events_{NAME}.json").read_text(encoding="utf-8"))[
        "events"
    ]
    assert [event["event_id"] for event in events if event["figure"]] == selected


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (("--figures", "-1"), "--figures must be non-negative"),
        (("--figures", "banana"), "invalid int value: 'banana'"),
        (("--event-id", "ev_unknown"), "Unknown event identifier 'ev_unknown'"),
    ],
)
def test_cli_rejects_invalid_figure_options(tmp_path, event_figure_run, args, message):
    db, output = event_figure_run
    destination = tmp_path / "invalid"
    result = _cli(
        "--save-tag",
        TAG,
        "--db-path",
        str(db),
        "--out-dir",
        str(destination),
        "--stamp-dir",
        str(tmp_path),
        *args,
        output=output,
    )
    assert result.returncode == 2 and message in result.stderr
    assert not result.stdout and not destination.exists()


def test_report_is_byte_identical_after_shuffling(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    a = _sidecar(tmp_path, "a", [0, 4, 24])
    b = _sidecar(tmp_path, "b", [0])
    c = _sidecar(tmp_path, "c", [0])
    missing = "/cluster/stamps/missing.npy"
    rows = [
        _row(a, 0, 0, latent="[8.0]"),
        _row(a, 1, 4),
        _row(a, 2, 24),
        _row(b, 0, 0),
        _row(c, 0, 0),
        _row(missing, 1, 4),
        _row(missing, 0, 4),
        _row(a, 0, 0, tag="other"),
        _row(a, 1, 4, superseded=1),
        _row(a, 2, 24, prediction=0),
    ]
    manifest = [
        (TAG, a, "inferred", "x", 0),
        (TAG, a, "preprocessed", "x", 0),
        (TAG, b, "inferred", "y", 0),
        (TAG, c, "inferred", "z", 0),
        (TAG, b, "inferred", "stale", 1),
        ("other", a, "inferred", "other", 0),
    ]
    reference = tmp_path / "reference.npz"
    np.savez(reference, latent_mean=np.array([[0.0], [0.1], [0.2]]))
    db1, db2 = tmp_path / "1.db", tmp_path / "2.db"
    _db(db1, rows, manifest)
    shuffle = random.Random(489)
    shuffle.shuffle(rows)
    shuffle.shuffle(manifest)
    _db(db2, rows, manifest)
    for database in (db1, db2):
        with closing(sqlite3.connect(database)) as conn, conn:
            conn.execute(
                "UPDATE inference_results SET band = CASE "
                "WHEN npy_path = ? AND snippet_index = 2 THEN 'C' ELSE 'L' END "
                "WHERE npy_path != ?",
                (a, missing),
            )
    caplog.set_level("INFO", logger=candidate_events.__name__)
    first, second, shuffled = (
        write_candidate_event_report(
            TAG, db_path=db, out_dir=tmp_path / name, stamp_dir=tmp_path, reference_cloud=reference
        )
        for db, name in [(db1, "first"), (db1, "second"), (db2, "shuffled")]
    )
    assert first is not None and second is not None and shuffled is not None
    expected = [path.read_bytes() for path in first]
    for paths in (second, shuffled):
        assert [path.read_bytes() for path in paths] == expected
    event_csv, event_json, stamp_csv = first
    assert event_csv.name == f"candidate_events_{NAME}.csv"
    assert event_json.name == f"candidate_events_{NAME}.json"
    assert stamp_csv.name == f"candidate_event_stamps_{NAME}.csv"
    report = json.loads(event_json.read_text(encoding="utf-8"))
    assert report["schema_version"] == 1
    assert report["tag"] == TAG
    with event_csv.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        fields = reader.fieldnames
        assert fields is not None
        assert fields[fields.index("excluded_by_report_filter") + 1] == "receiver_band_status"
        event_rows = list(reader)
    assert report["counts"] == {
        "geometry_cadences": 3,
        "header_cadences": 0,
        "stamps": 7,
        "events": 6,
        "events_without_frequency": 0,
        "events_with_unknown_band": 2,
        "sidecar_unusable": 2,
        "frequency_mismatch": 0,
        "geometry_mismatch": 0,
        "cadences_without_hit_list": 0,
    }
    assert report["parameters"]["receiver_bands"] == {
        "L": {"range_mhz": [1100.0, 1900.0], "notches_mhz": [[1200.0, 1340.0]]},
        "S": {"range_mhz": [1700.0, 2800.0], "notches_mhz": [[2300.0, 2360.0]]},
        "C": {"range_mhz": [3900.0, 8000.0], "notches_mhz": []},
        "X": {"range_mhz": [7800.0, 12300.0], "notches_mhz": []},
    }
    assert report["parameters"]["receiver_bands_source"] == candidate_events.RECEIVER_BANDS_SOURCE
    # Written as floats, like the allocation table in the same object.
    assert re.search(r'"range_mhz": \[\s*1100\.0,\s*1900\.0\s*\]', event_json.read_text("utf-8"))
    message = "Candidate events: receiver band status: 3 in_range, 1 outside, 0 notch, 2 unknown"
    assert [text for text in caplog.messages if "receiver band status" in text] == [message] * 3
    assert report["parameters"]["inputs"]["survey_ood_scores"]
    catalogue = report["events"]
    geometry_ids = [event["event_id"] for event in catalogue if event["first_channel"] is not None]
    assert len(set(geometry_ids)) == len(geometry_ids) == 4
    group_ids = {group["group_id"] for group in report["recurrence_groups"]}
    assert {event["recurrence_group"] for event in catalogue} - {None} == group_ids
    assert [event["rank_triage"] for event in catalogue] == list(range(6))
    assert [event["cadence_identity"] for event in catalogue] == [
        "x",
        "y",
        "z",
        "missing.npy",
        "missing.npy",
        "x",
    ]
    assert [event["representative_snippet_index"] for event in catalogue] == [0, 0, 0, 0, 1, 2]
    statuses = ["in_range", "in_range", "in_range", "unknown", "unknown", "outside"]
    assert [event["receiver_band_status"] for event in catalogue] == statuses
    assert [row["receiver_band_status"] for row in event_rows] == statuses
    assert "receiver_range" in catalogue[-1]["interference_flags"]
    assert [row["event_id"] for row in event_rows] == [event["event_id"] for event in catalogue]
    assert set(event_rows[0]) == catalogue[0].keys() - {"members", "flags"}
    assert event_rows[0]["track_drift_hz_s"] == event_rows[0]["figure"] == ""
    assert catalogue[0]["track_drift_hz_s"] is None
    with stamp_csv.open(newline="", encoding="utf-8") as file:
        stamp_rows = list(csv.DictReader(file))
    assert len(stamp_rows) == 7
    assert [(row["snippet_index"], row["is_representative"]) for row in stamp_rows[:2]] == [
        ("0", "True"),
        ("1", "False"),
    ]
    assert [row["rank"] for row in stamp_rows[:2]] == ["0", "0"]
    assert [row["event_id"] for row in stamp_rows[:2]] == [catalogue[0]["event_id"]] * 2


@pytest.mark.parametrize("figure_options", [(), ("--figures", "0")], ids=["default", "zero"])
def test_cli_reads_legacy_database_without_changes(
    tmp_path: Path, figure_options: tuple[str, ...]
) -> None:
    db_path = tmp_path / "catalog ?#.db"
    remote = _sidecar(tmp_path, "cadence", [12, 16])
    _db(
        db_path,
        [_row(remote, 0, 12), _row(remote, 1, 16)],
        [(TAG, remote, "inferred", None, 0)],
        legacy=True,
    )
    original = db_path.read_bytes()
    result = _cli(
        "--save-tag",
        TAG,
        "--db-path",
        str(db_path),
        "--stamp-dir",
        str(tmp_path),
        *figure_options,
        output=tmp_path,
    )
    assert result.returncode == 0, result.stderr
    assert db_path.read_bytes() == original
    folder = tmp_path / "plots" / "inference" / NAME
    assert result.stdout.splitlines() == [
        str(folder / f"candidate_events_{NAME}.csv"),
        str(folder / f"candidate_events_{NAME}.json"),
        str(folder / f"candidate_event_stamps_{NAME}.csv"),
    ]
    report = json.loads((folder / f"candidate_events_{NAME}.json").read_text(encoding="utf-8"))
    (event,) = report["events"]
    assert event["identity_source"] == "sidecar"
    assert event["n_stamps"] == 2
    assert event["npy_path"] == remote


def test_cli_succeeds_when_tag_has_no_candidates(tmp_path: Path) -> None:
    db_path = tmp_path / "db" / "aetherscan.db"
    db_path.parent.mkdir()
    _db(db_path, [_row("/cluster/stamps/a.npy", 0, 0, tag="other")], [])
    result = _cli("--save-tag", TAG, output=tmp_path)
    assert result.returncode == 0, result.stderr
    assert "No live candidates" in result.stdout
    assert not (tmp_path / "plots").exists()


def test_report_rejects_event_id_when_tag_has_no_candidates(tmp_path: Path) -> None:
    db = tmp_path / "catalog.db"
    _db(db, [_row("/cluster/stamps/a.npy", 0, 0, tag="other")], [])
    out = tmp_path / "report"
    with pytest.raises(ValueError, match="Unknown event identifier 'ev_unknown'"):
        write_candidate_event_report(TAG, db_path=db, out_dir=out, event_ids=["ev_unknown"])
    assert not out.exists()


def test_report_connection_is_read_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "report.db"
    _db(path, [], [])
    real_connect = sqlite3.connect

    def connect(database: str, *, uri: bool) -> sqlite3.Connection:
        conn = real_connect(database, uri=uri)
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            conn.execute("CREATE TABLE unexpected_write (id INTEGER)")
        return conn

    monkeypatch.setattr(candidate_events.sqlite3, "connect", connect)
    assert write_candidate_event_report(TAG, db_path=path) is None


def test_august_sidecar_and_frequency_guard(tmp_path: Path) -> None:
    npy = "/cluster/stamps/august.npy"
    header = {"fch1": 1400.0, "foff": 0.001, "nchans": 512, "tsamp": 18.25, "tstart": 61270.0}
    sidecar = {
        "bandpass_envelopes": {},
        "csv_path": "/catalog.csv",
        "downsample_factor_applied": 8,
        "ed_config_fingerprint": "ed",
        "ed_stat_hist": {},
        "h5_file_stats": [],
        "h5_paths": ["/telescope/august.h5"],
        "header": header,
        "hit_spectrum_hist": {},
        "key": ["target", "session", "band"],
        "merged_hit_frequencies_mhz": [_frequency(16)],
        "n_merged_hits": 1,
        "n_raw_hits": 1,
        "overlap_fraction": 0.5,
        "overlap_search": True,
        "stamp_frequencies_mhz": [_frequency(start) for start in (12, 16, 20)],
        "stamp_pvalues": [0.001] * 3,
        "stamp_starts": [12, 16, 20],
        "stamp_statistics": [15.0] * 3,
        "stamp_width": 8,
        "stored_width": 1,
    }
    sidecar_path = tmp_path / "august.json"
    sidecar_path.write_text(json.dumps(sidecar), encoding="utf-8")
    db = tmp_path / "august.db"
    rows = [_row(npy, i, start) for i, start in enumerate((12, 16, 20))]
    _db(db, rows, [])
    paths = write_candidate_event_report(TAG, db_path=db, stamp_dir=tmp_path)
    assert paths is not None
    report = json.loads(paths[1].read_text(encoding="utf-8"))
    (event,) = report["events"]
    assert (event["n_stamps"], event["frequency_mhz"]) == (3, _frequency(16))
    assert report["counts"]["header_cadences"] == 1
    assert report["counts"]["geometry_cadences"] == 0

    # An incomplete geometry mapping still uses the header.
    sidecar["geometry"] = {"foff": 99}
    sidecar_path.write_text(json.dumps(sidecar), encoding="utf-8")
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute(
            "UPDATE inference_results SET frequency_mhz = frequency_mhz + 1 WHERE snippet_index = 0"
        )
    write_candidate_event_report(TAG, db_path=db, stamp_dir=tmp_path)
    report = json.loads(paths[1].read_text(encoding="utf-8"))
    assert report["counts"]["header_cadences"] == 1
    assert report["counts"]["frequency_mismatch"] == 1
    assert sorted(event["n_stamps"] for event in report["events"]) == [1, 2]


@pytest.mark.parametrize("readonly", [False, True])
def test_clean_wal_database(tmp_path: Path, readonly: bool) -> None:
    if readonly and os.geteuid() == 0:
        pytest.skip("directory permissions do not constrain root")
    parent = tmp_path / "evidence"
    parent.mkdir()
    db = parent / "aetherscan.db"
    _db(db, [_row("/cluster/stamps/a.npy", 0, 12)], [], wal=True)
    assert not db.with_name("aetherscan.db-wal").exists()
    before = db.read_bytes()
    if readonly:
        parent.chmod(0o555)
    try:
        result = _cli("--save-tag", TAG, "--db-path", str(db), output=tmp_path)
        assert result.returncode == 0, result.stderr
        warning = (
            f"WARNING Candidate events: reading {db} as it is on disk with immutable SQLite. "
            "A run must not write this database at the same time."
        )
        assert result.stderr.count(warning) == int(readonly)
        assert db.read_bytes() == before
        assert (tmp_path / "plots" / "inference" / NAME / f"candidate_events_{NAME}.json").is_file()
    finally:
        parent.chmod(0o755)


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("confidence", None),
        ("confidence", math.inf),
        ("mc_std", -math.inf),
        ("timestamp_observed", math.inf),
        ("frequency_mhz", math.inf),
    ],
)
def test_invalid_numeric_value_names_row_and_leaves_outputs_empty(
    tmp_path: Path,
    column: str,
    value: float | None,
) -> None:
    db_path = tmp_path / "bad.db"
    npy = "/cluster/stamps/invalid.npy"
    _db(db_path, [_row(npy, 42, 12)], [], nullable_confidence=True)
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute(f"UPDATE inference_results SET {column} = ?", (value,))
    out = tmp_path / "out"
    result = _cli(
        "--save-tag", TAG, "--db-path", str(db_path), "--out-dir", str(out), output=tmp_path
    )
    assert result.returncode == 2
    assert result.stderr.splitlines()[-1] == (
        f"candidate_event_report.py: error: Invalid {column}={value!r} "
        f"for tag {TAG!r}, npy_path {npy!r}, snippet_index 42"
    )
    assert not out.exists()


def test_failed_third_file_preserves_existing_reports(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "reports.db"
    _db(db_path, [_row("/cluster/stamps/a.npy", 0, 12)], [])
    out = tmp_path / "out"
    paths = write_candidate_event_report(TAG, db_path=db_path, out_dir=out)
    assert paths is not None
    for output in paths:
        output.write_text(f"original {output.name}", encoding="utf-8")
    write_csv = candidate_events._write_csv

    def fail_stamp_csv(path: Path, fields: list[str], rows: Any) -> None:
        write_csv(path, fields, rows)
        if path.name.startswith("candidate_event_stamps_"):
            raise OSError("test write failure")

    monkeypatch.setattr(candidate_events, "_write_csv", fail_stamp_csv)
    with pytest.raises(OSError, match="test write failure"):
        write_candidate_event_report(TAG, db_path=db_path, out_dir=out)
    assert set(out.iterdir()) == set(paths)
    assert all(path.read_text(encoding="utf-8") == f"original {path.name}" for path in paths)


def test_json_rejects_unexpected_nan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path = tmp_path / "reports.db"
    _db(db_path, [_row("/cluster/stamps/a.npy", 0, 12)], [])
    build = candidate_events.build_candidate_events

    def inject_nan(*args: Any, **kwargs: Any) -> tuple[list[dict], dict[str, int]]:
        events, counts = build(*args, **kwargs)
        events[0]["track_frequency_mhz"] = math.nan
        return events, counts

    monkeypatch.setattr(candidate_events, "build_candidate_events", inject_nan)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="Out of range float values are not JSON compliant"):
        write_candidate_event_report(TAG, db_path=db_path, out_dir=out)
    assert list(out.iterdir()) == []


def test_stamp_dir_refuses_duplicate_basename(tmp_path: Path) -> None:
    db_path = tmp_path / "duplicate.db"
    paths = ["/cluster/one/a.npy", "/cluster/two/a.npy"]
    _db(db_path, [_row(path, 0, 12) for path in paths], [])
    result = _cli(
        "--save-tag", TAG, "--db-path", str(db_path), "--stamp-dir", str(tmp_path), output=tmp_path
    )
    assert result.returncode == 2
    assert result.stderr.splitlines()[-1] == (
        "candidate_event_report.py: error: --stamp-dir cannot distinguish "
        "'/cluster/one/a.npy' and '/cluster/two/a.npy'"
    )
    assert not (tmp_path / "plots").exists()


def test_report_file_modes_follow_umask(tmp_path: Path) -> None:
    db_path = tmp_path / "reports.db"
    _db(db_path, [_row("/cluster/stamps/a.npy", 0, 12)], [])
    previous = os.umask(0o027)
    try:
        plain = tmp_path / "plain"
        plain.write_text("test", encoding="utf-8")
        paths = write_candidate_event_report(TAG, db_path=db_path, out_dir=tmp_path / "out")
    finally:
        os.umask(previous)
    assert paths is not None
    assert [stat.S_IMODE(path.stat().st_mode) for path in paths] == [
        plain.stat().st_mode & 0o777
    ] * 3
    assert stat.S_IMODE(plain.stat().st_mode) == 0o640


def test_remote_display_tag_controls_all_lookups(tmp_path: Path) -> None:
    db_path = tmp_path / "remote.db"
    _db(db_path, [_row("/cluster/stamps/a.npy", 0, 12)], [])
    name = "inf_remote_20261231_120000"
    cloud = tmp_path / f"inference_reference_cloud_{name}.npz"
    snapshot = tmp_path / f"config_{name}.json"
    args = ("--save-tag", TAG, "--db-path", str(db_path), "--display-tag", name)
    missing = _cli(*args, output=tmp_path)
    assert missing.returncode == 0, missing.stderr
    assert [line for line in missing.stderr.splitlines() if line.startswith("WARNING ")] == [
        f"WARNING Candidate events: reference cloud not found at {cloud}. "
        "Survey OOD columns are empty.",
        f"WARNING Candidate events: configuration snapshot not found at {snapshot}. "
        "Training OOD columns are empty.",
    ]
    np.savez(cloud, latent_mean=np.array([[0.0], [0.1], [0.2]]))
    snapshot.write_text("{}", encoding="utf-8")
    present = _cli(*args, output=tmp_path)
    assert present.returncode == 0, present.stderr
    assert "WARNING " not in present.stderr
    destination = tmp_path / "plots" / "inference" / name
    assert {path.name for path in destination.iterdir()} == {
        f"candidate_events_{name}.csv",
        f"candidate_events_{name}.json",
        f"candidate_event_stamps_{name}.csv",
    }
    report = json.loads((destination / f"candidate_events_{name}.json").read_text(encoding="utf-8"))
    assert report["events"][0]["survey_ood_distance"] > 0


def test_golden_csv_and_json_key_order(tmp_path: Path) -> None:
    db_path = tmp_path / "golden.db"
    npy = "/cluster/stamps/a.npy"
    _db(db_path, [_row(npy, 0, 0)], [])
    paths = write_candidate_event_report(TAG, db_path=db_path, out_dir=tmp_path / "out")
    assert paths is not None
    stamp_csv = paths[2].read_text(encoding="utf-8")
    digest = hashlib.sha256(b'["a.npy", "stamp", "a.npy", 0]').hexdigest()[:16]
    assert stamp_csv.splitlines()[1] == (
        f"ev{digest},0,True,{npy},0,,1400.004,0.9,,,0.1,,,,,,,False"
    )

    def assert_sorted(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        assert [key for key, _ in pairs] == sorted(key for key, _ in pairs)
        return dict(pairs)

    report = json.loads(paths[1].read_text(encoding="utf-8"), object_pairs_hook=assert_sorted)
    assert report["events"][0]["confidence"] == 0.9
    assert ",0.9," in paths[0].read_text(encoding="utf-8").splitlines()[1]


def test_center_copy_markers_agree_with_anchors_at_duplicate_starts(tmp_path: Path) -> None:
    hits = [8192, 10240, 12288]
    starts = [4096, 6144, 6144, 8192, 8192, 8192, 10240, 10240, 12288]
    expected_hits = [hits[i] for i in (0, 0, 1, 0, 1, 2, 1, 2, 2)]
    npy = "/cluster/stamps/wide.npy"
    frequencies = [1400.0 - 0.001 * (start + 2048) for start in starts]
    (tmp_path / "wide.json").write_text(
        json.dumps(
            {
                "geometry": {"fch1": 1400, "foff": -0.001, "nchans": 20000},
                "stamp_width": 4096,
                "stamp_starts": starts,
                "stamp_frequencies_mhz": frequencies,
                "stamp_statistics": [15] * len(starts),
                "merged_hit_frequencies_mhz": [1400.0 - 0.001 * hit for hit in hits],
                "overlap_search": True,
                "overlap_fraction": 0.5,
            }
        ),
        encoding="utf-8",
    )
    rows = []
    for index, (start, frequency) in enumerate(zip(starts, frequencies, strict=True)):
        row = list(_row(npy, index, start))
        row[2] = frequency
        if index in {3, 4}:
            row[6] = 0.99
        rows.append(tuple(row))
    db = tmp_path / "wide.db"
    _db(db, rows, [])
    paths = write_candidate_event_report(TAG, db_path=db, stamp_dir=tmp_path)
    assert paths is not None
    (event,) = json.loads(paths[1].read_text(encoding="utf-8"))["events"]
    assert (event["n_stamps"], event["n_center_stamps"]) == (9, 3)
    assert event["representative_snippet_index"] == 4

    with paths[2].open(encoding="utf-8", newline="") as file:
        stamps = list(csv.DictReader(file))
    assert [i for i, stamp in enumerate(stamps) if stamp["is_center_stamp"] == "True"] == [1, 4, 7]
    for index, hit in enumerate(expected_hits):
        (single,), _ = candidate_events.build_candidate_events(
            [
                {
                    "npy_path": npy,
                    "snippet_index": index,
                    "confidence": 0.9,
                    "frequency_mhz": frequencies[index],
                }
            ],
            {},
            stamp_dir=tmp_path,
        )
        assert single["frequency_mhz"] == 1400.0 - 0.001 * hit
        assert (single["anchor_source"] == "center_stamp") == (
            stamps[index]["is_center_stamp"] == "True"
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("stamp_statistics", math.nan),
        ("stamp_statistics", math.inf),
        ("stamp_statistics", "15"),
        ("stamp_frequencies_mhz", math.inf),
        ("stamp_starts", "16"),
    ],
)
def test_invalid_sidecar_value_isolates_only_its_stamp(
    tmp_path: Path,
    field: str,
    value: float | str,
) -> None:
    starts = [12, 16, 20]
    npy = _sidecar(tmp_path, "bad", starts)
    path = tmp_path / "bad.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data[field][1] = value
    path.write_text(json.dumps(data), encoding="utf-8")
    db = tmp_path / "report.db"
    _db(db, [_row(npy, i, start) for i, start in enumerate(starts)], [])
    paths = write_candidate_event_report(TAG, db_path=db, stamp_dir=tmp_path)
    assert paths is not None
    report = json.loads(paths[1].read_text(encoding="utf-8"))
    assert report["counts"]["sidecar_unusable"] == 1
    assert report["counts"]["geometry_mismatch"] == 0
    assert report["counts"]["frequency_mismatch"] == 0
    by_members = {tuple(event["member_snippet_indices"]): event for event in report["events"]}
    assert set(by_members) == {(1,), (0, 2)}
    singleton = by_members[(1,)]
    assert singleton["anchor_source"] == "database"
    assert singleton["members"][0]["k2"] is None


@pytest.mark.parametrize(
    "extra_fields",
    [{}, {"merged_hit_frequencies_mhz": None}, {"merged_hit_frequencies_mhz": {"hit": 1400.02}}],
    ids=["absent", "null", "mapping"],
)
def test_sidecar_without_hit_list_groups_without_attribution(
    tmp_path: Path, extra_fields: dict[str, Any]
) -> None:
    starts = [12, 16, 20]
    npy = _sidecar(tmp_path, "old", starts)
    path = tmp_path / "old.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    del data["merged_hit_frequencies_mhz"]
    data.update(extra_fields)
    path.write_text(json.dumps(data), encoding="utf-8")
    db = tmp_path / "report.db"
    _db(db, [_row(npy, i, start) for i, start in enumerate(starts)], [])
    paths = write_candidate_event_report(TAG, db_path=db, stamp_dir=tmp_path)
    assert paths is not None
    report = json.loads(paths[1].read_text(encoding="utf-8"))
    assert report["counts"]["sidecar_unusable"] == 0
    assert report["counts"]["cadences_without_hit_list"] == 1
    (event,) = report["events"]
    assert event["member_snippet_indices"] == [0, 1, 2]
    assert event["n_center_stamps"] == 0
    assert event["anchor_source"] == "stamp_center"
    assert event["frequency_mhz"] == _frequency(starts[0])
    with paths[2].open(encoding="utf-8", newline="") as file:
        assert [row["is_center_stamp"] for row in csv.DictReader(file)] == ["", "", ""]


def test_stamp_csv_leaves_unattributed_duplicate_starts_empty(tmp_path: Path) -> None:
    starts = [12, 16, 20, 20]
    npy = _sidecar(tmp_path, "partial", starts)
    path = tmp_path / "partial.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["merged_hit_frequencies_mhz"] = [_frequency(16), math.nan]
    path.write_text(json.dumps(data), encoding="utf-8")
    db = tmp_path / "report.db"
    _db(db, [_row(npy, i, start) for i, start in enumerate(starts)], [])
    paths = write_candidate_event_report(TAG, db_path=db, stamp_dir=tmp_path)
    assert paths is not None
    with paths[2].open(encoding="utf-8", newline="") as file:
        assert [row["is_center_stamp"] for row in csv.DictReader(file)] == ["False", "True", "", ""]


@pytest.mark.parametrize(
    ("geometry_change", "valid_header"),
    [
        ("wrong-fch1", True),
        ("wrong-fch1", False),
        ("foff", True),
        ("nchans", True),
        ("match-first-only", False),
    ],
)
def test_grid_must_agree_with_all_candidate_frequencies(
    tmp_path: Path,
    geometry_change: str,
    valid_header: bool,
) -> None:
    starts = [12, 16, 20]
    npy = _sidecar(tmp_path, "cadence", starts)
    path = tmp_path / "cadence.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["merged_hit_frequencies_mhz"] = [_frequency(16)]
    geometry = data["geometry"]
    data["header"] = dict(geometry)
    if not valid_header:
        data["header"]["fch1"] -= 1
    if geometry_change == "wrong-fch1":
        geometry["fch1"] += 1
    elif geometry_change == "match-first-only":
        geometry.update(fch1=1400 - 0.016, foff=0.002)
    else:
        del geometry[geometry_change]
    path.write_text(json.dumps(data), encoding="utf-8")
    db = tmp_path / "report.db"
    _db(db, [_row(npy, i, start) for i, start in enumerate(starts)], [])
    paths = write_candidate_event_report(TAG, db_path=db, stamp_dir=tmp_path)
    assert paths is not None
    report = json.loads(paths[1].read_text(encoding="utf-8"))
    counts = report["counts"]
    assert (
        counts["geometry_cadences"]
        == counts["sidecar_unusable"]
        == counts["frequency_mismatch"]
        == 0
    )
    if valid_header:
        assert counts["geometry_mismatch"] == 0 and counts["header_cadences"] == 1
        (event,) = report["events"]
        assert (event["n_stamps"], event["frequency_mhz"], event["anchor_source"]) == (
            3,
            _frequency(16),
            "center_stamp",
        )
    else:
        assert counts["geometry_mismatch"] == 3 and counts["header_cadences"] == 0
        assert [event["first_channel"] for event in report["events"]] == [None] * 3
        assert [event["frequency_mhz"] for event in report["events"]] == [
            _frequency(start) for start in starts
        ]


def test_unrelated_sqlite_failure_never_retries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    attempts = []

    def connect(database: str, *, uri: bool) -> sqlite3.Connection:
        assert uri
        attempts.append(database)
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(candidate_events.sqlite3, "connect", connect)
    path = tmp_path / "locked.db"
    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
        write_candidate_event_report(TAG, db_path=path)
    assert attempts == [f"{path.as_uri()}?mode=ro"]
    assert "immutable" not in caplog.text


def test_json_replace_failure_is_reported_after_both_csvs(tmp_path: Path) -> None:
    db = tmp_path / "report.db"
    _db(db, [_row("/cluster/stamps/a.npy", 0, 12)], [])
    out = tmp_path / "out"
    out.mkdir()
    json_target = out / f"candidate_events_{NAME}.json"
    json_target.mkdir()
    csv_paths = [
        out / f"{name}_{NAME}.csv" for name in ("candidate_events", "candidate_event_stamps")
    ]
    for path in csv_paths:
        path.write_text("previous run", encoding="utf-8")
    result = _cli("--save-tag", TAG, "--db-path", str(db), "--out-dir", str(out), output=tmp_path)
    assert result.returncode == 1
    assert f"Could not replace {json_target}:" in result.stderr
    assert (
        f"Files in {out} may be from different runs of the command. "
        "Running the command again repairs them."
    ) in result.stderr
    assert all(path.read_text(encoding="utf-8").startswith("event_id,rank,") for path in csv_paths)
    assert json_target.is_dir()
    assert set(out.iterdir()) == {*csv_paths, json_target}


@pytest.mark.parametrize("initialized", [True, False])
def test_report_uses_configuration_and_machine_accessors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    initialized: bool,
) -> None:
    from aetherscan import config, db  # noqa: PLC0415

    output = tmp_path / "accessors"
    database = tmp_path / "report.db"
    _db(database, [_row("/cluster/stamps/a.npy", 0, 12)], [])
    configured = config.get_config()
    monkeypatch.setattr(configured, "output_path", str(output))
    calls = []

    def get_config() -> config.Config | None:
        calls.append("get_config")
        return configured if initialized else None

    def init_config() -> config.Config:
        calls.append("init_config")
        return configured

    monkeypatch.setattr(config, "get_config", get_config)
    monkeypatch.setattr(config, "init_config", init_config)
    monkeypatch.setattr(db, "get_machine_name", lambda: "report-accessor")
    paths = write_candidate_event_report(TAG, db_path=database)
    assert calls == (["get_config"] if initialized else ["get_config", "init_config"])
    assert paths is not None
    name = display_tag(TAG, "report-accessor")
    assert paths[1] == output / "plots" / "inference" / name / f"candidate_events_{name}.json"


def test_cli_recurrence_acceptance_and_order(tmp_path: Path) -> None:
    a = _sidecar(tmp_path, "a", [0, 4, 240])
    b = _sidecar(tmp_path, "b", [0])
    c = _sidecar(tmp_path, "c", [0])
    cadences = [
        ([_row(a, 0, 0), _row(a, 1, 4), _row(a, 2, 240)], (TAG, a, "inferred", "a", 0)),
        ([_row(b, 0, 0)], (TAG, b, "inferred", "b", 0)),
        ([_row(c, 0, 0)], (TAG, c, "inferred", "c", 0)),
    ]
    rows = [
        (*row[:8], manifest[3], row[9]) for candidates, manifest in cadences for row in candidates
    ]
    manifest = [entry for _, entry in cadences]
    original, shuffled = tmp_path / "original.db", tmp_path / "shuffled.db"
    _db(original, rows, manifest)
    _db(shuffled, [rows[i] for i in (4, 2, 1, 3, 0)], manifest[::-1])

    outputs = []
    for database in (original, shuffled):
        result = _cli(
            "--save-tag",
            TAG,
            "--db-path",
            str(database),
            "--stamp-dir",
            str(tmp_path),
            "--out-dir",
            str(tmp_path / database.stem),
            output=tmp_path,
        )
        assert result.returncode == 0, result.stderr
        outputs.append([Path(path).read_bytes() for path in result.stdout.splitlines()])
    assert outputs[0] == outputs[1]
    event_csv, event_json, stamp_csv = outputs[0]
    report = json.loads(event_json)
    assert report["parameters"]["ranking_key"][0] == "has_interference_flag"
    unique, *shared = report["events"]
    assert [event["rank"] for event in report["events"]] == [0, 1, 2, 3]
    assert [event["rank_triage"] for event in report["events"]] == [3, 0, 1, 2]
    assert [event["cadence_identity"] for event in shared] == ["a", "b", "c"]
    assert unique["cadence_identity"] == "a"
    assert unique["member_snippet_indices"] == [2]
    assert unique["interference_flags"] == []
    assert unique["recurrence_group"] is None
    assert [event["n_stamps"] for event in shared] == [2, 1, 1]
    ids = {event["event_id"] for event in shared}
    (group,) = report["recurrence_groups"]
    lo, hi = 1400.0 - 0.1, 1400.0 + 12 * 0.001 + 0.1
    group_hash = hashlib.sha256(json.dumps([repr(lo), repr(hi)]).encode()).hexdigest()[:12]
    assert group == {
        "group_id": f"rg{group_hash}",
        "freq_lo_mhz": lo,
        "freq_hi_mhz": hi,
        "targets": ["a", "b", "c"],
        "event_ids": sorted(ids),
    }
    for event in shared:
        assert event["recurrence_group"] == group["group_id"]
        assert event["interference_flags"] == ["recurrence"]
        assert event["n_interference_flags"] == 1
        assert event["recurs_on_independent_targets"]
        assert event["recurrence_targets"] == ["a", "b", "c"]
        (flag,) = event["flags"]
        assert flag["event_ids"] == event["recurrence_event_ids"]
        assert set(flag["event_ids"]) == ids - {event["event_id"]}
        assert flag["kind"] == "recurrence"
        assert flag["window_mhz"] == 0.2 and flag["min_targets"] == 3
        assert flag["recurrence_group"] == group["group_id"]
        assert flag["targets"] == event["recurrence_targets"]
        for key in ("recurrence_n_targets", "recurrence_n_targets_exact", "recurrence_n_cadences"):
            assert flag[key] == event[key] == 3
        by_id = {entry["event_id"]: entry for entry in shared}
        assert flag["detections"] == [
            {
                "npy_path": by_id[event_id]["npy_path"],
                "snippet_index": by_id[event_id]["representative_snippet_index"],
                "cadence_identity": by_id[event_id]["cadence_identity"],
                "start_channel": 0,
            }
            for event_id in flag["event_ids"]
        ]
    csv_events = list(csv.DictReader(event_csv.decode().splitlines()))
    assert [row["event_id"] for row in csv_events] == [
        event["event_id"] for event in report["events"]
    ]
    assert len(list(csv.DictReader(stamp_csv.decode().splitlines()))) == 5
    assert report["parameters"]["exclusion_ranges_source"] == "none"


def test_report_leaves_single_target_and_unknown_groups_empty(tmp_path: Path) -> None:
    rows = []
    for base, targets in ((1400.0, ("A", " A ", "a")), (1500.0, ("unknown", "?", ""))):
        for i, target in enumerate(targets):
            row = _row(f"/cluster/stamps/{base}-{i}.npy", 0, 0)
            rows.append((*row[:2], base + i * 0.125, *row[3:8], target, row[9]))
    database = tmp_path / "chains.db"
    _db(database, rows, [])
    paths = write_candidate_event_report(TAG, db_path=database, out_dir=tmp_path / "report")
    assert paths is not None
    report = json.loads(paths[1].read_text(encoding="utf-8"))
    assert report["recurrence_groups"] == []
    assert [event["recurrence_group"] for event in report["events"]] == [None] * len(rows)
    with paths[0].open(encoding="utf-8", newline="") as stream:
        assert [row["recurrence_group"] for row in csv.DictReader(stream)] == [""] * len(rows)


def test_cli_allocation_at_extent_edge_and_exclusion_sources(tmp_path: Path) -> None:
    path = _sidecar(tmp_path, "edge", [0, 4])
    sidecar = tmp_path / "edge.json"
    data = json.loads(sidecar.read_text(encoding="utf-8"))
    base = 1574.4 - 12 * 0.001
    data["geometry"]["fch1"] = base
    data["stamp_frequencies_mhz"] = centers = [base + i * 0.001 for i in (4, 8)]
    data["merged_hit_frequencies_mhz"] = [centers[0]]
    sidecar.write_text(json.dumps(data), encoding="utf-8")
    database = tmp_path / "edge.db"
    rows = [_row(path, i, 4 * i) for i in range(2)]
    _db(
        database,
        [(*row[:2], centers[i], *row[3:]) for i, row in enumerate(rows)],
        [(TAG, path, "inferred", "edge", 0)],
    )
    snapshot_ranges = [(centers[0] - 0.001, centers[0]), (1574.4, 1574.5)]
    (tmp_path / f"config_{NAME}.json").write_text(
        json.dumps({"inference": {"report_exclude_frequency_ranges": snapshot_ranges}}),
        encoding="utf-8",
    )
    edge = 1574.4
    cli_ranges = [(1.0, 2.0), (base - 0.001, base), (edge, edge + 0.001)]
    cli_args = [
        arg
        for low, high in reversed(cli_ranges)
        for arg in ("--exclude-frequency-range", str(low), str(high))
    ]
    for source, ranges, overrides in (
        ("run_config", snapshot_ranges, []),
        ("cli", cli_ranges, cli_args),
    ):
        result = _cli(
            "--save-tag",
            TAG,
            "--db-path",
            str(database),
            "--stamp-dir",
            str(tmp_path),
            "--out-dir",
            str(tmp_path / source),
            *overrides,
            output=tmp_path,
        )
        assert result.returncode == 0, result.stderr
        _, event_json, stamp_csv = map(Path, result.stdout.splitlines())
        report = json.loads(event_json.read_text(encoding="utf-8"))
        assert report["parameters"]["exclusion_ranges"] == [list(interval) for interval in ranges]
        assert report["parameters"]["exclusion_ranges_source"] == source
        assert report["parameters"]["known_rfi_bands"] == [
            list(band) for band in candidate_events.KNOWN_RFI_BANDS
        ]
        (event,) = report["events"]
        assert event["freq_lo_mhz"] == base
        assert event["freq_hi_mhz"] == edge
        assert all(center < edge for center in centers)
        assert event["known_allocations"] == ["GPS L1"]
        assert event["excluded_by_report_filter"]
        assert event["interference_flags"] == ["allocation", "exclusion"]
        allocation, exclusion = event["flags"]
        assert allocation["bands"] == [["GPS L1", 1574.4, 1576.4]]
        assert exclusion["ranges"] == [list(interval) for interval in ranges if interval[1] > 2]
        for flag in (allocation, exclusion):
            assert flag["event_ids"] == [event["event_id"]]
            assert flag["detections"] == [
                {
                    "npy_path": path,
                    "snippet_index": i,
                    "cadence_identity": "edge",
                    "start_channel": 4 * i,
                }
                for i in range(2)
            ]
        with stamp_csv.open(encoding="utf-8", newline="") as stream:
            stamps = list(csv.DictReader(stream))
        assert [stamp["excluded_by_report_filter"] for stamp in stamps] == [
            str(frequency_excluded(float(stamp["frequency_mhz"]), ranges)) for stamp in stamps
        ]


def test_cli_ignores_and_logs_malformed_snapshot_ranges(tmp_path: Path) -> None:
    database = tmp_path / "snapshot.db"
    _db(database, [_row("/cluster/stamps/snapshot.npy", 0, 0)], [])
    snapshot = tmp_path / f"config_{NAME}.json"
    snapshot.write_text(
        json.dumps({"inference": {"report_exclude_frequency_ranges": [[1399, 1401], [2, 2]]}}),
        encoding="utf-8",
    )
    result = _cli(
        "--save-tag",
        TAG,
        "--db-path",
        str(database),
        "--out-dir",
        str(tmp_path / "report"),
        output=tmp_path,
    )
    assert result.returncode == 0, result.stderr
    assert (
        f"ERROR Ignoring malformed report_exclude_frequency_ranges in {snapshot}: "
        "frequency range [2, 2] must have start < end"
    ) in result.stderr.splitlines()
    event_json = Path(result.stdout.splitlines()[1])
    report = json.loads(event_json.read_text(encoding="utf-8"))
    assert report["parameters"]["exclusion_ranges_source"] == "run_config"
    assert report["parameters"]["exclusion_ranges"] == []
    (event,) = report["events"]
    assert event["excluded_by_report_filter"] is False


def test_report_missing_frequency(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    row = _row("/cluster/stamps/missing.npy", 0, 0)
    database = tmp_path / "missing.db"
    _db(database, [(*row[:2], None, *row[3:])], [])
    with closing(sqlite3.connect(database)) as conn, conn:
        # Spelled as a catalogue might: the count reads the label as the statuses do.
        conn.execute("UPDATE inference_results SET band = ' l '")
    caplog.set_level("INFO", logger=candidate_events.__name__)
    paths = write_candidate_event_report(
        TAG, db_path=database, out_dir=tmp_path / "report", exclusion_ranges=[(1, 2000)]
    )
    assert paths is not None
    report = json.loads(paths[1].read_text(encoding="utf-8"))
    assert report["counts"]["events_without_frequency"] == 1
    # The band is known; the event only lacks a frequency, which has its own count.
    assert report["counts"]["events_with_unknown_band"] == 0
    assert [event["receiver_band_status"] for event in report["events"]] == ["unknown"]
    assert "1 event(s) without frequency" in caplog.text
    assert report["recurrence_groups"] == []
    (event,) = report["events"]
    assert event["receiver_band_status"] == "unknown"
    for field in (
        "recurrence_n_targets",
        "recurrence_n_targets_exact",
        "recurrence_n_cadences",
        "recurrence_group",
    ):
        assert event[field] is None
    for field in ("recurs_on_independent_targets", "excluded_by_report_filter"):
        assert event[field] is False
    for field in (
        "recurrence_targets",
        "recurrence_event_ids",
        "known_allocations",
        "interference_flags",
        "flags",
    ):
        assert event[field] == []
    assert event["n_interference_flags"] == 0
    assert event["members"][0]["excluded_by_report_filter"] is False


@pytest.mark.parametrize(
    ("option", "message"),
    [
        (["--recurrence-window-mhz", value], "--recurrence-window-mhz must be positive and finite")
        for value in ("0", "-0.1", "inf", "nan")
    ]
    + [
        (["--min-targets", "1"], "--min-targets must be at least 2"),
        (
            ["--exclude-frequency-range", "1", "1"],
            "frequency range [1.0, 1.0] must have start < end",
        ),
        (
            ["--exclude-frequency-range", "2", "1"],
            "frequency range [2.0, 1.0] must have start < end",
        ),
        (
            ["--exclude-frequency-range", "0", "1"],
            "frequency range [0.0, 1.0] must be positive MHz values",
        ),
        (
            ["--exclude-frequency-range", "-1", "1"],
            "frequency range [-1.0, 1.0] must be positive MHz values",
        ),
        (["--exclude-frequency-range", "1", "inf"], "frequency range [1.0, inf] must be finite"),
        (["--exclude-frequency-range", "nan", "2"], "frequency range [nan, 2.0] must be finite"),
    ],
)
def test_cli_rejects_invalid_interference_options(
    tmp_path: Path, option: list[str], message: str
) -> None:
    destination = tmp_path / "out"
    result = _cli(
        "--save-tag",
        TAG,
        "--db-path",
        str(tmp_path / "absent.db"),
        "--out-dir",
        str(destination),
        *option,
        output=tmp_path,
    )
    assert result.returncode == 2
    assert f"candidate_event_report.py: error: {message}" in result.stderr.splitlines()
    assert not destination.exists()
