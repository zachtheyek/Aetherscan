"""Unit tests for aetherscan.candidate_figures (#298 I9): the TF-free per-candidate figure
renderer — single-figure output, index-ordered pool results, and per-figure failure
containment (a bad row degrades to None, never aborts the batch)."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from unittest.mock import ANY, patch

import numpy as np
import pytest
from matplotlib.figure import Figure

from aetherscan import candidate_figures
from aetherscan.candidate_figures import (
    candidate_annotation,
    candidate_frequency_range_mhz,
    candidate_sidecar_path,
    draw_cadence_strip,
    load_display_cadence,
    render_candidate_figure,
    render_candidate_figures,
    stamp_frequency_range_mhz,
    write_candidate_snippet_sidecar,
)
from aetherscan.config import LEGACY_NORMALIZATION
from aetherscan.manager import init_manager
from aetherscan.manager.manager import ShutdownRequested
from aetherscan.normalization import normalize


def _event(npy_path, size):
    members = [
        {
            "npy_path": str(npy_path),
            "snippet_index": index,
            "start_channel": 12 + index * 4,
            "frequency_mhz": 1500.0 - (16 + index * 4) * 0.001,
            "confidence": confidence,
            "survey_ood_distance": None,
            "mc_std": None,
            "is_center_stamp": False,
        }
        for index, confidence in enumerate((0.99, 0.93, 0.95, 0.92, 0.97, 0.94, 0.89)[:size])
    ]
    return {
        "event_id": "ev123",
        "rank": 2,
        "rank_triage": 4,
        "npy_path": str(npy_path),
        "representative_snippet_index": size - 1,
        "members": members,
        "n_stamps": size,
        "n_ed_hits": 2,
        "confidence": members[-1]["confidence"],
        "flags": [],
    }


@pytest.mark.parametrize(
    ("size", "expected"), [(1, [0]), (5, list(range(5))), (7, [0, 2, 4, 5, 6])]
)
def test_event_display_members(size, expected):
    event = _event("cadence.npy", size)
    event["members"].reverse()
    shown = candidate_figures.event_display_members(event)
    assert [member["snippet_index"] for member in shown] == expected
    assert event["representative_snippet_index"] in expected


def test_event_annotation():
    event = _event("cadence.npy", 7)
    event.update(
        target="HIP123",
        session="S1",
        band="L",
        frequency_mhz=1575.0,
        anchor_source="center_stamp",
        freq_lo_mhz=1574.99,
        freq_hi_mhz=1575.01,
        span_khz=20.0,
        survey_ood_distance=3.5,
        survey_ood_percentile=99.0,
        training_ood_distance=1.5,
        training_ood_percentile=88.0,
        mc_mean=0.9,
        mc_std=0.03,
        flags=[
            {
                "kind": "allocation",
                "bands": [("GPS L1", 1574.4, 1576.4), ("Band two", 1574.9, 1575.1)],
            },
            {"kind": "exclusion", "ranges": [(1574.5, 1575.5), (1575.0, 1576.0)]},
            {
                "kind": "recurrence",
                "recurrence_n_targets": 3,
                "recurrence_n_targets_exact": 2,
                "recurrence_n_cadences": 4,
                "recurrence_group": "rg123",
                "targets": ["A", "B", "C"],
            },
        ],
    )
    assert candidate_figures.event_annotation(event).splitlines() == [
        "event: ev123",
        "rank: 2 | rank_triage: 4",
        "target: HIP123 | session: S1 | band: L",
        "anchor (MHz): 1575.000000 (center_stamp)",
        "extent (MHz): 1574.990000 to 1575.010000 | span (kHz): 20.000",
        "stamps: 7 | hits: 2 (showing 5 of 7 stamps)",
        "confidence: 0.8900",
        "survey OOD: distance 3.5000 | percentile 99.00",
        "training OOD: distance 1.5000 | percentile 88.00",
        "MC: mean 0.9000 | spread 0.0300",
        "allocation: GPS L1, Band two",
        "exclusion (MHz): 1574.5 to 1575.5, 1575 to 1576",
        "recurrence: 3 targets | 2 exact | 4 cadences | group rg123",
        "  targets: A, B, C",
    ]
    missing = _event("cadence.npy", 1)
    missing["mc_mean"] = float("nan")
    annotation = candidate_figures.event_annotation(missing)
    assert "target: n/a | session: n/a | band: n/a" in annotation
    assert "anchor (MHz): n/a (n/a)" in annotation
    assert "extent (MHz): n/a to n/a | span (kHz): n/a" in annotation
    assert "MC: mean n/a | spread n/a" in annotation
    assert "distance n/a | percentile n/a" in annotation
    assert "None" not in annotation and "nan" not in annotation
    assert "showing" not in annotation


@pytest.mark.parametrize(
    ("flag", "line"),
    [
        (
            {"kind": "receiver_range", "band": "L", "range_mhz": [1100, 1900]},
            "receiver range (L): 1100 to 1900 MHz, event outside",
        ),
        (
            {"kind": "receiver_notch", "band": "L", "notch_mhz": [1200, 1340]},
            "receiver notch (L): 1200 to 1340 MHz",
        ),
        (
            {"kind": "receiver_range", "band": "X", "range_mhz": [7800.0, 12300.0]},
            "receiver range (X): 7800 to 12300 MHz, event outside",
        ),
        # A report from another writer: a missing or null value costs its field, not the figure.
        (
            {"kind": "receiver_range", "band": None, "range_mhz": None},
            "receiver range (n/a): n/a to n/a MHz, event outside",
        ),
        ({"kind": "receiver_notch"}, "receiver notch (n/a): n/a to n/a MHz"),
        (
            {"kind": "receiver_notch", "band": "L", "notch_mhz": [None, 1340.0]},
            "receiver notch (L): n/a to 1340 MHz",
        ),
    ],
)
def test_event_annotation_receiver_flags(flag, line):
    event = _event("cadence.npy", 1)
    event["flags"] = [flag]
    unflagged = candidate_figures.event_annotation({**event, "flags": []})
    assert candidate_figures.event_annotation(event) == f"{unflagged}\n{line}"


@pytest.mark.parametrize(("size", "note"), [(5, ""), (6, " (showing 5 of 6 stamps)")])
def test_event_annotation_notes_only_omitted_stamps(size, note):
    annotation = candidate_figures.event_annotation(_event("cadence.npy", size))
    assert [line for line in annotation.splitlines() if line.startswith("stamps:")] == [
        f"stamps: {size} | hits: 2{note}"
    ]


@pytest.mark.parametrize(
    ("size", "pruned", "copied"),
    [(1, False, False), (7, False, False), (7, True, False), (1, True, True)],
)
def test_render_event_figure(tmp_path, size, pruned, copied):
    pixels = tmp_path / "cadence.npy"
    stamps = np.arange(size * 6 * 4 * 8, dtype=np.float32).reshape(size, 6, 4, 8) + 1
    np.save(pixels, stamps)
    event = _event(tmp_path / "remote" / pixels.name if copied else pixels, size)
    pixels.with_suffix(".json").write_text(
        json.dumps(
            {
                "geometry" if copied else "header": {"fch1": 1500.0, "foff": -0.001},
                "stamp_starts": [member["start_channel"] for member in event["members"]],
                "stamp_width": 8,
            }
        ),
        encoding="utf-8",
    )
    normalization = "cadence_minmax_log"
    expected = load_display_cadence(str(pixels), 0, normalization)
    if pruned:
        write_candidate_snippet_sidecar(str(pixels), range(size))
        pixels.unlink()
    with (
        patch.object(candidate_figures, "draw_cadence_strip", wraps=draw_cadence_strip) as draw,
        patch.object(Figure, "suptitle", autospec=True, side_effect=Figure.suptitle) as title,
    ):
        path = candidate_figures.render_event_figure(
            event,
            "test",
            tmp_path,
            normalization=normalization,
            stamp_dir=tmp_path if copied else None,
        )
    assert draw.call_count == min(size, 5)
    assert len(draw.call_args_list[0].args[0]) == 6
    np.testing.assert_array_equal(draw.call_args_list[0].args[1], expected)
    assert draw.call_args_list[0].kwargs["freq_range_mhz"] == (1499.988, 1499.981)
    title.assert_called_once_with(ANY, "Event 2 (test): ev123")
    assert Path(path) == tmp_path / "events" / "candidate_event_ev123_test.png"
    png = Path(path).read_bytes()
    assert png.startswith(b"\x89PNG\r\n\x1a\n") and len(png) > 1_000


@pytest.fixture
def pruned_event(tmp_path):
    pixels = tmp_path / "cadence.npy"
    np.save(pixels, np.ones((3, 6, 4, 8), dtype=np.float32))
    write_candidate_snippet_sidecar(str(pixels), [0, 1])
    pixels.unlink()
    return _event(pixels, 3)


def test_load_pruned_event_member_pixels(pruned_event):
    load = candidate_figures._load_event_member_pixels
    path = pruned_event["npy_path"]
    expected = load_display_cadence(path, 0, LEGACY_NORMALIZATION)
    actual = load(path, 0, LEGACY_NORMALIZATION, representative=False)
    np.testing.assert_array_equal(actual, expected)
    assert load(path, 2, LEGACY_NORMALIZATION, representative=False) is None
    with pytest.raises(KeyError, match="snippet 2"):
        load(path, 2, LEGACY_NORMALIZATION, representative=True)


@pytest.mark.parametrize("blank_column", [0, 2], ids=["first", "last"])
def test_render_event_figure_keeps_missing_member_column(tmp_path, pruned_event, blank_column):
    pruned_event["representative_snippet_index"] = 1
    if blank_column == 0:
        pruned_event["members"][2]["start_channel"] = 8

    savefig = Figure.savefig

    def check_empty_column(fig, *args, **kwargs):
        first = blank_column * 6
        axes = fig.axes[first : first + 6]
        assert len(axes) == 6
        assert axes[0].get_title() == "1499.976000 MHz\nconfidence 0.9500\npixels unavailable"
        assert all(not axis.images and not len(axis.get_xticks()) for axis in axes)
        assert all(not len(axis.get_yticks()) for axis in axes)
        expected = candidate_figures.OBS_ROW_LABELS if blank_column == 0 else ("",) * 6
        assert tuple(axis.get_ylabel() for axis in axes) == expected
        return savefig(fig, *args, **kwargs)

    with patch.object(Figure, "savefig", check_empty_column):
        path = candidate_figures.render_event_figure(
            pruned_event, "test", tmp_path, normalization=LEGACY_NORMALIZATION
        )
    assert Path(path).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_render_event_figures_isolates_failure(tmp_path, pruned_event, caplog):
    original = _event(pruned_event["npy_path"], 2)
    missing = {**pruned_event, "event_id": "ev_missing"}
    last = {**original, "event_id": "ev_last"}
    results = candidate_figures.render_event_figures(
        [last, missing, original], "test", tmp_path, normalization=LEGACY_NORMALIZATION
    )
    directory = tmp_path / "events"
    assert results == [
        ("ev_last", str(directory / "candidate_event_ev_last_test.png")),
        ("ev_missing", None),
        ("ev123", str(directory / "candidate_event_ev123_test.png")),
    ]
    assert sorted(path.name for path in directory.glob("*.png")) == [
        "candidate_event_ev123_test.png",
        "candidate_event_ev_last_test.png",
    ]
    assert any(
        record.levelno == logging.ERROR
        and "ev_missing" in record.message
        and "snippet 2" in record.message
        for record in caplog.records
    )


def test_render_event_figures_empty_skips_worker_sizing(tmp_path):
    with patch.object(
        candidate_figures.os, "cpu_count", side_effect=AssertionError("worker sizing")
    ):
        assert (
            candidate_figures.render_event_figures(
                [], "test", tmp_path, normalization=LEGACY_NORMALIZATION
            )
            == []
        )


def test_render_event_task_propagates_shutdown_after_render_failure(monkeypatch, caplog):
    manager = init_manager()
    cause = OSError("pixels became unavailable")

    def fail(*args, **kwargs):
        raise cause

    event = _event("cadence.npy", 1)
    task = (event, "test", ".", LEGACY_NORMALIZATION, None)
    monkeypatch.setattr(candidate_figures, "render_event_figure", fail)
    with monkeypatch.context() as stopping, pytest.raises(ShutdownRequested) as error:
        stopping.setattr(manager, "_signal_exit_status", 143)
        candidate_figures._render_event_task(task)
    assert error.value.__cause__ is cause
    assert not any(
        record.levelno == logging.ERROR and event["event_id"] in record.message
        for record in caplog.records
    )


def test_candidate_annotation_prefers_catalog_id_and_falls_back_to_legacy():
    assert "cadence_id: 007" in candidate_annotation({"catalog_cadence_id": "007", "cadence_id": 7})
    assert "cadence_id: 0" in candidate_annotation({"catalog_cadence_id": None, "cadence_id": 0})
    assert "cadence_id:" not in candidate_annotation({"cadence_id": None})


@pytest.fixture
def candidate_rows(tmp_path):
    """A tiny stamp .npy plus DB-row-shaped dicts pointing at its snippets."""
    rng = np.random.default_rng(13)
    stamps = rng.chisquare(df=4, size=(5, 6, 4, 16)).astype(np.float32)
    npy_path = tmp_path / "cadence.npy"
    np.save(npy_path, stamps)

    def _row(snippet_index, **extra):
        row = {
            "npy_path": str(npy_path),
            "snippet_index": snippet_index,
            "confidence": 0.99 - 0.01 * snippet_index,
            "frequency_mhz": 1420.0 + snippet_index,
            "target": "HIP0000",
            "latent_vector": "[0.1, -0.2, 0.3, 0.4, -0.5, 0.6]",
        }
        row.update(extra)
        return row

    return _row


class TestStampFrequencyRange:
    """#298 follow-up: cadence-snippet plots label their x-axis with the stamp's frequency
    span, computed from the metadata sidecar's header + stamp geometry."""

    METADATA = {
        "header": {"fch1": 2300.0, "foff": -1e-6},  # MHz per fine bin, descending
        "stamp_starts": [0, 1000],
        "stamp_width": 4096,
    }

    def test_exact_range_bin_order(self):
        low, high = stamp_frequency_range_mhz(self.METADATA, 1)
        assert low == 2300.0 - 1e-6 * 1000  # bin 0 of the stamp
        assert high == 2300.0 - 1e-6 * (1000 + 4095)  # last raw bin
        assert low > high  # negative foff: descending in bin order

    @pytest.mark.parametrize(
        "broken",
        [
            {},
            {"header": {"fch1": 2300.0}},  # no foff
            {"header": {"fch1": 2300.0, "foff": -1e-6}, "stamp_starts": []},  # index missing
            {"header": {"fch1": 2300.0, "foff": -1e-6}, "stamp_starts": [0]},  # no stamp_width
        ],
    )
    def test_missing_fields_return_none(self, broken):
        assert stamp_frequency_range_mhz(broken, 0) is None

    def test_candidate_range_reads_sidecar(self, tmp_path):
        import json  # noqa: PLC0415

        npy_path = tmp_path / "cad.npy"
        with open(tmp_path / "cad.json", "w") as f:
            json.dump(self.METADATA, f)
        row = {"npy_path": str(npy_path), "snippet_index": 0}
        assert candidate_frequency_range_mhz(row) == (2300.0, 2300.0 - 1e-6 * 4095)

    def test_candidate_range_missing_sidecar_is_none(self, tmp_path):
        row = {"npy_path": str(tmp_path / "nope.npy"), "snippet_index": 0}
        assert candidate_frequency_range_mhz(row) is None

    @pytest.mark.parametrize(
        ("geometry", "expected"),
        [
            ({"fch1": 1500.0, "foff": -0.001}, (1499.988, 1499.981)),
            ({"fch1": 1500.0}, (1400.012, 1400.019)),
        ],
        ids=["geometry-first", "header-fallback"],
    )
    def test_event_range_prefers_geometry_over_header(self, tmp_path, geometry, expected):
        pixels = tmp_path / "cad.npy"
        pixels.with_suffix(".json").write_text(
            json.dumps(
                {
                    "header": {"fch1": 1400.0, "foff": 0.001},
                    "geometry": geometry,
                    "stamp_starts": [12],
                    "stamp_width": 8,
                }
            ),
            encoding="utf-8",
        )
        row = {"npy_path": str(pixels), "snippet_index": 0}
        assert candidate_figures._event_frequency_range_mhz(row) == expected
        assert candidate_frequency_range_mhz(row) == (1400.012, 1400.019)

    @pytest.mark.parametrize(
        ("frequency_mhz", "expected"),
        [
            (1400.016, (1400.012, 1400.019)),
            (1499.984, (1499.988, 1499.981)),
            (1450.0, (1499.988, 1499.981)),
        ],
        ids=["header-agrees", "geometry-agrees", "neither-agrees"],
    )
    def test_event_range_follows_the_grid_that_gives_the_stamp_its_frequency(
        self, tmp_path, frequency_mhz, expected
    ):
        # A sidecar whose two sources disagree: the event list resolves the one whose grid
        # agrees with the stamp's frequency, and the borders must come from the same one.
        pixels = tmp_path / "cad.npy"
        pixels.with_suffix(".json").write_text(
            json.dumps(
                {
                    "header": {"fch1": 1400.0, "foff": 0.001},
                    "geometry": {"fch1": 1500.0, "foff": -0.001},
                    "stamp_starts": [12],
                    "stamp_width": 8,
                }
            ),
            encoding="utf-8",
        )
        row = {"npy_path": str(pixels), "snippet_index": 0, "frequency_mhz": frequency_mhz}
        assert candidate_figures._event_frequency_range_mhz(row) == pytest.approx(expected)


class TestCandidateSnippetSidecar:
    """#302: stamp-cache pruning deletes the .npy after scoring; candidate snippets are
    snapshotted into a .candidates.npz sidecar and load_display_cadence falls back to it."""

    def test_saved_normalization_applies_before_and_after_pruning(self, candidate_rows):
        path = candidate_rows(0)["npy_path"]
        mode = "observation_robust_log"
        expected, _ = normalize(mode, np.load(path)[0])
        np.testing.assert_array_equal(load_display_cadence(path, 0, mode), expected)
        write_candidate_snippet_sidecar(path, [0])
        os.remove(path)
        np.testing.assert_array_equal(load_display_cadence(path, 0, mode), expected)

    def test_round_trip_after_pruning(self, tmp_path):
        rng = np.random.default_rng(29)
        stamps = rng.chisquare(df=4, size=(6, 6, 4, 16)).astype(np.float32)
        npy_path = str(tmp_path / "cadence.npy")
        np.save(npy_path, stamps)

        # Pre-prune display values are the reference; indices deliberately unsorted + dup
        reference = {
            idx: load_display_cadence(npy_path, idx, LEGACY_NORMALIZATION) for idx in (4, 1)
        }
        sidecar = write_candidate_snippet_sidecar(npy_path, [4, 1, 4])
        assert sidecar == candidate_sidecar_path(npy_path)
        os.remove(npy_path)  # the prune

        for idx, expected in reference.items():
            np.testing.assert_array_equal(
                load_display_cadence(npy_path, idx, LEGACY_NORMALIZATION), expected
            )

    def test_non_candidate_snippet_raises_after_pruning(self, tmp_path):
        stamps = np.random.default_rng(31).random((3, 6, 4, 16)).astype(np.float32)
        npy_path = str(tmp_path / "cadence2.npy")
        np.save(npy_path, stamps)
        write_candidate_snippet_sidecar(npy_path, [0])
        os.remove(npy_path)

        load_display_cadence(npy_path, 0, LEGACY_NORMALIZATION)  # the candidate survives
        with pytest.raises(KeyError, match="not in the candidate sidecar"):
            load_display_cadence(
                npy_path, 2, LEGACY_NORMALIZATION
            )  # a non-candidate's pixels are gone by design

    def test_missing_npy_and_sidecar_raises_oserror(self, tmp_path):
        with pytest.raises((OSError, FileNotFoundError)):
            load_display_cadence(str(tmp_path / "gone.npy"), 0, LEGACY_NORMALIZATION)


class TestRenderCandidateFigure:
    def test_saves_png(self, tmp_path, candidate_rows):
        path = render_candidate_figure(
            candidate_rows(0), 0, "test_v1", str(tmp_path), normalization=LEGACY_NORMALIZATION
        )
        assert path == os.path.join(str(tmp_path), "candidate_0_test_v1.png")
        assert os.path.getsize(path) > 0

    def test_no_latent_vector_still_renders(self, tmp_path, candidate_rows):
        path = render_candidate_figure(
            candidate_rows(1, latent_vector=None),
            1,
            "test_v1",
            str(tmp_path),
            normalization=LEGACY_NORMALIZATION,
        )
        assert os.path.getsize(path) > 0


class TestRenderCandidateFigures:
    def test_serial_path_preserves_index_order(self, tmp_path, candidate_rows):
        rows = [candidate_rows(i) for i in range(3)]  # below the pool floor -> in-process
        results = render_candidate_figures(
            rows, "test_v1", str(tmp_path), normalization=LEGACY_NORMALIZATION
        )
        assert [index for index, _ in results] == [0, 1, 2]
        assert all(path and os.path.exists(path) for _, path in results)

    def test_failed_row_returns_none_without_aborting(self, tmp_path, candidate_rows):
        rows = [candidate_rows(0), candidate_rows(1, npy_path="/nonexistent/stamps.npy")]
        results = render_candidate_figures(
            rows, "test_v1", str(tmp_path), normalization=LEGACY_NORMALIZATION
        )
        assert results[0][1] is not None
        assert results[1][1] is None

    def test_pool_path_matches_serial_output(self, tmp_path, candidate_rows):
        rows = [candidate_rows(i) for i in range(5)]  # above the pool floor
        with patch.object(
            candidate_figures,
            "plot_worker_pool",
            wraps=candidate_figures.plot_worker_pool,
        ) as worker_pool:
            results = render_candidate_figures(
                rows, "test_v1", str(tmp_path), n_workers=2, normalization=LEGACY_NORMALIZATION
            )
        worker_pool.assert_called_once()
        assert [index for index, _ in results] == [0, 1, 2, 3, 4]
        for index, path in results:
            assert path == os.path.join(str(tmp_path), f"candidate_{index}_test_v1.png")
            assert os.path.getsize(path) > 0

    @pytest.mark.parametrize("stopping", [False, True], ids=["pool-failure", "shutdown"])
    def test_pool_failure_falls_back_in_process_unless_the_run_is_stopping(
        self, tmp_path, candidate_rows, monkeypatch, stopping
    ):
        from aetherscan.manager import init_manager  # noqa: PLC0415
        from aetherscan.manager.manager import ShutdownRequested  # noqa: PLC0415

        def broken_pool(*args, **kwargs):
            raise RuntimeError("no pool today")

        manager = init_manager()
        monkeypatch.setattr(candidate_figures, "plot_worker_pool", broken_pool)
        rows = [candidate_rows(i) for i in range(5)]  # above the pool floor
        if stopping:
            # A stop that a signal cut short can leave an ordinary exception to arrive first:
            # the remaining figures must not be rendered while the run is being stopped.
            manager._signal_exit_status = 143
            try:
                with pytest.raises(ShutdownRequested):
                    render_candidate_figures(
                        rows,
                        "test_v1",
                        str(tmp_path),
                        n_workers=2,
                        normalization=LEGACY_NORMALIZATION,
                    )
            finally:
                manager._signal_exit_status = None
            assert not list(tmp_path.glob("candidate_*.png"))
        else:
            results = render_candidate_figures(
                rows, "test_v1", str(tmp_path), n_workers=2, normalization=LEGACY_NORMALIZATION
            )
            assert [index for index, _ in results] == [0, 1, 2, 3, 4]
            assert all(path and os.path.exists(path) for _, path in results)

    def test_empty_rows(self, tmp_path):
        assert (
            render_candidate_figures(
                [], "test_v1", str(tmp_path), normalization=LEGACY_NORMALIZATION
            )
            == []
        )


class TestDrawCadenceStripFreqAxis:
    """Task J: the cadence-strip frequency axis annotates the left/right border MHz values
    under a "Frequency (MHz)" title (border ticks), replacing the old "low → high MHz"
    span-string x-label. Only the bottom panel carries the axis; the rest stay blank."""

    def _strip(self, freq_range):
        snippet = np.random.default_rng(0).random((6, 16, 512)).astype(np.float32)
        fig = Figure(figsize=(3, 7))
        axes = [fig.add_subplot(6, 1, i + 1) for i in range(6)]
        draw_cadence_strip(axes, snippet, label_rows=True, freq_range_mhz=freq_range)
        return fig, axes, snippet

    def test_border_ticks_and_title(self):
        _fig, axes, snippet = self._strip((1420.5000, 1420.1000))  # descending (negative foff)
        bottom = axes[-1]
        width = snippet.shape[-1]
        assert list(bottom.get_xticks()) == [0, width - 1]
        assert [t.get_text() for t in bottom.get_xticklabels()] == ["1420.5000", "1420.1000"]
        assert bottom.get_xlabel() == "Frequency (MHz)"
        for ax in axes[:-1]:  # every non-bottom panel keeps a blank x-axis
            assert list(ax.get_xticks()) == []
            assert ax.get_xlabel() == ""

    def test_no_freq_range_uses_bin_fallback(self):
        # No MHz available (legacy sidecar / missing fch1|foff) -> generic bin-index label, no ticks
        _fig, axes, _snippet = self._strip(None)
        bottom = axes[-1]
        assert list(bottom.get_xticks()) == []
        assert bottom.get_xlabel() == "Frequency (bin)"


def test_write_candidate_snippets_casts_and_round_trips(tmp_path):
    npy_path = str(tmp_path / "cadence.npy")
    stamps = np.arange(2 * 6 * 4 * 8, dtype=np.float64).reshape(2, 6, 4, 8)
    path = candidate_figures.write_candidate_snippets(
        npy_path, np.array([1, 4], dtype=np.int32), stamps
    )
    assert path == candidate_figures.candidate_sidecar_path(npy_path)
    with np.load(path) as sidecar:
        assert sidecar["snippet_indices"].dtype == np.int64
        assert sidecar["stamps"].dtype == np.float32
        np.testing.assert_array_equal(sidecar["snippet_indices"], [1, 4])
        np.testing.assert_array_equal(sidecar["stamps"], stamps)


@pytest.mark.parametrize(
    ("indices", "n_stamps"),
    [([3, 1], 2), ([1, 1], 2), ([1, 2], 3), ([[1, 2]], 2), (5, 1)],
    ids=["decreasing", "repeated", "too-few", "two-dimensional", "scalar"],
)
def test_write_candidate_snippets_refuses_indices_that_do_not_fit(tmp_path, indices, n_stamps):
    npy_path = str(tmp_path / "cadence.npy")
    with pytest.raises(ValueError, match="strictly increasing index per stamp"):
        candidate_figures.write_candidate_snippets(
            npy_path, np.array(indices), np.zeros((n_stamps, 6, 4, 8))
        )
    assert not os.path.exists(candidate_figures.candidate_sidecar_path(npy_path))
