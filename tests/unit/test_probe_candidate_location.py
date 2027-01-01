"""Unit tests for utils/probe_candidate_location.py — the location probe.

Covers the pure, TF-free helpers where index arithmetic could silently drift from
production: frequency->bin resolution under both foff signs, stamp-bound clamping,
the in-stamp window predicate, the proposal scan (half-openness, overlap offsets,
and production's in-bounds placement test), catalog-key normalization, CLI
validation, the CSV row contract (ok / partial / sentinel shapes incl. the
proposal diagnostics), and the rendered table/VERDICT output. Stdlib + numpy only
— every heavy import in the tool is deferred past parsing."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from aetherscan import location_probe
from aetherscan.config import get_config
from aetherscan.normalization import normalize

# utils/ is not a package — load the tool straight from its file (same pattern as
# tests/unit/test_perband_report.py).
_TOOL_PATH = Path(__file__).resolve().parents[2] / "utils" / "probe_candidate_location.py"
_spec = importlib.util.spec_from_file_location("probe_candidate_location", _TOOL_PATH)
probe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(probe)


def _axis(fch1: float, foff: float, nchans: int):
    return SimpleNamespace(fch1=fch1, foff=foff, nchans=nchans)


@pytest.mark.parametrize("skip", [True, False, "false", "true", 1, 0, None])
def test_probe_requires_boolean_receiver_skipping(tmp_path, skip):
    import json  # noqa: PLC0415

    saved = get_config().to_dict()
    saved["inference"]["skip_receiver_regions"] = skip
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(saved), encoding="utf-8")
    args = SimpleNamespace(
        config_path=str(config_path),
        decision_score=None,
        per_replica_batch_size=None,
        mc_draws=None,
        seed=None,
        proposal=None,
    )
    if type(skip) is not bool:
        with pytest.raises(ValueError, match="skip_receiver_regions"):
            probe._load_config(args)
    else:
        assert probe._load_config(args).inference.skip_receiver_regions is skip


@pytest.mark.parametrize(
    ("proposal", "overlap_search", "fraction", "refused"),
    [
        ("tile_grid", True, None, True),
        ("tile_grid", True, "0.5", True),
        ("tile_grid", True, 1.01, True),
        ("tile_grid", True, True, True),
        # On the grid a fraction that is given must be valid even with the overlap off,
        # by the pipeline's rule then: a JSON boolean passes there, as 0 or 1.
        ("tile_grid", False, 1.25, True),
        ("tile_grid", False, -1, True),
        ("tile_grid", False, "bad", True),
        ("tile_grid", False, True, False),
        ("tile_grid", False, False, False),
        ("tile_grid", False, None, False),
        # The cascade places by the fraction only with the overlap search on, and accepts
        # what the pipeline accepts: a JSON true counts as 1 there.
        ("energy_detection", True, None, True),
        ("energy_detection", True, "0.5", True),
        ("energy_detection", True, 1.01, True),
        ("energy_detection", True, True, False),
        ("energy_detection", False, 1.25, False),
        ("energy_detection", False, "bad", False),
        ("energy_detection", False, None, False),
    ],
)
def test_probe_validates_overlap_settings(tmp_path, proposal, overlap_search, fraction, refused):
    import json  # noqa: PLC0415

    settings = {
        "proposal": proposal,
        "overlap_search": overlap_search,
        "overlap_fraction": fraction,
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"inference": settings}))
    args = SimpleNamespace(
        config_path=str(config_path),
        decision_score="deterministic",
        per_replica_batch_size=None,
        mc_draws=None,
        seed=None,
        proposal=None,
    )
    if refused:
        with pytest.raises(ValueError, match="inference.overlap_fraction must be a"):
            probe._load_config(args)
    else:
        assert probe._load_config(args).inference.overlap_fraction == fraction


def test_tile_probe_refuses_a_stride_the_downsampling_does_not_divide(tmp_path):
    import json  # noqa: PLC0415

    settings = {"proposal": "tile_grid", "overlap_search": True, "overlap_fraction": 0.0003}
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"inference": settings}))
    args = SimpleNamespace(
        config_path=str(config_path),
        decision_score="deterministic",
        per_replica_batch_size=None,
        mc_draws=None,
        seed=None,
        proposal=None,
    )
    with pytest.raises(ValueError, match="Invalid tile stride"):
        probe._load_config(args)


def test_tile_probe_accepts_no_fraction_when_overlap_is_off(tmp_path):
    import json  # noqa: PLC0415

    settings = {"proposal": "tile_grid", "overlap_search": False, "overlap_fraction": None}
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"inference": settings}))
    args = SimpleNamespace(
        config_path=str(config_path),
        decision_score="deterministic",
        per_replica_batch_size=None,
        mc_draws=None,
        seed=None,
        proposal=None,
    )
    assert probe._load_config(args).inference.overlap_fraction is None


def test_probe_names_the_setting_for_an_unknown_saved_proposal(tmp_path):
    import json  # noqa: PLC0415

    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"inference": {"proposal": "nonsense"}}))
    args = SimpleNamespace(
        config_path=str(config_path),
        decision_score="deterministic",
        per_replica_batch_size=None,
        mc_draws=None,
        seed=None,
        proposal=None,
    )
    with pytest.raises(ValueError, match="inference.proposal must be energy_detection or"):
        probe._load_config(args)


def test_tile_verdict_wording():
    def row(start, searched, probability, candidate, attribution="failed_decision"):
        return {
            "status": "ok",
            "error": "",
            "tile_start_bin": start,
            "tile_searched": searched,
            "is_candidate": candidate,
            "decision_probability": probability,
            "reference_offset": 10,
            "location_attribution": attribution,
            "receiver_band": "L",
        }

    # The best score named for a searched location is a searched tile's, even when a
    # skipped tile scores higher.
    rows = [row(512, True, 0.2, False), row(1024, False, 0.9, True)]
    assert probe._tile_verdict(rows, 0) == (
        "searched in 1 tile(s), none is a candidate "
        "(failed_decision; best decision P=0.200000 in tile 512)"
    )
    assert probe._tile_verdict([row(None, None, None, None, "no_tile")], 7) == (
        "in no tile: the last 7 channels of the file (by channel index) are in no complete tile"
    )
    # Nothing could be scored in the tiles the search leaves out: the line does not say
    # that they were.
    assert probe._tile_verdict([row(512, False, None, None, "skipped_region")], 0) == (
        "left out of the search: every covering tile lies in a skipped receiver region "
        "(band L); no covering tile could be scored"
    )
    assert probe._tile_verdict([row(512, False, 0.25, False, "skipped_region")], 0) == (
        "left out of the search: every covering tile lies in a skipped receiver region "
        "(band L); scored anyway: best decision P=0.250000 in tile 512"
    )
    assert probe._tile_verdict([row(None, None, None, None, "skipped_region")], 7) == (
        "in no tile: the last 7 channels of the file (by channel index) are in no complete "
        "tile, and the bin lies in a skipped receiver region (band L)"
    )


def test_probe_uses_file_geometry(make_h5_observation, monkeypatch, capsys):
    import h5py  # noqa: PLC0415

    from aetherscan.config import get_config  # noqa: PLC0415

    config = get_config()
    paths = [str(make_h5_observation(f"probe_{i}.h5", n_chans=2048)) for i in range(6)]
    for path in paths:
        with h5py.File(path, "r+") as hf:
            hf["data"].attrs["nfpc"] = 512
    with h5py.File(paths[1], "r+") as hf:
        hf["data"].attrs["fch1"] += abs(hf["data"].attrs["foff"]) / 2
    geometry = location_probe.resolve_geometry(paths, config)
    assert geometry.coarse_channel_width == 512
    assert geometry.n_coarse_channels == 4

    config.inference.bandpass_method = "spline"
    monkeypatch.setattr(probe, "_load_config", lambda args: config)
    args = SimpleNamespace(
        h5_files=paths,
        frequency_mhz=[-1e6],
        traceback=False,
        plot_dir=None,
        csv=None,
        cadence_seed_key="test",
        band=None,
    )
    with pytest.raises(ValueError, match="Every requested frequency failed preprocessing"):
        probe._run(args)
    axis_line = next(
        line for line in capsys.readouterr().out.splitlines() if line.startswith("Axis:")
    )
    assert "coarse channel width=512" in axis_line


def test_probe_reports_all_missing_paths_before_reading(tmp_path):
    existing = tmp_path / "unreadable.h5"
    existing.write_bytes(b"not an HDF5 file")
    missing = [str(tmp_path / f"missing{i}.h5") for i in range(2)]
    with pytest.raises(FileNotFoundError, match=r"Observation file\(s\) not found") as exc:
        location_probe.resolve_geometry([str(existing), *missing], None)
    assert all(path in str(exc.value) for path in missing)


@pytest.mark.parametrize("stored_downsampled", [True, False])
def test_probe_scores_with_the_selected_normalization(stored_downsampled):
    # The probe follows production's path: stamps stored at the model's width are only
    # normalised; full-width stamps are downsampled first. Both must use the model's mode.
    config = get_config()
    config.data.normalization = "observation_robust_log"
    config.data.width_bin = 128
    config.data.downsample_factor = 2
    config.inference.store_downsampled_stamps = stored_downsampled
    power = np.random.default_rng(53).uniform(1, 5, (6, 16, 64)).astype(np.float32)
    power *= np.array([1, 20, 3, 70, 5, 100], dtype=np.float32)[:, None, None]
    power[0, :, 7] += 1e5
    expected, _ = normalize(config.data.normalization, power)

    stamp = power if stored_downsampled else np.repeat(power, 2, axis=-1)
    actual = location_probe.normalize_stamp(stamp, config)

    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


class TestFrequencyBin:
    def test_negative_foff_round_trip(self):
        axis = _axis(fch1=4126.0, foff=-1e-3, nchans=1000)
        absolute_bin, resolved, offset_hz = location_probe.frequency_bin(axis, 4125.5)
        assert absolute_bin == 500
        assert resolved == pytest.approx(4125.5)
        assert offset_hz == pytest.approx(0.0, abs=1e-6)

    def test_positive_foff_round_trip(self):
        axis = _axis(fch1=1100.0, foff=1e-3, nchans=1000)
        absolute_bin, resolved, _ = location_probe.frequency_bin(axis, 1100.25)
        assert absolute_bin == 250
        assert resolved == pytest.approx(1100.25)

    def test_rounds_to_nearest_bin_center(self):
        axis = _axis(fch1=1000.0, foff=1e-3, nchans=100)
        # 1000.0014 sits 1.4 bins up -> nearest center is bin 1, i.e. 400 Hz below request
        absolute_bin, resolved, offset_hz = location_probe.frequency_bin(axis, 1000.0014)
        assert absolute_bin == 1
        assert resolved == pytest.approx(1000.001)
        assert offset_hz == pytest.approx(-400.0, abs=1e-3)

    def test_out_of_range_raises_with_bin_center_span(self):
        axis = _axis(fch1=4126.0, foff=-1e-3, nchans=100)
        with pytest.raises(ValueError, match="outside the h5 bin-center range"):
            location_probe.frequency_bin(axis, 4200.0)


class TestStampBounds:
    def test_centered_when_room(self):
        start, end, clamped = location_probe._stamp_bounds(5000, 4096, 100_000)
        assert (start, end) == (5000 - 2048, 5000 - 2048 + 4096)
        assert not clamped

    def test_clamps_at_low_edge(self):
        start, end, clamped = location_probe._stamp_bounds(10, 4096, 100_000)
        assert (start, end) == (0, 4096)
        assert clamped

    def test_clamps_at_high_edge(self):
        start, end, clamped = location_probe._stamp_bounds(99_999, 4096, 100_000)
        assert (start, end) == (100_000 - 4096, 100_000)
        assert clamped

    def test_nchans_narrower_than_stamp_raises(self):
        with pytest.raises(ValueError, match="smaller than configured stamp_width"):
            location_probe._stamp_bounds(100, 4096, 1000)


class TestMaxK2InStamp:
    def test_window_start_predicate_matches_hit_indexing(self):
        # Coarse channel 2, width 1000, step 100: window j starts at 2000 + 100*j —
        # the same arithmetic preprocessing uses to place hits. Stamp [2150, 2350)
        # covers window starts 2200 and 2300 only.
        k2 = np.array([1.0, 2.0, 9.0, 4.0, 5.0], dtype=np.float64)
        value = location_probe._max_k2_in_stamp(k2, 2, 1000, 100, 2150, 2350)
        assert value == 9.0

    def test_stamp_boundary_is_half_open(self):
        k2 = np.array([1.0, 2.0, 3.0], dtype=np.float64)
        # Stamp end exactly at a window start excludes it.
        value = location_probe._max_k2_in_stamp(k2, 0, 1000, 100, 0, 100)
        assert value == 1.0

    def test_no_finite_windows_returns_nan(self):
        k2 = np.array([np.nan, np.nan], dtype=np.float64)
        assert math.isnan(location_probe._max_k2_in_stamp(k2, 0, 1000, 100, 0, 1000))


class TestValidateArgs:
    def _parse(self, argv: list[str]):
        parser = probe.build_parser()
        args = parser.parse_args(argv)
        probe._validate_args(parser, args)
        return args

    _BASE = [
        "--frequency-mhz",
        "1400.0",
        "--encoder-path",
        "e.keras",
        "--rf-path",
        "rf.joblib",
        "--config-path",
        "c.json",
    ]

    def test_catalog_requires_target_and_band(self):
        with pytest.raises(SystemExit):
            self._parse(["--catalog", "cat.csv", *self._BASE])

    def test_h5_files_reject_catalog_filters(self):
        with pytest.raises(SystemExit):
            self._parse(["--h5-files", *(["x.h5"] * 6), "--target", "T", *self._BASE])

    def test_negative_seed_rejected(self):
        with pytest.raises(SystemExit):
            self._parse(["--h5-files", *(["x.h5"] * 6), "--seed", "-1", *self._BASE])

    def test_valid_h5_invocation_parses(self):
        args = self._parse(
            ["--h5-files", *(["x.h5"] * 6), "--frequency-mhz", "1500.5", *self._BASE]
        )
        # action="extend" accumulates repeated flags in argv order.
        assert args.frequency_mhz == [1500.5, 1400.0]
        assert args.cadence_seed_key is None

    def test_cadence_seed_override_is_deprecated(self, capsys):
        self._parse(["--h5-files", *(["x.h5"] * 6), "--cadence-seed-key", "8", *self._BASE])
        assert "deprecated and ignored" in capsys.readouterr().err


class TestCatalogKeyMap:
    class _Group:
        def __init__(self, key):
            self.key = key

    def test_normalizes_column_names(self):
        key_map = probe._catalog_key_map(
            self._Group(("NGC1172", "AGBT21B_999_01", "C")),
            ["Target", " Session", "BAND"],
        )
        assert key_map == {
            "target": "NGC1172",
            "session": "AGBT21B_999_01",
            "band": "C",
        }

    def test_column_key_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            probe._catalog_key_map(self._Group(("a", "b")), ["Target"])


def test_catalog_resolves_a_node_qualified_cadence(make_inference_csv):
    key = {"Target": "T", "Session": "S", "Band": "C", "Cadence ID": "44740", "Frequency": "5063"}
    wanted = [f"/data/blc46_guppi_{scan}.h5" for scan in range(6)]
    other = [f"/data/blc26_guppi_{scan}.h5" for scan in range(6)]
    paths = [path for scan in zip(other, wanted, strict=True) for path in scan]
    catalog = make_inference_csv("probe_nodes.csv", groups=[(key, paths)])
    args = SimpleNamespace(
        catalog=str(catalog), target="T", band="C", session="S", cadence_id="44740-blc46"
    )

    assert probe._resolve_catalog(args, get_config()) == wanted


class TestCsvRowContract:
    def test_error_row_serializes_without_scores(self):
        result = location_probe.ProbeResult(
            requested_frequency_mhz=7499.0,
            resolved_frequency_mhz=float("nan"),
            frequency_offset_hz=float("nan"),
            absolute_bin=-1,
            coarse_channel=-1,
            bin_in_coarse=-1,
            stamp_start_bin=-1,
            stamp_end_bin=-1,
            stamp_clamped=False,
            on_max_k2=[float("nan")] * 3,
            ed_max_k2=float("nan"),
            ed_would_propose=False,
            normalized_stamp=None,
            status="error",
            error="boom",
        )

        row = probe._csv_row(result, self._context())
        assert row["status"] == "error"
        assert row["error"] == "boom"
        assert row["requested_frequency_mhz"] == 7499.0
        assert math.isnan(row["mc_mean"])
        # Sentinel rows (no bins computed) blank every boolean and the scoring mode —
        # a default False must never be aggregatable as a real verdict.
        for key in ("stamp_clamped", "ed_would_propose", "screen_pass", "mc_pass"):
            assert row[key] == ""
        assert row["mc_scoring_mode"] == ""
        # The proposal diagnostics ride along as honest sentinels, not blanks.
        assert math.isnan(row["ed_proposal_max_k2"])
        assert row["ed_proposal_scan_lo_exclusive"] == -1
        assert row["ed_proposal_scan_hi_inclusive"] == -1

    def test_partial_row_keeps_computed_ed_fields(self):
        result = location_probe.ProbeResult(
            requested_frequency_mhz=1400.0,
            resolved_frequency_mhz=1400.0,
            frequency_offset_hz=0.0,
            absolute_bin=1234,
            coarse_channel=1,
            bin_in_coarse=234,
            stamp_start_bin=0,
            stamp_end_bin=4096,
            stamp_clamped=True,
            on_max_k2=[3000.0, 2500.0, 2900.0],
            ed_max_k2=3000.0,
            ed_would_propose=True,
            normalized_stamp=None,
            status="error",
            error="stamp failed the production validity filter",
            proposal_max_k2=3050.0,
            proposal_scan_lo_exclusive=1234 - 2048 - 2048,
            proposal_scan_hi_inclusive=1234 + 2048 + 2048,
        )
        row = probe._csv_row(result, self._context())
        # Stamp-stage failures keep the diagnostics that DID run...
        assert row["ed_would_propose"] is True
        assert row["stamp_clamped"] is True
        assert row["ed_max_k2"] == 3000.0
        assert row["ed_proposal_max_k2"] == 3050.0
        assert row["ed_proposal_scan_lo_exclusive"] == 1234 - 2048 - 2048
        assert row["ed_proposal_scan_hi_inclusive"] == 1234 + 2048 + 2048
        # ...and blank only the gates that never ran.
        assert row["screen_pass"] == ""
        assert row["mc_pass"] == ""

    def test_ok_row_keeps_real_booleans(self):
        result = location_probe.ProbeResult(
            requested_frequency_mhz=1400.0,
            resolved_frequency_mhz=1400.0,
            frequency_offset_hz=0.0,
            absolute_bin=1234,
            coarse_channel=1,
            bin_in_coarse=234,
            stamp_start_bin=0,
            stamp_end_bin=4096,
            stamp_clamped=False,
            on_max_k2=[3000.0, 2500.0, 2900.0],
            ed_max_k2=3000.0,
            ed_would_propose=True,
            normalized_stamp=None,
            screen_pass=True,
            mc_pass=False,
            proposal_max_k2=3100.0,
            proposal_scan_lo_exclusive=1234 - 2048 - 2048,
            proposal_scan_hi_inclusive=1234 + 2048 + 2048,
        )
        row = probe._csv_row(result, self._context())
        assert row["ed_would_propose"] is True
        assert row["screen_pass"] is True
        assert row["mc_pass"] is False
        assert row["mc_scoring_mode"] == "production pass-2"
        # The verdict's driving number and its scan interval are in the artifact itself.
        assert row["ed_proposal_max_k2"] == 3100.0
        assert row["ed_proposal_scan_lo_exclusive"] == 1234 - 2048 - 2048
        assert row["ed_proposal_scan_hi_inclusive"] == 1234 + 2048 + 2048

    @staticmethod
    def _context():
        return SimpleNamespace(
            config=SimpleNamespace(
                inference=SimpleNamespace(
                    stat_threshold=2048.0,
                    screening_threshold=0.5,
                    classification_threshold=0.99,
                    mc_draws=32,
                    decision_score="deterministic",
                    skip_receiver_regions=False,
                ),
                rf=SimpleNamespace(latent_variant="z_mean"),
            ),
            bandpass_method="pfb",
        )


class TestProposalScan:
    def test_bounds_widen_by_overlap(self):
        lo, hi = location_probe._proposal_scan_bounds(10_000, 4096, 2048)
        assert (lo, hi) == (10_000 - 2048 - 2048, 10_000 + 2048 + 2048)

    def test_bounds_without_overlap(self):
        lo, hi = location_probe._proposal_scan_bounds(10_000, 4096, 0)
        assert (lo, hi) == (10_000 - 2048, 10_000 + 2048)

    def test_half_openness_matches_production_coverage(self):
        # nchans huge so bounds don't bite; no overlap. Coverage for L is (L-half, L+half]:
        # a hit exactly at L-half yields stamp [L-2*half, L), which does NOT cover L.
        k2 = np.array([9.0, 5.0, 7.0], dtype=np.float64)  # window starts 0, 100, 200
        half = 50
        value = location_probe._max_k2_for_proposal(k2, 0, 1000, 100, 150, 2 * half, [0], 10_000)
        # Coverage is (100, 200]: start 100 == L-half is excluded, start 200 == L+half included.
        assert value == 7.0

    def test_out_of_bounds_placement_is_dropped(self):
        # Reviewer counterexample (M=0): L=2500, half=2048, hit at window start 1000.
        # Its only placement [ -1048, 3048 ) covers L but starts < 0 -> production drops it,
        # so the probe must NOT count it.
        k2 = np.where(np.arange(31) == 10, 9999.0, np.nan)  # window starts 0..3000 step 100
        value = location_probe._max_k2_for_proposal(
            k2, 0, 1_000_000, 100, 2500, 4096, [0], 1_000_000
        )
        assert math.isnan(value)
        # The same hit WITH overlap offsets gains an in-bounds covering placement
        # (o=+2048 -> start = 1000 + 2048 - 2048 = 1000 >= 0, covers 2500) and counts.
        value = location_probe._max_k2_for_proposal(
            k2, 0, 1_000_000, 100, 2500, 4096, [-2048, 0, 2048], 1_000_000
        )
        assert value == 9999.0

    def test_no_finite_windows_returns_nan(self):
        # Window start 100 is covering AND in bounds for L=100 (half=50); with every k2 nan
        # this pins the early-return branch (np.max would propagate nan the same way, so the
        # isfinite mask itself is pinned by the mixed-set test below).
        k2 = np.array([np.nan, np.nan], dtype=np.float64)
        assert math.isnan(
            location_probe._max_k2_for_proposal(k2, 0, 1000, 100, 100, 100, [0], 10_000)
        )

    def test_isfinite_mask_selects_only_finite_windows(self):
        # Window starts 100 and 200 are BOTH covering ((50, 250] for L=150, width 200) and
        # in bounds (>= half = 100); one is nan — the mask must pick the finite 5.0 rather
        # than letting np.max propagate the nan.
        k2 = np.array([0.0, np.nan, 5.0], dtype=np.float64)
        assert location_probe._max_k2_for_proposal(k2, 0, 1000, 100, 150, 200, [0], 10_000) == 5.0

    def test_envelope_low_edge_matches_extraction_width(self):
        # Odd width: the envelope's exclusive low bound must admit the lowest hit whose
        # o=+overlap placement covers L — L + half - stamp_width - overlap, one bin below
        # the naive L - half - overlap.
        lo, hi = location_probe._proposal_scan_bounds(100_000, 4097, 2048)
        assert lo == 100_000 + 2048 - 4097 - 2048
        assert hi == 100_000 + 2048 + 2048


class TestPrintTable:
    @staticmethod
    def _config():
        return SimpleNamespace(
            inference=SimpleNamespace(
                stat_threshold=2048.0,
                screening_threshold=0.5,
                classification_threshold=0.99,
                mc_draws=32,
                decision_score="deterministic",
            ),
            rf=SimpleNamespace(latent_variant="z_mean"),
        )

    @staticmethod
    def _result(**overrides):
        base = {
            "requested_frequency_mhz": 1400.0,
            "resolved_frequency_mhz": 1400.0,
            "frequency_offset_hz": 0.0,
            "absolute_bin": 1234,
            "coarse_channel": 1,
            "bin_in_coarse": 234,
            "stamp_start_bin": 0,
            "stamp_end_bin": 4096,
            "stamp_clamped": False,
            "on_max_k2": [3000.0, 2500.0, 2900.0],
            "ed_max_k2": 3000.0,
            "ed_would_propose": True,
            "normalized_stamp": None,
        }
        base.update(overrides)
        return location_probe.ProbeResult(**base)

    def test_clamp_marker_on_ok_row(self, capsys):
        result = self._result(
            stamp_clamped=True, screen_pass=True, mc_mean=0.995, mc_pass=True, is_candidate=True
        )
        probe._print_table([result], self._config())
        out = capsys.readouterr().out
        assert "(clamped)" in out
        assert "[stamp clamped off-center at a band edge]" in out
        assert "candidate" in out

    def test_clamp_marker_on_partial_row(self, capsys):
        result = self._result(
            stamp_clamped=True,
            status="error",
            error="ValueError: stamp failed the production validity filter",
        )
        probe._print_table([result], self._config())
        out = capsys.readouterr().out
        assert "(clamped)" in out
        assert "stamp stage failed" in out
        assert "ED would propose" in out

    def test_sentinel_row_verdict(self, capsys):
        result = self._result(
            absolute_bin=-1,
            coarse_channel=-1,
            bin_in_coarse=-1,
            status="error",
            error="ValueError: outside the h5 bin-center range",
        )
        probe._print_table([result], self._config())
        out = capsys.readouterr().out
        assert "preprocessing failed" in out
        assert "ERROR" in out


@pytest.mark.parametrize("rule", ["deterministic", "mc_mean"])
def test_probe_matches_pipeline_for_same_stamp(tmp_path, rule):
    from aetherscan.config import get_config  # noqa: PLC0415
    from aetherscan.inference import InferencePipeline, ReferenceCloudReservoir  # noqa: PLC0415
    from aetherscan.seeding import cadence_content_key  # noqa: PLC0415

    config = get_config()
    config.inference.decision_score = rule
    config.beta_vae.latent_dim = 1
    pipeline = InferencePipeline.__new__(InferencePipeline)
    pipeline.config = config
    pipeline.num_observations, pipeline.latent_dim = 6, 1
    pipeline.encoder = object()
    pipeline.calibrator = None
    pipeline._reference_reservoir = ReferenceCloudReservoir(0)
    pipeline._write_inference_results = lambda **kwargs: int(kwargs["predictions"].sum())
    pipeline._distributed_encode = lambda x, **_: (
        x.reshape(-1, 1),
        np.full_like(x.reshape(-1, 1), -2),
    )

    def predict(features):
        p = np.clip(0.95 + features[:, 0].astype(np.float64) * 0.08, 0, 1)
        return np.column_stack([1 - p, p])

    pipeline.rf_model = SimpleNamespace(model=SimpleNamespace(predict_proba=predict))
    x = np.repeat(np.array([[-8.0], [0.6], [0.9]], dtype=np.float32), 6, axis=1)
    paths = [f"obs{i}.h5" for i in range(6)]
    results = pipeline.run_inference(
        x,
        str(tmp_path / "stamps.npy"),
        cadence_key=cadence_content_key(paths),
        stamp_starts=[23, 71, 120],
    )
    location = TestPrintTable._result(normalized_stamp=x[1], stamp_start_bin=71, absolute_bin=99)
    assets = location_probe.ScoringAssets(pipeline, pipeline.rf_model, None)
    location_probe.score_locations([location], assets, config, paths)
    assert location.decision_probability == results["proba_true"][1]
    assert location.screening_probability == results["screening_probas"][1]
    assert location.mc_mean == results["mc_mean"][1]
    assert location.mc_std == results["mc_std"][1]
    assert location.is_candidate == bool(results["predictions"][1])
    below = TestPrintTable._result(normalized_stamp=x[0], stamp_start_bin=23)
    together = TestPrintTable._result(normalized_stamp=x[1], stamp_start_bin=71, absolute_bin=99)
    location_probe.score_locations([below, together], assets, config, paths)
    for field in (
        "raw_rf_probability",
        "screening_probability",
        "mc_mean",
        "mc_std",
        "decision_probability",
        "is_candidate",
    ):
        assert getattr(together, field) == getattr(location, field)
    assert not below.screen_pass and not below.is_candidate
    assert np.isnan(results["mc_mean"][0]) and np.isnan(results["mc_std"][0])
    assert np.isfinite(below.mc_mean) and np.isfinite(below.mc_std)
    ctx = SimpleNamespace(config=config, bandpass_method="spline")
    assert probe._csv_row(below, ctx)["mc_scoring_mode"] == "forced below screen"
    config.inference.screening_threshold = 0.0
    sampled = pipeline.run_inference(
        x,
        str(tmp_path / "stamps.npy"),
        cadence_key=cadence_content_key(paths),
        stamp_starts=[23, 71, 120],
    )
    assert below.mc_mean == sampled["mc_mean"][0]
    assert below.mc_std == sampled["mc_std"][0]


@pytest.mark.parametrize("power", [0.0, -1.0])
def test_probe_rejects_invalid_stored_downsampled_power(power):
    config = get_config()
    config.inference.store_downsampled_stamps = True
    stamp = np.zeros((6, 16, 512), dtype=np.float32)
    if power < 0:
        stamp.fill(1)
        stamp[0, 0, 0] = power
    with pytest.raises(ValueError, match="production log-normalization validation"):
        location_probe.normalize_stamp(stamp, config)
