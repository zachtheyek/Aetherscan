from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

# The benchmark is a script, not a package: load it from its file, as the other benchmark tests
# do. The suite runs under bare `pytest`, where the repository root is not importable.
_BENCH_PATH = Path(__file__).resolve().parents[2] / "benchmarks" / "bench_track_vetting.py"
_bench = sys.modules.get("bench_track_vetting")
if _bench is None:
    _spec = importlib.util.spec_from_file_location("bench_track_vetting", _BENCH_PATH)
    _bench = importlib.util.module_from_spec(_spec)
    sys.modules["bench_track_vetting"] = _bench
    _spec.loader.exec_module(_bench)
ROUND4 = _bench.ROUND4
published_tables = _bench.published_tables
round4_class = _bench.round4_class


def test_round4_classes():
    assert all(round4_class(name) for name in ROUND4)
    with pytest.raises(KeyError):
        round4_class("unregistered_r0")


@pytest.mark.parametrize(
    ("scenario", "expected"),
    [("clean_r0", 284500), ("notch_10_half3_r0.1", 622500), ("comb_2_e3_d3_off_r0.1", 710500)],
)
def test_published_round4_seed_starts(scenario, expected):
    assert _bench._seed_start(scenario, events=500, seed=500) == expected


@pytest.mark.parametrize("events", [500, 1999, 2000, 2001, 10000])
def test_seed_blocks_are_disjoint(events):
    names = (*_bench.SCENARIOS, *_bench.COUNTERPARTS, *_bench.NEW)
    starts = sorted(_bench._seed_start(name, events=events, seed=500) for name in names)
    assert all(a + events <= b for a, b in zip(starts[:-1], starts[1:], strict=True))


def test_tables_use_event_and_limit_denominators():
    def row(name, n, detections, costly, missed, limits):
        def count(value):
            return {"count": value, "total": n}

        coverage = {"pooled_dependent_below_total": {"all": [missed, limits]}}
        return {
            "scenario": name,
            "events": n,
            "tiers": {
                "on_only": count(costly),
                "off_counterpart": count(detections),
                "on_only_incomplete": count(n - costly - detections),
                "no_track": count(0),
            },
            "clutter_gate_clear": count(n),
            "on_only_with_limit_below_truth": count(costly),
            "limit_miscoverage": coverage,
            "gate_clear_limit_miscoverage": coverage,
            "seconds_per_event": 1,
        }

    a = row("clean_r0.1", 10, 4, 2, 6, 30)
    b = row("clean_r0.2", 40, 30, 1, 4, 100)
    tables = published_tables([a, b])
    assert "| clean | 2 | 68.0% (34/50) | 40.0% (4/10)" in tables
    assert "| 7.7% (10/130) | 20.0% (6/30) |" in tables
    assert "| 6.0% (3/50) | 20.0% (2/10) | clean_r0.1 |" in tables
    assert "| 7.7% (10/130) | 4.0% (4/100) |" in tables
    assert "| n/a |" in published_tables([a])
    # Classes in natural order, and no scenario named where no cell has a costly event.
    c = row("notch_5_half20_r0.1", 10, 4, 0, 6, 30)
    d = row("notch_5_half3_r0.1", 10, 4, 0, 6, 30)
    ordered = published_tables([c, d])
    assert ordered.index("| notch, half-width 3 |") < ordered.index("| notch, half-width 20 |")
    assert "| notch, half-width 3 | 1 | 0.0% (0/10) | 0.0% (0/10) | — |" in ordered


@pytest.mark.parametrize("scenario", ["clean_r0.1", "comb_2_e2_d3_off_r0.1"])
def test_tables_show_unavailable_historical_coverage(scenario):
    coverage = _bench._coverage([{"off_power_measurements": [{}]}])
    assert isinstance(coverage, str)
    row = {
        "scenario": scenario,
        "events": 1,
        "tiers": {
            "on_only": {"count": 0, "total": 1},
            "on_only_incomplete": {"count": 1, "total": 1},
            "off_counterpart": {"count": 0, "total": 1},
            "no_track": {"count": 0, "total": 1},
        },
        "clutter_gate_clear": {"count": 1, "total": 1},
        "on_only_with_limit_below_truth": {"count": 0, "total": 1},
        "limit_miscoverage": coverage,
        "gate_clear_limit_miscoverage": coverage,
        "seconds_per_event": 1,
    }
    tables = published_tables([row])
    assert f"| {scenario} | 1 | 0 | 1 | 0 | 0 | n/a | 1 | n/a |" in tables
    if scenario.startswith("comb"):
        assert "| All combs, remaining cadences (limits) | n/a | n/a | n/a |" in tables
        # A historical cell next to a measured one: the pooled comb line is unavailable too.
        measured = {"pooled_dependent_below_total": {"all": [1, 3]}}
        other = row | {"limit_miscoverage": measured, "gate_clear_limit_miscoverage": measured}
        mixed = published_tables([row, other | {"scenario": "comb_2_e3_d8_off_r0.1"}])
        assert "| All combs, clear cadences (limits) | n/a | n/a | n/a |" in mixed
