from __future__ import annotations

import pytest

from benchmarks.bench_track_vetting import ROUND4, published_tables, round4_class


def test_round4_classes():
    assert all(round4_class(name) for name in ROUND4)
    with pytest.raises(KeyError):
        round4_class("unregistered_r0")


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
