from __future__ import annotations

import importlib.util
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from aetherscan import track_vetting as tv
from aetherscan.signal_model import SignalParams, StampGeometry, add_signal

# The benchmark is a script, not a package: load it from its file, as the other benchmark tests
# do. The suite runs under bare `pytest`, where the repository root is not importable.
_BENCH_PATH = Path(__file__).resolve().parents[2] / "benchmarks" / "bench_track_vetting.py"
_bench = sys.modules.get("bench_track_vetting")
if _bench is None:
    _spec = importlib.util.spec_from_file_location("bench_track_vetting", _BENCH_PATH)
    _bench = importlib.util.module_from_spec(_spec)
    sys.modules["bench_track_vetting"] = _bench
    _spec.loader.exec_module(_bench)
SKY = _bench.SKY
_counterpart_summary = _bench._counterpart_summary
background = _bench.background
geometry = _bench.geometry
render = _bench.render
run_event = _bench.run_event
scenario_summary = _bench.scenario_summary

_ON = (0, 2, 4)
_OFF = (1, 3, 5)


def _run(geom, data, params=tv.VettingParams(), search=129, **kwargs):  # noqa: B008
    center = geom.n_chan // 2
    lo = center - search // 2
    return tv.vet_event(data, geom, SKY - center * geom.df_hz, (lo, lo + search), params, **kwargs)


def _small(widths=(1, 2)):
    # Stationary fixtures need only the zero drift row. Same width standardisation, tile fit,
    # independent shifts and matched aperture as the default configuration.
    return tv.VettingParams(max_drift_hz_s=0, widths=widths, max_passes=2)


def _event(
    seed, snr=30, width=1, scenario="noise", amp=(1, 0, 1, 0, 1, 0), params=None, channels=4096
):
    geom = geometry(channels)
    noise, gains = background(geom, np.random.default_rng(seed), scenario)
    template = np.zeros_like(noise)
    if snr:
        render(template, geom, snr, width, amplitude=amp)
    result = _run(geom, (noise + template) * gains, params or _small())
    return result, geom, template


def test_noise_stops_after_one_pass():
    geom = geometry(8192)
    noise, gains = background(geom, np.random.default_rng(318), "noise")
    result = _run(geom, noise * gains, replace(_small(), max_drift_hz_s=0.04), search=129)
    assert result.tier == "no_track"
    assert result.tracks == ()
    assert {seed.observation for seed in result.strongest_excess} == set(_ON)
    assert result.method_version == 5 and result.n_passes == 1


@pytest.mark.parametrize(("drift", "width"), [(0, 1), (0.03, 30)])
def test_native_on_only(drift, width):
    geom = geometry(16384)
    noise, gains = background(geom, np.random.default_rng(217), "noise")
    render(noise, geom, 10, width, drift)
    params = tv.VettingParams(max_drift_hz_s=0.05, widths=(1, 2, 4, 8, 16), max_passes=1)
    result = _run(geom, noise * gains, params)
    assert len(result.tracks) == 1
    track = result.tracks[0]
    assert track.off_status == "absent"
    assert len(track.mean_on_observations) == 3
    sensitive = all(
        track.observations[k].upper_limit_thermal <= params.limit_gate
        and track.observations[k].surroundings_to_thermal <= params.clutter_gate
        for k in _OFF
    )
    assert track.tier == (
        "on_only" if track.max_off_upper_limit < 1 and sensitive else "on_only_incomplete"
    )
    assert track.frequency_hz == pytest.approx(SKY, abs=geom.df_hz)
    assert track.drift_hz_s == pytest.approx(drift, abs=2 * geom.df_hz / (geom.n_rows * geom.dt_s))
    assert track.max_off_upper_limit > 0
    if track.max_off_upper_limit >= 1:
        assert any("upper limit" in reason for reason in track.reasons)


@pytest.mark.parametrize("off", [(0.15, 0.15, 0.15), (0.30, 0, 0)])
def test_counterparts(off):
    result, _, _ = _event(217, snr=60, amp=(1, off[0], 1, off[1], 1, off[2]))
    track = result.tracks[0]
    assert track.tier == "off_counterpart"
    for k, truth in zip(_OFF, off, strict=True):
        obs = track.observations[k]
        assert obs.power_ratio == pytest.approx(truth, abs=3 * obs.power_ratio_error)


def test_joint_and_single_splits():
    p = tv.VettingParams()
    t = tv._Test
    windows = {0: t(p=0.007, chance=0.01), 1: t(p=0.98, chance=0.8)}
    empty = t(p=0.5, chance=0.4)
    singles = dict.fromkeys(windows, empty)
    joint = t(p=0.001, chance=0.01)
    status, decisions, individual, _ = tv._off_status(windows, singles, p, (joint, empty))
    assert (status, decisions, individual) == ("present", ("joint",), {0: "marginal", 1: "absent"})
    assert tv._off_status(windows, singles, p, (replace(joint, chance=0.1), empty))[0] == "present"
    assert tv._off_status(windows, singles, p, (replace(joint, p=0.02), empty))[0] == "marginal"
    # With three OFFs, both levels are family levels divided by eight.
    three = dict.fromkeys((1, 3, 5), empty)
    for low_p, expected in ((0.02, "absent"), (0.005, "marginal")):
        low = replace(empty, absence_p=low_p)
        assert tv._off_status(three, three, p, (empty, low))[0] == expected
    # With two OFFs the divisor is six. With one OFF only its two tests count.
    assert (
        tv._off_status({0: empty}, {0: t(p=0.5, chance=0.5, absence_p=0.001)}, p, (t(), t()))[0]
        == "marginal"
    )
    signal = t(p=0.002, chance=0.01)
    assert tv._off_status(windows, {0: signal, 1: empty}, p, (empty, empty))[0] == "marginal"
    assert tv._off_status({0: empty}, {0: signal}, p, (t(), t()))[:3] == (
        "present",
        ("single_fixed",),
        {0: "present"},
    )
    assert tv._off_status(windows, {0: t(), 1: empty}, p, (empty, empty))[2][0] == "marginal"
    assert tv._off_status(windows, {0: empty, 1: t()}, p, (empty, empty))[2][1] == "undetermined"


@pytest.mark.parametrize("missing", _ON)
def test_two_members(missing):
    amp = tuple(float(k in _ON and k != missing) for k in range(6))
    result, _, _ = _event(218 if missing == 0 else 217, amp=amp, channels=8192)
    assert len(result.tracks) == 1
    track = result.tracks[0]
    # Two members preclude on_only. An individually or jointly significant
    # OFF still establishes a counterpart under the family's decision rule.
    assert result.tier == (
        "off_counterpart" if track.off_status == "present" else "on_only_incomplete"
    )
    assert track.observations[missing].status == "not_confirmed"
    for k in set(_ON) - {missing}:
        assert track.observations[k].status in ("seed", "confirmed")
    obs = track.observations[1]
    mean_on = np.mean([track.observations[k].power for k in _ON if k != missing])
    assert obs.power_ratio == pytest.approx(obs.power / mean_on)
    assert obs.upper_limit >= max(0, obs.power_ratio) and obs.reference_spread_sigma >= 0


def test_noise_seed_can_anchor_two_real_members():
    result, _, _ = _event(220, amp=(0, 0, 1, 0, 1, 0), channels=8192)
    track = result.tracks[0]
    assert [track.observations[k].status for k in _ON] == ["seed", "confirmed", "confirmed"]
    assert track.observations[0].power < 0.15 * track.observations[2].power


def test_single_on_no_track():
    result, _, _ = _event(217, snr=50, amp=(1, 0, 0, 0, 0, 0), channels=16384)
    assert result.tier == "no_track"
    assert len(result.strongest_excess) == 3


@pytest.mark.parametrize(
    ("search", "drift", "interference"),
    [(41, 0.025, (1,) * 6), (257, 0.025, (1,) * 6), (257, 0, (1,) * 6), (257, 0, (1, 0) * 3)],
)
def test_takeover(search, drift, interference):
    # The stronger line is just outside the narrow search but reachable by a projected seed.
    geom = geometry(8192)
    data, gains = background(geom, np.random.default_rng(217 if drift else 218), "noise")
    render(data, geom, 24 if drift else 30, 1, drift=drift)
    render(data, geom, 150, 1, channel=geom.n_chan // 2 + 36, amplitude=interference)
    p = replace(_small((1, 2, 4)), max_drift_hz_s=0.085)
    result = _run(geom, data * gains, p, search)
    first, second = result.tracks[:2]
    assert first.frequency_hz == pytest.approx(SKY + 36 * geom.df_hz, abs=2 * geom.df_hz)
    assert second.frequency_hz == pytest.approx(SKY, abs=2 * geom.df_hz)
    if any(interference[k] for k in _OFF):
        assert first.tier == "off_counterpart"
    else:
        assert first.off_status != "present" and first.tier in ("on_only", "on_only_incomplete")
    assert [first.in_search, second.in_search] == [search == 257, True]
    assert second.tier == result.tier == "on_only"


def test_tile_footprints_and_exclusion():
    p = _small()
    panel = _panel(np.zeros((16, 4096)))
    shifts = tv._shifts(np.arange(-3, 4), panel)
    left, right, stride = tv._footprint(shifts, 5, 4)
    assert stride == 16
    assert np.all(stride + left >= right)
    tiles, _ = tv._tiles(panel, 2048, 5, shifts, 4, p)
    assert np.all(np.abs(tiles - 2048) - 5 > p.exclusion_channels + 5 + 4)
    assert len(tiles) <= p.max_tiles


def test_orientation_and_precision():
    geom = geometry(4096)
    params = _small((1, 2, 4, 8, 16))
    for i in range(2):
        data, gains = background(geom, np.random.default_rng(118 + i), "noise")
        render(data, geom, 30, 1 if i % 2 else 30)
        cadence = data * gains
        asc = _run(geom, cadence, params)
        rev = tv.vet_event(
            cadence[..., ::-1],
            replace(geom, df_hz=-geom.df_hz),
            (SKY - geom.n_chan // 2 * geom.df_hz) + (geom.n_chan - 1) * geom.df_hz,
            (geom.n_chan // 2 - 65, geom.n_chan // 2 + 64),
            params,
        )
        assert asc.to_dict() == rev.to_dict()
        assert json.loads(json.dumps(asc.to_dict(), allow_nan=False)) == asc.to_dict()
        assert _run(geom, cadence.astype(np.float32), params).tier == asc.tier


def test_damage_and_mask():
    geom = geometry(8192)
    data, gains = background(geom, np.random.default_rng(217), "noise")
    render(data, geom, 35, 1)
    data[2, 3] = 0
    data[0, :, :2000] = 0
    result = _run(geom, data * gains, _small())
    assert result.tier in ("on_only", "on_only_incomplete")
    assert [result.tracks[0].observations[k].status for k in _ON].count("absent") == 0
    assert (
        "Observation 1 (ON): 2000 unusable channels "
        "(including 2000 with a time mean that is not positive)." in result.reasons
    )
    assert "Unusable rows (1-based): 4" in " ".join(result.reasons)
    data[2, 6:12] = 0
    result = _run(geom, data * gains, _small())
    track = result.tracks[0]
    # Losing an ON precludes on_only. A valid OFF rejection still takes precedence.
    assert track.tier == (
        "off_counterpart" if track.off_status == "present" else "on_only_incomplete"
    )
    assert track.observations[2].status == "unusable"
    mask = np.zeros(geom.n_chan, dtype=bool)
    mask[geom.n_chan // 2] = True
    # Mask the confirmed line itself, then a neighbouring channel only. In the
    # latter case the seed survives but its confirmation window cannot run.
    hidden = _run(geom, data * gains, _small(), masked_channels=mask)
    assert hidden.tier in ("no_track", "on_only_incomplete")
    mask = np.roll(mask, 1)
    masked = _run(
        geom, data * gains, _small(), masked_channels=mask, candidate=tv.Candidate(SKY, geom.df_hz)
    )
    assert masked.tier == "on_only_incomplete"
    track = masked.tracks[masked.matched_track]
    assert track.off_status == "undetermined" and any("missing" in r for r in track.reasons)


def _time_mean(samples):
    ordered = np.sort(samples, axis=0)
    k = len(samples) // 4
    low, high = ordered[k], ordered[-k - 1]
    fence = 1.5 * (high - low)
    return np.clip(samples, low - fence, high + fence).mean(axis=0)


def test_nearest_reference_is_disjoint_from_rings_and_aperture():
    for w in tv.VettingParams().widths:
        matched = max(tv._matched(tv.VettingParams().widths, w))
        gap, _, near, inner = tv._reference_geometry(w, matched)
        assert near >= matched and near + inner <= gap
        fast_gap, _, fast_near, fast_inner = tv._reference_geometry(w, matched, 16.2)
        assert fast_near >= matched + 16.2 and fast_near + fast_inner <= fast_gap
    p = _small((1,))
    raw = np.random.default_rng(3401).normal(size=(16, 2048))
    c = 1024
    raw[:, c] += 1
    original = tv._aperture(_panel(raw), c, 0, 1, p, 1, 0)
    raw[:, c - 6 : c - 1] += 2
    raw[:, c + 2 : c + 7] += 2
    wings = tv._aperture(_panel(raw), c, 0, 1, p, 1, 0)
    assert abs(wings.power - original.power) < 0.1 * original.error
    assert wings.test.cell.z < wings.power - 1
    assert wings.spread > original.spread
    test = tv._window(_panel(raw), c, 0, 0, 0, (1,), 0, p)
    assert test.absence_stat > test.cell.z and test.absence_p < test.p


def test_transient_rows_have_bounded_influence():
    rng = np.random.default_rng(40112)
    clean = rng.normal(size=(16, 32))
    valid = np.ones(clean.shape, bool)
    valid[0, 1::2] = False
    contaminated = clean.copy()
    contaminated[1:4] += 1e3
    first = tv._collapse(contaminated, valid)
    contaminated[1:4] += 1e6
    np.testing.assert_allclose(tv._collapse(contaminated, valid), first)


def test_row_normalisation_and_count():
    rng = np.random.default_rng(536)
    p = _small((1,))
    rms = np.linspace(0.06, 0.22, 16)
    raw = 1 + (rng.gamma(51, 1 / 51, (16, 4096)) - 1) * rms[:, None] * math.sqrt(51)
    raw[3] = 0
    panel = tv._flatten(raw, np.zeros(raw.shape[1], dtype=bool), p)
    assert len(panel.rows) == 15
    assert np.std(panel.z[0]) == pytest.approx(np.std(panel.z[-1]), rel=0.18)
    assert abs(panel.r[0].mean()) < 0.002
    samples, valid, _ = tv._aligned(panel, np.zeros(len(panel.rows), dtype=int), 0, 20)
    expected = (1 + panel.r[panel.rows, :20]) * panel.bandpass[:20]
    np.testing.assert_allclose(tv._collapse(samples, valid), _time_mean(expected))


def test_aperture_background_and_scatter():
    rng = np.random.default_rng(42)
    raw = 2 + rng.normal(size=(16, 4096)) + rng.normal(scale=0.25, size=4096)
    panel = _panel(raw)
    p = _small()
    measured = tv._aperture(panel, 2048, 0, 2, p, 2, 0)
    # The injected channel offsets make a single local level random. Translation
    # equivariance pins its response to a known flat pedestal on the same data.
    without = tv._aperture(_panel(raw - 2), 2048, 0, 2, p, 2, 0)
    assert measured.background - without.background == pytest.approx(4)
    assert measured.power + measured.background == pytest.approx(
        _time_mean(raw[:, 2048:2050]).sum()
    )
    assert measured.spread <= (measured.limit_power - measured.test.cell.z) / measured.error + 1e-12
    assert measured.limit_error >= measured.error
    assert measured.test.cell.z <= measured.power <= measured.limit_power
    for missing, fraction, ok in ((4, 0.75, True), (5, 11 / 16, False)):
        panel.rows = np.arange(16 - missing)
        obs = tv._aperture(panel, 2048, 0, 2, p, 2, 0)
        assert obs.fraction == fraction and (obs.power is not None) == ok


def _panel(values):
    return tv._Panel(
        values.copy(),
        values.copy(),
        np.arange(values.shape[0]),
        np.ones(values.shape[1], bool),
        np.zeros_like(values, dtype=bool),
        (),
    )


def test_peel_unconfirmed():
    geom = geometry(8192)
    data, gains = background(geom, np.random.default_rng(739), "noise")
    render(data, geom, 22, 1)
    for k, shift in zip(_ON, (-45, -20, 45), strict=True):
        amp = tuple(float(j == k) for j in range(6))
        render(data, geom, 80, 1, channel=4096 + shift, amplitude=amp)
    r = _run(geom, data * gains, _small())
    assert r.n_passes == 2 and r.tier == "on_only"


@pytest.mark.parametrize("signal", [True, False])
def test_dropout(signal):
    geom = geometry(8192)
    noise, gains = background(geom, np.random.default_rng(218), "noise")
    render(noise, geom, 30, 1, amplitude=(1, 0, 1, 0, 1, int(signal)))
    data = noise * gains
    data[5, :, :3496] = 0
    data[5, :, 4696:] = 0
    t = _run(geom, data, _small()).tracks[0]
    assert t.tier == ("off_counterpart" if signal else "on_only_incomplete")
    assert t.observations[5].p_value is None and t.observations[5].upper_limit is not None
    assert any("6 OFF window" in r for r in t.reasons)
    if signal:
        assert "single_fixed" in t.decision_tests and t.observations[5].status == "present"


def test_candidate_with_two_families():
    geom = geometry(8192)
    noise, gains = background(geom, np.random.default_rng(217), "noise")
    render(noise, geom, 50, 1, amplitude=(1,) * 6)
    render(noise, geom, 35, 1, channel=4140, amplitude=(1, 0, 1, 0, 0, 0))
    data = noise * gains
    for offset, expected in (
        (None, "off_counterpart"),
        (0, "off_counterpart"),
        (44, "on_only_incomplete"),
        (-40, "no_track"),
    ):
        candidate = None if offset is None else tv.Candidate(SKY + offset * geom.df_hz, 3)
        r = _run(geom, data, _small(), candidate=candidate)
        assert {t.tier for t in r.tracks} == {"off_counterpart", "on_only_incomplete"}
        assert r.tier == expected


def test_seed_uses_own_panel(monkeypatch):
    panels = [_panel(np.full((16, 4096), x)) for x in (0.5, 1.5, 2.5)]
    calls = []

    def observe(panel, *args):
        calls.append(panel.z[0, 0])

    monkeypatch.setattr(tv, "_seed", observe)
    tv._family(
        panels,
        (0, 1, 2),
        tv._Search(np.array([-664.0, 0.0, 664.0]), (2000, 2100), 2.79, 292, 0, 0, _small()),
    )
    assert calls == [0.5, 1.5, 2.5]


def test_confirmation_pair_split_and_matched_width(monkeypatch):
    panels = [_panel(np.ones((16, 4096))) for _ in range(3)]
    p = _small((1, 2, 4, 8))
    node = tv._Cell(2048, 0, 1, 8.0)
    tested = []

    def mock_window(panel, channel, n, h, drift_slack, widths, limit, params, *args):
        tested.append(widths)
        return tv._Test(node, 0.006, 0.01, 100)

    monkeypatch.setattr(tv, "_seed", lambda *args: node)
    monkeypatch.setattr(tv, "_window", mock_window)
    context = tv._Search(np.array([-664.0, 0.0, 664.0]), (2000, 2100), 2.79, 292, 0, 0, p)
    _, best = tv._family(panels, (0, 1, 2), context)
    assert best[0][0] == 1
    assert tested == [(1, 2)] * 6
    tested.clear()
    tv._measure(panels, ("ON", "ON", "OFF"), {}, 0, {0: node, 1: node}, {}, (2,), context, SKY)
    assert tested == [(1, 2)]


def test_entry_checks():
    geom = geometry(512)
    noise = np.random.default_rng(4).gamma(51, 1 / 51, (6, 16, 512))
    for kwargs, error in (
        ({"on_observations": (0,)}, "two distinct"),
        ({"masked_channels": np.ones(512)}, "boolean"),
    ):
        with pytest.raises(ValueError, match=error):
            _run(geom, noise, **kwargs)
    with pytest.raises(ValueError, match="shape"):
        _run(geom, noise[:, :, :-1])
    with pytest.raises(ValueError, match="channels"):
        _run(geom, noise)
    with pytest.raises(ValueError, match="search"):
        tv.vet_event(noise, geom, SKY, (-1, 42))


def test_local_noise():
    rng = np.random.default_rng(500)
    raw = rng.gamma(51, 1 / 51, (16, 8192))
    band = raw[:, 3896:4296]
    band[:] = 1 + math.sqrt(2) * (band - 1)
    panel = tv._flatten(raw, np.zeros(8192, dtype=bool), _small())
    assert np.std(panel.z[:, 4050:4142]) / np.std(panel.z[:, 1000:1300]) < 1.18


def test_drift_grid_reason():
    panel = _panel(np.random.default_rng(4).normal(size=(16, 4096)))
    result = tv._window(panel, 2048, 440, 3, 2, (1,), 418, _small())
    assert result.p is None
    assert "drift grid" in result.reason


def test_fast_track_names_grid():
    geom = geometry(16384)
    raw, gains = background(geom, np.random.default_rng(217), "noise")
    render(raw, geom, 60, 1, drift=0.12)
    result = _run(geom, raw * gains, replace(_small(), max_drift_hz_s=0.04))
    notes = [*result.reasons, *(reason for track in result.tracks for reason in track.reasons)]
    assert "drift grid" in " ".join(notes)


def test_curved_tracks():
    geom = geometry(8192)
    params = tv.VettingParams(max_drift_hz_s=0.5, widths=(1, 2), max_passes=1)
    allowance = tv._EARTH_ROTATION * SKY * params.curvature_factor
    row = StampGeometry(1, 1, geom.n_chan, geom.df_hz, geom.dt_s, (0.0,))
    for factor in (0.75, 10):
        raw, gains = background(geom, np.random.default_rng(217), "noise")
        ref = geom.obs_start_s[2] + geom.dt_s * geom.n_rows / 2
        for k in _ON:
            for j in range(geom.n_rows):
                time = geom.obs_start_s[k] + (j + 0.5) * geom.dt_s - ref
                slope = factor * allowance * time
                f0 = (
                    geom.n_chan // 2 * geom.df_hz
                    + 0.5 * factor * allowance * time**2
                    - slope * geom.dt_s / 2
                )
                add_signal(
                    raw[k : k + 1, j : j + 1],
                    SignalParams(f0, slope, 1, 1, (1.0,), "test"),
                    row,
                    2.0,
                )
        result = _run(geom, raw * gains, params)
        if factor < 1:
            assert result.tracks and result.tracks[0].drift_change_hz_s2 == pytest.approx(
                factor * allowance, rel=0.3
            )
        else:
            assert all(track.drift_change_hz_s2 is None for track in result.tracks)


def test_member_aperture_uses_largest(monkeypatch):
    panels = [_panel(np.ones((16, 4096))) for _ in range(3)]
    first = tv._Cell(2048, 0, 1, 18.0)
    second = replace(first, width=4)
    seen = []

    def aperture(panel, c, n, w, params, matched_width, position_error, curvature):
        seen.append(w)
        return tv._Power(1, 0.1)

    monkeypatch.setattr(tv, "_aperture", aperture)
    monkeypatch.setattr(tv, "_window", lambda *args: tv._Test())
    context = tv._Search(
        np.array([-664.0, 0.0, 664.0]), (2000, 2100), 2.79, 292, 0, 0, _small((1, 2, 4))
    )
    tv._measure(panels, ("ON", "ON", "OFF"), {}, 0, {0: first, 1: second}, {}, (2,), context, SKY)
    assert seen == [4, 4, 4]


def test_row_gain_uses_clipped_mean():
    raw = np.random.default_rng(87).gamma(51, 1 / 51, (16, 4096))
    raw[:, 20] = 100
    good = np.ones(4096, dtype=bool)
    p = _small()
    normalized = raw / tv._bandpass(raw.mean(axis=0), good, p)
    median = np.median(normalized[0])
    robust = 1.4826 * np.median(abs(normalized[0] - median))
    gain = normalized[0, abs(normalized[0] - median) <= 4 * robust].mean()
    result = tv._flatten(raw, ~good, p)
    np.testing.assert_allclose(result.r[0], normalized[0] / gain - 1, atol=1e-12)


def test_joint_keeps_shared_noise_and_aligns_offsets():
    rng = np.random.default_rng(501)
    refs = rng.normal(size=200)
    offsets = np.arange(200)
    target = tv._Test(tv._Cell(0, 0, 1, 2), offsets=offsets, reference=refs)
    order = rng.permutation(len(refs))
    duplicate = replace(target, offsets=offsets[order], reference=refs[order])
    p = _small()
    assert tv._combine([target, tv._Test(), tv._Test()], p, True).p is None
    single = tv._combine([target], p, True)
    summed = tv._combine([target, duplicate], p, True)
    assert summed.p == pytest.approx(single.p)
    assert summed.chance == single.chance
    assert tv._combine([target, replace(target, offsets=offsets + 200)], p, True).p is None


def test_mean_on_skips_unmeasured_member():
    on = tv.ObservationVetting("ON", "confirmed", power=1, power_error=0.1)
    off = tv.ObservationVetting("OFF", "absent", power=0.2, power_error=0.02)
    records = [on, replace(on, power=None, power_error=None), off]
    result = tv._contrast(records, {0: None, 1: None}, (2,))
    assert result[2].power_ratio == 0.2
    assert result[2].upper_limit == pytest.approx(0.2 + 1.645 * math.hypot(0.02, 0.2 * 0.1))


@pytest.mark.parametrize(
    ("power", "error"), [(math.nan, 0.1), (math.inf, 0.1), (1, math.nan), (1, math.inf), (1, 0)]
)
def test_mean_on_skips_invalid_measurement(power, error):
    on = tv.ObservationVetting("ON", "confirmed", power=1, power_error=0.1)
    off = tv.ObservationVetting("OFF", "absent", power=0.2, power_error=0.02)
    records = [on, replace(on, power=power, power_error=error), off]
    result = tv._contrast(records, {0: None, 1: None}, (2,))
    assert result[2].power_ratio == 0.2
    assert result[2].upper_limit == pytest.approx(0.2 + 1.645 * math.hypot(0.02, 0.2 * 0.1))


def test_stationary_tie_and_order():
    geom = geometry(4096)
    data, gains = background(geom, np.random.default_rng(512), "noise")
    render(data, geom, 40, 1, amplitude=(1,) * 6)
    p = tv.VettingParams(max_drift_hz_s=0.012, widths=(1, 2), max_passes=1)
    result = _run(geom, data * gains, p)
    assert result.to_dict() == _run(geom, data * gains, p, on_observations=(4, 0, 2)).to_dict()
    track = result.tracks[0]
    assert all(obs.drift_hz_s == 0 for obs in track.observations)
    assert track.mean_on_observations == _ON
    for k, obs in enumerate(track.observations):
        time = geom.obs_start_s[k] + geom.n_rows * geom.dt_s / 2 - result.t_ref_s
        expected = track.frequency_hz + time * (
            track.drift_hz_s + 0.5 * (track.drift_change_hz_s2 or 0) * time
        )
        assert obs.model_frequency_hz == pytest.approx(expected, abs=1e-6)


def test_partial_aperture_channels():
    panel = _panel(np.random.default_rng(149).normal(size=(16, 2048)))
    # Width four covers columns 1023 to 1026.
    panel.usable[1023] = False
    a = tv._aperture(panel, 1024, 0, 4, _small(), 4, 0)
    assert a.power is not None and a.fraction == 0.75
    expected = _time_mean(panel.r[:, 1024:1027]).mean() * 4
    assert a.power + a.background == pytest.approx(expected)
    panel.usable[1024] = False
    a = tv._aperture(panel, 1024, 0, 4, _small(), 4, 0)
    assert a.power is None and a.fraction == 0.5 and "75%" in a.reason


def test_missing_aperture_prevents_absence(monkeypatch):
    geom = geometry(8192)
    data, gains = background(geom, np.random.default_rng(218), "noise")
    render(data, geom, 30, 1)
    original = tv._aperture
    calls = 0

    def damaged(*args):
        nonlocal calls
        calls += 1
        return tv._Power(reason="Too few usable pixels.") if calls == 6 else original(*args)

    monkeypatch.setattr(tv, "_aperture", damaged)
    t = _run(geom, data * gains, replace(_small(), max_passes=1)).tracks[0]
    assert t.observations[5].p_value is not None
    assert t.observations[5].upper_limit is None and t.tier == "on_only_incomplete"
    assert any("6 OFF model aperture" in reason for reason in t.reasons)


def test_curvature_inside_aperture():
    panel = _panel(np.random.default_rng(512).normal(size=(16, 2048)))
    phase = tv._fractions(16)
    cols = tv._round(1024 + 16 * phase**2)
    panel.r[panel.rows, cols] += 7
    power = tv._aperture(panel, 1024, 0, 1, _small(), 2, 0.1, 32)
    assert power.power + power.background == pytest.approx(_time_mean(panel.r[panel.rows, cols]))


def test_benchmark_limit_denominators_and_displaced_offsets():
    row = {
        "scenario": "coverage_3",
        "truth": {"off_power_ratios": [0.1] * 3},
        "matched_off_status": "present",
        "record": {"tier": "off_counterpart"},
        "off_power_measurements": [
            {"estimate": 0.08, "error": 0.01, "upper_limit": 0.09, "status": "present"},
            {"estimate": 0.1, "error": 0.02, "upper_limit": 0.14, "status": "absent"},
            {"estimate": None, "error": None, "upper_limit": None, "status": "undetermined"},
        ],
    }
    coverage = _counterpart_summary([row], [row])["limit_miscoverage"]
    assert coverage["pooled_dependent_below_total"] == {
        "all": [1, 2],
        "conditional_not_present": [0, 1],
    }
    indices = coverage["by_observation_1_based"]
    assert indices["2"]["all"]["rate_95ci"] == pytest.approx([1, 0.025, 1])
    assert indices["2"]["conditional_not_present"]["rate_95ci"] is None
    assert indices["4"]["conditional_not_present"]["measurable"] == 1
    assert indices["6"]["all"]["measurable"] == 0
    row["scenario"] = "near_frequency"
    row["truth"].update(offset_hz_by_off=[8.37] * 3, off_drift_hz_s=0, drift_hz_s=0)
    row["off_power_measurements"][0].update(offset_hz=8.35, drift_offset_hz_s=0.001)
    summary = _counterpart_summary([row], [row])
    assert "Not applicable" in summary["limit_miscoverage"]
    assert "off_power_ratio_by_truth" not in summary
    assert summary["recognition_95ci"][0] == 1
    assert summary["window_peaks_by_off"]["2"]["mean_peak_hz"] == 8.35


@pytest.mark.parametrize("separation", [6, 12])
def test_adjacent_stronger_family(separation):
    geom = geometry(8192)
    data, gains = background(geom, np.random.default_rng(1001), "noise")
    render(data, geom, 30, 1, amplitude=(1, 0.2) * 3)
    render(data, geom, 40, 1, channel=4096 + separation, amplitude=(1,) * 6)
    result = _run(
        geom,
        data * gains,
        tv.VettingParams(max_drift_hz_s=0.04, widths=(1, 2, 4), max_passes=3),
        candidate=tv.Candidate(SKY, 3 * geom.df_hz),
    )
    if separation == 12:
        assert result.tier == "off_counterpart"
    else:
        assert result.tier == "on_only_incomplete"
        assert result.tracks[result.matched_track].off_status == "undetermined"
        assert any("neighbouring masked track 6." in reason for reason in result.reasons)


@pytest.mark.parametrize("damage", ["mean", "limit"])
def test_on_only_requires_contrast(monkeypatch, damage):
    original = tv._aperture
    calls = 0

    def damaged(*args):
        nonlocal calls
        k = calls
        calls += 1
        power = original(*args)
        if damage == "mean" and k in _ON:
            return replace(power, power=-1.0)
        if damage == "limit" and k == 5:
            return replace(power, limit_error=4.0)
        return power

    monkeypatch.setattr(tv, "_aperture", damaged)
    result, _, _ = _event(218, params=replace(_small(), max_passes=1))
    assert result.tier == "on_only_incomplete"
    reason = " ".join(result.tracks[0].reasons)
    assert ("positive mean ON" if damage == "mean" else "6 OFF upper limit") in reason


def test_on_only_with_missing_on_clearance_controls():
    geom = geometry(8192)
    noise, gains = background(geom, np.random.default_rng(218), "noise")
    render(noise, geom, 30, 1)
    raw = noise * gains
    p = replace(_small((1,)), max_passes=1)
    assert _run(geom, raw, p).tier == "on_only"

    # Keep every third channel near the translations in one ON. The six envelope
    # levels still have support, but most translations have empty clearance.
    distance = abs(np.arange(geom.n_chan) - geom.n_chan // 2)
    masked = (distance >= 150) & (distance <= 1000) & (distance % 3 != 0)
    raw[2, :, masked] = np.nan
    result = _run(geom, raw, p)
    track = result.tracks[0]
    assert track.off_status == "absent"
    assert any("Observation 3 ON model aperture: Missing clearance" in r for r in track.reasons)
    assert result.tier == "on_only"
    assert track.mean_on_observations == _ON
    for k in _OFF:
        off = track.observations[k]
        assert math.isfinite(off.upper_limit) and off.upper_limit < 1
        assert math.isfinite(off.upper_limit_thermal) and off.upper_limit_thermal <= p.limit_gate
        assert (
            math.isfinite(off.surroundings_to_thermal)
            and off.surroundings_to_thermal <= p.clutter_gate
        )

    def check(value):
        if isinstance(value, dict):
            for item in value.values():
                check(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                check(item)
        elif isinstance(value, float):
            assert not math.isnan(value)

    check(result.to_dict())


@pytest.mark.parametrize(
    ("lost", "reason"),
    [
        # Every control lost: no scatter to judge the target by.
        (slice(1, None), "No scatter in model-aperture controls."),
        # The target itself lost, with its controls intact.
        (slice(0, 1), "Incomplete presence estimates at target or controls."),
    ],
)
def test_nan_on_aperture_cannot_establish_on_only(monkeypatch, lost, reason):
    original = tv._collapse
    translations = 0

    def collapse(samples, valid):
        nonlocal translations
        collapsed = original(samples, valid)
        if samples.shape == (16, 401, 1):
            translations += 1
            if translations == 3:
                collapsed[lost] = np.nan
        return collapsed

    monkeypatch.setattr(tv, "_collapse", collapse)
    result, _, _ = _event(218, params=replace(_small((1,)), max_passes=1), channels=8192)
    track = result.tracks[0]
    assert translations == 6 and track.off_status == "absent"
    assert result.tier == "on_only_incomplete"
    assert track.observations[2].power_error is None
    assert track.mean_on_observations == (0, 4)
    assert f"Observation 3 ON model aperture: {reason}" in track.reasons
    assert "Observation 3 ON power or positive power error unavailable." in track.reasons
    assert all(math.isfinite(track.observations[k].upper_limit) for k in _OFF)


_LIMIT = "OFF upper limit unavailable does not exclude the mean ON power."
_THERMAL = "OFF upper limit in thermal errors unavailable, control/thermal error unavailable"
_CLUTTER = "OFF surroundings_to_thermal unavailable"


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"upper_limit": math.nan}, _LIMIT),
        ({"upper_limit": None}, _LIMIT),
        ({"upper_limit_thermal": -math.inf, "control_to_thermal": math.nan}, _THERMAL),
        ({"upper_limit_thermal": None, "control_to_thermal": None}, _THERMAL),
        ({"surroundings_to_thermal": math.nan}, _CLUTTER),
        ({"surroundings_to_thermal": None}, _CLUTTER),
    ],
)
def test_nonfinite_off_gate_fails_closed(monkeypatch, changes, reason):
    p = replace(_small((1,)), max_passes=1)
    clean, _, _ = _event(218, params=p, channels=8192)
    assert clean.tier == "on_only" and not clean.tracks[0].reasons
    original = tv._contrast

    def contrast(records, members, off, powers):
        result = original(records, members, off, powers)
        result[1] = replace(result[1], **changes)  # One quantity of one OFF, ratios intact.
        return result

    monkeypatch.setattr(tv, "_contrast", contrast)
    result, _, _ = _event(218, params=p, channels=8192)
    track = result.tracks[0]
    assert track.off_status == "absent"
    assert result.tier == "on_only_incomplete"
    # The gate is the only thing that demotes, and it says which one.
    gate = p.clutter_gate if "surroundings_to_thermal" in changes else p.limit_gate
    suffix = "" if "upper_limit" in changes else f" (gate {gate:g})."
    assert track.reasons == (f"Observation 2 {reason}{suffix}",)
    assert math.isfinite(track.max_off_power_ratio) and math.isfinite(track.max_off_upper_limit)


@pytest.mark.parametrize("lost", [_OFF, (1,)])
def test_nonfinite_off_ratios_are_not_aggregated(monkeypatch, lost):
    p = replace(_small((1,)), max_passes=1)
    clean, _, _ = _event(218, params=p, channels=8192)
    ratios = {k: clean.tracks[0].observations[k].power_ratio for k in _OFF}
    original = tv._contrast

    def contrast(records, members, off, powers):
        result = original(records, members, off, powers)
        for k in lost:
            result[k] = replace(result[k], power_ratio=math.nan)
        return result

    monkeypatch.setattr(tv, "_contrast", contrast)
    result, _, _ = _event(218, params=p, channels=8192)
    track = result.tracks[0]
    kept = [ratios[k] for k in _OFF if k not in lost]
    if kept:
        # One ratio lost: the largest of the others stands, and no reason is written.
        assert track.max_off_power_ratio == max(kept) and track.reasons == ()
    else:
        assert result.tier == "on_only_incomplete" and track.max_off_power_ratio is None
        assert track.reasons == ("No OFF power ratio measured.",)


def test_infinite_thermal_error_gives_no_thermal_quantities(monkeypatch):
    monkeypatch.setattr(tv, "_thermal_error", lambda *args: math.inf)
    result, _, _ = _event(218, params=replace(_small((1,)), max_passes=1), channels=8192)
    track = result.tracks[0]
    assert result.tier == "on_only_incomplete"
    for k in _OFF:
        record = track.observations[k]
        assert record.control_to_thermal is None and record.upper_limit_thermal is None
        assert record.surroundings_to_thermal is None
        assert f"Observation {k + 1} {_THERMAL} (gate 4.5)." in track.reasons
        assert f"Observation {k + 1} {_CLUTTER} (gate 1.5)." in track.reasons


def _cadence(seed=218, channels=8192):
    geom = geometry(channels)
    noise, gains = background(geom, np.random.default_rng(seed), "noise")
    template = np.zeros_like(noise)
    render(template, geom, 30, 1, amplitude=(1, 0, 1, 0, 1, 0))
    return geom, ((noise + template) * gains).astype(np.float64)


@pytest.mark.parametrize(
    ("observation", "offsets", "factor"),
    [
        # Squares of these overflow: an OFF's surroundings, then the first ON's own track.
        (1, tuple(k for k in range(-16, 17, 2) if k), 1e160),
        (0, (0,), 1e175),
        (3, (40,), 1e300),
    ],
)
def test_samples_beyond_float32_are_missing(observation, offsets, factor):
    geom, data = _cadence()
    channels = geom.n_chan // 2 + np.array(offsets)
    huge, missing = data.copy(), data.copy()
    huge[observation][:, channels] *= factor
    missing[observation][3, channels] = np.nan  # One non-finite sample makes a channel unusable.
    p = replace(_small((1,)), max_passes=1)
    with np.errstate(over="raise"):
        results = [json.dumps(_run(geom, cadence, p).to_dict()) for cadence in (huge, missing)]
    # The same record, except that the reason says which limit excluded the channels.
    said = (
        f"{len(offsets)} unusable channels "
        f"(including {len(offsets)} with a sample above the float32 range)."
    )
    plain = f"{len(offsets)} unusable channels."
    assert said in results[0] and plain in results[1]
    assert results[0].replace(said, plain) == results[1]


def test_residual_beyond_float32_makes_its_row_unusable():
    # A small power scale with one sample that is in range but 3e68 times the level.
    geom, data = _cadence()
    data *= 1e-30
    data[1][5, geom.n_chan // 2 + 900] = 3e38
    with np.errstate(over="raise"):
        result = _run(geom, data, replace(_small((1,)), max_passes=1))
    assert "Observation 2 (OFF): Unusable rows (1-based): 6." in result.reasons
    clean = _run(geom, _cadence()[1] * 1e-30, replace(_small((1,)), max_passes=1))
    assert not any("Unusable rows" in reason for reason in clean.reasons)


@pytest.mark.parametrize(
    ("scale", "limit"),
    [
        (1e-300, "a positive time mean below the smallest normal float32 number"),
        (2e-322, "a positive time mean below the smallest normal float32 number"),
        (1e300, "a sample above the float32 range"),
        (None, "a sample above the float32 range"),
    ],
)
def test_power_scale_outside_float32_makes_an_observation_unusable(scale, limit):
    geom, data = _cadence()
    if scale is None:
        data[1] = 1e308  # Finite samples whose time mean overflows.
    else:
        data[1] *= scale
    with np.errstate(over="raise"):
        result = _run(geom, data, replace(_small((1,)), max_passes=1))
    n = geom.n_chan
    reason = (
        f"Observation 2 (OFF) unusable: all {n} channels are unusable (including {n} with {limit})"
    )
    assert reason in result.reasons
    assert result.tracks[0].observations[1].status == "unusable"
    assert result.tier == "on_only_incomplete"


def test_tiny_scale_beside_an_ordinary_channel_does_not_overflow():
    # An ON at a power scale of 1e-300 with one neighbouring channel of ordinary values:
    # dividing the neighbour by the tiny bandpass gave an error whose square overflowed.
    geom, data = _cadence()
    data[0] *= 1e-300
    data[0][:, geom.n_chan // 2 + 1] = -1.0
    data[0][0, geom.n_chan // 2 + 1] = 100.0
    p = replace(_small((1,)), max_passes=1, baseline_block=1, baseline_smooth_blocks=1)
    with np.errstate(over="raise"):
        result = _run(geom, data, p)
    assert any(reason.startswith("Observation 1 (ON) unusable:") for reason in result.reasons)


def test_slice_reach_that_is_not_finite_is_refused():
    geom, data = _cadence()

    def starting(step):
        return replace(geom, obs_start_s=tuple(k * step for k in range(6)))

    cases = (
        (geom, {"max_drift_hz_s": 1e308}),  # The drift term alone.
        # The curvature term, far past the ceiling.
        (starting(1e8), {"curvature_factor": 1e308}),
        (starting(1e155), {}),  # The observation times alone, overflowing in max_time**2.
    )
    for cadence_geometry, changes in cases:
        with pytest.raises(ValueError, match="slice reach is finite"):
            _run(cadence_geometry, data, replace(_small((1,)), **changes))


def test_unusable_channel_reason_names_three_kinds():
    geom, data = _cadence()
    raw = data[1].copy()
    masked = np.zeros(geom.n_chan, dtype=bool)
    c = 5000
    raw[2, c] = -1e300  # A negative sample beyond the range.
    raw[:, c + 1] = 0.0  # A zeroed channel.
    # Beyond the sample range with a tiny positive mean: counted once, as a sample above it.
    raw[:, c + 2] = 1e-300
    raw[0, c + 2], raw[1, c + 2] = 1e300, -1e300
    raw[3, c + 3] = np.inf  # Not finite: in the total only.
    raw[4, c + 4] = np.nan
    raw[:, c + 5] = 1e300  # Masked channels of each kind: in the total only.
    raw[:, c + 6] = 0.0
    raw[:, c + 7] = 1e-300
    masked[c + 5 : c + 8] = True
    raw[:, c + 8] = 1e-300  # Positive, below the floor.
    raw[:, c + 9] = -5.0  # A negative mean.
    assert 0 < raw[:, c + 2].mean() < np.finfo(np.float32).tiny
    panel = tv._flatten(raw, masked, tv.VettingParams())
    assert not panel.usable[c : c + 10].any() and panel.usable.sum() == geom.n_chan - 10
    assert panel.reasons[0] == (
        "10 unusable channels (including 2 with a sample above the float32 range, "
        "2 with a time mean that is not positive, "
        "1 with a positive time mean below the smallest normal float32 number)."
    )


def test_input_limits_at_their_bounds():
    top, tiny = (float(v) for v in (np.finfo(np.float32).max, np.finfo(np.float32).tiny))
    geom, data = _cadence()
    raw = data[1] * 1e-3
    masked = np.zeros(geom.n_chan, dtype=bool)

    def flatten(values):
        return tv._flatten(values, masked, tv.VettingParams())

    clean = flatten(raw)
    # A channel above its block's median, so that raising one sample moves no bandpass.
    c = 4700 + int(np.argmax(clean.r[:, 4700:4800].mean(axis=0)))

    def with_sample(value):
        changed = raw.copy()
        changed[5, c] = value
        return flatten(changed)

    def with_level(value):
        changed = raw.copy()
        changed[:, c] = value
        return flatten(changed)

    # A sample: the largest float32 number is used, the next float64 number is not.
    assert with_sample(top).usable[c] and not with_sample(np.nextafter(top, np.inf)).usable[c]
    # A channel mean: the smallest normal float32 number is used, the next number below is not.
    assert with_level(tiny).usable[c] and not with_level(np.nextafter(tiny, 0)).usable[c]
    # A residual: just inside the largest float32 number the row is used, just outside not.
    scale = raw[5, c] / (clean.r[5, c] + 1)  # The bandpass times the row's gain.
    inside = with_sample(3.4015e38 * scale)
    assert 5 in inside.rows and 3.4e38 < inside.r[5, c] <= top
    assert 5 not in with_sample(3.41e38 * scale).rows


def test_on_power_error_whose_square_overflows_gives_no_limits():
    # Inside the three input limits, an ON with a level near the smallest normal float32
    # number, spikes near the largest and strongly negative flanks around the track gets a
    # finite power error of about 1e157. Its square overflowed and the event raised.
    geom, data = _cadence()
    rng = np.random.default_rng(315)
    offsets = np.arange(geom.n_chan) - geom.n_chan // 2
    flanks = (abs(offsets) > 0) & (abs(offsets) <= 16)
    obs = (1 + 1e-9 * rng.normal(size=data[2].shape)) * (3 * np.finfo(np.float32).tiny)
    rng.random((16, 32))  # Advance the stream to the state that reproduces the overflow.
    spikes = (abs(offsets) > 155) & (rng.random(offsets.size) < 0.27)
    obs[:, spikes] = 1e38 * (0.2 + 0.75 * rng.random(spikes.sum()))
    obs[:, flanks] = -(3e37 + 6e36 * rng.random((16, 32)))
    obs[:4, flanks] = 2.5e38
    data[2] = obs
    p = replace(_small((1,)), max_passes=1, baseline_block=1, baseline_smooth_blocks=1)
    result = _run(geom, data, p, search=5)
    track = result.tracks[0]
    assert track.observations[2].power_error > 1e154
    assert result.tier == "on_only_incomplete"
    assert all(track.observations[k].upper_limit is None for k in _OFF)


def test_thermal_error_overflow_is_no_measurement():
    geom, data = _cadence()
    panel = tv._flatten(data[1], np.zeros(geom.n_chan, dtype=bool), tv.VettingParams())
    starts = np.full(geom.n_rows, geom.n_chan // 2)
    pattern = np.ones((geom.n_rows, 1), dtype=bool)
    assert tv._thermal_error(panel, starts, pattern, 1, 1.0) > 0
    panel.r *= 1e160
    with np.errstate(over="ignore", invalid="ignore"):
        assert tv._thermal_error(panel, starts, pattern, 1, 1.0) is None


def test_surroundings_ring_that_is_not_a_number_is_not_hidden(monkeypatch):
    original = np.percentile
    rings = 0

    def percentile(values, q, *args, **kwargs):
        nonlocal rings
        if tuple(np.atleast_1d(q)) == (25, 75):
            rings += 1
            if rings % 3 == 2:  # The second of each OFF's three rings.
                return np.array([math.nan, math.nan])
        return original(values, q, *args, **kwargs)

    monkeypatch.setattr(np, "percentile", percentile)
    result, _, _ = _event(218, params=replace(_small((1,)), max_passes=1), channels=8192)
    track = result.tracks[0]
    assert rings and result.tier == "on_only_incomplete"
    for k in _OFF:
        assert track.observations[k].surroundings_to_thermal is None
        assert f"Observation {k + 1} {_CLUTTER} (gate 1.5)." in track.reasons


def test_nonfinite_off_tail_is_undetermined():
    empty = tv._Test(p=0.5, absence_p=0.5)
    for invalid in (replace(empty, p=math.nan), replace(empty, absence_p=math.nan)):
        off_status, _, _, _ = tv._off_status(
            {0: invalid}, {0: empty}, tv.VettingParams(), (tv._Test(), tv._Test())
        )
        assert off_status == "undetermined"


@pytest.mark.parametrize(
    ("unmeasured", "reason"),
    [
        ((1, 3, 5), "No OFF power ratio measured."),
        ((0, 2, 4), "No measured positive mean ON power."),
    ],
)
def test_missing_ratio_reason_names_the_missing_side(monkeypatch, unmeasured, reason):
    original = tv._aperture
    calls = 0

    def aperture(panel, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls - 1 in unmeasured:
            return tv._Power(reason="Model aperture intersects the stamp edge.")
        return original(panel, *args, **kwargs)

    monkeypatch.setattr(tv, "_aperture", aperture)
    result, _, _ = _event(218, params=replace(_small((1,)), max_passes=1), channels=8192)
    track = result.tracks[0]
    assert calls == 6 and track.tier == "on_only_incomplete"
    either = {"No OFF power ratio measured.", "No measured positive mean ON power."}
    assert either & set(track.reasons) == {reason}


def test_candidate_epoch_and_default_drift():
    geom = geometry(8192)
    data, gains = background(geom, np.random.default_rng(217), "noise")
    render(data, geom, 40, 1, drift=0.013)
    data[0] = 0
    epoch = geom.obs_start_s[2] + geom.n_rows * geom.dt_s / 2
    p = tv.VettingParams(max_drift_hz_s=0.04, widths=(1, 2, 4), max_passes=1)
    for dt in (0, 400):
        result = _run(
            geom,
            data * gains,
            p,
            candidate=tv.Candidate(SKY + 0.013 * dt, 6, 0.013, epoch_s=epoch + dt),
        )
        assert result.matched_track is not None and result.candidate.epoch_s == epoch + dt
        assert result.candidate.drift_tolerance_hz_s > 0
    assert _run(geom, data * gains, p, candidate=tv.Candidate(SKY, 6)).candidate.epoch_s == epoch


def test_cache_identity(monkeypatch):
    result, _, _ = _event(219)
    original = tv._flatten

    def uncached(*args):
        panel = original(*args)
        panel.reference_cache = None
        return panel

    monkeypatch.setattr(tv, "_flatten", uncached)
    assert result.to_dict() == _event(219)[0].to_dict()


def test_thermal_error():
    rng = np.random.default_rng(72149)
    raw = rng.normal(size=(16, 200))
    mask = np.ones((16, 4), bool)
    mask[:4, 1::2] = False
    start = np.full(16, 100)
    error = tv._thermal_error(_panel(raw), start, mask, 4, 1)
    assert error > 0
    assert tv._thermal_error(_panel(3 * raw), start, mask, 4, 1) == pytest.approx(3 * error)
    raw[:, 100:] += 12
    assert tv._thermal_error(_panel(raw), start, mask, 4, 1) == pytest.approx(error)


def test_on_window_control_minimum():
    p = _small()
    raw = np.random.default_rng(41007).gamma(51, 1 / 51, (16, 4096))
    panel = tv._flatten(raw, np.zeros(4096, bool), p)
    for m in (80, 100):
        test = tv._window(panel, 2048, 0, 10, 2, (1, 2), 2, replace(p, min_tiles=m, max_tiles=m))
        assert test.tiles == m and test.p is not None


def test_min_on_tiles_above_min_tiles():
    p = replace(_small((1,)), min_tiles=100, min_on_tiles=390, max_passes=1)
    result, _, _ = _event(218, params=p, channels=8192)
    track = result.tracks[0]
    assert track.tier == "on_only_incomplete"
    confirmations = [o for o in track.observations if o.role == "ON" and o.status != "seed"]
    assert all(100 <= o.n_tiles < 390 and o.status == "undetermined" for o in confirmations)


def test_repeated_steps_end_to_end():
    row = run_event(("repeated_step_narrow_20_gap1.5_r0.1", 4096, 129, 7100, 30, 1, True))
    assert row["matched_off_status"] == "absent" and row["tier"] == "on_only_incomplete"
    track = row["record"]["tracks"][row["record"]["matched_track"]]
    assert any("thermal" in reason for reason in track["reasons"])
    gate = row["record"]["params"]["limit_gate"]
    assert any(m["upper_limit_thermal"] > gate for m in row["off_power_measurements"])


def test_thermal_record_units(monkeypatch):
    measurements = []
    aperture = tv._aperture

    def capture(*args):
        measurement = aperture(*args)
        measurements.append(measurement)
        return measurement

    monkeypatch.setattr(tv, "_aperture", capture)
    event, _, _ = _event(217, amp=(1, 0.5) * 3, params=replace(_small(), max_passes=1))
    track = event.tracks[0]
    mean = np.mean([track.observations[k].power for k in track.mean_on_observations])
    assert track.tier == "off_counterpart"
    for k in _OFF:
        obs = track.observations[k]
        power = measurements[k]
        assert obs.upper_limit_thermal == pytest.approx(obs.upper_limit * mean / power.thermal)
        assert obs.control_to_thermal == pytest.approx(power.control_error / power.thermal)
        assert obs.presence_estimate == power.presence_estimate
        assert obs.absence_estimate == power.absence_estimate
        assert obs.to_dict()["surroundings_to_thermal"] == power.surroundings_to_thermal
        assert power.surroundings_to_thermal > 0
    assert all(track.observations[k].surroundings_to_thermal is None for k in _ON)


def _clutter_events(offsets, strength, offs_only, seeds):
    geom = geometry(4096)
    center = geom.n_chan // 2
    template = np.zeros((6, geom.n_rows, geom.n_chan))
    for offset in offsets:
        render(template, geom, strength, 1, channel=center + offset, amplitude=(1,) * 6)
    if offs_only:
        template[list(_ON)] = 0
    render(template, geom, 30, 1, channel=center, amplitude=(1, 0.1) * 3)
    params = tv.VettingParams(max_drift_hz_s=0.04, widths=(1, 2, 4), max_passes=1)
    candidate = tv.Candidate(SKY, 3 * geom.df_hz, 0.0)
    for seed in seeds:
        raw, gain = background(geom, np.random.default_rng(seed), "noise")
        yield _run(geom, (raw + template) * gain, params, candidate=candidate)


@pytest.mark.parametrize("offs_only", [False, True])
def test_dense_comb_cannot_establish_on_only(offs_only):
    offsets = [sign * d for d in range(8, 60, 3) for sign in (-1, 1)]
    # The pre-clutter six-reference calculation returned on_only in both placements.
    for event in _clutter_events(offsets, 4, offs_only, [7506]):
        track = event.tracks[event.matched_track]
        assert event.tier != "on_only"
        assert any(
            track.observations[k].surroundings_to_thermal > tv.VettingParams().clutter_gate
            for k in _OFF
        )
        if track.off_status != "present":
            assert any("surroundings_to_thermal" in reason for reason in track.reasons)


@pytest.mark.parametrize("distance", [4, 12])
def test_isolated_neighbour_clutter(distance):
    # An isolated S/N 25 line in a near flank or inner ring is an outlier in the
    # pooled pair. These fixed draws check its influence, not a rare noise tail.
    measured = 0
    for event in _clutter_events([distance], 25, False, [8200, 8201]):
        if event.matched_track is None:
            continue
        track = event.tracks[event.matched_track]
        for k in _OFF:
            clutter = track.observations[k].surroundings_to_thermal
            assert clutter is not None and clutter <= tv.VettingParams().clutter_gate
            measured += 1
    assert measured


def test_clutter_units_with_partial_reference():
    panel = _panel(np.random.default_rng(219).normal(0, 0.1, (16, 2048)))
    # Different surviving time rows in the inner ring and nearest flank.
    panel.peeled[:4, 1032:1060:3] = True
    panel.peeled[4:7, 1017:1022] = True
    ratios = []
    for gain in (1.0, 7.0):
        measurement = tv._aperture(
            replace(panel, bandpass=np.full(2048, gain)), 1024, 0, 2, _small(), 2, 0
        )
        ratios.append(measurement.surroundings_to_thermal)
    assert ratios[0] is not None and ratios[0] > 0
    assert ratios[1] == pytest.approx(ratios[0])


def test_clearance_and_local_floor():
    rng = np.random.default_rng(13007)
    starts = np.arange(50, 500_000, 100)
    clean = rng.normal(size=starts[-1] + 100)
    valid = np.ones(clean.size, bool)
    geom = tv._reference_geometry(1, 2)
    clearance, floor = tv._absence_levels(clean, valid, starts, 1, geom)
    np.testing.assert_allclose(clearance, clean[starts[:, None] + [-2, -1, 1, 2]].mean(axis=1))
    # Calibrate and validate on disjoint independent translated positions.
    offset = np.median(clean[starts[:2500]] - floor[:2500])
    assert abs(np.median(clean[starts[2500:]] - floor[2500:]) - offset) < 0.1
    teeth = clean.copy()
    offsets = np.r_[3:8, 9:42]
    offsets = np.r_[-offsets[::-1], offsets]
    teeth[starts[:, None] + offsets[::5]] += 4
    shifted = tv._absence_levels(teeth, valid, starts, 1, geom)
    np.testing.assert_array_equal(clearance, shifted[0])
    assert 0 < np.mean(shifted[1] - floor) < 0.5 * 4 * len(offsets[::5]) / len(offsets)


@pytest.mark.parametrize(("depth", "ratio"), [(-0.1, 0.1), (-0.1, 0), (0.2, 0)])
def test_clearance_notch_and_plateau(depth, ratio):
    geom = geometry(4096)
    c = geom.n_chan // 2
    params = tv.VettingParams(max_drift_hz_s=0.04, widths=(1, 2, 4), max_passes=1)
    candidate = tv.Candidate(SKY, 3 * geom.df_hz, 0.0)
    tiers = []
    for seed in range(7500, 7506) if ratio else (7500,):
        raw, gain = background(geom, np.random.default_rng(seed), "noise")
        render(raw, geom, 30, 1, amplitude=(1, ratio) * 3)
        gain[..., c - 3 : c + 4] *= 1 + depth
        event = _run(geom, raw * gain, params, candidate=candidate)
        tiers.append(event.tier)
        if ratio and event.tier == "on_only":
            assert all(
                event.tracks[event.matched_track].observations[k].upper_limit >= ratio for k in _OFF
            )
    if depth > 0:
        assert tiers.count("off_counterpart") == len(tiers)
    elif ratio:
        assert tiers.count("on_only") <= 1
    else:
        assert "on_only" in tiers


def test_floor_control_zero_point(monkeypatch):
    panel = _panel(np.random.default_rng(3044).normal(size=(16, 2048)))
    aligned = tv._aligned
    levels = tv._absence_levels

    def flat_noise(*args):
        samples, valid, noise = aligned(*args)
        return samples, valid, np.ones_like(noise)

    def displaced(*args):
        extra = levels(*args)
        extra[1] -= 30
        return extra

    monkeypatch.setattr(tv, "_aligned", flat_noise)
    args = (panel, 1024, 0, 1, _small(), 2, 0)
    base = tv._aperture(*args)
    monkeypatch.setattr(tv, "_absence_levels", displaced)
    shifted = tv._aperture(*args)
    assert base.limit_power == pytest.approx(shifted.limit_power)
    assert base.limit_error == pytest.approx(shifted.limit_error)
    assert base.test.cell.z == shifted.test.cell.z


@pytest.mark.parametrize(
    ("kind", "expected"), [("clean", None), ("notch", "clearance"), ("comb", "floor")]
)
def test_selected_estimates(kind, expected):
    n, c = 4096, 2048
    raw = np.random.default_rng(217).normal(0, 0.1, (16, n))
    x = abs(np.arange(n) - c)
    if kind == "notch":
        raw[:, x <= 2] -= 0.3
    elif kind == "comb":
        raw[:, (x <= 110) & (x % 3 == 1)] += 0.5
        raw[:, x <= 2] += 0.3
    a = tv._aperture(_panel(raw), c, 0, 1, _small(), 2, 0)
    assert a.presence_estimate in ("s12", "s13", "s23", "left", "right", "nearest")
    assert a.absence_estimate in tv._ESTIMATE_NAMES
    if expected:
        assert a.absence_estimate == expected


@pytest.mark.parametrize(
    ("name", "seed"),
    [("bump_20_w30_d8_r0.1", 7500), ("dip_20_w30_d8_r0", 7500), ("single_step_20_d8_r0.1", 7500)],
)
def test_local_structure_event(name, seed):
    row = run_event((name, 4096, 129, seed, 30, 1, True))
    assert row["matched_members"] == 3
    if name.startswith("dip"):
        assert row["matched_off_status"] != "present"
    else:
        assert all(m["upper_limit"] >= 0.1 for m in row["off_power_measurements"])


def test_round4_smoke_records():
    # Taking the lowest of eight against a single-reference null costs retention.
    # The former 0.15 non-absent budget allowed 85% clean retention; the lead's
    # clean grid measured 16 marginal and 1 present in 200. Measure rates in round4.
    for name, ratio in (("clean_r0", 0), ("notch_10_half3_r0.1", 0.1)):
        row = run_event((name, 4096, 129, 7505, 30, 1, True))
        assert {
            "scenario",
            "seed",
            "tier",
            "reasons",
            "matched_off_status",
            "decision_tests",
            "off_power_measurements",
            "truth",
            "seconds",
            "record",
        } <= row.keys()
        assert row["scenario"] == name and row["seed"] == 7505 and row["seconds"] >= 0
        off = row["off_power_measurements"]
        assert len(off) == 3 and row["truth"]["off_power_ratios"] == [ratio] * 3
        assert all(
            {
                "observation",
                "status",
                "injected_ratio",
                "error",
                "estimate",
                "upper_limit",
                "upper_limit_thermal",
                "control_to_thermal",
                "surroundings_to_thermal",
                "reference_spread_sigma",
                "presence_estimate",
                "absence_estimate",
                "reasons",
            }
            <= m.keys()
            for m in off
        )
        summary = scenario_summary([row, row])
        assert summary["tiers"][row["record"]["tier"]]["count"] == 2
        if ratio:
            missing = sum(m["upper_limit"] < ratio for m in off)
            assert summary["limit_miscoverage"]["pooled_dependent_below_total"]["all"] == [
                2 * missing,
                6,
            ]
            assert summary["on_only_with_limit_below_truth"]["count"] == 2 * (
                missing > 0 and row["record"]["tier"] == "on_only"
            )
            # Two missed OFFs in one cadence count once in the event numerator.
            modified = {
                **row,
                "record": {**row["record"], "tier": "on_only"},
                "off_power_measurements": [
                    {**m, "upper_limit": u} for m, u in zip(off, (0.05, 0.04, None), strict=True)
                ],
            }
            for m in modified["off_power_measurements"]:
                m["surroundings_to_thermal"] = 1
            flagged = {
                **modified,
                "off_power_measurements": [
                    {**modified["off_power_measurements"][0], "surroundings_to_thermal": 2},
                    *modified["off_power_measurements"][1:],
                ],
            }
            mixed = scenario_summary([modified, flagged])
            assert mixed["clutter_gate_clear"]["count"] == 1
            assert mixed["gate_clear_limit_miscoverage"]["pooled_dependent_below_total"]["all"] == [
                2,
                2,
            ]
            counts = scenario_summary([modified])
            assert counts["on_only_with_limit_below_truth"]["count"] == 1
            assert counts["limit_miscoverage"]["pooled_dependent_below_total"]["all"] == [2, 2]
        else:
            assert summary["on_only_kept"]["count"] == 2 * (row["record"]["tier"] == "on_only")


@pytest.mark.parametrize(
    "invalid",
    [
        {"clutter_gate": float("nan")},
        {"limit_gate": 0},
        {"min_on_tiles": 3},
        {"min_on_tiles": 401},
        {"min_tiles": 101, "max_tiles": 100},
        {"widths": (0,)},
        {"alpha_off": 0.1, "alpha_marginal": 0.05},
    ],
)
def test_parameter_contract(invalid):
    with pytest.raises(ValueError):
        tv.VettingParams(**invalid)


def test_chance_max_removed():
    with pytest.raises(TypeError, match="chance_max"):
        tv.VettingParams(chance_max=0.1)
    result, _, _ = _event(218, snr=0, params=replace(_small((1,)), max_passes=1))
    assert "chance_max" not in result.to_dict()["params"]


def test_ring_levels_on_constructed_blocks():
    center = 256
    spectrum = np.zeros(512)
    gap, span, near, inner = tv._reference_geometry(1, 2)
    left, right = np.array([4.0, 1.0, 3.0]), np.array([2.0, 6.0, 8.0])
    for j in range(3):
        end = center - gap - j * span
        start = center + 1 + gap + j * span
        spectrum[end - span : end] = left[j]
        spectrum[start : start + span] = right[j]
    spectrum[center - near - inner : center - near] = 7
    spectrum[center + 1 + near : center + 1 + near + inner] = 11
    levels = tv._envelope(spectrum, np.ones(512, bool), np.array([center]), 1, 2)[:, 0]
    offsets = gap + 1 + np.arange(3)[:, None] * span + np.arange(span)
    squared = np.mean(offsets**2, axis=1)
    paired = (left + right) / 2
    expected = [
        np.polyfit(squared[[j, k]], paired[[j, k]], 1)[1] for j, k in ((0, 1), (0, 2), (1, 2))
    ]
    expected.extend(np.polyfit(offsets.mean(axis=1), side, 1)[1] for side in (left, right))
    np.testing.assert_allclose(levels, [*expected, 9])
