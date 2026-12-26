"""Physical and statistical checks for the native-resolution signal model."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from itertools import product
from time import perf_counter, process_time

import numpy as np
import pytest
from scipy.integrate import quad

from aetherscan import signal_model
from aetherscan.signal_model import (
    MIN_FWHM_HZ,
    InjectionSpec,
    SignalParams,
    StampGeometry,
    add_signal,
    draw_signal,
    fraction_in_band,
    line_power_for_snr,
    observation_starts_from_gaps,
    render_signal,
    robust_noise_std,
    track_channels,
    track_hz,
    tracks_coincide,
)

_DF = 2.79
_DT = 18.25361108
_ON = (1.0, 0.0, 1.0, 0.0, 1.0, 0.0)
_ON_MASK = np.asarray(_ON, dtype=bool)


@pytest.fixture(autouse=True)
def aetherscan_isolated_env() -> None:
    """These tests use no singletons, so avoid the shared fixture's TensorFlow import."""


@pytest.fixture
def geometry() -> StampGeometry:
    starts = observation_starts_from_gaps((17, 81, 29, 40, 22), 16, _DT)
    return StampGeometry(6, 16, 4096, _DF, _DT, starts)


def test_power_conservation(geometry: StampGeometry) -> None:
    rng = np.random.default_rng(302)
    amplitudes = (0.2, 0.0, 1.3, 1.0, 0.0, 0.7)
    line_power = 14.0
    expected = np.broadcast_to((line_power * np.array(amplitudes))[:, None], (6, 16))
    for width, drift in product((0.01, 0.1, 1.0, 8.0, 30.0, 300.0), (0.0, -4.0, 4.0, 0.05)):
        f0 = ((3072 if drift < 0 else 1024) + rng.uniform(-0.5, 0.5)) * _DF
        params = SignalParams(f0, drift, width, 10.0, amplitudes, "test")
        signal = render_signal(params, geometry, line_power)
        assert signal.shape == (6, 16, 4096)
        assert signal.dtype == np.float64
        assert np.all(signal >= 0)
        np.testing.assert_allclose(signal.sum(axis=-1), expected, rtol=1e-9, atol=0)


@pytest.mark.parametrize(("f0", "bins"), [(2.25, (0, 1, 0)), (2.5, (0, 0.5, 0.5))])
def test_stationary_delta_line(f0: float, bins: tuple[float, ...]) -> None:
    geometry = StampGeometry(1, 1, 6, 1.0, 1.0, (0.0,))
    params = SignalParams(f0, 0.0, MIN_FWHM_HZ, 10.0, (1.0,), "test")
    expected = np.array([0, *bins, 0, 0])
    np.testing.assert_allclose(render_signal(params, geometry, 1.0)[0, 0], expected, atol=1e-12)


@pytest.mark.parametrize("drift", [0.25, 2.25, -2.25])
def test_drifting_delta_line(drift: float) -> None:
    geometry = StampGeometry(1, 3, 9, 1.0, 1.0, (0.0,))
    # Each channel takes the fraction of the row's drift interval intersecting its box.
    f0 = 2.5 if drift > 0 else 6.5
    params = SignalParams(f0, drift, MIN_FWHM_HZ, 10.0, (1.0,), "test")
    edges = np.arange(geometry.n_chan + 1) - 0.5
    row_starts = f0 + drift * np.arange(geometry.n_rows)
    lo = np.minimum(row_starts, row_starts + drift)[:, None]
    hi = np.maximum(row_starts, row_starts + drift)[:, None]
    expected = np.maximum(np.minimum(hi, edges[1:]) - np.maximum(lo, edges[:-1]), 0) / abs(drift)
    np.testing.assert_allclose(render_signal(params, geometry, 1.0)[0], expected, atol=1e-9)


def test_small_drift_continuity() -> None:
    geometry = StampGeometry(1, 1, 33, 1.0, 1.0, (0.0,))
    width = 2.0
    scale = width / (2 * math.sqrt(math.log(2)))
    midpoint = 16.37
    # Keep the midpoint fixed so the physical change across the branch is negligible.
    renders = []
    for ratio in (0.0, 1e-6, 0.04 * (1 - 1e-9), 0.04 * (1 + 1e-9)):
        drift = scale * ratio
        params = SignalParams(midpoint - drift / 2, drift, width, 8.0, (1.0,), "test")
        renders.append(render_signal(params, geometry, 1.0))
    np.testing.assert_allclose(renders[2], renders[3], atol=2e-12, rtol=0)
    np.testing.assert_allclose(renders[0], renders[1], atol=1e-12, rtol=0)


@pytest.mark.parametrize(
    "drift_case", ["below_switch", "above_switch", "stationary", "sub_channel"]
)
def test_render_against_quadrature(drift_case: str) -> None:
    geometry = StampGeometry(1, 2, 9, 1.0, 1.5, (0.0,))
    width = 0.6
    sigma = width / math.sqrt(8 * math.log(2))
    switch = signal_model._SMALL_SMEAR * math.sqrt(2) * sigma / geometry.dt_s
    drift = {
        "below_switch": switch * 0.9999,
        "above_switch": switch * 1.0001,
        "stationary": 0.0,
        "sub_channel": -0.4,
    }[drift_case]
    params = SignalParams(4.37, drift, width, 10.0, (1.0,), "test")
    expected = np.empty((geometry.n_rows, geometry.n_chan))

    def integrate_channel(t: float, channel: int) -> float:
        centre = params.f0_hz + drift * t

        def gaussian(f: float) -> float:
            return math.exp(-0.5 * ((f - centre) / sigma) ** 2) / (sigma * math.sqrt(2 * math.pi))

        return quad(gaussian, channel - 0.5, channel + 0.5, epsabs=1e-13)[0]

    for row, channel in product(range(geometry.n_rows), range(geometry.n_chan)):
        start = row * geometry.dt_s
        integral = quad(
            integrate_channel, start, start + geometry.dt_s, args=(channel,), epsabs=1e-13
        )
        expected[row, channel] = integral[0] / geometry.dt_s
    np.testing.assert_allclose(
        render_signal(params, geometry, 1.0)[0], expected, atol=1e-10, rtol=0
    )


def test_drift_mirror_symmetry(geometry: StampGeometry) -> None:
    params = SignalParams(37.25, 0.5, 8.0, 10.0, _ON, "eti")
    mirrored = replace(params, f0_hz=(geometry.n_chan - 1) * _DF - params.f0_hz, drift_hz_s=-0.5)
    np.testing.assert_allclose(
        render_signal(params, geometry, 1.0),
        render_signal(mirrored, geometry, 1.0)[..., ::-1],
        atol=1e-12,
        rtol=0,
    )


@pytest.mark.parametrize(("f0_hz", "drift"), [(11.5, 0.0), (0.75, -1.5), (28.0, 1.5)])
def test_descending_render_is_exactly_reversed(f0_hz: float, drift: float) -> None:
    ascending = StampGeometry(2, 4, 24, 1.25, 1.0, (0.0, 8.0))
    descending = replace(ascending, df_hz=-ascending.df_hz)
    span = (ascending.n_chan - 1) * ascending.df_hz
    params = SignalParams(f0_hz, drift, 2.2, 10.0, (1.0, 0.4), "test")
    reversed_params = replace(params, f0_hz=f0_hz - span)

    # These offsets round-trip exactly through f0 - span + span. A non-dyadic
    # offset such as 11.3 needs a tolerance because rebasing can round.
    expected = render_signal(params, ascending, 3.0)
    np.testing.assert_array_equal(
        render_signal(reversed_params, descending, 3.0), expected[..., ::-1]
    )
    np.testing.assert_allclose(
        track_channels(reversed_params, descending),
        ascending.n_chan - 1 - track_channels(params, ascending),
        atol=1e-14,
        rtol=0,
    )
    fractions = fraction_in_band(params, ascending)
    np.testing.assert_array_equal(fraction_in_band(reversed_params, descending), fractions)
    if drift:
        assert 0 < fractions[0] < 1
        assert fractions[1] == pytest.approx(0, abs=1e-14)
    for factor in (1, 8):
        np.testing.assert_allclose(
            signal_model.matched_snr_per_obs(reversed_params, descending, downsample=factor),
            signal_model.matched_snr_per_obs(params, ascending, downsample=factor),
            atol=1e-14,
            rtol=1e-14,
        )


def test_setigen_agreement(record_property: Callable[[str, float], None]) -> None:
    import setigen as stg  # noqa: PLC0415
    from astropy import units as u  # noqa: PLC0415

    geometry = StampGeometry(1, 16, 256, _DF, _DT, (0.0,))
    level = 2.5
    errors = []
    for width_channels, drift, offset in product((4.0, 8.0), (0.0, -0.7, 1.1), (0.0, 0.37)):
        fwhm = width_channels * _DF
        f0 = (128 + offset) * _DF
        frame = stg.Frame(
            fchans=geometry.n_chan,
            tchans=geometry.n_rows,
            df=_DF * u.Hz,
            dt=_DT * u.s,
            fch1=0 * u.Hz,
            ascending=True,
        )
        frame.add_signal(
            stg.constant_path(f0 * u.Hz, drift * u.Hz / u.s),
            stg.constant_t_profile(level=level),
            stg.gaussian_f_profile(fwhm * u.Hz),
            doppler_smearing=True,
            smearing_subsamples=1024,
        )
        sigma = fwhm / (2 * math.sqrt(2 * math.log(2)))
        line_power = level * sigma * math.sqrt(2 * math.pi) / _DF
        params = SignalParams(f0, drift, fwhm, 10.0, (1.0,), "test")
        error = np.max(np.abs(render_signal(params, geometry, line_power)[0] - frame.data))
        errors.append(float(error / frame.data.max()))
    worst_error = max(errors)
    record_property("setigen_max_peak_relative_error", worst_error)
    # Centre sampling overestimates the narrowest unsmeared peak by about 1.43%.
    assert worst_error < 0.015, f"max setigen discrepancy: {worst_error:.4%} of the peak"


def test_real_time_axis_and_off_panels(geometry: StampGeometry) -> None:
    params = SignalParams(4000.0, 1.1, 24.0, 10.0, _ON, "eti")
    signal = render_signal(params, geometry, 1.0)
    assert np.count_nonzero(signal[1::2]) == 0
    track = track_hz(params, geometry)
    starts = np.array(geometry.obs_start_s)[:, None] + _DT * np.arange(16)
    expected = params.f0_hz + params.drift_hz_s * np.stack((starts, starts + _DT), axis=-1)
    np.testing.assert_allclose(track, expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(track_channels(params, geometry), expected / _DF, atol=1e-12)
    channels = _DF * np.arange(geometry.n_chan)
    centroid = (signal[::2] @ channels) / signal[::2].sum(axis=-1)
    np.testing.assert_allclose(centroid, track[::2].mean(axis=-1), rtol=0, atol=1e-9)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_add_and_fraction_in_band(dtype: type[np.floating]) -> None:
    geometry = StampGeometry(2, 3, 19, 1.0, 1.0, (0.0, 7.0))
    params = SignalParams(-1.0, 2.1, 1.2, 10.0, (1.0, 0.6), "test")
    line_power = 5.0
    expected = render_signal(params, geometry, line_power)
    backing = np.ones((2, 3, 38), dtype=dtype)
    stamp = backing[..., ::2]
    add_signal(stamp, params, geometry, line_power)
    np.testing.assert_array_equal(stamp, (1 + expected).astype(dtype))
    np.testing.assert_array_equal(backing[..., 1::2], 1)
    fractions = fraction_in_band(params, geometry)
    np.testing.assert_allclose(fractions, expected.mean(axis=1).sum(axis=-1) / (5, 3), atol=1e-12)
    assert np.all((fractions > 0) & (fractions < 1))
    np.testing.assert_allclose(
        fraction_in_band(replace(params, panel_amplitude=(0.0, 0.0)), geometry), fractions
    )
    assert not np.any(render_signal(replace(params, f0_hz=-100), geometry, line_power))


def test_snr_convention() -> None:
    import setigen as stg  # noqa: PLC0415
    from astropy import units as u  # noqa: PLC0415

    geometry = StampGeometry(1, 16, 21, _DF, _DT, (0.0,))
    snr = 38.0
    frame = stg.Frame(fchans=21, tchans=16, df=_DF * u.Hz, dt=_DT * u.s)
    frame.noise_std = 3.25
    assert line_power_for_snr(snr, frame.noise_std, 16) == frame.get_intensity(snr)
    params = SignalParams(10 * _DF, 0.0, MIN_FWHM_HZ, snr, (1.0,), "test")
    signal = render_signal(params, geometry, line_power_for_snr(snr, 1.0, 16))
    assert np.linalg.norm(signal) == pytest.approx(snr, rel=1e-12)


def test_matched_snr_unresolved_channel_centred() -> None:
    geometry = StampGeometry(1, 16, 24, _DF, _DT, (0.0,))
    params = SignalParams(10 * _DF, 0.0, MIN_FWHM_HZ, 38.0, (1.0,), "test")
    assert math.isnan(params.matched_snr)
    assert signal_model.matched_snr_per_obs(params, geometry)[0] == params.snr / math.sqrt(8)
    assert signal_model.matched_snr_per_obs(params, geometry, downsample=1)[0] == params.snr


@pytest.mark.parametrize("downsample", [1, 3, 8])
@pytest.mark.parametrize(("f0_hz", "drift"), [(-1.0, 0.7), (33.2, 1.05), (300.0, -0.2)])
@pytest.mark.parametrize("df", [1.0, -1.0])
def test_matched_snr_matches_dense_template(
    f0_hz: float, drift: float, downsample: int, df: float
) -> None:
    geometry = StampGeometry(3, 7, 35, df, 1.5, (0.0, 12.0, 31.0))
    offset = f0_hz + (geometry.n_chan - 1) * min(df, 0)
    params = SignalParams(offset, drift, 2.1, 35.0, (0.8, 1.2, 0.0), "test")
    noise_std = 2.7
    line_power = line_power_for_snr(params.snr, noise_std, geometry.n_rows)
    full = render_signal(params, geometry, line_power)
    padded = np.pad(full, ((0, 0), (0, 0), (0, -geometry.n_chan % downsample)))
    averaged = padded.reshape(geometry.n_obs, geometry.n_rows, -1, downsample).mean(axis=-1)
    expected = np.linalg.norm(averaged, axis=(1, 2)) / (noise_std / math.sqrt(downsample))
    np.testing.assert_allclose(
        signal_model.matched_snr_per_obs(params, geometry, noise_std, downsample),
        expected,
        rtol=1e-13,
        atol=1e-13,
    )


@pytest.mark.parametrize("outliers", [False, True])
def test_robust_noise_std(outliers: bool) -> None:
    from astropy.stats import sigma_clipped_stats  # noqa: PLC0415

    rng = np.random.default_rng(441)
    data = rng.normal(40, 2.2, size=(16, 4096)).astype(np.float32)
    if outliers:
        data.flat[::187] += 4000
        data.flat[::243] -= 900
    _, _, expected = sigma_clipped_stats(data, sigma=3, maxiters=5)
    assert robust_noise_std(data) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        (np.ma.array([1.0, 3.0, 1e9, np.nan], mask=[False, False, True, False]), 1.0),
        (np.ma.array([1.0, 3.0], mask=True), math.nan),
        (np.array([np.nan, np.inf, -np.inf]), math.nan),
        (np.array([]), math.nan),
    ],
)
def test_robust_noise_std_masked_and_empty(data: np.ndarray, expected: float) -> None:
    np.testing.assert_equal(robust_noise_std(data), expected)


@pytest.mark.parametrize("matched_snr", [math.nan, 4.5])
def test_signal_params_json_round_trip(matched_snr: float) -> None:
    params = SignalParams(1.25, -0.3, 0.8, 11.0, (np.float32(0.25), 1), "test", matched_snr)
    values = params.to_dict()
    if math.isnan(matched_snr):
        assert values["matched_snr"] is None
    restored = SignalParams.from_dict(json.loads(json.dumps(values, allow_nan=False)))
    assert restored.to_dict() == values
    assert all(type(amplitude) is float for amplitude in restored.panel_amplitude)
    np.testing.assert_equal(restored.matched_snr, matched_snr)


@pytest.mark.parametrize("missing_field", ["f0_hz", "matched_snr"])
def test_signal_params_reject_missing_field(missing_field: str) -> None:
    values = SignalParams(1.25, -0.3, 0.8, 11.0, (1.0,), "test").to_dict()
    del values[missing_field]
    with pytest.raises(ValueError, match=f"missing.*{missing_field}"):
        SignalParams.from_dict(values)


def test_signal_params_reject_unknown_field() -> None:
    values = SignalParams(1.25, -0.3, 0.8, 11.0, (1.0,), "test").to_dict()
    with pytest.raises(ValueError, match="unknown.*unexpected_field"):
        SignalParams.from_dict({**values, "unexpected_field": None})


def test_spec_accepts_numpy_attempt_count() -> None:
    spec = InjectionSpec(max_drift_attempts=np.int64(20))
    assert spec.max_drift_attempts == 20


def test_spec_defaults_and_json_round_trip() -> None:
    spec = InjectionSpec()
    assert spec.to_dict() == {
        "version": 2,
        "drift_mixture": ((0.4, -4.0, 4.0), (0.3, -1.0, 1.0), (0.3, -0.2, 0.2)),
        "fwhm_min_hz": 1.0,
        "fwhm_max_hz": 200.0,
        "snr_min": 3.5,
        "snr_max": 300.0,
        "snr_definition": "matched",
        "matched_downsample": 8,
        "gap_min_s": 20.0,
        "gap_max_s": 60.0,
        "edge_margin_hz": None,
        "rfi_probabilities": (0.6, 0.25, 0.15),
        "rfi_amplitude_range": (0.7, 1.3),
        "rfi_partial_on_probability": 0.5,
        "rfi_weak_off_range": (0.2, 0.6),
        "max_drift_attempts": 100,
    }
    spec = replace(spec, snr_min=14.0, edge_margin_hz=30.0)
    assert InjectionSpec.from_dict(json.loads(json.dumps(spec.to_dict()))) == spec
    rng = np.random.default_rng(55)
    expected_rng = np.random.default_rng(55)
    gaps = spec.draw_gaps(rng, 6)
    np.testing.assert_array_equal(gaps, expected_rng.uniform(20.0, 60.0, size=5))
    starts = observation_starts_from_gaps(gaps, 16, _DT)
    assert starts[0] == 0
    np.testing.assert_allclose(np.diff(starts), 16 * _DT + np.array(gaps))


def test_stored_specs_require_exact_fields() -> None:
    values = InjectionSpec().to_dict()
    for key in values:
        incomplete = values.copy()
        incomplete.pop(key)
        with pytest.raises(ValueError, match=key):
            InjectionSpec.from_dict(incomplete)
    with pytest.raises(ValueError, match="unexpected_field"):
        InjectionSpec.from_dict({**values, "unexpected_field": None})


@pytest.mark.parametrize(
    "overrides",
    [
        {"version": 1},
        {"drift_mixture": ()},
        {"drift_mixture": ((0.7, -1.0, 1.0),)},
        {"drift_mixture": ((1.0, 1.0, -1.0),)},
        {"fwhm_min_hz": 0},
        {"snr_max": 3.0},
        {"snr_min": float("nan")},
        {"snr_definition": "pixel"},
        {"matched_downsample": 0},
        {"matched_downsample": 1.5},
        {"gap_min_s": -1.0},
        {"edge_margin_hz": -1.0},
        {"rfi_probabilities": (1.0, 0.3, -0.3)},
        {"rfi_probabilities": (0.5, 0.5)},
        {"rfi_amplitude_range": (0.0, 1.3)},
        {"rfi_partial_on_probability": 1.0},
        {"rfi_weak_off_range": (0.2, 1.2)},
        {"max_drift_attempts": 0},
    ],
)
def test_bad_specs(overrides: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        InjectionSpec(**overrides)


@pytest.mark.parametrize(
    ("entry", "overrides", "message"),
    [
        ("add", {"stamp": np.empty((1, 1, 1))}, "stamp of shape"),
        ("add", {"stamp": np.broadcast_to(np.uint8(0), (6, 16, 4096))}, "float32 or float64"),
        ("add", {"line_power": -1}, "Line power"),
        ("add", {"line_power": math.inf}, "Line power"),
        ("add", {"line_power": math.nan}, "Line power"),
        ("matched", {"noise_std": 0}, "Noise standard deviation"),
        ("matched", {"noise_std": math.nan}, "Noise standard deviation"),
        ("matched", {"downsample": 0}, "Downsample factor"),
        ("matched", {"downsample": 1.5}, "Downsample factor"),
        ("coincide", {"min_separation_hz": -1}, "non-negative finite separation"),
        ("coincide", {"min_separation_hz": math.inf}, "non-negative finite separation"),
        ("coincide", {"max_fraction": -0.1}, "max fraction"),
        ("coincide", {"max_fraction": 1.1}, "max fraction"),
        ("coincide", {"width_factor": -1}, "Width factor"),
        ("coincide", {"width_factor": math.nan}, "Width factor"),
        ("draw", {"family": "unknown"}, "Signal family"),
        ("draw", {"geometry": StampGeometry(1, 1, 8, 1.0, 1.0, (0.0,))}, "six observations"),
        ("geometry", {"n_obs": 0}, "positive integers"),
        ("geometry", {"n_rows": -1}, "positive integers"),
        ("geometry", {"n_chan": 1.5}, "positive integers"),
        ("geometry", {"df_hz": 0.0}, "Channel step"),
        ("geometry", {"df_hz": math.inf}, "Channel step"),
        ("geometry", {"dt_s": 0.0}, "row duration"),
        ("geometry", {"dt_s": math.nan}, "row duration"),
        ("geometry", {"obs_start_s": (0.0,)}, "one finite start"),
        ("geometry", {"obs_start_s": (1.0,) * 6}, "beginning at zero"),
        ("geometry", {"obs_start_s": (0.0, 1.0, 2.0, 3.0, 4.0, math.nan)}, "one finite start"),
        ("geometry", {"obs_start_s": (0.0,) * 6}, "cannot overlap"),
        ("gaps", {"gaps_s": (20, -1)}, "Gaps must"),
        ("params", {"fwhm_hz": 0.0}, "FWHM"),
    ],
)
def test_invalid_public_call(
    geometry: StampGeometry, entry: str, overrides: dict[str, object], message: str
) -> None:
    params = SignalParams(10.0, 0.0, 1.0, 10.0, _ON, "test")
    stamp = np.empty((geometry.n_obs, geometry.n_rows, geometry.n_chan))
    calls = {
        "add": partial(add_signal, stamp=stamp, params=params, geometry=geometry, line_power=1.0),
        "matched": partial(signal_model.matched_snr_per_obs, params, geometry),
        "coincide": partial(
            tracks_coincide, params, params, geometry, min_separation_hz=1.0, max_fraction=0.5
        ),
        "draw": partial(
            draw_signal, np.random.default_rng(7), InjectionSpec(), geometry=geometry, family="eti"
        ),
        "geometry": partial(replace, geometry),
        "gaps": partial(observation_starts_from_gaps, n_rows=geometry.n_rows, dt_s=geometry.dt_s),
        "params": partial(replace, params),
    }
    with pytest.raises(ValueError, match=message):
        calls[entry](**overrides)


@pytest.mark.parametrize("entry", ["add", "render", "matched", "coincide_a", "coincide_b"])
def test_panel_count_guard(geometry: StampGeometry, entry: str) -> None:
    valid = SignalParams(10.0, 0.0, 1.0, 10.0, _ON, "test")
    wrong = replace(valid, panel_amplitude=(1.0,))
    stamp = np.empty((geometry.n_obs, geometry.n_rows, geometry.n_chan))
    calls = {
        "add": partial(add_signal, stamp, wrong, geometry, 1.0),
        "render": partial(render_signal, wrong, geometry, 1.0),
        "matched": partial(signal_model.matched_snr_per_obs, wrong, geometry),
        "coincide_a": partial(tracks_coincide, wrong, valid, geometry, 1.0, 0.5),
        "coincide_b": partial(tracks_coincide, valid, wrong, geometry, 1.0, 0.5),
    }
    with pytest.raises(ValueError, match="one panel amplitude per observation"):
        calls[entry]()


def test_zero_line_power_leaves_read_only_stamp_untouched() -> None:
    geometry = StampGeometry(1, 2, 16, 1.0, 1.0, (0.0,))
    params = SignalParams(7.0, 0.0, 1.0, 10.0, (1.0,), "test")
    stamp = np.broadcast_to(2.0, (1, 2, 16))
    add_signal(stamp, params, geometry, 0.0)
    np.testing.assert_array_equal(stamp, 2.0)


def test_default_draw_distributions() -> None:
    rng = np.random.default_rng(460)
    spec = InjectionSpec()
    # Even the largest default drift and FWHM fit over the largest allowed cadence.
    starts = observation_starts_from_gaps((60.0,) * 5, 16, _DT)
    geometry = StampGeometry(6, 16, 4096, _DF, _DT, starts)
    max_sigma = 200 / (2 * math.sqrt(2 * math.log(2)))
    assert 4 * (starts[-1] + 16 * _DT) + 2 * (3 * max_sigma + 2 * _DF) < 4096 * _DF
    eta = [draw_signal(rng, spec, geometry, "eti") for _ in range(6000)]
    rfi = [draw_signal(rng, spec, geometry, "rfi") for _ in range(6000)]

    drift = np.abs([p.drift_hz_s for p in eta])
    assert np.all(drift <= 4.0)
    assert np.mean(drift <= 1) == pytest.approx(0.3 + 0.3 + 0.4 / 4, abs=0.02)
    assert np.mean(drift <= 0.2) == pytest.approx(0.3 + 0.3 * 0.2 + 0.4 * 0.2 / 4, abs=0.02)
    for values, low, high in (
        ([p.fwhm_hz for p in eta], 1.0, 200.0),
        ([p.matched_snr for p in eta], spec.snr_min, spec.snr_max),
    ):
        assert np.min(values) >= low and np.max(values) <= high
        quantiles = np.quantile(np.log(values), (0.25, 0.5, 0.75))
        np.testing.assert_allclose(
            quantiles, np.linspace(np.log(low), np.log(high), 5)[1:-1], atol=0.08
        )

    assert all(p.kind == "eti" and p.panel_amplitude == _ON for p in eta)
    kinds = np.array([p.kind for p in rfi])
    for kind, probability in zip(
        ("rfi_all", "rfi_partial", "rfi_weak_off"), spec.rfi_probabilities, strict=True
    ):
        assert np.mean(kinds == kind) == pytest.approx(probability, abs=0.02)

    for p in eta + rfi:
        amplitude = np.array(p.panel_amplitude)
        active = amplitude > 0
        assert np.any(active)
        margin = 3 * p.fwhm_hz / (2 * math.sqrt(2 * math.log(2))) + 2 * _DF
        tracks = track_hz(p, geometry)[active]
        assert tracks.min() >= -_DF / 2 + margin
        assert tracks.max() <= (4096 - 0.5) * _DF - margin
        if p.kind == "rfi_weak_off":
            np.testing.assert_array_equal(amplitude[::2], 1)
            np.testing.assert_array_equal(amplitude[1::2], amplitude[1])
            assert 0.2 <= amplitude[1] <= 0.6
            assert p.matched_snr >= spec.snr_min
        elif p.kind.startswith("rfi"):
            assert np.all((amplitude[active] >= 0.7) & (amplitude[active] <= 1.3))
            assert spec.snr_min <= p.matched_snr <= spec.snr_max
            assert not np.array_equal(active, _ON_MASK)
            if p.kind == "rfi_all":
                assert np.all(active)

    assert any(np.array_equal(np.array(p.panel_amplitude) > 0, ~_ON_MASK) for p in rfi)


@pytest.mark.parametrize("snr_definition", ["line", "matched"])
@pytest.mark.parametrize("n_chan", [1024, 4096])
def test_draws_preserve_physical_distribution_on_descending_grid(
    geometry: StampGeometry, snr_definition: str, n_chan: int
) -> None:
    ascending = replace(geometry, n_chan=n_chan)
    descending = replace(ascending, df_hz=-ascending.df_hz)
    span = (n_chan - 1) * ascending.df_hz
    spec = InjectionSpec(snr_definition=snr_definition)
    asc_rng = np.random.default_rng(217)
    desc_rng = np.random.default_rng(217)
    for family in ("eti", "rfi") * 24:
        a = draw_signal(asc_rng, spec, ascending, family)
        b = draw_signal(desc_rng, spec, descending, family)
        assert b.kind == a.kind
        assert b.panel_amplitude == a.panel_amplitude
        assert (b.fwhm_hz, b.drift_hz_s) == (a.fwhm_hz, a.drift_hz_s)
        assert b.f0_hz == a.f0_hz - span
        assert b.snr == pytest.approx(a.snr, rel=1e-12)
        assert b.matched_snr == pytest.approx(a.matched_snr, rel=1e-12)
        margin = 3 * b.fwhm_hz / math.sqrt(8 * math.log(2)) + 2 * abs(descending.df_hz)
        active = np.asarray(b.panel_amplitude) > 0
        sky = track_hz(b, descending)[active]
        assert sky.min() >= -span + descending.df_hz / 2 + margin
        assert sky.max() <= -descending.df_hz / 2 - margin
        assert np.all(fraction_in_band(a, ascending)[active] >= 1 - 1.1e-3)
        assert np.all(fraction_in_band(b, descending)[active] >= 1 - 1.1e-3)
    assert desc_rng.random() == asc_rng.random()


def test_matched_draw_bounds_and_recorded_snr(geometry: StampGeometry) -> None:
    rng = np.random.default_rng(177)
    spec = InjectionSpec(matched_downsample=4)
    for family in ("eti", "rfi"):
        for _ in range(100):
            params = draw_signal(rng, spec, geometry, family)
            matched = signal_model.matched_snr_per_obs(
                params, geometry, downsample=spec.matched_downsample
            )
            if params.kind == "rfi_weak_off":
                assert matched[1::2].min() >= spec.snr_min
                recorded = matched[::2].mean()
                assert recorded >= spec.snr_min
            else:
                recorded = matched[np.array(params.panel_amplitude) > 0].mean()
                assert spec.snr_min <= recorded <= spec.snr_max
            assert params.matched_snr == pytest.approx(recorded, rel=1e-13)


@pytest.mark.parametrize(("downsample", "seed"), [(8, 17), (13, 109)])
def test_matched_weak_off_may_raise_on_snr_above_max(
    geometry: StampGeometry, downsample: int, seed: int
) -> None:
    spec = InjectionSpec(
        snr_min=5.0, snr_max=5.0, rfi_probabilities=(0.0, 0.0, 1.0), matched_downsample=downsample
    )
    params = draw_signal(np.random.default_rng(seed), spec, geometry, "rfi")
    matched = signal_model.matched_snr_per_obs(params, geometry, downsample=downsample)
    assert matched[1::2].min() >= spec.snr_min
    assert matched[1::2].min() == pytest.approx(spec.snr_min, rel=1e-13)
    assert params.matched_snr == pytest.approx(matched[::2].mean(), rel=1e-13)
    assert params.matched_snr > spec.snr_max


@pytest.mark.parametrize("snr_definition", ["line", "matched"])
def test_seeded_draw_sequence(geometry: StampGeometry, snr_definition: str) -> None:
    rng = np.random.default_rng(10)
    spec = InjectionSpec()
    if snr_definition == "line":
        spec = replace(spec, snr_definition="line", snr_min=8.0, snr_max=150.0)
    signals = [draw_signal(rng, spec, geometry, family) for family in ("eti", "rfi", "rfi", "rfi")]
    assert [p.kind for p in signals] == ["eti", "rfi_partial", "rfi_weak_off", "rfi_all"]
    np.testing.assert_allclose(
        [(p.f0_hz, p.drift_hz_s, p.fwhm_hz) for p in signals],
        [
            (5964.7636205037, -0.1402871508, 158.4121942909),
            (1242.4007863139, 1.9646416884, 2.0547315328),
            (3736.4399398438, 0.0071336854, 121.8848872021),
            (7085.6885391848, -2.9056868041, 4.4656840661),
        ],
        atol=5e-11,
        rtol=0,
    )
    expected_line_snr = {
        "line": (14.7051410785, 60.2884755203, 24.8041136814, 47.2451135771),
        "matched": (81.7428294027, 246.9032955937, 88.3428987909, 249.5149079820),
    }
    np.testing.assert_allclose(
        [p.snr for p in signals], expected_line_snr[snr_definition], atol=5e-11, rtol=0
    )
    np.testing.assert_allclose(
        [p.panel_amplitude for p in signals],
        [
            _ON,
            (1.1962623622, 0, 0, 1.2600630825, 0, 0),
            (1.0, 0.3225271462) * 3,
            (1.1071892641, 0.7926550423, 0.8498653116, 1.2219365476, 1.0602206923, 0.8571898336),
        ],
        atol=5e-11,
        rtol=0,
    )
    assert rng.random() == 0.38282466657040726
    if snr_definition == "matched":
        np.testing.assert_allclose(
            [p.matched_snr for p in signals],
            (8.8212074190, 75.1644049494, 10.8517997356, 51.9083613907),
            atol=5e-11,
            rtol=0,
        )
    for p in signals:
        assert all(type(amplitude) is float for amplitude in p.panel_amplitude)
        assert SignalParams.from_dict(json.loads(json.dumps(p.to_dict(), allow_nan=False))) == p
        active = _ON_MASK if p.kind == "rfi_weak_off" else np.asarray(p.panel_amplitude) > 0
        if p.kind == "rfi_weak_off":
            if snr_definition == "line":
                assert all(p.snr * amp >= spec.snr_min for amp in p.panel_amplitude[1::2])
            else:
                assert np.all(signal_model.matched_snr_per_obs(p, geometry)[1::2] >= spec.snr_min)
        snr = signal_model.matched_snr_per_obs(p, geometry)[active].mean()
        assert p.matched_snr == pytest.approx(snr, rel=1e-13)


def test_drift_retries(geometry: StampGeometry) -> None:
    geometry = replace(geometry, n_chan=512)
    spec = InjectionSpec(fwhm_max_hz=1.0, drift_mixture=((1.0, 0.3, 1.0),))
    with pytest.raises(signal_model.SignalPlacementError, match="fit"):
        draw_signal(np.random.default_rng(1), replace(spec, max_drift_attempts=1), geometry, "eti")
    params = draw_signal(np.random.default_rng(1), spec, geometry, "eti")
    assert np.max(track_hz(params, geometry)[::2]) < (512 - 0.5) * _DF
    with pytest.raises(signal_model.SignalPlacementError, match="fit"):
        draw_signal(np.random.default_rng(6), spec, replace(geometry, n_chan=2), "eti")


def test_tracks_coincide() -> None:
    geometry = StampGeometry(2, 4, 30, 1.0, 1.0, (0.0, 10.0))
    a = SignalParams(15.0, 0.0, 1.0, 10.0, (1.0, 0.0), "test")
    assert tracks_coincide(a, replace(a, f0_hz=15.05), geometry, 0.1, 0.99)
    assert not tracks_coincide(a, replace(a, f0_hz=15.125), geometry, 0.125, 0.0, width_factor=0)
    assert not tracks_coincide(a, replace(a, panel_amplitude=(0.0, 1.0)), geometry, 1.0, 0.0)
    # Cross during just the first row, away from the row midpoint.
    b = replace(a, f0_hz=14.75, drift_hz_s=1.0, panel_amplitude=(1.0, 1.0))
    assert tracks_coincide(a, b, geometry, 0.1, 0.24, width_factor=0)
    assert not tracks_coincide(a, b, geometry, 0.1, 0.25, width_factor=0)

    # Mean FWHM is 4 Hz, so widths catch this 3 Hz separation.
    wide = replace(a, f0_hz=18.0, fwhm_hz=7.0)
    assert tracks_coincide(a, wide, geometry, 0.1, 0.99)
    assert not tracks_coincide(a, wide, geometry, 0.1, 0.99, width_factor=0.75)
    assert tracks_coincide(a, wide, geometry, 3.1, 0.99, width_factor=0)


@pytest.mark.slow
def test_draw_and_render_throughput(
    geometry: StampGeometry, record_property: Callable[[str, float], None]
) -> None:
    rng = np.random.default_rng(460)
    spec = InjectionSpec()
    starts = observation_starts_from_gaps(spec.draw_gaps(rng), geometry.n_rows, geometry.dt_s)
    geometry = replace(geometry, obs_start_s=starts)
    started = perf_counter()
    cpu_started = process_time()
    params = [draw_signal(rng, spec, geometry, ("eti", "rfi")[i % 2]) for i in range(512)]
    draw_cpu_elapsed = process_time() - cpu_started
    draw_elapsed = perf_counter() - started
    record_property("draw_matched_signals_per_second", len(params) / draw_elapsed)
    record_property("draw_matched_signals_per_cpu_second", len(params) / draw_cpu_elapsed)
    print(  # noqa: T201
        f"Drew {len(params)} matched signals in {draw_elapsed:.3f} s "
        f"({len(params) / draw_elapsed:.0f} draws/s), using {draw_cpu_elapsed:.3f} CPU s "
        f"({len(params) / draw_cpu_elapsed:.0f} draws/CPU s)"
    )

    started = perf_counter()
    cpu_started = process_time()
    for p in params:
        render_signal(p, geometry, 1.0)
    cpu_elapsed = process_time() - cpu_started
    elapsed = perf_counter() - started
    rate = len(params) / elapsed
    record_property("render_signals_per_second", rate)
    record_property("render_signals_per_cpu_second", len(params) / cpu_elapsed)
    print(  # noqa: T201
        f"Rendered {len(params)} signals in {elapsed:.3f} s ({rate:.0f} signals/s), "
        f"using {cpu_elapsed:.3f} CPU s ({len(params) / cpu_elapsed:.0f} signals/CPU s)"
    )
    # About 2% of the isolated local CPU rates, with headroom for slower CI runners.
    assert len(params) / draw_cpu_elapsed >= 50, "Matched signal draws fell below 50 per CPU s"
    assert len(params) / cpu_elapsed >= 50, "Signal renders fell below 50 per CPU s"
