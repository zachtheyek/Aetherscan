"""Measure native track recovery and OFF counterpart detection on seeded cadences."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aetherscan import track_vetting as tv  # noqa: E402
from aetherscan.signal_model import (  # noqa: E402
    SignalParams,
    StampGeometry,
    add_signal,
    line_power_for_snr,
    matched_snr_per_obs,
    observation_starts_from_gaps,
)
from aetherscan.track_vetting import Candidate, VettingParams, vet_event  # noqa: E402

SCENARIOS = (
    "noise",
    "on_only_narrow",
    "on_only_wide",
    "variance_band",
    "mean_band",
    "ripple",
    "rfi_forest",
    "two_of_three",
)
ON = (0, 2, 4)
OFF = (1, 3, 5)
COUNTERPARTS = {
    "counterpart_1.0": (1.0, 30, OFF),
    "counterpart_0.5": (0.5, 30, OFF),
    "counterpart_0.2": (0.2, 30, OFF),
    "counterpart_0.1": (0.1, 30, OFF),
    "counterpart_0.05": (0.05, 30, OFF),
    "counterpart_1.0_snr12": (1.0, 12, OFF),
    "counterpart_0.2_snr12": (0.2, 12, OFF),
    "counterpart_one_off": (1.0, 30, (3,)),
}
# Append-only seed blocks after the two historical groups.
NEW = {
    **{
        f"ripple_{phase}_{line}": {
            "background": "ripple",
            "phase": offset,
            "noise": line == "noise",
            "ratio": 0.1 if line == "counterpart" else 0,
        }
        for phase, offset in (("crest", 275), ("zero", 550), ("trough", 825))
        for line in ("noise", "on", "counterpart")
    },
    **{
        f"subchannel_{offset}_{line}": {
            "offset": offset,
            "drift": 0.013,
            "ratio": 0.1 if line == "counterpart" else 0,
        }
        for offset in (0.25, 0.5)
        for line in ("on", "counterpart")
    },
    "near_frequency": {"off_offset": 3, "ratio": 0.2},
    "near_drift": {"off_drift": 0.007, "ratio": 0.2},
    "dropout_empty": {"dropout": True},
    "dropout_signal": {"dropout": True, "ratio": 1, "off": (5,)},
    **{f"single_off_{level}": {"ratio": level / 30, "off": (3,)} for level in (3, 6)},
    **{f"coverage_{level}": {"ratio": level / 30} for level in (1.5, 3, 6)},
    **{f"pedestal_{width}": {"pedestal": width} for width in (1, 8, 32, 128, 384)},
    "mean_edge": {"background": "mean_band", "offset": -200},
    "variance_outside": {"background": "variance_band", "offset": 500},
    "drift_crosses_sideband": {"drift": 0.18, "ratio": 0.1, "snr": 80},
}
ROUND3 = {
    **{
        f"neighbour_{where}_{kind}": {
            "neighbour": where,
            "ratio": 0.1 if kind == "counterpart" else 0.0,
        }
        for where in ("all", "off", "intermittent")
        for kind in ("on", "counterpart")
    },
    **{f"strong_neighbour_{d}": {"strong_neighbour": d, "ratio": 0.1} for d in (6, 12, 18, 24)},
    **{f"pedestal_{w}": {"pedestal": w} for w in (48, 64, 96)},
    **{
        f"step_{sign}{height}_{bank}_{distance}_{kind}": {
            "step": height / 100 * (1 if sign == "up" else -1),
            "distance": distance,
            "wide": bank == "wide",
            "noise": kind == "noise",
            "ratio": 0.1 if kind == "counterpart" else 0.0,
        }
        for sign in ("up", "down")
        for height in (6, 20)
        for bank in ("narrow", "wide")
        for distance in (0.5, 1, 1.5, 2, 3)
        for kind in ("noise", "counterpart")
    },
}
ROUND3["strong_neighbour_12_empty"] = {"strong_neighbour": 12, "ratio": 0.0}
for bank in ("narrow", "wide"):
    ROUND3[f"step_control_{bank}"] = {
        "step": 0.0,
        "distance": 1,
        "wide": bank == "wide",
        "ratio": 0.1,
    }
NEW.update(ROUND3)
V3_SCENARIOS = tuple(NEW)


def _round4_scenarios():
    matrix = {}

    def pair(name, **spec):
        for ratio in (0, 0.1):
            matrix[f"{name}_r{ratio}"] = {**spec, "ratio": ratio}

    pair("clean")
    for ratio in (0.05, 0.2):
        matrix[f"clean_r{ratio}"] = {"ratio": ratio}
    for sign, kind in ((1, "bump"), (-1, "dip")):
        for height, width, distance in product((5, 10, 20), (10, 30, 100), (4, 8, 16)):
            pair(
                f"{kind}_{height}_w{width}_d{distance}",
                pattern="box",
                height=sign * height / 100,
                span=width,
                distance=distance,
            )
    for height, distance in product((10, 20), (0, 4, 8)):
        pair(
            f"single_step_{height}_d{distance}",
            pattern="edge",
            height=height / 100,
            distance=distance,
        )
    for kind, periods, heights in (
        ("steps", (32, 80, 200), (5, 10, 20)),
        ("ripple", (32, 100, 400), (5, 10)),
    ):
        for period, height in product(periods, heights):
            pair(f"{kind}_{height}_p{period}", pattern=kind, span=period, height=height / 100)
    for kind, widths, sign in (("notch", (1, 2, 3, 8, 20), -1), ("plateau", (3, 8, 20), 1)):
        for half, height in product(widths, (5, 10, 20)):
            pair(
                f"{kind}_{height}_half{half}",
                pattern="centered",
                span=half,
                height=sign * height / 100,
            )
    for snr, spacing, start, where in product(
        (2, 4, 8, 25), (2, 3, 5, 10, 20), (3, 8), ("all", "off")
    ):
        pair(
            f"comb_{snr}_e{spacing}_d{start}_{where}",
            teeth=snr,
            spacing=spacing,
            distance=start,
            where=where,
        )
    for snr, width, distances in ((25, 3, (4, 8, 14)), (100, 1, (4, 12))):
        for distance in distances:
            pair(
                f"line_{snr}_w{width}_d{distance}", teeth=snr, distance=distance, tooth_width=width
            )
    return matrix


def round4_class(name: str) -> str:
    spec = ROUND4[name]
    pattern = spec.get("pattern")
    if pattern == "centered":
        kind = "notch" if spec["height"] < 0 else "plateau"
        return f"{kind}, half-width {spec['span']}"
    if pattern == "box":
        return "dip" if spec["height"] < 0 else "bump"
    if "spacing" in spec:
        return f"comb S/N {spec['teeth']}, lines in {spec['where']}"
    if "tooth_width" in spec:
        return "line"
    if set(spec) == {"ratio"}:
        return "clean"
    return {"edge": "single step", "steps": "steps", "ripple": "ripple"}[pattern]


ROUND4 = _round4_scenarios()
NEW.update(ROUND4)
DIAGNOSTICS = {
    **{f"on_controls_{m}": {"on_controls": m, "noise": True} for m in (80, 100)},
    **{f"drift_ratio_{r}": {"ratio": r, "drift": 0.013, "offset": 0.5} for r in (0.2, 0.5, 1)},
    **{
        f"native_{w}_{d}": {"width": w, "drift": d, "snr": 10}
        for w, d in product((1, 30), (0, 0.3, -2.5))
    },
    **{
        f"shape_{shape}_width_{w}": {"shape": shape, "width": w * 2.79, "ratio": 0.1}
        for shape, w in product((10, 400), (1, 32))
    },
    "valley": {"pattern": "symmetric_box", "distance": 8, "span": 30, "height": 0.05, "ratio": 0.1},
    "ridge": {"pattern": "symmetric_box", "distance": 8, "span": 30, "height": -0.05},
    "masked_neighbour": {"strong_neighbour": 9},
    "thermal_partial": {},
}
for shape, width in product((10, 400), (1, 32)):
    name = f"shape_{shape}_width_{width}"
    DIAGNOSTICS[name + "_on"] = {**DIAGNOSTICS[name], "ratio": 0}
for name, spec in ROUND3.items():
    if "step" in spec and spec.get("noise"):
        DIAGNOSTICS[name.removesuffix("_noise") + "_on"] = {**spec, "noise": False}
for wide, bank in ((False, "narrow"), (True, "wide")):
    positions = ("gap0.5", "gap1", "gap1.5", "gap2", "gap3", "control")
    for height, (index, position), ratio in product(
        (-20, -6, 6, 20), enumerate(positions), (0, 0.1)
    ):
        DIAGNOSTICS[f"repeated_step_{bank}_{height}_{position}_r{ratio}"] = {
            "matrix_index": index,
            "height": height / 100,
            "wide": wide,
            "ratio": ratio,
        }
DIAGNOSTICS["outside_drift_grid"] = {"drift": 4.2, "snr": 60}
NEW.update(DIAGNOSTICS)
OFF_STATUSES = ("present", "marginal", "absent", "undetermined")
PUBLISHED_EVENTS = 2000
SKY = 1.5e9
SIGMA = 1 / math.sqrt(51)


def geometry(channels):
    return StampGeometry(
        6, 16, channels, 2.79, 18.25, observation_starts_from_gaps((40,) * 5, 16, 18.25)
    )


def render(data, geom, snr, width, drift=0.0, channel=None, amplitude=(1, 0, 1, 0, 1, 0)):
    """Add signal in units of mean noise power before applying bandpass and row gains."""
    channel = geom.n_chan // 2 if channel is None else channel
    ref = geom.obs_start_s[2] + geom.n_rows * geom.dt_s / 2
    params = SignalParams(
        channel * geom.df_hz - drift * ref, drift, width, 1, amplitude, "synthetic"
    )
    reference = matched_snr_per_obs(params, geom, SIGMA, downsample=1)
    level = snr / max(reference[k] / amplitude[k] for k in ON if amplitude[k])
    add_signal(
        data, replace(params, snr=level), geom, line_power_for_snr(level, SIGMA, geom.n_rows)
    )


def background(geom, rng, scenario):
    x = np.linspace(-1, 1, geom.n_chan)
    shape = 1 + 0.15 * x
    if scenario == "ripple":
        shape += 0.10 * np.sin(np.arange(geom.n_chan) * 2 * np.pi / 1100)
    gains = shape * rng.uniform(0.96, 1.04, (6, 16, 1)) * rng.uniform(0.8, 1.2, (6, 1, 1))
    noise = rng.gamma(51, 1 / 51, (6, 16, geom.n_chan))
    middle = geom.n_chan // 2
    band = noise[..., middle - 200 : middle + 200]
    if scenario == "variance_band":
        band[:] = 1 + np.sqrt(2) * (band - 1)
    elif scenario == "mean_band":
        gains[..., middle - 200 : middle + 200] *= 1.3
    return noise, gains


def aperture_truth(template, geom, record, channel0):
    members = [
        (k, obs) for k, obs in enumerate(record.observations) if obs.status in ("seed", "confirmed")
    ]
    aperture = max(obs.width_channels for _, obs in members)
    row_times = (np.arange(geom.n_rows) + 0.5 - geom.n_rows / 2) * geom.dt_s
    measurements = []
    for k, obs in members:
        if obs.power_error is None or obs.power_error <= 0:
            continue
        center = (
            obs.model_frequency_hz
            - channel0
            + row_times
            * (obs.model_drift_hz_s + 0.5 * (record.drift_change_hz_s2 or 0.0) * row_times)
        ) / geom.df_hz
        left = np.floor(center - (aperture - 1) / 2 + 0.5).astype(int)
        cols = left[:, None] + np.arange(aperture)
        power = template[k, np.arange(geom.n_rows)[:, None], cols].sum(axis=1).mean()
        entry = {
            "residual": float(obs.power - power),
            "error": float(obs.power_error),
            "truth": float(power),
        }
        measurements.append(entry)
    return measurements


def run_event(case):
    scenario, channels, search, seed, snr, width, smoke = case
    rng = np.random.default_rng(seed)
    geom = geometry(channels)
    counterpart = COUNTERPARTS.get(scenario)
    spec = NEW.get(scenario, {})
    noise_only = scenario == "noise" or spec.get("noise", False)
    noise, gains = background(geom, rng, spec.get("background", scenario))
    if "shape" in spec:
        noise = rng.gamma(spec["shape"], 1 / spec["shape"], noise.shape)
    center = channels // 2 + spec.get("offset", 0)
    if "matrix_index" in spec:
        centers = ((np.arange(6) + 0.5) * channels / 6).astype(int)
        center = int(centers[spec["matrix_index"]])
    if "phase" in spec:
        center = round((channels // 2 - spec["phase"]) / 1100) * 1100 + spec["phase"]
    drift = spec.get("drift", 0)
    target = SKY + (center - channels // 2) * geom.df_hz
    ratio, _, off = counterpart or (spec.get("ratio", 0), snr, spec.get("off", OFF))
    template = np.zeros_like(noise)
    count_on = 2 if scenario == "two_of_three" else 3
    amplitude = tuple(
        float(k in ON and (count_on == 3 or k != 2)) if k in ON else ratio if k in off else 0
        for k in range(6)
    )
    if not noise_only:
        render(template, geom, snr, width, drift, center, amplitude)
        if "shape" in spec:
            template *= math.sqrt(51 / spec["shape"])
        if "off_offset" in spec or "off_drift" in spec:
            shifted = np.zeros_like(noise)
            render(
                shifted,
                geom,
                snr,
                width,
                spec.get("off_drift", drift),
                center + spec.get("off_offset", 0),
                amplitude,
            )
            for k in off:
                shifted[k] *= template[k].sum() / shifted[k].sum()
                template[k] = shifted[k]
    if "matrix_index" in spec:
        gap = 64 if spec["wide"] else 8
        distances = np.array([0.5, 1, 1.5, 2, 3]) * gap
        shape = np.ones(channels)
        axis = np.arange(channels)
        for pos, d in zip(centers, distances, strict=False):
            shape[(axis >= pos + d) & (axis < pos + channels / 12)] += spec["height"]
        gains = gains * shape
        for pos in centers:
            if pos != center:
                render(noise, geom, snr, width, channel=pos, amplitude=amplitude)
    x = np.arange(channels) - center
    pattern = spec.get("pattern")
    if pattern:
        span = spec.get("span", 1)
        distance = spec.get("distance", 0)
        if pattern in ("box", "symmetric_box"):
            axis = abs(x) if pattern == "symmetric_box" else x
            structure = (axis >= distance) & (axis < distance + span)
        elif pattern == "edge":
            structure = x >= distance
        elif pattern == "steps":
            structure = ((x + 8) // (span // 2)) % 2
        elif pattern == "ripple":
            structure = np.sin(2 * np.pi * x / span)
        else:
            structure = abs(x) <= span
        gains = gains * (1 + spec["height"] * structure)
    if "teeth" in spec:
        neighbour = np.zeros_like(noise)
        offsets = [spec["distance"]]
        if "spacing" in spec:
            offsets = [
                sign * d for d in range(spec["distance"], 60, spec["spacing"]) for sign in (-1, 1)
            ]
        for d in offsets:
            render(
                neighbour,
                geom,
                spec["teeth"],
                spec.get("tooth_width", 1),
                channel=center + d,
                amplitude=(1,) * 6,
            )
        if spec.get("where") == "off":
            neighbour[list(ON)] = 0
        noise += neighbour
    if "step" in spec:
        gap = 64 if spec["wide"] else 8
        x = np.arange(channels) - center
        gains *= (
            1 + 0.00005 * x.clip(-8192, 8192) + spec["step"] * (x >= round(spec["distance"] * gap))
        )
    if "neighbour" in spec or "strong_neighbour" in spec:
        nb = np.zeros_like(noise)
        where = spec.get("neighbour", "all")
        render(
            nb,
            geom,
            40 if "strong_neighbour" in spec else 25,
            1,
            channel=center + spec.get("strong_neighbour", 18 if where == "off" else 12),
            amplitude=(1,) * 6,
        )
        if where == "off":
            nb[list(ON)] = 0
        if where == "intermittent":
            nb[:, geom.n_rows // 2 :] = 0
        noise += nb
    if "pedestal" in spec:
        template += 0.5 * np.exp(
            -4 * np.log(2) * ((np.arange(channels) - center) / spec["pedestal"]) ** 2
        )
    if scenario == "rfi_forest":
        for offset in (-2300, -450, 200, 700, 2300):
            render(noise, geom, 80, 1, channel=channels // 2 + offset, amplitude=(1,) * 6)
    lo = int(np.clip(int(center) - search // 2, 0, channels - search))
    channel0 = SKY - channels // 2 * geom.df_hz
    data = (noise + template) * gains
    if spec.get("dropout"):
        data[5, :, : int(center) - 600] = 0
        data[5, :, int(center) + 600 :] = 0
    candidate = (
        None
        if noise_only
        else Candidate(
            target,
            max(3 * geom.df_hz, width / 2),
            drift,
            2 * geom.df_hz / (geom.n_rows * geom.dt_s),
        )
    )
    params = (
        VettingParams(max_drift_hz_s=max(0.04, abs(drift) + 0.01), widths=(1, 2, 4), max_passes=1)
        if smoke
        else VettingParams()
    )
    if scenario in ROUND4:
        params = VettingParams(max_drift_hz_s=0.04, widths=(1, 2, 4), max_passes=1 if smoke else 3)
    if "step" in spec:
        params = replace(params, widths=(16, 32, 64) if spec["wide"] else (1, 2))
    if "matrix_index" in spec:
        params = replace(
            params, widths=(16, 32, 64) if spec["wide"] else (1, 2), max_drift_hz_s=0.02
        )
    if scenario == "outside_drift_grid":
        params = replace(params, max_drift_hz_s=4)
    if "strong_neighbour" in spec and smoke:
        params = replace(params, max_passes=3)
    start = perf_counter()
    result = vet_event(data, geom, channel0, (lo, lo + search), params, candidate=candidate)
    elapsed = perf_counter() - start
    match = result.tracks[result.matched_track] if result.matched_track is not None else None
    measurements = (
        aperture_truth(template, geom, match, channel0)
        if match and match.mean_on_observations
        else []
    )
    record = {
        "scenario": scenario,
        "seed": seed,
        "channels": channels,
        "search_channels": search,
        "smoke": smoke,
        "truth": {
            "frequency_hz": target if not noise_only else None,
            "snr": 0 if noise_only else snr,
            "fwhm_hz": width,
            "on_count": count_on if not noise_only else 0,
        },
        "tier": result.tier,
        "reasons": list(result.reasons),
        "matched_off_status": match.off_status if match else None,
        "matched_members": sum(o.status in ("seed", "confirmed") for o in match.observations)
        if match
        else 0,
        "on_power_pulls": [m["residual"] / m["error"] for m in measurements],
        "on_power_measurements": measurements,
        "seconds": elapsed,
        "record": result.to_dict(),
    }
    if scenario == "thermal_partial":
        sample = rng.normal(size=(16, 200))
        mask = np.ones((16, 4), bool)
        mask[:4, 1::2] = False
        panel = tv._Panel(
            sample, sample, np.arange(16), np.ones(200, bool), np.zeros_like(sample, bool), ()
        )
        record["thermal_trial"] = {
            "error": tv._thermal_error(panel, np.full(16, 100), mask, 4, 1),
            "power": float(
                tv._collapse(sample[:, 100:104], mask) @ (4 * mask.sum(axis=0) / mask.sum())
            ),
        }
    if "on_controls" in spec:
        m = spec["on_controls"]
        panel = tv._flatten(data[0], np.zeros(channels, bool), params)
        tested = tv._window(
            panel, int(center), 0, 10, 2, (1, 2), 2, replace(params, min_tiles=m, max_tiles=m)
        )
        record["on_control_test"] = {
            "tiles": tested.tiles,
            "p": tested.p,
            "level": params.alpha_on / 6,
        }
    record["decision_tests"] = sorted(set(match.decision_tests)) if match else []
    if not noise_only:
        record["truth"]["drift_hz_s"] = drift
        record["truth"]["pedestal_fwhm_channels"] = spec.get("pedestal")
        record["truth"]["off_frequency_offset_channels"] = spec.get("off_offset", 0)
        record["truth"]["off_drift_hz_s"] = spec.get("off_drift", drift)
        record["truth"]["off_power_ratios"] = [amplitude[k] for k in OFF]
        if "pedestal" in spec:
            record["truth"]["off_power_ratios"] = [
                float(template[k].sum() / template[0].sum()) for k in OFF
            ]
        record["truth"]["offset_hz_by_off"] = [
            spec.get("off_offset", 0) * geom.df_hz
            + (spec.get("off_drift", drift) - drift) * (geom.obs_start_s[k] - geom.obs_start_s[2])
            for k in OFF
        ]
    record["off_power_measurements"] = []
    for j, k in enumerate(OFF):
        obs = match.observations[k] if match else None
        entry = {
            key: getattr(obs, key, None)
            for key in (
                "status",
                "offset_hz",
                "drift_offset_hz_s",
                "upper_limit",
                "upper_limit_thermal",
                "control_to_thermal",
                "surroundings_to_thermal",
                "reference_spread_sigma",
                "presence_estimate",
                "absence_estimate",
            )
        }
        entry.update(
            observation=k + 1,
            injected_ratio=None if noise_only else record["truth"]["off_power_ratios"][j],
            estimate=getattr(obs, "power_ratio", None),
            error=getattr(obs, "power_ratio_error", None),
            reasons=list(obs.reasons if obs else result.reasons),
        )
        record["off_power_measurements"].append(entry)
    return record


def _interval(count, total):
    if not total:
        return None
    iv = binomtest(count, total).proportion_ci()
    return [count / total, iv.low, iv.high]


def _coverage(rows):
    by_off = {}
    pooled = {"all": [0, 0], "conditional_not_present": [0, 0]}
    for j, k in enumerate(OFF):
        counts = {key: [0, 0] for key in pooled}
        for row in rows:
            measurement = row["off_power_measurements"][j]
            if "status" not in measurement:
                return "Unavailable for historical records without individual status and always-reported limits."
            limit = measurement.get("upper_limit")
            if limit is None:
                continue
            below = int(limit < row["truth"]["off_power_ratios"][j])
            for key, count in counts.items():
                if key == "all" or measurement["status"] != "present":
                    count[0] += below
                    count[1] += 1
        by_off[str(k + 1)] = {}
        for key, (below, n) in counts.items():
            by_off[str(k + 1)][key] = {
                "below": below,
                "measurable": n,
                "rate_95ci": _interval(below, n),
            }
            pooled[key][0] += below
            pooled[key][1] += n
    return {
        "by_observation_1_based": by_off,
        "pooled_dependent_below_total": pooled,
        "pooled_nominal_95ci": {k: _interval(*v) for k, v in pooled.items()},
    }


def _offset_summary(rows, found):
    recognized = [r for r in found if r["matched_off_status"] == "present"]
    offsets = {}
    for j, k in enumerate(OFF):
        pairs = [
            (r, r["off_power_measurements"][j])
            for r in recognized
            if r["off_power_measurements"][j].get("offset_hz") is not None
        ]
        if pairs:
            truth = pairs[0][0]["truth"]
            offsets[str(k + 1)] = {
                "n_window_peaks": len(pairs),
                "injected_hz": truth["offset_hz_by_off"][j],
                "mean_peak_hz": float(np.mean([m["offset_hz"] for _, m in pairs])),
                "injected_drift_hz_s": truth["off_drift_hz_s"] - truth["drift_hz_s"],
                "mean_peak_drift_hz_s": float(np.mean([m["drift_offset_hz_s"] for _, m in pairs])),
            }
    return {
        "recognition_95ci": _interval(len(recognized), len(rows)),
        "window_peaks_by_off": offsets,
    }


def _counterpart_summary(rows, found):
    statuses = Counter(r["matched_off_status"] for r in found)
    ratios = {ratio: [] for row in rows for ratio in row["truth"]["off_power_ratios"]}
    for row in found:
        for truth, measurement in zip(
            row["truth"]["off_power_ratios"], row["off_power_measurements"], strict=True
        ):
            ratios[truth].append(measurement)
    by_truth = {}
    for truth, measurements in sorted(ratios.items()):
        estimates = [m["estimate"] for m in measurements if m["estimate"] is not None]
        pulls = [
            (m["estimate"] - truth) / m["error"]
            for m in measurements
            if m["estimate"] is not None and m["error"] is not None and m["error"] > 0
        ]
        errors = [m["error"] for m in measurements if m.get("error") is not None]
        by_truth[str(truth)] = {
            "rms_reported_error": float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
            "observations": len(measurements),
            "estimate_mean_sd_count": (
                [float(np.mean(estimates)), float(np.std(estimates)), len(estimates)]
                if estimates
                else None
            ),
            "pull_mean_sd_count": (
                [float(np.mean(pulls)), float(np.std(pulls)), len(pulls)] if pulls else None
            ),
        }
    off_track = rows[0]["scenario"] in ("near_frequency", "near_drift")
    return {
        "coverage_truth_note": "Pooled includes zero-ratio OFFs; these cannot miss."
        if 0 in ratios
        else "Extended pedestal truth is total injected power, not model-aperture power."
        if rows[0]["truth"].get("pedestal_fwhm_channels")
        else "Injected line ratio.",
        "limit_miscoverage": "Not applicable to displaced line total power."
        if off_track
        else _coverage(found),
        **(_offset_summary(rows, found) if off_track else {}),
        "matched_off_status_95ci": {
            status: _interval(statuses[status], len(found)) for status in OFF_STATUSES
        },
        "matched_on_only_95ci": _interval(
            sum(r["record"]["tier"] == "on_only" for r in found), len(found)
        )
        if any(ratios)
        else None,
        **({"off_power_ratio_by_truth": by_truth} if not off_track else {}),
    }


def scenario_summary(rows):
    found = [r for r in rows if r["matched_off_status"] is not None]
    tiers = Counter(r["record"]["tier"] for r in rows)
    n = len(rows)

    def rate(count, total):
        return {"count": count, "total": total, "rate_95ci": _interval(count, total)}

    result = {
        "scenario": rows[0]["scenario"],
        "events": n,
        "seconds_per_event": float(np.mean([r["seconds"] for r in rows])),
        "tiers": {
            k: rate(tiers[k], n)
            for k in sorted(
                set(tiers) | {"on_only", "off_counterpart", "on_only_incomplete", "no_track"}
            )
        },
        "off_status": {
            k: rate(sum(r["matched_off_status"] == k for r in rows), n) for k in OFF_STATUSES
        },
        "unmatched": rate(n - len(found), n),
        "matched_members": Counter(r["matched_members"] for r in rows),
        "decisions": Counter(test for r in found for test in r.get("decision_tests", [])),
        "extra_track": rate(sum(len(r["record"]["tracks"]) > 1 for r in rows), n),
        "continued_search": rate(sum(r["record"]["n_passes"] > 1 for r in rows), n),
    }
    result["present_by_test"] = {
        name: rate(
            sum(
                r["matched_off_status"] == "present" and name in r.get("decision_tests", [])
                for r in found
            ),
            n,
        )
        for name in ("window", "joint", "single_fixed", "fixed_sum")
    }
    pulls = [v for row in rows for v in row["on_power_pulls"]]
    if pulls:
        on = [m for row in rows for m in row.get("on_power_measurements", [])]
        if on:
            result["on_power_rms_error"] = float(np.sqrt(np.mean([m["error"] ** 2 for m in on])))
            result["on_power_residual_sd"] = float(np.std([m["residual"] for m in on]))
        result["on_pull_mean_sd"] = [float(np.mean(pulls)), float(np.std(pulls))]
    if "thermal_trial" in rows[0]:
        result["thermal_partial_error"] = {
            "power_sd": float(np.std([r["thermal_trial"]["power"] for r in rows])),
            "rms_error": float(np.sqrt(np.mean([r["thermal_trial"]["error"] ** 2 for r in rows]))),
        }
    if "on_control_test" in rows[0]:
        tested = [r["on_control_test"] for r in rows if r["on_control_test"]["p"] is not None]
        result["false_confirmation"] = rate(sum(t["p"] <= t["level"] for t in tested), len(tested))
    if not rows[0]["truth"]["on_count"]:
        result["false_presence"] = rate(tiers["off_counterpart"], n)
    if "off_power_ratios" in rows[0]["truth"]:
        result.update(_counterpart_summary(rows, found))
        displaced = rows[0]["scenario"] in ("near_frequency", "near_drift")
        applicable = not displaced and not rows[0]["truth"].get("pedestal_fwhm_channels")
        if rows[0]["truth"].get("pedestal_fwhm_channels"):
            result["limit_miscoverage"] = "Not applicable to total pedestal power."
        if any(rows[0]["truth"]["off_power_ratios"]) and applicable:
            clear = [
                r
                for r in found
                if "clutter_gate" in r["record"].get("params", {})
                and all(
                    m.get("surroundings_to_thermal") is not None
                    and m["surroundings_to_thermal"] <= r["record"]["params"]["clutter_gate"]
                    for m in r["off_power_measurements"]
                )
            ]
            result["clutter_gate_clear"] = rate(len(clear), n)
            result["gate_clear_limit_miscoverage"] = _coverage(clear)
            costly = sum(
                r["record"]["tier"] == "on_only"
                and any(
                    m["upper_limit"] is not None and m["upper_limit"] < truth
                    for m, truth in zip(
                        r["off_power_measurements"], r["truth"]["off_power_ratios"], strict=True
                    )
                )
                for r in found
            )
            result["on_only_with_limit_below_truth"] = rate(costly, n)
        elif applicable:
            result["on_only_kept"] = rate(tiers["on_only"], n)
            result["false_presence"] = rate(tiers["off_counterpart"], n)
        result["quantiles_05_50_95"] = {}
        for field in (
            "upper_limit_thermal",
            "control_to_thermal",
            "surroundings_to_thermal",
            "reference_spread_sigma",
        ):
            values = [
                m[field]
                for r in found
                for m in r["off_power_measurements"]
                if m.get(field) is not None
            ]
            result["quantiles_05_50_95"][field] = (
                np.quantile(values, [0.05, 0.5, 0.95]).tolist() if values else None
            )
    return result


def _case_key(rec):
    return (
        rec["scenario"],
        rec["channels"],
        rec["search_channels"],
        rec["truth"]["snr"],
        rec["truth"]["fwhm_hz"],
        rec.get("smoke"),
    )


def summarise(records):
    groups = defaultdict(list)
    for rec in records:
        groups[_case_key(rec)].append(rec)
    for key, rows in groups.items():
        print(json.dumps({"case": key, **scenario_summary(rows)}, allow_nan=False), flush=True)


def _summarise_file(path):
    # A cluster matrix can contain hundreds of thousands of full vetting records.
    # Index byte offsets so interleaved cases also need only one case in memory.
    offsets = defaultdict(list)
    with path.open("rb") as stream:
        position = 0
        for line in stream:
            offsets[_case_key(json.loads(line))].append(position)
            position += len(line)
        for key, positions in offsets.items():
            rows = []
            for position in positions:
                stream.seek(position)
                rows.append(json.loads(stream.readline()))
            print(json.dumps({"case": key, **scenario_summary(rows)}, allow_nan=False), flush=True)


def published_tables(rows: list[dict]) -> str:
    """Render event and measurable-limit denominators separately."""
    groups = defaultdict(list)
    for row in rows:
        name = row["scenario"]
        groups[ROUND4[name]["ratio"] > 0, round4_class(name)].append(row)
    lines = []

    def in_order(item):
        (positive, label), _ = item
        return positive, [
            int(part) if part.isdigit() else part for part in re.split(r"(\d+)", label)
        ]

    classes = sorted(groups.items(), key=in_order)

    def line(*cells):
        lines.append("| " + " | ".join(map(str, cells)) + " |")

    def header(title, *cols):
        lines.extend([f"### {title}", ""])
        line(*cols)
        line(*["---"] * len(cols))

    def counts(r, key):
        if key in ("limits", "clear limits"):
            source = "limit_miscoverage" if key == "limits" else "gate_clear_limit_miscoverage"
            block = r[source]
            return None if isinstance(block, str) else block["pooled_dependent_below_total"]["all"]
        block = r["tiers"][key] if key in r["tiers"] else r[key]
        return block["count"], block["total"]

    def pool(cells, key):
        # One cell without coverage makes the pool unavailable: a sum over the rest would
        # read as the whole class.
        pairs = [counts(r, key) for r in cells]
        if any(pair is None for pair in pairs):
            return None
        return sum(p[0] for p in pairs), sum(p[1] for p in pairs)

    def pct(pair):
        if pair is None:
            return "n/a"
        a, b = pair
        return f"{100 * a / b:.1f}% ({a}/{b})" if b else "n/a (0/0)"

    def worst(cells, key, lowest=False, minimum=1):
        eligible = [r for r in cells if (pair := counts(r, key)) is not None and pair[1] >= minimum]
        if not eligible:
            return "n/a", "—"

        def fraction(r):
            a, b = counts(r, key)
            return a / b

        row = (min if lowest else max)(eligible, key=fraction)
        return pct(counts(row, key)), row["scenario"]

    on, off, inc = "on_only", "off_counterpart", "on_only_incomplete"
    costly, gate = "on_only_with_limit_below_truth", "clutter_gate_clear"
    header(
        "Without an injected counterpart",
        "Class",
        "Cells",
        "on_only pooled",
        "on_only lowest cell",
        "Incomplete pooled",
        "off_counterpart pooled",
        "off_counterpart highest cell",
        "No track pooled",
    )
    for (positive, label), cells in classes:
        if not positive:
            line(
                label,
                len(cells),
                pct(pool(cells, on)),
                worst(cells, on, True)[0],
                pct(pool(cells, inc)),
                pct(pool(cells, off)),
                worst(cells, off)[0],
                pct(pool(cells, "no_track")),
            )
    lines.append("")
    header(
        "With an injected counterpart",
        "Class",
        "Cells",
        "off_counterpart pooled",
        "off_counterpart lowest cell",
        "on_only pooled",
        "on_only highest cell",
        "Limits below truth pooled",
        "Highest cell",
        "No track pooled",
    )
    for (positive, label), cells in classes:
        if positive:
            line(
                label,
                len(cells),
                pct(pool(cells, off)),
                worst(cells, off, True)[0],
                pct(pool(cells, on)),
                worst(cells, on)[0],
                pct(pool(cells, "limits")),
                worst(cells, "limits")[0],
                pct(pool(cells, "no_track")),
            )
    lines.append("")
    header(
        "Costly errors and clutter",
        "Class",
        "Cells",
        "Costly pooled",
        "Worst cell",
        "Scenario",
        "Gate clear",
        "Missed limits when clear",
        "Worst clear cell (≥100 limits)",
    )
    positive_rows = [r for r in rows if ROUND4[r["scenario"]]["ratio"] > 0]
    partitions = [(label, cells) for (has, label), cells in classes if has]
    for label, cells in [
        *partitions,
        ("All", positive_rows),
        ("All notches", [r for r in positive_rows if r["scenario"].startswith("notch_")]),
        ("Outside notches", [r for r in positive_rows if not r["scenario"].startswith("notch_")]),
    ]:
        if cells:
            worst_rate, worst_name = worst(cells, costly)
            line(
                label,
                len(cells),
                pct(pool(cells, costly)),
                worst_rate,
                worst_name if pool(cells, costly)[0] else "—",
                pct(pool(cells, gate)),
                pct(pool(cells, "clear limits")),
                worst(cells, "clear limits", minimum=100)[0],
            )
    lines.append("")

    def detail(title, cells):
        header(
            title,
            "Scenario",
            "Events",
            "ON-only",
            "Incomplete",
            "Counterpart",
            "Costly",
            "Below / measurable",
            "Gate clear",
            "Below / measurable when clear",
        )
        for r in cells:
            has = ROUND4[r["scenario"]]["ratio"] > 0
            line(
                r["scenario"],
                r["events"],
                *(counts(r, k)[0] for k in (on, inc, off)),
                counts(r, costly)[0] if has else "—",
                pct(counts(r, "limits")),
                counts(r, gate)[0] if has else "—",
                pct(counts(r, "clear limits")) if has else "—",
            )
        lines.append("")

    detail(
        "Clean cells",
        sorted(
            (r for r in rows if round4_class(r["scenario"]) == "clean"),
            key=lambda r: ROUND4[r["scenario"]]["ratio"],
        ),
    )
    detail(
        "Notches, plateaus, neighbours and dense combs",
        [
            r
            for r in rows
            if (r["scenario"].startswith("notch_") and ROUND4[r["scenario"]]["ratio"])
            or (
                r["scenario"].startswith(("plateau_", "line_"))
                and not ROUND4[r["scenario"]]["ratio"]
            )
            or ("_e2_d3_" in r["scenario"] and ROUND4[r["scenario"]]["ratio"])
        ],
    )
    combs = [r for r in positive_rows if "spacing" in ROUND4[r["scenario"]]]
    if combs:
        header("Comb intervals", "Sample", "Count / total", "Rate", "Exact binomial 95% interval")

        def interval(label, pair):
            if pair is None:
                line(label, "n/a", "n/a", "n/a")
                return
            a, b = pair
            ci = _interval(a, b)
            line(
                label,
                f"{a}/{b}",
                f"{100 * ci[0]:.2f}%" if ci else "n/a",
                f"{100 * ci[1]:.2f}–{100 * ci[2]:.2f}%" if ci else "n/a",
            )

        clear = pool(combs, "clear limits")
        interval("All combs, clear cadences (limits)", clear)
        remaining = None
        if all(
            counts(r, "limits") is not None and counts(r, "clear limits") is not None for r in combs
        ):
            a, b = clear
            c, d = pool(combs, "limits")
            remaining = c - a, d - b
        interval("All combs, remaining cadences (limits)", remaining)
        for r in combs:
            if r["scenario"].startswith("comb_2_e2_d3_"):
                for k in ("clear limits", costly):
                    interval(r["scenario"] + " " + k, counts(r, k))
        lines.append("")
    times = [r["seconds_per_event"] for r in rows]
    header(
        "Vetting time per event",
        "Cell means",
        "Minimum",
        "Lower quartile",
        "Median",
        "Upper quartile",
        "Maximum",
        "Slowest scenario",
    )
    line(
        len(times),
        *(f"{v:.2f} s" for v in np.quantile(times, [0, 0.25, 0.5, 0.75, 1])),
        max(rows, key=lambda r: r["seconds_per_event"])["scenario"],
    )
    return "\n".join(lines)


def _seed_start(scenario: str, events: int, seed: int) -> int:
    names = (*SCENARIOS, *COUNTERPARTS, *NEW)
    block = events if scenario in SCENARIOS else max(events, PUBLISHED_EVENTS)
    return seed + names.index(scenario) * block


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scenario",
        choices=(
            *SCENARIOS,
            *COUNTERPARTS,
            *NEW,
            "round4",
            "diagnostics",
            "smoke",
            "round3",
            "all",
            "counterpart",
            "v3",
        ),
        default=None,
    )
    parser.add_argument(
        "--list-scenarios",
        action="store_true",
        help="list the selected scenarios without running them",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Reduced bank and one pass for local integration checks",
    )
    parser.add_argument("--events", type=int, default=None)
    parser.add_argument("--seed", type=int, default=500)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--channels", type=int, default=None)
    parser.add_argument("--search", type=int, default=None)
    parser.add_argument("--snr", type=float)
    parser.add_argument("--width", type=float)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--summarise", type=Path, nargs="?", const=Path("-"))
    parser.add_argument("--tables", type=Path, help="print Markdown tables from a round 4 summary")
    args = parser.parse_args()
    if args.tables is not None:
        with args.tables.open() as stream:
            print(published_tables([json.loads(line) for line in stream]))
        return
    if args.summarise is not None:
        if args.summarise == Path("-"):
            summarise(json.loads(line) for line in sys.stdin)
        else:
            _summarise_file(args.summarise)
        return
    groups = {
        "all": SCENARIOS,
        "counterpart": tuple(COUNTERPARTS),
        "v3": V3_SCENARIOS,
        "round3": tuple(ROUND3),
        "round4": tuple(ROUND4),
        "diagnostics": tuple(DIAGNOSTICS),
        "smoke": ("clean_r0", "notch_10_half3_r0.1"),
    }
    if args.scenario is None:
        args.scenario = "smoke" if args.smoke else "on_only_narrow"
        if args.list_scenarios:
            print("\n".join((*SCENARIOS, *COUNTERPARTS, *NEW)))
            return
    scenarios = groups.get(args.scenario, (args.scenario,))
    if args.list_scenarios:
        print("\n".join(scenarios))
        return
    args.smoke = args.smoke or args.scenario == "smoke"
    if args.events is None:
        args.events = 1 if args.smoke else 200
    if args.events < 1 or args.workers < 1:
        parser.error("provide positive event and worker counts and a search inside the slice")
    batches = []
    for scenario in scenarios:
        spec = NEW.get(scenario, {})
        width = (
            args.width
            or spec.get("width")
            or (32 * 2.79 if spec.get("wide") else 30 if scenario == "on_only_wide" else 1)
        )
        default_snr = 12 if scenario == "rfi_forest" else 30
        if scenario in COUNTERPARTS:
            default_snr = COUNTERPARTS[scenario][1]
        snr = args.snr or spec.get("snr", default_snr)
        seed_start = _seed_start(scenario, args.events, args.seed)
        if args.smoke:
            channels, search = 4096, 129
        elif "matrix_index" in spec:
            channels, search = (16384 if spec["wide"] else 4096), 129
        elif scenario in ROUND4:
            channels, search = 8192, 129
        else:
            channels, search = 16384 if scenario == "noise" else 65536, 4096
        channels = channels if args.channels is None else args.channels
        search = search if args.search is None else args.search
        if not 0 < search < channels:
            parser.error("provide a search inside the slice")
        if spec.get("wide"):
            channels = max(channels, 16384)
        batches.append((scenario, channels, search, seed_start, snr, width))
    writer = args.out.open("w") if args.out else nullcontext()
    executor = ProcessPoolExecutor(args.workers) if args.workers > 1 else nullcontext()
    with writer as stream, executor as pool:
        mapper = pool.map if pool else map
        for scenario, channels, search, seed_start, snr, width in batches:
            cases = (
                (scenario, channels, search, seed_start + j, snr, width, args.smoke)
                for j in range(args.events)
            )
            records = []
            for rec in mapper(run_event, cases):
                records.append(rec)
                if stream:
                    stream.write(json.dumps(rec, allow_nan=False) + "\n")
                    stream.flush()
            summarise(records)


if __name__ == "__main__":
    main()
