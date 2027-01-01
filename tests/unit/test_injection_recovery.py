"""CPU tests for physical injection, cascade and grid recovery, and bookkeeping."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import pickle
import runpy
import shutil
import signal
import sys
import weakref
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import h5py
import numpy as np
import pytest
from scipy.stats import binomtest

from aetherscan import injection_recovery as recovery
from aetherscan import location_probe as probe
from aetherscan import preprocessing as prep
from aetherscan import tile_grid
from aetherscan.config import LEGACY_PROPOSAL, InferenceConfig, ReproducibilityConfig, get_config
from aetherscan.pfb import gen_coarse_channel_response
from aetherscan.signal_model import InjectionSpec, SignalParams, StampGeometry, render_signal


class ArrayReader:
    def __init__(self, arrays):
        self.arrays = arrays

    def read_coarse_channel(self, path, time_bins, coarse_channel, coarse_width):
        start = coarse_channel * coarse_width
        return self.arrays[path][:time_bins, start : start + coarse_width]

    def read_span(self, paths, time_bins, start, end):
        for path in paths:
            yield self.arrays[path][:time_bins, start:end]


@pytest.fixture
def arrays_context():
    config = get_config()
    config.data.width_bin = config.inference.stamp_width = 512
    config.data.downsample_factor = 1
    config.inference.stat_threshold = 1
    config.inference.detection_window_size = 64
    config.inference.detection_step_size = 32
    config.inference.bandpass_method = "spline"
    config.inference.spline_order = 3
    axis = prep.CadenceGeometry(2048, 2, 4096, 1500.0, -3e-6, 2.0, (16,) * 6, (0,) * 6, (), ())
    paths = [f"obs{i}" for i in range(6)]
    rng = np.random.default_rng(20)
    arrays = {path: rng.chisquare(4, (16, 4096)).astype(np.float32) for path in paths}
    flatten, method, _ = probe.select_bandpass_flattener(config, axis)
    time = StampGeometry(6, 16, 4096, -3, 2, (0, 40, 80, 120, 160, 200))
    return probe.ProbeContext(
        paths,
        axis,
        config,
        flatten,
        method,
        {path: arr.dtype for path, arr in arrays.items()},
        ArrayReader(arrays),
    ), time


def _fake_scorer(stamps, starts, config, paths):
    n = len(stamps)
    values = np.array([stamp[0, 0].mean() for stamp in stamps])
    screened = values > 0.3
    yes = values > 0.5
    return SimpleNamespace(
        raw=values,
        screening=values,
        screened=screened,
        mc_mean=np.full(n, np.nan),
        mc_std=np.full(n, np.nan),
        decision=values,
        candidates=yes,
    ), np.zeros(n, dtype=bool)


@pytest.mark.parametrize("dtype", ["uint8", "int16", "uint64", "float32", "float64"])
def test_injecting_reads_match_across_boundary(dtype, tmp_path):
    geometry = StampGeometry(6, 16, 32, -1, 1, (0, 20, 40, 60, 80, 100))
    params = SignalParams(-15.0, -0.04, 4, 6, (1, 0, 1, 0, 1, 0), "eti")
    overlay = recovery.Overlay(0, render_signal(params, geometry, 100))
    paths = [str(i) for i in range(6)]
    values = np.arange(512).reshape(16, 32) % 14
    if dtype == "int16":
        values -= 10
    dtype = np.dtype(dtype)
    array = values.astype(dtype)
    if dtype == np.uint8:
        array[0, 15] = 254
    reader = recovery.InjectingReader(ArrayReader(dict.fromkeys(paths, array)), paths, (overlay,))
    span = list(reader.read_span(paths, 16, 0, 32))
    if dtype == np.uint64:
        # No round-trip through a float at powers above the exact float64 integer range.
        array[0, 15] = 2**64 - 2
        reader_array = list(reader.read_span(paths, 16, 0, 32))[0]
        assert reader_array[0, 15] == np.iinfo(dtype).max
        array[0, 15] = 1
        span = list(reader.read_span(paths, 16, 0, 32))
    for path, data in zip(paths, span, strict=True):
        actual = np.concatenate(
            [reader.read_coarse_channel(path, 16, c, 16) for c in (0, 1)], axis=1
        )
        assert actual.dtype == dtype
        assert actual.tobytes() == data.tobytes()
        assert next(reader.read_span([path], 16, 13, 22)).tobytes() == data[:, 13:22].tobytes()
    with h5py.File(tmp_path / "conversion.h5", "w") as handle:
        dataset = handle.create_dataset("data", shape=array.shape, dtype=dtype)
        dataset[:] = array + overlay.power[0]
        np.testing.assert_array_equal(span[0], dataset[:])
    assert np.any(span[0][:, :16] != array[:, :16])
    assert np.any(span[0][:, 16:] != array[:, 16:])
    assert span[1].tobytes() == array.tobytes()


@pytest.mark.parametrize("dtype", ["uint8", "float32"])
@pytest.mark.parametrize("delta", [-0.2, np.nan], ids=["negative", "nan"])
def test_add_power_rejects_invalid_delta(dtype, delta):
    with pytest.raises(ValueError, match="non-negative"):
        recovery._add_power(np.array([3, 3], dtype=dtype), np.array([0.2, delta]))


@pytest.mark.parametrize("dtype", ["uint8", "float32"])
def test_add_power_accepts_negative_zero(dtype):
    raw = np.array([3, 3], dtype=dtype)
    assert recovery._add_power(raw, np.array([-0.0, -0.0])).tobytes() == raw.tobytes()


def test_zero_amplitude_probe_parity(arrays_context, monkeypatch):
    context, time = arrays_context
    request = recovery.Request(recovery.Cell("eti", 30, (0, 0), (2, 5)), 0)
    item, reason = recovery.place_injection(
        context, time, InjectionSpec(matched_downsample=1), request, np.random.default_rng(52)
    )
    assert item is not None, reason
    item = replace(item, line_power=0.0)
    with recovery.energy_pool(context, workers=1) as execute:
        blocks, cache = recovery.collect_hits(context, execute, None, {item.channel})
        context.energy_cache.update(cache)
        baseline = recovery.placed_starts(context, blocks)
        (result,), joint, _ = recovery.measure_pass(
            context, execute, blocks, baseline, [item], _fake_scorer, batch_size=4
        )
    assert joint == baseline
    assert result["injected"] == result["joint"] == result["baseline"]
    width = context.config.inference.stamp_width
    frequency = context.axis.fch1 + context.axis.foff * item.reference
    reference = probe.prepare_location(context, frequency)
    actual = result["injected"]
    assert actual["raw_hit"] == reference.ed_would_propose
    assert actual["proposal_max_k2"] == reference.proposal_max_k2
    starts = [start for start in baseline if start <= item.reference < start + width]
    assert starts and actual["covering_starts"] == starts
    locations = [
        probe.prepare_location(
            context, context.axis.fch1 + context.axis.foff * (start + width // 2)
        )
        for start in starts
    ]
    monkeypatch.setattr(
        probe, "score_prepared_stamps", lambda *a, **k: _fake_scorer(*a[:2], *a[3:])
    )
    probe.score_locations(locations, None, context.config, context.h5_paths)
    for stamp, expected in zip(actual["stamps"], locations, strict=True):
        assert stamp["start"] == expected.stamp_start_bin
        for name in (
            "raw_rf_probability",
            "screening_probability",
            "mc_mean",
            "mc_std",
            "decision_probability",
        ):
            assert stamp[name] == recovery.finite(getattr(expected, name))
        for name in ("screen_pass", "mc_pass", "is_candidate"):
            assert stamp[name] == getattr(expected, name)


@pytest.mark.parametrize("drift,edge", [(-0.8, "left"), (0.8, "right")])
def test_matched_snr_and_reference_coverage(arrays_context, drift, edge):
    context, time = arrays_context
    context.config.data.downsample_factor = 8
    width = context.config.inference.stamp_width
    offset = int(width * context.config.inference.overlap_fraction)
    margin = width + offset
    spec = InjectionSpec(matched_downsample=8)
    request = recovery.Request(recovery.Cell("eti", 30, (drift, drift), (2, 7)), 0)
    injection, reason = recovery.place_injection(
        context, time, spec, request, np.random.default_rng(52)
    )
    assert injection is not None, reason
    plate = replace(time, n_chan=width)
    signal = render_signal(injection.params, plate, injection.line_power)
    averaged = signal.reshape(6, plate.n_rows, -1, 8).mean(axis=-1)
    snr = np.linalg.norm(averaged[::2], axis=(1, 2)) / (injection.noise_ref / np.sqrt(8))
    assert snr.mean() == pytest.approx(30, rel=1e-13)
    local_bin = round(
        (injection.params.f0_hz + drift * (time.obs_start_s[-1] + time.dt_s * time.n_rows) / 2)
        / time.df_hz
    )
    assert injection.reference == injection.plate_start + local_bin
    # A hit at either extreme of the placement envelope uses an actual emitted
    # start that covers the reference, including the half-open pixel convention.
    for coarse in (0, 1):
        origin = coarse * context.axis.coarse_channel_width
        ref = origin + (
            margin if edge == "left" else context.axis.coarse_channel_width - margin - 1
        )
        centre = ref + (width // 2 + offset if edge == "left" else -width // 2 - offset + 1)
        starts = recovery.placed_starts(
            context, {(context.h5_paths[0], coarse): [(centre, 5.0, 0.0)]}
        )
        covering = recovery.covering_starts(starts, ref, width)
        assert len(covering) == 1
        assert covering[0] == (ref if edge == "left" else ref - width + 1)
        assert all(
            origin <= start < start + width <= origin + context.axis.coarse_channel_width
            for start in covering
        )


@pytest.mark.parametrize("rule", ["deterministic", "mc_mean"])
def test_production_float32_cutoff(arrays_context, monkeypatch, rule):
    from aetherscan import inference, seeding  # noqa: PLC0415

    context, _ = arrays_context
    config = context.config
    config.inference.decision_score = rule
    config.inference.mc_draws = 2
    config.beta_vae.latent_dim = 8
    exact = np.float32(config.inference.classification_threshold)
    probabilities = np.array([exact, np.nextafter(exact, np.float32(1))])
    monkeypatch.setattr(seeding, "seed_tensorflow", lambda *_: None)
    monkeypatch.setattr(
        inference,
        "_predict_forest_proba",
        lambda *_: np.column_stack([1 - probabilities, probabilities]),
    )
    monkeypatch.setattr(
        inference,
        "_batched_mc_scores",
        lambda *_: np.repeat(probabilities.astype(np.float64)[:, None], 2, axis=1),
    )
    dummy = np.zeros((12, 8), dtype=np.float32)
    assets = probe.ScoringAssets(
        SimpleNamespace(_distributed_encode=lambda _stamps: (dummy, dummy)),
        SimpleNamespace(model=None),
        None,
    )
    scores, mc_pass = probe.score_prepared_stamps(
        np.zeros((2, 6, 16, 512), np.float32), [0, 8], assets, config, context.h5_paths
    )
    np.testing.assert_array_equal(scores.candidates, [False, True])
    np.testing.assert_array_equal(scores.screened, [True, True])
    np.testing.assert_array_equal(mc_pass, [False, True])


def test_native_worker_and_joint_k2_parity(arrays_context, tmp_path):
    context, _ = arrays_context
    render = np.zeros((6, 16, 10))
    render[:, 3, 3] = 1000
    one = recovery.Overlay(900, render)
    other = recovery.Overlay(2900, render)
    path = context.h5_paths[0]
    width = context.axis.coarse_channel_width
    data = context.reader.arrays[path]
    isolated = recovery.InjectingReader(context.reader, context.h5_paths, (one,))
    joint = recovery.InjectingReader(context.reader, context.h5_paths, (one, other))
    isolated_context = replace(context, reader=isolated, energy_cache={})
    joint_context = replace(context, reader=joint, energy_cache={})
    a = probe.energy_k2(isolated_context, path, 0)
    b = probe.energy_k2(joint_context, path, 0)
    np.testing.assert_array_equal(a, b)
    # Workers receive a picklable context and do their own reads.
    joint = pickle.loads(pickle.dumps(joint))
    path_on_disk = tmp_path / "joint.h5"
    with h5py.File(path_on_disk, "w") as handle:
        pixels = next(joint.read_span([path], 16, 0, data.shape[-1]))
        handle.create_dataset("data", data=pixels[:, None, :])
    config = context.config.inference
    hits, *_ = prep._energy_detect_channel_worker(
        (
            str(path_on_disk),
            0,
            width,
            16,
            context.bandpass_flatten,
            config.detection_window_size,
            config.detection_step_size,
            config.stat_threshold,
            False,
            (),
        )
    )
    replay, _ = recovery._channel_hits(joint_context, (path, 0, None, True))
    assert replay == hits


def test_merge_can_absorb_the_covering_raw_hit(arrays_context):
    context, _ = arrays_context
    path = context.h5_paths[0]
    context.config.inference.overlap_search = False
    hits = {(path, 0): [(1024, 5.0, 0.0), (1152, 8.0, 0.0)]}
    starts = recovery.placed_starts(context, hits)
    assert recovery.covering_starts(starts, 800, 512) == []
    assert (
        recovery.verdict(SimpleNamespace(ed_would_propose=True, proposal_max_k2=5.0), [], {}, 800)[
            "attribution"
        ]
        == "absorbed"
    )


def test_joint_merge_can_change_proposal_in_another_coarse_channel(arrays_context):
    context, _ = arrays_context
    path = context.h5_paths[0]
    context.config.inference.overlap_search = False
    baseline = {(path, 0): [], (path, 1): []}
    right = {(path, 1): [(position, 8.0, 0.0) for position in range(2048, 2689, 160)]}
    left = {(path, 0): [(1900, 8.0, 0.0)]}
    isolated = recovery.placed_starts(context, baseline, right)
    joint = recovery.placed_starts(context, baseline, {**left, **right})
    assert recovery.covering_starts(isolated, 2816, 512) == [2432]
    assert recovery.covering_starts(joint, 2816, 512) == []


def _measure_proposal(context, time, proposal, *, max_channels=2):
    context.config.inference.proposal = proposal
    cadence = recovery.Cadence("L", {"target": "SYNTHETIC"}, tuple(context.h5_paths))
    cell = recovery.Cell("eti", 80, (0, 0), (2, 5))
    requests = recovery.schedule([cadence], [cell], 4, 42)[cadence.identity]
    outcome = recovery.measure_cadence(
        cadence,
        replace(context, energy_cache={}),
        time,
        requests,
        InjectionSpec(matched_downsample=1),
        42,
        1,
        max_channels,
        _fake_scorer,
        4,
    )
    assert not outcome["misses"]
    assert len(outcome["records"]) == len(requests)
    return outcome["records"]


@pytest.mark.parametrize("stride", [2, 4, 8])
def test_covering_starts_matches_brute_force(stride):
    nchans, width = 27, 8
    starts = tile_grid.tile_starts(nchans, width, stride)
    for reference in range(nchans):
        expected = [start for start in starts if start <= reference < start + width]
        covering = recovery.covering_starts(starts, reference, width)
        assert covering == expected
        assert all(type(start) is int for start in covering)


@pytest.mark.parametrize(
    "overlap_search,overlap_fraction,tile_count", [(True, 0.5, 2), (True, 0.25, 4), (False, 0.5, 1)]
)
def test_grid_uses_covering_tiles(arrays_context, overlap_search, overlap_fraction, tile_count):
    context, time = arrays_context
    settings = context.config.inference
    settings.overlap_search = overlap_search
    settings.overlap_fraction = overlap_fraction
    width = settings.stamp_width
    grid = tile_grid.tile_starts(context.axis.nchans, width, width // tile_count).tolist()
    for row in _measure_proposal(context, time, "tile_grid"):
        reference = row["reference_bin"]
        starts = [start for start in grid if start <= reference < start + width]
        assert len(starts) == tile_count
        for name in ("injected", "joint", "baseline"):
            assert row[name]["covering_starts"] == starts
            assert [stamp["reference_offset"] for stamp in row[name]["stamps"]] == [
                reference - start for start in starts
            ]


def _grid_injection(context, time, reference):
    width = context.config.inference.stamp_width
    midpoint = width // 2
    return recovery.Injection(
        recovery.Request(recovery.Cell("eti", 80, (0, 0), (1, 1)), 0),
        reference // context.axis.coarse_channel_width,
        reference,
        SignalParams(midpoint * time.df_hz, 0, 1, 80, (1, 0, 1, 0, 1, 0), "eti"),
        reference - midpoint,
        2.0,
        1000.0,
        replace(time, n_chan=width),
        midpoint,
        midpoint + 1,
    )


@pytest.fixture
def notch_cadence(arrays_context, tmp_path):
    original, time = arrays_context
    config = original.config
    config.manager.n_processes = 1
    config.inference.skip_receiver_regions = True
    step = 2**-18
    paths = []
    for i, pixels in enumerate(original.reader.arrays.values()):
        path = str(tmp_path / f"obs{i}.h5")
        with h5py.File(path, "w") as handle:
            data = handle.create_dataset("data", data=pixels[:, None, :])
            data.attrs.update(
                fch1=1340 - step * 2980,
                foff=step,
                nchans=original.axis.nchans,
                nfpc=original.axis.coarse_channel_width,
                tstart=60000 + time.obs_start_s[i] / 86400,
                tsamp=time.dt_s,
            )
        paths.append(path)
    return recovery.Cadence(" l ", {"target": "SYNTHETIC"}, tuple(paths)), config


@pytest.fixture
def notch_window_statistics(monkeypatch):
    def window_statistics(channel, window_size, step_size):
        k2 = np.zeros((channel.shape[-1] - window_size) // step_size + 1)
        # On coarse channel 1 these begin at 2816 (skipped), 2944 (straddling),
        # and 3584 (fully searchable). The left flank of the straddler is skipped.
        k2[np.array([768, 896, 1536]) // step_size] = [3, 9, 7]
        return k2

    monkeypatch.setattr(prep, "_sliding_normality_k2", window_statistics)


@pytest.mark.parametrize("proposal", [LEGACY_PROPOSAL, "tile_grid"])
def test_receiver_skipping_pairs_placements(notch_cadence, proposal):
    cadence, config = notch_cadence
    config.inference.proposal = proposal
    cell = recovery.Cell("eti", 80, (0, 0), (2, 5))
    spec = InjectionSpec(matched_downsample=1)
    pairs = []
    for skip in (False, True):
        config.inference.skip_receiver_regions = skip
        context, time = recovery.open_cadence(cadence, config)
        pairs.append(
            [
                recovery.place_injection(
                    context, time, spec, recovery.Request(cell, trial), recovery.rng_for(42, trial)
                )
                for trial in range(8)
            ]
        )
    assert pairs[0] == pairs[1]
    assert all(item is not None for item, _ in pairs[1])
    assert {item.channel for item, _ in pairs[1]} == {0, 1}


def test_receiver_cascade_baseline_matches_pipeline(
    notch_cadence, notch_window_statistics, tmp_path, monkeypatch
):
    cadence, config = notch_cadence
    context, _ = recovery.open_cadence(cadence, config)
    assert context.band == "L"
    assert context.skipped_intervals == ((0, 2980),)
    read = Mock(wraps=context.reader.read_coarse_channel)
    monkeypatch.setattr(context.reader, "read_coarse_channel", read)
    with recovery.energy_pool(context, workers=1) as execute:
        blocks, _ = recovery.collect_hits(context, execute, None, set())
    assert [call.args[2] for call in read.call_args_list] == [1, 1, 1]
    hits = [hit for block in blocks.values() for hit in block]
    assert [hit[0] for hit in hits] == [2944, 3584] * 3
    starts = recovery.placed_starts(context, blocks)
    assert starts == [2688, 2944, 3072, 3328, 3584]

    worker = prep._energy_detect_channel_worker
    production_hits = []

    def capture_hits(task):
        output = worker(task)
        production_hits.extend(output[0])
        return output

    monkeypatch.setattr(prep, "_energy_detect_channel_worker", capture_hits)
    monkeypatch.setattr(prep, "get_db", Mock())
    monkeypatch.setattr(prep, "get_manager", Mock())
    config.checkpoint.save_tag = "test_receiver"
    config.inference.cadence_group_by_cols = ["Target", "Band"]
    key = ("SYNTHETIC", cadence.band)
    group = prep.CadenceGroup(key, list(cadence.paths), "catalog.csv", 6, True)
    result = prep.DataPreprocessor()._process_cadence(group, str(tmp_path / "stamps.npy"))
    sidecar = json.loads(Path(result.metadata_path).read_bytes())
    assert hits == production_hits
    assert len(hits) == sidecar["n_raw_hits"]
    assert starts == sidecar["stamp_starts"]


def test_receiver_cascade_verdicts(notch_cadence, notch_window_statistics):
    cadence, config = notch_cadence
    outcomes = []
    for skip in (False, True):
        config.inference.skip_receiver_regions = skip
        context, time = recovery.open_cadence(cadence, config)
        with recovery.energy_pool(context, workers=1) as execute:
            blocks, _ = recovery.collect_hits(context, execute, None, set())
            starts = recovery.placed_starts(context, blocks)
            rows = []
            for reference in (800, 2860, 3560):
                item = _grid_injection(context, time, reference)
                (result,), _, _ = recovery.measure_pass(
                    context, execute, blocks, starts, [item], _fake_scorer, 4
                )
                rows.append(result)
        outcomes.append(rows)

    skipped, straddler, searchable = outcomes[1]
    for verdict in skipped.values():
        assert verdict["attribution"] == "skipped_region"
        assert verdict["raw_hit"] is verdict["proposed"] is verdict["candidate"] is False
    for verdict in straddler.values():
        assert verdict["raw_hit"] is verdict["proposed"] is True
        assert verdict["covering_starts"] == [2688]
        assert verdict["attribution"] in {"candidate", "failed_decision", "screened_out"}
    assert searchable == outcomes[0][2]


def test_receiver_searched_miss_is_not_a_skipped_region(notch_cadence, monkeypatch):
    """With skipped regions present, an injection in the searchable part of the band that
    no stamp covers was searched and missed: it keeps `no_raw_hit` and stays in the
    denominator of the searched rate."""

    def window_statistics(channel, window_size, step_size):
        k2 = np.zeros((channel.shape[-1] - window_size) // step_size + 1)
        # One hit per coarse channel, 896 bins in: at 896 (inside the notch) and at 2944
        # (straddling its edge). The stamps of the second reach bin 3455 and no further.
        k2[896 // step_size] = 9
        return k2

    monkeypatch.setattr(prep, "_sliding_normality_k2", window_statistics)
    cadence, config = notch_cadence
    outcomes = []
    for skip in (False, True):
        config.inference.skip_receiver_regions = skip
        context, time = recovery.open_cadence(cadence, config)
        with recovery.energy_pool(context, workers=1) as execute:
            blocks, _ = recovery.collect_hits(context, execute, None, set())
            starts = recovery.placed_starts(context, blocks)
            assert starts == ([2688, 2944] if skip else [384, 640, 896, 2432, 2688, 2944])
            item = _grid_injection(context, time, 3800)
            (result,), _, _ = recovery.measure_pass(
                context, execute, blocks, starts, [item], _fake_scorer, 4
            )
        outcomes.append(result)
    for verdict in outcomes[1].values():
        assert verdict["attribution"] == "no_raw_hit"
        assert verdict["covering_starts"] == []
    assert outcomes[1] == outcomes[0]


def test_receiver_injected_hit_changes_the_proposal(notch_cadence, monkeypatch):
    """With the setting on, a hit that only the injection produces must reach the stamp
    placement: the injected verdict is proposed where the baseline is not."""

    def window_statistics(channel, window_size, step_size):
        # A statistic that follows the data: only a window holding the injected line fires.
        k2 = np.zeros((channel.shape[-1] - window_size) // step_size + 1)
        for j in range(len(k2)):
            if channel[:, j * step_size : j * step_size + window_size].max() > 100:
                k2[j] = 9
        return k2

    monkeypatch.setattr(prep, "_sliding_normality_k2", window_statistics)
    cadence, config = notch_cadence
    context, time = recovery.open_cadence(cadence, config)
    with recovery.energy_pool(context, workers=1) as execute:
        blocks, _ = recovery.collect_hits(context, execute, None, set())
        starts = recovery.placed_starts(context, blocks)
        assert starts == []
        item = _grid_injection(context, time, 3560)
        (result,), _, _ = recovery.measure_pass(
            context, execute, blocks, starts, [item], _fake_scorer, 4
        )
    assert result["baseline"]["proposed"] is False
    assert result["baseline"]["attribution"] == "no_raw_hit"
    for name in ("injected", "joint"):
        assert result[name]["raw_hit"] is result[name]["proposed"] is True
        assert result[name]["covering_starts"] == [3264, 3520]


def test_proposal_diagnostic_leaves_out_a_wholly_skipped_placement():
    """A hit at 3264 places stamps at 2752, 3008 and 3264. Only the first covers bin 2850,
    and it lies wholly inside the skipped run 0 to 3300, so production does not place it:
    the diagnostic must not say the location would be proposed."""
    k2 = np.full(63, np.nan)
    k2[(3264 - 2048) // 32] = 9.0
    arguments = (k2, 1, 2048, 32, 2850, 512, [-256, 0, 256], 4096)
    assert probe._max_k2_for_proposal(*arguments) == 9.0
    assert np.isnan(probe._max_k2_for_proposal(*arguments, ((0, 3300),)))
    # A run that ends one bin short of the stamp's last bin leaves the stamp in place.
    assert probe._max_k2_for_proposal(*arguments, ((0, 3262),)) == 9.0
    assert np.isnan(probe._max_k2_for_proposal(*arguments, ((0, 3263),)))

    # The run's first bin, too: a hit at 2944 covers bin 3220 only with its own stamp,
    # bins 2944 to 3455. A run from 2945 leaves that stamp's first bin searchable.
    k2 = np.full(63, np.nan)
    k2[(2944 - 2048) // 32] = 9.0
    arguments = (k2, 1, 2048, 32, 3220, 512, [-256, 0, 256], 4096)
    assert probe._max_k2_for_proposal(*arguments, ((2945, 4095),)) == 9.0
    assert np.isnan(probe._max_k2_for_proposal(*arguments, ((2944, 4095),)))


def test_prepare_location_does_not_propose_through_a_skipped_placement(notch_cadence, monkeypatch):
    def window_statistics(channel, window_size, step_size):
        k2 = np.zeros((channel.shape[-1] - window_size) // step_size + 1)
        # One hit per coarse channel, 1216 bins in: at 3264 on coarse channel 1.
        k2[1216 // step_size] = 9
        return k2

    monkeypatch.setattr(prep, "_sliding_normality_k2", window_statistics)
    cadence, config = notch_cadence
    context, _ = recovery.open_cadence(cadence, config)
    context = replace(context, skipped_intervals=((0, 3300),), energy_cache={})

    def proposes(reference):
        frequency = context.axis.fch1 + context.axis.foff * reference
        return probe.prepare_location(context, frequency, proposal_only=True).ed_would_propose

    # Only the stamp at 2752 covers bin 2850, and it lies wholly inside the skipped run.
    assert proposes(2850) is False
    # The stamp at 3008 covers bin 3100 and straddles the run's end, so it is placed.
    assert proposes(3100) is True


def test_receiver_grid_uses_searchable_starts(notch_cadence, monkeypatch):
    cadence, config = notch_cadence
    config.inference.proposal = "tile_grid"
    context, time = recovery.open_cadence(cadence, config)
    items = [_grid_injection(context, time, reference) for reference in (800, 2860, 3560)]
    placements = iter(items)
    monkeypatch.setattr(recovery, "place_injection", lambda *_: (next(placements), ""))
    measure_grid = Mock(wraps=recovery.measure_grid_pass)
    monkeypatch.setattr(recovery, "measure_grid_pass", measure_grid)
    width = config.inference.stamp_width
    full = tile_grid.tile_starts(context.axis.nchans, width, tile_grid.tile_stride(config))
    expected = tile_grid.searchable_starts(full, context.axis.fch1, context.axis.foff, width, "L")
    records = recovery.measure_cadence(
        cadence,
        context,
        time,
        [item.request for item in items],
        InjectionSpec(),
        42,
        1,
        2,
        _fake_scorer,
        4,
    )["records"]
    np.testing.assert_array_equal(measure_grid.call_args.args[1], expected)
    assert expected.size < full.size
    # Bins 800 and 2860 lie inside the notch (2860 under a straddling tile); 3560 does not.
    assert [record["reference_in_skipped_region"] for record in records] == [True, True, False]
    assert records[2]["injected"]["proposed"] is True
    for name in ("injected", "joint", "baseline"):
        assert records[0][name]["attribution"] == "skipped_region"
        assert records[0][name]["proposed"] is records[0][name]["candidate"] is False
        assert records[1][name]["covering_starts"] == [2560, 2816]
        assert records[1][name]["proposed"] is True
        assert records[1][name]["attribution"] != "skipped_region"


def test_unknown_receiver_band_skips_nothing(notch_cadence, caplog, capsys):
    cadence, config = notch_cadence
    with caplog.at_level(logging.WARNING):
        context, time = recovery.open_cadence(replace(cadence, band=" unknown "), config)
    # The tool's run announces an unknown band once; opening a cadence says nothing.
    assert caplog.records == []
    assert "Unknown" not in "".join(capsys.readouterr())
    assert context.band == "UNKNOWN"
    assert context.skipped_intervals == ()
    records = _measure_proposal(context, time, "tile_grid")
    assert all(record["reference_in_skipped_region"] is False for record in records)
    assert all(record["injected"]["proposed"] for record in records)


@pytest.mark.parametrize(
    "stage,screened,candidate",
    [
        ("candidate", True, True),
        ("invalid_stamp", False, False),
        ("failed_decision", True, False),
        ("screened_out", False, False),
    ],
)
def test_grid_verdict_fields(arrays_context, stage, screened, candidate):
    context, time = arrays_context
    item = _grid_injection(context, time, 800)
    if stage == "invalid_stamp":
        for array in context.reader.arrays.values():
            array.fill(0)
        item = replace(item, line_power=0.0)

    def scorer(stamps, starts, config, paths):
        scores, mc_pass = _fake_scorer(stamps, starts, config, paths)
        scores.screened[:] = screened
        scores.candidates[:] = candidate
        return scores, mc_pass

    (result,) = recovery.measure_grid_pass(context, np.array([0, 512, 1024]), [item], scorer, 4)
    assert result["joint"] == result["injected"]
    assert result["joint"] is not result["injected"]
    # Down to the stamps: an in-place edit of one verdict must not rewrite the other.
    assert result["joint"]["stamps"] is not result["injected"]["stamps"]
    assert result["joint"]["stamps"][0] is not result["injected"]["stamps"][0]
    assert result["joint"]["covering_starts"] is not result["injected"]["covering_starts"]
    for verdict in result.values():
        assert verdict["raw_hit"] is None
        assert verdict["proposal_max_k2"] is None
        assert verdict["proposed"] is True
        assert verdict["candidate"] is candidate
        assert verdict["attribution"] == stage


def test_grid_verdict_without_a_covering_tile():
    verdict = recovery.verdict(None, [], {}, 0)
    assert verdict["attribution"] == "no_tile"
    assert verdict["proposed"] is False
    assert verdict["candidate"] is False


def test_grid_scores_clean_baseline(arrays_context, monkeypatch):
    context, time = arrays_context
    for array in context.reader.arrays.values():
        array.fill(2)
    # Keep native pixel levels for this scorer, while exercising extraction and overlay reads.
    monkeypatch.setattr(probe, "normalize_stamp", lambda pixels, config: pixels)

    def scorer(stamps, starts, config, paths):
        scores, mc_pass = _fake_scorer(stamps, starts, config, paths)
        scores.raw = stamps.max(axis=(1, 2, 3))
        scores.candidates = scores.raw > 10
        return scores, mc_pass

    items = [_grid_injection(context, time, reference) for reference in (800, 2848)]
    results = recovery.measure_grid_pass(
        context, np.array([512, 768, 2560, 2816]), items, scorer, 4
    )
    assert len(results) == 2
    for result in results:
        assert result["injected"]["candidate"] is True
        assert result["baseline"]["candidate"] is False
        assert [stamp["raw_rf_probability"] for stamp in result["baseline"]["stamps"]] == [2, 2]
        assert all(stamp["raw_rf_probability"] > 10 for stamp in result["injected"]["stamps"])


def test_grid_cadence_bypasses_energy_detection(arrays_context, monkeypatch):
    for name in ("energy_pool", "collect_hits", "placed_starts"):
        monkeypatch.setattr(recovery, name, Mock(side_effect=AssertionError(name)))
    records = _measure_proposal(*arrays_context, "tile_grid")
    assert all(row["injected"]["proposed"] for row in records)


def test_same_seed_places_both_proposals_identically(arrays_context):
    cascade = _measure_proposal(*arrays_context, LEGACY_PROPOSAL)
    grid = _measure_proposal(*arrays_context, "tile_grid")
    fields = ("reference_bin", "signal", "line_power", "pass", "coarse_channel")
    assert [[row[name] for name in fields] for row in grid] == [
        [row[name] for name in fields] for row in cascade
    ]
    for records in (cascade, grid):
        assert any(row["injected"]["stamps"] for row in records)
        for row in records:
            for name in ("injected", "joint", "baseline"):
                for stamp in row[name]["stamps"]:
                    assert stamp["reference_offset"] == row["reference_bin"] - stamp["start"]


def test_grid_respects_channels_per_pass(arrays_context):
    cascade = _measure_proposal(*arrays_context, LEGACY_PROPOSAL, max_channels=1)
    grid = _measure_proposal(*arrays_context, "tile_grid", max_channels=1)
    assert len({row["coarse_channel"] for row in grid}) == 2
    grid_passes = [row["pass"] for row in grid]
    assert len(set(grid_passes)) == len(grid)
    assert grid_passes == [row["pass"] for row in cascade]


def test_grid_pass_scores_shared_tile_once_per_context(arrays_context):
    context, time = arrays_context
    items = [_grid_injection(context, time, reference) for reference in (2047, 2048)]
    scorer = Mock(wraps=_fake_scorer)
    results = recovery.measure_grid_pass(context, np.array([1536, 1792, 2048]), items, scorer, 4)
    assert [call.args[1] for call in scorer.call_args_list] == [[1536, 1792, 2048]] * 2
    for result, offset in zip(results, (255, 256), strict=True):
        for verdict in result.values():
            (shared,) = [stamp for stamp in verdict["stamps"] if stamp["start"] == 1792]
            assert shared["reference_offset"] == offset


def test_open_grid_cadence_skips_bandpass(arrays_context, tmp_path, monkeypatch):
    original, time = arrays_context
    config, axis = original.config, original.axis
    config.inference.proposal = "tile_grid"
    config.inference.bandpass_method = "pfb"
    paths = []
    for index, (name, pixels) in enumerate(original.reader.arrays.items()):
        path = tmp_path / f"{name}.h5"
        with h5py.File(path, "w") as handle:
            dset = handle.create_dataset("data", data=pixels[:, None, :])
            dset.attrs.update(
                fch1=axis.fch1,
                foff=axis.foff,
                nchans=axis.nchans,
                nfpc=axis.coarse_channel_width,
                tsamp=time.dt_s,
                tstart=60000 + time.obs_start_s[index] / 86400,
            )
        paths.append(str(path))
    cadence = recovery.Cadence("L", {"target": "SYNTHETIC"}, tuple(paths))
    select = Mock(side_effect=RuntimeError("bandpass selector called"))
    monkeypatch.setattr(probe, "select_bandpass_flattener", select)

    context, time = recovery.open_cadence(cadence, config)
    assert context.bandpass_method == "none"
    with pytest.raises(RuntimeError, match="tile grid does not flatten the bandpass"):
        context.bandpass_flatten(np.empty((0, 0)))
    records = _measure_proposal(context, time, "tile_grid")
    assert all(row["bandpass"] is None for row in records)
    select.assert_not_called()

    config.inference.proposal = LEGACY_PROPOSAL
    with pytest.raises(RuntimeError, match="bandpass selector called"):
        recovery.open_cadence(cadence, config)
    select.assert_called_once_with(config, context.axis)


def test_results_stable_across_batch_sizes_order_and_resume(arrays_context, tmp_path):
    context, time = arrays_context
    cadences = [recovery.Cadence("L", {"name": str(i)}, (str(i),)) for i in range(2)]
    cell = recovery.Cell("eti", 80, (0, 0), (2, 5))
    spec = InjectionSpec(matched_downsample=1)
    schedule = recovery.schedule(cadences, [cell], 4, 42)
    assert schedule == recovery.schedule(cadences[::-1], [cell], 4, 42)

    def measure(cadence, batch_size):
        return recovery.measure_cadence(
            cadence,
            replace(context, energy_cache={}),
            time,
            schedule[cadence.identity],
            spec,
            42,
            1,
            2,
            _fake_scorer,
            batch_size,
        )

    pristine = tmp_path / "pristine"
    interrupted = tmp_path / "interrupted"
    pristine_outcomes = list(
        recovery.checkpointed(pristine, {"seed": 42}, cadences, partial(measure, batch_size=1))
    )

    def crash_on_second(cadence):
        if cadence == cadences[1]:
            raise KeyboardInterrupt
        return measure(cadence, 64)

    with pytest.raises(KeyboardInterrupt):
        list(recovery.checkpointed(interrupted, {"seed": 42}, cadences, crash_on_second))
    resumed_outcomes = list(
        recovery.checkpointed(
            interrupted, {"seed": 42}, cadences[::-1], partial(measure, batch_size=64)
        )
    )
    assert [outcome for _, outcome in pristine_outcomes] == [
        outcome for _, outcome in resumed_outcomes
    ]
    for directory, outcomes in ((pristine, pristine_outcomes), (interrupted, resumed_outcomes)):
        records = [item for _, outcome in outcomes for item in outcome["records"]]
        assert len(records) == 4
        assert all(row["injected"] == row["joint"] for row in records)
        recovery.atomic_lines(directory / "records.jsonl", map(recovery.json_line, records))
        summary = recovery.summarize(records, {"L"}, [cell], 4, {"seed": 42}, [], [])
        recovery.atomic_lines(directory / "summary.json", [recovery.json_line(summary)])
    for name in ("records.jsonl", "summary.json"):
        assert (pristine / name).read_bytes() == (interrupted / name).read_bytes()
    with pytest.raises(ValueError, match="Resume inputs differ"):
        list(
            recovery.checkpointed(
                interrupted, {"seed": 43}, cadences, partial(measure, batch_size=1)
            )
        )


def test_resume_rejects_different_number_encoding(tmp_path):
    list(recovery.checkpointed(tmp_path, {"grid": [{"snr": 10}]}, [], Mock()))
    manifest = tmp_path / "checkpoints" / "run.json"
    original = manifest.read_bytes()
    with pytest.raises(ValueError, match="Resume inputs differ"):
        list(recovery.checkpointed(tmp_path, {"grid": [{"snr": 10.0}]}, [], Mock()))
    assert manifest.read_bytes() == original


def test_resume_accepts_another_spelling_outside_the_grid(tmp_path):
    grid = [{"snr": 10}]
    list(recovery.checkpointed(tmp_path, {"grid": grid, "spec": {"fwhm_min_hz": 1.0}}, [], Mock()))
    # Only the grid's encoding enters the random streams and the record keys.
    list(recovery.checkpointed(tmp_path, {"grid": grid, "spec": {"fwhm_min_hz": 1}}, [], Mock()))
    with pytest.raises(ValueError, match="Resume inputs differ"):
        list(
            recovery.checkpointed(tmp_path, {"grid": grid, "spec": {"fwhm_min_hz": 2}}, [], Mock())
        )


def test_checkpoints_without_manifest_are_refused(tmp_path):
    cadence = recovery.Cadence("L", {"target": "SYNTHETIC"}, ("obs0",))
    directory = tmp_path / "checkpoints"
    directory.mkdir()
    checkpoint = directory / f"{cadence.identity}.json"
    original = b'{"records":[],"misses":[],"skip":null}\n'
    checkpoint.write_bytes(original)

    measure = Mock()
    with pytest.raises(ValueError, match="Checkpoints without a run manifest"):
        list(recovery.checkpointed(tmp_path, {"seed": 42}, [cadence], measure))
    assert list(directory.iterdir()) == [checkpoint]
    assert checkpoint.read_bytes() == original
    measure.assert_not_called()


def test_pass_local_rendering_matches_eager_records_and_bounds_overlays(
    arrays_context, monkeypatch
):
    context, time = arrays_context
    cadence = recovery.Cadence("L", {"target": "SYNTHETIC"}, tuple(context.h5_paths))
    cell = recovery.Cell("eti", 80, (0, 0), (2, 5))
    requests = [recovery.Request(cell, index) for index in range(8)]
    spec = InjectionSpec(matched_downsample=1)
    pass_size = 2

    def measure():
        outcome = recovery.measure_cadence(
            cadence,
            replace(context, energy_cache={}),
            time,
            requests,
            spec,
            42,
            1,
            pass_size,
            _fake_scorer,
            4,
        )
        assert not outcome["misses"]
        assert len(outcome["records"]) == len(requests)
        assert len({row["pass"] for row in outcome["records"]}) > 1
        return b"".join(recovery.json_line(row).encode() for row in outcome["records"])

    place = recovery.place_injection
    eager = {}

    def place_and_render(*args):
        item, reason = place(*args)
        if item is not None:
            plate = replace(time, n_chan=context.config.inference.stamp_width)
            power = render_signal(item.params, plate, item.line_power)[:, :, item.lo : item.hi]
            eager[item.request.trial] = recovery.Overlay(item.plate_start + item.lo, power.copy())
        return item, reason

    with monkeypatch.context() as patch:
        patch.setattr(recovery, "place_injection", place_and_render)
        patch.setattr(recovery.Injection, "render", lambda item: eager[item.request.trial])
        expected = measure()
        assert len(eager) > pass_size
    eager.clear()

    render = recovery.Injection.render
    rendered = []

    def track_overlay(item):
        overlay = render(item)
        assert overlay.power.dtype == np.float64
        rendered.append(weakref.ref(overlay.power))
        assert sum(ref() is not None for ref in rendered) <= pass_size
        return overlay

    monkeypatch.setattr(recovery.Injection, "render", track_overlay)
    assert measure() == expected
    assert len(rendered) == len(requests)
    assert all(ref() is None for ref in rendered)


def test_parallel_energy_pool_uses_spawn_and_closes_workers(arrays_context, monkeypatch):
    context, _ = arrays_context
    pool = Mock()
    pool.imap.return_value = iter([([], None)])
    spawn = Mock()
    spawn.Pool.return_value = pool
    get_context = Mock(return_value=spawn)
    monkeypatch.setattr(recovery.multiprocessing, "get_context", get_context)

    tasks = [(context.h5_paths[0], 0, None, False)]
    with recovery.energy_pool(context, workers=2) as execute:
        assert list(execute(tasks)) == [([], None)]
    get_context.assert_called_once_with("spawn")
    spawn.Pool.assert_called_once_with(2, initializer=recovery._init_worker, initargs=(context,))
    pool.imap.assert_called_once_with(recovery._worker_hits, tasks, chunksize=1)
    assert pool.method_calls[-2:] == [("terminate", (), {}), ("join", (), {})]

    handlers = {signum: signal.getsignal(signum) for signum in (signal.SIGINT, signal.SIGTERM)}
    monkeypatch.setattr(recovery, "_worker_context", None, raising=False)
    try:
        signal.signal(signal.SIGINT, signal.default_int_handler)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        recovery._init_worker(context)
        assert signal.getsignal(signal.SIGINT) == signal.SIG_IGN
        assert signal.getsignal(signal.SIGTERM) == signal.SIG_DFL
    finally:
        for signum, handler in handlers.items():
            signal.signal(signum, handler)


def test_summary_empty_partial_intervals_and_baseline():
    cell = recovery.Cell("eti", 30, (0.0, 0.0), (2.0, 5.0))
    hit = {"proposed": True, "candidate": True, "attribution": "candidate"}
    no = {"proposed": False, "candidate": False, "attribution": "no_raw_hit"}
    records = [
        {"band": "L", "cell": asdict(cell), "injected": hit, "baseline": baseline, "joint": joint}
        for baseline, joint in ((hit, hit), (no, no))
    ]
    summary = recovery.summarize(
        records, {"L", "X"}, [cell], 5, {}, [{"path": "bad.h5", "detail": "unreadable"}], []
    )
    partial, empty = summary["cells"]
    assert (partial["measured"], partial["missing"]) == (2, 3)
    assert partial["candidate_given_proposed"]["ci95"] == list(binomtest(2, 2).proportion_ci())
    assert partial["net_candidate"]["ci95"] == list(binomtest(1, 2).proportion_ci())
    assert partial["baseline_candidate"]["count"] == 1
    assert partial["interactions"] == {"either": 1, "proposed": 1, "candidate": 1}
    assert empty["proposed"] == {"count": 0, "total": 0, "rate": None, "ci95": [None, None]}
    assert empty["missing"] == 5
    assert summary["read_errors"] == {"bad.h5": ["unreadable"]}


def test_probe_context_searches_a_coarse_channel_to_its_last_bin(arrays_context):
    context, _ = arrays_context
    # Coarse channel 0 is bins 0 to 2047. A skipped run that ends at 2047 contains it; one
    # that ends at 2046 leaves its last bin searchable, so the channel is kept whole.
    assert not replace(context, skipped_intervals=((0, 2047),)).searches_coarse_channel(0)
    assert replace(context, skipped_intervals=((0, 2046),)).searches_coarse_channel(0)
    assert replace(context, skipped_intervals=((0, 2047),)).searches_coarse_channel(1)


def test_open_cadence_carries_no_intervals_with_the_setting_off(notch_cadence, monkeypatch):
    cadence, config = notch_cadence
    config.inference.skip_receiver_regions = False
    context, _ = recovery.open_cadence(cadence, config)
    assert context.skipped_intervals == ()
    read = Mock(wraps=context.reader.read_coarse_channel)
    monkeypatch.setattr(context.reader, "read_coarse_channel", read)
    with recovery.energy_pool(context, workers=1) as execute:
        recovery.collect_hits(context, execute, None, set())
    # Every coarse channel of every ON observation is read, the notch included.
    assert [call.args[2] for call in read.call_args_list] == [0, 1] * 3


def test_prepare_location_does_not_read_a_left_out_coarse_channel(notch_cadence, monkeypatch):
    cadence, config = notch_cadence
    context, _ = recovery.open_cadence(cadence, config)
    read = Mock(wraps=context.reader.read_coarse_channel)
    monkeypatch.setattr(context.reader, "read_coarse_channel", read)
    # Bin 1000 and every hit position that could place a stamp over it lie in coarse
    # channel 0, which is wholly inside the notch.
    frequency = context.axis.fch1 + context.axis.foff * 1000
    result = probe.prepare_location(context, frequency, proposal_only=True)
    assert result.ed_would_propose is False
    assert 0 not in [call.args[2] for call in read.call_args_list]


@pytest.mark.parametrize(
    ("raw_hit", "in_region", "attribution"),
    [
        # A stamp the pipeline would place covers the bin and merging removed its hit: the
        # trial was searched, also when the bin lies in a skipped region under a straddler.
        (True, True, "absorbed"),
        (True, False, "absorbed"),
        (False, True, "skipped_region"),
        (False, False, "no_raw_hit"),
        (None, True, "skipped_region"),
        (None, False, "no_tile"),
    ],
)
def test_verdict_without_a_covering_stamp(raw_hit, in_region, attribution):
    raw = None if raw_hit is None else SimpleNamespace(ed_would_propose=raw_hit, proposal_max_k2=9)
    reference = 2850 if in_region else 3500
    result = recovery.verdict(raw, [], {}, reference, ((0, 3300),))
    assert result["attribution"] == attribution
    assert result["proposed"] is result["candidate"] is False
    # With no skipped regions the same inputs give what they always gave.
    plain = recovery.verdict(raw, [], {}, reference)
    expected = {True: "absorbed", False: "no_raw_hit", None: "no_tile"}[raw_hit]
    assert plain["attribution"] == expected


def test_receiver_summary_rate_uses_searched_placements():
    cell = recovery.Cell("eti", 30, (0, 0), (2, 5))
    records = []
    # An absorbed trial was searched: it stays in the denominator of the searched rate.
    for stage in ("candidate", "no_raw_hit", "absorbed", "skipped_region"):
        candidate = stage == "candidate"
        result = {"proposed": candidate, "candidate": candidate, "attribution": stage}
        records.append(
            {
                "band": "L",
                "cell": asdict(cell),
                "injected": result,
                "joint": result,
                "baseline": result,
            }
        )
    provenance = {"config": {"inference": {"skip_receiver_regions": True}}}
    summary = recovery.summarize(records, ["L", "X"], [cell], 4, provenance, [], [])
    row, empty = summary["cells"]
    assert row["attribution"] == {
        "candidate": 1,
        "no_raw_hit": 1,
        "absorbed": 1,
        "skipped_region": 1,
    }
    assert row["candidate"]["total"] == 4
    assert row["candidate_given_searched"] == recovery.interval(1, 3)
    assert empty["candidate_given_searched"] == recovery.interval(0, 0)
    assert summary["provenance"] == provenance

    provenance["config"]["inference"]["skip_receiver_regions"] = False
    (row,) = recovery.summarize(records[:2], ["L"], [cell], 3, provenance, [], [])["cells"]
    assert "skipped_region" not in row["attribution"]
    assert "candidate_given_searched" not in row


@pytest.mark.parametrize("saved", [False, True])
def test_resume_rejects_receiver_skipping_change(tmp_path, saved):
    cadence = recovery.Cadence("L", {}, tuple("abcdef"))
    provenance = {"config": {"inference": {"skip_receiver_regions": saved}}}
    measure = Mock(return_value={"records": [], "misses": [], "skip": None})
    list(recovery.checkpointed(tmp_path, provenance, [cadence], measure))
    manifest = tmp_path / "checkpoints" / "run.json"
    assert json.loads(manifest.read_bytes()) == provenance
    with pytest.raises(ValueError, match="Resume inputs differ"):
        changed = {"config": {"inference": {"skip_receiver_regions": not saved}}}
        list(recovery.checkpointed(tmp_path, changed, [cadence], measure))
    measure.assert_called_once_with(cadence)
    assert json.loads(manifest.read_bytes()) == provenance


def test_cli_catalog_exclusions_and_partial_outputs(tmp_path, monkeypatch, arrays_context):
    context, time = arrays_context
    config = context.config
    catalog = tmp_path / "cadences.csv"
    with catalog.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                *config.inference.cadence_group_by_cols,
                config.inference.cadence_h5_path_col,
            ],
        )
        writer.writeheader()
        for j, (target, session) in enumerate(
            (
                ("KEPT", "GOOD"),
                ("BLOCKED_TARGET", "other"),
                ("OTHER", "blocked"),
                ("MISSING", "good"),
                ("NOT_SAMPLED", "good"),
            )
        ):
            for i, (name, pixels) in enumerate(context.reader.arrays.items()):
                relative = f"{j}_{name}.h5"
                if j != 3:
                    with h5py.File(tmp_path / relative, "w") as handle:
                        dset = handle.create_dataset("data", data=pixels[:, None, :])
                        dset.attrs.update(
                            fch1=context.axis.fch1,
                            foff=context.axis.foff,
                            nchans=context.axis.nchans,
                            nfpc=context.axis.coarse_channel_width,
                            tstart=60000 + time.obs_start_s[i] / 86400,
                            tsamp=time.dt_s,
                        )
                writer.writerow(
                    {
                        "Target": target,
                        "Session": session,
                        "Band": "L",
                        "Frequency": "1500",
                        "Cadence ID": j,
                        config.inference.cadence_h5_path_col: relative,
                    }
                )
    path = Path(__file__).resolve().parents[2] / "utils" / "injection_recovery.py"
    cli = runpy.run_path(str(path))
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "model.json"
    config_path.write_text(json.dumps(config.to_dict()), encoding="utf-8")
    for name in ("encoder.keras", "random_forest.joblib"):
        (tmp_path / name).write_bytes(name.encode())
    args = cli["build_parser"]().parse_args(
        [
            "--catalog",
            str(catalog),
            "--output-dir",
            "recovery",
            "--encoder-path",
            "encoder.keras",
            "--rf-path",
            "random_forest.joblib",
            "--config-path",
            str(config_path),
            "--exclude-targets",
            "blocked-target",
            "--exclude-groups",
            "BLOCKED",
            "--cadence",
            "KEPT",
            "L",
            "GOOD",
            "0",
            "--cadence",
            "MISSING",
            "L",
            "good",
            "3",
            "--snr",
            "10",
            "--kinds",
            "eti",
            "--injections-per-cell",
            "2",
            "--stat-threshold",
            "1e30",
            "--width-edges",
            "1",
            "200",
            "--drift-edges",
            "0",
            "0.2",
            "4",
            "--seed",
            "123",
            "--inference-seed",
            "456",
            "--no-overlap-search",
            "--overlap-fraction",
            "0.25",
            "--detection-window-size",
            "96",
            "--detection-step-size",
            "48",
            "--stamp-width",
            "512",
            "--no-store-downsampled-stamps",
            "--spline-order",
            "5",
            "--pfb-taps-per-channel",
            "4",
        ]
    )
    cli["run"](args)
    summary = json.loads((args.output_dir / "summary.json").read_text(encoding="utf-8"))
    assert {row["reason"] for row in summary["skipped_cadences"]} == {
        "excluded_group",
        "excluded_target",
        "ObservationReadError",
    }
    assert set(summary["read_errors"]) == {"3_obs0.h5"}
    assert [row["target"] for row in summary["not_sampled_cadences"]] == ["NOT_SAMPLED"]
    provenance = summary["provenance"]
    assert provenance["tool_version"] == recovery.VERSION
    assert (provenance["seed"], provenance["inference_seed"]) == (123, 456)
    assert provenance["config"]["reproducibility"]["seed"] == 456
    effective = provenance["config"]["inference"]
    assert {name: effective[name] for name in cli["CASCADE_FIELDS"]} == {
        "overlap_search": False,
        "overlap_fraction": 0.25,
        "detection_window_size": 96,
        "detection_step_size": 48,
        "stamp_width": 512,
        "store_downsampled_stamps": False,
        "spline_order": 5,
        "pfb_taps_per_channel": 4,
    }
    assert all(row["requested"] == 2 and row["missing"] >= 1 for row in summary["cells"])
    lines = (args.output_dir / "records.jsonl").read_text(encoding="utf-8").splitlines()
    assert lines
    assert all(json.loads(line)["paths"][0] == "0_obs0.h5" for line in lines)
    assert (args.output_dir / "recovery_L.png").is_file()
    checkpoints = set((args.output_dir / "checkpoints").glob("*.json"))
    assert len(checkpoints) == 2  # One completed cadence plus the run manifest.
    for i in range(6):
        shutil.copyfile(f"0_obs{i}.h5", f"3_obs{i}.h5")
    cli["run"](args)
    resumed = json.loads((args.output_dir / "summary.json").read_text(encoding="utf-8"))
    assert not resumed["read_errors"]
    assert {row["reason"] for row in resumed["skipped_cadences"]} == {
        "excluded_group",
        "excluded_target",
    }
    assert len(set((args.output_dir / "checkpoints").glob("*.json")) - checkpoints) == 1
    assert any(row["measured"] == 2 for row in resumed["cells"])

    manifest = args.output_dir / "checkpoints" / "run.json"
    original_manifest = manifest.read_text(encoding="utf-8")
    stored = json.loads(original_manifest)
    assert stored["tool_version"] == recovery.VERSION == 4
    manifest.write_text(
        recovery.json_line({**stored, "tool_version": recovery.VERSION - 1}), encoding="utf-8"
    )
    records_path = args.output_dir / "records.jsonl"
    original_records = records_path.read_bytes()
    read_text = Path.read_text

    def read_without_reusing_checkpoint(path, *args, **kwargs):
        if path.parent == manifest.parent and path != manifest:
            pytest.fail(f"Resume tried to reuse a checkpoint with different run inputs: {path}")
        return read_text(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_text", read_without_reusing_checkpoint)
        with pytest.raises(ValueError, match="Resume inputs differ"):
            cli["run"](args)
    assert records_path.read_bytes() == original_records
    manifest.write_text(original_manifest, encoding="utf-8")

    with monkeypatch.context() as patch:
        patch.setattr(args, "proposal", "tile_grid")
        patch.setattr(Path, "read_text", read_without_reusing_checkpoint)
        with pytest.raises(ValueError, match="Resume inputs differ"):
            cli["run"](args)
    assert records_path.read_bytes() == original_records

    Path("0_obs0.h5").write_bytes(b"changed completed input")
    with pytest.raises(ValueError, match="Resume inputs differ"):
        cli["run"](args)


@pytest.mark.parametrize(
    "dtype,step,method",
    [
        ("float32", -3e-6, "spline"),
        ("int16", 3e-6, "spline"),
        ("float32", 3e-6, "pfb"),
        ("int16", -3e-6, "pfb"),
    ],
)
def test_physical_cadence_parity(arrays_context, tmp_path, dtype, step, method):
    original, time = arrays_context
    config = original.config
    settings = config.inference
    settings.bandpass_method = method
    settings.stat_threshold = 40
    config.data.downsample_factor = 8
    width = settings.stamp_width
    coarse = original.axis.coarse_channel_width
    nchans = original.axis.nchans
    paths = []
    for i, data in enumerate(original.reader.arrays.values()):
        path = str(tmp_path / f"clean_{i}.h5")
        pixels = (50 + data * 20) * (1 + 0.2 * np.cos(np.arange(nchans) * 2 * np.pi / coarse))
        pixels[:, [100, 1200, 1950, 2300, 3400]] += 1500
        with h5py.File(path, "w") as handle:
            dset = handle.create_dataset("data", data=pixels[:, None, :].astype(dtype))
            dset.attrs.update(
                fch1=1500.0,
                foff=step,
                nchans=nchans,
                nfpc=coarse,
                tsamp=time.dt_s,
                tstart=60000 + time.obs_start_s[i] / 86400,
            )
        paths.append(path)
    cadence = recovery.Cadence("L", {"target": "SYNTHETIC"}, tuple(paths))
    context, time = recovery.open_cadence(cadence, config)
    spec = InjectionSpec(matched_downsample=8)
    items = []
    for channel, kind, drift in [(0, "eti", -0.6), (1, "rfi_all", 0.8)]:
        request = recovery.Request(recovery.Cell(kind, 250, (drift, drift), (2, 5)), channel)
        for attempt in range(20):
            item, reason = recovery.place_injection(
                context, time, spec, request, recovery.rng_for(29, channel, attempt)
            )
            if item is not None and item.channel == channel:
                items.append(item)
                break
        else:
            pytest.fail(
                f"Could not place the synthetic track in coarse channel {channel}: {reason}"
            )

    if method == "pfb":
        response = tmp_path / "response.npy"
        np.save(response, gen_coarse_channel_response(coarse, 2, settings.pfb_taps_per_channel))
        flatten = partial(prep._pfb_flatten_bandpass, response_path=str(response))
    else:
        flatten = partial(prep._spline_flatten_bandpass, spl_order=settings.spline_order)

    def compare_with_files(label, tool_context, tool_starts, overlays):
        # Apply the power independently, letting HDF5 perform the dtype conversion.
        materialized = []
        for index, path in enumerate(paths):
            if not overlays:
                materialized.append(path)
                continue
            copy = str(tmp_path / f"{label}_{index}.h5")
            shutil.copyfile(path, copy)
            with h5py.File(copy, "r+") as handle:
                data = handle["data"]
                for overlay in overlays:
                    region = slice(overlay.start, overlay.start + overlay.power.shape[-1])
                    data[:, 0, region] = data[:, 0, region] + overlay.power[index]
            materialized.append(copy)
        hits = []
        for index in (0, 2, 4):
            for channel in range(2):
                found, _, _ = prep._energy_detect_channel_worker(
                    (
                        materialized[index],
                        channel,
                        coarse,
                        16,
                        flatten,
                        64,
                        32,
                        settings.stat_threshold,
                        False,
                        (),
                    )
                )
                hits.extend(found)
        merged = prep.DataPreprocessor._deduplicate_hits(hits, width)
        production = [
            start
            for start, _, _ in prep.stamp_starts_from_hits(
                merged, width, settings.overlap_search, settings.overlap_fraction, nchans
            )
        ]
        assert production and tool_starts == production
        npy = tmp_path / f"{label}.npy"
        pixels = np.lib.format.open_memmap(
            npy, mode="w+", dtype=np.float32, shape=(len(production), 6, 16, width // 8)
        )
        del pixels
        for index, path in enumerate(materialized):
            prep._extract_stamps_worker((str(npy), index, path, production, 0, 16, width, 8, None))
        expected = np.load(npy)
        actual = np.stack([probe.extract_stamp(tool_context, s, s + width) for s in tool_starts])
        np.testing.assert_array_equal(actual, expected)

    overlays = {item.channel: item.render() for item in items}
    with recovery.energy_pool(context, workers=1) as execute:
        baseline_hits, cache = recovery.collect_hits(context, execute, None, overlays)
        baseline = recovery.placed_starts(context, baseline_hits)
        context.energy_cache.update(cache)
        outcomes, joint, injected = recovery.measure_pass(
            context, execute, baseline_hits, baseline, items, _fake_scorer, batch_size=8
        )
        changed, _ = recovery.collect_hits(context, execute, overlays, set())

    assert all(row["joint"]["proposed"] and row["injected"]["proposed"] for row in outcomes)
    compare_with_files("baseline", context, baseline, [])
    compare_with_files("joint", injected, joint, list(overlays.values()))
    for item, output in zip(items, outcomes, strict=True):
        isolated = recovery.placed_starts(
            context,
            baseline_hits,
            {key: value for key, value in changed.items() if key[1] == item.channel},
        )
        assert output["injected"]["covering_starts"] == [
            start for start in isolated if start <= item.reference < start + width
        ]
        overlay = overlays[item.channel]
        reader = recovery.InjectingReader(context.reader, paths, [overlay])
        compare_with_files(
            f"isolated_{item.channel}", replace(context, reader=reader), isolated, [overlay]
        )


def test_invalid_covering_stamp_attribution(arrays_context):
    context, _ = arrays_context
    for data in context.reader.arrays.values():
        data[:, :512] = 0
    scores = recovery.stamp_scores(context, [0, 512], _fake_scorer, batch_size=2)
    raw = SimpleNamespace(ed_would_propose=True, proposal_max_k2=100)
    invalid = recovery.verdict(raw, [0], scores, 511)
    assert invalid["proposed"] and not invalid["candidate"]
    assert invalid["attribution"] == "invalid_stamp"
    assert recovery.verdict(raw, [0, 512], scores, 512)["attribution"] != "invalid_stamp"
    assert scores[0].keys() == scores[512].keys()
    assert scores[0]["error"] and scores[512]["error"] is None
    for key in (
        "raw_rf_probability",
        "screening_probability",
        "mc_mean",
        "mc_std",
        "decision_probability",
    ):
        assert scores[0][key] is None


def _recovery_cli():
    path = Path(__file__).resolve().parents[2] / "utils" / "injection_recovery.py"
    return runpy.run_path(str(path))


def _recovery_flags(config_path, *options):
    return [
        "--h5-files",
        "a",
        "b",
        "c",
        "d",
        "e",
        "f",
        "--band",
        "L",
        "--output-dir",
        "recovery",
        "--encoder-path",
        "encoder.keras",
        "--rf-path",
        "random_forest.joblib",
        "--config-path",
        str(config_path),
        *options,
    ]


def _parse_recovery(config_path, *options):
    cli = _recovery_cli()
    args = cli["build_parser"]().parse_args(_recovery_flags(config_path, *options))
    return cli, args


def test_receiver_skipping_off_matches_head(tmp_path, monkeypatch, arrays_context):
    context, time = arrays_context
    config = context.config
    config_path = tmp_path / "model.json"
    config_path.write_text(json.dumps(config.to_dict()), encoding="utf-8")
    cli, args = _parse_recovery(
        config_path, "--proposal", "tile_grid", "--kinds", "eti", "--injections-per-cell", "1"
    )
    args.output_dir = tmp_path / "recovery"
    item = _grid_injection(context, time, 800)
    cadence = recovery.Cadence("L", {"target": "SYNTHETIC"}, tuple(context.h5_paths))
    monkeypatch.setitem(
        cli["run"].__globals__, "select_cadences", lambda *_: ([cadence], {"L"}, [], [])
    )
    monkeypatch.setitem(cli["run"].__globals__, "source_stats", lambda _: {})
    monkeypatch.setitem(cli["run"].__globals__, "plot_curves", lambda *_: None)
    monkeypatch.setattr(recovery, "grid", lambda *_: [item.request.cell])
    monkeypatch.setattr(recovery, "open_cadence", lambda *_: (context, time))
    monkeypatch.setattr(recovery, "place_injection", lambda *_: (item, ""))
    monkeypatch.setattr(
        recovery,
        "stamp_scores",
        lambda *args: {start: {"valid": True, "is_candidate": True} for start in args[1]},
    )
    monkeypatch.setattr("aetherscan.backgrounds._git_commit", lambda: "head")
    monkeypatch.setattr("aetherscan.backgrounds._sha256", lambda _: "digest")
    monkeypatch.setattr("aetherscan.__version__", "0.0.0.dev0")
    monkeypatch.chdir(tmp_path)
    cli["run"](args)

    # Ignore the temporary directory in run metadata. Compare every other serialized byte.
    names = (
        "checkpoints/run.json",
        "records.jsonl",
        "summary.json",
        f"checkpoints/{cadence.identity}.json",
    )
    digests = []
    for name in names:
        encoded = (args.output_dir / name).read_bytes().replace(str(tmp_path).encode(), b"/test")
        digests.append(hashlib.sha256(encoded).hexdigest())
    assert digests == [
        "e7c527a301ba6824286e9db2c91c95399d5d862fab7846877029fec9897b0279",
        "b43fb0ec23c98d0ef1dd729cda24d5d7690c46ef336c95e137b6e9556f364377",
        "1d5b8f21b016a2c5569d3f3c220f95558d221b6e9b8fc06b1b2bd3255c3c9a4f",
        "1c373022d92d663dacf3fb68c90eddc17f3a10e0d23ea23f1d6c33691cf15ecd",
    ]


def test_run_records_and_announces_an_unknown_receiver_band(
    tmp_path, monkeypatch, arrays_context, capsys
):
    """With the setting on, a band the table does not know leaves nothing out. The run's
    provenance says so and the console says it once per band, so that a mistyped --band
    cannot read as "the setting changes nothing"."""
    context, time = arrays_context
    config = context.config
    config.inference.skip_receiver_regions = True
    config_path = tmp_path / "model.json"
    config_path.write_text(json.dumps(config.to_dict()), encoding="utf-8")
    cli, args = _parse_recovery(
        config_path, "--proposal", "tile_grid", "--kinds", "eti", "--injections-per-cell", "1"
    )
    args.output_dir = tmp_path / "recovery"
    item = _grid_injection(context, time, 800)
    paths = tuple(context.h5_paths)
    cadences = [
        recovery.Cadence(" zz ", {"target": "A"}, paths),
        recovery.Cadence("ZZ", {"target": "B"}, paths[::-1]),
        recovery.Cadence("L", {"target": "C"}, paths[1:] + paths[:1]),
        recovery.Cadence("yy", {"target": "D"}, paths[2:] + paths[:2]),
    ]
    # `bands` also names a label that only a cadence left out by the selection carries.
    monkeypatch.setitem(
        cli["run"].__globals__,
        "select_cadences",
        lambda *_: (cadences, {" zz ", "ZZ", "L", "yy", "excluded"}, [], []),
    )
    monkeypatch.setitem(cli["run"].__globals__, "source_stats", lambda _: {})
    monkeypatch.setitem(cli["run"].__globals__, "plot_curves", lambda *_: None)
    monkeypatch.setattr(recovery, "grid", lambda *_: [item.request.cell])
    monkeypatch.setattr(recovery, "open_cadence", lambda *_: (context, time))
    monkeypatch.setattr(recovery, "place_injection", lambda *_: (item, ""))
    monkeypatch.setattr(
        recovery,
        "stamp_scores",
        lambda *args: {start: {"valid": True, "is_candidate": True} for start in args[1]},
    )
    monkeypatch.setattr("aetherscan.backgrounds._git_commit", lambda: "head")
    monkeypatch.setattr("aetherscan.backgrounds._sha256", lambda _: "digest")
    monkeypatch.chdir(tmp_path)
    cli["run"](args)

    expected = {
        "L": {
            "band": "L",
            "known_band": True,
            "range_mhz": [1100.0, 1900.0],
            "notches_mhz": [[1200.0, 1340.0]],
        },
        "YY": {"band": "YY", "known_band": False, "range_mhz": None, "notches_mhz": []},
        "ZZ": {"band": "ZZ", "known_band": False, "range_mhz": None, "notches_mhz": []},
    }
    run = json.loads((args.output_dir / "checkpoints/run.json").read_text(encoding="utf-8"))
    summary = json.loads((args.output_dir / "summary.json").read_text(encoding="utf-8"))
    assert run["receiver_regions"] == summary["provenance"]["receiver_regions"] == expected
    # Once for each unknown label, however many cadences carry it, and not for a known band.
    announced = [line for line in capsys.readouterr().err.splitlines() if "Unknown" in line]
    assert announced == [
        "Unknown receiver band 'YY'; no receiver regions skipped",
        "Unknown receiver band 'ZZ'; no receiver regions skipped",
    ]


def test_cli_explicit_defaults_preserve_cells_draws_and_resume(arrays_context, tmp_path):
    context, time = arrays_context
    spec = InjectionSpec(matched_downsample=1)
    _, defaults = _parse_recovery(tmp_path / "model.json")
    flags = "--snr 3.5 10 30 100 300 --drift-edges 0 0.2 1 4 --width-edges 1 8 40 200"
    _, explicit = _parse_recovery(defaults.config_path, *flags.split())
    default_cells, explicit_cells = [
        recovery.grid(spec, args.snr, args.drift_edges, args.width_edges, args.kinds)
        for args in (defaults, explicit)
    ]
    encoded = [recovery.json_line(asdict(cell)) for cell in default_cells]
    assert {
        '{"drift":[0.0,0.0],"kind":"eti","snr":10,"width":[1,8]}\n',
        '{"drift":[0.0,0.0],"kind":"eti","snr":3.5,"width":[1,8]}\n',
        '{"drift":[0.2,1],"kind":"eti","snr":10,"width":[1,8]}\n',
    }.issubset(encoded)
    assert encoded == [recovery.json_line(asdict(cell)) for cell in explicit_cells]
    index = default_cells.index(recovery.Cell("eti", 10, (0, 0), (1, 8)))
    default_cell, explicit_cell = default_cells[index], explicit_cells[index]
    np.testing.assert_array_equal(
        recovery.rng_for(defaults.seed, asdict(default_cell)).random(4),
        recovery.rng_for(explicit.seed, asdict(explicit_cell)).random(4),
    )

    cadences = [
        recovery.Cadence("L", {"target": str(i)}, tuple(f"{i}/{path}" for path in context.h5_paths))
        for i in range(2)
    ]

    def measure(cadence, cell):
        return recovery.measure_cadence(
            cadence,
            replace(context, energy_cache={}),
            time,
            [recovery.Request(cell, 0)],
            spec,
            defaults.seed,
            1,
            2,
            _fake_scorer,
            4,
        )

    first = measure(cadences[0], default_cell)
    assert first["records"]
    assert recovery.json_line(first) == recovery.json_line(measure(cadences[0], explicit_cell))

    default_provenance = {"seed": defaults.seed, "grid": [asdict(default_cell)]}
    interrupted = Mock(side_effect=[first, KeyboardInterrupt()])
    with pytest.raises(KeyboardInterrupt):
        list(recovery.checkpointed(tmp_path, default_provenance, cadences, interrupted))
    explicit_provenance = {"seed": explicit.seed, "grid": [asdict(explicit_cell)]}
    resume = Mock(side_effect=partial(measure, cell=explicit_cell))
    outcomes = {
        cadence.identity: outcome
        for cadence, outcome in recovery.checkpointed(
            tmp_path, explicit_provenance, cadences, resume
        )
    }
    resume.assert_called_once_with(cadences[1])
    assert recovery.json_line(outcomes[cadences[0].identity]) == recovery.json_line(first)
    records = [record for outcome in outcomes.values() for record in outcome["records"]]
    summary = recovery.summarize(records, ["L"], [explicit_cell], 2, explicit_provenance, [], [])
    assert summary["cells"][0]["measured"] == 2


@pytest.mark.parametrize(
    "saved,flags,expected",
    [
        (None, (), LEGACY_PROPOSAL),
        ("tile_grid", (), "tile_grid"),
        (LEGACY_PROPOSAL, ("--proposal", "tile_grid"), "tile_grid"),
        ("tile_grid", ("--proposal", LEGACY_PROPOSAL), LEGACY_PROPOSAL),
    ],
)
def test_cli_proposal_override_and_defaults(tmp_path, saved, flags, expected):
    config = get_config().to_dict()
    if saved is None:
        config["inference"].pop("proposal")
    else:
        config["inference"]["proposal"] = saved
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    cli, args = _parse_recovery(config_path, *flags)
    assert cli["configure_inference"](args).inference.proposal == expected


@pytest.mark.parametrize("saved", ["tlie_grid", None])
def test_cli_rejects_invalid_saved_proposal_unless_overridden(tmp_path, saved):
    config = get_config().to_dict()
    config["inference"]["proposal"] = saved
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    cli, args = _parse_recovery(config_path)
    with pytest.raises(ValueError) as error:
        cli["configure_inference"](args)
    assert str(error.value) == f"--proposal must be energy_detection or tile_grid, got {saved!r}"
    for proposal in ("tile_grid", LEGACY_PROPOSAL):
        cli, args = _parse_recovery(config_path, "--proposal", proposal)
        assert cli["configure_inference"](args).inference.proposal == proposal


def test_cli_rejects_grid_observation_count_mismatch(tmp_path):
    config = get_config().to_dict()
    config["inference"]["cadence_expected_obs"] = 5
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    mismatch = r"inference\.cadence_expected_obs=5 must equal data\.num_observations=6"
    # The grid refuses it whether the proposal comes from the command line ...
    cli, args = _parse_recovery(config_path, "--proposal", "tile_grid")
    with pytest.raises(ValueError, match=mismatch):
        cli["configure_inference"](args)
    # ... while the cascade accepts the same saved configuration, as it always did: with
    # the proposal saved explicitly, and with none saved at all.
    cli, args = _parse_recovery(config_path)
    configured = cli["configure_inference"](args).inference
    assert (configured.proposal, configured.cadence_expected_obs) == (LEGACY_PROPOSAL, 5)
    del config["inference"]["proposal"]
    config_path.write_text(json.dumps(config), encoding="utf-8")
    cli, args = _parse_recovery(config_path)
    configured = cli["configure_inference"](args).inference
    assert (configured.proposal, configured.cadence_expected_obs) == (LEGACY_PROPOSAL, 5)

    # ... or from the saved configuration, which the command line can override.
    config["inference"]["proposal"] = "tile_grid"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    cli, args = _parse_recovery(config_path)
    with pytest.raises(ValueError, match=mismatch):
        cli["configure_inference"](args)
    cli, args = _parse_recovery(config_path, "--proposal", LEGACY_PROPOSAL)
    configured = cli["configure_inference"](args).inference
    assert (configured.proposal, configured.cadence_expected_obs) == (LEGACY_PROPOSAL, 5)


@pytest.mark.parametrize(
    "saved,flags,display",
    [
        (0.5, ("--overlap-fraction", "inf"), "inf"),
        (0.5, ("--overlap-fraction", "nan"), "nan"),
        (None, (), "None"),
        ("0.5", (), "'0.5'"),
        (True, (), "True"),
    ],
)
def test_cli_rejects_unusable_grid_overlap_fraction(
    tmp_path, monkeypatch, capsys, saved, flags, display
):
    config = get_config().to_dict()
    config["inference"]["overlap_fraction"] = saved
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    args = _recovery_flags(config_path, "--proposal", "tile_grid", *flags)
    monkeypatch.setattr(sys, "argv", ["injection_recovery.py", *args])
    with pytest.raises(SystemExit) as exit_info:
        _recovery_cli()["main"]()
    assert exit_info.value.code == 1
    assert capsys.readouterr().err.endswith(
        f"--overlap-fraction must be a finite number between 0 and 1, got {display}\n"
    )


@pytest.mark.parametrize("skip", [True, False, "false", "true", 1, 0, None])
@pytest.mark.parametrize("proposal", [LEGACY_PROPOSAL, "tile_grid"])
def test_cli_accepts_boolean_receiver_skipping(tmp_path, skip, proposal):
    config = get_config().to_dict()
    config["inference"]["skip_receiver_regions"] = skip
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    cli, args = _parse_recovery(config_path, "--proposal", proposal)
    if type(skip) is bool:
        assert cli["configure_inference"](args).inference.skip_receiver_regions is skip
    else:
        with pytest.raises(ValueError, match="skip_receiver_regions"):
            cli["configure_inference"](args)


def test_cli_rejects_invalid_tile_stride_before_opening_cadence(tmp_path, monkeypatch, capsys):
    config = get_config()
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config.to_dict()), encoding="utf-8")
    with monkeypatch.context() as patch:
        patch.setattr(config.inference, "overlap_fraction", 0.3)
        with pytest.raises(ValueError) as error:
            tile_grid.tile_stride(config)

    open_cadence = Mock(side_effect=AssertionError("opened a cadence before validating the stride"))
    monkeypatch.setattr(recovery, "open_cadence", open_cadence)
    stride = Mock(wraps=tile_grid.tile_stride)
    monkeypatch.setattr(tile_grid, "tile_stride", stride)
    flags = _recovery_flags(config_path, "--proposal", "tile_grid", "--overlap-fraction", "0.3")
    monkeypatch.setattr(sys, "argv", ["injection_recovery.py", *flags])
    with pytest.raises(SystemExit) as exit_info:
        _recovery_cli()["main"]()
    assert exit_info.value.code == 1
    assert capsys.readouterr().err.endswith(f"injection_recovery.py: {error.value}\n")
    stride.assert_called_once_with(config)
    open_cadence.assert_not_called()


def test_cli_sampling_seed_leaves_production_stamp_scores_identical(tmp_path, monkeypatch):
    from aetherscan import inference, seeding  # noqa: PLC0415

    config = get_config()
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config.to_dict()), encoding="utf-8")
    monkeypatch.setattr(seeding, "seed_tensorflow", lambda *_: None)

    def predict(_forest, features):
        probability = (np.tanh(features[:, 0]) + 3) / 5
        return np.column_stack([1 - probability, probability])

    monkeypatch.setattr(inference, "_predict_forest_proba", predict)
    posteriors = np.zeros((6, config.beta_vae.latent_dim), np.float32)
    assets = probe.ScoringAssets(
        SimpleNamespace(_distributed_encode=lambda _stamps: (posteriors, posteriors)),
        SimpleNamespace(model=None),
        None,
    )
    stamps = np.zeros((1, 6, 16, 512), np.float32)

    def score(*flags):
        cli, args = _parse_recovery(config_path, "--decision-score", "mc_mean", *flags)
        settings = cli["configure_inference"](args)
        result, _ = probe.score_prepared_stamps(stamps, [256], assets, settings, args.h5_files[0])
        assert np.isfinite(result.mc_mean).all()
        return settings.reproducibility.seed, result.decision[0]

    seed, first = score("--seed", "101")
    assert seed == ReproducibilityConfig().seed
    assert score("--seed", "202") == (seed, first)
    override, third = score("--seed", "202", "--inference-seed", str(seed + 1))
    assert override == seed + 1 and third != first


def test_cli_cascade_defaults_match_production(tmp_path):
    from aetherscan.cli import _resolve, setup_argument_parser  # noqa: PLC0415

    config = get_config()
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config.to_dict()), encoding="utf-8")
    cli, args = _parse_recovery(config_path)
    production = setup_argument_parser().parse_args(["inference"])
    configured = cli["configure_inference"](args)
    defaults = InferenceConfig()
    for name in cli["CASCADE_FIELDS"]:
        assert getattr(args, name) == getattr(production, name)
        assert getattr(configured.inference, name) == _resolve(
            production, name, getattr(defaults, name)
        )


@pytest.mark.parametrize(
    "flag,value",
    [
        ("--overlap-fraction", "1.1"),
        ("--detection-window-size", "5000"),
        ("--detection-step-size", "0"),
        ("--detection-step-size", "257"),
        ("--spline-order", "0"),
        ("--pfb-taps-per-channel", "0"),
        ("--stamp-width", "512"),
    ],
)
def test_cli_cascade_validation(tmp_path, flag, value):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(get_config().to_dict()), encoding="utf-8")
    cli, args = _parse_recovery(config_path, flag, value)
    with pytest.raises(ValueError, match=flag if flag != "--stamp-width" else "stamp_width"):
        cli["configure_inference"](args)
