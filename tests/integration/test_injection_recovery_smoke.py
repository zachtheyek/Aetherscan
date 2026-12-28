"""Match recovery against ordinary inference on synthetic HDF5 copies.

If a future model moves the boundary, adjust the fixture's S/N, drift, or FWHM
spread so some locations pass and others fail. Keep both outcomes and at least
one finite Monte Carlo mean in the comparisons.
"""

from __future__ import annotations

import csv
import json
import os
import runpy
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from aetherscan import injection_recovery as recovery
from aetherscan import location_probe as probe
from aetherscan.signal_model import InjectionSpec

pytestmark = [pytest.mark.integration, pytest.mark.gpu, pytest.mark.cluster]
TRIALS = (
    ("eti", 4.0, 0.0, (2.0, 5.0)),
    ("rfi_all", 12.0, 0.2, (5.0, 20.0)),
    ("eti", 40.0, -0.5, (10.0, 40.0)),
    ("rfi_all", 100.0, -1.0, (10.0, 40.0)),
    ("eti", 200.0, 1.5, (40.0, 80.0)),
    ("eti", 300.0, -2.0, (80.0, 120.0)),
)
CLASSIFICATION_THRESHOLD = 0.1
FIXTURE_GUIDANCE = "Adjust TRIALS (S/N, drift, or FWHM) for this model's sensitivity."


def build_fixture(root, config):
    """Write a synthetic cadence and inject one signal per coarse channel."""
    width = 16 * config.inference.stamp_width
    nchans = len(TRIALS) * width
    source_paths, injected_paths = [], []
    rng = np.random.default_rng(79)
    for index in range(6):
        source = root / f"clean_{index}.h5"
        destination = root / f"injected_{index}.h5"
        with h5py.File(source, "w") as handle:
            dset = handle.create_dataset(
                "data",
                data=rng.normal(20, 1, (16, 1, nchans)).astype(np.float32),
                chunks=(16, 1, 2048),
            )
            dset.attrs.update(
                nchans=nchans,
                fch1=1500.0,
                foff=-3e-6,
                nfpc=width,
                tsamp=18.0,
                tstart=60000.0 + index * 330 / 86400,
            )
        shutil.copyfile(source, destination)
        source_paths.append(str(source))
        injected_paths.append(str(destination))
    cadence = recovery.Cadence("L", {"target": "SYNTHETIC"}, tuple(source_paths))
    context, time = recovery.open_cadence(cadence, config)
    spec = InjectionSpec(matched_downsample=config.data.downsample_factor)
    injections = []
    for index, (kind, snr, rate, fwhm) in enumerate(TRIALS):
        cell = recovery.Cell(kind, snr, (rate, rate), fwhm)
        for trial in range(100):
            item, reason = recovery.place_injection(
                context,
                time,
                spec,
                recovery.Request(cell, trial),
                recovery.rng_for(79, index, trial),
            )
            if item is not None and item.channel == index:
                injections.append(item)
                break
        else:
            pytest.fail(f"Synthetic track placement failed in channel {index}: {reason}")
    reader = recovery.InjectingReader(
        context.reader, source_paths, (item.render() for item in injections)
    )
    pixels = reader.read_span(source_paths, 16, 0, nchans)
    for path, data in zip(injected_paths, pixels, strict=True):
        with h5py.File(path, "r+") as handle:
            handle["data"][:, 0, :] = data
    return context, injected_paths, injections


def replay_fixture(tmp_path, encoder, forest, saved_config, decision_rule):
    """Run the tool side in a separate process, keeping the pytest parent TF-free."""
    from aetherscan.cli import apply_saved_config  # noqa: PLC0415
    from aetherscan.config import get_config, init_config  # noqa: PLC0415
    from aetherscan.main import setup_gpu_strategy  # noqa: PLC0415

    config = get_config() or init_config()
    apply_saved_config(str(saved_config), decision_score_override=decision_rule)
    settings = config.inference
    settings.bandpass_method = "spline"
    settings.stat_threshold = 128.0
    settings.store_downsampled_stamps = True
    settings.per_replica_batch_size = 8
    settings.decision_score = decision_rule
    settings.screening_threshold = 0.0
    settings.classification_threshold = CLASSIFICATION_THRESHOLD
    settings.mc_draws = 4
    config.reproducibility.seed = 79
    context, paths, injections = build_fixture(tmp_path, config)

    data_path = tmp_path / "data"
    catalog = data_path / "inference" / "synthetic.csv"
    catalog.parent.mkdir(parents=True)
    fields = list(settings.cadence_group_by_cols)
    identity = {
        "Target": "SYNTHETIC",
        "Band": "L",
        "Session": "SYNTHETIC",
        "Cadence ID": "1",
        "Frequency": "1500",
    }
    with catalog.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[*fields, settings.cadence_h5_path_col])
        writer.writeheader()
        for path in paths:
            writer.writerow(
                {**{field: identity[field] for field in fields}, settings.cadence_h5_path_col: path}
            )

    config.gpu.num_replicas = 1
    strategy = setup_gpu_strategy()
    assert strategy is not None, "Production GPU strategy is unavailable"
    assets = probe.load_scoring_assets(
        str(encoder), str(forest), str(saved_config), config, strategy=strategy
    )

    def score(stamps, starts, settings, _clean_paths):
        # Match production's path-keyed draws while the overlay reads the clean originals.
        return probe.score_prepared_stamps(stamps, starts, assets, settings, paths)

    channels = {item.channel for item in injections}
    with recovery.energy_pool(context, workers=2) as execute:
        hits, cache = recovery.collect_hits(context, execute, None, channels)
        context.energy_cache.update(cache)
        baseline_starts = recovery.placed_starts(context, hits)
        results, joint_starts, injected = recovery.measure_pass(
            context,
            execute,
            hits,
            baseline_starts,
            injections,
            score,
            batch_size=8,
        )
    if {result["injected"]["candidate"] for result in results} != {True, False}:
        pytest.fail(f"Need a candidate and a rejected injection. {FIXTURE_GUIDANCE}")
    if decision_rule == "mc_mean" and not any(
        stamp["mc_mean"] is not None
        for result in results
        for stamp in result["injected"]["stamps"]
        if stamp["valid"]
    ):
        pytest.fail(f"Need at least one finite covering MC mean. {FIXTURE_GUIDANCE}")
    scores = recovery.stamp_scores(injected, joint_starts, score, batch_size=8)
    width = settings.stamp_width
    np.save(
        tmp_path / "expected_pixels.npy",
        np.stack([probe.extract_stamp(injected, start, start + width) for start in joint_starts]),
    )
    expected = {
        "starts": joint_starts,
        "candidates": {
            index: scores[start]["decision_probability"]
            for index, start in enumerate(joint_starts)
            if scores[start]["is_candidate"]
        },
        "locations": [
            {"reference": item.reference, "isolated": result["injected"], "joint": result["joint"]}
            for item, result in zip(injections, results, strict=True)
        ],
        "width": width,
    }
    (tmp_path / "expected.json").write_text(recovery.json_line(expected), encoding="utf-8")


def observe_pipeline(score_path, args):
    """Capture all returned scores while running the ordinary inference entry point."""
    from aetherscan.inference import InferencePipeline  # noqa: PLC0415

    run_inference = InferencePipeline.run_inference

    def capture(self, *args, **kwargs):
        result = run_inference(self, *args, **kwargs)
        assert not score_path.exists(), "Expected exactly one scored synthetic cadence"
        np.savez(
            score_path,
            **{key: result[key] for key in ("snippet_indices", "proba_true", "mc_mean")},
        )
        return result

    InferencePipeline.run_inference = capture
    sys.argv = ["aetherscan.main", *args]
    runpy.run_module("aetherscan.main", run_name="__main__")


@pytest.mark.parametrize("decision_rule", ["deterministic", "mc_mean"])
def test_joint_pass_matches_pipeline(tmp_path, smoke_model, decision_rule, monkeypatch):
    _, encoder, forest, saved_config = smoke_model
    monkeypatch.delenv("SLACK_BOT_TOKEN", raising=False)
    monkeypatch.delenv("SLACK_CHANNEL", raising=False)
    root = Path(__file__).resolve().parents[2]
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            filter(None, (str(root / "src"), os.environ.get("PYTHONPATH")))
        ),
    }

    def launch(*args):
        proc = subprocess.run(
            [sys.executable, __file__, *args],
            env=env,
            cwd=root,
            timeout=1200,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, (proc.stdout[-5000:], proc.stderr[-5000:])
        return proc

    launch("replay", str(tmp_path), str(encoder), str(forest), str(saved_config), decision_rule)
    expected = json.loads((tmp_path / "expected.json").read_text(encoding="utf-8"))
    stamp_dir = tmp_path / "stamps"
    output = tmp_path / "pipeline"
    stamp_dir.mkdir()
    output.mkdir()
    score_path = tmp_path / "production_scores.npz"
    proc = launch(
        "production",
        str(score_path),
        "inference",
        "--inference-files",
        "synthetic.csv",
        "--encoder-path",
        str(encoder),
        "--rf-path",
        str(forest),
        "--config-path",
        str(saved_config),
        "--data-path",
        str(tmp_path / "data"),
        "--output-path",
        str(output),
        "--preprocess-output-dir",
        str(stamp_dir),
        "--save-tag",
        "inf",
        "--bandpass-method",
        "spline",
        "--stat-threshold",
        "128",
        "--decision-score",
        decision_rule,
        "--mc-draws",
        "4",
        "--screening-threshold",
        "0",
        "--classification-threshold",
        str(CLASSIFICATION_THRESHOLD),
        "--seed",
        "79",
        "--per-replica-batch-size",
        "8",
        "--num-replicas",
        "1",
        "--n-processes",
        "1",
        "--max-retries",
        "1",
        "--store-downsampled-stamps",
        "--no-prune-stamps",
        "--no-inference-viz",
        "--no-benchmark-report",
        "--no-dashboard",
    )
    assert "Inference completed successfully!" in proc.stdout
    (metadata,) = tuple(stamp_dir.glob("*.json"))
    stamp_path = metadata.with_suffix(".npy")
    production_starts = json.loads(metadata.read_text(encoding="utf-8"))["stamp_starts"]
    with sqlite3.connect(output / "db" / "aetherscan.db") as database:
        candidates = dict(
            database.execute(
                "SELECT snippet_index, confidence FROM inference_results WHERE prediction = 1"
            )
        )

    assert expected["starts"] == production_starts
    assert {int(index): value for index, value in expected["candidates"].items()} == candidates
    np.testing.assert_array_equal(
        np.load(tmp_path / "expected_pixels.npy", mmap_mode="r"),
        np.load(stamp_path, mmap_mode="r"),
    )
    with np.load(score_path) as scores:
        by_index = {
            int(index): (float(decision), recovery.finite(mc_mean))
            for index, decision, mc_mean in zip(
                scores["snippet_indices"],
                scores["proba_true"],
                scores["mc_mean"],
                strict=True,
            )
        }
    verdicts = set()
    compared_mc = 0
    for item in expected["locations"]:
        joint = item["joint"]
        assert item["isolated"] == joint, "Fixture injections must be interaction-free"
        covering = [
            i
            for i, start in enumerate(production_starts)
            if start <= item["reference"] < start + expected["width"]
        ]
        assert joint["proposed"] == bool(covering)
        candidate = any(i in candidates for i in covering)
        assert joint["candidate"] == candidate
        verdicts.add(candidate)
        assert joint["covering_starts"] == [production_starts[i] for i in covering]
        for index, stamp in zip(covering, joint["stamps"], strict=True):
            assert stamp["valid"], "Fixture must produce valid covering stamps"
            decision, mc_mean = by_index[index]
            assert stamp["decision_probability"] == decision
            assert stamp["mc_mean"] == mc_mean
            compared_mc += mc_mean is not None
    assert verdicts == {True, False}, (
        f"Need a candidate and a rejected injection. {FIXTURE_GUIDANCE}"
    )
    if decision_rule == "mc_mean":
        assert compared_mc, f"Need at least one finite covering MC mean. {FIXTURE_GUIDANCE}"


if __name__ == "__main__":
    mode, path, *options = sys.argv[1:]
    if mode == "replay":
        replay_fixture(Path(path), *options)
    else:
        observe_pipeline(Path(path), options)
