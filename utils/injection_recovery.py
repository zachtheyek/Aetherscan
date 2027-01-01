#!/usr/bin/env python3
"""Measure narrowband injection recovery on held-out inference cadences."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from dataclasses import asdict
from pathlib import Path

CASCADE_FIELDS = (
    "overlap_search",
    "overlap_fraction",
    "detection_window_size",
    "detection_step_size",
    "stamp_width",
    "store_downsampled_stamps",
    "spline_order",
    "pfb_taps_per_channel",
)


def build_parser() -> argparse.ArgumentParser:
    from aetherscan.config import PROPOSAL_CHOICES  # noqa: PLC0415

    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--catalog", type=Path, help="Inference-format CSV catalog")
    source.add_argument("--h5-files", nargs=6, action="append", help="Six paths in ABACAD order")
    parser.add_argument("--band", help="Band filter, or label required with --h5-files")
    parser.add_argument(
        "--cadence",
        nargs=4,
        action="append",
        metavar=("TARGET", "BAND", "SESSION", "ID"),
        help="Select a catalog cadence explicitly. Repeat for multiple cadences.",
    )
    parser.add_argument("--cadences-per-band", type=int, default=4)
    parser.add_argument("--exclude-targets", nargs="+", action="extend", default=[])
    parser.add_argument("--exclude-targets-file", type=Path)
    parser.add_argument("--exclude-groups", nargs="+", action="extend", default=[])
    parser.add_argument("--partition-by", default="Session", help="Column for --exclude-groups")
    parser.add_argument("--encoder-path", type=Path, required=True)
    parser.add_argument("--rf-path", type=Path, required=True)
    parser.add_argument("--config-path", type=Path, required=True)
    parser.add_argument(
        "--proposal",
        choices=PROPOSAL_CHOICES,
        help=(
            "Proposal stage to measure (default: the saved config's; "
            "a saved config without the setting means energy_detection)"
        ),
    )
    parser.add_argument("--decision-score", choices=("deterministic", "mc_mean"))
    parser.add_argument("--mc-draws", type=int)
    parser.add_argument("--stat-threshold", type=float)
    parser.add_argument("--coarse-channel-width", type=int)
    parser.add_argument("--coarse-channel-bandwidth-mhz", type=float)
    parser.add_argument("--bandpass-method", choices=("pfb", "spline"))
    parser.add_argument("--overlap-search", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--overlap-fraction", type=float)
    parser.add_argument("--detection-window-size", type=int)
    parser.add_argument("--detection-step-size", type=int)
    parser.add_argument("--stamp-width", type=int, help="Must match the model's saved width-bin")
    parser.add_argument(
        "--store-downsampled-stamps", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument("--spline-order", type=int)
    parser.add_argument("--pfb-taps-per-channel", type=int)
    parser.add_argument("--screening-threshold", type=float)
    parser.add_argument("--classification-threshold", type=float)
    parser.add_argument("--per-replica-batch-size", type=int, help="Production model batch shape")
    parser.add_argument("--seed", type=int, default=11, help="Catalog and injection sampling seed")
    parser.add_argument("--inference-seed", type=int, help="Inference seed (production default)")
    parser.add_argument("--spec", type=Path, help="Complete versioned InjectionSpec JSON")
    parser.add_argument("--snr-definition", choices=("matched", "line"))
    parser.add_argument("--snr", nargs="+", type=float, default=[3.5, 10, 30, 100, 300])
    parser.add_argument("--drift-edges", nargs="+", type=float, default=[0, 0.2, 1, 4])
    parser.add_argument("--width-edges", nargs="+", type=float, default=[1, 8, 40, 200])
    parser.add_argument(
        "--kinds", nargs="+", choices=("eti", "rfi_all"), default=["eti", "rfi_all"]
    )
    parser.add_argument("--injections-per-cell", type=int, default=24, metavar="N")
    parser.add_argument("--channels-per-pass", type=int, default=8, metavar="K")
    parser.add_argument(
        "--batch-size", type=int, default=64, help="Number of stamps staged per call"
    )
    parser.add_argument(
        "--workers", type=int, default=1, help="Energy-detection processes (unused in tile_grid)"
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="Output and resume directory"
    )
    return parser


def select_cadences(args, config):
    from aetherscan.backgrounds import (  # noqa: PLC0415
        _absolute_h5,
        _normalized_target,
        _plan_catalog,
    )
    from aetherscan.injection_recovery import Cadence, rng_for  # noqa: PLC0415
    from aetherscan.preprocessing import group_observations_from_csv  # noqa: PLC0415

    if args.h5_files:
        if (
            not args.band
            or args.cadence
            or any((args.exclude_targets, args.exclude_targets_file, args.exclude_groups))
        ):
            raise ValueError(
                "Use --band with --h5-files; catalog selections and exclusions need CSV"
            )
        cadences = [
            Cadence(
                args.band,
                {"explicit": os.path.abspath(paths[0])},
                tuple(paths),
            )
            for paths in args.h5_files
        ]
        if len({item.identity for item in cadences}) != len(cadences):
            raise ValueError("An explicit list repeats the same ordered observation paths")
        return cadences, {args.band}, [], []

    names = list(args.exclude_targets)
    if args.exclude_targets_file:
        names.extend(args.exclude_targets_file.read_text(encoding="utf-8").splitlines())
    settings = {
        "group_by_cols": list(config.inference.cadence_group_by_cols),
        "h5_path_col": config.inference.cadence_h5_path_col,
    }
    input_base = str(Path.cwd())
    plan, skipped, _, _ = _plan_catalog(
        args.catalog,
        settings,
        {
            "partition_by": args.partition_by,
            "stratify_by": "Band",
            "seed": args.seed,
            "excluded_targets": {_normalized_target(name) for name in names} - {""},
            "excluded_groups": {name.strip().casefold() for name in args.exclude_groups} - {""},
        },
        input_base,
    )
    # The compiler canonicalizes paths for exclusions and deduplication. Keep
    # production's original path spelling for cadence-keyed MC scores.
    valid, _ = group_observations_from_csv(
        str(args.catalog), settings["group_by_cols"], settings["h5_path_col"]
    )
    original_paths = {}
    for group in valid:
        key = tuple(_absolute_h5(path, input_base) for path in group.h5_paths)
        original_paths.setdefault(key, tuple(group.h5_paths))
    bands = {
        band
        for band in {*plan, *(item["band"] for item in skipped)}
        if args.band is None or args.band == band
    }
    fields = ("target", "band", "session", "cadence_id")
    eligible = [(paths, meta) for band in sorted(bands) for paths, meta in plan.get(band, [])]
    if args.cadence:
        wanted = {tuple(item) for item in args.cadence}
        chosen = [
            (paths, meta)
            for paths, meta in eligible
            if tuple(meta[field] for field in fields) in wanted
        ]
        for key in sorted(wanted):
            matches = sum(tuple(meta[field] for field in fields) == key for _, meta in chosen)
            skipped_matches = [
                item for item in skipped if tuple(item[field] for field in fields) == key
            ]
            if matches > 1 or (not matches and not skipped_matches):
                raise ValueError(f"Explicit cadence {key!r} has {matches} eligible matches")
        bands = {item[1] for item in wanted}
    else:
        chosen = []
        for band in sorted(bands):
            entries = sorted(plan.get(band, []), key=lambda item: item[1]["source_id"])
            order = rng_for(args.seed, "catalog", band).permutation(len(entries))
            chosen.extend(entries[index] for index in order[: args.cadences_per_band])
    cadences = [Cadence(meta["band"], meta, original_paths[tuple(paths)]) for paths, meta in chosen]
    chosen_ids = {item.key["source_id"] for item in cadences}
    not_sampled = [meta for _, meta in eligible if meta["source_id"] not in chosen_ids]
    if not bands:
        raise ValueError("No catalog bands matched the selection")
    return cadences, bands, skipped, not_sampled


def source_stats(cadences):
    stats = {}
    for path in sorted({path for cadence in cadences for path in cadence.paths}):
        try:
            attributes = os.stat(path)
            stats[path] = [attributes.st_size, attributes.st_mtime_ns]
        except OSError:
            stats[path] = None
    return stats


def plot_curves(output, summary):
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    for band in sorted({row["band"] for row in summary["cells"]}):
        rows = [row for row in summary["cells"] if row["band"] == band]
        drifts = sorted({tuple(row["drift"]) for row in rows})
        widths = sorted({tuple(row["width"]) for row in rows})
        fig, axes = plt.subplots(
            len(widths),
            len(drifts),
            squeeze=False,
            sharex=True,
            sharey=True,
            figsize=(2.45 * len(drifts), 2.6 * len(widths) + 0.8),
            layout="constrained",
        )
        labels = {"proposed": "Proposed", "candidate": "Raw candidates", "net_candidate": "Net"}
        handles = {}
        for i, width in enumerate(widths):
            for j, drift in enumerate(drifts):
                axis = axes[i, j]
                axis.set(xscale="log", ylim=(-0.05, 1.05))
                if i == 0:
                    axis.set_title(
                        "0 Hz/s" if drift == (0, 0) else f"{drift[0]:.2g} to {drift[1]:.2g} Hz/s"
                    )
                if j == 0:
                    axis.set_ylabel(f"{width[0]:g}–{width[1]:g} Hz FWHM\nFraction")
                for kind, color in (("eti", "C0"), ("rfi_all", "C1")):
                    selected = sorted(
                        (
                            r
                            for r in rows
                            if r["kind"] == kind
                            and tuple(r["drift"]) == drift
                            and tuple(r["width"]) == width
                        ),
                        key=lambda r: r["snr"],
                    )
                    if not selected:
                        continue
                    x = [row["snr"] for row in selected]
                    for metric, style in zip(labels, (":", "--", "-"), strict=True):
                        rates = [row[metric]["rate"] for row in selected]
                        (line,) = axis.plot(x, rates, color=color, linestyle=style, marker=".")
                        handles[kind, metric] = line
                    ci = [row["net_candidate"]["ci95"] for row in selected]
                    axis.fill_between(
                        x,
                        [lo if lo is not None else float("nan") for lo, _ in ci],
                        [hi if hi is not None else float("nan") for _, hi in ci],
                        color=color,
                        alpha=0.12,
                    )
        fig.supxlabel(f"Requested {summary['provenance']['spec']['snr_definition']} S/N")
        fig.suptitle(f"{band} band injection recovery")
        fig.legend(
            handles.values(),
            [f"{kind} · {labels[metric]}" for kind, metric in handles],
            loc="outside lower center",
            ncols=3,
        )
        safe_band = re.sub(r"[^A-Za-z0-9_-]", "_", band)
        if safe_band != band:
            safe_band += "_" + hashlib.sha256(band.encode()).hexdigest()[:8]
        fig.savefig(output / f"recovery_{safe_band}.png", dpi=130)
        plt.close(fig)


def configure_inference(args):
    import numpy as np  # noqa: PLC0415

    from aetherscan import location_probe as probe  # noqa: PLC0415
    from aetherscan import tile_grid  # noqa: PLC0415
    from aetherscan.cli import apply_saved_config, collect_validation_errors  # noqa: PLC0415
    from aetherscan.config import ReproducibilityConfig, get_config, init_config  # noqa: PLC0415

    config = get_config() or init_config()
    apply_saved_config(str(args.config_path), decision_score_override=args.decision_score)
    for name in (
        "proposal",
        "decision_score",
        "mc_draws",
        "stat_threshold",
        "coarse_channel_width",
        "coarse_channel_bandwidth_mhz",
        "bandpass_method",
        "screening_threshold",
        "classification_threshold",
        "per_replica_batch_size",
        *CASCADE_FIELDS,
    ):
        if (value := getattr(args, name)) is not None:
            setattr(config.inference, name, value)
    inference_seed = args.inference_seed
    if inference_seed is None:
        inference_seed = ReproducibilityConfig().seed
    if inference_seed is None or inference_seed < 0:
        raise ValueError("--inference-seed must be a non-negative integer")
    config.reproducibility.seed = inference_seed
    probe.validate_config(config)
    # NOTE: a string raises TypeError in the shared validator's range comparison (#648). It
    # skips None, which raises TypeError in stride calculation. Check type, finiteness
    # and range before both so invalid fractions get one message.
    if config.inference.proposal == "tile_grid":
        fraction = config.inference.overlap_fraction
        if config.inference.overlap_search and (
            type(fraction) not in (int, float) or not 0 <= fraction <= 1
        ):
            raise ValueError(
                f"--overlap-fraction must be a finite number between 0 and 1, got {fraction!r}"
            )
        tile_grid.tile_stride(config)
    validation_fields = {f"inference.{name}" for name in CASCADE_FIELDS}
    validation_fields.add("inference.cadence_expected_obs")
    errors = collect_validation_errors(argparse.Namespace(command="inference"), num_replicas=None)
    # Recovery reads raw observations through its own inputs, so it needs no --inference-files.
    messages = [
        error.message
        for error in errors
        if error.field in validation_fields
        or (error.field == "inference.proposal" and error.fix_kind == "enum")
        or (error.field == "inference.skip_receiver_regions" and error.fix_kind == "format")
    ]
    if messages:
        raise ValueError("\n".join(messages))
    thresholds = (
        config.inference.stat_threshold,
        config.inference.screening_threshold,
        config.inference.classification_threshold,
    )
    if not all(np.isfinite(thresholds)) or config.inference.per_replica_batch_size < 1:
        raise ValueError("Thresholds must be finite and the encoder batch shape must be positive")
    if not all(0 <= value <= 1 for value in thresholds[1:]):
        raise ValueError("The screen and classification thresholds must lie in [0, 1]")
    return config


def run(args):
    from dataclasses import replace  # noqa: PLC0415

    from aetherscan import __version__  # noqa: PLC0415
    from aetherscan import injection_recovery as recovery  # noqa: PLC0415
    from aetherscan import location_probe as probe  # noqa: PLC0415
    from aetherscan.backgrounds import _git_commit, _sha256  # noqa: PLC0415
    from aetherscan.preprocessing import CadenceSkipError  # noqa: PLC0415
    from aetherscan.receiver_bands import (  # noqa: PLC0415
        band_label,
        region_record,
        unknown_band_message,
    )
    from aetherscan.signal_model import InjectionSpec  # noqa: PLC0415

    config = configure_inference(args)
    saved = json.loads(args.config_path.read_text(encoding="utf-8"))
    stored_spec = saved.get("training", {}).get("injection_spec")
    if args.spec:
        stored_spec = json.loads(args.spec.read_text(encoding="utf-8"))
    spec = (
        InjectionSpec.from_dict(stored_spec)
        if stored_spec is not None
        else InjectionSpec(matched_downsample=config.data.downsample_factor)
    )
    if args.snr_definition:
        spec = replace(spec, snr_definition=args.snr_definition)
    if spec.matched_downsample != config.data.downsample_factor:
        raise ValueError("Injection spec matched_downsample must equal the model downsample factor")
    cells = recovery.grid(spec, args.snr, args.drift_edges, args.width_edges, args.kinds)
    cadences, bands, skips, not_sampled = select_cadences(args, config)
    schedule = recovery.schedule(cadences, cells, args.injections_per_cell, args.seed)
    files = {"encoder": args.encoder_path, "forest": args.rf_path, "config": args.config_path}
    if config.rf.calibration_active:
        files["calibrator"] = args.rf_path.with_name(
            args.rf_path.name.replace("random_forest", "rf_calibrator")
        )
        if files["calibrator"] == args.rf_path:
            raise ValueError(
                "The forest filename must include random_forest to resolve its calibrator"
            )
    provenance = {
        "tool_version": recovery.VERSION,
        "package_version": __version__,
        "git_commit": _git_commit(),
        "working_directory": str(Path.cwd()),
        "model_files": {
            key: {"path": str(path.resolve()), "sha256": _sha256(path)}
            for key, path in files.items()
        },
        "catalog": None
        if args.catalog is None
        else {"path": str(args.catalog.resolve()), "sha256": _sha256(args.catalog)},
        "config": {
            name: asdict(getattr(config, name))
            for name in ("inference", "data", "reproducibility", "rf", "beta_vae")
        },
        "spec": spec.to_dict(),
        "seed": args.seed,
        "inference_seed": config.reproducibility.seed,
        "channels_per_pass": args.channels_per_pass,
        "injections_per_cell": args.injections_per_cell,
        "grid": [asdict(cell) for cell in cells],
        "bands": sorted(bands),
        "cadences": [asdict(c) for c in sorted(cadences, key=lambda c: c.identity)],
        "inputs": source_stats(cadences),
        "selection_skips": list(skips),
    }
    if config.inference.skip_receiver_regions:
        # What the setting applies per band of the cadences that are measured (`bands` also
        # holds the labels of cadences the selection left out). A label the table does not
        # know leaves nothing out: the artifacts and the console must say so, or a mistyped
        # --band reads as "the setting changes nothing".
        labels = sorted({band_label(cadence.band) for cadence in cadences})
        provenance["receiver_regions"] = {label: region_record(label) for label in labels}
        for label in labels:
            if not provenance["receiver_regions"][label]["known_band"]:
                print(unknown_band_message(label), file=sys.stderr)

    assets = None

    def score(stamps, starts, settings, paths):
        nonlocal assets
        if assets is None:
            from aetherscan.main import setup_gpu_strategy  # noqa: PLC0415

            strategy = setup_gpu_strategy()
            if strategy is None:
                raise ValueError("Production inference requires a GPU strategy to score stamps")
            assets = probe.load_scoring_assets(
                str(args.encoder_path),
                str(args.rf_path),
                str(args.config_path),
                settings,
                strategy=strategy,
            )
        return probe.score_prepared_stamps(stamps, starts, assets, settings, paths)

    def measure(cadence):
        print(f"Measuring {cadence.band} {cadence.key}", file=sys.stderr)
        try:
            context, time = recovery.open_cadence(cadence, config)
            return recovery.measure_cadence(
                cadence,
                context,
                time,
                schedule[cadence.identity],
                spec,
                args.seed,
                args.workers,
                args.channels_per_pass,
                score,
                args.batch_size,
            )
        except (
            recovery.ObservationReadError,
            CadenceSkipError,
            recovery.InvalidCadenceError,
        ) as exc:
            return {
                "records": [],
                "misses": [],
                "skip": {
                    "reason": getattr(exc, "reason", type(exc).__name__),
                    "detail": str(exc),
                    "path": getattr(exc, "path", None),
                    "requested_trials": len(schedule[cadence.identity]),
                },
            }

    records, misses = [], []
    for cadence, outcome in recovery.checkpointed(args.output_dir, provenance, cadences, measure):
        identity = {"cadence": cadence.key, "band": cadence.band, "paths": cadence.paths}
        if outcome["skip"]:
            skips.append({**identity, **outcome["skip"]})
        misses.extend({**identity, **item} for item in outcome["misses"])
        records.extend(outcome["records"])
    records.sort(
        key=lambda row: (row["cadence_identity"], recovery.json_line(row["cell"]), row["trial"])
    )
    summary = recovery.summarize(
        records, bands, cells, args.injections_per_cell, provenance, skips, misses, not_sampled
    )
    recovery.atomic_lines(args.output_dir / "records.jsonl", map(recovery.json_line, records))
    recovery.atomic_lines(args.output_dir / "summary.json", [recovery.json_line(summary)])
    plot_curves(args.output_dir, summary)


def main() -> int:
    src = str(Path(__file__).resolve().parents[1] / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    parser = build_parser()
    args = parser.parse_args()
    for key in (
        "cadences_per_band",
        "injections_per_cell",
        "channels_per_pass",
        "batch_size",
        "workers",
    ):
        if getattr(args, key) < 1:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    try:
        run(args)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
