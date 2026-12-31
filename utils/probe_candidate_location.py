#!/usr/bin/env python3
"""Trace specified sky-frequency locations through Aetherscan's inference cascade.

Heavy scientific imports happen only after argument parsing, so ``--help`` works in a
stdlib-only environment. The probe is read-only except for explicitly requested plots and CSV.

Example (container path, explicit artifacts — the cluster-standard trio):

    ./utils/run_container.sh python utils/probe_candidate_location.py \\
        --catalog /path/to/catalog.csv --target NGC1172 --band C \\
        --frequency-mhz 4026.4159 7499.0 \\
        --encoder-path /path/to/vae_encoder_<tag>.keras \\
        --rf-path /path/to/random_forest_<tag>.joblib \\
        --config-path /path/to/config_<tag>.json \\
        --csv probe_results.csv --plot-dir probe_plots
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from aetherscan.config import Config
    from aetherscan.location_probe import LocationReader, ProbeContext, ProbeResult
    from aetherscan.preprocessing import CadenceGeometry


def build_parser() -> argparse.ArgumentParser:
    """Build the standalone probe CLI without importing the scientific stack."""
    parser = argparse.ArgumentParser(
        description=(
            "Probe one or more frequencies through Aetherscan energy detection, stamp "
            "preprocessing, deterministic screening, and seeded Monte Carlo scoring."
        )
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--h5-files",
        nargs=6,
        metavar=("OBS1", "OBS2", "OBS3", "OBS4", "OBS5", "OBS6"),
        help="Six observation .h5 paths in cadence row order (ABACAD)",
    )
    source.add_argument(
        "--catalog",
        help="Catalog CSV to group using the saved inference cadence-grouping config",
    )
    parser.add_argument("--target", help="Exact Target value for --catalog resolution")
    parser.add_argument("--band", help="Exact Band value for --catalog resolution")
    parser.add_argument("--session", help="Optional exact Session value for --catalog resolution")
    parser.add_argument(
        "--cadence-id",
        help="Optional exact Cadence ID value for --catalog resolution (with the node suffix "
        "for a per-node stream, e.g. 44740-blc46)",
    )
    parser.add_argument(
        "--frequency-mhz",
        type=float,
        nargs="+",
        action="extend",
        required=True,
        metavar="MHZ",
        help="One or more target frequencies in MHz; the option may be repeated",
    )
    parser.add_argument("--encoder-path", required=True, help="Saved VAE encoder (.keras)")
    parser.add_argument("--rf-path", required=True, help="Saved Random Forest (.joblib)")
    parser.add_argument(
        "--config-path",
        required=True,
        help="Saved config JSON from the same training run",
    )
    parser.add_argument(
        "--plot-dir",
        help="Optional directory for one six-panel normalized waterfall PNG per frequency",
    )
    parser.add_argument("--csv", help="Optional path for the probe results CSV")
    parser.add_argument(
        "--per-replica-batch-size",
        type=int,
        help="Use the same encoder batch shape as the inference run",
    )
    parser.add_argument(
        "--decision-score",
        choices=("deterministic", "mc_mean"),
        help="Override the saved decision rule to match the inference run",
    )
    parser.add_argument(
        "--mc-draws",
        type=int,
        help="Override the saved inference Monte Carlo draw count",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help=(
            "Root seed for the MC draws. apply_saved_config deliberately does NOT layer the "
            "saved run's reproducibility section (#303 allowlist), so without this flag the "
            "probe uses the process-default seed — pass the run's --seed to mirror it"
        ),
    )
    parser.add_argument(
        "--cadence-seed-key",
        type=int,
        help="Deprecated and ignored. MC uses the ordered observation paths as the cadence key.",
    )
    parser.add_argument(
        "--traceback",
        action="store_true",
        help="Print full tracebacks in addition to the one-line ERROR summaries",
    )
    return parser


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.catalog and (args.target is None or args.band is None):
        parser.error("--catalog requires both --target and --band")
    if args.h5_files and any(
        value is not None for value in (args.target, args.band, args.session, args.cadence_id)
    ):
        parser.error("--target/--band/--session/--cadence-id are only valid with --catalog")
    if args.per_replica_batch_size is not None and args.per_replica_batch_size < 1:
        parser.error("--per-replica-batch-size must be positive")
    if args.mc_draws is not None and args.mc_draws < 0:
        parser.error(f"--mc-draws must be nonnegative, got {args.mc_draws}")
    if args.seed is not None and args.seed < 0:
        parser.error(f"--seed must be >= 0, got {args.seed}")
    if args.cadence_seed_key is not None:
        print(
            "--cadence-seed-key is deprecated and ignored. The ordered observation paths supply the cadence key.",
            file=sys.stderr,
        )
    non_finite = [value for value in args.frequency_mhz if not math.isfinite(value)]
    if non_finite:
        parser.error(f"--frequency-mhz values must be finite, got {non_finite}")


def _make_src_importable() -> None:
    """Make the checkout's ``src`` tree importable for direct script invocation."""
    repo_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(repo_root / "src"))


def _load_config(args: argparse.Namespace) -> Config:
    # Local imports are deliberate: argparse --help must not require TensorFlow or scipy.
    from aetherscan.cli import apply_saved_config  # noqa: PLC0415
    from aetherscan.config import init_config  # noqa: PLC0415
    from aetherscan.location_probe import validate_config  # noqa: PLC0415

    config = init_config()
    apply_saved_config(args.config_path, decision_score_override=args.decision_score)
    if args.per_replica_batch_size is not None:
        config.inference.per_replica_batch_size = args.per_replica_batch_size
    if args.decision_score is not None:
        config.inference.decision_score = args.decision_score
    if args.mc_draws is not None:
        config.inference.mc_draws = args.mc_draws
    if args.seed is not None:
        config.reproducibility.seed = args.seed

    validate_config(config)
    if config.inference.skip_receiver_regions:
        raise ValueError(
            "inference.skip_receiver_regions is on in this config, and this tool does not apply it "
            "yet (#632): it would look at frequencies the search leaves out. Use a config with "
            "the setting off."
        )
    return config


def _catalog_key_map(group: Any, group_by_cols: list[str]) -> dict[str, str]:
    return {
        str(column).strip().lower(): str(value)
        for column, value in zip(group_by_cols, group.key, strict=True)
    }


def _format_catalog_match(group: Any) -> str:
    paths = ", ".join(group.h5_paths)
    return f"key={group.key!r}, observations={len(group.h5_paths)}, h5_paths=[{paths}]"


def _resolve_catalog(args: argparse.Namespace, config: Any) -> list[str]:
    from aetherscan.preprocessing import group_observations_from_csv  # noqa: PLC0415

    group_by_cols = list(config.inference.cadence_group_by_cols)
    # NOTE: reuses preprocessing.py:967-1044, preserving ordered grouping and flagged groups.
    valid, flagged = group_observations_from_csv(
        csv_path=args.catalog,
        group_by_cols=group_by_cols,
        h5_path_col=config.inference.cadence_h5_path_col,
        expected_obs=config.inference.cadence_expected_obs,
        split_node_streams=True,
    )

    wanted = {
        "target": args.target,
        "band": args.band,
        "session": args.session,
        "cadence id": args.cadence_id,
    }
    matches = []
    for group in [*valid, *flagged]:
        key_map = _catalog_key_map(group, group_by_cols)
        if all(value is None or key_map.get(name) == value for name, value in wanted.items()):
            matches.append(group)

    if not matches:
        filters = ", ".join(f"{name}={value!r}" for name, value in wanted.items() if value)
        raise ValueError(f"Catalog filter matched no cadence group: {filters}")
    if len(matches) > 1:
        listing = "\n".join(
            f"  {index}. {_format_catalog_match(group)}" for index, group in enumerate(matches, 1)
        )
        raise ValueError(
            f"Catalog filter is ambiguous; matched {len(matches)} cadence groups:\n{listing}"
        )
    match = matches[0]
    if not match.is_valid:
        raise ValueError(
            "Catalog filter selected a flagged cadence instead of a six-observation group: "
            f"{_format_catalog_match(match)}"
        )
    return list(match.h5_paths)


def _write_plot(
    result: ProbeResult,
    index: int,
    plot_dir: str,
    axis: CadenceGeometry,
) -> str:
    import matplotlib.pyplot as plt  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    destination = Path(plot_dir)
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / (f"probe_{index:02d}_{result.requested_frequency_mhz:.6f}_MHz.png")

    # Six small multiples use one scale and one sequential map. The target is the only accent.
    fig, panels = plt.subplots(6, 1, figsize=(10, 10), sharex=True, sharey=True)
    factor = (result.stamp_end_bin - result.stamp_start_bin) // result.normalized_stamp.shape[-1]
    # imshow's extent wants pixel EDGES; downsampled pixel i spans raw bins
    # [start + i*factor, start + (i+1)*factor), so the edges sit half a raw bin outside
    # the first/last bin centers.
    edge_bins = result.stamp_start_bin + np.array(
        [-0.5, result.normalized_stamp.shape[-1] * factor - 0.5]
    )
    frequencies = axis.fch1 + axis.foff * edge_bins
    image = None
    for observation, panel in enumerate(panels):
        image = panel.imshow(
            result.normalized_stamp[observation],
            aspect="auto",
            origin="lower",
            interpolation="nearest",
            cmap="magma",
            vmin=0.0,
            vmax=1.0,
            extent=(frequencies[0], frequencies[-1], 0, result.normalized_stamp.shape[1] - 1),
        )
        panel.axvline(result.requested_frequency_mhz, color="#35b5d8", linewidth=0.9)
        source = "ON" if observation % 2 == 0 else "OFF"
        pair = observation // 2 + 1
        panel.text(
            0.006,
            0.84,
            f"{source} {pair}",
            transform=panel.transAxes,
            color="white",
            fontsize=9,
            ha="left",
            va="top",
        )
        panel.set_ylabel("time bin", fontsize=8)
        panel.tick_params(length=0, labelsize=8)
        for spine in panel.spines.values():
            spine.set_visible(False)
    panels[-1].set_xlabel("frequency (MHz)", fontsize=9)
    panels[0].set_title(
        f"{result.requested_frequency_mhz:.9f} MHz | h5 bin {result.absolute_bin} | "
        "cyan: requested frequency",
        loc="left",
        fontsize=10,
    )
    fig.subplots_adjust(left=0.09, right=0.88, top=0.95, bottom=0.07, hspace=0.08)
    colorbar_axis = fig.add_axes((0.9, 0.12, 0.012, 0.76))
    fig.colorbar(image, cax=colorbar_axis, label="normalized log power")
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)
    result.plot_path = str(output)
    return str(output)


def _format_number(value: float) -> str:
    return "nan" if not math.isfinite(value) else f"{value:.6g}"


def _print_table(results: list[ProbeResult], config: Any) -> None:
    if not results:
        return
    rows = []
    for result in results:
        if result.status != "ok":
            has_bins = result.absolute_bin >= 0
            frequency_cell = f"{result.requested_frequency_mhz:.9f}"
            if result.stamp_clamped:
                frequency_cell += " (clamped)"
            rows.append(
                [
                    frequency_cell,
                    str(result.absolute_bin) if has_bins else "ERROR",
                    f"{result.coarse_channel}:{result.bin_in_coarse}" if has_bins else "-",
                    _format_number(result.ed_max_k2),
                    ("yes" if result.ed_would_propose else "no") if has_bins else "-",
                    "-",
                    "-",
                    "-",
                    "-",
                    "-",
                    "-",
                ]
            )
            continue
        frequency_cell = f"{result.requested_frequency_mhz:.9f}"
        if result.stamp_clamped:
            frequency_cell += " (clamped)"
        rows.append(
            [
                frequency_cell,
                str(result.absolute_bin),
                f"{result.coarse_channel}:{result.bin_in_coarse}",
                _format_number(result.ed_max_k2),
                "yes" if result.ed_would_propose else "no",
                f"{result.raw_rf_probability:.6f}",
                f"{result.screening_probability:.6f}",
                "PASS" if result.screen_pass else "FAIL",
                f"{result.mc_mean:.6f}",
                f"{result.mc_std:.6f}",
                f"{result.decision_probability:.6f}",
            ]
        )
    headers = [
        "Frequency MHz",
        "Bin",
        "Coarse:fine",
        "max k^2",
        "ED proposes",
        "RF raw",
        "Screen P",
        "Screen gate",
        "MC mean",
        "MC std",
        "Decision P",
    ]
    widths = [
        max(len(header), *(len(row[column]) for row in rows))
        for column, header in enumerate(headers)
    ]
    print("  ".join(header.ljust(widths[index]) for index, header in enumerate(headers)))
    print("  ".join("-" * width for width in widths))
    for row in rows:
        print("  ".join(value.ljust(widths[index]) for index, value in enumerate(row)))

    print()
    for result in results:
        if result.status != "ok":
            if result.absolute_bin >= 0:
                ed_part = "would" if result.ed_would_propose else "would not"
                clamp_part = (
                    "[stamp clamped off-center at a band edge] " if result.stamp_clamped else ""
                )
                print(
                    f"VERDICT {result.requested_frequency_mhz:.9f} MHz: {clamp_part}ED {ed_part} "
                    f"propose this location; stamp stage failed — {result.error}"
                )
            else:
                print(
                    f"VERDICT {result.requested_frequency_mhz:.9f} MHz: "
                    f"preprocessing failed — {result.error}"
                )
            continue
        if not result.ed_would_propose:
            prefix = "ED would not propose this location; forced scoring says: "
        else:
            prefix = "ED would propose this location; scoring says: "
        if result.stamp_clamped:
            prefix = "[stamp clamped off-center at a band edge] " + prefix
        verdict = "candidate" if result.is_candidate else "not a candidate"
        rule = config.inference.decision_score
        threshold = config.inference.classification_threshold
        screened = (
            " (below or equal to the screen threshold)"
            if rule == "mc_mean" and not result.screen_pass
            else ""
        )
        print(
            f"VERDICT {result.requested_frequency_mhz:.9f} MHz: {prefix}"
            f"{rule} P={result.decision_probability:.6f}, strict threshold {threshold:g}"
            f"{screened}: {verdict}."
        )


def _csv_row(result: ProbeResult, context: ProbeContext) -> dict[str, Any]:
    config = context.config
    mc_scoring_mode = ""
    if result.status == "ok":
        mc_scoring_mode = "skipped"
        if config.inference.mc_draws:
            mc_scoring_mode = "production pass-2" if result.screen_pass else "forced below screen"
    row = {
        "status": result.status,
        "error": result.error,
        "requested_frequency_mhz": result.requested_frequency_mhz,
        "resolved_frequency_mhz": result.resolved_frequency_mhz,
        "frequency_offset_hz": result.frequency_offset_hz,
        "absolute_bin": result.absolute_bin,
        "coarse_channel": result.coarse_channel,
        "bin_in_coarse": result.bin_in_coarse,
        "stamp_start_bin": result.stamp_start_bin,
        "stamp_end_bin_exclusive": result.stamp_end_bin,
        "stamp_clamped": result.stamp_clamped,
        "on1_max_k2": result.on_max_k2[0],
        "on2_max_k2": result.on_max_k2[1],
        "on3_max_k2": result.on_max_k2[2],
        "ed_max_k2": result.ed_max_k2,
        "ed_proposal_max_k2": result.proposal_max_k2,
        "ed_proposal_scan_lo_exclusive": result.proposal_scan_lo_exclusive,
        "ed_proposal_scan_hi_inclusive": result.proposal_scan_hi_inclusive,
        "stat_threshold": config.inference.stat_threshold,
        "ed_would_propose": result.ed_would_propose,
        "bandpass_method_used": context.bandpass_method,
        "latent_variant": config.rf.latent_variant,
        "raw_rf_probability": result.raw_rf_probability,
        "screening_probability": result.screening_probability,
        "screening_threshold": config.inference.screening_threshold,
        "screen_pass": result.screen_pass,
        "mc_mean": result.mc_mean,
        "mc_std": result.mc_std,
        "mc_draws": config.inference.mc_draws,
        "mc_scoring_mode": mc_scoring_mode,
        "classification_threshold": config.inference.classification_threshold,
        "decision_score": config.inference.decision_score,
        "decision_probability": result.decision_probability,
        "is_candidate": result.is_candidate,
        "mc_pass": result.mc_pass,
        "plot_path": result.plot_path,
    }
    if result.status != "ok":
        # Booleans have no honest value where the stage never ran — blank beats a default
        # False an aggregation would count as a real verdict. Stamp-stage failures KEEP the
        # bin/ED fields they actually computed (absolute_bin >= 0 marks that shape).
        row["screen_pass"] = ""
        row["mc_pass"] = ""
        row["is_candidate"] = ""
        if result.absolute_bin < 0:
            row["stamp_clamped"] = ""
            row["ed_would_propose"] = ""
    return row


def _write_csv(path: str, results: list[ProbeResult], context: ProbeContext) -> None:
    if not results:
        return
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    rows = [_csv_row(result, context) for result in results]
    with destination.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _run(args: argparse.Namespace, *, reader: LocationReader | None = None) -> None:
    from aetherscan import location_probe  # noqa: PLC0415

    config = _load_config(args)
    h5_paths = list(args.h5_files) if args.h5_files else _resolve_catalog(args, config)
    if len(h5_paths) != 6:
        raise ValueError(f"Expected exactly six observation paths, got {len(h5_paths)}")
    axis = location_probe.resolve_geometry(h5_paths, config)
    data_dtypes = location_probe.resolve_data_dtypes(h5_paths)
    bandpass_flatten, bandpass_method, warning = location_probe.select_bandpass_flattener(
        config, axis
    )
    if warning:
        print(f"WARNING: {warning}", file=sys.stderr)
    context = location_probe.ProbeContext(
        h5_paths=h5_paths,
        axis=axis,
        config=config,
        bandpass_flatten=bandpass_flatten,
        bandpass_method=bandpass_method,
        data_dtypes=data_dtypes,
        reader=reader if reader is not None else location_probe.HDF5LocationReader(),
    )
    # One bad location must not abort a batch over a published event table — capture the
    # failure per frequency and keep going; error rows carry the reason in table and CSV.
    results = []
    for frequency in args.frequency_mhz:
        try:
            result = location_probe.prepare_location(
                context, frequency, capture_traceback=args.traceback
            )
            if result.error_traceback:
                print(result.error_traceback, end="", file=sys.stderr)
            results.append(result)
        except Exception as exc:
            if args.traceback:
                import traceback  # noqa: PLC0415

                traceback.print_exc()
            results.append(
                location_probe.ProbeResult(
                    requested_frequency_mhz=frequency,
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
                    error=f"{type(exc).__name__}: {exc}",
                )
            )
    scorable = [result for result in results if result.status == "ok"]
    if scorable:
        assets = location_probe.load_scoring_assets(
            args.encoder_path, args.rf_path, args.config_path, config
        )
        location_probe.score_locations(scorable, assets, config, h5_paths)
    if args.plot_dir and scorable:
        for index, result in enumerate(results, start=1):
            if result.status == "ok":
                _write_plot(result, index, args.plot_dir, axis)
    if args.csv:
        _write_csv(args.csv, results, context)

    print("Cadence observations (row order):")
    for index, path in enumerate(h5_paths, start=1):
        print(f"  {index}: {path}")
    print(
        f"Axis: fch1={axis.fch1:.9f} MHz, foff={axis.foff:.12g} MHz/bin, "
        f"nchans={axis.nchans}, coarse channel width={axis.coarse_channel_width}"
    )
    print(
        f"Preprocessing: bandpass={bandpass_method}, stamp_width="
        f"{config.inference.stamp_width}, downsample_factor={config.data.downsample_factor}, "
        f"ED window/step={config.inference.detection_window_size}/"
        f"{config.inference.detection_step_size}, stat_threshold="
        f"{config.inference.stat_threshold:g}, overlap_search="
        f"{config.inference.overlap_search} (fraction {config.inference.overlap_fraction:g})"
    )
    print(
        "ED column semantics: 'max k^2' is the in-stamp maximum (what the waterfall shows); "
        "'ED proposes' scans every hit position whose production stamp — center or ±overlap "
        "offset, in bounds — would cover the location, so a NO is sound (given the same "
        "bandpass method as the run); a YES is an upper bound w.r.t. dedup absorption alone, "
        "which is not replayed"
    )
    print(
        f"Scoring: latent_variant={config.rf.latent_variant}, "
        f"decision_score={config.inference.decision_score}, mc_draws="
        f"{config.inference.mc_draws}, root_seed={config.reproducibility.seed}. "
        "To reproduce a stored stamp, probe its center frequency with the same observation "
        "paths and order, model artifacts, and inference settings."
    )
    print()
    _print_table(results, config)
    if args.csv:
        print(f"CSV: {args.csv}")
    if args.plot_dir and scorable:
        print(f"Plots: {args.plot_dir}")
    if not scorable:
        raise ValueError("Every requested frequency failed preprocessing; see the error rows above")


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    _validate_args(parser, args)
    _make_src_importable()
    try:
        _run(args)
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
    except Exception as exc:
        if args.traceback:
            import traceback  # noqa: PLC0415

            traceback.print_exc()
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
