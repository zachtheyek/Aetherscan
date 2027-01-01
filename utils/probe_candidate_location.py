#!/usr/bin/env python3
"""Trace specified sky-frequency locations through Aetherscan's configured search.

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
    from numpy.typing import NDArray

    from aetherscan.config import Config
    from aetherscan.location_probe import LocationReader, ProbeContext, ProbeResult
    from aetherscan.preprocessing import CadenceGeometry


def build_parser() -> argparse.ArgumentParser:
    """Build the standalone probe CLI without importing the scientific stack."""
    parser = argparse.ArgumentParser(
        description=(
            "Probe one or more frequencies through Aetherscan's configured proposal, "
            "stamp preprocessing, and model scoring."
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
    parser.add_argument(
        "--band",
        help="Exact Band value for --catalog, or receiver band for --h5-files with region skipping",
    )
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
        help="Optional directory for six-panel waterfall PNGs, one per stamp or covering tile",
    )
    parser.add_argument("--csv", help="Optional path for the probe results CSV")
    parser.add_argument(
        "--proposal",
        choices=("energy_detection", "tile_grid"),
        help="Override the saved proposal",
    )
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
        value is not None for value in (args.target, args.session, args.cadence_id)
    ):
        parser.error("--target/--session/--cadence-id are only valid with --catalog")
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
    from aetherscan.config import PROPOSAL_CHOICES, init_config  # noqa: PLC0415
    from aetherscan.location_probe import validate_config  # noqa: PLC0415
    from aetherscan.tile_grid import tile_stride  # noqa: PLC0415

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
    if args.proposal is not None:
        config.inference.proposal = args.proposal

    validate_config(config)
    settings = config.inference
    if settings.proposal not in PROPOSAL_CHOICES:
        raise ValueError(
            f"inference.proposal must be energy_detection or tile_grid, got {settings.proposal!r}"
        )
    if type(settings.skip_receiver_regions) is not bool:
        raise ValueError("inference.skip_receiver_regions must be a boolean")
    # This tool has no flag for the fraction: the messages name the setting.
    fraction = settings.overlap_fraction
    if settings.proposal == "tile_grid":
        # NOTE: accepts and refuses what configure_inference in utils/injection_recovery.py
        # does on the tile grid (that configurator also applies recovery-specific overrides,
        # seed handling and validation, so it is not shared). With the overlap search on the
        # fraction sets the stride and must be a real number, not a boolean. With it off
        # the fraction is unused: a missing one is fine, and a given one is refused only
        # where the pipeline's validation refuses it (a JSON true passes there, as 1).
        if settings.overlap_search:
            invalid = type(fraction) not in (int, float) or not 0 <= fraction <= 1
        else:
            invalid = fraction is not None and (
                not isinstance(fraction, (int, float)) or not 0 <= fraction <= 1
            )
        if invalid:
            raise ValueError(
                "inference.overlap_fraction must be a finite number between 0 and 1, "
                f"got {fraction!r}"
            )
        tile_stride(config)
    elif settings.overlap_search and (
        not isinstance(fraction, (int, float)) or not 0 <= fraction <= 1
    ):
        # The cascade places its overlap stamps by the fraction. What the pipeline accepts
        # is accepted here (a JSON true counts as 1 there too); anything else would fail
        # at every frequency, so it is refused once, here.
        raise ValueError(
            f"inference.overlap_fraction must be a number between 0 and 1, got {fraction!r}"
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
    axis: CadenceGeometry,
    output: Path,
    frequency: float,
    absolute_bin: int,
    start: int,
    end: int,
    stamp: NDArray[Any] | None,
) -> str:
    import matplotlib.pyplot as plt  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    output.parent.mkdir(parents=True, exist_ok=True)

    # Six small multiples use one scale and one sequential map. The target is the only accent.
    fig, panels = plt.subplots(6, 1, figsize=(10, 10), sharex=True, sharey=True)
    span = end - start
    if stamp is not None:
        factor = span // stamp.shape[-1]
        span = stamp.shape[-1] * factor
    # imshow's extent wants pixel edges, half a raw bin outside the first/last bin centers.
    edge_bins = start + np.array([-0.5, span - 0.5])
    frequencies = axis.fch1 + axis.foff * edge_bins
    image = None
    for observation, panel in enumerate(panels):
        if stamp is not None:
            image = panel.imshow(
                stamp[observation],
                aspect="auto",
                origin="lower",
                interpolation="nearest",
                cmap="magma",
                vmin=0.0,
                vmax=1.0,
                extent=(frequencies[0], frequencies[-1], 0, stamp.shape[1] - 1),
            )
        else:
            panel.set_xlim(frequencies)
            panel.set_facecolor("#181818")
            panel.text(0.5, 0.5, "Invalid tile", transform=panel.transAxes, color="white")
        panel.axvline(frequency, color="#35b5d8", linewidth=0.9)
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
        f"{frequency:.9f} MHz | h5 bin {absolute_bin} | cyan: requested frequency",
        loc="left",
        fontsize=10,
    )
    fig.subplots_adjust(left=0.09, right=0.88, top=0.95, bottom=0.07, hspace=0.08)
    if image is not None:
        colorbar_axis = fig.add_axes((0.9, 0.12, 0.012, 0.76))
        fig.colorbar(image, cax=colorbar_axis, label="normalized log power")
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(output)


def _format_number(value: float) -> str:
    return "nan" if not math.isfinite(value) else f"{value:.6g}"


def _print_rows(headers: list[str], rows: list[list[str]]) -> None:
    widths = [
        max([len(header), *(len(row[column]) for row in rows)])
        for column, header in enumerate(headers)
    ]
    print("  ".join(header.ljust(widths[index]) for index, header in enumerate(headers)))
    print("  ".join("-" * width for width in widths))
    for row in rows:
        print("  ".join(value.ljust(widths[index]) for index, value in enumerate(row)))


def _ed_verdict(result: ProbeResult) -> str:
    if result.ed_would_propose:
        return "ED would propose this location"
    if result.left_out_by_skipping:
        # No window that the search evaluates has a kept placement covering the bin, and
        # one would with skipping off. (A placement that straddles a region's edge does
        # cover a bin inside the region: such a location is searched, and simply not
        # proposed when its statistic is low or undefined.)
        return (
            "inference.skip_receiver_regions leaves this location out of the search "
            f"(band {result.receiver_band})"
        )
    return "ED would not propose this location"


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
    _print_rows(headers, rows)

    print()
    for result in results:
        if result.status != "ok":
            if result.absolute_bin >= 0:
                clamp_part = (
                    "[stamp clamped off-center at a band edge] " if result.stamp_clamped else ""
                )
                print(
                    f"VERDICT {result.requested_frequency_mhz:.9f} MHz: {clamp_part}"
                    f"{_ed_verdict(result)}; stamp stage failed — {result.error}"
                )
            else:
                print(
                    f"VERDICT {result.requested_frequency_mhz:.9f} MHz: "
                    f"preprocessing failed — {result.error}"
                )
            continue
        scoring = "scoring" if result.ed_would_propose else "forced scoring"
        prefix = f"{_ed_verdict(result)}; {scoring} says: "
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
        "receiver_band": result.receiver_band,
        "in_skipped_region": (
            result.in_skipped_region
            if config.inference.skip_receiver_regions and result.absolute_bin >= 0
            else ""
        ),
        "ed_covered": (
            result.ed_covered
            if config.inference.skip_receiver_regions and result.absolute_bin >= 0
            else ""
        ),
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


def _write_csv(path: str, rows: list[dict[str, Any]]) -> bool:
    """Write the rows and return True; with no rows, write nothing and return False."""
    if not rows:
        return False
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return True


def _tile_csv_row(
    location: dict[str, Any],
    context: ProbeContext,
    outcome: dict[str, Any],
    tile: dict[str, Any],
    plot_path: str,
) -> dict[str, Any]:
    settings = context.config.inference
    start = tile.get("start")
    return {
        "status": location["status"],
        "error": location["error"] or tile.get("error"),
        "requested_frequency_mhz": location["requested_frequency_mhz"],
        "resolved_frequency_mhz": location.get("resolved_frequency_mhz"),
        "frequency_offset_hz": location.get("frequency_offset_hz"),
        "absolute_bin": location.get("absolute_bin"),
        "coarse_channel": location.get("coarse_channel"),
        "bin_in_coarse": location.get("bin_in_coarse"),
        "proposal": settings.proposal,
        "tile_start_bin": start,
        "tile_end_bin_exclusive": None if start is None else start + settings.stamp_width,
        "reference_offset": None if start is None else location["absolute_bin"] - start,
        "tile_searched": tile.get("searched"),
        "tile_valid": tile.get("valid"),
        "latent_variant": context.config.rf.latent_variant,
        "raw_rf_probability": tile.get("raw_rf_probability"),
        "screening_probability": tile.get("screening_probability"),
        "screening_threshold": settings.screening_threshold,
        "screen_pass": tile.get("screen_pass"),
        "mc_mean": tile.get("mc_mean"),
        "mc_std": tile.get("mc_std"),
        "mc_draws": settings.mc_draws,
        "classification_threshold": settings.classification_threshold,
        "decision_score": settings.decision_score,
        "decision_probability": tile.get("decision_probability"),
        "is_candidate": tile.get("is_candidate"),
        "location_attribution": outcome.get("attribution"),
        "location_is_candidate": outcome.get("candidate"),
        "receiver_band": context.band,
        "plot_path": plot_path,
    }


def _tile_verdict(rows: list[dict[str, Any]], tail: int) -> str:
    first = rows[0]
    if first["status"] == "error":
        return f"failed — {first['error']}"
    if first["tile_start_bin"] is None:
        reason = (
            f"in no tile: the last {tail} channels of the file (by channel index) are in no "
            "complete tile"
        )
        if first["location_attribution"] == "skipped_region":
            # The recovery tool's attribution for a bin no tile covers and a region skips.
            reason += (
                f", and the bin lies in a skipped receiver region (band {first['receiver_band']})"
            )
        return reason

    searched = [row for row in rows if row["tile_searched"]]
    candidates = [row for row in searched if row["is_candidate"]]
    if candidates:
        best = max(candidates, key=lambda row: row["decision_probability"])
        return (
            f"a candidate in tile {best['tile_start_bin']} (offset {best['reference_offset']}, "
            f"P={best['decision_probability']:.6f})"
        )
    scored = [row for row in (searched or rows) if row["decision_probability"] is not None]
    if scored:
        best = max(scored, key=lambda row: row["decision_probability"])
        detail = (
            f"best decision P={best['decision_probability']:.6f} in tile {best['tile_start_bin']}"
        )
    else:
        detail = "no decision score"
    if not searched:
        return (
            "left out of the search: every covering tile lies in a skipped receiver region "
            f"(band {first['receiver_band']}); "
            + (f"scored anyway: {detail}" if scored else "no covering tile could be scored")
        )
    return (
        f"searched in {len(searched)} tile(s), none is a candidate "
        f"({first['location_attribution']}; {detail})"
    )


def _print_grid_table(groups: list[list[dict[str, Any]]], tail: int) -> None:
    def cell(value: Any) -> str:
        if value is None:
            return "-"
        if type(value) is bool:
            return "yes" if value else "no"
        if isinstance(value, float):
            return _format_number(value)
        return str(value)

    headers = [
        "Frequency MHz",
        "Bin",
        "Tile start",
        "Offset",
        "Searched",
        "Valid",
        "RF raw",
        "Decision P",
        "Candidate",
    ]
    table = []
    for rows in groups:
        for row in rows:
            start = row["tile_start_bin"]
            if start is None:
                start = "ERROR" if row["status"] == "error" else "no tile"
            table.append(
                [f"{row['requested_frequency_mhz']:.9f}", cell(row["absolute_bin"]), str(start)]
                + [
                    cell(row[key])
                    for key in (
                        "reference_offset",
                        "tile_searched",
                        "tile_valid",
                        "raw_rf_probability",
                        "decision_probability",
                        "is_candidate",
                    )
                ]
            )
    _print_rows(headers, table)
    print()
    for rows in groups:
        print(f"VERDICT {rows[0]['requested_frequency_mhz']:.9f} MHz: {_tile_verdict(rows, tail)}.")


def _run_grid(args: argparse.Namespace, context: ProbeContext) -> None:
    from aetherscan import injection_recovery, location_probe, tile_grid  # noqa: PLC0415
    from aetherscan.manager.manager import raise_if_shutdown_requested  # noqa: PLC0415

    config = context.config
    settings = config.inference
    axis = context.axis
    width = settings.stamp_width
    stride = tile_grid.tile_stride(config)
    if axis.nchans < width:
        # The pipeline refuses such a cadence; so does the cascade mode's stamp placement.
        raise ValueError(f"nchans={axis.nchans} is smaller than configured stamp_width={width}")
    starts = tile_grid.tile_starts(axis.nchans, width, stride)
    searched = (
        tile_grid.searchable_starts(starts, axis.fch1, axis.foff, width, context.band)
        if settings.skip_receiver_regions
        else starts
    )
    assets = None
    prepared = {}

    def score(stamps, identities, config, paths):
        if args.plot_dir:
            prepared.update(zip(identities, stamps, strict=True))
        return location_probe.score_prepared_stamps(stamps, identities, assets, config, paths)

    groups = []
    for index, frequency in enumerate(args.frequency_mhz, start=1):
        location = {"status": "ok", "error": "", "requested_frequency_mhz": frequency}
        try:
            reference, resolved, offset_hz = location_probe.frequency_bin(axis, frequency)
        except Exception as exc:
            # As in cascade mode, whatever goes wrong at one frequency is that frequency's
            # row (a finite frequency far outside the band overflows, for example).
            raise_if_shutdown_requested(exc)
            if args.traceback:
                import traceback  # noqa: PLC0415

                traceback.print_exc()
            location.update(status="error", error=f"{type(exc).__name__}: {exc}")
            groups.append([_tile_csv_row(location, context, {}, {}, "")])
            continue

        coarse, fine = divmod(reference, axis.coarse_channel_width)
        location.update(
            absolute_bin=reference,
            resolved_frequency_mhz=resolved,
            frequency_offset_hz=offset_hz,
            coarse_channel=coarse,
            bin_in_coarse=fine,
        )
        covering = injection_recovery.covering_starts(starts, reference, width)
        searched_covering = injection_recovery.covering_starts(searched, reference, width)
        prepared.clear()
        if covering and assets is None:
            # Before any tile is scored and outside the handlers below: a model that cannot
            # be loaded ends the run. It is not one tile's failure.
            assets = location_probe.load_scoring_assets(
                args.encoder_path, args.rf_path, args.config_path, config
            )
        try:
            scores = injection_recovery.stamp_scores(
                context, searched_covering, score, settings.per_replica_batch_size
            )
            outcome = injection_recovery.verdict(
                None, searched_covering, scores, reference, context.skipped_intervals
            )
        except Exception as exc:
            # One bad location must not abort a batch (as in cascade mode).
            raise_if_shutdown_requested(exc)
            if args.traceback:
                import traceback  # noqa: PLC0415

                traceback.print_exc()
            location.update(status="error", error=f"{type(exc).__name__}: {exc}")
            groups.append([_tile_csv_row(location, context, {}, {}, "")])
            continue
        for start in covering:
            if start in scores:
                continue
            # A tile the search leaves out is read for information only. Whatever happens
            # to it must not change what is reported for the tiles the search reads, so
            # these are scored after them. Each on its own, so that one that cannot be read
            # does not hide another's score: at the default stride that is two tiles at most.
            try:
                scores.update(
                    injection_recovery.stamp_scores(
                        context, [start], score, settings.per_replica_batch_size
                    )
                )
            except Exception as exc:
                raise_if_shutdown_requested(exc)
                if args.traceback:
                    import traceback  # noqa: PLC0415

                    traceback.print_exc()
                error = f"{type(exc).__name__}: {exc}"
                print(
                    f"WARNING: tile {start}, which the search leaves out, could not be "
                    f"scored: {error}",
                    file=sys.stderr,
                )
                scores[start] = {"start": start, "valid": False, "error": error}
        rows = []
        for start in covering:
            tile = {**scores[start], "searched": start in searched_covering}
            path = ""
            if args.plot_dir:
                output = (
                    Path(args.plot_dir) / f"probe_{index:02d}_{frequency:.6f}_MHz_tile_{start}.png"
                )
                path = _write_plot(
                    axis, output, frequency, reference, start, start + width, prepared.get(start)
                )
            rows.append(_tile_csv_row(location, context, outcome, tile, path))
        groups.append(rows or [_tile_csv_row(location, context, outcome, {}, "")])

    _print_cadence(context.h5_paths, axis)
    detail = (
        f", searched={len(searched)} (band {context.band})"
        if settings.skip_receiver_regions
        else ""
    )
    print(f"Tile grid: stamp_width={width}, stride={stride}, grid tiles={len(starts)}{detail}")
    _print_scoring(config, tile_grid=True)
    tail = axis.nchans - (int(starts[-1]) + width if len(starts) else 0)
    _print_grid_table(groups, tail)
    if args.csv and _write_csv(args.csv, [row for rows in groups for row in rows]):
        print(f"CSV: {args.csv}")
    if args.plot_dir and any(row["plot_path"] for rows in groups for row in rows):
        print(f"Plots: {args.plot_dir}")
    if all(rows[0]["status"] == "error" for rows in groups):
        raise ValueError("Every requested frequency failed preprocessing; see the error rows above")


def _unused_bandpass(*args: Any, **kwargs: Any) -> Any:
    raise RuntimeError("The bandpass is not flattened where nothing is searched")


def _print_cadence(h5_paths: list[str], axis: CadenceGeometry) -> None:
    print("Cadence observations (row order):")
    for index, path in enumerate(h5_paths, start=1):
        print(f"  {index}: {path}")
    print(
        f"Axis: fch1={axis.fch1:.9f} MHz, foff={axis.foff:.12g} MHz/bin, "
        f"nchans={axis.nchans}, coarse channel width={axis.coarse_channel_width}"
    )


def _print_scoring(config: Config, *, tile_grid: bool = False) -> None:
    reference = "a frequency inside its tile" if tile_grid else "its center frequency"
    print(
        f"Scoring: latent_variant={config.rf.latent_variant}, "
        f"decision_score={config.inference.decision_score}, mc_draws="
        f"{config.inference.mc_draws}, root_seed={config.reproducibility.seed}. "
        f"To reproduce a stored stamp, probe {reference} with the same observation "
        "paths and order, model artifacts, and inference settings."
    )
    print()


def _run(
    args: argparse.Namespace,
    *,
    reader: LocationReader | None = None,
    parser: argparse.ArgumentParser | None = None,
) -> None:
    from aetherscan import location_probe  # noqa: PLC0415
    from aetherscan.manager.manager import raise_if_shutdown_requested  # noqa: PLC0415
    from aetherscan.receiver_bands import (  # noqa: PLC0415
        RECEIVER_BANDS,
        band_label,
        extent_skipped,
        skipped_index_intervals,
        unknown_band_message,
    )

    config = _load_config(args)
    settings = config.inference
    if args.h5_files:
        if settings.skip_receiver_regions and args.band is None:
            raise ValueError("inference.skip_receiver_regions requires --band with --h5-files")
        if not settings.skip_receiver_regions and args.band is not None:
            message = "--target/--band/--session/--cadence-id are only valid with --catalog"
            if parser is not None:
                parser.error(message)
            raise ValueError(message)
    h5_paths = list(args.h5_files) if args.h5_files else _resolve_catalog(args, config)
    if len(h5_paths) != 6:
        raise ValueError(f"Expected exactly six observation paths, got {len(h5_paths)}")
    axis = location_probe.resolve_geometry(h5_paths, config)
    data_dtypes = location_probe.resolve_data_dtypes(h5_paths)
    band = band_label(args.band) if settings.skip_receiver_regions else ""
    if settings.skip_receiver_regions:
        if band not in RECEIVER_BANDS:
            print(unknown_band_message(band), file=sys.stderr)
        skipped_intervals = skipped_index_intervals(band, axis.fch1, axis.foff, axis.nchans)
    else:
        skipped_intervals = ()
    if settings.proposal == "tile_grid":
        from aetherscan.injection_recovery import _no_grid_bandpass  # noqa: PLC0415

        bandpass_flatten, bandpass_method = _no_grid_bandpass, "none"
    elif skipped_intervals and all(
        extent_skipped(
            skipped_intervals,
            channel * axis.coarse_channel_width,
            (channel + 1) * axis.coarse_channel_width - 1,
        )
        for channel in range(axis.n_coarse_channels)
    ):
        # Every coarse channel is left out, so energy detection never runs. The pipeline
        # stops before it builds a bandpass response for such a cadence; so does the probe
        # (with the PFB method the response is a large transform).
        bandpass_flatten, bandpass_method = _unused_bandpass, "none"
    else:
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
        skipped_intervals=skipped_intervals,
        band=band,
    )
    if settings.proposal == "tile_grid":
        _run_grid(args, context)
        return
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
            raise_if_shutdown_requested(exc)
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
                    receiver_band=band,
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
                frequency = result.requested_frequency_mhz
                output = Path(args.plot_dir) / f"probe_{index:02d}_{frequency:.6f}_MHz.png"
                result.plot_path = _write_plot(
                    axis,
                    output,
                    frequency,
                    result.absolute_bin,
                    result.stamp_start_bin,
                    result.stamp_end_bin,
                    result.normalized_stamp,
                )
    csv_written = bool(args.csv) and _write_csv(
        args.csv, [_csv_row(result, context) for result in results]
    )

    _print_cadence(h5_paths, axis)
    fraction = config.inference.overlap_fraction
    if fraction is None:
        fraction_text = "none"
    else:
        try:
            fraction_text = format(fraction, "g")
        except (TypeError, ValueError, OverflowError):
            # Unused with the overlap search off, and then whatever the saved file holds:
            # printing it must not fail a run whose results are already written.
            fraction_text = repr(fraction)
    print(
        f"Preprocessing: bandpass={bandpass_method}, stamp_width="
        f"{config.inference.stamp_width}, downsample_factor={config.data.downsample_factor}, "
        f"ED window/step={config.inference.detection_window_size}/"
        f"{config.inference.detection_step_size}, stat_threshold="
        f"{config.inference.stat_threshold:g}, overlap_search="
        f"{config.inference.overlap_search} (fraction {fraction_text})"
    )
    print(
        "ED column semantics: 'max k^2' is the in-stamp maximum (what the waterfall shows); "
        "'ED proposes' scans every hit position whose production stamp — center or ±overlap "
        "offset, in bounds — would cover the location, so a NO is sound (given the same "
        "bandpass method as the run); a YES is an upper bound w.r.t. dedup absorption alone, "
        "which is not replayed"
    )
    _print_scoring(config)
    _print_table(results, config)
    if csv_written:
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
        _run(args, parser=parser)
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
