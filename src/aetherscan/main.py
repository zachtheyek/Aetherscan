# NOTE: remove time filters and strictly query db using tag. would need to ensure save-tag is unique at the start of each run
# NOTE: is there a way to parallelize the CPU-GPU processing (e.g. while GPU is working on training/inference, CPU starts working on data_generation/preprocessing)
"""
Entry point for Aetherscan Pipeline
"""

from __future__ import annotations

import contextlib
import gc
import importlib.util
import json
import logging
import os
import re
import socket
import sys
import threading
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, Future, wait
from pathlib import Path

import numpy as np
import tensorflow as tf
from dotenv import find_dotenv, load_dotenv

from aetherscan import location_probe, tile_grid
from aetherscan.benchmark import record_stage, stage_timer
from aetherscan.candidate_figures import write_candidate_snippet_sidecar, write_candidate_snippets
from aetherscan.candidate_triage import partition_candidates_by_frequency, report_exclusion_ranges
from aetherscan.cli import (
    apply_args_to_config,
    apply_saved_config,
    resolve_save_tag,
    restore_run_options,
    setup_argument_parser,
    validate_args,
)
from aetherscan.config import Config, get_config, init_config
from aetherscan.dashboard_launcher import launch_dashboard
from aetherscan.db import get_db, get_machine_name, init_db
from aetherscan.db.db import DatabaseCommitOutcomeUnknownError, DatabaseWriteError
from aetherscan.display_tag import display_tag
from aetherscan.hf_hub import resolve_inference_artifacts
from aetherscan.inference import (
    InferencePassError,
    InferencePipeline,
    NonRetryableInferenceError,
    PermanentCadenceInferenceError,
    ReferenceCloudReservoir,
    reference_cloud_path,
    summarize_confidences,
    validate_stamp_frequency_count,
)
from aetherscan.inference_viz import InferenceVizCollector, render_inference_visualizations
from aetherscan.logger import get_logger, init_logger, log_path_for_tag
from aetherscan.manager import get_manager, init_manager, register_logger
from aetherscan.manager.manager import (
    ShutdownRequested,
    block_shutdown_retry_for_children,
    pipeline_shutdown,
    raise_if_shutdown_requested,
)
from aetherscan.monitor import init_monitor
from aetherscan.preprocessing import (
    CadenceResult,
    DataPreprocessor,
    InvalidInferenceDataError,
    LoadedInferenceData,
    PendingCadence,
    TileDirectoryError,
    _cadence_key_values,
    _chunk_cache_kwargs,
    cascade_receiver_record_error,
    catalog_stamp_starts,
    derive_cadence_provenance,
    observation_file_identities,
    refusal_provenance_matches,
)
from aetherscan.receiver_bands import band_label, summarize_receiver_skips
from aetherscan.run_state import inference_config_fingerprint, run_state_path
from aetherscan.seeding import (
    cadence_content_key,
    legacy_file_content_key,
    legacy_file_coverage_key,
)
from aetherscan.tag_guards import TagHeldError, enforce_tag_guards, hold_tag
from aetherscan.tile_reader import TileBlockReader, TileWorkerLostError
from aetherscan.train import (
    ResumeRefusedError,
    load_training_resume_manifest,
    run_training_pipeline,
)

logger = logging.getLogger(__name__)


# NOTE: verify that our current GPU config gracefully handles cases where the node has a single GPU (vs multiple)
# TODO: run performance benchmarks using different num_gpus on a single node (and in future, multi-node as well)
# TODO: add a way to specify (either number or name) the specific GPUs on a system we wish to use (currently defaults to all available). extend to cli.py too
# TEST: make sure this works, especially with _build_optimizer() in train.py (do they conflict? is one unnecessary vs the other?)
def _warmup_collective(strategy):
    """Trigger a tiny cross-device reduction to surface NCCL failures at setup time.

    MirroredStrategy construction with NcclAllReduce never fails on its own — NCCL
    errors only surface on the first actual collective. Doing a 1-element reduce
    here lets us catch (and fall back from) NCCL failures before training starts,
    rather than mid-epoch.
    """

    @tf.function
    def _per_replica():
        return tf.constant(1.0)

    per_replica_value = strategy.run(_per_replica)
    _ = strategy.reduce(tf.distribute.ReduceOp.SUM, per_replica_value, axis=None)


def setup_gpu_strategy():
    """Configure GPU memory growth, memory limits, multi-GPU strategy with load balancing & async allocator"""

    config = get_config()
    if config is None:
        raise ValueError("get_config() returned None")

    # Both env vars here are read lazily by TF when the GPU runtime first initializes (that is,
    # on first GPU memory allocation), which happens below on set_memory_growth()
    if config.gpu.use_async_allocator:
        # Prevent memory fragmentation within each GPU.
        os.environ["TF_GPU_ALLOCATOR"] = "cuda_malloc_async"
    else:
        # Explicitly clear so a previous run's env doesn't leak in.
        os.environ.pop("TF_GPU_ALLOCATOR", None)

    # Enable aggressive cleanup of intermediate tensors
    os.environ["TF_ENABLE_GPU_GARBAGE_COLLECTION"] = "true"

    # Dedicated per-GPU kernel-launch threads (see GPUConfig.gpu_thread_mode). Read lazily by
    # TF at GPU-runtime init like the allocator var above.
    valid_thread_modes = {"global", "gpu_private", "gpu_shared"}
    if config.gpu.gpu_thread_mode not in valid_thread_modes:
        raise ValueError(
            f"gpu.gpu_thread_mode must be one of {sorted(valid_thread_modes)}, "
            f"got {config.gpu.gpu_thread_mode!r}"
        )
    if config.gpu.gpu_thread_mode == "global":
        # Explicitly clear so a previous run's env doesn't leak in.
        os.environ.pop("TF_GPU_THREAD_MODE", None)
        os.environ.pop("TF_GPU_THREAD_COUNT", None)
    else:
        os.environ["TF_GPU_THREAD_MODE"] = config.gpu.gpu_thread_mode
        os.environ["TF_GPU_THREAD_COUNT"] = str(config.gpu.gpu_thread_count)

    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        logger.warning("No GPUs detected")
        return None

    # Apply config.gpu.num_replicas. None means "use every visible GPU" (default);
    # a positive int wired through set_visible_devices restricts TF to the first N
    # GPUs and leaves the rest untouched for other workloads
    #
    # Note that config.gpu.num_replicas is guaranteed to be None or in [1, total_gpus].
    # Any other values are caught at validate_args time before reaching this point. The
    # remaining edge-case where 0-GPUs are reported by TF is handled by train_command()
    # and inference_command() individually (here we simply return None)
    total_gpus = len(gpus)
    requested = config.gpu.num_replicas
    if requested is not None and requested < total_gpus:
        gpus = gpus[:requested]
        # set_visible_devices must run before any GPU memory-growth or logical-device
        # call, since those initialize the GPU runtime and freeze the visible set.
        tf.config.set_visible_devices(gpus, "GPU")
        logger.info(
            f"Restricting TF to {requested} of {total_gpus} GPUs "
            f"(per config.gpu.num_replicas={requested}); GPUs "
            f"{list(range(requested, total_gpus))} are left untouched."
        )

    try:
        for gpu in gpus:
            # set_memory_growth stayed under tf.config.experimental in TF 2.17.
            tf.config.experimental.set_memory_growth(gpu, True)
            # When per_gpu_memory_limit_mb is None we skip this call entirely and
            # rely on memory-growth only (recommended default on ~96 GB Blackwell cards).
            if config.gpu.per_gpu_memory_limit_mb is not None:
                # set_logical_device_configuration is the stable replacement for the
                # deprecated experimental.set_virtual_device_configuration.
                tf.config.set_logical_device_configuration(
                    gpu,
                    [
                        tf.config.LogicalDeviceConfiguration(
                            memory_limit=config.gpu.per_gpu_memory_limit_mb
                        )
                    ],
                )

        num_packs = config.gpu.nccl_num_packs

        # Set distributed strategy to prevent uneven VRAM usage
        # Try NCCL first; fall back to HierarchicalCopyAllReduce only if the
        # warmup all-reduce actually fails. NCCL 2.25.1 is the first NCCL with
        # official sm_120 (Blackwell) support, so this path is especially load-bearing
        # on the Blackwell cluster.
        try:
            strategy = tf.distribute.MirroredStrategy(
                cross_device_ops=tf.distribute.NcclAllReduce(num_packs=num_packs)
            )
            _warmup_collective(strategy)
            logger.info("Using NcclAllReduce for optimal NVIDIA GPU performance")
        except Exception as e:
            logger.warning(
                f"NCCL warmup all-reduce failed ({e}), falling back to HierarchicalCopyAllReduce"
            )
            strategy = tf.distribute.MirroredStrategy(
                cross_device_ops=tf.distribute.HierarchicalCopyAllReduce(num_packs=num_packs)
            )
            _warmup_collective(strategy)

        logger.info(f"Distributed strategy: {strategy.num_replicas_in_sync} GPUs")
        return strategy

    except Exception as e:
        # This exception catch is broad on purpose:
        # catches RuntimeError from device-config calls plus
        # non-RuntimeError failures (ValueError, tf.errors.*) from the fallback
        # warmup, so any GPU setup failure resolves to the graceful return-None
        # path the callers expect rather than escaping this function.
        logger.error(f"GPU configuration error: {e}")
        return None


def _report_final_training_status(pipeline) -> None:
    """
    Emit the terminal training status and exit nonzero if training is unfinished.

    A run with all required stages done and no pending failures exits 0. An incomplete
    required stage, a pending failure, or a missing pipeline exits 1. A completed run that
    used an already-trained RF exits 0 with a warning annotation (issue #142).
    """
    if pipeline is None:
        # Defensive: the retry loop always sets pipeline or sys.exit(1)s first, and
        # --max-retries >= 1 is validated, so this is unreachable in practice — but never
        # report success without a completed pipeline.
        logger.error("Training produced no pipeline — treating as failure")
        sys.exit(1)

    config = get_config()
    if config is None:
        raise ValueError("get_config() returned None")

    # Plot stages are non-critical (a broken plot mustn't cost a retry cycle including data
    # regeneration), but their failures are recorded in the run manifest — surface them
    # loudly and exit nonzero so lost artifacts can't go unnoticed.
    state = pipeline.run_state
    if state.is_unfinished(upload_enabled=config.hf.upload_after_training):
        failed_stages = state.stages_failed
        logger.error("=" * 60)
        if failed_stages:
            logger.error(
                f"Training finished, but non-critical stage(s) permanently failed: "
                f"{', '.join(failed_stages)}"
            )
        else:
            # Defensive: a normal stage-machine return cannot reach this state. Critical
            # stages raise and non-critical failures are recorded. Keep the exit status
            # and the tag guard based on the same predicate.
            logger.error("Training stopped while required stages are incomplete")
        logger.error(
            f"Re-run the same command with --load-tag {state.tag} to resume. "
            "The pipeline skips stages marked done in the run manifest."
        )
        logger.error("=" * 60)
        sys.exit(1)

    # Qualified success (issue #142): a run whose RF stage was skipped because an
    # already-trained Random Forest was pre-loaded (e.g. resumed from the wrong tag) must not
    # report unqualified success — the saved RF was never trained on this run's encoder.
    # Ordering is intentional: the unfinished branch above exits(1) first, so a run that
    # both had a permanent stage failure AND skipped RF reports the failure (the stronger
    # signal), never this qualified-success annotation.
    skipped_rf_tag = getattr(pipeline, "rf_training_skipped_from_tag", None)
    if skipped_rf_tag:
        logger.warning("=" * 60)
        logger.warning(
            f"Training completed, but Random Forest training was SKIPPED — the saved RF was "
            f"loaded from tag '{skipped_rf_tag}', not trained during this run"
        )
        logger.warning("=" * 60)
        return

    logger.info("=" * 60)
    logger.info("Training completed successfully!")
    logger.info("=" * 60)


def _post_benchmark_report(tag: str) -> None:
    """
    Render the end-of-run benchmark report (utils/benchmark_report.py) and post it to Slack.

    Runs at the tail of train_command/inference_command rather than after monitor shutdown:
    the monitor never writes pipeline_stages rows (stage spans land via the async DB write
    queue), and by the time main()'s finally block stops the monitor the Slack handler is
    being torn down too. An explicit db.flush() is what guarantees every span row is on disk
    before the report reads them. Fully guarded: any failure (including the report tool's
    SystemExit) logs an error and never fails the run.
    """
    try:
        config = get_config()
        if config is None:
            raise ValueError("get_config() returned None")
        if not config.monitor.benchmark_report_enabled:
            logger.info("Benchmark report disabled (--no-benchmark-report)")
            return

        db = get_db()
        if db is None:
            raise ValueError("get_db() returned None")
        # Stage spans reach the DB through the async write queue — drain it so the report
        # sees every row of this run
        db.flush(timeout=config.db.flush_timeout)

        # utils/benchmark_report.py is deliberately import-free of aetherscan (stdlib
        # sqlite3 + numpy + matplotlib) so it stays cluster-portable — load it by file path
        # instead of importing, same pattern as tests/unit/test_benchmark.py. The
        # sys.modules registration must precede exec_module: the module's @dataclass
        # resolves its own module by name at class-creation time (PEP 563 string
        # annotations).
        report_path = Path(__file__).resolve().parents[2] / "utils" / "benchmark_report.py"
        if not report_path.exists():
            # e.g. a pip-installed package without the repo checkout alongside
            logger.warning(f"Benchmark report skipped: {report_path} does not exist")
            return
        spec = importlib.util.spec_from_file_location("benchmark_report", report_path)
        benchmark_report = importlib.util.module_from_spec(spec)
        sys.modules["benchmark_report"] = benchmark_report
        spec.loader.exec_module(benchmark_report)

        rows = benchmark_report.load_rows(db.db_path, tag)
        if not rows:
            logger.warning(f"Benchmark report skipped: no pipeline_stages rows for tag {tag!r}")
            return
        root = benchmark_report.build_stage_tree(rows)
        # tag stays the plain DB tag for load_rows / build_suggestions; the display tag scopes the
        # PNG filename, on-figure title, and Slack message to this host. The import-free report tool
        # uses its tag arg only for the suptitle, so passing the display tag there is safe.
        display_tag_value = display_tag(tag, get_machine_name())
        png_path = os.path.join(
            config.output_path, "plots", f"benchmark_report_{display_tag_value}.png"
        )
        benchmark_report.render_report_png(root, rows, display_tag_value, png_path)
        logger.info(f"Benchmark report saved to {png_path}")

        # Bottleneck suggestions ride along as the upload's comment, landing in the run
        # thread right next to the figure
        suggestions = benchmark_report.build_suggestions(root, db.db_path, tag)
        message = "\n".join(f"- {s}" for s in suggestions) if suggestions else None

        logger_instance = get_logger()
        if logger_instance is None:
            raise ValueError("get_logger() returned None")
        if not logger_instance.upload_image_to_slack(
            png_path, title=f"Benchmark Report - {display_tag_value}", message=message
        ):
            logger.warning("Benchmark report rendered but Slack upload was skipped or failed")

    except (Exception, SystemExit) as e:
        # SystemExit included: load_rows raises it on a pre-benchmarking-schema DB.
        # Observability must never fail an otherwise-finished run.
        # TODO: if utils/benchmark_report.py's load_rows ever stops raising SystemExit for
        # a pre-benchmarking-schema DB, narrow this back to `except Exception`.
        logger.error(f"Benchmark report generation failed: {e}")


def _post_perband_report(tag: str) -> None:
    """
    Render the per-band inference-performance plot (utils/perband_report.py) and post it to
    Slack, at the tail of an inference run alongside _post_benchmark_report.

    Groups per-cadence energy-detection preprocessing wall-clock by band (L/S/C/X) and by
    frequency, joining the pipeline_stages umbrella spans to the run's inference catalog CSV(s)
    via the plan-index reconstruction. Gated by the same monitor.benchmark_report_enabled flag,
    and fully guarded: any failure logs an error and never fails the run. Skips quietly when the
    run has no inference catalog (the legacy --test-files path), when the join assumption doesn't
    hold, or when the report tool file isn't alongside the package (mirrors _post_benchmark_report).
    """
    try:
        config = get_config()
        if config is None:
            raise ValueError("get_config() returned None")
        if not config.monitor.benchmark_report_enabled:
            return  # _post_benchmark_report already logged the disabled notice

        # The per-band join needs the run's inference catalog CSV(s). The legacy --test-files
        # path has no catalog (it loads a pre-built .npy), so there is nothing to group by band.
        # NOTE: Keep this input precedence in sync with collect_validation_errors in cli.py.
        if config.data.inference_files is None:
            logger.info(
                "Per-band inference plot skipped: no inference catalog CSV (--test-files run)"
            )
            return
        catalog_paths = [config.get_inference_file_path(f) for f in config.data.inference_files]

        db = get_db()
        if db is None:
            raise ValueError("get_db() returned None")
        db.flush(timeout=config.db.flush_timeout)

        # Load the tool by file path, preserving its no-aetherscan-imports contract (same
        # pattern as _post_benchmark_report / tests/unit/test_benchmark.py).
        report_path = Path(__file__).resolve().parents[2] / "utils" / "perband_report.py"
        if not report_path.exists():
            logger.warning(f"Per-band inference plot skipped: {report_path} does not exist")
            return
        spec = importlib.util.spec_from_file_location("perband_report", report_path)
        perband_report = importlib.util.module_from_spec(spec)
        sys.modules["perband_report"] = perband_report
        spec.loader.exec_module(perband_report)

        hostname = socket.gethostname()
        # tag stays the plain DB tag (it keys the pipeline_stages query inside
        # render_perband_report); the display tag scopes the PNG filename, on-figure title, and
        # Slack message to this host so cross-host artifacts don't collide (matches the other plots).
        display_tag_value = display_tag(tag, get_machine_name())
        png_path = os.path.join(
            config.output_path, "plots", f"perband_inference_perf_{display_tag_value}.png"
        )
        result = perband_report.render_perband_report(
            db.db_path, tag, catalog_paths, png_path, hostname, display_tag=display_tag_value
        )
        if result is None:
            return  # render_perband_report already logged why it skipped
        logger.info(f"Per-band inference plot saved to {png_path}")

        logger_instance = get_logger()
        if logger_instance is None:
            raise ValueError("get_logger() returned None")
        if not logger_instance.upload_image_to_slack(
            png_path, title=f"Inference performance by band - ({display_tag_value})"
        ):
            logger.warning(
                "Per-band inference plot rendered but Slack upload was skipped or failed"
            )

    except Exception as e:
        # Observability must never fail an otherwise-finished run (matches _post_benchmark_report)
        logger.error(f"Per-band inference plot generation failed: {e}")


def train_command():
    """Execute training pipeline with distributed strategy & fault tolerance"""
    logger.info("=" * 60)
    logger.info("Starting Aetherscan Training Pipeline")
    logger.info("=" * 60)

    config = get_config()
    if config is None:
        raise ValueError("get_config() returned None")

    # NOTE: come back to this later (print more descriptive info)
    logger.info("Configuration:")
    logger.info(f"  Data path: {config.data_path}")
    logger.info(f"  Model path: {config.model_path}")
    logger.info(f"  Output path: {config.output_path}")
    logger.info(f"  Number of rounds: {config.training.num_training_rounds}")
    logger.info(f"  Epochs per round: {config.training.epochs_per_round}")

    background_data = None
    if config.training.generator not in ("legacy", "v2"):
        logger.error(
            f"Unknown training generator {config.training.generator!r}. Choose legacy or v2"
        )
        sys.exit(1)
    if config.training.generator == "v2":
        from aetherscan.data_generation_v2 import GenerationV2  # noqa: PLC0415

        try:
            with stage_timer("train.load_backgrounds"):
                background_data = GenerationV2.from_config(config)
        except (ValueError, OSError) as exc:
            raise_if_shutdown_requested(exc)
            logger.error(f"Failed to load v2 train backgrounds: {exc}")
            sys.exit(1)

    # Setup GPU strategy
    try:
        strategy = setup_gpu_strategy()
    except Exception as e:
        logger.error(f"Failed to setup GPU strategy: {e}")
        sys.exit(1)

    # NOTE: come back to this later (should we provide a CPU-only mode?)
    if strategy is None:
        logger.error("No GPU strategy available. Training requires GPU.")
        sys.exit(1)

    # Initialize preprocessor & load training backgrounds
    # Note, we load this in train_command() to avoid reloading backgrounds on training pipeline retries
    # This gives us faster startup times at the expense of holding onto more memory during training
    # Should be fine since backgrounds only take up low ~10^1 Gb in RAM (benchmarked: Dec '25)
    # However, if we decide to trade off reduced memory pressure for slower startup times in future,
    # then we should consider moving this into TrainingPipeline proper
    try:
        if background_data is None:
            preprocessor = DataPreprocessor()
            with stage_timer("train.load_backgrounds"):
                background_data = preprocessor.load_train_data().astype(np.float32)
        # NOTE: do we need to close preprocessing pools and/or shared memory?
    except Exception as e:
        logger.error(f"Failed to load train backgrounds: {e}")
        sys.exit(1)

    # Train models with fault tolerance
    logger.info("Starting training pipeline...")

    max_retries = config.training.max_retries
    retry_delay = config.training.retry_delay
    pipeline = None

    for attempt in range(max_retries):
        try:
            raise_if_shutdown_requested()
            logger.info(f"Training attempt: {attempt + 1}/{max_retries}")

            # Reinitialize the training pipeline on each attempt so no corrupted state is
            # persisted. The persisted run manifest (run_state_{save_tag}.json) tells the new
            # pipeline which rounds/stages already completed, so the attempt resumes exactly
            # where the previous one died. The save_tag is fixed for the life of the process, so
            # these in-process retries resume automatically; a full process relaunch mints a fresh
            # datetime tag and only resumes when re-invoked with --load-tag {full-tag}.
            pipeline = run_training_pipeline(background_data=background_data, strategy=strategy)

            break  # If we get here, training succeeded

        except KeyboardInterrupt:
            # A direct KeyboardInterrupt also bypasses the retry loop.
            logger.info("Training interrupted by user")
            raise

        except DatabaseWriteError as e:
            logger.error(f"Training stopped after a database failure: {e}")
            sys.exit(1)

        except ResumeRefusedError as e:
            logger.error(str(e))
            sys.exit(1)

        except Exception as e:
            raise_if_shutdown_requested(e)
            logger.error(f"Training attempt {attempt + 1} failed with error: {e}")

            if attempt < max_retries - 1:
                logger.info(
                    f"Attempting to recover from failure: attempt {attempt + 2}/{max_retries}"
                )
                logger.info(f"Waiting {retry_delay} seconds before retry...")

                # Collect garbage
                gc.collect()
                raise_if_shutdown_requested(e)
                time.sleep(retry_delay)

            else:
                # Max retries exceeded
                logger.error(f"Training attempts exceeded maximum retries ({max_retries})")
                logger.error(f"Final error: {e}")
                sys.exit(1)

    # Post the end-of-run benchmark report before the terminal status report: the latter
    # sys.exit(1)s when any non-critical stage permanently failed, and the timing data is
    # exactly as valuable on those runs
    _post_benchmark_report(config.checkpoint.save_tag)

    # Note, the training configuration JSON is saved by the pipeline's final_save stage
    # (so it's covered by the retry machinery), not here
    _report_final_training_status(pipeline)


# Observed per-band worst-case in-flight cadence footprints (GB) for the RAM preflight
# (#408): the largest single-cadence loaded stamp array measured on the 350-cadence /datag
# subset benchmark, per band (max stamps/cadence x 196,608 B/snippet: C 329,749 stamps at
# 8438 MHz -> ~65 GB; L 73,004 -> ~15; S 56,880 -> ~12; X 37,139 -> ~8). These are observed
# tails, not bounds — a catalog can exceed them — so the preflight is a WARNING, never a
# clamp (#408: a silent step-down would make cross-host wall-clock comparisons quietly
# incomparable). Bands the table doesn't know assume the C-band worst case.
_BAND_WORST_CASE_INFLIGHT_GB = {"L": 15.0, "S": 12.0, "C": 65.0, "X": 8.0}
_UNKNOWN_BAND_WORST_CASE_GB = 65.0
# Fraction of total host RAM the worst case may occupy before the preflight warns: the
# remainder covers TF/models/pool overhead and page-cache headroom (the README's OOM note).
_RAM_PREFLIGHT_BUDGET_FRACTION = 0.9


def _prefetch_ram_preflight(
    pending: list[PendingCadence], group_by_cols: list[str], depth: int, total_ram_gb: float
) -> str | None:
    """
    Catalog-derived RAM preflight for the prefetch pipeline (#408): estimate the worst-case
    resident footprint as (depth + 1) in-flight cadences (the prefetch slots plus the one
    being inferred) of the largest per-band footprint among the bands ACTUALLY present in
    the pending catalog, and return a warning string when it exceeds the host budget
    (None otherwise — the caller logs, nothing is ever clamped). Keying on the catalog's
    band mix rather than the static C-band worst case keeps the warning quiet on e.g. an
    X-band-only catalog, whose observed tail is ~8x smaller. Bands are read from the
    cadence group keys via the configured band group-by column (matched
    case-insensitively, like derive_cadence_provenance — the column names are
    user-supplied CSV headers); catalogs grouped without one assume the conservative
    unknown-band worst case. total_ram_gb is decimal GB (psutil bytes / 1e9); note the
    resource monitor's startup line reports GiB labelled "GB", so the two host-RAM
    figures in one log differ by ~7% — the message prints both to head off confusion.
    """
    if not pending or depth < 1 or total_ram_gb <= 0:
        return None
    band_index = next(
        (i for i, col in enumerate(group_by_cols) if col.strip().lower() == "band"), None
    )

    worst_gb = 0.0
    driving_band = "?"
    bands: set[str] = set()
    for unit in pending:
        key = unit.group.key
        if band_index is not None and band_index < len(key):
            band = str(key[band_index]).strip().upper() or "?"
        else:
            band = "?"
        bands.add(band)
        band_gb = _BAND_WORST_CASE_INFLIGHT_GB.get(band, _UNKNOWN_BAND_WORST_CASE_GB)
        if band_gb > worst_gb:
            worst_gb = band_gb
            driving_band = band

    if driving_band == "?":
        # No band column in the cadence grouping (or blank cells): "driven by band ? of ?"
        # would read as a formatting bug — name the conservative assumption instead
        band_label = "the conservative unknown-band worst case (no band in the grouping)"
    else:
        band_label = f"band {driving_band} of {', '.join(sorted(bands))}"

    budget_gb = total_ram_gb * _RAM_PREFLIGHT_BUDGET_FRACTION
    worst_total_gb = (depth + 1) * worst_gb
    if worst_total_gb <= budget_gb:
        return None

    # The largest depth whose worst case fits the budget ((d + 1) in-flight cadences).
    # Tested UNCLAMPED (second-pass review): flooring first would lift a "nothing fits"
    # candidate of 0 to 1, and 1 < depth for every depth >= 2 — the message would then
    # recommend a depth its own arithmetic rejects (e.g. a 100 GB host at depth 4:
    # budget 90, 90 // 65 = 1, raw candidate 0, but 2 x 65 = 130 GB still over budget).
    suggested_depth = int(budget_gb // worst_gb) - 1
    if 1 <= suggested_depth < depth:
        advice = f"but if this host has OOM'd before, consider --prefetch-depth {suggested_depth}."
    else:
        # No depth >= 1 fits the budget: say so honestly instead of suggesting one
        advice = (
            f"and no --prefetch-depth fits this host's budget for {band_label} — "
            f"a smaller catalog slice or a larger-RAM host is the real fix."
        )
    return (
        f"RAM preflight: --prefetch-depth {depth} budgets {depth + 1} in-flight "
        f"cadence(s) x ~{worst_gb:.0f} GB (worst case, driven by {band_label}) "
        f"≈ {worst_total_gb:.0f} GB, above "
        f"{_RAM_PREFLIGHT_BUDGET_FRACTION:.0%} of this host's {total_ram_gb:.0f} GB "
        f"({total_ram_gb * 1e9 / 2**30:.1f} GiB — the monitor's 'GB' figure) RAM. "
        f"The estimate is a per-band worst case, not a measurement — the run proceeds "
        f"unclamped — {advice}"
    )


def _prefetch_cadence(
    preprocessor: DataPreprocessor, unit: PendingCadence
) -> tuple[CadenceResult | None, LoadedInferenceData | None, Exception | None]:
    """
    Prefetch-thread task for one cadence: preprocess (energy detection -> stamp .npy), then
    load + log-norm the stamps (#298 I5-overlap — the load_lognorm span used to run on the
    GPU main thread between cadences; here it hides under the prefetch pipeline).

    Returns (cadence_result, cadence_data, permanent_load_error). A cadence without stamps
    returns no result. Tile grids return a plan without loaded data. The inference thread
    records permanent load failures and retries transient prefetch failures, which return
    neither data nor a permanent error.
    """
    cadence_result = preprocessor.process_pending_cadence(unit)
    if cadence_result is None:
        return None, None, None
    config = get_config()
    if config is None:
        raise ValueError("get_config() returned None")
    if config.inference.proposal == "tile_grid":
        return cadence_result, None, None
    try:
        # The loader already returns float32. Keep its array (like astype(copy=False))
        # to avoid copying gigabytes of stamps in the prefetch thread.
        # parallel=False: this loads exactly one already-downsampled cadence .npy whose
        # per-cadence work is one vectorized log-norm pass, while the persistent
        # energy-detection pool is busy at full n_processes width — forking a second
        # chunk pool here would double-subscribe the CPU.
        with stage_timer("load_lognorm"):
            cadence_data = preprocessor.load_inference_data(cadence_result.npy_path, parallel=False)
    except DatabaseWriteError:
        raise
    # Defensive: keep the classification if a permanent cadence check moves into the loader.
    except (InvalidInferenceDataError, PermanentCadenceInferenceError) as e:
        return cadence_result, None, e.with_traceback(None)
    except Exception as e:
        raise_if_shutdown_requested(e)
        logger.error(
            f"Cadence {cadence_result.key}: prefetch-side load failed ({e}); "
            f"the inference thread will retry the load"
        )
        cadence_data = None
    return cadence_result, cadence_data, None


def _submit_cadence_prefetch(preprocessor: DataPreprocessor, unit: PendingCadence) -> Future:
    future = Future()

    def run():
        try:
            result = _prefetch_cadence(preprocessor, unit)
        except BaseException as e:
            future.set_exception(e)
        else:
            future.set_result(result)

    # Pool.terminate() can strand result waiters. A daemon thread is never joined at
    # interpreter exit when a shutdown unwinds the main thread.
    threading.Thread(target=run, name="preproc_prefetch", daemon=True).start()
    return future


def _resolve_prune_stamps(config) -> bool:
    """Resolve the stamp-cache pruning mode (#302, default flipped by #399): an explicit
    inference.prune_stamps wins; the None default means OFF — stamps are kept so the
    fingerprint-scoped cache makes re-scores (new weights / threshold sweeps under the
    same ED config) skip preprocessing out of the box. Catalog-scale runs must opt in
    with --prune-stamps or the stamp volume exceeds scratch (~30-90 TB unpruned)."""
    if config.inference.prune_stamps is not None:
        return bool(config.inference.prune_stamps)
    return False


def _prune_cadence_stamps(
    cadence_result: CadenceResult, results: dict, collector: InferenceVizCollector | None
) -> None:
    """Delete one scored cadence's stamp .npy (#302), keeping everything the rest of the
    run needs: the metadata .json (provenance + viz + resume guard), a ~196 KB
    .candidates.npz snippet sidecar per candidate (the candidate figures' read path), and
    the collector's bounded top-K pixel pool (the stamp gallery's). Runs strictly AFTER
    the cadence's 'inferred' manifest row and viz collection — resume rides the DB row
    and never touches the .npy. Best-effort: a pruning failure keeps the stamps and the
    run continues (disk pressure is a slow failure; a science pass must not die for it)."""
    npy_path = cadence_result.npy_path
    try:
        candidate_idx = results["snippet_indices"][np.asarray(results["predictions"]) == 1]
        if len(candidate_idx):
            write_candidate_snippet_sidecar(npy_path, candidate_idx)
        if collector is not None:
            collector.pool_gallery_pixels(cadence_result.metadata_path, npy_path)
        size_gb = 0.0
        with contextlib.suppress(OSError):
            size_gb = os.path.getsize(npy_path) / 1e9
        os.remove(npy_path)
        logger.info(
            f"Pruned stamp cache for cadence {cadence_result.key}: removed {npy_path} "
            f"({size_gb:.2f} GB; metadata kept, {len(candidate_idx)} candidate snippet(s) "
            f"sidecarred)"
        )
    except Exception as e:
        raise_if_shutdown_requested(e)
        logger.error(
            f"Stamp pruning failed for cadence {cadence_result.key} ({e}); stamps kept; "
            f"run continues"
        )


def _inference_failure_reason(error: Exception) -> str:
    detail = str(error).strip()
    name = type(error).__name__
    return f"{name}: {detail}" if detail else name


def _check_all_rows_rejected(cadence_data: LoadedInferenceData) -> None:
    if cadence_data.n_rejected and len(cadence_data.data) == 0:
        raise PermanentCadenceInferenceError(
            f"all {cadence_data.n_rejected} rows rejected by the load-time validity filter"
        )


def _load_cadence_provenance(
    cadence_result: CadenceResult,
    n_file_rows: int,
    config: Config,
    *,
    grid: bool = False,
) -> tuple[list[int] | np.ndarray, dict, list[list[int]], dict | None]:
    """Read a cadence's sidecar: stamp starts, provenance, planned file identities, and the
    receiver-region record of a cadence prepared with receiver-region skipping."""
    if grid and cadence_result.tile_geometry is None:
        raise ValueError("tile cadence is missing its planned geometry")
    identities: list[list[int]] = []
    # Per-cadence provenance from the group key + metadata JSON
    receiver_regions = None
    try:
        with open(cadence_result.metadata_path) as f:
            metadata = json.load(f)
        if not isinstance(metadata, dict):
            raise ValueError("expected a JSON object")
        stamp_starts = catalog_stamp_starts(metadata, n_file_rows)
        if grid:
            if any(type(start) is not int for start in stamp_starts):
                raise ValueError("stamp_starts must contain only integers")
            if type(metadata["n_tiles"]) is not int or metadata["n_tiles"] != len(stamp_starts):
                raise ValueError("n_tiles does not match the number of stamp_starts")
            stamp_starts = np.asarray(stamp_starts)
            if (
                not np.issubdtype(stamp_starts.dtype, np.integer)
                or stamp_starts.shape != (n_file_rows,)
                or np.any(stamp_starts < 0)
            ):
                raise ValueError("stamp_starts must be nonnegative fine-channel indices")
            # NOTE: the comparison with the exact grid below implies this check's conditions
            # on the starts, but not the one on the stamp width. It also gives the specific
            # message first, and it runs before geometry.nchans has been validated.
            tile_grid.check_tile_starts(stamp_starts, config)
            geometry = metadata["geometry"]
            nchans, fch1, foff = cadence_result.tile_geometry
            if type(geometry["nchans"]) is not int:
                raise ValueError("geometry.nchans must be an integer")
            if geometry["nchans"] != nchans or geometry["fch1"] != fch1 or geometry["foff"] != foff:
                raise ValueError("geometry does not match the planned cadence")
            if int(stamp_starts[-1]) + config.inference.stamp_width > nchans:
                raise ValueError("last tile extends beyond the band")
            if metadata["proposal"] != "tile_grid":
                raise ValueError("proposal must be tile_grid")
            if metadata["h5_paths"] != cadence_result.h5_paths:
                raise ValueError("h5_paths do not match the planned observations")
            identities = metadata["h5_file_identities"]
            if (
                not isinstance(identities, list)
                or len(identities) != len(cadence_result.h5_paths)
                or any(
                    not isinstance(identity, list)
                    or len(identity) != 3
                    or any(type(value) is not int for value in identity)
                    for identity in identities
                )
            ):
                raise ValueError("h5_file_identities must contain three integers per observation")
            if metadata["inference_config_fingerprint"] != inference_config_fingerprint(
                config.to_dict()
            ):
                raise ValueError("inference_config_fingerprint does not match this run")
            width = config.inference.stamp_width
            stride = tile_grid.tile_stride(config)
            if metadata["stamp_width"] != width or metadata["tile_stride"] != stride:
                raise ValueError("stamp_width or tile_stride does not match the configured grid")
            n_grid_tiles = (nchans - width) // stride + 1
            if config.inference.skip_receiver_regions:
                receiver_regions = metadata.get("receiver_regions")
                if not isinstance(receiver_regions, dict):
                    raise ValueError("receiver_regions must be an object")
                recorded_grid_tiles = receiver_regions.get("n_grid_tiles")
                if type(recorded_grid_tiles) is not int or recorded_grid_tiles != n_grid_tiles:
                    raise ValueError("receiver_regions.n_grid_tiles does not match the full grid")
            elif "receiver_regions" in metadata:
                raise ValueError("receiver_regions requires receiver-region skipping")
            elif n_grid_tiles != n_file_rows:
                raise ValueError("stamp_starts do not match the configured grid")
            full_starts = tile_grid.tile_starts(nchans, width, stride)
            expected_starts = full_starts
            if receiver_regions is not None:
                band = band_label(
                    _cadence_key_values(
                        cadence_result.key, config.inference.cadence_group_by_cols
                    ).get("band")
                )
                expected_starts = tile_grid.searchable_starts(full_starts, fch1, foff, width, band)
                expected_regions = tile_grid.receiver_region_record(
                    band, len(full_starts), len(full_starts) - len(expected_starts)
                )
                if (
                    type(receiver_regions.get("known_band")) is not bool
                    or type(receiver_regions.get("n_skipped_tiles")) is not int
                    or receiver_regions != expected_regions
                ):
                    raise ValueError("receiver_regions does not match the configured grid")
            if len(full_starts) != n_grid_tiles or not np.array_equal(
                stamp_starts, expected_starts
            ):
                raise ValueError("stamp_starts do not match the configured grid")
            frequencies = metadata["stamp_frequencies_mhz"]
            # NOTE: exact equality with the expression DataPreprocessor._plan_tile_cadence
            # writes: the two must keep the same order of operations.
            if (
                not isinstance(frequencies, list)
                or len(frequencies) != n_file_rows
                or any(
                    frequency != fch1 + foff * (int(start) + width // 2)
                    for frequency, start in zip(frequencies, stamp_starts, strict=True)
                )
            ):
                raise ValueError("stamp_frequencies_mhz do not match the configured grid")
            stamp_starts = stamp_starts.astype(np.int64, copy=False)
        elif config.inference.skip_receiver_regions:
            band = band_label(
                _cadence_key_values(cadence_result.key, config.inference.cadence_group_by_cols).get(
                    "band"
                )
            )
            receiver_regions = metadata.get("receiver_regions")
            receiver_error = cascade_receiver_record_error(receiver_regions, band)
            if receiver_error is not None:
                raise ValueError(receiver_error)
        elif "receiver_regions" in metadata:
            raise ValueError("receiver_regions requires receiver-region skipping")
    except (OSError, ValueError, KeyError, TypeError) as e:
        if grid:
            raise PermanentCadenceInferenceError(
                f"Cadence {cadence_result.key}: tile sidecar "
                f"{cadence_result.metadata_path} is unusable ({e}). A new run plans this "
                f"cadence again."
            ) from e
        raise PermanentCadenceInferenceError(
            f"Cadence {cadence_result.key}: stamp sidecar "
            f"{cadence_result.metadata_path} is unusable ({e}). A fresh run can re-extract "
            f"the stamps from this cadence's observations."
        ) from e
    provenance = derive_cadence_provenance(
        key=cadence_result.key,
        group_by_cols=config.inference.cadence_group_by_cols,
        metadata=metadata,
    )
    return stamp_starts, provenance, identities, receiver_regions


def _infer_cadence(
    pipeline: InferencePipeline,
    unit: PendingCadence,
    cadence_result: CadenceResult,
    config_fingerprint: str,
    cadence_data: LoadedInferenceData,
) -> dict:
    """
    Run the inference stage for one loaded cadence: derive provenance, encode on the GPUs,
    classify with the RF, and record the result in
    both DB tables. Returns run_inference's results dict augmented with the provenance dict
    and the stage's duration_s. Exceptions propagate to the caller's per-cadence containment.

    The writer retires stale rows and commits the new candidates and the inferred manifest
    together. The caller can count the cadence and prune its stamps after acknowledgement.
    """
    config = get_config()
    if config is None:
        raise ValueError("get_config() returned None")
    db = get_db()
    if db is None:
        raise ValueError("get_db() returned None")

    _check_all_rows_rejected(cadence_data)

    stamp_starts, provenance, _, receiver_regions = _load_cadence_provenance(
        cadence_result, cadence_data.n_file_rows, config
    )

    stage_start = time.time()

    # The encode / rf / db_write sub-stages nest under this span via thread-local naming.
    with stage_timer(f"inference.infer_cadence_{unit.index:03d}"):
        write_buffer: list[tuple[str, tuple]] = []
        results = pipeline.run_inference(
            data=cadence_data.data,
            npy_path=cadence_result.npy_path,
            snippet_indices=cadence_data.snippet_indices,
            n_file_rows=cadence_data.n_file_rows,
            cadence_key=cadence_content_key(cadence_result.h5_paths),
            stamp_starts=stamp_starts,
            write_buffer=write_buffer,
            **provenance,
        )
        n_rejected = cadence_data.n_rejected
        # The load result has no cycles: the del releases its reference to the stamps, and
        # run_inference's finally block already ran this cadence's one gc pass (#298 I7)
        del cadence_data

        duration_s = time.time() - stage_start

        _commit_cadence_inference(
            db,
            config,
            unit,
            cadence_result,
            config_fingerprint,
            results,
            write_buffer,
            duration_s,
            n_rejected,
            receiver_regions=receiver_regions,
        )

    results["provenance"] = provenance
    results["duration_s"] = duration_s
    return results


def _commit_cadence_inference(
    db,
    config,
    unit: PendingCadence,
    cadence_result: CadenceResult,
    config_fingerprint: str,
    results: dict,
    write_buffer: list[tuple[str, tuple]],
    duration_s: float,
    n_rejected: int,
    *,
    receiver_regions: dict | None = None,
    rejected_tile_ranges: list[list[int]] | None = None,
) -> None:
    tag = config.checkpoint.save_tag
    confidence_summary = summarize_confidences(
        results["proba_true"],
        config.inference.classification_threshold,
        config.inference.decision_score,
    )
    confidence_summary["n_load_rejected"] = n_rejected
    if config.inference.proposal == "tile_grid":
        confidence_summary.update(proposal="tile_grid", n_tiles=cadence_result.n_hits)
        if rejected_tile_ranges:
            confidence_summary["rejected_tile_ranges"] = rejected_tile_ranges
        if receiver_regions is not None:
            confidence_summary.update(
                receiver_band=receiver_regions["band"],
                n_grid_tiles=receiver_regions["n_grid_tiles"],
                n_skipped_tiles=receiver_regions["n_skipped_tiles"],
            )
    elif receiver_regions is not None:
        confidence_summary.update(
            receiver_band=receiver_regions["band"],
            n_coarse_channels=receiver_regions["n_coarse_channels"],
            n_skipped_coarse_channels=receiver_regions["n_skipped_coarse_channels"],
        )
    db.write_inference_cadence(
        npy_path=cadence_result.npy_path,
        status="inferred",
        tag=tag,
        csv_path=unit.group.csv_path,
        cadence_key=cadence_result.key,
        cadence_identity=cadence_result.cadence_identity,
        n_stamps=results["n_cadence_snippets"],
        n_candidates=results["n_candidates"],
        confidence_summary=confidence_summary,
        duration_s=duration_s,
        config_fingerprint=config_fingerprint,
        write_buffer=write_buffer,
    )
    try:
        committed = db.commit_inference_cadence(
            write_buffer, tag=tag, npy_path=cadence_result.npy_path
        )
    except DatabaseCommitOutcomeUnknownError as error:
        raise DatabaseCommitOutcomeUnknownError(
            f"Commit outcome is unknown for cadence {cadence_result.key} "
            f"({cadence_result.npy_path})"
        ) from error
    if not committed:
        db.raise_if_failed()
        raise RuntimeError(f"Database write failed for cadence {cadence_result.key}")


def _infer_tile_cadence(
    pipeline: InferencePipeline,
    unit: PendingCadence,
    cadence_result: CadenceResult,
    config_fingerprint: str,
    *,
    reader: TileBlockReader | None = None,
) -> dict:
    """Read and score one cadence's regular grid, retaining pixels only for candidates."""
    config = get_config()
    if config is None:
        raise ValueError("get_config() returned None")
    db = get_db()
    if db is None:
        raise ValueError("get_db() returned None")

    n_tiles = cadence_result.n_hits
    starts, provenance, planned_identities, receiver_regions = _load_cadence_provenance(
        cadence_result, n_tiles, config, grid=True
    )
    npy_path = cadence_result.npy_path
    h5_paths = cadence_result.h5_paths
    cadence_key = cadence_content_key(h5_paths)
    block_tiles = tile_grid.block_tile_count(
        config, pipeline.num_replicas * pipeline.per_replica_inf_batch_size
    )
    if reader is not None and reader.block_tiles != block_tiles:
        # The buffers were sized before the models were loaded, from the strategy's replica
        # count: a pipeline that steps differently would overrun or waste them.
        raise RuntimeError(
            f"Tile buffers hold {reader.block_tiles} tiles a block, but the loaded pipeline "
            f"needs {block_tiles}"
        )
    blocks = tuple(tile_grid.tile_blocks(starts, block_tiles, tile_grid.tile_stride(config)))
    n_blocks = len(blocks)
    write_buffer: list[tuple[str, tuple]] = []
    scored_blocks: list[dict] = []
    candidate_indices: list[np.ndarray] = []
    candidate_stamps: list[np.ndarray] = []
    n_rejected = 0
    rejected_tile_ranges: list[list[int]] = []
    stage_name = f"inference.infer_cadence_{unit.index:03d}"
    stage_totals = dict.fromkeys(
        (
            "read_tiles",
            "normalize_tiles",
            "wait_tiles",
            "encode",
            "rf",
            "reference_cloud_snapshot",
            "db_write",
        ),
        0.0,
    )
    with stage_timer(stage_name) as cadence_stage:
        stage_start = cadence_stage.start_time
        logger.info(
            f"Cadence {cadence_result.key}: scoring {n_tiles} tiles in {n_blocks} "
            f"block(s) of up to {block_tiles} tiles"
        )
        try:
            dtypes = location_probe.resolve_data_dtypes(h5_paths)
            if reader is None:
                source = tile_grid.TileSource(h5_paths, config, dtypes)
            else:
                open_kwargs = {
                    path: _chunk_cache_kwargs(path, config.data.time_bins) for path in h5_paths
                }
                queued = deque()
                to_submit = iter(blocks)

                def submit_next():
                    if (upcoming := next(to_submit, None)) is not None:
                        queued.append(
                            reader.submit(
                                h5_paths,
                                dtypes,
                                open_kwargs,
                                starts[upcoming.start : upcoming.stop],
                            )
                        )

                for _ in range(reader.n_slots):
                    submit_next()

            for block in blocks:
                handle = queued.popleft() if reader is not None else None
                try:
                    if reader is None:
                        start = time.perf_counter()
                        raw = tile_grid.read_tile_block(source, starts[block.start : block.stop])
                        stage_totals["read_tiles"] += time.perf_counter() - start
                        start = time.perf_counter()
                        normalized, valid = tile_grid.normalize_tile_block(raw, config)
                        stage_totals["normalize_tiles"] += time.perf_counter() - start
                    else:
                        raw, normalized, valid, timings = reader.result(handle)
                        for name, seconds in timings.items():
                            stage_totals[name] += seconds
                        if not valid.all():
                            normalized = normalized[valid]
                    valid_positions = np.flatnonzero(valid)
                    n_rejected += len(block) - len(valid_positions)
                    for position in np.flatnonzero(~valid):
                        index = block.start + int(position)
                        if rejected_tile_ranges and index == rejected_tile_ranges[-1][1] + 1:
                            rejected_tile_ranges[-1][1] = index
                        else:
                            rejected_tile_ranges.append([index, index])
                    if len(valid_positions):
                        indices = (valid_positions + block.start).astype(np.int64, copy=False)
                        scored = pipeline.run_inference(
                            data=normalized,
                            npy_path=npy_path,
                            snippet_indices=indices,
                            n_file_rows=n_tiles,
                            cadence_key=cadence_key,
                            stamp_starts=starts,
                            write_buffer=write_buffer,
                            completes_cadence=False,
                            quiet=True,
                            stage_totals=stage_totals,
                            **provenance,
                        )
                        scored_blocks.append(scored)
                        candidates = scored["predictions"] == 1
                        if candidates.any():
                            candidate_indices.append(indices[candidates])
                            candidate_stamps.append(raw[valid_positions[candidates]])
                    del raw, normalized
                finally:
                    if reader is not None:
                        reader.release(handle)
                if reader is not None:
                    submit_next()
            current_identities = observation_file_identities(h5_paths)
            for path, planned, current in zip(
                h5_paths, planned_identities, current_identities, strict=True
            ):
                if planned != current:
                    raise RuntimeError(
                        f"Observation file {path} changed while the cadence was being scored "
                        f"(inode, size, mtime in ns: planned {planned}, now {current})"
                    )
            if scored_blocks:
                pipeline.complete_split_cadence(cadence_key, stage_totals=stage_totals)
        except Exception as e:
            raise_if_shutdown_requested(e)
            pipeline.discard_open_cadence()
            raise
        finally:
            try:
                if reader is not None:
                    reader.drain()
            finally:
                # NOTE: all seven rows are recorded for every tile cadence, including zero
                # durations (reference_cloud_snapshot without Monte-Carlo draws and wait_tiles
                # on the in-process path), so that a tile cadence always has the same rows.
                for name, seconds in stage_totals.items():
                    metadata = {"blocks": n_blocks, "accumulated": True}
                    if reader is not None and name in ("read_tiles", "normalize_tiles"):
                        metadata["worker_time"] = True
                    record_stage(
                        f"{stage_name}.{name}",
                        stage_start,
                        stage_start + seconds,
                        metadata=metadata,
                    )

        if not scored_blocks:
            raise PermanentCadenceInferenceError(
                f"all {n_tiles} tiles were rejected by the validity filter"
            )
        if candidate_indices:
            write_candidate_snippets(
                npy_path, np.concatenate(candidate_indices), np.concatenate(candidate_stamps)
            )
        counts = ("n_cadence_snippets", "n_processed", "n_candidates")
        results = {
            key: sum(block[key] for block in scored_blocks)
            if key in counts
            else np.concatenate([block[key] for block in scored_blocks])
            for key in scored_blocks[0]
        }
        duration_s = time.time() - stage_start
        _commit_cadence_inference(
            db,
            config,
            unit,
            cadence_result,
            config_fingerprint,
            results,
            write_buffer,
            duration_s,
            n_rejected,
            receiver_regions=receiver_regions,
            rejected_tile_ranges=rejected_tile_ranges,
        )

    results["provenance"] = provenance
    results["duration_s"] = duration_s
    return results


_CADENCE_IDENTITY = re.compile(r"[0-9a-f]{64}")


def _recorded_receiver_band(row: dict) -> str | None:
    try:
        summary = json.loads(row.get("confidence_summary"))
    except (TypeError, ValueError):
        return None
    recorded = summary.get("receiver_band") if isinstance(summary, dict) else None
    return recorded if isinstance(recorded, str) else None


# Preprocessing's two refusals for lack of searchable frequency (tile grid, cascade).
_RECEIVER_SKIP_REASONS = frozenset({"no_searchable_tiles", "no_searchable_channels"})


def _run_streaming_csv_inference(
    preprocessor: DataPreprocessor,
    strategy: tf.distribute.Strategy,
    gallery_pool: list | None = None,
    *,
    permanent_failures: dict[str, str] | None = None,
    receiver_plan: list[PendingCadence] | None = None,
) -> dict:
    """
    Per-cadence streaming inference over the configured CSV catalogs, with stage-aware
    resume off the inference_cadences run manifest.

    Flow (peak memory = up to inference.prefetch_depth in-flight cadences of stamps +
    loaded arrays plus the one being inferred, independent of catalog size):

        units = plan_cadences()                # cadence groups + .npy paths, no work yet
        load the reference-cloud snapshot and skip completed units with coverage or
            a known gap (fold their stored aggregates into the totals); for the rest:
        start the ED pool + first prefetch, then InferencePipeline(strategy) — models load
            once, hidden under the first cadence's energy detection
        for each pending cadence (prefetch depth = inference.prefetch_depth, #298 N2):
            [prefetch thread(s)] preprocess + load/log-norm upcoming cadences (energy
                                 detection skipped when the stamp .npy already exists —
                                 preprocessing-artifact resume; see _prefetch_cadence)
            [main thread]        encode on GPUs -> RF -> write per-cadence results +
                                 manifest row (_infer_cadence), consuming cadences in
                                 COMPLETION order (#401) — scores are keyed on cadence
                                 and stamp content, so results are order-independent

    For tile grids, prefetch plans the grid, workers prepare blocks, and the main thread
    scores them. With one process the main thread also prepares the blocks.
    Cadence failures are recorded as status='failed' in the manifest. The pass processes
    the remaining cadences before reporting any failures. A later pass in the same run
    retries transient failures and skips the entries in permanent_failures. An empty
    catalog or a catalog yielding no stamp files raises NonRetryableInferenceError.

    receiver_plan is emptied when the attempt starts. With receiver skipping enabled it
    receives the attempt's units once the resume checks have passed.

    Returns aggregate {n_cadence_snippets, n_processed, n_candidates, n_cadences,
    n_skipped, n_resumed_refusals}. Resumed inferred cadences contribute their aggregates.
    Resumed refusals are counted separately.
    """
    config = get_config()
    if config is None:
        raise ValueError("get_config() returned None")
    db = get_db()
    if db is None:
        raise ValueError("get_db() returned None")
    tag = config.checkpoint.save_tag
    if permanent_failures is None:
        permanent_failures = {}
    if receiver_plan is not None:
        # An attempt changes the manifest before it has a plan of its own (stale rows are
        # retired at resume), so the previous attempt's plan no longer describes the tag.
        receiver_plan.clear()

    tile_proposal = config.inference.proposal == "tile_grid"
    if tile_proposal:
        try:
            location_probe.validate_config(config)
            if config.inference.cadence_expected_obs != config.data.num_observations:
                raise ValueError(
                    f"inference.cadence_expected_obs={config.inference.cadence_expected_obs} "
                    f"must equal data.num_observations={config.data.num_observations}"
                )
            # Keep this check for callers that configure inference without the CLI.
            tile_grid.tile_stride(config)
        except ValueError as e:
            raise NonRetryableInferenceError(str(e)) from e
        except TypeError as e:
            # A value of the wrong type (a null in a saved configuration) is there on every
            # attempt too.
            raise NonRetryableInferenceError(f"Unusable tile-grid setting: {e}") from e

    try:
        units = preprocessor.plan_cadences()
    except ValueError as e:
        if tile_proposal or isinstance(e, TileDirectoryError):
            # A stamp file at a tile path, or a tile run's marker in a stamp directory, is
            # there on every attempt.
            raise NonRetryableInferenceError(str(e)) from e
        raise
    if not units:
        raise NonRetryableInferenceError(
            "No cadence work units produced from the configured inference CSVs"
        )

    totals = {
        "n_cadence_snippets": 0,
        "n_processed": 0,
        "n_candidates": 0,
        "n_cadences": 0,
        "n_skipped": 0,
        "n_resumed_refusals": 0,
    }
    # gallery_pool (a run-scoped list from inference_command) persists the stamp-gallery
    # pixel pool across the in-process retry attempts (#305): a fresh collector per attempt
    # would otherwise blank the gallery for cadences an earlier attempt pruned.
    collector = (
        InferenceVizCollector(gallery_pool=gallery_pool)
        if config.inference.inference_viz_enabled
        else None
    )

    # Resume completed cadences under the same config. Input refusals also need matching files.
    # Flush first so rows queued by this process (an in-process retry) are visible.
    current_fingerprint = inference_config_fingerprint(config.to_dict())
    if not db.flush():
        db.raise_if_failed()
        raise RuntimeError("Database flush failed before reading the inference manifest")
    # NOTE: the band report (_log_receiver_skip_summary) relies on the two refusals for lack
    # of searchable frequency NOT being in this list: every attempt examines such a cadence
    # again, and preprocessing then marks its unit. Adding one of them here means marking the
    # unit where the pass adopts the row, or the report undercounts.
    manifest_rows = db.query_inference_cadences(
        tag=tag,
        status=[
            "inferred",
            "skipped_grid_mismatch",
            "skipped_short_observation",
            "skipped_unresolved_channelisation",
            "skipped_invalid_observation",
        ],
    )

    if config.inference.skip_receiver_regions:
        # One receiver band per cadence under a tag. A cascade stamp path is keyed by the
        # band, so a cadence's earlier rows are found by its identity, not by its path.
        scored_bands: dict[str, set[str]] = {}
        for row in manifest_rows:
            if row["status"] != "inferred":
                continue
            identity = row.get("cadence_identity")
            recorded_band = _recorded_receiver_band(row)
            if (
                isinstance(identity, str)
                and _CADENCE_IDENTITY.fullmatch(identity)
                and recorded_band is not None
            ):
                scored_bands.setdefault(identity, set()).add(recorded_band)
            elif row.get("config_fingerprint") == current_fingerprint:
                # The fingerprint covers the setting, so this row was scored with it on and
                # should name its cadence and the band applied. Without both, the rule
                # above cannot be checked for it.
                raise NonRetryableInferenceError(
                    f"Tag {tag} holds a scored cadence that has no readable receiver band or "
                    f"cadence identity ({row['npy_path']}). Use a new --save-tag with the "
                    "current catalogue."
                )

        columns = config.inference.cadence_group_by_cols
        for unit in units:
            identity = DataPreprocessor.cadence_identity(unit.group.h5_paths)
            current_band = band_label(_cadence_key_values(unit.group.key, columns).get("band"))
            other_bands = scored_bands.get(identity, set()) - {current_band}
            if other_bands:
                recorded_band = min(other_bands)
                raise NonRetryableInferenceError(
                    f"Cadence {unit.group.key} under tag {tag} was scored under receiver band "
                    f"{recorded_band!r} and the catalogue now gives {current_band!r}. "
                    "Use a new --save-tag with the current catalogue."
                )

    final_rows = {row["npy_path"]: row for row in manifest_rows}
    planned_units = {unit.npy_path: unit for unit in units}
    stale_outside_catalog = sorted(
        path
        for path, row in final_rows.items()
        if row["status"] == "inferred"
        and path not in planned_units
        and row.get("config_fingerprint") != current_fingerprint
    )
    if stale_outside_catalog:
        examples = ", ".join(repr(path) for path in stale_outside_catalog[:3])
        raise NonRetryableInferenceError(
            f"Tag {tag} has {len(stale_outside_catalog)} cadence(s) outside the current catalog "
            f"scored under a different inference config. Example stamp paths are {examples}. "
            "Use a new --save-tag with the changed settings or rerun with the original settings."
        )

    if config.inference.skip_receiver_regions and not tile_proposal:
        # A cascade stamp file is named after the band as well as the files. A refusal or
        # failure recorded for a planned cadence under another name in the same directory
        # (its label, the receiver table or the setting has changed since) is stale: the
        # cadence is planned again under its present path, and rows are superseded by path,
        # so the old state is retired here.
        planned_paths = {
            DataPreprocessor.cadence_identity(unit.group.h5_paths): unit.npy_path for unit in units
        }
        rows_by_path: dict[str, list[dict]] = {}
        for row in db.query_inference_cadences(
            tag=tag, columns=["npy_path", "status", "cadence_identity"]
        ):
            rows_by_path.setdefault(row["npy_path"], []).append(row)
        stale_paths = []
        for path, rows in sorted(rows_by_path.items()):
            identity = rows[0]["cadence_identity"]
            planned = planned_paths.get(identity) if isinstance(identity, str) else None
            # Rows are superseded by path, whatever their status or cadence: a path that
            # also holds a scored row or another cadence's row is left as it is.
            if (
                planned is not None
                and path != planned
                and os.path.dirname(path) == os.path.dirname(planned)
                and all(
                    row["status"] != "inferred" and row["cadence_identity"] == identity
                    for row in rows
                )
            ):
                stale_paths.append(path)
        for path in stale_paths:
            for table in ("inference_results", "inference_cadences"):
                if not db.mark_superseded(table, tag, npy_path=path):
                    db.raise_if_failed()
                    raise RuntimeError(f"Could not supersede stale manifest rows for {path}")
            # A permanent failure of an earlier attempt of this command under that path is
            # stale too: the cadence gets a new outcome under its present path.
            permanent_failures.pop(path, None)
        if stale_paths:
            logger.info(
                f"Tag {tag}: retired the recorded state of {len(stale_paths)} cadence(s) now "
                f"planned under another stamp path (the receiver band, the receiver table or "
                f"the setting changed)"
            )

    reservoir = ReferenceCloudReservoir.load(config)
    if reservoir.capacity > 0 and not reservoir.snapshot_loaded:
        for path, row in final_rows.items():
            if row["status"] != "inferred" or row.get("config_fingerprint") != current_fingerprint:
                continue
            if path in planned_units:
                gap_key = cadence_content_key(planned_units[path].group.h5_paths)
            else:
                # Older manifest rows can still carry the content key in the stamp filename.
                identity = row.get("cadence_identity")
                key_hex = identity[:12] if identity else Path(path).stem
                if not re.fullmatch(r"[0-9a-f]{12}", key_hex):
                    continue
                gap_key = int(key_hex, 16)
            reservoir.known_gaps.add(gap_key)
        if reservoir.known_gaps:
            with stage_timer("inference.reference_cloud_snapshot"):
                reservoir.save()
            logger.warning(
                f"Tag {tag}: {len(reservoir.known_gaps)} completed cadence(s) have no usable "
                f"reference-cloud snapshot. Recording known gaps in the reference cloud."
            )

    pending = []
    stale_config = 0
    for unit in units:
        if unit.npy_path in permanent_failures:
            continue
        manifest_row = final_rows.get(unit.npy_path)
        if manifest_row is None:
            pending.append(unit)
            continue
        if manifest_row.get("config_fingerprint") != current_fingerprint:
            if manifest_row["status"] == "inferred":
                stale_config += 1
            pending.append(unit)
            continue
        if manifest_row["status"] != "inferred":
            if refusal_provenance_matches(
                unit.group.h5_paths, manifest_row.get("confidence_summary")
            ):
                totals["n_resumed_refusals"] += 1
                logger.info(
                    f"Cadence {unit.group.key}: resuming {manifest_row['status']} under tag {tag}"
                )
            else:
                logger.info(
                    f"Cadence {unit.group.key}: refusal file provenance changed or is "
                    f"unavailable. Retrying preprocessing under tag {tag}"
                )
                pending.append(unit)
            continue
        if config.inference.skip_receiver_regions:
            # NOTE: defence in depth at the point of reuse. The rule itself (one band per
            # cadence under a tag) is enforced by identity where the tag's rows are read;
            # this only fires for a row whose identity belongs to another cadence.
            columns = config.inference.cadence_group_by_cols
            current_band = band_label(_cadence_key_values(unit.group.key, columns).get("band"))
            recorded_band = _recorded_receiver_band(manifest_row)
            if recorded_band != current_band:
                detail = (
                    "has no readable receiver band"
                    if recorded_band is None
                    else f"was scored under receiver band {recorded_band!r}"
                )
                raise NonRetryableInferenceError(
                    f"Cadence {unit.group.key} under tag {tag} {detail} and the catalogue now "
                    f"gives {current_band!r}. Use a new --save-tag with the current catalogue."
                )
        if reservoir.capacity > 0:
            cadence_key = cadence_content_key(unit.group.h5_paths)
            if cadence_key not in reservoir.covered and cadence_key not in reservoir.known_gaps:
                # Tiles have no stamp file. Record a gap because rescoring would incur
                # the full cost of processing the cadence again.
                if os.path.isfile(unit.npy_path):
                    logger.warning(
                        f"Cadence {unit.group.key} under tag {tag}: completed cadence is missing "
                        f"from the reference-cloud snapshot. Scoring it again to restore coverage."
                    )
                    pending.append(unit)
                    continue
                # Keep the completed result when repair would require energy detection again.
                reservoir.known_gaps.add(cadence_key)
                with stage_timer("inference.reference_cloud_snapshot"):
                    reservoir.save()
                logger.warning(
                    f"Cadence {unit.group.key} under tag {tag}: completed cadence is missing from "
                    f"the reference-cloud snapshot and its stamp file is gone. "
                    f"Recording a known gap."
                )
        n_snippets = int(manifest_row.get("n_stamps") or 0)
        n_candidates = int(manifest_row.get("n_candidates") or 0)
        totals["n_cadence_snippets"] += n_snippets
        totals["n_processed"] += n_snippets
        totals["n_candidates"] += n_candidates
        totals["n_cadences"] += 1
        totals["n_skipped"] += 1
        if collector is not None:
            # Viz collection must never fail the pass: a collector bug degrades the plots,
            # not the science (the render phase has the same contract via _viz_safe)
            try:
                collector.record_skipped(
                    unit.group.key,
                    unit.npy_path,
                    DataPreprocessor.cadence_metadata_path(unit.npy_path),
                    manifest_row,
                    catalog_index=unit.index,
                )
            except Exception as e:
                raise_if_shutdown_requested(e)
                logger.error(
                    f"Viz collection failed for skipped cadence {unit.group.key} ({e}); "
                    f"plots will be degraded; run continues"
                )
        logger.info(
            f"Cadence {unit.group.key}: already inferred under tag {tag} "
            f"({n_snippets} snippets, {n_candidates} candidate(s)); skipping"
        )

    if stale_config:
        logger.warning(
            f"{stale_config} cadence(s) under tag {tag} have an 'inferred' manifest row written "
            f"with a DIFFERENT inference config; re-inferring rather than reusing stale results "
            f"(a reused --save-tag with a changed threshold/model/geometry is not resumed). Use a "
            f"fresh --save-tag to keep separate configs' results separate."
        )

    if receiver_plan is not None and config.inference.skip_receiver_regions:
        # The end-of-command receiver report covers this attempt: its units, each of which
        # preprocessing marks when it refuses it (PendingCadence.skip_reason).
        receiver_plan.extend(units)

    logger.info(
        f"Streaming inference over {len(pending)} cadence(s) "
        f"({totals['n_skipped']} already inferred, {totals['n_resumed_refusals']} resumed refusals)"
    )

    if tile_proposal:
        prune_stamps = False
        logger.info("The tile proposal keeps candidates only. Stamp-cache pruning does not apply.")
    else:
        prune_stamps = _resolve_prune_stamps(config)
        cache_scope = (
            "fingerprint-scoped default cache dir"
            if config.inference.preprocess_output_dir is None
            else "explicit --preprocess-output-dir"
        )
        logger.info(
            f"Stamp-cache pruning: {'ON' if prune_stamps else 'OFF'} "
            f"({'explicit' if config.inference.prune_stamps is not None else 'default'}; "
            f"{cache_scope})"
        )
        if not prune_stamps:
            # Loud on purpose (#399): keeping the cache is the right default for subset-scale
            # work (re-scores under the same ED config skip preprocessing entirely), but a
            # full catalog writes ~30-90 TB of stamps — a catalog run without --prune-stamps
            # dies on disk after a few hundred cadences.
            logger.info(
                "Stamp cache will be RETAINED (~1 GB/cadence average; enables free re-scores "
                "under the same ED config). Catalog-scale runs should pass --prune-stamps to "
                "bound disk usage."
            )

        # RAM preflight (#408): warn — never clamp — when the catalog's per-band worst case
        # exceeds the host budget at the configured depth. psutil is already a hard transitive
        # dependency (aetherscan.monitor imports it at module level); the local import +
        # blanket guard exist so a preflight failure of ANY kind degrades to one INFO line —
        # this estimate must never be able to fail a science run.
        try:
            import psutil  # noqa: PLC0415

            preflight_warning = _prefetch_ram_preflight(
                pending,
                config.inference.cadence_group_by_cols,
                max(1, config.inference.prefetch_depth),
                psutil.virtual_memory().total / 1e9,
            )
            if preflight_warning:
                logger.warning(preflight_warning)
        except Exception as e:
            raise_if_shutdown_requested(e)
            logger.info(f"RAM preflight skipped ({e}); run is unaffected")

    transient_failures: dict[str, str] = {}
    pipeline = None
    tile_reader = None
    if pending:
        # Start the persistent energy-detection pool from the main thread BEFORE any
        # background thread exists (forking after threads spin up risks inheriting
        # mid-operation locks in the children)
        if not tile_proposal:
            preprocessor.start_energy_detection_pool()
        unwind_error = None
        try:
            if tile_proposal and config.manager.n_processes > 1:
                step = strategy.num_replicas_in_sync * config.inference.per_replica_batch_size
                tile_reader = TileBlockReader(config, tile_grid.block_tile_count(config, step))
            # Prefetch depth (#298 N2) with completion-order consumption (#401): `depth`
            # cadences preprocess+load concurrently ahead of the GPU stage, and the main
            # thread consumes WHICHEVER future finishes first, submitting a replacement
            # immediately — so one straggler (a 30-minute RFI-dense preprocess, a
            # 10-minute load of a monster stamp array) no longer head-of-line-blocks the
            # other slots into idleness (measured: 12% of the depth-3 baseline run's wall
            # had ZERO preprocessing running while finished slots waited behind a
            # straggler). Per-cadence science is order-free by construction — seeding
            # keys on cadence and stamp content, as does the reference cloud — so
            # results are identical at any depth and any completion order; what does vary
            # run-to-run is manifest/DB ROW ORDER, log interleaving, and the
            # latent-projection figure's bounded non-candidate subsample (viz-only; the
            # render phase catalog-sorts the records for everything else). Row content is
            # unchanged; resume/queries key on tag+npy_path, never order. Cost: up to
            # `depth` in-flight cadences of RAM.
            depth = max(1, config.inference.prefetch_depth)
            in_flight: dict[Future, PendingCadence] = {}
            try:
                for unit in pending[:depth]:
                    in_flight[_submit_cadence_prefetch(preprocessor, unit)] = unit
                next_submit = len(in_flight)

                # Load models AFTER the first prefetch is in flight (#298 rider): the
                # 10-60 s encoder+RF+calibrator load hides under the first cadence's
                # energy detection. The worker pool was forked before any thread existed,
                # and every cadence reuses this one pipeline.
                pipeline = InferencePipeline(strategy=strategy, reference_reservoir=reservoir)

                n_consumed = 0
                while in_flight:
                    # Poll as a backstop. SIGUSR2 can also interrupt the blocking wait.
                    done, _ = wait(in_flight, timeout=0.1, return_when=FIRST_COMPLETED)
                    if not done:
                        continue
                    # NOTE: an exception inside a prefetched preprocessing task surfaces
                    # at .result() below, when its future completes — and then propagates
                    # to inference_command. Preprocessing handles cadence-local failures,
                    # but fatal database failures propagate through the future.
                    future = next(iter(done))
                    unit = in_flight.pop(future)
                    cadence_result, cadence_data, permanent_load_error = future.result()
                    # Drop the future and done set immediately. Future._result holds the
                    # cadence array (~65 GB worst case), so keeping a reference would pin
                    # it through encoding and the next blocking wait(), even after
                    # `del cadence_data` below. The old popleft().result() call released
                    # its temporary future immediately.
                    del future, done
                    n_consumed += 1

                    # Keep `depth` cadences in flight while the main thread encodes this one
                    if next_submit < len(pending):
                        next_unit = pending[next_submit]
                        in_flight[_submit_cadence_prefetch(preprocessor, next_unit)] = next_unit
                        next_submit += 1

                    if cadence_result is None:
                        logger.info(f"Cadence {unit.group.key}: no stamps produced; skipping")
                        continue

                    # Record failed cadences and continue with the rest of the catalog.
                    try:
                        if tile_proposal:
                            results = _infer_tile_cadence(
                                pipeline,
                                unit,
                                cadence_result,
                                current_fingerprint,
                                reader=tile_reader,
                            )
                        else:
                            if permanent_load_error is not None:
                                raise permanent_load_error
                            if cadence_data is None:
                                # Retry a failed prefetch load on the inference thread.
                                with stage_timer(
                                    f"inference.infer_cadence_{unit.index:03d}.load_lognorm"
                                ):
                                    cadence_data = preprocessor.load_inference_data(
                                        cadence_result.npy_path, parallel=False
                                    )
                            results = _infer_cadence(
                                pipeline,
                                unit,
                                cadence_result,
                                current_fingerprint,
                                cadence_data=cadence_data,
                            )
                            # Release the prefetched array as soon as _infer_cadence returns
                            # (its own del only clears the callee's reference): with
                            # prefetch_depth cadences already loading behind this one, holding
                            # it until the next iteration's rebind would stack an extra
                            # cadence-sized array on peak RAM
                            del cadence_data
                    except (DatabaseWriteError, TileWorkerLostError):
                        # Worker loss ends the pass. Retry uses a new pool and the preprocessed row.
                        raise
                    except Exception as e:
                        raise_if_shutdown_requested(e)
                        reason = _inference_failure_reason(e)
                        failure_details: dict[str, str | int] = {"failure_reason": reason}
                        if cadence_data is not None and cadence_data.n_rejected:
                            failure_details["n_load_rejected"] = cadence_data.n_rejected
                        del cadence_data
                        db.write_inference_cadence(
                            npy_path=cadence_result.npy_path,
                            status="failed",
                            tag=tag,
                            csv_path=unit.group.csv_path,
                            cadence_key=cadence_result.key,
                            cadence_identity=cadence_result.cadence_identity,
                            # Despite its name, n_hits is the original stamp file's row
                            # count, the same count on the preprocessed manifest row.
                            n_stamps=cadence_result.n_hits,
                            confidence_summary=failure_details,
                        )
                        failures = (
                            permanent_failures
                            if isinstance(
                                e, (PermanentCadenceInferenceError, InvalidInferenceDataError)
                            )
                            else transient_failures
                        )
                        failures[cadence_result.npy_path] = (
                            f"cadence {cadence_result.key}: {reason}"
                        )
                        logger.error(
                            f"Cadence {cadence_result.key}: inference stage failed ({reason}); "
                            f"continuing with remaining cadences"
                        )
                        continue

                    totals["n_cadence_snippets"] += results["n_cadence_snippets"]
                    totals["n_processed"] += results["n_processed"]
                    totals["n_candidates"] += results["n_candidates"]
                    totals["n_cadences"] += 1

                    if collector is not None:
                        # Same contract as record_skipped above: an exception here would
                        # abort the whole pass after the cadence's inference already
                        # succeeded — swallow it and degrade the plots instead
                        try:
                            collector.record_processed(
                                cadence_result.key,
                                cadence_result.npy_path,
                                cadence_result.metadata_path,
                                results["provenance"],
                                results,
                                results["duration_s"],
                                catalog_index=unit.index,
                            )
                        except Exception as e:
                            raise_if_shutdown_requested(e)
                            logger.error(
                                f"Viz collection failed for cadence {cadence_result.key} "
                                f"({e}); plots will be degraded; run continues"
                            )

                    # Stamp-cache pruning (#302): after the acknowledged cadence commit
                    # (inside _infer_cadence) and viz collection above, and only for
                    # stamps THIS run freshly extracted — a resumed run never deletes a
                    # cache it was handed
                    if prune_stamps and cadence_result.freshly_extracted:
                        _prune_cadence_stamps(cadence_result, results, collector)

                    logger.info(
                        f"Cadence {cadence_result.key} ({totals['n_cadences']} done, "
                        f"{len(pending) - n_consumed} to go): {results['n_processed']} snippets, "
                        f"{results['n_candidates']} candidate(s)"
                    )
                    del results
            except Exception as error:
                # Before an ordinary retry, finish this attempt's work on the still-live
                # pool. Interrupts bypass this wait and go straight to pool teardown.
                raise_if_shutdown_requested(error)
                while in_flight:
                    done, _ = wait(in_flight, timeout=0.1)
                    for future in done:
                        del in_flight[future]
                raise
        except BaseException as error:
            unwind_error = error
            raise
        finally:
            if not isinstance(unwind_error, ShutdownRequested):
                raise_if_shutdown_requested(unwind_error)
                if tile_reader is not None:
                    tile_reader.close()
                preprocessor.stop_energy_detection_pool()
                # Release TF dataset/iterator state after the loaded models are done.
                tf.keras.backend.clear_session()
                logger.info("Cleared TensorFlow session state")

        if transient_failures:
            raise InferencePassError(permanent_failures, transient_failures, totals=totals)

    if pipeline is not None or reservoir.seen:
        # A crash after the last commit can leave only the snapshot to finalize.
        try:
            cloud_current = False
            if pipeline is None and reservoir.snapshot_path is not None:
                with contextlib.suppress(FileNotFoundError):
                    cloud_current = (
                        os.stat(reference_cloud_path(config)).st_mtime_ns
                        >= os.stat(reservoir.snapshot_path).st_mtime_ns
                    )
            if not cloud_current:
                with stage_timer("inference.reference_cloud"):
                    if pipeline is None:
                        logger.info(
                            "nothing pending; loading the models to finalize the reference "
                            "cloud from the snapshot"
                        )
                        pipeline = InferencePipeline(
                            strategy=strategy, reference_reservoir=reservoir
                        )
                    pipeline.finalize_reference_cloud()
        except Exception as e:
            raise_if_shutdown_requested(e)
            logger.error(
                f"Reference-cloud finalization failed ({e}); the candidate uncertainty "
                f"plot will lack the survey background; run continues"
            )
        finally:
            if not pending and pipeline is not None:
                tf.keras.backend.clear_session()
                logger.info("Cleared TensorFlow session state")

    if totals["n_cadences"] == 0:
        if permanent_failures:
            raise InferencePassError(permanent_failures, transient_failures, totals=totals)
        # Preserve the historical contract: preprocessing producing no stamp .npy at all is
        # an error (bad paths/catalog), not a legitimate empty result
        raise NonRetryableInferenceError("No cadence results produced by preprocessing")

    if collector is not None:
        # Every figure is individually exception-guarded — a plot bug can't fail the pass
        with stage_timer("inference.viz"):
            render_inference_visualizations(collector, preprocessor, totals)

    if permanent_failures:
        raise InferencePassError(permanent_failures, transient_failures, totals=totals)
    return totals


def _legacy_test_file_stamp_starts(filepath: str, n_file_rows: int) -> list[int] | None:
    """Read stamp keys when the optional sidecar exists, and warn about stale frequencies."""
    metadata_path = DataPreprocessor.cadence_metadata_path(filepath)
    try:
        with open(metadata_path) as f:
            metadata = json.load(f)
        if not isinstance(metadata, dict):
            raise ValueError("expected a JSON object")
    except FileNotFoundError:
        metadata = {}
    except (OSError, ValueError) as e:
        raise PermanentCadenceInferenceError(
            f"Could not read test file stamp sidecar {metadata_path} ({e})"
        ) from e
    frequencies = metadata.get("stamp_frequencies_mhz")
    if isinstance(frequencies, list):
        try:
            validate_stamp_frequency_count(frequencies, n_file_rows, filepath)
        except PermanentCadenceInferenceError as e:
            logger.warning(f"Ignoring legacy test file sidecar frequencies at {metadata_path}: {e}")
    starts = metadata.get("stamp_starts")
    if starts is None:
        logger.warning(
            f"Legacy test file {filepath} has no stamp_starts. Stamp keys are row positions."
        )
    return starts


def _run_legacy_test_files_inference(
    preprocessor: DataPreprocessor,
    strategy: tf.distribute.Strategy,
    *,
    permanent_failures: dict[str, str] | None = None,
) -> dict:
    """Score usable --test-files inputs with a shared pipeline and reference reservoir.

    Retire stale results before scoring each file and check a strict flush before
    reporting the pass outcome. Streaming inference commits both tables together instead.
    """
    config = get_config()
    if config is None:
        raise ValueError("get_config() returned None")
    db = get_db()
    if db is None:
        raise ValueError("get_db() returned None")
    totals = {"n_cadence_snippets": 0, "n_processed": 0, "n_candidates": 0}
    if permanent_failures is None:
        permanent_failures = {}
    transient_failures: dict[str, str] = {}
    scored_paths: list[str] = []
    test_files = config.data.test_files
    pipeline = None
    try:
        for file_index, npy_path in enumerate(test_files):
            if npy_path in permanent_failures:
                continue
            filepath = config.get_test_file_path(npy_path)
            stage = f"inference.infer_file_{file_index:03d}"
            cadence_data = None
            try:
                with stage_timer(f"{stage}.load_lognorm"):
                    cadence_data = preprocessor.load_inference_data(filepath)
                    _check_all_rows_rejected(cadence_data)
                    stamp_starts = _legacy_test_file_stamp_starts(
                        filepath, cadence_data.n_file_rows
                    )
            except DatabaseWriteError:
                raise
            except (PermanentCadenceInferenceError, InvalidInferenceDataError) as e:
                raise_if_shutdown_requested(e)
                reason = _inference_failure_reason(e)
                permanent_failures[npy_path] = reason
                logger.error(f"Test file {filepath}: permanent load failure ({reason})")
                cadence_data = None
                continue
            except Exception as e:
                raise_if_shutdown_requested(e)
                reason = _inference_failure_reason(e)
                transient_failures[npy_path] = reason
                logger.error(f"Test file {filepath}: transient load failure ({reason})")
                cadence_data = None
                continue

            if pipeline is None:
                pipeline = InferencePipeline(strategy=strategy)
            # NOTE: The raw --test-files entry is the legacy result and supersede key.
            if not db.mark_superseded(
                "inference_results", config.checkpoint.save_tag, npy_path=npy_path
            ):
                db.raise_if_failed()
                raise RuntimeError(f"Could not supersede stale inference results for {npy_path}")
            try:
                with stage_timer(stage):
                    # Seeding uses the path as given while coverage resolves it.
                    results = pipeline.run_inference(
                        data=cadence_data.data,
                        npy_path=npy_path,
                        snippet_indices=cadence_data.snippet_indices,
                        n_file_rows=cadence_data.n_file_rows,
                        cadence_key=legacy_file_content_key(filepath),
                        coverage_key=legacy_file_coverage_key(filepath),
                        stamp_starts=stamp_starts,
                    )
            except DatabaseWriteError:
                raise
            except PermanentCadenceInferenceError as e:
                raise_if_shutdown_requested(e)
                reason = _inference_failure_reason(e)
                permanent_failures[npy_path] = reason
                logger.error(f"Test file {filepath}: permanent scoring failure ({reason})")
                continue
            except Exception as e:
                raise_if_shutdown_requested(e)
                reason = _inference_failure_reason(e)
                transient_failures[npy_path] = reason
                logger.error(f"Test file {filepath}: transient scoring failure ({reason})")
                continue
            finally:
                cadence_data = None
            scored_paths.append(npy_path)
            for key in totals:
                totals[key] += results[key]
            del results

        if scored_paths and not db.flush(strict=True):
            db.raise_if_failed()
            raise RuntimeError(
                f"Database flush failed for inference results from {', '.join(scored_paths)}"
            )
        if transient_failures:
            raise InferencePassError(permanent_failures, transient_failures, totals=totals)
        if pipeline is None and not permanent_failures:
            raise NonRetryableInferenceError("No test files contained scorable stamps")
        if pipeline is not None and totals["n_processed"]:
            try:
                pipeline.finalize_reference_cloud()
            except Exception as e:
                raise_if_shutdown_requested(e)
                logger.error(f"Reference-cloud finalization failed ({e}); continuing")
        if permanent_failures:
            raise InferencePassError(permanent_failures, transient_failures, totals=totals)
    finally:
        if pipeline is not None:
            tf.keras.backend.clear_session()
            logger.info("Cleared TensorFlow session state")
    return totals


def _log_receiver_skip_summary(config: Config, receiver_plan: list[PendingCadence]) -> None:
    """Report receiver-region outcomes per band label for the cadences of the latest
    attempt's plan: the ones that attempt itself refused for lack of searchable frequency,
    and the skipped share of each score the manifest holds under the current configuration
    and the planned label. Refusals are not read from the manifest: a row there does not
    say which attempt, or which label, it belongs to."""
    if not receiver_plan:
        return
    try:
        db = get_db()
        tag = config.checkpoint.save_tag
        if db is None or not tag:
            raise RuntimeError("Inference manifest is unavailable")
        if not db.flush():
            raise RuntimeError("the inference manifest could not be flushed")
        rows = db.query_inference_cadences(
            tag=tag,
            status="inferred",
            columns=["id", "npy_path", "confidence_summary", "config_fingerprint"],
        )
        fingerprint = inference_config_fingerprint(config.to_dict())
        scores: dict[str, str | None] = {}
        for row in sorted(rows, key=lambda row: row["id"]):
            if row["config_fingerprint"] == fingerprint:
                scores[row["npy_path"]] = row["confidence_summary"]
        columns = config.inference.cadence_group_by_cols
        summaries = summarize_receiver_skips(
            (
                _cadence_key_values(unit.group.key, columns).get("band"),
                unit.skip_reason in _RECEIVER_SKIP_REASONS,
                scores.get(unit.npy_path),
            )
            for unit in receiver_plan
        )
        for label, summary in sorted(summaries.items()):
            cadences, left_out, scored = summary["cadences"], summary["left_out"], summary["scored"]
            prefix = (
                f"Receiver regions, band {label!r}: {cadences} cadence(s), "
                f"{left_out} left out entirely"
            )
            if scored:
                logger.info(
                    f"{prefix}, skipped share of the {scored} scored: "
                    f"min {summary['min_share']:.3f} / median {summary['median_share']:.3f} / "
                    f"max {summary['max_share']:.3f}"
                )
            else:
                logger.info(f"{prefix}, no cadence scored")
            if left_out == cadences:
                logger.warning(
                    f"Receiver regions, band {label!r}: all {cadences} cadence(s) have no "
                    f"searchable frequency under this label. Check the catalogue's band column."
                )
    except Exception as e:
        raise_if_shutdown_requested(e)
        logger.warning(f"Receiver regions summary could not be made ({e})")


def _log_report_exclusion_summary(config) -> None:
    """Report-time frequency exclusion tally (#395): with ranges configured, append the
    excluded/reported split under the final candidate count, sourced from the whole tag's
    live candidate rows. On a normal run this matches the totals (which also aggregate
    resumed cadences); reusing a tag across DIFFERENT catalogs can leave live rows the
    current catalog never supersedes, so this tag-wide tally is the more inclusive count.
    Best-effort — a tally bug must never fail a completed science run."""
    ranges = report_exclusion_ranges(config)
    if not ranges:
        return
    try:
        db = get_db()
        if db is None:
            return
        db.flush()
        rows = db.query_inference_result(
            tag=config.checkpoint.save_tag, prediction=1, columns=["frequency_mhz"]
        )
        reported, excluded = partition_candidates_by_frequency(rows, ranges)
        range_label = ", ".join(f"{start:g}-{end:g}" for start, end in ranges)
        logger.info(
            f"    Excluded by --report-exclude-frequency-range ({range_label} MHz): {len(excluded)}"
        )
        logger.info(f"    Reported after exclusion: {len(reported)}")
    except Exception as e:
        logger.error(f"Report-time exclusion tally failed ({e}); run is unaffected")


# NOTE: we need to load the saved config from the corresponding training run, but when/where should we do that, and how does that play with apply_args_to_config()?
def inference_command():
    """Execute inference pipeline with distributed strategy & fault tolerance"""
    logger.info("=" * 60)
    logger.info("Starting Aetherscan Inference Pipeline")
    logger.info("=" * 60)

    config = get_config()
    if config is None:
        raise ValueError("get_config() returned None")

    # The artifact trio (encoder/rf/config paths) is populated upstream — either explicit
    # local paths validated by collect_validation_errors() in cli.py, or HuggingFace-
    # downloaded cache paths from resolve_inference_artifacts() — and stamp_width ==
    # width_bin is enforced by validation, so by the time inference_command() runs those
    # preconditions are guaranteed to hold.
    # TODO: add a sanity check that verifies encoder, RF, and config path all have the same tag. throw a warning if false

    # NOTE: come back to this later (print more descriptive info)
    logger.info("Configuration:")
    logger.info(f"  Data path: {config.data_path}")
    logger.info(f"  Model path: {config.model_path}")
    logger.info(f"  Output path: {config.output_path}")
    logger.info(f"  Encoder path: {config.inference.encoder_path}")
    logger.info(f"  Random Forest path: {config.inference.rf_path}")
    logger.info(f"  Config path: {config.inference.config_path}")
    if config.data.inference_files is not None:
        logger.info(f"  Inference CSVs to process: {config.data.inference_files}")
    else:
        logger.info(f"  Files to process: {config.data.test_files}")
    logger.info(f"  Classification threshold: {config.inference.classification_threshold}")

    # Setup GPU strategy
    try:
        strategy = setup_gpu_strategy()
    except Exception as e:
        logger.error(f"Failed to setup GPU strategy: {e}")
        sys.exit(1)

    # NOTE: come back to this later (should we provide a CPU-only mode?)
    if strategy is None:
        logger.error("No GPU strategy available. Inference requires GPU.")
        sys.exit(1)

    # Run preprocessing + inference with fault tolerance.
    # Recovery is state-based, not checkpoint-based: preprocessing resumes off each
    # cadence's on-disk stamp .npy, and the inference stage resumes off the
    # inference_cadences run manifest in the DB (a live status='inferred' row means the
    # cadence is skipped entirely) — so a retry, in-process or a full relaunch of the
    # identical command, re-runs only what the previous attempt didn't finish.
    preprocessor = DataPreprocessor()
    max_retries = config.inference.max_retries
    retry_delay = config.inference.retry_delay
    results = None
    final_error = None
    # Run-scoped stamp-gallery pixel pool: persists across the retry attempts below so a
    # cadence pruned in an earlier attempt still renders in the final attempt's gallery
    # (#305). Bounded to top-K pixels (~2.4 MB); the preprocessor likewise persists, so its
    # freshly-extracted set survives too.
    gallery_pool: list = []
    # Track permanent input failures for this invocation, so a fresh run can retry
    # a file that the operator has repaired on disk.
    permanent_failures: dict[str, str] = {}
    # The latest attempt's planned units, for the closing receiver report: keys and paths,
    # no data, one per cadence, held until the command ends.
    receiver_plan: list[PendingCadence] = []

    for attempt in range(max_retries):
        try:
            raise_if_shutdown_requested()
            logger.info(f"Inference attempt: {attempt + 1}/{max_retries}")

            # NOTE: Keep this input precedence in sync with collect_validation_errors in cli.py
            # and _post_perband_report above.
            if config.data.inference_files is not None:
                # Streaming CSV path: per-cadence preprocess -> load -> encode -> RF ->
                # write, with models loaded once and inference.prefetch_depth cadences in
                # flight (see _run_streaming_csv_inference). Memory stays independent of
                # catalog size.
                results = _run_streaming_csv_inference(
                    preprocessor,
                    strategy,
                    gallery_pool,
                    permanent_failures=permanent_failures,
                    receiver_plan=receiver_plan,
                )
            else:
                if not config.data.test_files:
                    logger.error(
                        "Neither --inference-files nor --test-files is configured; "
                        "nothing to load for inference"
                    )
                    sys.exit(1)
                # Legacy --test-files path: load and infer each file, superseding stale rows.
                results = _run_legacy_test_files_inference(
                    preprocessor, strategy, permanent_failures=permanent_failures
                )
            break  # success

        except KeyboardInterrupt:
            # A direct KeyboardInterrupt also bypasses the retry loop.
            logger.info("Inference interrupted by user")
            raise

        except (NonRetryableInferenceError, DatabaseWriteError) as e:
            raise_if_shutdown_requested(e)
            # No work remains, or a database failure makes further attempts unsafe.
            logger.error(f"Inference failed permanently: {e}")
            if isinstance(e, NonRetryableInferenceError) and config.inference.skip_receiver_regions:
                # A catalogue whose band labels leave out every cadence ends here ("No
                # cadence results produced by preprocessing"): the report says why. Not
                # after a database write failure: the report reads the database.
                _log_receiver_skip_summary(config, receiver_plan)
            sys.exit(1)

        except (PermanentCadenceInferenceError, InvalidInferenceDataError) as e:
            raise_if_shutdown_requested(e)
            final_error = _inference_failure_reason(e)
            break

        except Exception as e:
            raise_if_shutdown_requested(e)
            if permanent_failures and not isinstance(e, InferencePassError):
                e = InferencePassError(
                    permanent_failures, {"Inference pass": _inference_failure_reason(e)}
                )
            results = e.totals if isinstance(e, InferencePassError) else None
            if isinstance(e, InferencePassError) and not e.has_transient_failures:
                final_error = str(e)
                break
            logger.error(f"Inference attempt {attempt + 1} failed with error: {e}")
            if attempt == max_retries - 1:
                final_error = f"Exceeded max retries ({max_retries}). Final error: {e}"
                break
            logger.info(f"Retrying in {retry_delay} seconds...")
            gc.collect()
            raise_if_shutdown_requested(e)
            time.sleep(retry_delay)
    else:
        final_error = "No inference attempts were configured"

    # NOTE: come back to this later (should we create dedicated (tagged) directories inside output_path to store inference results (plots, configs, etc.)? note, data still written to db regardless)
    # Save inference configuration
    config_path = os.path.join(
        config.output_path,
        f"config_{display_tag(config.checkpoint.save_tag, get_machine_name())}.json",
    )
    os.makedirs(os.path.dirname(config_path), exist_ok=True)  # Create dir if it doesn't exist

    with open(config_path, "w") as f:
        json.dump(config.to_dict(), f, indent=2)
    logger.info(f"Inference configuration saved to {config_path}")

    logger.info("=" * 60)
    if final_error is None:
        logger.info("Inference completed successfully!")
    else:
        logger.info("Inference completed with failures.")
    logger.info("Summary:")
    if results is None:
        logger.info("  Scoring totals unavailable")
    else:
        if "n_cadences" in results:
            logger.info(f"  Total cadences: {results['n_cadences']}")
        if results.get("n_skipped"):
            logger.info(f"    Resumed from a previous attempt (skipped): {results['n_skipped']}")
        if results.get("n_resumed_refusals"):
            logger.info(f"  Resumed preprocessing refusals: {results['n_resumed_refusals']}")
        logger.info(f"  Total cadence snippets: {results['n_cadence_snippets']}")
        logger.info(f"    Processed: {results['n_processed']}")
        logger.info(f"    Candidates found: {results['n_candidates']}")
    if config.inference.skip_receiver_regions:
        # Also when attempts failed. (A permanent failure exits in its handler above,
        # which makes the report itself.)
        _log_receiver_skip_summary(config, receiver_plan)
    _log_report_exclusion_summary(config)
    logger.info("=" * 60)

    _post_benchmark_report(config.checkpoint.save_tag)
    _post_perband_report(config.checkpoint.save_tag)
    if final_error is not None:
        logger.error(f"{final_error}")
        sys.exit(1)


def main():
    """Main entry point to Aetherscan pipeline"""
    with pipeline_shutdown():
        _run_command()


def _run_command():
    # Auto-load <repo>/.env (searched upward from CWD) into os.environ so
    # environment variables land in the process env before any aetherscan
    # module reads them — covers the Ampere conda workflow without needing
    # "source .env" or an inline VAR=val prefix, and harmlessly redundant in
    # the container workflow (utils/run_container.sh already passes --env for
    # the same keys, and load_dotenv() by default won't override existing
    # values). Multiprocess workers spawned later inherit os.environ from us.
    load_dotenv(find_dotenv())

    # Initialize config
    try:
        init_config()
    except Exception as e:
        # Note, can't log before init_logger() — write to stderr so the failure isn't silent
        # (print() is banned outside utils/ by the T20 lint rule).
        sys.stderr.write(f"Failed to initialize config: {e}\n")
        sys.exit(1)

    # Set up the CLI parser and parse arguments BEFORE init_logger so the logger can name this
    # run's log file with its effective save_tag (aetherscan_{save_tag}.log instead of a single
    # overwritten aetherscan.log) and place it under the effective output path. Arg parsing has
    # no dependency on the logger/manager; it is hoisted here only to resolve the tag and
    # --output-path. Like init_config above, these steps run before the logger exists and so
    # cannot log.
    try:
        parser = setup_argument_parser()
    except Exception as e:
        # Note, can't log before init_logger() — write to stderr so the failure isn't silent
        # (print() is banned outside utils/ by the T20 lint rule).
        sys.stderr.write(f"Failed to set up argument parser: {e}\n")
        sys.exit(1)

    # Parse arguments
    try:
        args = parser.parse_args()
    except SystemExit as e:
        # argparse calls sys.exit(2) on parse errors (invalid types, missing required args, etc.),
        # which is why we catch SystemExit instead of Exception. argparse already prints its own
        # error message + usage to stderr; we re-print full help and re-raise to preserve exit
        # code 2. No logger exists yet (see above), so nothing is logged here.
        if e.code == 2:  # argparse error (syntax/type error)
            parser.print_help()
        raise

    # Resolve the run's save-tag ONCE, here, at runtime: a full {command}_{datetime} --load-tag
    # resumes that run in place (its tag is adopted); otherwise {--save-tag prefix or subcommand}_
    # {datetime}. Done before init_logger() (which names the log file by tag) and validate_args()
    # so the log file, config, and every artifact share a single datetime. --save-tag stays a bare
    # prefix on `args` for validate_args to check; only the resolved full tag lands on the config.
    config = get_config()
    if config is None:
        raise ValueError("get_config() returned None")
    load_tag = getattr(args, "load_tag", None)
    save_tag = resolve_save_tag(
        getattr(args, "command", None),
        getattr(args, "save_tag", None),
        load_tag,
    )
    adopts_tag = load_tag is not None and load_tag == save_tag
    # Match the --output-path precedence in apply_args_to_config.
    output_override = getattr(args, "output_path", None)
    output_path = output_override if output_override is not None else config.output_path
    try:
        file_tag = display_tag(save_tag, get_machine_name())
        lock_warning = hold_tag(output_path, file_tag, command=args.command, tag=save_tag)
    except TagHeldError as e:
        sys.stderr.write(f"{e}\n")
        sys.exit(1)
    except Exception as e:
        reason = " ".join(str(e).splitlines())
        sys.stderr.write(f"Failed to hold tag {save_tag!r}: {type(e).__name__}: {reason}\n")
        sys.exit(1)

    # A full-tag training relaunch needs its own manifest before the log is opened.
    restored_options = []
    if args.command == "train" and adopts_tag:
        try:
            manifest = load_training_resume_manifest(
                run_state_path(output_path, file_tag), save_tag
            )
        except ResumeRefusedError as e:
            sys.stderr.write(f"{e}\n")
            sys.exit(1)
        if manifest.run_config is not None:
            restored_options = restore_run_options(args, manifest.run_config)

    config.checkpoint.save_tag = save_tag

    # Initialize logger, naming the run's log file with the resolved save_tag.
    log_path = None
    startup_stderr = sys.stderr
    try:
        with block_shutdown_retry_for_children():
            log_path = log_path_for_tag(output_path, file_tag)
            init_logger(log_path=log_path, append=adopts_tag)
        if lock_warning is not None:
            logger.warning(lock_warning)
        if restored_options:
            logger.info(f"Options taken from the run's manifest: {', '.join(restored_options)}")
        logger.info("Logger initialization successful, but not yet registered for cleanup.")
        logger.info("Awaiting resource manager initialization. Do not terminate the process!")
    except Exception as e:
        location = f" at {log_path!r}" if log_path is not None else ""
        reason = " ".join(str(e).splitlines())
        startup_stderr.write(
            f"Failed to initialize logger{location}: {type(e).__name__}: {reason}\n"
        )
        sys.exit(1)

    # A full --load-tag resumes that run in place (its tag is adopted as the save_tag). If the user
    # ALSO passed an explicit --save-tag prefix, it was silently overridden — surface that so the
    # save-tag not taking effect isn't a mystery.
    if getattr(args, "save_tag", None) and config.checkpoint.save_tag == getattr(
        args, "load_tag", None
    ):
        logger.info(
            f"Resuming in place under --load-tag '{args.load_tag}' — the provided --save-tag "
            f"'{args.save_tag}' was ignored (a full --load-tag adopts that run's tag)."
        )

    # Initialize resource manager
    try:
        init_manager()
        logger.info("Resource manager initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize resource manager: {e}")
        sys.exit(1)

    # Register logger
    try:
        register_logger()
        logger.info("Logger registered successfully")
    except Exception as e:
        logger.error(f"Failed to register logger: {e}")
        sys.exit(1)

    # Inference mode: resolve the model artifact trio before anything reads it. When the
    # user provided none of --encoder-path/--rf-path/--config-path, the pinned
    # (--hf-revision) or latest-release revision is downloaded from the HuggingFace Hub
    # and the cached paths are written onto `args` — exactly as if they were passed on the
    # CLI — so validation, apply_saved_config, and the model-load path run unchanged.
    # Explicit local paths take precedence; a partial trio falls through to validate_args,
    # which reports the missing paths.
    if args.command == "inference":
        try:
            resolve_inference_artifacts(args)
        except Exception as e:
            logger.error(f"Failed to resolve inference model artifacts: {e}")
            sys.exit(1)

    # NOTE: come back to this later
    # Inference mode: if the user pointed --config-path at a saved JSON config,
    # layer its values onto the singleton *before* validate_args runs. That way
    # validate_args sees the merged (saved + CLI) view via _resolve, and any
    # invariants that involve fields stored in the saved config (e.g. width_bin /
    # stamp_width / latent_dim / dense_layer_size) are checked against the actual
    # values inference will use rather than the dataclass defaults. Train mode
    # is unaffected.
    if args.command == "inference" and getattr(args, "config_path", None) is not None:
        try:
            apply_saved_config(args.config_path, decision_score_override=args.decision_score)
            logger.info(f"Saved config loaded from {args.config_path}")
        except Exception as e:
            parser.print_help()
            logger.error(f"Failed to load saved config: {e}")
            logger.error("See usage")
            sys.exit(1)

    # Validate arguments (handles everything else parse_args() missed)
    try:
        validate_args(args)
        logger.info("CLI arguments validated. No issues found")
    except Exception as e:
        # Print help message & exit if validate_args() fails
        parser.print_help()
        logger.error(f"Invalid CLI arguments received: {e}")
        logger.error("See usage")
        sys.exit(1)

    # Override default config values with CLI arguments
    try:
        apply_args_to_config(args)
        logger.info("CLI arguments applied successfully")
    except Exception as e:
        logger.error(f"Failed to apply CLI args: {e}")
        sys.exit(1)

    # Initialize database
    try:
        init_db()
        logger.info("Database initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize database: {e}")
        sys.exit(1)

    # Initialize resource monitoring
    try:
        init_monitor()
        logger.info("Resource monitor initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize resource monitor: {e}")
        sys.exit(1)

    # Auto-launch the live monitoring dashboard (opt out with --no-dashboard). Fully guarded:
    # a missing streamlit or a spawn failure only warns — the dashboard is optional observability
    # and must never abort the run.
    try:
        launch_dashboard(get_manager())
    except Exception as e:
        logger.warning(f"Dashboard launch skipped: {e}")

    # Fail-early save-tag dedup guards: hard-stop before any expensive work when an
    # explicitly-provided --save-tag collides with a previous run's artifacts/DB rows
    # (resumable-run manifests exempt same-tag retries), and check the HF repo for a
    # tag collision when --hf-upload is set. --force-tag overrides.
    enforce_tag_guards(args)

    if args.command == "train":
        train_command()
    elif args.command == "inference":
        inference_command()
    else:
        # Print help message & exit if no valid command provided
        parser.print_help()
        logger.error("Invalid CLI command received")
        logger.error("See usage")
        sys.exit(1)


if __name__ == "__main__":
    main()
