"""
Persisted training-run state for fault-tolerant resume.

A TrainingRunState manifest lives at {output_path}/run_state_{save_tag}.json and carries
everything needed to resume where the previous attempt died, whether retrying in-process or
re-running the same command with --load-tag {full-tag}:

- run_start_time: wall clock of attempt 1. TrainingPipeline.__init__ seeds self.start_time
  from it, so every DB query/plot spans the whole run rather than just the current attempt.
- completed_rounds: beta-VAE rounds whose checkpoint was saved; resume starts at max + 1.
- checkpoint_digests: SHA-256 digests of this run's saved round and final encoder/decoder pairs.
- stages_done / stages_failed: drive the stage machine in order: vae_rounds, vae_plots,
  rf_train, final_save, rf_plots, then optional hf_upload. Saving before RF plots keeps
  expensive diagnostics from delaying the models and config. Done stages are skipped, and
  failed non-critical stages are retried on the next run and force a nonzero exit if unresolved.

Writes are atomic (tmp -> os.replace, mirroring round_data's .done manifest protocol) so a
crash mid-write can never leave a truncated manifest — the file is either the previous state
or the new one.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import re
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field

from aetherscan.config import LEGACY_NORMALIZATION, LEGACY_PROPOSAL, RandomForestConfig
from aetherscan.receiver_bands import RECEIVER_BANDS

logger = logging.getLogger(__name__)

# Ordered stage names for run_training_pipeline's stage machine.
STAGE_VAE_ROUNDS = "vae_rounds"
STAGE_VAE_PLOTS = "vae_plots"
STAGE_RF_TRAIN = "rf_train"
STAGE_FINAL_SAVE = "final_save"
STAGE_RF_PLOTS = "rf_plots"
STAGE_HF_UPLOAD = "hf_upload"  # Opt-in (config.hf.upload_after_training); non-critical
TRAINING_STAGES = (
    STAGE_VAE_ROUNDS,
    STAGE_VAE_PLOTS,
    STAGE_RF_TRAIN,
    STAGE_FINAL_SAVE,
    STAGE_RF_PLOTS,
    STAGE_HF_UPLOAD,
)


def run_state_path(output_path: str, tag: str) -> str:
    """Manifest location for one training run: {output_path}/run_state_{save_tag}.json."""
    return os.path.join(output_path, f"run_state_{tag}.json")


# Config sections excluded from a run's fingerprint: pure infra/runtime (db, manager, monitor,
# logger), resume-control (checkpoint), environment paths, the inference config, and the HF
# upload config — none of which change the training result, so a change to any of them must NOT
# cause a mismatch. In particular, toggling --hf-upload or changing its repo/revision must never
# be read as training drift.
_FINGERPRINT_EXCLUDE_SECTIONS = frozenset(
    {"db", "manager", "monitor", "logger", "inference", "paths", "checkpoint", "hf"}
)
# Retry and SHAP time limits only control the retry loop and the plot stage.
_FINGERPRINT_EXCLUDE_TRAINING_KEYS = frozenset(
    {"max_retries", "retry_delay", "shap_time_budget_minutes"}
)
_NORMALIZATION_DATA_KEYS = frozenset({"normalization", "normalization_version"})
_RF_OUTPUT_KEYS = frozenset(
    {"latent_variant", "active_dims", "calibration_active", "calibration_method"}
)
_V2_TRAINING_KEYS = frozenset(
    {
        "generator",
        "hit_fraction",
        "partition_period",
        "v2_snr_min_initial",
        "v2_snr_min_final",
        "injection_spec",
    }
)


def _normalization_fingerprint_fields(data: dict) -> dict:
    mode = data.get("normalization", LEGACY_NORMALIZATION)
    if mode == LEGACY_NORMALIZATION:
        return {}
    return {"normalization": mode, "normalization_version": data.get("normalization_version", 1)}


def _training_config_sections(config_dict: dict) -> dict:
    """Select training sections and canonicalize the RF outputs and unseeded RF seed."""
    sections = {
        section: values
        for section, values in config_dict.items()
        if section not in _FINGERPRINT_EXCLUDE_SECTIONS
    }
    if isinstance(rf := sections.get("rf"), dict):
        defaults = RandomForestConfig()
        sections["rf"] = {
            key: getattr(defaults, key) if key in _RF_OUTPUT_KEYS else value
            for key, value in rf.items()
        }
    reproducibility = sections.get("reproducibility")
    if (
        isinstance(reproducibility, dict)
        and "derived_rf_seed" in reproducibility
        and reproducibility.get("seed") is None
        and (not isinstance(rf, dict) or rf.get("seed") is None)
    ):
        sections["reproducibility"] = {**reproducibility, "derived_rf_seed": None}
    return sections


def training_config_snapshot(config_dict: dict) -> dict:
    """Record full training sections in JSON types for future relaunches."""
    return json.loads(
        json.dumps(_training_config_sections(config_dict), sort_keys=True, default=str)
    )


def fingerprint_view(config_dict: dict) -> dict:
    """Select the settings that contribute to the training fingerprint."""
    relevant = _training_config_sections(config_dict)
    training = relevant.get("training")
    is_v2 = isinstance(training, dict) and training.get("generator") == "v2"
    if isinstance(training, dict):
        excluded = _FINGERPRINT_EXCLUDE_TRAINING_KEYS
        if not is_v2:
            excluded |= _V2_TRAINING_KEYS
        relevant["training"] = {k: v for k, v in training.items() if k not in excluded}
    data = relevant.get("data")
    if isinstance(data, dict):
        relevant["data"] = {
            **{
                k: v
                for k, v in data.items()
                if k not in _NORMALIZATION_DATA_KEYS and k != "background_dir"
            },
            **_normalization_fingerprint_fields(data),
        }
    return relevant


def config_fingerprint(config_dict: dict) -> str:
    """Stable hash of the training-result-affecting config from Config.to_dict()."""
    canonical = json.dumps(fingerprint_view(config_dict), sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()


class _MissingConfigValue:
    def __repr__(self) -> str:
        return "(not set)"


_MISSING_CONFIG_VALUE = _MissingConfigValue()


def config_differences(recorded: dict, current: dict) -> list[tuple[str, object, object]]:
    """Report the differing dotted keys in the same JSON view used for hashing."""

    def flatten(
        value: object, path: tuple[str | int, ...] = ()
    ) -> Iterator[tuple[tuple[str | int, ...], object]]:
        if isinstance(value, dict) and (value or not path):
            for key, item in value.items():
                yield from flatten(item, (*path, key))
        elif isinstance(value, list) and value:
            for index, item in enumerate(value):
                yield from flatten(item, (*path, index))
        else:
            yield path, value

    def dotted(path: tuple[str | int, ...]) -> str:
        return "".join(f"[{key}]" if isinstance(key, int) else f".{key}" for key in path)[1:]

    def value_at_path(value: object, path: tuple[str | int, ...]) -> object:
        for key in path:
            in_mapping = isinstance(value, dict) and key in value
            in_list = isinstance(key, int) and isinstance(value, list) and key < len(value)
            if not (in_mapping or in_list):
                return _MISSING_CONFIG_VALUE
            value = value[key]
        return value

    views = []
    for config in (recorded, current):
        canonical = json.dumps(fingerprint_view(config), sort_keys=True, default=str)
        views.append(dict(flatten(json.loads(canonical))))
    previous, launch = views
    previous_full, launch_full = map(training_config_snapshot, (recorded, current))
    differences = []
    for path in sorted(previous.keys() | launch.keys(), key=dotted):
        old = previous[path] if path in previous else value_at_path(previous_full, path)
        new = launch[path] if path in launch else value_at_path(launch_full, path)
        # JSON distinguishes values that Python considers equal, such as 1 and 1.0.
        if (
            old is _MISSING_CONFIG_VALUE
            or new is _MISSING_CONFIG_VALUE
            or json.dumps(old) != json.dumps(new)
        ):
            differences.append((dotted(path), old, new))
    return differences


# Inference-result-affecting config for inference_config_fingerprint(). We DENYLIST the inference
# keys that don't change per-cadence results (I/O paths, scheduling, retry knobs, and viz/debug
# toggles) rather than allowlisting the ones that do — a denylist can only over-invalidate (force a
# harmless re-inference), never under-invalidate (the actual stale-reuse footgun). The data section
# is the reverse: it is mostly training params, so we ALLOWLIST the fields that drive stamp
# extraction and the encoder input. Encoder batch shape can change low-order bits,
# so per_replica_batch_size is part of the inference fingerprint.
_INFERENCE_FINGERPRINT_EXCLUDE_INFERENCE_KEYS = frozenset(
    {
        "config_path",  # source-config file path, not a result input
        "coarse_channel_log_interval",  # progress-logging chunk size only (inert)
        "bandpass_debug_plot",  # opt-in debug artifact
        "preprocess_output_dir",  # where stamps are written (folded into npy_path, not values)
        "inference_viz_enabled",  # viz toggle
        "inference_viz_scope",  # viz only (#301)
        "stamp_gallery_top_k",  # viz only
        "max_candidate_plots",  # viz only
        "max_retries",  # retry loop only
        "retry_delay",  # retry loop only
        "prefetch_depth",  # scheduling only; per-cadence results are depth-invariant (#298 N2)
        # Stamp-cache retention only (#302): deletes already-scored artifacts, never
        # changes what a cadence scores. MUST stay excluded — as a new inference key it
        # would otherwise enter BOTH fingerprints, staling every 'inferred' resume row
        # and renaming every ED cache directory on upgrade.
        "prune_stamps",
        # Report-time only (#395): filters the run tallies and Slack candidate uploads,
        # never what a cadence scores or which rows land in inference_results. Same
        # MUST-stay-excluded reasoning as prune_stamps above.
        "report_exclude_frequency_ranges",
    }
)
_PREPROCESSING_FINGERPRINT_DATA_KEYS = frozenset(
    {"downsample_factor", "width_bin", "num_observations", "time_bins"}
)
_INFERENCE_SAVED_CONFIG_DATA_KEYS = _PREPROCESSING_FINGERPRINT_DATA_KEYS | _NORMALIZATION_DATA_KEYS
# Scoring/model keys excluded ON TOP of the inference denylist for the PREPROCESSING
# fingerprint (#298 I3): energy detection is deterministic given (csv files, h5 files, ED
# config), so a changed encoder/RF/threshold must REUSE stamps — that is the whole point of
# the fingerprint-scoped stamp cache. Everything else in the inference section (cadence
# grouping columns, channelization, bandpass method/taps, detection windows/threshold, stamp
# geometry, overlap, the downsample toggle) stays IN the hash. This too is a DENYLIST, never
# an ED-key allowlist: an allowlist that missed a key (say coarse_channel_width) would
# silently REUSE WRONG STAMPS when that key changes; a denylist can only over-invalidate.
_PREPROCESSING_FINGERPRINT_EXTRA_EXCLUDE_KEYS = frozenset(
    {
        "encoder_path",
        "rf_path",
        "per_replica_batch_size",
        "classification_threshold",
        "decision_score",
        "screening_threshold",
        "mc_draws",
        "reference_cloud_size",
    }
)


# Cached stamps and completed manifest rows must both be reconsidered when the set of
# admissible grids or coarse widths changes, even if the inference config is identical.
_CADENCE_GRID_POLICY_VERSION = 4


def _inference_fingerprint_fields(inference: dict, excluded: frozenset[str]) -> dict:
    fields = {
        key: value
        for key, value in inference.items()
        if key not in excluded
        and (key != "proposal" or value != LEGACY_PROPOSAL)
        and (key != "skip_receiver_regions" or value)
    }
    if "skip_receiver_regions" in fields:
        # NOTE: with the setting on, the receiver table decides what is searched, so a
        # revised table is a changed run: its cached stamps and its completed manifest rows
        # are not reused. With the setting off the table plays no part and is not hashed.
        fields["receiver_bands_table"] = RECEIVER_BANDS
    return fields


def preprocessing_config_fingerprint(config_dict: dict) -> str:
    """
    Stable hash of the PREPROCESSING-result-affecting config — everything that changes what
    energy detection writes into a stamp .npy (#298 I3). Keys the default stamp cache
    directory ({data_path}/cache/stamps/ed_<hash12>/, #412), is persisted into each
    cadence's metadata JSON as ed_config_fingerprint, and is verified by the resume
    guard — so runs sharing an ED config share stamps, and any ED-config change lands in a
    different directory by construction.
    """
    inference = config_dict.get("inference") or {}
    data = config_dict.get("data") or {}
    excluded = (
        _INFERENCE_FINGERPRINT_EXCLUDE_INFERENCE_KEYS
        | _PREPROCESSING_FINGERPRINT_EXTRA_EXCLUDE_KEYS
    )
    relevant = {
        "cadence_grid_policy_version": _CADENCE_GRID_POLICY_VERSION,
        "inference": _inference_fingerprint_fields(inference, excluded),
        "data": {k: data[k] for k in _PREPROCESSING_FINGERPRINT_DATA_KEYS if k in data},
    }
    canonical = json.dumps(relevant, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()


def inference_config_fingerprint(config_dict: dict) -> str:
    """
    Stable hash of the inference-result-affecting config (from Config.to_dict()) — the inference
    counterpart of config_fingerprint. Used to detect that inference was re-run under a reused
    --save-tag with a changed config so a stale 'inferred' manifest row is not silently reused as
    a skip. Covers the inference section minus non-result knobs (see the denylist above) plus the
    data-section geometry and model input normalization, the runtime
    reproducibility settings, and the inference seeding scheme version.
    """
    # NOTE: Keep the CLI help path free of NumPy imports.
    from aetherscan.seeding import INFERENCE_SEED_VERSION  # noqa: PLC0415

    inference = config_dict.get("inference") or {}
    data = config_dict.get("data") or {}
    reproducibility = config_dict.get("reproducibility") or {}
    relevant = {
        "cadence_grid_policy_version": _CADENCE_GRID_POLICY_VERSION,
        "seed_scheme_version": INFERENCE_SEED_VERSION,
        "reproducibility": {
            key: reproducibility[key]
            for key in ("seed", "tf_deterministic_ops")
            if key in reproducibility
        },
        "inference": _inference_fingerprint_fields(
            inference, _INFERENCE_FINGERPRINT_EXCLUDE_INFERENCE_KEYS
        ),
        "data": {
            **{k: data[k] for k in _PREPROCESSING_FINGERPRINT_DATA_KEYS if k in data},
            **_normalization_fingerprint_fields(data),
        },
    }
    canonical = json.dumps(relevant, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()


@dataclass
class TrainingRunState:
    """Persisted state of one training run (identified by its save tag) across attempts."""

    tag: str
    run_start_time: float  # Wall clock of attempt 1 — used by ALL DB queries/plots
    attempt: int = 1  # Incremented per retry (each TrainingPipeline rebuild)
    config_fingerprint: str = ""  # Hash of the result-affecting config (config_fingerprint())
    completed_rounds: list[int] = field(default_factory=list)
    stages_done: list[str] = field(default_factory=list)
    stages_failed: list[str] = field(default_factory=list)
    run_config: dict | None = None
    checkpoint_digests: dict[str, dict[str, str]] = field(default_factory=dict)

    def is_stage_done(self, stage: str) -> bool:
        return stage in self.stages_done

    def is_unfinished(self, *, upload_enabled: bool) -> bool:
        """A stage required by this launch is incomplete, or a recorded failure is pending."""
        return bool(self.stages_failed) or any(
            not self.is_stage_done(stage)
            for stage in TRAINING_STAGES
            if upload_enabled or stage != STAGE_HF_UPLOAD
        )

    def mark_stage_done(self, stage: str) -> None:
        """Record a stage success; a previously recorded failure of the same stage is cleared."""
        if stage not in self.stages_done:
            self.stages_done.append(stage)
        if stage in self.stages_failed:
            self.stages_failed.remove(stage)

    def invalidate_from(self, stage: str) -> list[str]:
        """Clear and return successes from this stage onward, preserving failures."""
        affected_stages = TRAINING_STAGES[TRAINING_STAGES.index(stage) :]
        invalidated = [affected for affected in affected_stages if self.is_stage_done(affected)]
        if invalidated:
            self.stages_done[:] = [done for done in self.stages_done if done not in invalidated]
        if STAGE_FINAL_SAVE in affected_stages:
            self.checkpoint_digests.pop("final", None)
        return invalidated

    def record_stage_failure(self, stage: str) -> None:
        """Record a non-critical stage failure; not in stages_done, so relaunches retry it."""
        if stage not in self.stages_failed:
            self.stages_failed.append(stage)

    def clear_stage_failure(self, stage: str) -> None:
        """Drop a recorded failure without marking the stage done — used when the user opts
        out of an optional stage (e.g. re-running without --hf-upload) so a stale failure
        can't force a nonzero exit forever."""
        if stage in self.stages_failed:
            self.stages_failed.remove(stage)

    def mark_round_completed(self, round_number: int) -> None:
        if round_number not in self.completed_rounds:
            self.completed_rounds.append(round_number)
            self.completed_rounds.sort()

    @property
    def resume_round(self) -> int:
        """1-based round the beta-VAE loop should (re)start from."""
        return max(self.completed_rounds) + 1 if self.completed_rounds else 1


def save_run_state(state: TrainingRunState, path: str) -> None:
    """Persist the manifest atomically (tmp -> os.replace): a crash mid-write leaves either
    the previous manifest or the new one, never a truncated file."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = path + ".tmp"
    try:
        payload = asdict(state)
        if state.run_config is None:
            del payload["run_config"]
        with open(tmp_path, "w") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp_path, path)
    except Exception:
        with contextlib.suppress(OSError):
            os.remove(tmp_path)
        raise


def load_run_state(path: str) -> TrainingRunState | None:
    """Load a persisted manifest; returns None when the file is missing or unreadable
    (a corrupt manifest downgrades to a fresh run rather than blocking training)."""
    if not os.path.isfile(path):
        return None
    try:
        with open(path) as f:
            payload = json.load(f)
        run_config = payload.get("run_config")
        if not isinstance(run_config, dict) or not all(
            isinstance(section, dict) for section in run_config.values()
        ):
            if run_config is not None:
                logger.warning(
                    f"Run state at {path} has a damaged run_config — using the fingerprint only"
                )
            run_config = None
        recorded_digests = payload.get("checkpoint_digests", {})
        checkpoint_digests = {}
        if isinstance(recorded_digests, dict):
            checkpoint_digests = {
                key: pair
                for key, pair in recorded_digests.items()
                if (key == "final" or re.fullmatch(r"round_[0-9]{2,}", key))
                and isinstance(pair, dict)
                and pair.keys() == {"encoder", "decoder"}
                and all(
                    isinstance(digest, str) and re.fullmatch(r"[0-9a-fA-F]{64}", digest)
                    for digest in pair.values()
                )
            }
            dropped = len(recorded_digests) - len(checkpoint_digests)
            if dropped:
                entries = "entry" if dropped == 1 else "entries"
                logger.warning(
                    f"Run state at {path} dropped {dropped} damaged checkpoint digest {entries}."
                )
        else:
            logger.warning(
                f"Run state at {path} has an invalid checkpoint_digests record — ignoring it."
            )
        return TrainingRunState(
            tag=str(payload["tag"]),
            run_start_time=float(payload["run_start_time"]),
            attempt=int(payload.get("attempt", 1)),
            config_fingerprint=str(payload.get("config_fingerprint", "")),
            completed_rounds=sorted(int(r) for r in payload.get("completed_rounds", [])),
            stages_done=[str(s) for s in payload.get("stages_done", [])],
            stages_failed=[str(s) for s in payload.get("stages_failed", [])],
            run_config=run_config,
            checkpoint_digests=checkpoint_digests,
        )
    except KeyError as e:
        logger.warning(
            f"Run state at {path} is missing required field {e} — treating as a fresh run"
        )
        return None
    except Exception as e:
        logger.warning(f"Failed to load run state from {path}: {e} — treating as a fresh run")
        return None
