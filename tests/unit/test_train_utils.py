# NOTE: come back to this later

"""Unit tests for aetherscan.train pure-logic helpers: checkpoint tag resolution, curriculum
schedules, directory archiving, encoder-trained heuristics, the val-AUC quality floor, SHAP
output normalization, the SHAP disk-cache consistency guards (#359) and input fingerprint
(#414), the rf_train dataset producer-await/fallback composition (_obtain_rf_dataset), the
rf_plots overlap coordinator (plot_rf_diagnostics), and the training stage machine
(skip-if-done / record-failure semantics against a stub pipeline)."""

from __future__ import annotations

import errno
import hashlib
import json
import logging
import math
import os
import pickle
import sqlite3
import sys
import threading
import types
from concurrent.futures.process import BrokenProcessPool
from contextlib import closing, contextmanager, nullcontext
from functools import partial
from pathlib import Path
from unittest.mock import Mock

import joblib
import numpy as np
import pytest
from sklearn.isotonic import IsotonicRegression

from aetherscan import cli, data_generation, main, owned_tmp, seeding, shap_parallel, train
from aetherscan.config import RandomForestConfig, get_config
from aetherscan.db import get_db, get_machine_name
from aetherscan.db.db import Database, DatabaseWriteError
from aetherscan.display_tag import display_tag
from aetherscan.latent_variants import probability_calibrator_problem
from aetherscan.manager.manager import ResourceManager, ShutdownRequested
from aetherscan.normalization import normalize
from aetherscan.round_data import RoundDataPaths, load_round_arrays, validate_done_manifest
from aetherscan.run_state import (
    STAGE_FINAL_SAVE,
    STAGE_HF_UPLOAD,
    STAGE_RF_PLOTS,
    STAGE_RF_TRAIN,
    STAGE_VAE_PLOTS,
    STAGE_VAE_ROUNDS,
    TRAINING_STAGES,
    TrainingRunState,
    config_fingerprint,
    load_run_state,
    run_state_path,
    save_run_state,
    training_config_snapshot,
)
from aetherscan.train import (
    ResumeRefusedError,
    TrainingPipeline,
    _execute_training_stages,
    _file_digest,
    _resolve_load_tag,
    _shap_cache_consistent,
    _shap_content_fingerprint,
    _shap_input_fingerprint,
    archive_directory,
    build_epoch_history,
    check_encoder_trained,
    check_posterior_collapse,
    check_screening_threshold,
    check_val_auc_floor,
    compute_expected_std,
)


def _touch_pair(checkpoints_dir, tag):
    """Create a matching encoder/decoder checkpoint pair for `tag`, named exactly as save_models
    lands them on disk: the display tag ({command}_{machine}_{datetime}) for a resolved run tag,
    else `tag` unchanged (round_XX / final / non-run-tags pass through). _resolve_load_tag /
    _model_pair_exists reconstruct the same name from the plain tag on this host."""
    os.makedirs(checkpoints_dir, exist_ok=True)
    fname_tag = display_tag(tag, get_machine_name())
    for prefix in ("vae_encoder", "vae_decoder"):
        with open(os.path.join(checkpoints_dir, f"{prefix}_{fname_tag}.keras"), "w") as f:
            f.write("stub")


class TestResolveLoadTag:
    """The load_models() tag decision (issue #142): an explicit missing tag must fail loud
    instead of silently substituting the latest tag present in base_dir."""

    def test_explicit_existing_tag_returned(self, tmp_path):
        _touch_pair(tmp_path, "round_03")
        assert _resolve_load_tag(str(tmp_path), "round_03") == "round_03"

    def test_explicit_missing_tag_raises_instead_of_falling_back(self, tmp_path):
        # The old fallback would have loaded the stale test_v27 model and reported success.
        _touch_pair(tmp_path, "test_v27")
        with pytest.raises(FileNotFoundError, match="round_01"):
            _resolve_load_tag(str(tmp_path), "round_01")

    def test_missing_round_tag_message_hints_checkpoints(self, tmp_path):
        # The per-round-checkpoint hint is relevant only for a round_XX tag.
        _touch_pair(tmp_path, "test_v27")
        with pytest.raises(FileNotFoundError, match="--load-dir checkpoints"):
            _resolve_load_tag(str(tmp_path), "round_01")

    def test_missing_non_round_tag_message_omits_checkpoints_hint(self, tmp_path):
        # For a non-round explicit tag (e.g. a typo'd full run tag) the checkpoints hint is a
        # red herring and must not appear.
        _touch_pair(tmp_path, "train_20260101_120000")
        with pytest.raises(FileNotFoundError) as excinfo:
            _resolve_load_tag(str(tmp_path), "train_20260101_130000")
        assert "--load-dir checkpoints" not in str(excinfo.value)

    def test_default_prefers_final(self, tmp_path):
        _touch_pair(tmp_path, "final")
        _touch_pair(tmp_path, "round_09")
        assert _resolve_load_tag(str(tmp_path), None) == "final"

    def test_default_no_final_raises_loudly(self, tmp_path):
        # tag=None loads only the conventional "final" model — it never scans for the "latest"
        # tag present (which could be a stale, unrelated run's model). No "final" → fail loudly.
        _touch_pair(tmp_path, "round_02")
        _touch_pair(tmp_path, "train_20260101_120000")
        with pytest.raises(FileNotFoundError, match="final"):
            _resolve_load_tag(str(tmp_path), None)

    def test_default_empty_dir_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            _resolve_load_tag(str(tmp_path), None)


class TestDisplayTagFilenameInvariant:
    """The join-key guarantee behind the display-tag refactor: save_models writes the model pair
    under the DISPLAY-tagged filename ({command}_{machine}_{datetime}), and the resume/load path
    (_model_pair_exists -> _resolve_load_tag) reconstructs that same name from the plain DB tag +
    this host. So a resume on the writing host locates its own artifacts, while the plain-tagged
    name another host would leave is deliberately NOT accepted (the display tag is f(DB tag,
    local machine); the DB tag alone no longer locates the file)."""

    def test_reader_reconstructs_the_writers_display_name(self, tmp_path):
        tag = "train_20260731_182011"  # a real {command}_{datetime} run tag
        # Writer side: exactly what save_models(tag) lands on disk this host.
        _touch_pair(str(tmp_path), tag)
        expected = os.path.join(
            str(tmp_path), f"vae_encoder_{display_tag(tag, get_machine_name())}.keras"
        )
        assert os.path.exists(expected)
        assert get_machine_name() in os.path.basename(expected)  # the machine token is present
        # Reader side: derives the same display name, then adopts the plain DB tag for identity.
        assert _resolve_load_tag(str(tmp_path), tag) == tag

    def test_plain_tagged_pair_is_not_accepted_for_a_run_tag(self, tmp_path):
        # A plain {command}_{datetime} pair (no machine token — e.g. copied from another host, or
        # a pre-refactor write) must NOT satisfy the display-tag reader on this host.
        tag = "train_20260731_182011"
        for prefix in ("vae_encoder", "vae_decoder"):
            with open(os.path.join(str(tmp_path), f"{prefix}_{tag}.keras"), "w") as f:
                f.write("stub")
        with pytest.raises(FileNotFoundError):
            _resolve_load_tag(str(tmp_path), tag)


class TestTrainingPlotsDir:
    """_training_plots_dir centralizes this run's plots base:
    {output_path}/plots/training/{save_tag}[/subdir]."""

    def _pipeline(self, tag):
        pipeline = TrainingPipeline.__new__(TrainingPipeline)
        pipeline.config = get_config()
        pipeline.config.checkpoint.save_tag = tag
        return pipeline

    def test_base_dir(self):
        pipeline = self._pipeline("run_a")
        assert pipeline._training_plots_dir() == os.path.join(
            pipeline.config.output_path, "plots", "training", "run_a"
        )

    def test_subdir(self):
        pipeline = self._pipeline("run_a")
        assert pipeline._training_plots_dir("checkpoints") == os.path.join(
            pipeline.config.output_path, "plots", "training", "run_a", "checkpoints"
        )


class TestResumeInPlace:
    """Resume-in-place (--load-tag {full} == save_tag) is a continuation of the same run, not a
    user override: _init_run_state must let the manifest's completed_rounds drive _start_round (so
    the round-checkpoint resume fallback is reachable) instead of resetting it to 1 and wiping the
    manifest."""

    def test_manifest_rounds_drive_start_round(self, tmp_path):
        config = get_config()
        config.output_path = str(tmp_path)
        tag = "train_20260101_120000"
        config.checkpoint.save_tag = tag
        config.checkpoint.load_tag = tag  # resume-in-place: the full load-tag was adopted
        config.checkpoint.load_dir = None
        config.checkpoint.start_round = 1  # the default — must NOT clobber the manifest

        # Manifest for THIS tag: rounds 1-3 done, VAE unfinished; fingerprint matches the config.
        state = TrainingRunState(
            tag=tag,
            run_start_time=123.0,
            config_fingerprint=config_fingerprint(config.to_dict()),
            completed_rounds=[1, 2, 3],
        )
        # Manifest FILENAME is display-tagged (mirrors _init_run_state); its stored `tag` stays plain.
        save_run_state(state, run_state_path(str(tmp_path), display_tag(tag, get_machine_name())))

        pipeline = TrainingPipeline.__new__(TrainingPipeline)
        pipeline.config = config
        pipeline.db = types.SimpleNamespace(mark_superseded=lambda *a, **k: True)
        pipeline._init_run_state()

        # Manifest drives resume: start at round 4 (max completed + 1); rounds are NOT wiped.
        assert pipeline._start_round == 4
        assert pipeline.run_state.completed_rounds == [1, 2, 3]


class TestResumeLoadPlan:
    """Decide what to load from a persisted manifest without building a TF graph."""

    def _pipeline(
        self, tmp_path, *, load_tag, completed_rounds=None, stages_done=(), final_on_disk=False
    ):
        config = get_config()
        config.model_path = str(tmp_path)
        config.checkpoint.load_tag = load_tag
        config.checkpoint.load_dir = None
        tag = "train_20260101_120000"
        config.checkpoint.save_tag = tag
        if final_on_disk:
            _touch_pair(str(tmp_path), tag)
        if completed_rounds is not None:
            save_run_state(
                TrainingRunState(
                    tag=tag,
                    run_start_time=1.0,
                    config_fingerprint=config_fingerprint(config.to_dict()),
                    completed_rounds=completed_rounds,
                    stages_done=list(stages_done),
                ),
                run_state_path(config.output_path, display_tag(tag, get_machine_name())),
            )
        pipeline = TrainingPipeline.__new__(TrainingPipeline)
        pipeline.config = config
        pipeline.db = Mock()
        return pipeline

    def test_resume_in_place_no_final_falls_back_to_last_round(self, tmp_path):
        pipeline = self._pipeline(
            tmp_path, load_tag="train_20260101_120000", completed_rounds=[1, 2, 3]
        )
        assert pipeline._init_run_state() == ("round_03", "checkpoints")

    def test_resume_in_place_with_final_still_requires_own_manifest(self, tmp_path):
        tag = "train_20260101_120000"
        pipeline = self._pipeline(tmp_path, load_tag=tag, final_on_disk=True)
        with pytest.raises(ResumeRefusedError, match="Cannot resume run"):
            pipeline._init_run_state()

    def test_resume_in_place_with_final_loads_final(self, tmp_path):
        tag = "train_20260101_120000"
        pipeline = self._pipeline(tmp_path, load_tag=tag, completed_rounds=[1], final_on_disk=True)
        assert pipeline._init_run_state() == (tag, None)

    def test_seeded_resume_without_final_weights_preserves_artifacts(
        self, tmp_path, round_pipeline
    ):
        tag = "train_20260101_120000"
        pipeline = self._pipeline(
            tmp_path, load_tag=tag, completed_rounds=[], stages_done=[STAGE_VAE_ROUNDS]
        )
        config = pipeline.config
        # --start-round 2 with no completed round: master took its "start round > 1" branch
        # here and loaded round_01 from checkpoints/, which is shared between runs, as "this
        # run's last completed round". The refusal must come first and leave the pair alone.
        config.checkpoint.start_round = 2
        file_tag = display_tag(tag, get_machine_name())
        round_dir = Path(config.training.round_data_dir) / file_tag / "round_01"
        plots = Path(config.output_path) / "plots" / "training" / file_tag / "checkpoints"
        checkpoint_dir = Path(config.model_path) / "checkpoints"
        for directory, filename in (
            (round_dir, "data.npy"),
            (plots, "loss_round_01.png"),
            (checkpoint_dir, "vae_encoder_round_02.keras"),
        ):
            directory.mkdir(parents=True)
            (directory / filename).write_bytes(b"previous output")
        before = _snapshot_tree(tmp_path)

        with pytest.raises(ResumeRefusedError) as refused:
            round_pipeline()

        message = str(refused.value)
        assert (
            "the VAE stage is recorded as done, and the run has no completed round "
            "or final weights of its own."
        ) in message
        assert (
            "start a new run with the same explicit checkpoint options "
            "(--load-dir checkpoints --load-tag round_XX)."
        ) in message
        assert run_state_path(config.output_path, file_tag) in message
        assert _snapshot_tree(tmp_path) == before

    def test_seeded_resume_with_final_weights_loads_final(self, tmp_path):
        tag = "train_20260101_120000"
        pipeline = self._pipeline(
            tmp_path,
            load_tag=tag,
            completed_rounds=[],
            stages_done=[STAGE_VAE_ROUNDS],
            final_on_disk=True,
        )
        pipeline.config.checkpoint.start_round = 2

        assert pipeline._init_run_state() == (tag, None)
        assert pipeline._start_round == 2
        assert pipeline.run_state.is_stage_done(STAGE_VAE_ROUNDS)

    def test_resume_in_place_with_empty_manifest_ignores_final_weights(self, tmp_path, caplog):
        tag = "train_20260101_120000"
        pipeline = self._pipeline(tmp_path, load_tag=tag, completed_rounds=[], final_on_disk=True)

        with caplog.at_level(logging.INFO, logger="aetherscan.train"):
            plan = pipeline._init_run_state()

        assert plan is None
        assert pipeline._start_round == 1
        assert (
            "aetherscan.train",
            logging.INFO,
            f"Resuming run {tag!r} in place, starting round 1 with fresh weights",
        ) in caplog.record_tuples

    def test_fresh_run_returns_none(self, tmp_path):
        pipeline = self._pipeline(tmp_path, load_tag=None)
        assert pipeline._init_run_state() is None

    @pytest.mark.parametrize("change", ["refuse", "restart", "match"])
    def test_hash_only_manifest(self, tmp_path, change, caplog):
        tag = "train_20260101_120000"
        pipeline = self._pipeline(tmp_path, load_tag=tag, completed_rounds=[1])
        config = pipeline.config
        path = Path(run_state_path(config.output_path, display_tag(tag, get_machine_name())))
        payload = json.loads(path.read_text())
        payload.pop("run_config", None)
        path.write_text(json.dumps(payload))
        before = path.read_bytes()
        if change != "match":
            config.beta_vae.latent_dim += 1
        config.checkpoint.restart_tag = change == "restart"

        if change == "refuse":
            with pytest.raises(ResumeRefusedError, match="holds no readable record") as refused:
                pipeline._init_run_state()
            assert (
                "This manifest holds no readable record of its configuration (it predates the "
                "record, or the record is damaged), so the differing options cannot be named. "
                "Compare the command lines."
            ) in str(refused.value)
            assert path.read_bytes() == before
            pipeline.db.mark_superseded.assert_not_called()
        elif change == "restart":
            with caplog.at_level(logging.WARNING, logger="aetherscan.train"):
                assert pipeline._init_run_state() is None
            assert load_run_state(str(path)).attempt == 1
            assert "differing options cannot be named" in caplog.text
        else:
            assert pipeline._init_run_state() == ("round_01", "checkpoints")
            state = load_run_state(str(path))
            assert state.attempt == 2
            assert state.run_config["beta_vae"]["latent_dim"] == config.beta_vae.latent_dim

    @pytest.mark.parametrize("restart", [False, True])
    def test_retry_after_rf_sweep_keeps_progress(self, tmp_path, restart):
        pipeline = self._pipeline(tmp_path, load_tag=None)
        pipeline.config.checkpoint.restart_tag = restart
        pipeline._init_run_state()
        state = pipeline.run_state
        state.completed_rounds = [1, 2]
        state.stages_done = [STAGE_VAE_ROUNDS, STAGE_VAE_PLOTS, STAGE_RF_TRAIN]
        pipeline._persist_run_state()
        outputs = {
            "latent_variant": "z_mean",
            "active_dims": [0, 2],
            "calibration_active": True,
            "calibration_method": "isotonic",
        }
        for key, value in outputs.items():
            setattr(pipeline.config.rf, key, value)
        current = pipeline.config.to_dict()
        pipeline.db.mark_superseded.reset_mock()

        assert pipeline._init_run_state() == ("round_02", "checkpoints")
        resumed = pipeline.run_state
        assert resumed.attempt == 2
        assert resumed.completed_rounds == state.completed_rounds
        assert resumed.stages_done == state.stages_done
        assert resumed.run_config == state.run_config
        assert resumed.config_fingerprint == config_fingerprint(current) == state.config_fingerprint
        defaults = RandomForestConfig()
        rf_snapshot = training_config_snapshot(current)["rf"]
        assert {key: rf_snapshot[key] for key in outputs} == {
            key: getattr(defaults, key) for key in outputs
        }
        assert {key: getattr(pipeline.config.rf, key) for key in outputs} == outputs
        assert {call.kwargs["round_ge"] for call in pipeline.db.mark_superseded.call_args_list} == {
            3
        }

    @pytest.mark.parametrize("restart", [False, True])
    def test_unseeded_retry_keeps_progress(self, tmp_path, monkeypatch, restart):
        pipeline = self._pipeline(tmp_path, load_tag=None)
        pipeline.config.reproducibility.seed = None
        pipeline.config.checkpoint.restart_tag = restart
        monkeypatch.setattr(seeding, "derive_seed", Mock(side_effect=[101, 102]))
        pipeline._init_run_state()
        pipeline.run_state.completed_rounds = [1, 2]
        pipeline.run_state.stages_done = [STAGE_VAE_ROUNDS]
        pipeline._persist_run_state()

        assert pipeline._init_run_state() == ("round_02", "checkpoints")
        state = load_run_state(pipeline._run_state_path)
        assert state.attempt == 2
        assert state.completed_rounds == [1, 2]
        assert state.stages_done == [STAGE_VAE_ROUNDS]

    @pytest.mark.parametrize("replica_change", [False, True])
    def test_relaunch_compares_gpu_replicas_but_ignores_allocator(
        self, tmp_path, replica_change, caplog
    ):
        pipeline = self._pipeline(tmp_path, load_tag=None)
        pipeline._init_run_state()
        old = pipeline.run_state
        config = pipeline.config
        config.checkpoint.load_tag = old.tag
        config.gpu.use_async_allocator = False
        assert config_fingerprint(config.to_dict()) != old.config_fingerprint

        if replica_change:
            config.gpu.num_replicas = 2
            with pytest.raises(ResumeRefusedError) as refused:
                pipeline._init_run_state()
            assert str(refused.value).splitlines()[1:-1] == [
                "  gpu.num_replicas: recorded None, this launch 2"
            ]
        else:
            with caplog.at_level(logging.INFO, logger="aetherscan.train"):
                assert pipeline._init_run_state() is None
            assert [line for line in caplog.messages if "runtime settings" in line] == [
                "Resuming with changed runtime settings: "
                "gpu.use_async_allocator: recorded True, this launch False"
            ]
            persisted = load_run_state(pipeline._run_state_path)
            assert persisted.attempt == 2
            assert persisted.run_config == old.run_config
            assert persisted.config_fingerprint == old.config_fingerprint

    @pytest.mark.parametrize("key", ["round_data_dir", "keep_round_data"])
    def test_relaunch_ignores_round_data_runtime_setting(self, tmp_path, monkeypatch, caplog, key):
        pipeline = self._pipeline(tmp_path, load_tag=None)
        pipeline._init_run_state()
        recorded = pipeline.run_state
        config = pipeline.config
        config.checkpoint.load_tag = recorded.tag
        old = getattr(config.training, key)
        monkeypatch.chdir(tmp_path)
        new = "new-round-data" if key == "round_data_dir" else not old
        setattr(config.training, key, new)

        with caplog.at_level(logging.INFO, logger="aetherscan.train"):
            assert pipeline._init_run_state() is None

        assert [line for line in caplog.messages if "runtime settings" in line] == [
            f"Resuming with changed runtime settings: "
            f"training.{key}: recorded {old!r}, this launch {new!r}"
        ]
        assert pipeline.run_state.attempt == 2
        assert pipeline.run_state.config_fingerprint == recorded.config_fingerprint
        assert pipeline.run_state.run_config == recorded.run_config

    @pytest.mark.parametrize(
        "key",
        [
            "shap_max_samples_summary",
            "shap_max_samples_interaction",
            "shap_top_k_features_dependence",
            "overlap_data_generation",
            "latent_viz_gif_duration_ms",
        ],
    )
    def test_relaunch_ignores_training_runtime_setting(self, tmp_path, caplog, key):
        caplog.set_level(logging.INFO, logger="aetherscan.train")
        pipeline = self._pipeline(tmp_path, load_tag=None)
        pipeline._init_run_state()
        recorded = pipeline.run_state
        pipeline.config.checkpoint.load_tag = recorded.tag
        old = getattr(pipeline.config.training, key)
        new = not old if isinstance(old, bool) else old + 1
        setattr(pipeline.config.training, key, new)

        assert pipeline._init_run_state() is None
        assert pipeline.run_state.attempt == 2
        assert pipeline.run_state.config_fingerprint == recorded.config_fingerprint
        assert [line for line in caplog.messages if "runtime settings" in line] == [
            f"Resuming with changed runtime settings: training.{key}: "
            f"recorded {old!r}, this launch {new!r}"
        ]

    @pytest.mark.parametrize(
        ("key", "new"),
        [
            ("plot_injection_subsampling_count", 50_000),
            ("plot_injection_outlier_percentile", 98.0),
            ("latent_viz_gif_max_frames", 250),
            ("latent_viz_umap_fit_max_samples", 50_000),
            ("latent_traversal_num_steps", 9),
            ("latent_traversal_max_sigma", 4.0),
            ("latent_viz_num_cadences_per_type", 480),
            ("latent_viz_step_interval", 20),
            ("latent_traversal_every_round", True),
            ("latent_viz_umap_n_neighbors", [5, 15, 30]),
            ("latent_viz_umap_min_dist", [0.0, 0.1, 0.25]),
        ],
    )
    def test_relaunch_compares_vae_plot_setting(self, tmp_path, key, new):
        pipeline = self._pipeline(tmp_path, load_tag=None)
        pipeline._init_run_state()
        pipeline.config.checkpoint.load_tag = pipeline.run_state.tag
        setattr(pipeline.config.training, key, new)

        with pytest.raises(ResumeRefusedError, match=rf"  training\.{key}(?:\[|:)"):
            pipeline._init_run_state()

        # List differences name an index, so the refusal alone cannot catch an unused
        # allowlist entry for the whole list.
        assert f"training.{key}" not in train._RESUME_RUNTIME_KEYS

    def test_the_runtime_only_settings_are_these_twelve(self):
        # Both guides list them by name and by count: a setting that joins or leaves the
        # set has to be added or removed there too.
        assert {
            "gpu.per_gpu_memory_limit_mb",
            "gpu.nccl_num_packs",
            "gpu.use_async_allocator",
            "gpu.gpu_thread_mode",
            "gpu.gpu_thread_count",
            "training.round_data_dir",
            "training.keep_round_data",
            "training.overlap_data_generation",
            "training.latent_viz_gif_duration_ms",
            "training.shap_max_samples_summary",
            "training.shap_max_samples_interaction",
            "training.shap_top_k_features_dependence",
        } == train._RESUME_RUNTIME_KEYS

    def test_restart_tag_with_equal_configuration_resumes(self, tmp_path, caplog):
        pipeline = self._pipeline(tmp_path, load_tag=None)
        pipeline._init_run_state()
        tag = pipeline.run_state.tag
        pipeline.run_state.completed_rounds = [1]
        pipeline._persist_run_state()
        args = cli.setup_argument_parser().parse_args(["train", "--load-tag", tag, "--restart-tag"])
        cli.apply_args_to_config(args)

        with caplog.at_level(logging.INFO, logger="aetherscan.train"):
            assert pipeline._init_run_state() == ("round_01", "checkpoints")

        assert pipeline.run_state.attempt == 2
        assert pipeline.run_state.completed_rounds == [1]
        assert [message for message in caplog.messages if "--restart-tag" in message] == [
            f"--restart-tag has no effect for run {tag!r}: the training configuration "
            "matches for resume."
        ]

    @pytest.mark.parametrize("repeat_mode", [False, True])
    def test_relaunch_compares_current_transform_version(self, tmp_path, monkeypatch, repeat_mode):
        pipeline = self._pipeline(tmp_path, load_tag=None)
        config = pipeline.config
        mode = "observation_robust_log"
        config.data.normalization = mode
        pipeline._init_run_state()
        old = pipeline.run_state
        config.data.normalization = "legacy_split"
        monkeypatch.setitem(cli.TRANSFORM_VERSIONS, mode, 2)
        flags = ["--normalization", mode] if repeat_mode else []
        args = cli.setup_argument_parser().parse_args(["train", "--load-tag", old.tag, *flags])
        cli.restore_run_options(args, old.run_config)
        cli.apply_args_to_config(args)

        with pytest.raises(ResumeRefusedError) as refused:
            pipeline._init_run_state()
        assert str(refused.value).splitlines()[1:-1] == [
            "  data.normalization_version: recorded 1, this launch 2"
        ]

    @pytest.mark.parametrize("recorded_v2", [False, True])
    def test_refusal_shows_generator_and_normalization_values_in_both_directions(
        self, tmp_path, recorded_v2
    ):
        pipeline = self._pipeline(tmp_path, load_tag=None)
        config = pipeline.config
        modes = [("legacy", "legacy_split"), ("v2", "observation_robust_log")]
        old_gen, old_norm = modes[recorded_v2]
        new_gen, new_norm = modes[not recorded_v2]
        config.training.generator, config.data.normalization = old_gen, old_norm
        pipeline._init_run_state()
        config.checkpoint.load_tag = pipeline.run_state.tag
        config.training.generator, config.data.normalization = new_gen, new_norm

        with pytest.raises(ResumeRefusedError) as refused:
            pipeline._init_run_state()
        assert f"  training.generator: recorded {old_gen!r}, this launch {new_gen!r}" in str(
            refused.value
        )
        assert f"  data.normalization: recorded {old_norm!r}, this launch {new_norm!r}" in str(
            refused.value
        )


@pytest.fixture
def prior_training_run(tmp_path):
    config = get_config()
    tag = "train_20260101_120000"
    file_tag = display_tag(tag, get_machine_name())
    config.checkpoint.save_tag = tag
    config.training.round_data_dir = str(tmp_path / "rounds")
    config.data.normalization = "observation_robust_log"
    path = run_state_path(config.output_path, file_tag)
    payload = {
        "tag": tag,
        "run_start_time": 1.0,
        "attempt": 4,
        "config_fingerprint": config_fingerprint(config.to_dict()),
        "completed_rounds": [1],
        "run_config": config.to_dict(),
    }
    Path(path).write_text(json.dumps(payload))
    _touch_pair(config.model_path, tag)
    args = cli.setup_argument_parser().parse_args(
        ["train", "--load-tag", tag, "--normalization", "observation_minmax_log"]
    )
    cli.apply_args_to_config(args)
    return config, tag, path


@pytest.mark.parametrize(
    ("adopts", "force"),
    [(True, False), (False, False), (True, True)],
    ids=["adopted-tag", "reused-tag", "force-tag-for-upload"],
)
def test_training_config_drift_refusal_preserves_outputs(
    tmp_path, prior_training_run, monkeypatch, adopts, force
):
    config, tag, path = prior_training_run
    config.rf.latent_variant = "z_mean"
    config.rf.active_dims = [0, 2]
    config.rf.calibration_active = True
    config.rf.calibration_method = "isotonic"
    if not adopts:
        config.checkpoint.load_tag = None
    if force:
        args = cli.setup_argument_parser().parse_args(
            ["train", "--load-tag", tag, "--hf-upload", "--force-tag"]
        )
        cli.apply_args_to_config(args)
    file_tag = display_tag(tag, get_machine_name())
    round_dir = Path(config.training.round_data_dir) / file_tag / "round_01"
    round_dir.mkdir(parents=True)
    (round_dir / "data.npy").write_bytes(b"original round data")
    _touch_pair(Path(config.model_path) / "checkpoints", "round_01")
    reap = Mock()
    db = Mock()
    monkeypatch.setattr(train, "reap_stale_producer", reap)
    monkeypatch.setattr(train, "get_db", lambda: db)
    monkeypatch.setattr(train, "seed_tensorflow", lambda *args: None)
    monkeypatch.setattr(train, "DataGenerator", Mock(side_effect=AssertionError("entered setup")))
    before = _snapshot_tree(tmp_path)

    with pytest.raises(ResumeRefusedError) as refusal:
        TrainingPipeline(background_data=None)

    assert str(refusal.value).splitlines() == [
        f"The manifest of run {tag!r} ({path}) records a different training configuration.",
        "  data.normalization: recorded 'observation_robust_log', "
        "this launch 'observation_minmax_log'",
        "Repeat the recorded options to resume, start a new run with a new --save-tag, "
        "or pass --restart-tag to start over under this tag and overwrite the earlier "
        "attempt's outputs.",
    ]
    db.mark_superseded.assert_not_called()
    reap.assert_not_called()
    assert _snapshot_tree(tmp_path) == before


@pytest.mark.parametrize("force", [False, True], ids=["restart-only", "restart-and-force"])
def test_restart_tag_restarts_and_supersedes_all_prior_rows(prior_training_run, caplog, force):
    config, tag, path = prior_training_run
    flags = ["--force-tag"] if force else []
    args = cli.setup_argument_parser().parse_args(
        ["train", "--load-tag", tag, "--restart-tag", *flags]
    )
    cli.apply_args_to_config(args)
    Database()  # Use the actual SQLite schema and synchronous write path.
    pipeline = TrainingPipeline.__new__(TrainingPipeline)
    pipeline.config = config
    pipeline.db = get_db()
    rows = {
        "training_stats": ("timestamp, model_name, stat_name, value", "1, 'vae', 'loss', 1"),
        "injection_stats": ("timestamp, stat_name, value", "1, 'snr', 1"),
        "latent_snapshots": (
            "timestamp, model_name, epoch_number, step_number, cadence_index, "
            "signal_type, latent_vector",
            "1, 'vae', 1, 1, 1, 'signal', '[]'",
        ),
    }
    with closing(sqlite3.connect(pipeline.db.db_path)) as conn:
        with conn:
            for table, (columns, values) in rows.items():
                rounds = [1, 3] if table == "latent_snapshots" else [1, 3, None]
                conn.executemany(
                    f"INSERT INTO {table} (tag, round_number, {columns}) VALUES (?, ?, {values})",
                    [(tag, number) for number in rounds] + [("another-tag", 1)],
                )

        with caplog.at_level(logging.WARNING, logger="aetherscan.train"):
            plan = pipeline._init_run_state()
        for table in rows:
            marked = conn.execute(f"SELECT tag, superseded FROM {table} ORDER BY id").fetchall()
            count = 2 if table == "latent_snapshots" else 3
            assert marked == [(tag, 1)] * count + [("another-tag", 0)]
        assert plan is None

    state = load_run_state(path)
    assert state.attempt == 1
    assert state.run_start_time > 1.0
    assert state.completed_rounds == []
    assert state.run_config["training"]["generator"] == "legacy"
    assert state.run_config["data"]["normalization"] == "observation_minmax_log"
    assert state.run_config["data"]["background_dir"] is None
    assert "checkpoint" not in state.run_config
    archive = Path(config.model_path) / "archive" / f"{display_tag(tag, get_machine_name())}_1"
    banner = "=" * 60
    assert [message.splitlines() for message in caplog.messages if message.startswith(banner)] == [
        [
            banner,
            f"The manifest of run {tag!r} ({path}) records a different training configuration.",
            "  data.normalization: recorded 'observation_robust_log', "
            "this launch 'observation_minmax_log'",
            "--restart-tag starts a fresh run under this tag and the earlier attempt's "
            "outputs will be overwritten.",
            f"Earlier model artifacts and saved config will be archived in {archive}.",
            "All rows for this tag in training_stats, injection_stats, and "
            "latent_snapshots will be superseded.",
            banner,
        ]
    ]
    assert len(list(archive.iterdir())) == 2

    # After an interruption in the replacement run, only its checkpoints can be selected.
    state.completed_rounds = [1]
    save_run_state(state, path)
    assert pipeline._init_run_state() == ("round_01", "checkpoints")


@pytest.fixture
def restart_archive(prior_training_run):
    config, tag, path = prior_training_run
    config.checkpoint.restart_tag = True
    file_tag = display_tag(tag, get_machine_name())
    model_dir = Path(config.model_path)
    artifacts = {
        f"vae_encoder_{file_tag}.keras",
        f"vae_decoder_{file_tag}.keras",
        f"random_forest_{file_tag}.joblib",
        f"rf_eval_artifacts_{file_tag}.joblib",
        f"rf_calibrator_{file_tag}.joblib",
        f"umap_obs_nn15_md0.1_{tag}.joblib",
        f"umap_obs_nn25_md0.01_{tag}.joblib",
        f"umap_cadence_nn40_md0.5_{tag}.joblib",
        *(
            f"random_forest_{file_tag}_{variant}.joblib"
            for variant in (
                "z_mean",
                "z",
                "z_aug",
                "z_mean_total_kl",
                "z_mean_obs_logvar",
                "z_mean_dim_logvar",
                "z_mean_logvar_active",
                "z_mean_logvar",
            )
        ),
    }
    for filename in artifacts:
        (model_dir / filename).write_text(filename)
    archive = model_dir / "archive" / f"{file_tag}_1"
    pipeline = TrainingPipeline.__new__(TrainingPipeline)
    pipeline.config, pipeline.db = config, Mock()
    return pipeline, Path(path), archive, artifacts


@pytest.mark.parametrize("cross_device", [False, True])
def test_restart_archives_the_tagged_model_artifacts(restart_archive, monkeypatch, cross_device):
    pipeline, path, archive, artifacts = restart_archive
    model_dir = Path(pipeline.config.model_path)
    file_tag = display_tag(pipeline.config.checkpoint.save_tag, get_machine_name())
    other_files = [
        model_dir / "rf_calibrator_another-tag.joblib",
        model_dir / "umap_cadence_nn40_md0.5_train_20260101_120001.joblib",
        model_dir / f"umap_obs_nn15_md0.1_{file_tag}.joblib",
        model_dir / f"rf_shap_values_{file_tag}.joblib",
        model_dir / f"rf_shap_clustering_{file_tag}.joblib",
    ]
    for file in other_files:
        file.touch()

    config_path = Path(pipeline.config.output_path) / f"config_{file_tag}.json"
    config_path.write_text("saved config")
    if cross_device:
        replace = os.replace

        def replace_config_across_devices(src, dst):
            if Path(src) == config_path:
                raise OSError(errno.EXDEV, "cross-device link", src)
            replace(src, dst)

        monkeypatch.setattr(os, "replace", replace_config_across_devices)

    assert pipeline._init_run_state() is None
    assert {file.name for file in archive.iterdir()} == artifacts | {config_path.name}
    assert (archive / config_path.name).read_text() == "saved config"
    assert not config_path.exists()
    assert all((archive / name).read_text() == name for name in artifacts)
    assert all(not (model_dir / name).exists() for name in artifacts)
    assert all(file.is_file() for file in other_files)
    assert load_run_state(str(path)).attempt == 1


def test_checkpoint_reset_archives_the_old_lineage_and_relaunch_uses_round(restart_archive):
    pipeline, path, _, artifacts = restart_archive
    config = pipeline.config
    tag = config.checkpoint.save_tag
    file_tag = display_tag(tag, get_machine_name())
    model_dir = Path(config.model_path)
    config_path = Path(config.output_path) / f"config_{file_tag}.json"
    config.checkpoint.restart_tag = False
    config.checkpoint.load_tag = "round_01"
    config.checkpoint.load_dir = "checkpoints"
    config.checkpoint.start_round = 2
    config.data.normalization = "observation_robust_log"
    _touch_pair(model_dir / "checkpoints", "round_01")
    archives = []

    for attempt in (5, 6):
        for name in artifacts:
            (model_dir / name).write_text(f"{attempt}: {name}")
        config_path.write_text(f"config {attempt}")
        assert pipeline._init_run_state() == ("round_01", "checkpoints")
        assert pipeline.run_state.stages_done == []
        archive = model_dir / "archive" / f"{file_tag}_1_attempt_{attempt}"
        archives.append(archive)
        assert {file.name for file in archive.iterdir()} == artifacts | {config_path.name}
        assert all(not (model_dir / name).exists() for name in artifacts)
        assert not config_path.exists()

    for attempt, archive in zip((5, 6), archives, strict=True):
        assert (archive / config_path.name).read_text() == f"config {attempt}"
        assert all((archive / name).read_text() == f"{attempt}: {name}" for name in artifacts)
    state = load_run_state(str(path))
    state.completed_rounds = [1, 2]
    save_run_state(state, str(path))
    _touch_pair(model_dir / "checkpoints", "round_02")
    config.checkpoint.load_tag = tag
    config.checkpoint.load_dir = None
    assert pipeline._init_run_state() == ("round_02", "checkpoints")


@pytest.mark.parametrize("earlier_files", [False, True])
def test_fresh_manifest_archives_earlier_files_only_when_present(restart_archive, earlier_files):
    pipeline, path, _, artifacts = restart_archive
    config = pipeline.config
    config.checkpoint.restart_tag = False
    config.checkpoint.load_tag = None
    model_dir = Path(config.model_path)
    tag = config.checkpoint.save_tag
    file_tag = display_tag(tag, get_machine_name())
    config_path = Path(config.output_path) / f"config_{file_tag}.json"
    path.unlink()
    if earlier_files:
        config_path.write_text("earlier config")
    else:
        for name in artifacts:
            (model_dir / name).unlink()
    assert pipeline._init_run_state() is None
    assert not config_path.exists()
    assert pipeline.run_state.attempt == 1 and not pipeline._resumed
    archive_dir = model_dir / "archive"
    if earlier_files:
        (archive,) = archive_dir.iterdir()
        assert archive.name == f"{file_tag}_{int(pipeline.run_state.run_start_time)}_earlier_run"
        assert (archive / config_path.name).read_text() == "earlier config"
        assert {file.name for file in archive.iterdir()} == artifacts | {config_path.name}
        assert all(not (model_dir / name).exists() for name in artifacts)
    else:
        assert not archive_dir.exists()


def test_checkpoint_reset_refuses_to_archive_a_planned_file_through_symlink(restart_archive):
    pipeline, path, _, _ = restart_archive
    config = pipeline.config
    config.checkpoint.restart_tag = False
    config.checkpoint.load_tag = "round_01"
    config.checkpoint.load_dir = "checkpoints"
    config.data.normalization = "observation_robust_log"
    model_dir = Path(config.model_path)
    checkpoints = model_dir / "checkpoints"
    checkpoints.mkdir()
    file_tag = display_tag(config.checkpoint.save_tag, get_machine_name())
    encoder = model_dir / f"vae_encoder_{file_tag}.keras"
    (checkpoints / "vae_encoder_round_01.keras").symlink_to(encoder)
    before = path.read_bytes()

    with pytest.raises(ResumeRefusedError, match="the checkpoint plan uses it"):
        pipeline._init_run_state()

    assert encoder.exists()
    assert not (model_dir / "archive").exists()
    assert path.read_bytes() == before


def test_restart_reuses_the_archive_after_a_failed_move(restart_archive, monkeypatch):
    pipeline, path, archive, artifacts = restart_archive
    before = path.read_bytes()
    file_tag = display_tag(pipeline.config.checkpoint.save_tag, get_machine_name())
    config_path = Path(pipeline.config.output_path) / f"config_{file_tag}.json"
    config_path.write_text("saved config")
    moves = []
    replace = os.replace

    def fail_on_decoder(src, dst):
        if Path(src).name.startswith("vae_decoder_"):
            raise OSError("simulated move failure")
        replace(src, dst)
        moves.append(Path(src).name)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail_on_decoder)
        with pytest.raises(OSError, match="simulated move failure"):
            pipeline._init_run_state()

    assert path.read_bytes() == before
    pipeline.db.mark_superseded.assert_not_called()
    assert moves == [
        f"rf_eval_artifacts_{file_tag}.joblib",
        config_path.name,
        f"vae_encoder_{file_tag}.keras",
    ]
    assert {file.name for file in archive.iterdir()} == set(moves)
    assert pipeline._init_run_state() is None
    assert list(archive.parent.iterdir()) == [archive]
    assert {file.name for file in archive.iterdir()} == artifacts | {config_path.name}
    assert load_run_state(str(path)).attempt == 1


def test_restart_can_retry_after_supersede_fails(restart_archive):
    pipeline, path, archive, artifacts = restart_archive
    before = path.read_bytes()
    pipeline.db.mark_superseded.side_effect = [True, False]
    with pytest.raises(RuntimeError, match="Could not supersede injection_stats"):
        pipeline._init_run_state()

    assert path.read_bytes() == before
    assert {file.name for file in archive.iterdir()} == artifacts
    pipeline.db.mark_superseded.side_effect = None
    pipeline.db.mark_superseded.reset_mock()

    assert pipeline._init_run_state() is None
    assert pipeline.db.mark_superseded.call_count == 3
    assert list(archive.parent.iterdir()) == [archive]
    assert {file.name for file in archive.iterdir()} == artifacts
    assert load_run_state(str(path)).attempt == 1


def test_restart_logs_that_start_round_is_ignored(prior_training_run, caplog):
    config, tag, _ = prior_training_run
    config.checkpoint.restart_tag = True
    config.checkpoint.start_round = 3
    pipeline = TrainingPipeline.__new__(TrainingPipeline)
    pipeline.config, pipeline.db = config, Mock()

    with caplog.at_level(logging.INFO, logger="aetherscan.train"):
        assert pipeline._init_run_state() is None

    assert pipeline._start_round == 1
    assert f"--start-round 3 has no effect for run {tag!r}" in caplog.text


@pytest.fixture
def round_pipeline(tmp_path, monkeypatch):
    """Run the real constructor and round loop with only the model and data plumbing stubbed."""
    config = get_config()
    config.checkpoint.save_tag = "train_20260101_120000"
    config.training.round_data_dir = str(tmp_path / "round_data")
    config.training.overlap_data_generation = False
    config.training.num_training_rounds = config.training.epochs_per_round = 1
    config.training.latent_traversal_every_round = False
    config.beta_vae.latent_dim = 1
    db = Mock()
    vae = Mock()
    vae.optimizer.learning_rate.numpy.return_value = 1e-4
    vae.encoder.save.side_effect = lambda path: Path(path).write_bytes(b"encoder")
    vae.decoder.save.side_effect = lambda path: Path(path).write_bytes(b"decoder")
    strategy = types.SimpleNamespace(scope=nullcontext, num_replicas_in_sync=1)
    losses = dict.fromkeys(("total", "reconstruction", "kl", "true", "false"), 1.0)
    monkeypatch.setattr("aetherscan.round_data.process_table_is_ours", lambda: True)
    monkeypatch.setattr(train, "get_db", lambda: db)
    monkeypatch.setattr(train, "seed_tensorflow", Mock(return_value=None))
    monkeypatch.setattr(train, "create_beta_vae_model", lambda: vae)
    monkeypatch.setattr(train, "DataGenerator", Mock())
    monkeypatch.setattr(train.tf.keras.backend, "clear_session", Mock())
    monkeypatch.setattr(train, "load_round_arrays", lambda paths: {})
    monkeypatch.setattr(
        train,
        "prepare_distributed_train_dataset",
        lambda **kwargs: {
            "train_dataset": (),
            "val_dataset": (),
            "n_train_trimmed": 1,
            "n_val_trimmed": 1,
            "train_steps": 1,
            "accumulation_steps": 1,
            "val_steps": 1,
            "_train_holder": Mock(),
        },
    )
    monkeypatch.setattr(TrainingPipeline, "_validated_round", Mock(return_value={}))
    monkeypatch.setattr(TrainingPipeline, "_build_optimizer", Mock())
    monkeypatch.setattr(TrainingPipeline, "_update_learning_rate", Mock())
    monkeypatch.setattr(
        TrainingPipeline,
        "_train_epoch",
        Mock(return_value=({**losses, "kl_per_dim": [1.0]}, [1.0], 1.0)),
    )
    monkeypatch.setattr(TrainingPipeline, "_validate_epoch", Mock(return_value=(losses, 1.0)))
    monkeypatch.setattr(train.tf.keras.models, "load_model", Mock())
    monkeypatch.setattr(TrainingPipeline, "plot_beta_vae_loss_curves", Mock())
    monkeypatch.setattr(TrainingPipeline, "plot_beta_vae_training_stability", Mock())
    monkeypatch.setattr(TrainingPipeline, "plot_injection_stats", Mock())
    return lambda: TrainingPipeline(background_data=None, strategy=strategy)


def _round_checkpoint_state(pipeline):
    checkpoints = Path(pipeline.config.model_path) / "checkpoints"
    model_files = sorted((path.name, path.read_bytes()) for path in checkpoints.glob("*.keras"))
    return model_files, load_run_state(pipeline._run_state_path).completed_rounds


@pytest.mark.parametrize("error", [RuntimeError("plot failed"), ShutdownRequested(143)])
def test_round_is_durable_when_a_plot_raises(round_pipeline, error, caplog):
    pipeline = round_pipeline()
    during_plot = []

    def fail_plot(**kwargs):
        during_plot.append(_round_checkpoint_state(pipeline))
        raise error

    pipeline.plot_beta_vae_loss_curves.side_effect = fail_plot
    if isinstance(error, ShutdownRequested):
        with pytest.raises(ShutdownRequested) as interrupted:
            pipeline.train_beta_vae()
        assert interrupted.value is error
        pipeline.plot_beta_vae_training_stability.assert_not_called()
    else:
        pipeline.train_beta_vae()
        pipeline.plot_beta_vae_training_stability.assert_called_once()
        assert "non-critical, round continues" in caplog.text

    saved = (
        [("vae_decoder_round_01.keras", b"decoder"), ("vae_encoder_round_01.keras", b"encoder")],
        [1],
    )
    assert during_plot == [saved]
    assert _round_checkpoint_state(pipeline) == saved


def test_round_flushes_saves_and_marks_completion_before_first_plot(round_pipeline):
    pipeline = round_pipeline()
    calls = Mock()
    calls.attach_mock(pipeline.db.flush, "flush")
    for name in ("save_models", "_mark_round_completed"):
        recorder = Mock(wraps=getattr(pipeline, name))
        calls.attach_mock(recorder, name)
        setattr(pipeline, name, recorder)
    calls.attach_mock(pipeline.plot_beta_vae_loss_curves, "first_plot")

    pipeline.train_beta_vae()

    assert [call[0] for call in calls.mock_calls] == [
        "flush",
        "save_models",
        "_mark_round_completed",
        "first_plot",
    ]
    pipeline.db.flush.assert_called_once_with()


def test_round_completes_when_database_flush_times_out(round_pipeline, caplog):
    pipeline = round_pipeline()
    pipeline.db.flush.return_value = False

    pipeline.train_beta_vae()

    assert _round_checkpoint_state(pipeline) == (
        [("vae_decoder_round_01.keras", b"decoder"), ("vae_encoder_round_01.keras", b"encoder")],
        [1],
    )
    pipeline.db.flush.assert_called_once_with()
    pipeline.plot_beta_vae_loss_curves.assert_called_once()
    pipeline.plot_beta_vae_training_stability.assert_called_once()
    pipeline.plot_injection_stats.assert_called_once()
    warnings = [
        record.message
        for record in caplog.records
        if record.levelno == logging.WARNING
        and "statistics rows are still queued" in record.message
    ]
    assert len(warnings) == 1
    assert "writer catches up" in warnings[0]
    assert "hard kill" in warnings[0]


def test_round_stops_when_database_writer_has_failed(round_pipeline):
    pipeline = round_pipeline()
    pipeline.db.flush.return_value = False
    error = DatabaseWriteError("writer failed")
    pipeline.db.raise_if_failed.side_effect = error

    with pytest.raises(DatabaseWriteError) as failed:
        pipeline.train_beta_vae()

    assert failed.value is error
    assert _round_checkpoint_state(pipeline) == ([], [])
    pipeline.plot_beta_vae_loss_curves.assert_not_called()


def test_relaunch_after_interruption_in_first_round_epochs(round_pipeline):
    first = round_pipeline()
    first._train_epoch.side_effect = ShutdownRequested(143)
    with pytest.raises(ShutdownRequested):
        first.train_beta_vae()
    assert _round_checkpoint_state(first) == ([], [])
    first._train_epoch.reset_mock(side_effect=True)
    config = first.config
    config.checkpoint.load_tag = config.checkpoint.save_tag

    second = round_pipeline()
    second.train_beta_vae()

    train.tf.keras.models.load_model.assert_not_called()
    assert second._start_round == 1
    assert second._train_epoch.call_args.args[:2] == (0, 0)
    assert second.run_state.attempt == 2
    assert load_run_state(second._run_state_path).completed_rounds == [1]


def test_resume_plan_restarts_round_one_from_own_empty_manifest(round_pipeline, caplog):
    first = round_pipeline()
    config = first.config
    config.checkpoint.load_tag = config.checkpoint.save_tag
    config.checkpoint.start_round = 3
    pipeline = TrainingPipeline.__new__(TrainingPipeline)
    pipeline.config = config
    pipeline.db = first.db

    with caplog.at_level(logging.INFO, logger="aetherscan.train"):
        plan = pipeline._init_run_state()

    assert plan is None
    assert pipeline._start_round == 1
    assert [
        record.message
        for record in caplog.records
        if "starting round 1 with fresh weights" in record.message
    ] == [
        f"Resuming run {config.checkpoint.save_tag!r} in place, starting round 1 with fresh weights"
    ]
    assert [
        record.message
        for record in caplog.records
        if record.levelno == logging.INFO and "--start-round" in record.message
    ] == [
        f"--start-round 3 has no effect for run {config.checkpoint.save_tag!r} "
        "because it has no completed round to start from."
    ]


def _snapshot_tree(root):
    return {
        path.relative_to(root): None if path.is_dir() else path.read_bytes()
        for path in root.rglob("*")
    }


def test_round_and_final_saves_record_checkpoint_digests(round_pipeline):
    pipeline = round_pipeline()
    manifest = Path(pipeline._run_state_path)
    round_digests = {
        part: hashlib.sha256(part.encode()).hexdigest() for part in ("encoder", "decoder")
    }
    mark_completed = pipeline._mark_round_completed

    def check_before_completion(round_number):
        payload = json.loads(manifest.read_text())
        assert payload["checkpoint_digests"] == {"round_01": round_digests}
        assert payload["completed_rounds"] == []
        mark_completed(round_number)

    pipeline._mark_round_completed = check_before_completion
    pipeline.train_beta_vae()
    pipeline.vae.encoder.save.side_effect = lambda path: Path(path).write_bytes(b"final encoder")
    pipeline.final_save()
    expected = {
        "round_01": round_digests,
        "final": {**round_digests, "encoder": hashlib.sha256(b"final encoder").hexdigest()},
    }
    assert json.loads(manifest.read_text())["checkpoint_digests"] == expected
    assert load_run_state(str(manifest)).checkpoint_digests == expected
    assert load_run_state(str(manifest)).completed_rounds == [1]


def test_untracked_saves_leave_checkpoint_digests_unchanged(round_pipeline):
    pipeline = round_pipeline()
    pipeline.save_models()
    pipeline.save_models(tag="round_01", dir="checkpoints")
    manifest = Path(pipeline._run_state_path)
    before = manifest.read_bytes()
    pipeline.vae.encoder.save.side_effect = lambda path: Path(path).write_bytes(b"untracked")
    pipeline.save_models(dir="other")
    pipeline.save_models(tag="other")
    pipeline.save_models(tag="round_01", dir="other")
    assert manifest.read_bytes() == before
    assert pipeline.run_state.checkpoint_digests == json.loads(before)["checkpoint_digests"]


def test_round_digest_records_saved_bytes_even_if_live_file_is_replaced(
    round_pipeline, monkeypatch
):
    pipeline = round_pipeline()
    replace = os.replace

    def replace_then_overwrite_encoder(source, target):
        replace(source, target)
        if Path(target).name == "vae_encoder_round_01.keras":
            Path(target).write_bytes(b"another run's encoder")

    monkeypatch.setattr(train.os, "replace", replace_then_overwrite_encoder)
    pipeline.save_models(tag="round_01", dir="checkpoints")
    assert load_run_state(pipeline._run_state_path).checkpoint_digests == {
        "round_01": {
            part: hashlib.sha256(part.encode()).hexdigest() for part in ("encoder", "decoder")
        }
    }


@pytest.fixture
def recorded_checkpoints(round_pipeline):
    pipeline = round_pipeline()
    manifest = Path(pipeline._run_state_path)
    model_dir = Path(pipeline.config.model_path)
    tag = pipeline.config.checkpoint.save_tag
    file_tag = display_tag(tag, get_machine_name())
    payload = json.loads(manifest.read_text())
    payload.update(completed_rounds=[1], stages_done=[STAGE_VAE_ROUNDS], checkpoint_digests={})
    paths = {}
    for key, directory, suffix in (
        ("round_01", model_dir / "checkpoints", "round_01"),
        ("final", model_dir, file_tag),
    ):
        pair = [directory / f"vae_{part}_{suffix}.keras" for part in ("encoder", "decoder")]
        entry = payload["checkpoint_digests"][key] = {}
        for part, path in zip(("encoder", "decoder"), pair, strict=True):
            contents = f"{key} {part}".encode()
            path.write_bytes(contents)
            entry[part] = hashlib.sha256(contents).hexdigest()
        paths[key] = pair
    manifest.write_text(json.dumps(payload))
    pipeline.config.checkpoint.load_tag = tag
    return pipeline, manifest, paths


def _archive_round_pair(paths, timestamp):
    directory = paths[0].parent / "archive" / timestamp
    directory.mkdir(parents=True)
    for path in paths:
        (directory / path.name).write_bytes(path.read_bytes())
    return directory


@pytest.fixture
def recorded_round_plan(recorded_checkpoints):
    pipeline, _, paths = recorded_checkpoints
    for path in paths["final"]:
        path.unlink()
    return pipeline, pipeline._init_run_state(), paths["round_01"]


@pytest.mark.parametrize("hash_pass", [1, 2], ids=["before-load", "after-load"])
@pytest.mark.parametrize("has_archive", [True, False], ids=["archived", "refused"])
def test_live_checkpoint_hash_read_error(recorded_round_plan, monkeypatch, hash_pass, has_archive):
    pipeline, plan, pair = recorded_round_plan
    archive = _archive_round_pair(pair, "20260101_120000") if has_archive else None
    real_digest = train._file_digest
    encoder_reads = 0

    def digest(path):
        nonlocal encoder_reads
        if Path(path) == pair[0]:
            encoder_reads += 1
            if encoder_reads == hash_pass:
                raise OSError("temporary I/O error")
        return real_digest(path)

    monkeypatch.setattr(train, "_file_digest", digest)
    loader = Mock()
    monkeypatch.setattr(pipeline, "load_models", loader)

    expected_dirs = ["checkpoints"] if hash_pass == 2 else []
    if has_archive:
        pipeline._load_planned_models(*plan)
        expected_dirs.append(str(archive))
    else:
        with pytest.raises(ResumeRefusedError) as refused:
            pipeline._load_planned_models(*plan)
        assert str(refused.value).splitlines() == [
            f"Cannot read {pair[0]} to check it against the manifest: OSError: temporary I/O error",
            "If the error was temporary, the same command can be repeated.",
            f"The expected checkpoint pair is ({pair[0]}, {pair[1]}).",
            "The manifest records round 1 as the last completed round "
            f"for run {pipeline.run_state.tag!r}.",
            f"No copy with the recorded contents was found in {pair[0].parent / 'archive'}.",
            "To resume this run, restore both files with the recorded contents into their own "
            f"directory under {pair[0].parent / 'archive'}.",
            "To seed a new run from a trusted earlier checkpoint, use --load-dir checkpoints "
            "--load-tag round_XX. You can also start a new run (launch without --load-tag, "
            "--load-dir, --start-round and --restart-tag).",
        ]
    assert [call.kwargs["dir"] for call in loader.call_args_list] == expected_dirs


@pytest.mark.parametrize("error", ["read", "missing", "shape"])
def test_verified_live_checkpoint_load_error_routing(recorded_round_plan, monkeypatch, error):
    pipeline, plan, pair = recorded_round_plan
    archive = _archive_round_pair(pair, "20260101_120000")
    failures = {
        "read": train._ModelReadError(str(pair[0]), OSError("temporary I/O error")),
        "missing": FileNotFoundError(str(pair[0])),
        "shape": ValueError("incompatible weight shapes"),
    }
    loader = Mock(side_effect=[failures[error], None])
    monkeypatch.setattr(pipeline, "load_models", loader)
    search = Mock(wraps=train._find_checkpoint_archive)
    monkeypatch.setattr(train, "_find_checkpoint_archive", search)
    digest = Mock(wraps=train._file_digest)
    monkeypatch.setattr(train, "_file_digest", digest)

    if error == "missing":
        pipeline._load_planned_models(*plan)
        assert [call.kwargs["dir"] for call in loader.call_args_list] == [
            "checkpoints",
            str(archive),
        ]
    else:
        with pytest.raises(ResumeRefusedError) as refused:
            pipeline._load_planned_models(*plan)
        message = str(refused.value)
        assert [call.args[0] for call in digest.call_args_list] == [str(path) for path in pair * 2]
        if error == "read":
            assert message.splitlines()[0] == str(failures[error])
            assert (
                message.count("If the error was temporary, the same command can be repeated.") == 1
            )
        else:
            assert message.splitlines()[0] == (
                f"Cannot load requested weights from the checkpoint pair ({pair[0]}, {pair[1]}): "
                "ValueError: incompatible weight shapes"
            )
            assert train._SHARED_ROUND_CHECKPOINTS not in message
        loader.assert_called_once_with(tag="round_01", dir="checkpoints")
        search.assert_not_called()


@pytest.mark.parametrize(
    "error", ["shape", "read", "hash-read", "replaced", "missing", "vanished-before-read"]
)
def test_archived_checkpoint_load_error_routing(recorded_round_plan, monkeypatch, error):
    pipeline, plan, pair = recorded_round_plan
    archive = _archive_round_pair(pair, "20260101_120000")
    encoder = archive / pair[0].name
    pair[0].unlink()
    real_digest = train._file_digest
    loader = Mock()

    def digest(path):
        if Path(path) == encoder and loader.called and error == "hash-read":
            raise OSError("temporary I/O error")
        return real_digest(path)

    def load_archive(**kwargs):
        if error == "shape":
            raise ValueError("incompatible weight shapes")
        if error == "read":
            raise train._ModelReadError(str(encoder), OSError("temporary I/O error"))
        if error == "replaced":
            replacement = encoder.with_suffix(".replacement")
            replacement.write_bytes(b"another run's encoder")
            replacement.replace(encoder)
        if error == "missing":
            encoder.unlink()
        if error == "vanished-before-read":
            encoder.unlink()
            train._resolve_load_tag(kwargs["dir"], kwargs["tag"])

    loader.side_effect = load_archive
    monkeypatch.setattr(pipeline, "load_models", loader)
    monkeypatch.setattr(train, "_file_digest", digest)

    with pytest.raises(ResumeRefusedError) as refused:
        pipeline._load_planned_models(*plan)

    loader.assert_called_once_with(tag="round_01", dir=str(archive))
    message = str(refused.value)
    lines = message.splitlines()
    if error == "shape":
        assert lines[0] == (
            f"Cannot load the matching checkpoint pair in {archive}: "
            "ValueError: incompatible weight shapes"
        )
        assert all(str(path) not in message for path in pair)
    elif error in {"read", "hash-read"}:
        assert lines[:2] == [
            f"Cannot load {encoder}: OSError: temporary I/O error"
            if error == "read"
            else f"Cannot read {encoder} to check it against the manifest: "
            "OSError: temporary I/O error",
            "If the error was temporary, the same command can be repeated.",
        ]
        assert "_ModelReadError" not in message and "_CheckpointReadError" not in message
    else:
        assert lines[0] == (
            f"The checkpoint pair in {archive} changed while it was being read. "
            "Repeating the command searches the archive again."
        )
        assert lines[1] == (
            f"The manifest records round 1 as the last completed round for "
            f"run {pipeline.run_state.tag!r}."
        )
    if error == "vanished-before-read":
        for wrong_hint in (
            "refusing to fall back",
            "--encoder-path",
            "pass --load-dir checkpoints",
        ):
            assert wrong_hint not in message
    assert "--load-dir checkpoints --load-tag round_XX" in lines[-1]
    assert "You can also start a new run" in lines[-1]


def test_archive_search_skips_unreadable_encoder(recorded_round_plan, monkeypatch):
    pipeline, plan, pair = recorded_round_plan
    matching = _archive_round_pair(pair, "20260101_120000")
    unreadable = _archive_round_pair(pair, "20260101_120100")
    pair[0].unlink()
    real_digest = train._file_digest

    def digest(path):
        if Path(path) == unreadable / pair[0].name:
            raise OSError("temporary I/O error")
        return real_digest(path)

    hash_file = Mock(side_effect=digest)
    loader = Mock()
    monkeypatch.setattr(train, "_file_digest", hash_file)
    monkeypatch.setattr(pipeline, "load_models", loader)

    pipeline._load_planned_models(*plan)

    loader.assert_called_once_with(tag="round_01", dir=str(matching))
    hashed = [call.args[0] for call in hash_file.call_args_list]
    assert str(unreadable / pair[0].name) in hashed
    assert str(unreadable / pair[1].name) not in hashed


@pytest.mark.skipif(os.geteuid() == 0, reason="root can traverse a directory with mode 0")
def test_archive_search_counts_untraversable_directory(recorded_round_plan):
    pipeline, plan, pair = recorded_round_plan
    inaccessible = _archive_round_pair(pair, "20260101_120000")
    nonmatching = _archive_round_pair(pair, "20260101_120100")
    (nonmatching / pair[0].name).write_bytes(b"another run's encoder")
    pair[0].unlink()
    mode = inaccessible.stat().st_mode & 0o7777

    inaccessible.chmod(0)
    try:
        with pytest.raises(ResumeRefusedError) as refused:
            pipeline._load_planned_models(*plan)
    finally:
        inaccessible.chmod(mode)

    assert (
        f"No copy with the recorded contents was found in {inaccessible.parent}; "
        "1 of its directories could not be read."
    ) in str(refused.value).splitlines()


@pytest.mark.parametrize("entry_kind", ["loose-file", "encoder-only"])
def test_archive_search_does_not_count_entries_missing_pair(
    recorded_round_plan, monkeypatch, entry_kind
):
    pipeline, plan, pair = recorded_round_plan
    archive_root = pair[0].parent / "archive"
    archive_root.mkdir()
    entry = archive_root / "20260101_120000"
    encoder = entry / pair[0].name
    decoder = entry / pair[1].name
    if entry_kind == "loose-file":
        entry.write_bytes(b"loose file")
    else:
        entry.mkdir()
        encoder.write_bytes(pair[0].read_bytes())
    pair[0].unlink()
    digest = Mock(wraps=train._file_digest)
    monkeypatch.setattr(train, "_file_digest", digest)

    with pytest.raises(ResumeRefusedError) as refused:
        pipeline._load_planned_models(*plan)

    assert f"No copy with the recorded contents was found in {archive_root}." in (
        str(refused.value).splitlines()
    )
    attempted = [pair[0], encoder] if entry_kind == "loose-file" else [pair[0], encoder, decoder]
    assert [call.args[0] for call in digest.call_args_list] == [str(path) for path in attempted]


@pytest.mark.parametrize(
    ("skipped", "read_error"),
    [(0, None), (1, None), (2, None), (None, None), (1, "live"), (None, "live"), (None, "final")],
)
def test_archive_search_refusal_reports_unreadable_paths(
    recorded_checkpoints, monkeypatch, skipped, read_error
):
    pipeline, _, paths = recorded_checkpoints
    pair = paths["round_01"]
    archive_root = pair[0].parent / "archive"
    unreadable = {
        _archive_round_pair(pair, f"20260101_12000{index}") / pair[0].name
        for index in range(skipped or 0)
    }
    if read_error == "final":
        read_path = paths["final"][0]
    else:
        read_path = pair[0]
        for path in paths["final"]:
            path.unlink()
    if read_error:
        unreadable.add(read_path)
    if read_error != "live":
        pair[0].write_bytes(b"another run's encoder")
    plan = pipeline._init_run_state()
    real_digest = train._file_digest

    def digest(path):
        if Path(path) in unreadable:
            raise OSError("temporary I/O error")
        return real_digest(path)

    monkeypatch.setattr(train, "_file_digest", digest)
    if skipped is None:
        archive_root.mkdir()
        listdir = os.listdir

        def list_archive(path):
            if Path(path) == archive_root:
                raise PermissionError("archive inaccessible")
            return listdir(path)

        monkeypatch.setattr(train.os, "listdir", list_archive)

    with pytest.raises(ResumeRefusedError) as refused:
        pipeline._load_planned_models(*plan)

    message = str(refused.value)
    lines = message.splitlines()
    if skipped is None:
        search_line = (
            f"The archive {archive_root} could not be listed "
            "(PermissionError: archive inaccessible), so it was not searched."
        )
        assert "No copy with the recorded contents was found" not in message
    elif skipped:
        search_line = (
            f"No copy with the recorded contents was found in {archive_root}; "
            f"{skipped} of its directories could not be read."
        )
    else:
        search_line = f"No copy with the recorded contents was found in {archive_root}."
    assert search_line in lines
    assert message.count("If the error was temporary") == (0 if skipped == 0 else 1)
    if skipped != 0:
        retry_after = search_line
        if read_error:
            retry_after = (
                f"Cannot read {read_path} to check it against the manifest: "
                "OSError: temporary I/O error"
            )
        assert lines[lines.index(retry_after) + 1] == (
            "If the error was temporary, the same command can be repeated."
        )


def test_finished_final_hash_read_error_keeps_read_refusal(recorded_checkpoints, monkeypatch):
    pipeline, _, paths = recorded_checkpoints
    plan = pipeline._init_run_state()
    pipeline._mark_stage_done(STAGE_FINAL_SAVE)
    monkeypatch.setattr(train, "_file_digest", Mock(side_effect=OSError("temporary I/O error")))
    loader = Mock()
    monkeypatch.setattr(pipeline, "load_models", loader)

    with pytest.raises(ResumeRefusedError) as refused:
        pipeline._load_planned_models(*plan)

    loader.assert_not_called()
    cause = refused.value.__cause__
    copy = pickle.loads(pickle.dumps(cause))
    assert type(copy) is train._CheckpointReadError
    assert isinstance(copy, train._ModelReadError)
    assert copy.path == str(paths["final"][0])
    assert str(refused.value).splitlines()[:2] == [
        f"Cannot read {copy.path} to check it against the manifest: OSError: temporary I/O error",
        "If the error was temporary, the same command can be repeated.",
    ]
    assert "The manifest records final_save as done. Restore the unreadable file" in str(
        refused.value
    )


@pytest.mark.parametrize("round_failure", ["live-read", "archive-read", "mismatch"])
def test_fallback_refusal_places_temporary_retry_once(
    recorded_checkpoints, monkeypatch, round_failure
):
    pipeline, _, paths = recorded_checkpoints
    plan = pipeline._init_run_state()
    final_encoder = paths["final"][0]
    pair = paths["round_01"]
    unreadable = {final_encoder}
    retry_path = final_encoder
    archive = None
    if round_failure == "live-read":
        retry_path = pair[0]
        unreadable.add(retry_path)
    elif round_failure == "archive-read":
        archive = _archive_round_pair(pair, "20260101_120000")
        retry_path = archive / pair[0].name
        pair[0].unlink()
    else:
        pair[0].write_bytes(b"another run's encoder")

    real_digest = train._file_digest
    loader = Mock()

    def digest(path):
        if Path(path) in unreadable or (
            archive is not None and Path(path) == retry_path and loader.called
        ):
            raise OSError("temporary I/O error")
        return real_digest(path)

    monkeypatch.setattr(train, "_file_digest", digest)
    monkeypatch.setattr(pipeline, "load_models", loader)

    with pytest.raises(ResumeRefusedError) as refused:
        pipeline._load_planned_models(*plan)

    message = str(refused.value)
    assert message.count("If the error was temporary") == 1
    lines = message.splitlines()
    read_line = (
        f"Cannot read {retry_path} to check it against the manifest: OSError: temporary I/O error"
    )
    assert (
        lines[lines.index(read_line) + 1]
        == "If the error was temporary, the same command can be repeated."
    )
    if archive is None:
        loader.assert_not_called()
    else:
        loader.assert_called_once_with(tag="round_01", dir=str(archive))


@pytest.mark.parametrize("has_archive", [True, False], ids=["archived", "refused"])
@pytest.mark.parametrize(
    "load_failure", [None, "read", "shape"], ids=["read-succeeds", "read-fails", "shape-error"]
)
def test_relaunch_detects_live_round_replacement_during_load(
    recorded_checkpoints, monkeypatch, caplog, has_archive, load_failure
):
    pipeline, _, paths = recorded_checkpoints
    pair = paths["round_01"]
    archive = _archive_round_pair(pair, "20260101_120000") if has_archive else None
    for path in paths["final"]:
        path.unlink()
    plan = pipeline._init_run_state()
    replacement = pair[0].with_suffix(".replacement")
    replacement.write_bytes(b"other run's encoder")

    def replace_during_live_load(*, tag, dir):
        if dir == "checkpoints":
            replacement.replace(pair[0])
            if load_failure == "read":
                raise train._ModelReadError(str(pair[0]), OSError("unreadable replacement"))
            if load_failure == "shape":
                raise ValueError("incompatible weight shapes")

    load_models = Mock(side_effect=replace_during_live_load)
    monkeypatch.setattr(pipeline, "load_models", load_models)

    if has_archive:
        pipeline._load_planned_models(*plan)
        assert [call.kwargs for call in load_models.call_args_list] == [
            {"tag": "round_01", "dir": "checkpoints"},
            {"tag": "round_01", "dir": str(archive)},
        ]
        (warning,) = [r.message for r in caplog.records if r.levelno == logging.WARNING]
        assert f"Resuming from this run's round checkpoint in {archive}." in warning
    else:
        with pytest.raises(ResumeRefusedError, match="No copy with the recorded contents") as error:
            pipeline._load_planned_models(*plan)
        assert str(error.value).splitlines()[0] == (
            f"The checkpoint pair ({pair[0]}, {pair[1]}) does not match the digests recorded "
            f"in the manifest: SHA-256 differs for {pair[0]}."
        )
        load_models.assert_called_once_with(tag="round_01", dir="checkpoints")


def test_relaunch_hashes_unchanged_live_round_twice(recorded_checkpoints, monkeypatch):
    pipeline, _, paths = recorded_checkpoints
    for path in paths["final"]:
        path.unlink()
    plan = pipeline._init_run_state()
    digest = Mock(wraps=train._file_digest)
    monkeypatch.setattr(train, "_file_digest", digest)

    pipeline._load_planned_models(*plan)

    assert [call.args[0] for call in digest.call_args_list] == [
        str(path) for path in paths["round_01"] * 2
    ]


@pytest.mark.parametrize("route", ["mismatch", "missing", "fallback"])
def test_relaunch_loads_newest_matching_archive_without_changing_tree(
    recorded_checkpoints, monkeypatch, caplog, route
):
    pipeline, _, paths = recorded_checkpoints
    pair = paths["round_01"]
    root = Path(pipeline.config.model_path).parent
    _archive_round_pair(pair, "20260101_120000")
    newest_match = _archive_round_pair(pair, "20260101_120100")
    newest = _archive_round_pair(pair, "20260101_120200")
    (newest / pair[0].name).write_bytes(b"another encoder")
    if route == "fallback":
        paths["final"][0].write_bytes(b"different final encoder")
    else:
        for path in paths["final"]:
            path.unlink()
    if route == "missing":
        pair[0].unlink()
    pair[1].write_bytes(b"other run's decoder")
    plan = pipeline._init_run_state()
    before = _snapshot_tree(root)
    load_models = Mock(wraps=pipeline.load_models)
    digest = Mock(wraps=train._file_digest)
    monkeypatch.setattr(pipeline, "load_models", load_models)
    monkeypatch.setattr(train, "_file_digest", digest)

    pipeline._load_planned_models(*plan)

    load_models.assert_called_once_with(tag="round_01", dir=str(newest_match))
    assert str(newest / pair[0].name) in [call.args[0] for call in digest.call_args_list]
    assert str(newest / pair[1].name) not in [call.args[0] for call in digest.call_args_list]
    assert _snapshot_tree(root) == before
    assert pair[1].read_bytes() == b"other run's decoder"
    (warning,) = [r.message for r in caplog.records if r.levelno == logging.WARNING]
    assert f"Resuming from this run's round checkpoint in {newest_match}." in warning
    assert "The pair in checkpoints/ could not be verified" in warning
    assert train._SHARED_ROUND_CHECKPOINTS not in warning
    if route == "fallback":
        assert str(paths["final"][0]) in warning.splitlines()[0]


def test_other_run_can_resume_after_archived_round_relaunch(round_pipeline, recorded_checkpoints):
    pipeline, manifest, paths = recorded_checkpoints
    pair = paths["round_01"]
    archive_a = _archive_round_pair(pair, "20000101_000000")
    for path in paths["final"]:
        path.unlink()
    manifest_b = json.loads(manifest.read_text())
    tag_b = "train_20260101_120001"
    manifest_b["tag"] = tag_b
    for part, path in zip(("encoder", "decoder"), pair, strict=True):
        contents = f"run B {part}".encode()
        path.write_bytes(contents)
        manifest_b["checkpoint_digests"]["round_01"][part] = hashlib.sha256(contents).hexdigest()
    (manifest.parent / f"run_state_{display_tag(tag_b, get_machine_name())}.json").write_text(
        json.dumps(manifest_b)
    )

    round_pipeline()

    load_model = train.tf.keras.models.load_model
    assert [Path(call.args[0]).parent for call in load_model.call_args_list] == [archive_a] * 2
    assert pair[1].read_bytes() == b"run B decoder"
    archive_b = next(
        path.parent
        for path in (pair[1].parent / "archive").glob(f"*/{pair[1].name}")
        if path.read_bytes() == b"run B decoder"
    )
    for path in pair:
        path.unlink()
    load_model.reset_mock()
    pipeline.config.checkpoint.load_tag = pipeline.config.checkpoint.save_tag = tag_b
    round_pipeline()
    assert [Path(call.args[0]) for call in load_model.call_args_list] == [
        archive_b / path.name for path in pair
    ]


@pytest.mark.parametrize("final_done", [False, True])
def test_final_invalidation_persists_checkpoint_digest_removal(recorded_checkpoints, final_done):
    pipeline, manifest, _ = recorded_checkpoints
    pipeline.run_state = load_run_state(str(manifest))
    if final_done:
        pipeline._mark_stage_done(STAGE_FINAL_SAVE)
    pipeline._invalidate_stages_from(STAGE_FINAL_SAVE)
    state = load_run_state(str(manifest))
    assert state.stages_done == [STAGE_VAE_ROUNDS]
    assert state.checkpoint_digests.keys() == {"round_01"}


@pytest.mark.parametrize("archive", ["absent", "partial", "other"])
def test_relaunch_refuses_foreign_round_and_checks_archive(
    round_pipeline, recorded_checkpoints, archive
):
    pipeline, manifest, paths = recorded_checkpoints
    encoder, decoder = paths["round_01"]
    for path in paths["final"]:
        path.unlink()
    model_dir = Path(pipeline.config.model_path)
    archive_root = encoder.parent / "archive"
    saved_at = archive_root / "previous"
    if archive != "absent":
        saved_at.mkdir(parents=True)
        (saved_at / encoder.name).write_bytes(encoder.read_bytes())
        if archive != "partial":
            (saved_at / decoder.name).write_bytes(
                b"foreign decoder" if archive == "other" else decoder.read_bytes()
            )
    decoder.write_bytes(b"foreign decoder")
    file_tag = display_tag(pipeline.run_state.tag, get_machine_name())
    saved_config = Path(pipeline._saved_config_path(file_tag))
    saved_config.write_text('{"previous": true}')
    before = _snapshot_tree(model_dir)
    options = pipeline.config.to_dict()

    with pytest.raises(ResumeRefusedError) as refused:
        round_pipeline()

    message = str(refused.value)
    first = message.splitlines()[0]
    assert str(encoder) in first and str(decoder) in first
    assert "does not match the digests recorded in the manifest" in first
    assert f"SHA-256 differs for {decoder}." in first
    assert f"No copy with the recorded contents was found in {archive_root}." in message
    assert f"with the recorded contents into their own directory under {archive_root}." in message
    assert "--load-dir checkpoints --load-tag round_XX" in message
    assert "copy both back" not in message
    assert "a round file found there now may be another run's" not in message
    train.tf.keras.models.load_model.assert_not_called()
    pipeline.vae.encoder.set_weights.assert_not_called()
    pipeline.vae.decoder.set_weights.assert_not_called()
    assert _snapshot_tree(model_dir) == before
    assert saved_config.read_text() == '{"previous": true}'
    assert pipeline.config.to_dict() == options
    assert load_run_state(str(manifest)).attempt == 2


@pytest.mark.parametrize("outcome", ["fallback", "finished", "wrong-fallback"])
def test_relaunch_checks_torn_final_and_fallback(
    round_pipeline, recorded_checkpoints, caplog, outcome
):
    pipeline, manifest, paths = recorded_checkpoints
    final_encoder, final_decoder = paths["final"]
    final_encoder.write_bytes(b"new encoder beside the previous decoder")
    if outcome == "finished":
        payload = json.loads(manifest.read_text())
        payload["stages_done"].append(STAGE_FINAL_SAVE)
        manifest.write_text(json.dumps(payload))
    if outcome == "wrong-fallback":
        paths["round_01"][1].write_bytes(b"foreign decoder")

    if outcome == "fallback":
        round_pipeline()
        warnings = [r.message for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        message = warnings[0]
        assert [call.args[0] for call in train.tf.keras.models.load_model.call_args_list] == [
            str(path) for path in paths["round_01"]
        ]
    else:
        with pytest.raises(ResumeRefusedError) as refused:
            round_pipeline()
        message = str(refused.value)
        train.tf.keras.models.load_model.assert_not_called()
        pipeline.vae.encoder.set_weights.assert_not_called()
        pipeline.vae.decoder.set_weights.assert_not_called()
        if outcome == "finished":
            assert "The manifest records final_save as done." in message
        else:
            assert f"SHA-256 differs for {paths['round_01'][1]}." in message
    first = message.splitlines()[0]
    assert "does not match the digests recorded in the manifest" in first
    assert f"SHA-256 differs for {final_encoder}." in first
    assert str(final_decoder) in first
    assert "a round file found there now may be another run's" not in message


@pytest.mark.parametrize("recorded", [False, True])
@pytest.mark.parametrize("key", ["round_01", "final"])
def test_relaunch_loads_matching_or_legacy_checkpoint(
    round_pipeline, recorded_checkpoints, caplog, key, recorded
):
    _, manifest, paths = recorded_checkpoints
    if key == "round_01":
        for path in paths["final"]:
            path.unlink()
    if not recorded:
        payload = json.loads(manifest.read_text())
        del payload["checkpoint_digests"]
        manifest.write_text(json.dumps(payload))

    resumed = round_pipeline()

    assert [call.args[0] for call in train.tf.keras.models.load_model.call_args_list] == [
        str(path) for path in paths[key]
    ]
    warnings = [r.message for r in caplog.records if r.levelno == logging.WARNING]
    if recorded:
        assert warnings == []
        assert key in resumed.run_state.checkpoint_digests
    elif key == "round_01":
        encoder, decoder = paths[key]
        assert len(warnings) == 1
        assert f"Could not verify the checkpoint pair ({encoder}, {decoder})" in warnings[0]
        assert "a round file found there now may be another run's" in warnings[0]
    else:
        assert warnings == []
        messages = [
            r.message
            for r in caplog.records
            if r.levelno == logging.INFO and "no digest record for the final pair" in r.message
        ]
        assert len(messages) == 1
        assert "a round file found there now may be another run's" not in messages[0]


def test_explicit_round_seed_ignores_manifest_checkpoint_digests(
    round_pipeline, recorded_checkpoints, caplog
):
    pipeline, manifest, paths = recorded_checkpoints
    payload = json.loads(manifest.read_text())
    config = pipeline.config.checkpoint
    config.load_tag, config.load_dir, config.start_round = "round_01", "checkpoints", 2
    paths["round_01"][1].write_bytes(b"another run's decoder, explicitly requested")

    resumed = round_pipeline()

    assert [call.args[0] for call in train.tf.keras.models.load_model.call_args_list] == [
        str(path) for path in paths["round_01"]
    ]
    assert resumed.run_state.checkpoint_digests == {
        "round_01": payload["checkpoint_digests"]["round_01"]
    }
    assert not [r for r in caplog.records if r.levelno == logging.WARNING]


@pytest.mark.parametrize("reset", ["restart", "seeded-retry"])
def test_checkpoint_reset_discards_unclaimed_checkpoint_digests(recorded_checkpoints, reset):
    pipeline, manifest, _ = recorded_checkpoints
    config = pipeline.config.checkpoint
    if reset == "restart":
        config.restart_tag = True
        pipeline.config.beta_vae.latent_dim += 1
    else:
        config.load_tag, config.load_dir, config.start_round = "round_01", "checkpoints", 1

    pipeline._init_run_state()

    state = load_run_state(str(manifest))
    assert state.completed_rounds == []
    assert state.stages_done == []
    assert state.checkpoint_digests == {}


@pytest.mark.parametrize("exists", [False, True], ids=["missing", "unreadable"])
@pytest.mark.parametrize("entry", ["constructor", "command", "reset"])
def test_unloadable_explicit_checkpoint(round_pipeline, monkeypatch, caplog, exists, entry):
    config = get_config()
    tag = config.checkpoint.save_tag
    model_dir = Path(config.model_path)
    if entry == "reset":
        original = round_pipeline().run_state
        _touch_pair(model_dir, tag)
    config.checkpoint.load_tag = "round_05"
    config.checkpoint.load_dir = "checkpoints"
    config.checkpoint.start_round = 6
    config.training.retry_delay = 0
    config.training.max_retries = 2
    config.training.generator = "legacy"
    checkpoint_dir = model_dir / "checkpoints"
    if exists:
        _touch_pair(checkpoint_dir, "round_05")
        train.tf.keras.models.load_model.side_effect = OSError("truncated archive")
    before = config.to_dict()

    if entry == "command":
        attempts = Mock(wraps=train.run_training_pipeline)
        stages = Mock()
        monkeypatch.setattr(main, "run_training_pipeline", attempts)
        monkeypatch.setattr(train, "_execute_training_stages", stages)
        monkeypatch.setattr(main, "_post_benchmark_report", Mock())
        monkeypatch.setattr(
            main, "setup_gpu_strategy", lambda: types.SimpleNamespace(scope=nullcontext)
        )
        monkeypatch.setattr(main, "stage_timer", lambda *args: nullcontext())
        monkeypatch.setattr(main, "DataPreprocessor", Mock())
        main.DataPreprocessor.return_value.load_train_data.return_value = np.empty(0)
        with pytest.raises(SystemExit) as stopped:
            main.train_command()
        assert stopped.value.code == 1
        attempts.assert_called_once()
        stages.assert_not_called()
        message = caplog.text
    else:
        with pytest.raises(ResumeRefusedError) as refused:
            round_pipeline()
        message = str(refused.value)

    assert str(checkpoint_dir / "vae_encoder_round_05.keras") in message
    assert ("truncated archive" if exists else "missing or incomplete") in message
    assert ("If the error was temporary, the same command can be repeated." in message) is exists
    if exists:
        line = (
            f"Cannot load {checkpoint_dir / 'vae_encoder_round_05.keras'}: "
            "OSError: truncated archive"
        )
        if entry == "command":
            assert any(r.message.startswith(f"{line}\n") for r in caplog.records)
        else:
            assert message.splitlines()[0] == line
    assert config.to_dict() == before
    if entry == "reset":
        file_tag = display_tag(tag, get_machine_name())
        archive = model_dir / "archive" / f"{file_tag}_{int(original.run_start_time)}_attempt_2"
        assert str(archive) in message
        assert (archive / f"vae_encoder_{file_tag}.keras").read_text() == "stub"
        assert not (model_dir / f"vae_encoder_{file_tag}.keras").exists()
    assert "first attempt's start-up may have moved" not in message


@pytest.mark.parametrize(
    ("seed_tag", "start_round", "archived"),
    [
        ("round_05", 1, True),
        ("round_01", 2, False),
    ],
)
def test_warm_start_retry_archive_hint_matches_seed_round(
    round_pipeline, seed_tag, start_round, archived
):
    config = get_config()
    config.checkpoint.load_dir = "checkpoints"
    config.checkpoint.load_tag = seed_tag
    config.checkpoint.start_round = start_round
    checkpoint_dir = Path(config.model_path) / "checkpoints"
    _touch_pair(checkpoint_dir, seed_tag)
    first = round_pipeline()
    encoder = checkpoint_dir / f"vae_encoder_{seed_tag}.keras"
    assert encoder.exists() is not archived
    assert len(list((checkpoint_dir / "archive").glob(f"*/{encoder.name}"))) == 1
    if not archived:
        encoder.unlink()

    with pytest.raises(ResumeRefusedError) as refused:
        round_pipeline()

    hint = "The first attempt's start-up may have moved the checkpoint into checkpoints/archive/."
    assert (hint in str(refused.value)) is archived
    assert "pass --load-dir" not in str(refused.value)
    assert load_run_state(first._run_state_path).attempt == 2


@pytest.mark.parametrize("load_dir", ["other", "checkpoints"])
def test_full_tag_with_explicit_directory_refuses_missing_pair(round_pipeline, load_dir, caplog):
    pipeline = round_pipeline()
    config = pipeline.config
    tag = config.checkpoint.save_tag
    config.checkpoint.load_tag = tag
    config.checkpoint.load_dir = load_dir
    model_dir = Path(config.model_path)
    pipeline.run_state.completed_rounds = [1]
    pipeline._persist_run_state()
    _touch_pair(model_dir / "checkpoints", "round_01")
    _touch_pair(model_dir, tag)

    with pytest.raises(ResumeRefusedError, match="missing or incomplete") as refused:
        round_pipeline()

    file_tag = display_tag(tag, get_machine_name())
    message = str(refused.value)
    assert str(model_dir / load_dir / f"vae_encoder_{file_tag}.keras") in message
    assert f"The pair was looked for under --load-dir {load_dir}." in message
    assert "found this run's final pair in the model root" in message
    assert "Drop --load-dir to resume from it." in message
    assert "first attempt's start-up may have moved" not in message
    train.tf.keras.models.load_model.assert_not_called()
    assert not [r for r in caplog.records if r.levelno == logging.WARNING]


def test_full_tag_with_directory_and_no_root_pair_loads_manifest_round(round_pipeline):
    pipeline = round_pipeline()
    config = pipeline.config
    config.checkpoint.load_tag = config.checkpoint.save_tag
    config.checkpoint.load_dir = "checkpoints"
    checkpoint_dir = Path(config.model_path) / "checkpoints"
    _touch_pair(checkpoint_dir, "round_01")
    pipeline.run_state.completed_rounds = [1]
    pipeline._persist_run_state()

    resumed = round_pipeline()

    assert resumed._start_round == 2
    assert [call.args[0] for call in train.tf.keras.models.load_model.call_args_list] == [
        str(checkpoint_dir / f"vae_{part}_round_01.keras") for part in ("encoder", "decoder")
    ]


@pytest.mark.parametrize(
    ("by_tag", "load_dir"), [(False, None), (True, None), (True, "checkpoints")]
)
def test_missing_manifest_round_checkpoint_has_resume_guidance(round_pipeline, by_tag, load_dir):
    pipeline = round_pipeline()
    if by_tag:
        pipeline.config.checkpoint.load_tag = pipeline.config.checkpoint.save_tag
    pipeline.config.checkpoint.load_dir = load_dir
    pipeline.run_state.completed_rounds = [2]
    pipeline._persist_run_state()

    with pytest.raises(ResumeRefusedError, match="The manifest records round 2") as refused:
        round_pipeline()

    message = str(refused.value)
    checkpoint_dir = Path(pipeline.config.model_path) / "checkpoints"
    for model in ("encoder", "decoder"):
        assert str(checkpoint_dir / f"vae_{model}_round_02.keras") in message
    assert "missing or incomplete" in message and "checkpoints/archive/" in message
    assert "restore trusted copies of both files" not in message
    assert "To seed a new run from a trusted earlier checkpoint" in message
    assert "--load-dir checkpoints --load-tag round_XX" in message
    assert "--encoder-path" not in message
    assert "If the error was temporary" not in message


@pytest.mark.parametrize(
    "outcome",
    ["fallback", "finished", "no-round", "bad-fallback", "missing-fallback", "round"],
)
def test_unloadable_resume_weights(round_pipeline, outcome, caplog):
    pipeline = round_pipeline()
    config = pipeline.config
    tag = config.checkpoint.save_tag
    final_tag = display_tag(tag, get_machine_name())
    model_dir = Path(config.model_path)
    checkpoint_dir = model_dir / "checkpoints"
    final_encoder = model_dir / f"vae_encoder_{final_tag}.keras"
    checkpoint_encoder = checkpoint_dir / "vae_encoder_round_01.keras"
    saved_config = Path(pipeline._saved_config_path(final_tag))
    saved_config.write_text('{"previous": true}')
    _touch_pair(model_dir, tag)
    if outcome != "missing-fallback":
        _touch_pair(checkpoint_dir, "round_01")
    _touch_pair(checkpoint_dir, "round_02")
    if outcome != "round":
        config.checkpoint.load_tag = tag
    pipeline.run_state.completed_rounds = [] if outcome == "no-round" else [1]
    pipeline.run_state.stages_done = [STAGE_VAE_ROUNDS]
    if outcome == "finished":
        pipeline.run_state.mark_stage_done(STAGE_FINAL_SAVE)
    pipeline._persist_run_state()

    broken = set()
    if outcome != "round":
        broken.add(final_encoder)
    if outcome in {"bad-fallback", "round"}:
        broken.add(checkpoint_encoder)
    for path in broken:
        path.write_bytes(b"truncated archive")

    def read(path):
        weights = Path(path).read_bytes()
        if weights == b"truncated archive":
            raise ValueError("truncated archive")
        return Mock(get_weights=Mock(return_value=Path(path).name))

    load_model = train.tf.keras.models.load_model
    load_model.side_effect = read
    before = _snapshot_tree(model_dir)
    options = config.to_dict()
    if outcome == "fallback":
        resumed = round_pipeline()
        assert resumed._start_round == 2
        resumed.vae.encoder.set_weights.assert_called_once_with(checkpoint_encoder.name)
        resumed.vae.decoder.set_weights.assert_called_once_with("vae_decoder_round_01.keras")
        warnings = [r.message for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert str(final_encoder) in warnings[0] and str(checkpoint_encoder) in warnings[0]
        assert "from the shared checkpoints/ directory" in warnings[0]
        assert "so a round file found there now may be another run's." in warnings[0]
        assert "If the error was temporary" not in warnings[0]
    else:
        with pytest.raises(ResumeRefusedError) as refused:
            round_pipeline()
        message = str(refused.value)
        assert "truncated archive" in message
        assert all(str(path) in message for path in broken)
        first_failed = checkpoint_encoder if outcome == "round" else final_encoder
        assert (
            message.splitlines()[0] == f"Cannot load {first_failed}: ValueError: truncated archive"
        )
        assert message.count("If the error was temporary, the same command can be repeated.") == 1
        assert all(message.count(str(path)) == 1 for path in broken)
        if outcome == "round":
            assert str(checkpoint_dir / "vae_decoder_round_01.keras") in message
        if outcome == "missing-fallback":
            assert f"The fallback checkpoint pair ({checkpoint_encoder}, " in message
            assert "is missing or incomplete." in message
        if outcome in {"bad-fallback", "missing-fallback"}:
            # The sentence about repeating sits under the read it is about.
            assert message.splitlines()[1] == (
                "If the error was temporary, the same command can be repeated."
            )
            assert message.splitlines()[-1] == (
                "Restore a trusted copy of the final pair to resume this run, or start a new run "
                "(launch without --load-tag, --load-dir, --start-round and --restart-tag)."
            )
            assert message.splitlines()[-2].endswith(
                "so a round file found there now may be another run's."
            )
        if outcome == "bad-fallback":
            other = checkpoint_dir / "vae_decoder_round_01.keras"
            assert f"(the other checkpoint file is {other})" in message
        if outcome == "no-round":
            assert message.splitlines()[-1] == (
                "This run has no completed round checkpoint. To go on, start a new run (launch "
                "without --load-tag, --load-dir, --start-round and --restart-tag)."
            )
        if outcome == "finished":
            assert (
                "Restore the unreadable file from a copy you trust, or start a new run (launch "
                "without --load-tag, --load-dir, --start-round and --restart-tag)." in message
            )
            assert "so a round file found there now may be another run's." not in message
            assert str(checkpoint_encoder) not in message
            load_model.assert_called_once_with(str(final_encoder))
        pipeline.vae.encoder.set_weights.assert_not_called()
        pipeline.vae.decoder.set_weights.assert_not_called()
        assert _snapshot_tree(model_dir) == before
        assert saved_config.read_text() == '{"previous": true}'
        state = load_run_state(pipeline._run_state_path)
        assert state.attempt == pipeline.run_state.attempt + 1
        assert state.stages_done == pipeline.run_state.stages_done
    assert config.to_dict() == options


def test_load_models_names_unreadable_decoder(round_pipeline, caplog):
    pipeline = round_pipeline()
    model_dir = Path(pipeline.config.model_path)
    _touch_pair(model_dir, "final")
    train.tf.keras.models.load_model.side_effect = [Mock(), ValueError("truncated archive")]

    with pytest.raises(ValueError, match="truncated archive") as refused:
        pipeline.load_models()

    assert str(model_dir / "vae_decoder_final.keras") in str(refused.value)
    pipeline.vae.encoder.set_weights.assert_not_called()
    pipeline.vae.decoder.set_weights.assert_not_called()
    errors = [r.message for r in caplog.records if r.levelno == logging.ERROR]
    assert errors == ["Failed to load models: truncated archive"]


def test_load_models_reports_a_vanished_file_as_missing(round_pipeline):
    pipeline = round_pipeline()
    model_dir = Path(pipeline.config.model_path)
    _touch_pair(model_dir, "final")

    def vanish(path):
        os.remove(path)
        raise OSError(f"No file or directory found at {path}")

    train.tf.keras.models.load_model.side_effect = vanish
    with pytest.raises(FileNotFoundError) as missing:
        pipeline.load_models()

    assert str(model_dir / "vae_encoder_final.keras") in str(missing.value)
    assert not isinstance(missing.value, train._ModelReadError)


def test_model_read_error_survives_pickling():
    error = train._ModelReadError("/models/vae_encoder_x.keras", OSError("disk"))
    copy = pickle.loads(pickle.dumps(error))

    assert type(copy) is train._ModelReadError
    assert str(copy) == str(error) == "Cannot load /models/vae_encoder_x.keras: OSError: disk"
    assert copy.path == error.path


def test_load_models_preserves_weight_shape_error(round_pipeline):
    pipeline = round_pipeline()
    _touch_pair(pipeline.config.model_path, "final")
    mismatch = ValueError("incompatible weight shapes")
    pipeline.vae.encoder.set_weights.side_effect = mismatch

    with pytest.raises(ValueError) as failed:
        pipeline.load_models()

    assert failed.value is mismatch
    assert train.tf.keras.models.load_model.call_count == 2


def test_finished_resume_weight_shape_error_does_not_suggest_restoring_files(round_pipeline):
    pipeline = round_pipeline()
    tag = pipeline.config.checkpoint.save_tag
    _touch_pair(pipeline.config.model_path, tag)
    pipeline.config.checkpoint.load_tag = tag
    pipeline.run_state.stages_done = [STAGE_VAE_ROUNDS, STAGE_FINAL_SAVE]
    pipeline._persist_run_state()
    mismatch = ValueError("incompatible weight shapes")
    pipeline.vae.encoder.set_weights.side_effect = mismatch

    with pytest.raises(ResumeRefusedError) as refused:
        round_pipeline()

    assert refused.value.__cause__ is mismatch
    message = str(refused.value)
    first = message.splitlines()[0]
    final_tag = display_tag(tag, get_machine_name())
    model_dir = Path(pipeline.config.model_path)
    assert first.startswith("Cannot load requested weights from the checkpoint pair (")
    assert first.endswith("): ValueError: incompatible weight shapes")
    assert all(
        str(model_dir / f"vae_{part}_{final_tag}.keras") in first for part in ("encoder", "decoder")
    )
    assert "Restore" not in message and "If the error was temporary" not in message


def test_a_vanished_round_checkpoint_is_refused_as_missing(round_pipeline):
    pipeline = round_pipeline()
    checkpoint_dir = Path(pipeline.config.model_path) / "checkpoints"
    _touch_pair(checkpoint_dir, "round_01")
    pipeline.run_state.completed_rounds = [1]
    pipeline.run_state.stages_done = []
    pipeline._persist_run_state()

    def vanish(path):
        os.remove(path)
        raise OSError(f"No file or directory found at {path}")

    train.tf.keras.models.load_model.side_effect = vanish
    with pytest.raises(ResumeRefusedError) as refused:
        round_pipeline()

    message = str(refused.value)
    assert "is missing or incomplete." in message
    assert "If the error was temporary" not in message


def test_a_vanished_final_file_of_a_finished_run_is_refused_as_missing(round_pipeline):
    pipeline = round_pipeline()
    tag = pipeline.config.checkpoint.save_tag
    _touch_pair(pipeline.config.model_path, tag)
    pipeline.config.checkpoint.load_tag = tag
    pipeline.run_state.completed_rounds = [1]
    pipeline.run_state.stages_done = [STAGE_VAE_ROUNDS, STAGE_FINAL_SAVE]
    pipeline._persist_run_state()

    def vanish(path):
        os.remove(path)
        raise OSError(f"No file or directory found at {path}")

    train.tf.keras.models.load_model.side_effect = vanish
    with pytest.raises(ResumeRefusedError) as refused:
        round_pipeline()

    message = str(refused.value)
    assert "is missing or incomplete." in message.splitlines()[0]
    assert (
        "The manifest records final_save as done. Restore trusted copies of the missing files, "
        "or start a new run (launch without --load-tag, --load-dir, --start-round and "
        "--restart-tag)." in message
    )
    assert "If the error was temporary" not in message


def test_load_models_keeps_the_read_error_when_the_path_cannot_be_examined(
    round_pipeline, monkeypatch
):
    pipeline = round_pipeline()
    model_dir = Path(pipeline.config.model_path)
    _touch_pair(model_dir, "final")
    encoder = str(model_dir / "vae_encoder_final.keras")
    train.tf.keras.models.load_model.side_effect = PermissionError("search permission lost")
    stat = os.stat

    def no_access(path, *args, **kwargs):
        if str(path) == encoder:
            raise PermissionError("search permission lost")
        return stat(path, *args, **kwargs)

    # Armed after the pair was found, as a permission lost between the check and the read.
    resolve = train._resolve_load_tag

    def resolve_then_lose_access(base_dir, tag):
        resolved = resolve(base_dir, tag)
        monkeypatch.setattr(train.os, "stat", no_access)
        return resolved

    monkeypatch.setattr(train, "_resolve_load_tag", resolve_then_lose_access)
    with pytest.raises(train._ModelReadError) as failed:
        pipeline.load_models()

    assert failed.value.path == encoder
    assert str(failed.value) == f"Cannot load {encoder}: PermissionError: search permission lost"


@pytest.mark.parametrize("route", ["round", "read-then-fit", "fit-then-read", "fit-then-fit"])
def test_weight_shape_error_on_a_checkpoint_names_the_pair(round_pipeline, route):
    """A pair that reads back and does not fit the model: the first route is the round chosen
    from the manifest; the others are the planned final pair followed by the fallback round,
    named by what fails at each (a read, or the fit)."""
    pipeline = round_pipeline()
    config = pipeline.config
    tag = config.checkpoint.save_tag
    file_tag = display_tag(tag, get_machine_name())
    model_dir = Path(config.model_path)
    checkpoint_dir = model_dir / "checkpoints"
    round_pair = [checkpoint_dir / f"vae_{part}_round_01.keras" for part in ("encoder", "decoder")]
    final_pair = [model_dir / f"vae_{part}_{file_tag}.keras" for part in ("encoder", "decoder")]
    _touch_pair(checkpoint_dir, "round_01")
    if route != "round":
        _touch_pair(model_dir, tag)
        config.checkpoint.load_tag = tag
    if route == "read-then-fit":
        final_pair[0].write_bytes(b"truncated archive")
    if route == "fit-then-read":
        round_pair[0].write_bytes(b"truncated archive")
    pipeline.run_state.completed_rounds = [1]
    pipeline.run_state.stages_done = [STAGE_VAE_ROUNDS]
    pipeline._persist_run_state()

    def read(path):
        if Path(path).read_bytes() == b"truncated archive":
            raise ValueError("truncated archive")
        return Mock()

    train.tf.keras.models.load_model.side_effect = read
    mismatch = ValueError("incompatible weight shapes")
    pipeline.vae.encoder.set_weights.side_effect = mismatch

    with pytest.raises(ResumeRefusedError) as refused:
        round_pipeline()

    message = str(refused.value)
    lines = message.splitlines()
    repeat = "If the error was temporary, the same command can be repeated."
    new_run = (
        "start a new run (launch without --load-tag, --load-dir, --start-round and --restart-tag)."
    )
    shared = "so a round file found there now may be another run's."
    fit = "ValueError: incompatible weight shapes"
    round_text = f"({round_pair[0]}, {round_pair[1]})"
    final_text = f"({final_pair[0]}, {final_pair[1]})"
    if route == "round":
        assert refused.value.__cause__ is mismatch
        assert (
            lines[0]
            == f"Cannot load requested weights from the checkpoint pair {round_text}: {fit}"
        )
        assert "restore trusted copies" not in message
        assert "To seed a new run from a trusted earlier checkpoint" in message
        assert repeat not in message
    elif route == "read-then-fit":
        assert lines[0] == f"Cannot load {final_pair[0]}: ValueError: truncated archive"
        assert lines[1] == repeat
        assert (
            lines[2] == f"Cannot load weights from the fallback checkpoint pair {round_text}: {fit}"
        )
        assert lines[-1] == (
            f"Restore a trusted copy of the final pair to resume this run, or {new_run}"
        )
    elif route == "fit-then-read":
        assert (
            lines[0]
            == f"Cannot load requested weights from the checkpoint pair {final_text}: {fit}"
        )
        assert lines[1] == (
            f"Fallback checkpoint: Cannot load {round_pair[0]}: ValueError: truncated archive "
            f"(the other checkpoint file is {round_pair[1]})"
        )
        assert lines[2] == repeat
        assert lines[-1] == f"To go on, {new_run}"
    else:
        assert (
            lines[0]
            == f"Cannot load requested weights from the checkpoint pair {final_text}: {fit}"
        )
        assert (
            lines[1] == f"Cannot load weights from the fallback checkpoint pair {round_text}: {fit}"
        )
        assert lines[-1] == f"To go on, {new_run}"
        assert "Restore" not in message and repeat not in message
    assert message.count(repeat) == (0 if route in {"round", "fit-then-fit"} else 1)
    if route != "round":
        assert lines[-2].endswith(shared)


@pytest.mark.parametrize("boundary", ["resolve_tag", "load_model"])
def test_shutdown_during_planned_load_keeps_original_cause(round_pipeline, monkeypatch, boundary):
    config = get_config()
    config.checkpoint.load_tag = "round_05"
    config.checkpoint.load_dir = "checkpoints"
    _touch_pair(Path(config.model_path) / "checkpoints", "round_05")
    error = OSError("interrupted while loading")

    with monkeypatch.context() as patch:

        def fail(*args):
            patch.setattr(
                ResourceManager, "_instance", types.SimpleNamespace(_signal_exit_status=143)
            )
            raise error

        if boundary == "resolve_tag":
            patch.setattr(train, "_resolve_load_tag", fail)
        else:
            patch.setattr(train.tf.keras.models, "load_model", fail)
        with pytest.raises(ShutdownRequested) as stopped:
            round_pipeline()

    assert stopped.value.args == (143,)
    assert stopped.value.__cause__ is error


def test_save_models_sweeps_both_abandoned_temporaries_before_writing(round_pipeline, monkeypatch):
    pipeline = round_pipeline()
    model_dir = Path(pipeline.config.model_path)
    tag = display_tag(pipeline.config.checkpoint.save_tag, get_machine_name())
    monkeypatch.setattr(owned_tmp, "process_table_is_ours", lambda: True)
    monkeypatch.setattr(owned_tmp, "_process_start", lambda pid: 100)
    abandoned = [
        Path(owned_tmp.build_tmp_path(str(model_dir / f"vae_{model}_{tag}.keras"), suffix=".keras"))
        for model in ("encoder", "decoder")
    ]
    for path in abandoned:
        path.write_bytes(b"abandoned")
    monkeypatch.setattr(owned_tmp, "_process_start", lambda pid: None)

    def save(path):
        assert not any(tmp.exists() for tmp in abandoned)
        Path(path).write_bytes(b"model")

    pipeline.vae.encoder.save.side_effect = save
    pipeline.vae.decoder.save.side_effect = save
    pipeline.save_models()


def test_save_models_publishes_only_the_two_model_files(round_pipeline):
    pipeline = round_pipeline()
    tag = display_tag(pipeline.config.checkpoint.save_tag, get_machine_name())
    model_dir = Path(pipeline.config.model_path) / "clean"

    pipeline.save_models(dir="clean")

    assert {path.name: path.read_bytes() for path in model_dir.iterdir()} == {
        f"vae_encoder_{tag}.keras": b"encoder",
        f"vae_decoder_{tag}.keras": b"decoder",
    }


def test_stop_between_model_replacements_leaves_complete_files(round_pipeline, monkeypatch):
    pipeline = round_pipeline()
    model_dir = Path(pipeline.config.model_path)
    tag = display_tag(pipeline.config.checkpoint.save_tag, get_machine_name())
    encoder, decoder = (model_dir / f"vae_{name}_{tag}.keras" for name in ("encoder", "decoder"))
    encoder.write_bytes(b"previous encoder")
    decoder.write_bytes(b"previous decoder")
    replace = os.replace

    def stop_at_decoder(source, target):
        if Path(target) == decoder:
            raise OSError("stopped between the replacements")
        replace(source, target)

    monkeypatch.setattr(train.os, "replace", stop_at_decoder)
    with pytest.raises(OSError, match="stopped between the replacements"):
        pipeline.save_models()

    assert encoder.read_bytes() == b"encoder"
    assert decoder.read_bytes() == b"previous decoder"
    assert "final" not in pipeline.run_state.checkpoint_digests
    assert "final" not in load_run_state(pipeline._run_state_path).checkpoint_digests
    assert not list(model_dir.glob("*.tmp.keras"))

    monkeypatch.setattr(train.os, "replace", replace)
    pipeline.save_models()
    assert encoder.read_bytes() == b"encoder"
    assert decoder.read_bytes() == b"decoder"


@pytest.mark.parametrize("part", ["encoder", "decoder"])
@pytest.mark.parametrize("previous", [False, True], ids=["absent", "existing"])
def test_model_save_failure_leaves_destination_intact(round_pipeline, part, previous):
    pipeline = round_pipeline()
    model_dir = Path(pipeline.config.model_path)
    tag = display_tag(pipeline.config.checkpoint.save_tag, get_machine_name())
    targets = [model_dir / f"vae_{name}_{tag}.keras" for name in ("encoder", "decoder")]
    if previous:
        for target in targets:
            target.write_bytes(b"previous weights")
    attempted = []

    def fail(path):
        attempted.append(Path(path))
        Path(path).write_bytes(b"truncated archive")
        raise OSError("disk full")

    getattr(pipeline.vae, part).save.side_effect = fail
    with pytest.raises(OSError, match="disk full"):
        pipeline.save_models()

    assert [target.read_bytes() if target.exists() else None for target in targets] == [
        b"previous weights" if previous else None
    ] * 2
    assert attempted[0].parent == model_dir
    assert attempted[0].name.endswith(".tmp.keras")
    assert not attempted[0].exists()
    assert not list(model_dir.glob("*.tmp.keras"))


@pytest.mark.parametrize("misfiled_manifest", [False, True])
def test_missing_resume_manifest_preserves_artifacts(
    round_pipeline, tmp_path, caplog, misfiled_manifest
):
    config = get_config()
    tag = config.checkpoint.save_tag
    config.checkpoint.load_tag = tag
    file_tag = display_tag(tag, get_machine_name())
    round_dir = tmp_path / "round_data" / file_tag / "round_01"
    plots = Path(config.output_path) / "plots" / "training" / file_tag / "checkpoints"
    checkpoint_dir = Path(config.model_path) / "checkpoints"
    for directory, filename in (
        (round_dir, "data.npy"),
        (plots, "loss_round_01.png"),
        (checkpoint_dir, "vae_encoder_round_01.keras"),
    ):
        directory.mkdir(parents=True)
        (directory / filename).write_bytes(b"previous output")
    other_tag = "train_20260101_130000"
    save_run_state(
        TrainingRunState(tag=other_tag, run_start_time=1.0),
        run_state_path(
            config.output_path,
            file_tag if misfiled_manifest else display_tag(other_tag, get_machine_name()),
        ),
    )
    before = _snapshot_tree(tmp_path)

    with (
        caplog.at_level(logging.INFO, logger="aetherscan.train"),
        pytest.raises(FileNotFoundError) as refused,
    ):
        round_pipeline()

    assert _snapshot_tree(tmp_path) == before
    assert config.checkpoint.load_tag == tag
    assert "Resetting config.checkpoint" not in caplog.text
    message = str(refused.value)
    assert "Start a new run without --load-tag" in message
    assert "readable manifest" in message
    assert "--load-dir checkpoints --load-tag round_XX" in message


@pytest.mark.parametrize(
    ("use_override", "manifest_location", "reaches_logger"),
    [
        pytest.param(True, "override", True, id="cli-path"),
        pytest.param(False, "configured", True, id="configured-path"),
        pytest.param(True, "configured", False, id="cli-path-ignores-configured"),
        pytest.param(False, "override", False, id="configured-path-ignores-other-location"),
        pytest.param(True, None, False, id="missing"),
    ],
)
def test_cli_checks_resume_manifest_at_selected_output_path(
    monkeypatch, capsys, tmp_path, use_override, manifest_location, reaches_logger
):
    tag = "train_20260101_120000"
    file_tag = display_tag(tag, get_machine_name())
    config = get_config()
    override = tmp_path / "override"
    argv = ["aetherscan", "train", "--load-tag", tag]
    if use_override:
        argv += ["--output-path", str(override)]
    monkeypatch.setattr(sys, "argv", argv)
    if manifest_location is not None:
        output_path = override if manifest_location == "override" else Path(config.output_path)
        save_run_state(
            TrainingRunState(tag=tag, run_start_time=1.0),
            run_state_path(str(output_path), file_tag),
        )
    config.training.round_data_dir = str(tmp_path / "round_data")
    producer_record = tmp_path / "round_data" / file_tag / "producer.json.tmp"
    producer_record.parent.mkdir(parents=True)
    producer_record.write_bytes(b"unfinished record")
    init_logger = Mock(side_effect=ValueError("startup reached"))
    monkeypatch.setattr(main, "init_logger", init_logger)

    with pytest.raises(SystemExit) as refused:
        main.main()

    assert refused.value.code == 1
    assert producer_record.read_bytes() == b"unfinished record"
    if reaches_logger:
        output_path = override if use_override else Path(config.output_path)
        log_path = output_path / "logs" / f"aetherscan_{file_tag}.log"
        init_logger.assert_called_once_with(log_path=str(log_path), append=True)
    else:
        init_logger.assert_not_called()
        message = capsys.readouterr().err
        assert "readable manifest" in message
        assert "--load-dir checkpoints --load-tag round_XX" in message


def test_train_command_does_not_retry_refused_resume(monkeypatch, caplog):
    config = get_config()
    config.training.max_retries = 3
    refusal = ResumeRefusedError("Cannot resume run under the changed training configuration")
    construct = Mock(side_effect=refusal)
    sleep = Mock()
    monkeypatch.setattr(train, "TrainingPipeline", construct)
    monkeypatch.setattr(main, "time", types.SimpleNamespace(sleep=sleep))
    monkeypatch.setattr(main, "setup_gpu_strategy", object)
    monkeypatch.setattr(main, "stage_timer", lambda *args: nullcontext())
    monkeypatch.setattr(
        main, "DataPreprocessor", lambda: types.SimpleNamespace(load_train_data=lambda: np.empty(0))
    )

    with pytest.raises(SystemExit) as refused:
        main.train_command()

    assert refused.value.code == 1
    construct.assert_called_once()
    sleep.assert_not_called()
    assert [record.message for record in caplog.records if str(refusal) in record.message] == [
        str(refusal)
    ]


class TestTrainRandomForestSkipIsLoud:
    def test_pretrained_rf_skip_warns_and_records_source_tag(self, caplog):
        """The is_trained early-return (issue #142) must warn loudly, name the tag the stale
        RF was loaded from, and set the marker main.py uses to qualify the terminal status."""
        pipeline = TrainingPipeline.__new__(TrainingPipeline)
        pipeline.config = get_config()
        pipeline._resumed = False
        pipeline._rf_resume_failure = None
        pipeline.rf_model = types.SimpleNamespace(is_trained=True)
        pipeline._rf_loaded_from_tag = "test_v27"
        pipeline.rf_training_skipped_from_tag = None
        # The skip path winds down a pending producer RF pre-generation (moot once the
        # stage is skipped) — none exists here, the shutdown must be a clean no-op
        pipeline._round_producer = None
        pipeline._rf_producer_request = None

        with caplog.at_level(logging.WARNING, logger="aetherscan.train"):
            pipeline.train_random_forest()

        assert pipeline.rf_training_skipped_from_tag == "test_v27"
        assert any(
            "RF training SKIPPED" in r.message and "test_v27" in r.message for r in caplog.records
        )


class _FakeRfProducer:
    """await_round/shutdown recorder standing in for RoundDataProducer."""

    def __init__(self, log, error=None):
        self._log = log
        self._error = error
        self.shutdown_calls = 0

    def await_round(self, round_idx):
        self._log.append(("await", round_idx))
        if self._error is not None:
            raise self._error
        return {"n_samples": 8}

    def shutdown(self):
        self.shutdown_calls += 1
        self._log.append(("shutdown",))


class _FakeRfDataGenerator:
    """generate_round recorder standing in for DataGenerator on the in-process path."""

    def __init__(self, log):
        self._log = log

    def generate_round(self, paths, n_samples, snr_base, snr_range, round_num=None):
        self._log.append(("generate", paths.round_dir, n_samples, snr_base, snr_range, round_num))


class TestObtainRfDataset:
    """_obtain_rf_dataset composes producer await -> shutdown -> manifest reuse ->
    in-process fallback. Every resume/fallback path is pinned: producer-success,
    producer-error (falls back in-process), no-producer fresh generation, valid-dir
    reuse, and the defensive request-less-producer wind-down."""

    def _pipeline(self, log, producer=None, request=None):
        pipeline = TrainingPipeline.__new__(TrainingPipeline)
        pipeline.config = get_config()
        pipeline.config.training.num_training_rounds = 20
        pipeline._round_producer = producer
        pipeline._rf_producer_request = request
        pipeline.data_generator = _FakeRfDataGenerator(log)
        return pipeline

    def _patch_validate(self, monkeypatch, log, manifest):
        def _validate(paths, *, expected_n_samples, expected_array_dtype, expected_normalization):
            assert expected_normalization == get_config().data.normalization
            log.append(("validate", paths.round_dir, expected_n_samples, expected_array_dtype))
            return manifest

        monkeypatch.setattr("aetherscan.train.validate_done_manifest", _validate)

    def _rf_paths(self, tmp_path):
        return RoundDataPaths(round_dir=os.path.join(str(tmp_path), "rf"), round_idx=0)

    def test_producer_success_reuses_result_without_regenerating(self, tmp_path, monkeypatch):
        log = []
        producer = _FakeRfProducer(log)
        pipeline = self._pipeline(log, producer=producer, request=21)
        self._patch_validate(monkeypatch, log, manifest={"n_samples": 8})
        rf_paths = self._rf_paths(tmp_path)

        pipeline._obtain_rf_dataset(rf_paths, 8, 10.0, 40.0)

        # Await precedes the manifest check (validating mid-write would race the
        # fallback's regeneration against live producer writes), shutdown lands exactly
        # once, and the producer's dataset is consumed without a regeneration
        assert log == [
            ("await", 21),
            ("shutdown",),
            ("validate", rf_paths.round_dir, 8, pipeline.config.training.round_array_dtype),
        ]
        assert producer.shutdown_calls == 1
        assert pipeline._round_producer is None
        assert pipeline._rf_producer_request is None

    def test_producer_error_falls_back_to_in_process_generation(self, tmp_path, monkeypatch):
        log = []
        producer = _FakeRfProducer(log, error=RuntimeError("producer exploded"))
        pipeline = self._pipeline(log, producer=producer, request=21)
        self._patch_validate(monkeypatch, log, manifest=None)
        rf_paths = self._rf_paths(tmp_path)

        pipeline._obtain_rf_dataset(rf_paths, 8, 10.0, 40.0)

        # Producer failure still shuts it down exactly once, then the unchanged
        # in-process path runs with the same num_training_rounds+1 sentinel round_num
        assert log == [
            ("await", 21),
            ("shutdown",),
            ("validate", rf_paths.round_dir, 8, pipeline.config.training.round_array_dtype),
            ("generate", rf_paths.round_dir, 8, 10.0, 40.0, 21),
        ]
        assert producer.shutdown_calls == 1
        assert pipeline._round_producer is None

    def test_no_producer_generates_in_process(self, tmp_path, monkeypatch):
        # Overlap disabled, sequential mode, or a resumed run entering rf_train directly
        # (startup cleanup deleted any stale rf dir, so validation fails and regenerates)
        log = []
        pipeline = self._pipeline(log, producer=None, request=None)
        self._patch_validate(monkeypatch, log, manifest=None)
        rf_paths = self._rf_paths(tmp_path)

        pipeline._obtain_rf_dataset(rf_paths, 8, 10.0, 40.0)

        assert log == [
            ("validate", rf_paths.round_dir, 8, pipeline.config.training.round_array_dtype),
            ("generate", rf_paths.round_dir, 8, 10.0, 40.0, 21),
        ]

    def test_no_producer_valid_dir_is_reused(self, tmp_path, monkeypatch):
        log = []
        pipeline = self._pipeline(log, producer=None, request=None)
        pipeline.config.data.normalization = "observation_robust_log"
        self._patch_validate(monkeypatch, log, manifest={"n_samples": 8})

        pipeline._obtain_rf_dataset(self._rf_paths(tmp_path), 8, 10.0, 40.0)

        assert [entry[0] for entry in log] == ["validate"]

    def test_producer_without_pending_request_is_still_shut_down(self, tmp_path, monkeypatch):
        # Defensive: a live producer with no RF request pending must be wound down, not
        # leaked (and not awaited — there is nothing to wait for)
        log = []
        producer = _FakeRfProducer(log)
        pipeline = self._pipeline(log, producer=producer, request=None)
        self._patch_validate(monkeypatch, log, manifest=None)
        rf_paths = self._rf_paths(tmp_path)

        pipeline._obtain_rf_dataset(rf_paths, 8, 10.0, 40.0)

        assert log[0] == ("shutdown",)
        assert not any(entry[0] == "await" for entry in log)
        assert producer.shutdown_calls == 1


@pytest.mark.parametrize("rf_fallback", [False, True])
def test_in_process_rounds_use_configured_normalization(tmp_path, monkeypatch, rf_fallback):
    config = get_config()
    config.data.normalization = "observation_robust_log"
    config.data.width_bin = 128
    config.data.downsample_factor = 1
    config.manager.n_processes = 1
    config.training.signal_injection_chunk_size = 4
    config.training.round_array_dtype = "float32"
    plates = np.random.default_rng(13).uniform(1, 6, (1, 6, 16, 128)).astype(np.float32)
    monkeypatch.setattr(data_generation, "get_db", Mock())
    monkeypatch.setattr(data_generation, "get_manager", Mock())
    monkeypatch.setattr(data_generation, "write_segment_stats", Mock())
    generator = data_generation.DataGenerator(plates)

    if rf_fallback:
        paths = RoundDataPaths(str(tmp_path / "rf"), 0)
        pipeline = TrainingPipeline.__new__(TrainingPipeline)
        pipeline.config = config
        pipeline.data_generator = generator
        pipeline._round_producer = _FakeRfProducer([], error=RuntimeError("producer failed"))
        pipeline._rf_producer_request = config.training.num_training_rounds + 1
        pipeline._obtain_rf_dataset(paths, 4, 10, 5)
    else:
        paths = RoundDataPaths.for_round(str(tmp_path), 1)
        generator.generate_round(paths, 4, 10, 5, round_num=1)

    assert validate_done_manifest(paths, expected_normalization=config.data.normalization)
    # The first main row is the single un-injected sample from this plate.
    expected, params = normalize(config.data.normalization, plates[0])
    actual = load_round_arrays(paths)
    assert actual["labels"][0] == "false_no_signal"
    np.testing.assert_array_equal(actual["concatenated"][0], expected)
    np.testing.assert_array_equal(actual["lognorm"][0], params)


def test_a_refused_start_touches_nothing_else_of_the_tag(tmp_path, monkeypatch):
    # #523: the stale-producer guard runs before the run manifest is written, rows
    # are superseded, checkpoints are archived or a round directory is cleared. A start that
    # is refused because the tag's producer belongs to a run that is still alive must leave
    # that run's state as it found it.
    config = get_config()
    config.checkpoint.save_tag = "train_20260101_000000"
    config.training.round_data_dir = str(tmp_path / "round_data")
    guarded = []

    def _refuse(base_dir):
        guarded.append(base_dir)
        raise RuntimeError("appears to be in use")

    db = Mock()
    monkeypatch.setattr("aetherscan.train.get_db", lambda: db)
    monkeypatch.setattr("aetherscan.train.seed_tensorflow", lambda *args: None)
    monkeypatch.setattr("aetherscan.train.reap_stale_producer", _refuse)
    persist_run_state, setup_directories = Mock(), Mock()
    monkeypatch.setattr(TrainingPipeline, "_persist_run_state", persist_run_state)
    monkeypatch.setattr(TrainingPipeline, "_setup_directories", setup_directories)

    pipeline = TrainingPipeline.__new__(TrainingPipeline)
    with pytest.raises(RuntimeError, match="appears to be in use"):
        TrainingPipeline.__init__(pipeline, background_data=None)

    assert guarded == [
        os.path.join(
            str(tmp_path / "round_data"),
            display_tag("train_20260101_000000", get_machine_name()),
        )
    ]
    persist_run_state.assert_not_called()
    db.mark_superseded.assert_not_called()
    setup_directories.assert_not_called()


def test_vae_training_passes_configured_normalization_to_producer(tmp_path, monkeypatch):
    config = get_config()
    config.data.normalization = "observation_robust_log"
    config.training.overlap_data_generation = True
    config.training.num_training_rounds = 1
    pipeline = TrainingPipeline.__new__(TrainingPipeline)
    pipeline.config = config
    pipeline.db = None
    pipeline._start_round = 1
    pipeline._round_data_base_dir = str(tmp_path)
    pipeline._rf_producer_request = None
    pipeline._round_producer = None
    pipeline.vae = Mock()
    pipeline.vae.optimizer.learning_rate.numpy.return_value = 1e-4
    pipeline.train_round = Mock()
    pipeline.data_generator = types.SimpleNamespace(
        shm=types.SimpleNamespace(name="plates"),
        _background_shape=(1, 6, 16, 128),
        _background_dtype=np.dtype("float32"),
        n_processes=2,
        width_bin=128,
        freq_resolution=2.8,
        time_resolution=18.0,
    )
    producer_class = Mock()
    monkeypatch.setattr("aetherscan.train.RoundDataProducer", producer_class)

    pipeline.train_beta_vae()

    assert producer_class.call_args.kwargs["normalization"] == config.data.normalization
    producer_class.return_value.start.assert_called_once_with()
    producer_class.return_value.request_generation.assert_called_once()


class _PipelineStub:
    """Just enough of TrainingPipeline to drive _calculate_curriculum_snr."""

    # NOTE: this stub intentionally carries only `.config` because _calculate_curriculum_snr
    # reads nothing else today. If that method ever touches another attribute (e.g.
    # self.logger), the stub fails with a bare AttributeError rather than a clear message —
    # extend it (or build a real instance via TrainingPipeline.__new__) at that point.

    def __init__(self, config):
        self.config = config


def _curriculum(round_idx):
    return TrainingPipeline._calculate_curriculum_snr(_PipelineStub(get_config()), round_idx)


class TestCalculateCurriculumSnr:
    @pytest.fixture(autouse=True)
    def _setup_config(self):
        config = get_config()
        config.training.num_training_rounds = 5
        config.training.snr_base = 10
        config.training.initial_snr_range = 40
        config.training.final_snr_range = 10

    def test_linear_endpoints_and_monotonicity(self):
        get_config().training.curriculum_schedule = "linear"
        ranges = [_curriculum(i)[1] for i in range(5)]
        assert ranges[0] == 40
        assert ranges[-1] == 10
        assert all(a >= b for a, b in zip(ranges, ranges[1:], strict=False))
        assert all(base == 10 for base, _ in (_curriculum(i) for i in range(5)))

    def test_linear_midpoint(self):
        get_config().training.curriculum_schedule = "linear"
        # progress = 2/4 = 0.5 -> 40 - 0.5 * 30 = 25
        assert _curriculum(2)[1] == 25

    def test_exponential_endpoints_exact(self):
        config = get_config()
        config.training.curriculum_schedule = "exponential"
        config.training.exponential_decay_rate = -3.0
        assert _curriculum(0)[1] == 40
        assert _curriculum(4)[1] == 10

    def test_exponential_decays_faster_than_linear(self):
        config = get_config()
        config.training.curriculum_schedule = "exponential"
        config.training.exponential_decay_rate = -3.0
        ranges = [_curriculum(i)[1] for i in range(5)]
        assert all(a >= b for a, b in zip(ranges, ranges[1:], strict=False))
        # Exponential front-loads the difficulty ramp: below linear at the midpoint.
        assert ranges[2] < 25

    def test_exponential_rejects_nonnegative_decay_rate(self):
        config = get_config()
        config.training.curriculum_schedule = "exponential"
        config.training.exponential_decay_rate = 0.5
        with pytest.raises(ValueError, match="must be < 0"):
            _curriculum(1)

    def test_step_schedule(self):
        config = get_config()
        config.training.curriculum_schedule = "step"
        config.training.step_easy_rounds = 2
        config.training.step_hard_rounds = 3
        assert [_curriculum(i)[1] for i in range(5)] == [40, 40, 10, 10, 10]

    def test_step_schedule_rejects_bad_sum(self):
        config = get_config()
        config.training.curriculum_schedule = "step"
        config.training.step_easy_rounds = 2
        config.training.step_hard_rounds = 2  # 2 + 2 != 5
        with pytest.raises(ValueError, match="must equal total_rounds"):
            _curriculum(0)

    def test_single_round_returns_initial_range(self):
        config = get_config()
        config.training.num_training_rounds = 1
        config.training.curriculum_schedule = "linear"
        assert _curriculum(0) == (10, 40)

    def test_unknown_schedule_raises(self):
        get_config().training.curriculum_schedule = "sigmoid"
        with pytest.raises(ValueError, match="invalid"):
            _curriculum(0)


class TestArchiveDirectory:
    @pytest.fixture
    def archive_timestamp(self, monkeypatch):
        fixed_time = train.datetime(2026, 12, 31, 12, 34, 56)
        monkeypatch.setattr(train, "datetime", types.SimpleNamespace(now=lambda: fixed_time))
        return "20261231_123456"

    @pytest.fixture
    def directory_flock(self, tmp_path):
        """Skip a test of the lock itself where a directory cannot be locked (NFS)."""
        import fcntl  # noqa: PLC0415

        probe_fd = os.open(tmp_path, os.O_RDONLY)
        try:
            fcntl.flock(probe_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            pytest.skip(f"flock on a directory is unsupported here ({e})")
        finally:
            os.close(probe_fd)

    @staticmethod
    def _assert_directory_unlocked(base):
        import fcntl  # noqa: PLC0415

        probe_fd = os.open(base, os.O_RDONLY)
        try:
            fcntl.flock(probe_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise
        except OSError:
            # This file system cannot lock a directory, and the function does not either.
            pass
        finally:
            os.close(probe_fd)

    def test_empty_directory_is_noop(self, tmp_path):
        base = tmp_path / "plots"
        archive_directory(str(base))
        assert base.exists()
        assert list(base.iterdir()) == []

    def test_fresh_run_moves_files_to_archive(self, tmp_path):
        base = tmp_path / "plots"
        base.mkdir()
        (base / "a.png").write_text("a")
        (base / "b.png").write_text("b")
        (base / "subdir").mkdir()  # not in target_dirs -> untouched

        archive_directory(str(base), round_num=1)

        remaining = {p.name for p in base.iterdir()}
        assert remaining == {"archive", "subdir"}
        archived = list((base / "archive").iterdir())
        assert len(archived) == 1  # one timestamped snapshot
        assert {p.name for p in archived[0].iterdir()} == {"a.png", "b.png"}

    def test_resume_copies_then_deletes_rounds_geq(self, tmp_path):
        base = tmp_path / "checkpoints"
        base.mkdir()
        for tag in ("round_01", "round_02", "round_03"):
            (base / f"vae_encoder_{tag}.keras").write_text("stub")
        (base / "notes.txt").write_text("keep me")

        archive_directory(str(base), round_num=2)

        remaining = {p.name for p in base.iterdir()}
        # Rounds >= 2 deleted; round_01 and non-round files kept.
        assert remaining == {"archive", "vae_encoder_round_01.keras", "notes.txt"}
        # Everything (including the later-deleted files) was backed up first.
        snapshot = next((base / "archive").iterdir())
        assert {p.name for p in snapshot.iterdir()} == {
            "vae_encoder_round_01.keras",
            "vae_encoder_round_02.keras",
            "vae_encoder_round_03.keras",
            "notes.txt",
        }

    def test_target_dirs_moved_and_recreated_empty(self, tmp_path):
        base = tmp_path / "tb"
        (base / "train").mkdir(parents=True)
        (base / "train" / "events.1").write_text("x")
        (base / "validation").mkdir()

        archive_directory(str(base), target_dirs=["train"], round_num=1)

        assert (base / "train").exists()
        assert list((base / "train").iterdir()) == []  # replaced with an empty dir
        assert (base / "validation").exists()  # not a target -> untouched
        snapshot = next((base / "archive").iterdir())
        assert (snapshot / "train" / "events.1").exists()

    def test_fresh_runs_in_same_second_archive_separately(self, tmp_path, archive_timestamp):
        archive = tmp_path / "archive"
        encoder = "vae_encoder_round_01.keras"
        snapshots = (
            (archive_timestamp, {encoder: b"first", "first.txt": b"a"}),
            (f"{archive_timestamp}_01", {encoder: b"second", "second.txt": b"b"}),
            (f"{archive_timestamp}_02", {"third.txt": b"c"}),
        )
        for _, files in snapshots:
            for name, data in files.items():
                (tmp_path / name).write_bytes(data)
            archive_directory(str(tmp_path))
            self._assert_directory_unlocked(tmp_path)

        assert {path.name for path in archive.iterdir()} == {name for name, _ in snapshots}
        for name, files in snapshots:
            assert {path.name: path.read_bytes() for path in (archive / name).iterdir()} == files

    def test_resumes_in_same_second_archive_separately(self, tmp_path, archive_timestamp):
        archive = tmp_path / "archive"
        encoder = "vae_encoder_round_01.keras"
        first = {encoder: b"first", "vae_decoder_round_02.keras": b"old"}
        second = {encoder: b"second", "vae_decoder_round_03.keras": b"new"}
        for files in (first, second):
            for name, data in files.items():
                (tmp_path / name).write_bytes(data)
            archive_directory(str(tmp_path), round_num=2)
            self._assert_directory_unlocked(tmp_path)

        assert {path.name for path in archive.iterdir()} == {
            archive_timestamp,
            f"{archive_timestamp}_01",
        }
        for name, files in ((archive_timestamp, first), (f"{archive_timestamp}_01", second)):
            assert {path.name: path.read_bytes() for path in (archive / name).iterdir()} == files

    @pytest.mark.usefixtures("directory_flock")
    @pytest.mark.parametrize(("operation", "round_num"), [("move", 1), ("copy2", 2)])
    @pytest.mark.parametrize("fails", [False, True], ids=["success", "error"])
    def test_locks_directory_during_work(self, tmp_path, monkeypatch, operation, round_num, fails):
        import fcntl  # noqa: PLC0415

        (tmp_path / "vae_encoder_round_02.keras").write_bytes(b"checkpoint")
        original = getattr(train.shutil, operation)
        probe_fd = os.open(tmp_path, os.O_RDONLY)

        def probe_during_work(src, dst):
            # Even a shared request is refused: the lock held is exclusive.
            for request in (fcntl.LOCK_SH, fcntl.LOCK_EX):
                with pytest.raises(BlockingIOError):
                    fcntl.flock(probe_fd, request | fcntl.LOCK_NB)
            if fails:
                raise RuntimeError("archive work failed")
            return original(src, dst)

        try:
            monkeypatch.setattr(train.shutil, operation, probe_during_work)
            expected = pytest.raises(RuntimeError, match="archive work failed")
            with expected if fails else nullcontext():
                archive_directory(str(tmp_path), round_num=round_num)
            fcntl.flock(probe_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(probe_fd)

    def test_second_start_with_no_files_creates_no_folder(
        self, tmp_path, caplog, archive_timestamp
    ):
        (tmp_path / "a.png").write_bytes(b"plot")
        archive_directory(str(tmp_path))
        self._assert_directory_unlocked(tmp_path)
        caplog.clear()

        with caplog.at_level(logging.INFO, logger=train.__name__):
            archive_directory(str(tmp_path))

        assert {path.name for path in (tmp_path / "archive").iterdir()} == {archive_timestamp}
        # Where a directory cannot be locked the function also warns, so look for the line.
        assert f"Directory {tmp_path} is empty, nothing to archive" in caplog.messages

    @pytest.mark.parametrize("round_num", [1, 2])
    def test_archive_names_exhausted(self, tmp_path, archive_timestamp, round_num):
        archive = tmp_path / "archive"
        names = {archive_timestamp} | {
            f"{archive_timestamp}_{suffix:02d}" for suffix in range(1, 100)
        }
        for name in names:
            (archive / name).mkdir(parents=True)
        source = tmp_path / "vae_encoder_round_02.keras"
        source.write_bytes(b"checkpoint")

        with pytest.raises(FileExistsError) as exc:
            archive_directory(str(tmp_path), round_num=round_num)

        assert str(archive) in str(exc.value)
        assert archive_timestamp in str(exc.value)
        assert source.read_bytes() == b"checkpoint"
        assert {path.name for path in archive.iterdir()} == names
        assert not any(archive.glob("*/*"))

    @pytest.mark.usefixtures("directory_flock")
    def test_waits_for_another_startup(self, tmp_path, monkeypatch, caplog):
        import fcntl  # noqa: PLC0415
        import time  # noqa: PLC0415

        source = tmp_path / "a.png"
        source.write_bytes(b"plot")
        flock = fcntl.flock
        holder_fd = os.open(tmp_path, os.O_RDONLY)
        flock(holder_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        waiting = threading.Event()
        released = threading.Event()

        def release_lock():
            waiting.wait(timeout=2)
            time.sleep(0.05)
            os.close(holder_fd)
            released.set()

        def bounded_flock(fd, operation):
            if operation == fcntl.LOCK_EX:
                # Verify contention, then give the blocking request a test-only deadline.
                with pytest.raises(BlockingIOError):
                    flock(fd, operation | fcntl.LOCK_NB)
                assert source.exists()
                waiting.set()
                assert released.wait(timeout=2), "archiving lock was not released"
            flock(fd, operation | fcntl.LOCK_NB)

        monkeypatch.setattr(fcntl, "flock", bounded_flock)
        holder = threading.Thread(target=release_lock, daemon=True)
        holder.start()
        try:
            with caplog.at_level(logging.INFO, logger=train.__name__):
                archive_directory(str(tmp_path))
            assert waiting.is_set(), "archiving did not request a blocking lock"
        finally:
            waiting.set()
            holder.join(timeout=3)
        assert not holder.is_alive()
        assert [message for message in caplog.messages if message.startswith("Waiting")] == [
            f"Waiting for another start-up's archiving of {tmp_path}"
        ]
        assert not source.exists()
        (snapshot,) = (tmp_path / "archive").iterdir()
        assert (snapshot / "a.png").read_bytes() == b"plot"

    def test_unsupported_flock_warns_and_archives(self, tmp_path, monkeypatch, caplog):
        import fcntl  # noqa: PLC0415

        def unsupported(*args):
            raise OSError(errno.EOPNOTSUPP, "flock unsupported")

        monkeypatch.setattr(fcntl, "flock", unsupported)
        source = tmp_path / "a.png"
        source.write_bytes(b"plot")

        with caplog.at_level(logging.WARNING, logger=train.__name__):
            archive_directory(str(tmp_path))

        (warning,) = [record for record in caplog.records if record.levelno == logging.WARNING]
        assert str(tmp_path) in warning.message
        assert "two start-ups at the same moment could interleave" in warning.message
        assert not source.exists()
        (snapshot,) = (tmp_path / "archive").iterdir()
        assert (snapshot / "a.png").read_bytes() == b"plot"


class TestEncoderTrainedHeuristics:
    @staticmethod
    def _dense_model(initializer, units=256, input_dim=256):
        import tensorflow as tf  # noqa: PLC0415

        model = tf.keras.Sequential(
            [
                tf.keras.layers.Input(shape=(input_dim,)),
                tf.keras.layers.Dense(units, kernel_initializer=initializer),
            ]
        )
        return model

    def test_expected_std_he_normal(self):
        from tensorflow.keras.initializers import HeNormal  # noqa: PLC0415

        model = self._dense_model(HeNormal(seed=0), units=4, input_dim=8)
        expected = compute_expected_std(model.layers[-1])
        assert expected == pytest.approx(np.sqrt(2.0 / 8))

    def test_expected_std_glorot_normal(self):
        from tensorflow.keras.initializers import GlorotNormal  # noqa: PLC0415

        model = self._dense_model(GlorotNormal(seed=0), units=4, input_dim=8)
        expected = compute_expected_std(model.layers[-1])
        assert expected == pytest.approx(np.sqrt(2.0 / (8 + 4)))

    def test_expected_std_unknown_initializer_returns_none(self):
        model = self._dense_model("glorot_uniform", units=4, input_dim=8)
        assert compute_expected_std(model.layers[-1]) is None

    def test_fresh_encoder_reports_untrained(self):
        from tensorflow.keras.initializers import HeNormal  # noqa: PLC0415

        # 256x256 kernel: sampling noise on the std is ~0.3%, far under the 20% threshold.
        model = self._dense_model(HeNormal(seed=0))
        assert check_encoder_trained(model) is False

    def test_scaled_weights_report_trained(self):
        from tensorflow.keras.initializers import HeNormal  # noqa: PLC0415

        model = self._dense_model(HeNormal(seed=0))
        layer = model.layers[-1]
        kernel, bias = layer.get_weights()
        layer.set_weights([kernel * 3.0, bias])  # 200% deviation from expected std
        assert check_encoder_trained(model) is True


class TestCheckValAucFloor:
    """check_val_auc_floor: the opt-in RF val-ROC-AUC quality gate (issue #139 Gate 1)."""

    def test_disabled_by_default_computes_nothing(self, caplog):
        # Single-class labels would make roc_auc_score raise — proving the disabled gate
        # (min_val_auc=0.0) returns early without computing any metric.
        labels = np.ones(4, dtype=np.int64)
        probas = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
        with caplog.at_level(logging.INFO, logger="aetherscan.train"):
            result = check_val_auc_floor(labels, probas, min_val_auc=0.0, tag="test_v1")
        assert result is None
        assert not caplog.records

    def test_floor_met_returns_auc_without_warning(self, caplog):
        labels = np.array([0, 0, 1, 1], dtype=np.int64)
        probas = np.array([0.1, 0.2, 0.8, 0.9], dtype=np.float32)  # perfect separation
        with caplog.at_level(logging.INFO, logger="aetherscan.train"):
            result = check_val_auc_floor(labels, probas, min_val_auc=0.9, tag="test_v1")
        assert result == pytest.approx(1.0)
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert any("Model quality gate passed" in r.message for r in caplog.records)

    def test_floor_unmet_warns_loudly(self, caplog):
        labels = np.array([0, 0, 1, 1], dtype=np.int64)
        probas = np.array([0.9, 0.8, 0.2, 0.1], dtype=np.float32)  # inverted separation
        with caplog.at_level(logging.WARNING, logger="aetherscan.train"):
            result = check_val_auc_floor(labels, probas, min_val_auc=0.9, tag="test_v1")
        assert result == pytest.approx(0.0)
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert "min_val_auc" in warnings[0].message
        assert "rf_eval_artifacts_test_v1.joblib" in warnings[0].message

    def test_single_class_labels_with_gate_enabled_warns_instead_of_raising(self, caplog):
        # roc_auc_score raises ValueError on single-class labels; with the gate enabled the
        # guard must warn and return None rather than let that escape (mirrors
        # compute_rf_eval_metrics' identical guard in rf_metrics.py).
        labels = np.ones(4, dtype=np.int64)
        probas = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
        with caplog.at_level(logging.WARNING, logger="aetherscan.train"):
            result = check_val_auc_floor(labels, probas, min_val_auc=0.9, tag="test_v1")
        assert result is None
        assert any(
            "single-class" in r.message and "cannot be evaluated" in r.message
            for r in caplog.records
        )


class TestPlotRfDiagnosticsOverlap:
    """plot_rf_diagnostics overlaps the SHAP computation (background thread) with the five
    non-SHAP plots: the SHAP plots run only after the thread joins, and a SHAP-compute failure
    is recorded once per SHAP plot exactly as the sequential path would have recorded it."""

    NON_SHAP = [
        "plot_rf_confusion_matrices",
        "plot_rf_classification_curves",
        "plot_rf_calibration_curve",
        "plot_rf_ensemble_accuracy_curve",
        "plot_rf_latent_decision_boundary",
    ]
    SHAP = [
        "plot_rf_shap_summary",
        "plot_rf_shap_dependence",
        "plot_rf_shap_interactions",
        "plot_rf_shap_loss_monitoring",
        "plot_rf_shap_explanation_clustering",
    ]

    @staticmethod
    def _recorder(log, name):
        def _record():
            log.append(name)

        return _record

    def _pipeline(self, log, shap_compute=None, artifacts_error=None):
        pipeline = TrainingPipeline.__new__(TrainingPipeline)
        for name in self.NON_SHAP + self.SHAP:
            setattr(pipeline, name, self._recorder(log, name))

        def _load_artifacts(tag=None):
            if artifacts_error is not None:
                raise artifacts_error
            log.append("load_artifacts")
            return {"tag": "test_v1"}

        pipeline._load_rf_eval_artifacts = _load_artifacts
        pipeline._compute_or_load_shap_values = shap_compute or (
            lambda artifacts: log.append("shap_done")
        )
        return pipeline

    def test_shap_plots_wait_for_background_compute(self):
        # The stubbed SHAP compute refuses to finish until the last non-SHAP plot releases it,
        # so "shap_done" preceding every SHAP plot in the log proves the join, and the non-SHAP
        # names preceding "shap_done" prove they were not serialized behind the compute.
        log = []
        release = threading.Event()

        def _shap_compute(artifacts):
            assert release.wait(timeout=30), "non-SHAP plots never released the SHAP stub"
            log.append("shap_done")

        pipeline = self._pipeline(log, shap_compute=_shap_compute)

        def _last_non_shap_plot():
            log.append("plot_rf_latent_decision_boundary")
            release.set()

        pipeline.plot_rf_latent_decision_boundary = _last_non_shap_plot

        pipeline.plot_rf_diagnostics()

        assert log == ["load_artifacts", *self.NON_SHAP, "shap_done", *self.SHAP]

    def test_shap_failure_records_every_shap_plot_and_spares_the_rest(self, caplog):
        log = []

        def _shap_compute(artifacts):
            raise RuntimeError("SHAP exploded")

        pipeline = self._pipeline(log, shap_compute=_shap_compute)
        with (
            caplog.at_level(logging.ERROR, logger="aetherscan.train"),
            pytest.raises(RuntimeError) as excinfo,
        ):
            pipeline.plot_rf_diagnostics()

        # All five SHAP plot names failed, in order — the same bookkeeping the sequential path
        # produces when each plot hits the same compute error — and each got the per-plot
        # "Failed to execute" record; the non-SHAP successes are untouched.
        assert str(excinfo.value) == "5 plot(s) failed: " + ", ".join(self.SHAP)
        assert [entry for entry in log if entry in self.NON_SHAP] == self.NON_SHAP
        assert not any(entry in self.SHAP for entry in log)  # never invoked without values
        for name in self.SHAP:
            assert any(
                f"Failed to execute {name}: SHAP exploded" in r.message for r in caplog.records
            )

    @pytest.mark.parametrize(
        "error",
        [ShutdownRequested(143), KeyboardInterrupt(), SystemExit(3)],
        ids=["stop-request", "ctrl-c", "system-exit"],
    )
    def test_base_exception_in_the_shap_thread_with_a_stop_requested(self, monkeypatch, error):
        # #601: ShutdownRequested and KeyboardInterrupt are BaseExceptions. Raised inside the
        # SHAP thread (an unreadable cache while the run is stopping; a pool worker that took
        # a terminal's Ctrl-C), they used to escape the wrapper, end the thread through
        # threading.excepthook and leave no recorded error, so the SHAP plots were attempted
        # as if the values existed.
        log = []
        hooked = []

        def _shap_compute(artifacts):
            raise error

        pipeline = self._pipeline(log, shap_compute=_shap_compute)
        monkeypatch.setattr(threading, "excepthook", hooked.append)
        # Scoped: the isolation fixture's teardown needs the real manager back.
        with monkeypatch.context() as patch:
            patch.setattr(
                ResourceManager, "_instance", types.SimpleNamespace(_signal_exit_status=143)
            )
            with pytest.raises(ShutdownRequested) as interrupted:
                pipeline.plot_rf_diagnostics()

        assert interrupted.value.args == (143,)
        assert interrupted.value.__cause__ is error
        assert hooked == []
        assert not any(entry in self.SHAP for entry in log)

    def test_base_exception_in_the_shap_thread_without_a_stop_fails_the_shap_plots(
        self, monkeypatch, caplog
    ):
        # No stop requested (only a worker was interrupted): the five SHAP plots fail with
        # the recorded error, as for any other failure of the computation; nothing is
        # recomputed on the main thread and the thread does not die unrecorded.
        log = []
        hooked = []

        def _shap_compute(artifacts):
            raise KeyboardInterrupt

        pipeline = self._pipeline(log, shap_compute=_shap_compute)
        monkeypatch.setattr(threading, "excepthook", hooked.append)
        with (
            caplog.at_level(logging.ERROR, logger="aetherscan.train"),
            pytest.raises(RuntimeError) as excinfo,
        ):
            pipeline.plot_rf_diagnostics()

        assert str(excinfo.value) == "5 plot(s) failed: " + ", ".join(self.SHAP)
        assert hooked == []
        assert not any(entry in self.SHAP for entry in log)
        assert [entry for entry in log if entry in self.NON_SHAP] == self.NON_SHAP
        assert [r.message for r in caplog.records] == [
            f"Failed to execute {name}: KeyboardInterrupt" for name in self.SHAP
        ]

    def test_non_shap_failure_is_isolated(self):
        log = []
        pipeline = self._pipeline(log)

        def _boom():
            raise ValueError("bad plot")

        pipeline.plot_rf_calibration_curve = _boom
        with pytest.raises(RuntimeError) as excinfo:
            pipeline.plot_rf_diagnostics()

        assert str(excinfo.value) == "1 plot(s) failed: plot_rf_calibration_curve"
        # The SHAP plots still ran, after the join.
        assert log[-len(self.SHAP) :] == self.SHAP

    def test_artifact_load_failure_falls_back_to_sequential_order(self):
        # Preserves the pre-overlap path: every plot is still attempted individually, in the
        # original interleaved order (in production each would re-raise the load error itself).
        log = []
        pipeline = self._pipeline(log, artifacts_error=FileNotFoundError("no artifacts"))
        pipeline.plot_rf_diagnostics()
        assert log == self.NON_SHAP[:2] + self.SHAP + self.NON_SHAP[2:]


# A pickle cut off midway through its string payload.
_TRUNCATED_JOBLIB = b"\x80\x04\x8c\x04te"


def _deny_joblib_load(monkeypatch, target):
    real_load = joblib.load

    def load(path):
        if Path(path) == target:
            raise PermissionError(13, "Permission denied")
        return real_load(path)

    monkeypatch.setattr(joblib, "load", load)


def _shap_payload(n_summary=8, n_interact=4, n_features=6, n_val=32):
    """A well-formed rf_shap_values_{tag} payload, indices drawn in-range for `n_val`."""
    rng = np.random.default_rng(0)
    return {
        "shap_values_summary": np.zeros((n_summary, n_features), dtype=np.float32),
        "summary_indices": np.sort(rng.choice(n_val, size=n_summary, replace=False)),
        "shap_values_interaction": np.zeros((n_interact, n_features, n_features), dtype=np.float32),
        "interaction_indices": np.sort(rng.choice(n_val, size=n_interact, replace=False)),
        "shap_values_logloss": np.zeros((n_summary, n_features), dtype=np.float32),
        "expected_value": 0.5,
    }


class TestShapCacheConsistent:
    """_shap_cache_consistent (#359): shape-only validation of a disk-cached SHAP payload
    against the eval artifacts + config in hand — the cache is keyed on {tag} alone, so every
    mismatch here is a stale-cache-under-a-reused-tag scenario."""

    def test_matching_payload_accepted(self):
        assert _shap_cache_consistent(
            _shap_payload(), n_val=32, n_features=6, n_summary=8, n_interact=4
        )

    @pytest.mark.parametrize(
        ("held", "cut"),
        [(10, False), (4, False), (8, True)],
        ids=["over-requested", "short-uncut", "full-cut"],
    )
    def test_budgeted_payload_rejects_inconsistent_held_or_cut(self, held, cut):
        payload = _shap_payload()
        payload["logloss_indices"] = payload["summary_indices"].copy()
        payload["shap_time_budget_minutes"] = 60.0
        payload["shap_passes"] = {
            kind: {"requested": count, "held": count, "cut": False, "seconds": 0.0}
            for kind, count in (("summary", 8), ("interaction", 4), ("logloss", 8))
        }
        matching_held = min(held, 8)
        payload["summary_indices"] = np.arange(matching_held)
        payload["shap_values_summary"] = np.zeros((matching_held, 6), dtype=np.float32)
        stats = payload["shap_passes"]["summary"]
        stats.update(held=matching_held, cut=matching_held < 8)
        kwargs = {"n_val": 32, "n_features": 6, "n_summary": 8, "n_interact": 4}
        assert _shap_cache_consistent(payload, **kwargs)

        if held > matching_held:
            payload["summary_indices"] = np.arange(held)
            payload["shap_values_summary"] = np.zeros((held, 6), dtype=np.float32)
            stats["held"] = held
        else:
            stats["cut"] = cut
        assert not _shap_cache_consistent(payload, **kwargs)

    def test_summary_count_mismatch_rejected(self):
        # shap_max_samples_summary changed between the cache write and this run
        assert not _shap_cache_consistent(
            _shap_payload(n_summary=8), n_val=32, n_features=6, n_summary=16, n_interact=4
        )

    def test_interaction_count_mismatch_rejected(self):
        assert not _shap_cache_consistent(
            _shap_payload(n_interact=4), n_val=32, n_features=6, n_summary=8, n_interact=2
        )

    def test_out_of_range_summary_indices_rejected(self):
        # cache written against a larger val split than the current artifacts carry — counts
        # can still match, so the index-range check is what catches it
        payload = _shap_payload(n_summary=8, n_val=32)
        payload["summary_indices"] = np.array([0, 1, 2, 3, 4, 5, 6, 600])
        assert not _shap_cache_consistent(
            payload, n_val=32, n_features=6, n_summary=8, n_interact=4
        )

    def test_feature_width_mismatch_rejected(self):
        # a different latent variant won under the same tag → different feature width
        assert not _shap_cache_consistent(
            _shap_payload(n_features=6), n_val=32, n_features=48, n_summary=8, n_interact=4
        )

    def test_malformed_payloads_rejected_not_raised(self):
        # The guard exists to tolerate whatever is on disk: junk must be inconsistent,
        # never an exception.
        kwargs = {"n_val": 32, "n_features": 6, "n_summary": 8, "n_interact": 4}
        assert not _shap_cache_consistent("not a dict", **kwargs)
        assert not _shap_cache_consistent(None, **kwargs)
        missing_key = _shap_payload()
        del missing_key["expected_value"]
        assert not _shap_cache_consistent(missing_key, **kwargs)
        wrong_type = _shap_payload()
        wrong_type["shap_values_summary"] = [[0.0] * 6] * 8  # list, not ndarray
        assert not _shap_cache_consistent(wrong_type, **kwargs)
        for field in ("summary_indices", "interaction_indices"):
            scalar_indices = _shap_payload()
            scalar_indices[field] = np.array(0)
            assert not _shap_cache_consistent(scalar_indices, **kwargs)

    def test_logloss_shape_mismatch_rejected(self):
        payload = _shap_payload(n_summary=8, n_features=6)
        payload["shap_values_logloss"] = np.zeros((8, 5), dtype=np.float32)
        assert not _shap_cache_consistent(
            payload, n_val=32, n_features=6, n_summary=8, n_interact=4
        )


class TestComputeOrLoadShapValuesCacheGuard:
    """_compute_or_load_shap_values (#359 + #414): the on-disk cache is returned only when it
    passes the shape-consistency guard AND its recorded input fingerprint (train + eval
    matrices, labels, persisted RF artifact) matches the inputs in hand; a stale payload is
    recomputed and its file overwritten. Degraded cases key on "can we recompute?": with a
    model in memory an unverifiable/legacy cache recomputes; without one, best-effort
    warn-and-reuse is the only non-fatal option."""

    N_VAL = 32
    N_FEATURES = 6

    def _artifacts(self):
        rng = np.random.default_rng(1)
        return {
            "tag": "test_v1",
            "train_features": rng.normal(size=(64, self.N_FEATURES)).astype(np.float32),
            "val_features": rng.normal(size=(self.N_VAL, self.N_FEATURES)).astype(np.float32),
            "val_binary_labels": (np.arange(self.N_VAL) % 2).astype(np.int64),
        }

    def _pipeline(self, n_summary=8, n_interact=4):
        pipeline = TrainingPipeline.__new__(TrainingPipeline)
        pipeline.config = get_config()
        pipeline.config.training.shap_max_samples_summary = n_summary
        pipeline.config.training.shap_max_samples_interaction = n_interact
        pipeline.config.manager.n_processes = 1
        pipeline._rf_shap_cache = {}
        pipeline._rf_forest_digest = None
        pipeline.rf_model = types.SimpleNamespace(model={"stub": "rf"}, is_trained=True)
        pipeline.rf_model.save = Mock(
            wraps=partial(train.RandomForestModel.save, pipeline.rf_model)
        )
        return pipeline

    def _shap_path(self, config, tag="test_v1"):
        return os.path.join(
            config.model_path, f"rf_shap_values_{display_tag(tag, get_machine_name())}.joblib"
        )

    def _rf_path(self, config, tag="test_v1"):
        return os.path.join(
            config.model_path, f"random_forest_{display_tag(tag, get_machine_name())}.joblib"
        )

    def _dump_rf_and_fingerprint(self, config, artifacts, model=None):
        """Persist an RF artifact and return the #414 input fingerprint a cache written
        against (these artifacts, that RF file) would carry."""
        rf_path = self._rf_path(config)
        os.makedirs(os.path.dirname(rf_path), exist_ok=True)
        joblib.dump(model if model is not None else {"stub": "rf"}, rf_path)
        return _shap_input_fingerprint(
            artifacts["train_features"],
            artifacts["val_features"],
            artifacts["val_binary_labels"],
            _file_digest(rf_path),
        )

    def _stub_compute(self, monkeypatch, calls):
        """Replace the SHAP pool + explainer with counting stubs so the recompute path runs
        without the real TreeSHAP machinery."""
        import contextlib as _contextlib  # noqa: PLC0415

        import aetherscan.train as train_module  # noqa: PLC0415

        @_contextlib.contextmanager
        def _fake_pool(rf_path, n_workers, background=None):
            def _run_pass(name, features, y=None, *, deadline=None):
                calls.append(name)
                shape = features.shape
                if name == "interaction":
                    shape += shape[1:]
                return np.arange(len(features)), np.zeros(shape, dtype=np.float32), 0.0

            yield _run_pass

        monkeypatch.setattr(train_module, "shap_pool", _fake_pool)
        monkeypatch.setattr(
            train_module,
            "shap",
            types.SimpleNamespace(
                TreeExplainer=lambda model: types.SimpleNamespace(expected_value=[0.3, 0.7])
            ),
        )

    def _budget_pool(self, monkeypatch, artifacts, held, *, summary_seconds=5, logloss_error=None):
        now = 100.0
        deadlines = []
        submitted = {}
        background_rows = []
        self._stub_compute(monkeypatch, [])

        @contextmanager
        def pool(rf_path, n_workers, background):
            background_rows.extend(
                int(np.flatnonzero((row == artifacts["train_features"]).all(axis=1))[0])
                for row in background
            )

            def run(kind, x, y=None, *, deadline=None):
                nonlocal now
                deadlines.append(deadline)
                submitted[kind] = x[:, 0].astype(int).tolist()
                if kind == "logloss":
                    np.testing.assert_array_equal(y, x[:, 0].astype(int) % 2)
                positions = np.arange(min(len(x), held.get(kind, len(x))))
                seconds = summary_seconds if kind == "summary" else 1
                now += seconds
                if kind == "logloss" and logloss_error is not None:
                    raise logloss_error
                values = x[positions]
                if kind == "interaction":
                    values = values[:, :, None] + values[:, None, :]
                return positions, values, seconds

            yield run

        monkeypatch.setattr(train, "shap_pool", pool)
        monkeypatch.setattr(train, "_shap_monotonic", lambda: now, raising=False)
        return deadlines, submitted, background_rows

    def _budget_inputs(self):
        pipeline = self._pipeline()
        pipeline.config.reproducibility.seed = 599
        artifacts = self._artifacts()
        artifacts["val_features"][:, 0] = np.arange(self.N_VAL)
        return pipeline, artifacts

    def _plot_budget_result(self, monkeypatch, pipeline, artifacts, methods):
        artifacts["val_subtype_labels"] = np.where(
            artifacts["val_binary_labels"], "true_only_eti", "false_no_signal"
        )
        artifacts["val_probas"] = np.linspace(0.1, 0.9, self.N_VAL)
        artifacts["val_preds"] = artifacts["val_probas"] >= 0.5
        artifacts["classification_threshold"] = 0.5
        pipeline.config.checkpoint.save_tag = artifacts["tag"]
        pipeline._load_rf_eval_artifacts = lambda tag: artifacts
        pipeline._rf_feature_names = lambda: [f"z{i}" for i in range(self.N_FEATURES)]
        pipeline.config.training.shap_top_k_features_dependence = 2
        titles = []
        monkeypatch.setattr(
            train.plt,
            "savefig",
            lambda *args, **kwargs: titles.append(train.plt.gcf()._suptitle.get_text()),
        )
        for method in methods:
            getattr(pipeline, f"plot_rf_shap_{method}")(tag=artifacts["tag"])
        return titles

    def test_shap_recompute_does_not_replace_a_verified_forest(self, monkeypatch):
        pipeline, artifacts = self._budget_inputs()
        pipeline.config.checkpoint.save_tag = artifacts["tag"]
        pipeline.rf_model.model = {"n_jobs": 1}
        rf_path = Path(self._rf_path(pipeline.config))
        joblib.dump({"n_jobs": 2}, rf_path)
        before = rf_path.read_bytes()
        pipeline._rf_forest_digest = _file_digest(str(rf_path))
        self._stub_compute(monkeypatch, [])

        result = pipeline._compute_or_load_shap_values(artifacts)

        assert rf_path.read_bytes() == before
        assert result["input_fingerprint"] == _shap_input_fingerprint(
            artifacts["train_features"],
            artifacts["val_features"],
            artifacts["val_binary_labels"],
            pipeline._rf_forest_digest,
        )

    def test_shap_recompute_publishes_unbound_forest_via_model_save(self, monkeypatch):
        pipeline, artifacts = self._budget_inputs()
        self._stub_compute(monkeypatch, [])

        pipeline._compute_or_load_shap_values(artifacts)

        rf_path = self._rf_path(pipeline.config)
        pipeline.rf_model.save.assert_called_once_with(rf_path)
        assert joblib.load(rf_path) == pipeline.rf_model.model

    @pytest.mark.parametrize("error", [FileNotFoundError("gone"), PermissionError("denied")])
    def test_shap_recompute_reports_unavailable_verified_forest(self, monkeypatch, error):
        pipeline, artifacts = self._budget_inputs()
        pipeline.config.checkpoint.save_tag = artifacts["tag"]
        pipeline._rf_forest_digest = "remembered"
        monkeypatch.setattr(train, "_file_digest", Mock(side_effect=error))

        with pytest.raises(ValueError, match="changed since the evaluation set loaded") as raised:
            pipeline._compute_or_load_shap_values(artifacts)

        assert self._rf_path(pipeline.config) in str(raised.value)
        assert raised.value.__cause__ is error

    def test_shap_budget_uncut_pins_base_draws(self, monkeypatch):
        pipeline, artifacts = self._budget_inputs()
        _, submitted, background_rows = self._budget_pool(monkeypatch, artifacts, {})
        result = pipeline._compute_or_load_shap_values(artifacts)
        # Captured from seed 599 on 578dba7 before introducing the permutations.
        summary = [0, 2, 4, 12, 18, 22, 26, 29]
        interaction = [16, 22, 25, 31]
        # fmt: off
        assert background_rows == [
            63, 58, 19, 41, 3, 11, 51, 16, 25, 39, 6, 22, 20, 27, 17, 24,
            49, 46, 8, 18, 32, 36, 4, 10, 14, 56, 60, 31, 15, 55, 44, 48,
            28, 23, 53, 12, 62, 34, 29, 50, 35, 47, 7, 30, 26, 38, 40, 42,
            37, 0, 9, 2, 54, 5, 13, 52, 1, 33, 61, 59, 57, 43, 45, 21,
        ]
        # fmt: on
        np.testing.assert_array_equal(result["summary_indices"], summary)
        np.testing.assert_array_equal(result["interaction_indices"], interaction)
        x = artifacts["val_features"]
        assert result["shap_values_summary"].tobytes() == x[summary].tobytes()
        assert result["shap_values_logloss"].tobytes() == x[summary].tobytes()
        expected = x[interaction, :, None] + x[interaction, None, :]
        assert result["shap_values_interaction"].tobytes() == expected.tobytes()
        np.testing.assert_array_equal(result["logloss_indices"], summary)
        assert submitted["summary"] == submitted["logloss"] == [4, 29, 0, 2, 18, 26, 12, 22]
        assert result["shap_time_budget_minutes"] == 60.0
        assert result["shap_passes"]["summary"] == {
            "requested": 8,
            "held": 8,
            "cut": False,
            "seconds": 5,
        }

    @pytest.mark.parametrize("summary_seconds", [5, 35])
    def test_shap_budget_cumulative_deadlines(self, monkeypatch, summary_seconds):
        pipeline, artifacts = self._budget_inputs()
        pipeline.config.training.shap_time_budget_minutes = 3
        deadlines, _, _ = self._budget_pool(
            monkeypatch, artifacts, {}, summary_seconds=summary_seconds
        )
        pipeline._compute_or_load_shap_values(artifacts)
        assert deadlines == [160.0, 220.0, 280.0]

    def test_shap_budget_cut_indices_and_cache_reload(self, monkeypatch, caplog):
        caplog.set_level(logging.WARNING, logger="aetherscan.train")
        pipeline, artifacts = self._budget_inputs()
        self._budget_pool(monkeypatch, artifacts, {"summary": 4, "interaction": 2, "logloss": 2})
        result = pipeline._compute_or_load_shap_values(artifacts)
        np.testing.assert_array_equal(result["summary_indices"], [0, 2, 4, 29])
        np.testing.assert_array_equal(result["interaction_indices"], [16, 25])
        np.testing.assert_array_equal(result["logloss_indices"], [4, 29])
        for kind, requested, held, seconds in (
            ("summary", 8, 4, 5),
            ("interaction", 4, 2, 1),
            ("logloss", 8, 2, 1),
        ):
            assert result["shap_passes"][kind] == {
                "requested": requested,
                "held": held,
                "cut": True,
                "seconds": seconds,
            }
        pipeline._rf_shap_cache.clear()
        calls = []
        self._stub_compute(monkeypatch, calls)
        assert (
            pipeline._compute_or_load_shap_values(artifacts)["shap_passes"] == result["shap_passes"]
        )
        assert calls == []

        pipeline._rf_shap_cache.clear()
        result["logloss_indices"] = result["logloss_indices"][:1]
        joblib.dump(result, self._shap_path(pipeline.config))
        pipeline._compute_or_load_shap_values(artifacts)
        assert calls == ["summary", "interaction", "logloss"]
        assert "are inconsistent with the current" in caplog.text

    @pytest.mark.parametrize(
        "budget",
        ["sixty", None, True, float("nan"), float("inf"), -1.0],
        ids=["string", "none", "bool", "nan", "infinity", "negative"],
    )
    def test_shap_budget_rejects_invalid_stored_budget(self, monkeypatch, caplog, budget):
        caplog.set_level(logging.WARNING, logger="aetherscan.train")
        pipeline, artifacts = self._budget_inputs()
        pipeline.config.training.shap_max_samples_summary = 16
        self._budget_pool(monkeypatch, artifacts, {"summary": 8})
        result = pipeline._compute_or_load_shap_values(artifacts)
        assert result["shap_passes"]["summary"]["cut"]
        kwargs = {
            "n_val": self.N_VAL,
            "n_features": self.N_FEATURES,
            "n_summary": 16,
            "n_interact": 4,
        }
        assert _shap_cache_consistent(result, **kwargs)

        result["shap_time_budget_minutes"] = budget
        consistent = _shap_cache_consistent(result, **kwargs)
        joblib.dump(result, self._shap_path(pipeline.config))
        pipeline._rf_shap_cache.clear()
        calls = []
        self._stub_compute(monkeypatch, calls)
        caplog.clear()

        reloaded = pipeline._compute_or_load_shap_values(artifacts)
        assert not consistent, f"accepted invalid budget {budget!r}, recomputed passes: {calls}"
        assert calls == ["summary", "interaction", "logloss"]
        assert reloaded["shap_time_budget_minutes"] == 60.0
        assert "are inconsistent with the current" in caplog.text

    def test_shap_budget_failed_logloss_uses_cut_summary_and_reloads(self, monkeypatch, caplog):
        pipeline, artifacts = self._budget_inputs()
        self._budget_pool(
            monkeypatch, artifacts, {"summary": 4}, logloss_error=ValueError("decomposition failed")
        )
        result = pipeline._compute_or_load_shap_values(artifacts)
        summary = result["shap_passes"]["summary"]
        assert summary["cut"] and summary["held"] == 4
        assert result["shap_passes"]["logloss"] == {
            "requested": 8,
            "held": summary["held"],
            "cut": False,
            "fallback": True,
            "seconds": 1,
        }
        np.testing.assert_array_equal(result["logloss_indices"], result["summary_indices"])
        np.testing.assert_array_equal(
            result["shap_values_logloss"], np.zeros_like(result["shap_values_summary"])
        )
        assert Path(self._shap_path(pipeline.config)).is_file()

        pipeline._rf_shap_cache.clear()
        calls = []
        self._stub_compute(monkeypatch, calls)
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="aetherscan.train"):
            reloaded = pipeline._compute_or_load_shap_values(artifacts)
        assert calls == []
        assert reloaded["shap_passes"] == result["shap_passes"]
        for key in ("logloss_indices", "shap_values_logloss"):
            np.testing.assert_array_equal(reloaded[key], result[key])
        # #601: the reuse line names the cut pass AND the fallback.
        notes = (
            "(cut passes: summary 4/8; recorded budget 60 min; "
            "log-loss is the zero fallback of a failed decomposition)"
        )
        assert [m for m in caplog.messages if m.startswith("Loading cached SHAP")] == [
            f"Loading cached SHAP values from {self._shap_path(pipeline.config)} {notes}"
        ]

        # The other line that announces a reuse carries the same notes: a launch that allows
        # more time but has no forest to recompute with.
        pipeline._rf_shap_cache.clear()
        pipeline.config.training.shap_time_budget_minutes = 0
        pipeline.rf_model = None
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="aetherscan.train"):
            pipeline._compute_or_load_shap_values(artifacts)
        assert calls == []
        assert caplog.messages == [
            f"Cached SHAP values at {self._shap_path(pipeline.config)} {notes}; "
            "launch budget no limit (0) — cannot recompute without a loaded RF; reusing the cache"
        ]

    def test_shap_budget_uncut_small_validation_set_is_cached(self, monkeypatch):
        pipeline = self._pipeline()
        pipeline.config.training.shap_time_budget_minutes = 0
        artifacts = self._artifacts()
        artifacts["val_features"] = artifacts["val_features"][:3]
        artifacts["val_binary_labels"] = artifacts["val_binary_labels"][:3]
        calls = []
        self._stub_compute(monkeypatch, calls)

        result = pipeline._compute_or_load_shap_values(artifacts)
        assert result["shap_passes"]["summary"] == {
            "requested": 3,
            "held": 3,
            "seconds": 0.0,
            "cut": False,
        }
        pipeline._rf_shap_cache.clear()
        calls.clear()
        cached = pipeline._compute_or_load_shap_values(artifacts)
        np.testing.assert_array_equal(cached["summary_indices"], [0, 1, 2])
        assert calls == []

    @pytest.mark.parametrize("new_cap", [12, 6])
    def test_shap_budget_uncut_cache_recomputes_for_changed_cap(self, monkeypatch, new_cap):
        pipeline = self._pipeline()
        artifacts = self._artifacts()
        calls = []
        self._stub_compute(monkeypatch, calls)
        result = pipeline._compute_or_load_shap_values(artifacts)
        assert result["shap_passes"]["summary"]["held"] == 8

        pipeline._rf_shap_cache.clear()
        calls.clear()
        pipeline.config.training.shap_max_samples_summary = new_cap
        result = pipeline._compute_or_load_shap_values(artifacts)
        assert calls == ["summary", "interaction", "logloss"]
        assert result["shap_passes"]["summary"]["requested"] == new_cap
        assert result["shap_passes"]["summary"]["held"] == new_cap

    def test_shap_budget_fallback_caption_names_failed_decomposition(self):
        result = {"shap_passes": {"logloss": {"fallback": True, "cut": False}}}
        assert train._shap_sample_caption(result, "logloss", 8) == (
            "8 samples, all zeros (the decomposition failed)"
        )

    def test_shap_budget_expired_passes_keep_first_wave_and_cache(self, monkeypatch):
        pipeline, artifacts = self._budget_inputs()
        pipeline.config.training.shap_max_samples_summary = 16
        pipeline.config.training.shap_time_budget_minutes = 3
        self._stub_compute(monkeypatch, [])
        now = 100.0
        expired = []

        def worker(task):
            kind, x, _ = task
            return x[:, :, None] + x[:, None, :] if kind == "interaction" else x

        monkeypatch.setattr(train, "_shap_monotonic", lambda: now)
        monkeypatch.setattr(shap_parallel, "_worker_init", lambda *args: None)
        monkeypatch.setattr(shap_parallel, "_worker", worker)
        monkeypatch.setattr(
            shap_parallel, "_run_chunks", partial(shap_parallel._run_chunks, clock=lambda: now)
        )

        @contextmanager
        def late_pool(rf_path, n_workers, *, background):
            with shap_parallel.shap_pool(rf_path, n_workers, background=background) as run:

                def late_run(kind, x, y=None, *, deadline):
                    nonlocal now
                    now += 61.0
                    assert now > deadline
                    expired.append(kind)
                    return run(kind, x, y, deadline=deadline)

                yield late_run

        monkeypatch.setattr(train, "shap_pool", late_pool)
        result = pipeline._compute_or_load_shap_values(artifacts)

        assert expired == ["summary", "interaction", "logloss"]
        assert {
            kind: (stats["held"], stats["cut"]) for kind, stats in result["shap_passes"].items()
        } == {"summary": (8, True), "interaction": (1, True), "logloss": (8, True)}
        assert joblib.load(self._shap_path(pipeline.config))["shap_passes"] == result["shap_passes"]

    @pytest.mark.parametrize(
        ("kind", "held", "requested", "methods"),
        [
            ("summary", 8, 16, ("summary", "dependence", "explanation_clustering")),
            ("interaction", 1, 4, ("interactions",)),
            ("logloss", 8, 16, ("loss_monitoring",)),
        ],
    )
    def test_shap_budget_smallest_cut_plot_captions(
        self, monkeypatch, kind, held, requested, methods
    ):
        pipeline, artifacts = self._budget_inputs()
        pipeline.config.training.shap_max_samples_summary = 16
        self._budget_pool(monkeypatch, artifacts, {kind: held})
        result = pipeline._compute_or_load_shap_values(artifacts)
        assert result["shap_passes"][kind]["held"] == held

        monkeypatch.setattr(train.shap, "summary_plot", Mock(), raising=False)
        monkeypatch.setattr(train.shap, "dependence_plot", Mock(), raising=False)
        embedding = Mock()
        embedding.fit.return_value = embedding
        embedding.transform.side_effect = lambda x: x[:, :2]
        monkeypatch.setattr(train.umap, "UMAP", lambda **kwargs: embedding)
        histogram = Mock()
        if kind == "logloss":
            monkeypatch.setattr(train.plt.Axes, "hist", histogram)
        titles = self._plot_budget_result(monkeypatch, pipeline, artifacts, methods)
        noun = "sample" if held == 1 else "samples"
        expected = f"{held} {noun} of {requested} requested (time limit)"
        assert len(titles) == len(methods)
        assert all(title.endswith(expected) for title in titles)
        if kind == "logloss":
            true_losses, false_losses = (call.args[0] for call in histogram.call_args_list)
            rows = result["logloss_indices"]
            labels = artifacts["val_binary_labels"][rows]
            probas = artifacts["val_probas"][rows]
            np.testing.assert_allclose(true_losses, -np.log(probas[labels == 1]))
            np.testing.assert_allclose(false_losses, -np.log(1 - probas[labels == 0]))

    def test_shap_budget_real_plots_at_smallest_cut(self, monkeypatch):
        # Real SHAP plot functions and UMAP are supplied by the cluster container.
        pipeline, artifacts = self._budget_inputs()
        pipeline.config.training.shap_max_samples_summary = 16
        with monkeypatch.context() as patch:
            self._budget_pool(patch, artifacts, {"summary": 8, "interaction": 1, "logloss": 8})
            pipeline._compute_or_load_shap_values(artifacts)
        methods = (
            "explanation_clustering",
            "summary",
            "dependence",
            "interactions",
            "loss_monitoring",
        )
        titles = self._plot_budget_result(monkeypatch, pipeline, artifacts, methods)
        assert len(titles) == 5
        assert all(title.endswith("(time limit)") for title in titles)

    @pytest.mark.parametrize(
        ("cut", "minutes", "model_loaded", "recompute"),
        [
            (True, 60, True, False),
            (True, 90, True, True),
            (True, 0, True, True),
            (True, 30, True, False),
            (True, 90, False, False),
            (False, 60, True, False),
            (False, 90, True, False),
            (False, 0, True, False),
            (False, 30, True, False),
        ],
        ids=[
            "cut-same",
            "cut-larger",
            "cut-unlimited",
            "cut-smaller",
            "cut-no-model",
            "uncut-same",
            "uncut-larger",
            "uncut-unlimited",
            "uncut-smaller",
        ],
    )
    def test_shap_budget_cache_relaunch(
        self, monkeypatch, caplog, cut, minutes, model_loaded, recompute
    ):
        caplog.set_level(logging.INFO, logger="aetherscan.train")
        pipeline, artifacts = self._budget_inputs()
        pipeline.config.training.shap_max_samples_summary = 16
        self._budget_pool(
            monkeypatch,
            artifacts,
            {"summary": 8, "interaction": 1} if cut else {},
        )
        cached = pipeline._compute_or_load_shap_values(artifacts)
        pipeline._rf_shap_cache.clear()
        calls = []
        self._stub_compute(monkeypatch, calls)
        pipeline.config.training.shap_time_budget_minutes = minutes
        if not model_loaded:
            pipeline.rf_model = None
        caplog.clear()

        result = pipeline._compute_or_load_shap_values(artifacts)

        if recompute:
            assert calls == ["summary", "interaction", "logloss"]
            assert result["shap_time_budget_minutes"] == minutes
            assert (
                joblib.load(self._shap_path(pipeline.config))["shap_time_budget_minutes"] == minutes
            )
            assert not any(stats["cut"] for stats in result["shap_passes"].values())
        else:
            assert calls == []
            assert result["shap_passes"] == cached["shap_passes"]
            assert result["shap_time_budget_minutes"] == 60
        loading = [r.message for r in caplog.records if r.message.startswith("Loading cached SHAP")]
        warning = [r.message for r in caplog.records if r.levelno == logging.WARNING]
        if recompute or not model_loaded:
            assert len(warning) == 1
            assert "summary 8/16" in warning[0] and "interaction 1/4" in warning[0]
            assert "recorded budget 60 min" in warning[0]
            launch_budget = f"{minutes} min" if minutes else "no limit (0)"
            assert f"launch budget {launch_budget}" in warning[0]
            assert (
                "recomputing" if recompute else "cannot recompute without a loaded RF"
            ) in warning[0]
        else:
            assert warning == []
            assert loading == [
                f"Loading cached SHAP values from {self._shap_path(pipeline.config)}"
                + (
                    " (cut passes: summary 8/16, interaction 1/4; recorded budget 60 min)"
                    if cut
                    else ""
                )
            ]

    @pytest.mark.parametrize(
        ("failed_kind", "stopping"),
        [
            ("summary", True),
            ("interaction", True),
            ("logloss", True),
            ("logloss", False),
        ],
        ids=["summary-shutdown", "interaction-shutdown", "logloss-shutdown", "real-failure"],
    )
    def test_shap_pass_failure_during_shutdown_propagates_without_caching(
        self, monkeypatch, caplog, failed_kind, stopping
    ):
        # #494: the manager's cleanup ends the SHAP pool under its thread when the run is told
        # to stop. The worker thread must preserve the exception for the main thread.
        # Falling back to zeros during shutdown could poison the next run's cache.
        pipeline = self._pipeline(n_summary=8, n_interact=4)
        artifacts = self._artifacts()
        self._dump_rf_and_fingerprint(pipeline.config, artifacts)
        self._stub_compute(monkeypatch, [])

        error = BrokenProcessPool("the pool was stopped")

        @contextmanager
        def _stopped_pool(rf_path, n_workers, background=None):
            def _run_pass(name, features, y=None, *, deadline=None):
                if name == failed_kind:
                    if stopping:
                        patch.setattr(
                            ResourceManager,
                            "_instance",
                            types.SimpleNamespace(_signal_exit_status=143),
                        )
                    raise error
                shape = features.shape
                if name == "interaction":
                    shape += shape[1:]
                return np.arange(len(features)), np.zeros(shape, np.float32), 0.0

            yield _run_pass

        monkeypatch.setattr(train, "shap_pool", _stopped_pool)
        shap_path = self._shap_path(pipeline.config)

        if stopping:
            with monkeypatch.context() as patch, pytest.raises(BrokenProcessPool) as excinfo:
                pipeline._compute_or_load_shap_values(artifacts)
            assert excinfo.value is error
            assert not os.path.exists(shap_path)
            assert pipeline._rf_shap_cache == {}
        else:
            with caplog.at_level("WARNING", logger="aetherscan.train"):
                result = TrainingPipeline._compute_or_load_shap_values(pipeline, artifacts)
            assert "falling back to zeros" in caplog.text
            assert not result["shap_values_logloss"].any()
            assert result["shap_passes"]["logloss"]["fallback"]
            assert not result["shap_passes"]["logloss"]["cut"]
            assert os.path.exists(shap_path)

            # #601: a relaunch that reuses this result says that its log-loss pass is the
            # zero fallback, as the figure's caption does.
            pipeline._rf_shap_cache.clear()
            caplog.clear()
            with caplog.at_level("INFO", logger="aetherscan.train"):
                reused = TrainingPipeline._compute_or_load_shap_values(pipeline, artifacts)
            assert reused["shap_passes"] == result["shap_passes"]
            assert [m for m in caplog.messages if m.startswith("Loading cached SHAP")] == [
                f"Loading cached SHAP values from {shap_path} "
                "(log-loss is the zero fallback of a failed decomposition)"
            ]

    def test_consistent_cache_returned_without_recompute(self, monkeypatch):
        pipeline = self._pipeline(n_summary=8, n_interact=4)
        artifacts = self._artifacts()
        payload = _shap_payload(
            n_summary=8, n_interact=4, n_features=self.N_FEATURES, n_val=self.N_VAL
        )
        # #414: a servable cache carries the input fingerprint of (these artifacts, the
        # RF artifact on disk)
        payload["input_fingerprint"] = self._dump_rf_and_fingerprint(pipeline.config, artifacts)
        shap_path = self._shap_path(pipeline.config)
        os.makedirs(os.path.dirname(shap_path), exist_ok=True)
        joblib.dump(payload, shap_path)

        calls = []
        self._stub_compute(monkeypatch, calls)
        result = TrainingPipeline._compute_or_load_shap_values(pipeline, artifacts)

        assert calls == []  # never entered the compute path
        assert np.array_equal(result["summary_indices"], payload["summary_indices"])
        assert pipeline._rf_shap_cache["test_v1"] is result

    def test_pre_414_cache_without_fingerprint_recomputed(self, monkeypatch, caplog):
        # A pre-#414 cache passes every shape check but records no input fingerprint —
        # it cannot be tied to the current model/data, so it migrates via one recompute.
        pipeline = self._pipeline(n_summary=8, n_interact=4)
        legacy = _shap_payload(
            n_summary=8, n_interact=4, n_features=self.N_FEATURES, n_val=self.N_VAL
        )
        shap_path = self._shap_path(pipeline.config)
        os.makedirs(os.path.dirname(shap_path), exist_ok=True)
        joblib.dump(legacy, shap_path)

        calls = []
        self._stub_compute(monkeypatch, calls)
        with caplog.at_level(logging.WARNING, logger="aetherscan.train"):
            result = TrainingPipeline._compute_or_load_shap_values(pipeline, self._artifacts())

        assert any("predate the input fingerprint" in r.message for r in caplog.records)
        assert calls == ["summary", "interaction", "logloss"]
        # The rewritten cache is post-#414: it now carries the fingerprint
        assert "input_fingerprint" in result
        assert joblib.load(shap_path)["input_fingerprint"] == result["input_fingerprint"]

    def test_different_model_same_shapes_recomputed(self, monkeypatch, caplog):
        # The #414 core case: every shape matches (same seeds, same n_val), but the cache
        # was fingerprinted against a DIFFERENT RF artifact — a leftover values cache from
        # an older model must not be served.
        pipeline = self._pipeline(n_summary=8, n_interact=4)
        artifacts = self._artifacts()
        stale = _shap_payload(
            n_summary=8, n_interact=4, n_features=self.N_FEATURES, n_val=self.N_VAL
        )
        stale["input_fingerprint"] = self._dump_rf_and_fingerprint(
            pipeline.config, artifacts, model={"stub": "OLD rf"}
        )
        # The current model's artifact replaces the old one on disk
        joblib.dump({"stub": "rf"}, self._rf_path(pipeline.config))
        shap_path = self._shap_path(pipeline.config)
        os.makedirs(os.path.dirname(shap_path), exist_ok=True)
        joblib.dump(stale, shap_path)

        calls = []
        self._stub_compute(monkeypatch, calls)
        with caplog.at_level(logging.WARNING, logger="aetherscan.train"):
            result = TrainingPipeline._compute_or_load_shap_values(pipeline, artifacts)

        assert any("input-fingerprint mismatch" in r.message for r in caplog.records)
        assert calls == ["summary", "interaction", "logloss"]
        # The fresh cache is fingerprinted against the CURRENT RF artifact
        assert result["input_fingerprint"] == _shap_input_fingerprint(
            artifacts["train_features"],
            artifacts["val_features"],
            artifacts["val_binary_labels"],
            _file_digest(self._rf_path(pipeline.config)),
        )

    def test_different_val_contents_same_shapes_recomputed(self, monkeypatch, caplog):
        # Same shapes, same n_val, same RF — but the val CONTENTS changed (the exact gap
        # _shap_cache_consistent's docstring used to disclaim).
        pipeline = self._pipeline(n_summary=8, n_interact=4)
        artifacts = self._artifacts()
        other = dict(artifacts)
        other["val_features"] = artifacts["val_features"] + 1.0
        stale = _shap_payload(
            n_summary=8, n_interact=4, n_features=self.N_FEATURES, n_val=self.N_VAL
        )
        stale["input_fingerprint"] = self._dump_rf_and_fingerprint(pipeline.config, other)
        shap_path = self._shap_path(pipeline.config)
        os.makedirs(os.path.dirname(shap_path), exist_ok=True)
        joblib.dump(stale, shap_path)

        calls = []
        self._stub_compute(monkeypatch, calls)
        with caplog.at_level(logging.WARNING, logger="aetherscan.train"):
            TrainingPipeline._compute_or_load_shap_values(pipeline, artifacts)

        assert any("input-fingerprint mismatch" in r.message for r in caplog.records)
        assert calls == ["summary", "interaction", "logloss"]

    def test_missing_rf_artifact_with_model_recomputes(self, monkeypatch, caplog):
        # The degrade predicate is "can we recompute?", not "is the RF file readable?":
        # with a model in memory, recomputing (which re-dumps the artifact) is strictly
        # safer than serving a cache that might belong to an older model.
        pipeline = self._pipeline(n_summary=8, n_interact=4)
        payload = _shap_payload(
            n_summary=8, n_interact=4, n_features=self.N_FEATURES, n_val=self.N_VAL
        )
        payload["input_fingerprint"] = "whatever-was-recorded"
        shap_path = self._shap_path(pipeline.config)
        os.makedirs(os.path.dirname(shap_path), exist_ok=True)
        joblib.dump(payload, shap_path)
        assert not os.path.exists(self._rf_path(pipeline.config))

        calls = []
        self._stub_compute(monkeypatch, calls)
        with caplog.at_level(logging.WARNING, logger="aetherscan.train"):
            result = TrainingPipeline._compute_or_load_shap_values(pipeline, self._artifacts())

        assert any("recomputing from the in-process model" in r.message for r in caplog.records)
        assert calls == ["summary", "interaction", "logloss"]
        # The recompute re-dumped the RF artifact and fingerprinted against it
        assert os.path.exists(self._rf_path(pipeline.config))
        assert "input_fingerprint" in result

    def test_missing_rf_artifact_without_model_serves_cache_unverified(self, monkeypatch, caplog):
        # Cannot-verify AND cannot-recompute: best-effort reuse is the only non-fatal
        # option — the cache is served with a warning.
        pipeline = self._pipeline(n_summary=8, n_interact=4)
        pipeline.rf_model = None
        payload = _shap_payload(
            n_summary=8, n_interact=4, n_features=self.N_FEATURES, n_val=self.N_VAL
        )
        payload["input_fingerprint"] = "whatever-was-recorded"
        shap_path = self._shap_path(pipeline.config)
        os.makedirs(os.path.dirname(shap_path), exist_ok=True)
        joblib.dump(payload, shap_path)
        assert not os.path.exists(self._rf_path(pipeline.config))

        calls = []
        self._stub_compute(monkeypatch, calls)
        with caplog.at_level(logging.WARNING, logger="aetherscan.train"):
            result = TrainingPipeline._compute_or_load_shap_values(pipeline, self._artifacts())

        assert any("reusing the cache unverified" in r.message for r in caplog.records)
        assert calls == []
        assert np.array_equal(result["summary_indices"], payload["summary_indices"])

    def test_pre_414_cache_without_model_serves_cache_unverified(self, monkeypatch, caplog):
        # A plots-only rerun against a legacy (pre-#414) cache with no RF anywhere used to
        # render pre-#414 — it must keep doing so (best-effort reuse), not die on the
        # compute path's pointed RuntimeError.
        pipeline = self._pipeline(n_summary=8, n_interact=4)
        pipeline.rf_model = None
        legacy = _shap_payload(
            n_summary=8, n_interact=4, n_features=self.N_FEATURES, n_val=self.N_VAL
        )
        shap_path = self._shap_path(pipeline.config)
        os.makedirs(os.path.dirname(shap_path), exist_ok=True)
        joblib.dump(legacy, shap_path)

        calls = []
        self._stub_compute(monkeypatch, calls)
        with caplog.at_level(logging.WARNING, logger="aetherscan.train"):
            result = TrainingPipeline._compute_or_load_shap_values(pipeline, self._artifacts())

        assert any("reusing the legacy cache unverified" in r.message for r in caplog.records)
        assert calls == []
        assert np.array_equal(result["summary_indices"], legacy["summary_indices"])

    def test_stale_cache_recomputed_and_overwritten(self, monkeypatch, caplog):
        # The cache on disk was written when shap_max_samples_summary was 8; this run wants 16.
        pipeline = self._pipeline(n_summary=16, n_interact=4)
        stale = _shap_payload(
            n_summary=8, n_interact=4, n_features=self.N_FEATURES, n_val=self.N_VAL
        )
        shap_path = self._shap_path(pipeline.config)
        os.makedirs(os.path.dirname(shap_path), exist_ok=True)
        joblib.dump(stale, shap_path)

        calls = []
        self._stub_compute(monkeypatch, calls)
        with caplog.at_level(logging.WARNING, logger="aetherscan.train"):
            result = TrainingPipeline._compute_or_load_shap_values(pipeline, self._artifacts())

        assert any("recomputing" in r.message for r in caplog.records)
        assert calls == ["summary", "interaction", "logloss"]
        assert result["shap_values_summary"].shape == (16, self.N_FEATURES)
        assert len(result["summary_indices"]) == 16
        # the stale file was overwritten with the fresh payload
        assert len(joblib.load(shap_path)["summary_indices"]) == 16

    def test_compute_path_without_rf_raises_pointed_error(self, monkeypatch):
        # Any entry into the compute path (stale cache here; no cache behaves identically)
        # needs a loaded RF — the guard's message is the behavior under test.
        pipeline = self._pipeline(n_summary=16, n_interact=4)
        pipeline.rf_model = None
        stale = _shap_payload(
            n_summary=8, n_interact=4, n_features=self.N_FEATURES, n_val=self.N_VAL
        )
        shap_path = self._shap_path(pipeline.config)
        os.makedirs(os.path.dirname(shap_path), exist_ok=True)
        joblib.dump(stale, shap_path)

        with pytest.raises(RuntimeError, match="no trained RF is loaded"):
            TrainingPipeline._compute_or_load_shap_values(pipeline, self._artifacts())

    @pytest.mark.parametrize(
        "contents", [_TRUNCATED_JOBLIB, b"", None], ids=["truncated", "empty", "permission-denied"]
    )
    @pytest.mark.parametrize("model_loaded", [True, False], ids=["with-rf", "without-rf"])
    def test_unreadable_shap_cache(self, contents, model_loaded, monkeypatch, caplog):
        pipeline = self._pipeline()
        if not model_loaded:
            pipeline.rf_model = None
        shap_path = Path(self._shap_path(pipeline.config))
        shap_path.write_bytes(contents if contents is not None else b"")
        calls = []
        self._stub_compute(monkeypatch, calls)

        with (
            monkeypatch.context() as patch,
            caplog.at_level(logging.WARNING, logger="aetherscan.train"),
        ):
            if contents is None:
                _deny_joblib_load(patch, shap_path)
            if model_loaded:
                result = pipeline._compute_or_load_shap_values(self._artifacts())
            else:
                with pytest.raises(RuntimeError) as error:
                    pipeline._compute_or_load_shap_values(self._artifacts())
                assert (
                    f"SHAP values for tag 'test_v1' need to be computed (no usable cache at "
                    f"{shap_path}) but no trained RF is loaded" in str(error.value)
                )
                assert calls == []
                assert shap_path.read_bytes() == (contents if contents is not None else b"")

        if model_loaded:
            assert calls == ["summary", "interaction", "logloss"]
            cached = joblib.load(shap_path)
            assert cached["input_fingerprint"] == result["input_fingerprint"]
            np.testing.assert_array_equal(
                cached["shap_values_summary"], result["shap_values_summary"]
            )
        warnings = [r.message for r in caplog.records if r.name == "aetherscan.train"]
        prefix = f"Cached SHAP values at {shap_path} cannot be read ("
        if contents is None:
            assert warnings == [f"{prefix}PermissionError: [Errno 13] Permission denied)"]
        else:
            # The type only: whether an EOFError carries a message depends on the unpickler.
            assert len(warnings) == 1
            assert warnings[0].startswith(f"{prefix}EOFError")

    @pytest.mark.parametrize("artifact", ["shap", "forest"])
    @pytest.mark.parametrize("has_previous", [True, False], ids=["previous", "absent"])
    def test_failed_shap_write_preserves_final_path(self, artifact, has_previous, monkeypatch):
        pipeline = self._pipeline()
        self._stub_compute(monkeypatch, [])
        if artifact == "shap":
            target = Path(self._shap_path(pipeline.config))
            previous = _shap_payload(n_summary=4)
        else:
            target = Path(self._rf_path(pipeline.config))
            previous = {"stub": "previous rf"}
        if has_previous:
            joblib.dump(previous, target)
            previous_bytes = target.read_bytes()

        real_dump = joblib.dump

        def fail_midway(payload, path):
            destination = Path(path)
            if destination == target or destination.name.startswith(f"{target.name}."):
                destination.write_bytes(_TRUNCATED_JOBLIB)
                raise OSError("interrupted dump")
            return real_dump(payload, path)

        monkeypatch.setattr(joblib, "dump", fail_midway)
        with pytest.raises(OSError, match="interrupted dump"):
            pipeline._compute_or_load_shap_values(self._artifacts())

        assert not list(target.parent.glob("*.tmp"))
        if has_previous:
            assert target.read_bytes() == previous_bytes
        else:
            assert not target.exists()

    def test_shap_write_sweeps_only_its_own_abandoned_temporary(self, monkeypatch):
        pipeline = self._pipeline()
        self._stub_compute(monkeypatch, [])
        shap_path = Path(self._shap_path(pipeline.config))
        rf_path = Path(self._rf_path(pipeline.config))
        # The names nearest to the two files this call writes: a variant forest next to the
        # forest, the clustering cache next to the values cache.
        neighbours = [
            rf_path.with_name(rf_path.name.replace(".joblib", "_z.joblib")),
            shap_path.with_name(shap_path.name.replace("rf_shap_values", "rf_shap_clustering")),
        ]
        monkeypatch.setattr(owned_tmp, "process_table_is_ours", lambda: True)
        monkeypatch.setattr(owned_tmp, "_process_start", lambda pid: 100)
        abandoned = [Path(owned_tmp.build_tmp_path(str(path))) for path in (shap_path, rf_path)]
        unrelated = [Path(owned_tmp.build_tmp_path(str(path))) for path in neighbours]
        for path in (*abandoned, *unrelated):
            path.write_bytes(_TRUNCATED_JOBLIB)
        monkeypatch.setattr(owned_tmp, "_process_start", lambda pid: None)

        pipeline._compute_or_load_shap_values(self._artifacts())

        assert not any(path.exists() for path in abandoned)
        assert [path.read_bytes() for path in unrelated] == [_TRUNCATED_JOBLIB] * 2

    def test_unreadable_shap_cache_propagates_shutdown(self, monkeypatch, caplog):
        pipeline = self._pipeline()
        shap_path = Path(self._shap_path(pipeline.config))
        shap_path.write_bytes(_TRUNCATED_JOBLIB)
        calls = []
        self._stub_compute(monkeypatch, calls)

        with monkeypatch.context() as patch:
            patch.setattr(
                ResourceManager, "_instance", types.SimpleNamespace(_signal_exit_status=143)
            )
            with pytest.raises(ShutdownRequested) as interrupted:
                pipeline._compute_or_load_shap_values(self._artifacts())

        assert isinstance(interrupted.value.__cause__, EOFError)
        assert calls == []
        assert not caplog.records


class TestShapClusteringCacheGuard:
    """plot_rf_shap_explanation_clustering (#359): a cached UMAP/KMeans joblib is accepted only
    when its row count matches AND its persisted content fingerprint equals the current SHAP
    matrix's — anything else (stale rows, same-shape different content, pre-fingerprint schema,
    junk) is refit and overwritten instead of IndexError-ing or plotting silently wrong points.
    The clustering joblib and the SHAP-values joblib are separate {tag}-keyed caches that can
    go out of sync when only one is regenerated."""

    N_SUMMARY = 24
    N_VAL = 40
    N_FEATURES = 4

    def _pipeline(self, monkeypatch, umap_fits: list | None = None):
        rng = np.random.default_rng(2)
        subtypes = np.array(["false_no_signal", "false_with_rfi", "true_only_eti", "true_eti_rfi"])[
            np.arange(self.N_VAL) % 4
        ]
        artifacts = {
            "tag": "test_v1",
            "val_subtype_labels": subtypes,
            "val_binary_labels": (np.arange(self.N_VAL) % 2).astype(np.int64),
            "val_preds": (np.arange(self.N_VAL) % 3 == 0).astype(np.int64),
            "classification_threshold": 0.5,
        }
        shap_data = {
            "shap_values_summary": rng.normal(size=(self.N_SUMMARY, self.N_FEATURES)).astype(
                np.float32
            ),
            "summary_indices": np.sort(rng.choice(self.N_VAL, size=self.N_SUMMARY, replace=False)),
        }

        pipeline = TrainingPipeline.__new__(TrainingPipeline)
        pipeline.config = get_config()
        # _training_plots_dir builds the savefig base from config.checkpoint.save_tag (not
        # the tag argument) — without this the plot path joins None and TypeErrors.
        pipeline.config.checkpoint.save_tag = "test_v1"
        pipeline._load_rf_eval_artifacts = lambda tag=None: artifacts
        pipeline._compute_or_load_shap_values = lambda artifacts: shap_data

        # Stub UMAP + KMeans: the guard under test decides whether they run at all, and real
        # fits (numba JIT) would dominate the test's wall time without testing our logic.
        fits = umap_fits if umap_fits is not None else []

        class _FakeUmap:
            def __init__(self, **kwargs):
                pass

            def fit(self, values):
                fits.append("umap")
                return self

            def transform(self, values):
                return np.zeros((len(values), 2), dtype=np.float32)

        class _FakeKmeans:
            def __init__(self, **kwargs):
                pass

            def fit_predict(self, values):
                return np.arange(len(values)) % 4

        import aetherscan.train as train_module  # noqa: PLC0415

        monkeypatch.setattr(train_module, "umap", types.SimpleNamespace(UMAP=_FakeUmap))
        monkeypatch.setattr(train_module, "KMeans", _FakeKmeans)
        return pipeline, shap_data

    def _clustering_path(self, config, tag="test_v1"):
        return os.path.join(
            config.model_path,
            f"rf_shap_clustering_{display_tag(tag, get_machine_name())}.joblib",
        )

    @pytest.mark.parametrize("has_previous", [True, False], ids=["previous", "absent"])
    def test_failed_clustering_write_preserves_final_path(self, has_previous, monkeypatch):
        pipeline, _ = self._pipeline(monkeypatch, umap_fits=[])
        target = Path(self._clustering_path(pipeline.config))
        target.parent.mkdir(parents=True, exist_ok=True)
        if has_previous:
            # Stale (no fingerprint), so the cache is refit and written again.
            joblib.dump(
                {
                    "embedding": np.zeros((10, 2), dtype=np.float32),
                    "cluster_labels": np.zeros(10, dtype=np.int64),
                },
                target,
            )
            previous_bytes = target.read_bytes()

        def fail_midway(payload, path):
            Path(path).write_bytes(_TRUNCATED_JOBLIB)
            raise OSError("interrupted dump")

        monkeypatch.setattr(joblib, "dump", fail_midway)
        with pytest.raises(OSError, match="interrupted dump"):
            pipeline.plot_rf_shap_explanation_clustering(tag="test_v1")

        assert not list(target.parent.glob("*.tmp"))
        if has_previous:
            assert target.read_bytes() == previous_bytes
        else:
            assert not target.exists()

    def test_stale_clustering_cache_refit_and_overwritten(self, monkeypatch, caplog):
        fits = []
        pipeline, shap_data = self._pipeline(monkeypatch, umap_fits=fits)
        clustering_path = self._clustering_path(pipeline.config)
        os.makedirs(os.path.dirname(clustering_path), exist_ok=True)
        # Written by an earlier run whose n_summary was 10 — stale against today's 24
        # (and a pre-fingerprint schema: no shap_fingerprint key).
        joblib.dump(
            {
                "embedding": np.zeros((10, 2), dtype=np.float32),
                "cluster_labels": np.zeros(10, dtype=np.int64),
            },
            clustering_path,
        )

        with caplog.at_level(logging.WARNING, logger="aetherscan.train"):
            TrainingPipeline.plot_rf_shap_explanation_clustering(pipeline, tag="test_v1")

        assert any("refitting" in r.message for r in caplog.records)
        assert fits == ["umap"]
        refit = joblib.load(clustering_path)
        assert len(refit["embedding"]) == self.N_SUMMARY
        assert len(refit["cluster_labels"]) == self.N_SUMMARY
        # the refit persists the fingerprint of the SHAP matrix it consumed, arming the guard
        assert refit["shap_fingerprint"] == _shap_content_fingerprint(
            shap_data["shap_values_summary"]
        )

    def test_same_shape_different_content_refit(self, monkeypatch, caplog):
        # The silent-wrongness case neither row counts nor seeded indices can catch: a cache
        # fit on a DIFFERENT SHAP matrix of identical shape (e.g. a different latent variant
        # winning the sweep under a reused tag) must be refit, not served.
        fits = []
        pipeline, shap_data = self._pipeline(monkeypatch, umap_fits=fits)
        clustering_path = self._clustering_path(pipeline.config)
        os.makedirs(os.path.dirname(clustering_path), exist_ok=True)
        other_matrix = shap_data["shap_values_summary"] + 1.0  # same shape, different content
        joblib.dump(
            {
                "embedding": np.zeros((self.N_SUMMARY, 2), dtype=np.float32),
                "cluster_labels": (np.arange(self.N_SUMMARY) % 4).astype(np.int64),
                "shap_fingerprint": _shap_content_fingerprint(other_matrix),
            },
            clustering_path,
        )

        with caplog.at_level(logging.WARNING, logger="aetherscan.train"):
            TrainingPipeline.plot_rf_shap_explanation_clustering(pipeline, tag="test_v1")

        assert any("refitting" in r.message for r in caplog.records)
        assert fits == ["umap"]

    def test_pre_fingerprint_schema_with_matching_rows_refit(self, monkeypatch, caplog):
        # The actual migration path for every clustering joblib on disk today: correct row
        # count, no shap_fingerprint key. Pins the key-set precheck in isolation — the
        # stale-cache test above bundles it with a row-count mismatch.
        fits = []
        pipeline, _ = self._pipeline(monkeypatch, umap_fits=fits)
        clustering_path = self._clustering_path(pipeline.config)
        os.makedirs(os.path.dirname(clustering_path), exist_ok=True)
        joblib.dump(
            {
                "embedding": np.zeros((self.N_SUMMARY, 2), dtype=np.float32),
                "cluster_labels": (np.arange(self.N_SUMMARY) % 4).astype(np.int64),
            },
            clustering_path,
        )

        with caplog.at_level(logging.WARNING, logger="aetherscan.train"):
            TrainingPipeline.plot_rf_shap_explanation_clustering(pipeline, tag="test_v1")

        assert any("refitting" in r.message for r in caplog.records)
        assert fits == ["umap"]
        assert "shap_fingerprint" in joblib.load(clustering_path)

    def test_malformed_clustering_cache_refit_not_raised(self, monkeypatch, caplog):
        fits = []
        pipeline, _ = self._pipeline(monkeypatch, umap_fits=fits)
        clustering_path = self._clustering_path(pipeline.config)
        os.makedirs(os.path.dirname(clustering_path), exist_ok=True)
        joblib.dump("junk, not a dict", clustering_path)

        with caplog.at_level(logging.WARNING, logger="aetherscan.train"):
            TrainingPipeline.plot_rf_shap_explanation_clustering(pipeline, tag="test_v1")

        assert any("refitting" in r.message for r in caplog.records)
        assert fits == ["umap"]

    @pytest.mark.parametrize(
        "contents", [_TRUNCATED_JOBLIB, None], ids=["truncated", "permission-denied"]
    )
    def test_unreadable_clustering_cache_refit(self, contents, monkeypatch, caplog):
        fits = []
        pipeline, shap_data = self._pipeline(monkeypatch, umap_fits=fits)
        clustering_path = Path(self._clustering_path(pipeline.config))
        clustering_path.write_bytes(contents if contents is not None else b"")

        with (
            monkeypatch.context() as patch,
            caplog.at_level(logging.WARNING, logger="aetherscan.train"),
        ):
            if contents is None:
                _deny_joblib_load(patch, clustering_path)
            pipeline.plot_rf_shap_explanation_clustering(tag="test_v1")

        assert fits == ["umap"]
        assert joblib.load(clustering_path)["shap_fingerprint"] == _shap_content_fingerprint(
            shap_data["shap_values_summary"]
        )
        warnings = [r.message for r in caplog.records if r.name == "aetherscan.train"]
        prefix = f"Cached SHAP clustering at {clustering_path} cannot be read ("
        if contents is None:
            assert warnings == [
                f"{prefix}PermissionError: [Errno 13] Permission denied) — refitting"
            ]
        else:
            # The type only: whether an EOFError carries a message depends on the unpickler.
            assert len(warnings) == 1
            assert warnings[0].startswith(f"{prefix}EOFError")
            assert warnings[0].endswith(" — refitting")

    @pytest.mark.parametrize(
        "scalar_fields",
        [("cluster_labels",), ("embedding",), ("cluster_labels", "embedding")],
        ids=["labels", "embedding", "both"],
    )
    def test_scalar_clustering_cache_arrays_are_refit(self, scalar_fields, monkeypatch, caplog):
        fits = []
        pipeline, shap_data = self._pipeline(monkeypatch, umap_fits=fits)
        clustering_path = self._clustering_path(pipeline.config)
        cached = {
            "embedding": np.zeros((self.N_SUMMARY, 2), dtype=np.float32),
            "cluster_labels": np.arange(self.N_SUMMARY) % 4,
            "shap_fingerprint": _shap_content_fingerprint(shap_data["shap_values_summary"]),
        }
        for field in scalar_fields:
            cached[field] = np.array(0)
        joblib.dump(cached, clustering_path)

        with caplog.at_level(logging.WARNING, logger="aetherscan.train"):
            pipeline.plot_rf_shap_explanation_clustering(tag="test_v1")

        assert fits == ["umap"]
        refit = joblib.load(clustering_path)
        assert refit["embedding"].shape == (self.N_SUMMARY, 2)
        assert refit["cluster_labels"].shape == (self.N_SUMMARY,)
        warnings = [r.message for r in caplog.records if r.name == "aetherscan.train"]
        assert len(warnings) == 1
        assert f"Cached SHAP clustering at {clustering_path} does not match" in warnings[0]
        embedding_rows = "?" if "embedding" in scalar_fields else self.N_SUMMARY
        labels_rows = "?" if "cluster_labels" in scalar_fields else self.N_SUMMARY
        assert f"embedding rows {embedding_rows} / labels {labels_rows}" in warnings[0]

    def test_unreadable_clustering_cache_propagates_shutdown(self, monkeypatch, caplog):
        fits = []
        pipeline, _ = self._pipeline(monkeypatch, umap_fits=fits)
        clustering_path = Path(self._clustering_path(pipeline.config))
        clustering_path.write_bytes(_TRUNCATED_JOBLIB)

        with monkeypatch.context() as patch:
            patch.setattr(
                ResourceManager, "_instance", types.SimpleNamespace(_signal_exit_status=143)
            )
            with pytest.raises(ShutdownRequested) as interrupted:
                pipeline.plot_rf_shap_explanation_clustering(tag="test_v1")

        assert isinstance(interrupted.value.__cause__, EOFError)
        assert fits == []
        assert not caplog.records

    def test_matching_clustering_cache_used_without_refit(self, monkeypatch):
        fits = []
        pipeline, shap_data = self._pipeline(monkeypatch, umap_fits=fits)
        clustering_path = self._clustering_path(pipeline.config)
        os.makedirs(os.path.dirname(clustering_path), exist_ok=True)
        # Sentinel values: if the accepted cache were silently overwritten or ignored, the
        # reload below would not still hold them.
        cached = {
            "embedding": np.full((self.N_SUMMARY, 2), 7.0, dtype=np.float32),
            "cluster_labels": (np.arange(self.N_SUMMARY) % 4).astype(np.int64),
            "shap_fingerprint": _shap_content_fingerprint(shap_data["shap_values_summary"]),
        }
        joblib.dump(cached, clustering_path)

        TrainingPipeline.plot_rf_shap_explanation_clustering(pipeline, tag="test_v1")

        assert fits == []  # cache accepted, no refit
        # ...and the accepted cache is untouched on disk (no rewrite happened)
        reloaded = joblib.load(clustering_path)
        assert np.array_equal(reloaded["embedding"], cached["embedding"])
        assert np.array_equal(reloaded["cluster_labels"], cached["cluster_labels"])


class _StageMachineStub:
    """Duck-typed TrainingPipeline for _execute_training_stages: records the call order,
    raises inside any method named in `fail`, and reports rf-load success per `rf_load_ok`.
    `hf_upload` toggles the opt-in hf_upload stage via the config singleton (which the real
    pipeline also reads through self.config)."""

    def __init__(self, state, fail=(), rf_load_ok=True, hf_upload=False):
        self.run_state = state
        self.calls = []
        self.rf_model = "trained-rf"
        self._fail = set(fail)
        self._rf_load_ok = rf_load_ok
        self.config = get_config()
        self.config.hf.upload_after_training = hf_upload

    def _invoke(self, name):
        self.calls.append(name)
        if name in self._fail:
            raise RuntimeError(f"{name} failed")

    def train_beta_vae(self):
        self._invoke("train_beta_vae")

    def plot_vae_diagnostics(self):
        self._invoke("plot_vae_diagnostics")

    def train_random_forest(self):
        self._invoke("train_random_forest")

    def plot_rf_diagnostics(self):
        self._invoke("plot_rf_diagnostics")

    def final_save(self):
        self._invoke("final_save")

    def upload_to_hf(self):
        self._invoke("upload_to_hf")

    def save_models(self):
        self._invoke("save_models")

    def try_load_rf_for_resume(self):
        self.calls.append("try_load_rf_for_resume")
        return self._rf_load_ok

    def _clear_rf_caches(self):
        self.calls.append("_clear_rf_caches")

    def _clear_latent_viz_data(self):
        self.calls.append("_clear_latent_viz_data")

    # The real methods also persist the manifest; persistence is covered in test_run_state.
    def _mark_stage_done(self, stage):
        self.run_state.mark_stage_done(stage)

    def _record_stage_failure(self, stage):
        self.run_state.record_stage_failure(stage)

    def _clear_stage_failure(self, stage):
        self.calls.append("_clear_stage_failure")
        self.run_state.clear_stage_failure(stage)


class TestExecuteTrainingStages:
    def _state(self, **kwargs):
        return TrainingRunState(tag="test_v1", run_start_time=1.0, **kwargs)

    @pytest.mark.parametrize("stage", [STAGE_VAE_PLOTS, STAGE_RF_PLOTS, STAGE_HF_UPLOAD])
    def test_writer_failure_after_optional_stage_success_preserves_success(self, tmp_path, stage):
        state = self._state(stages_done=[s for s in TRAINING_STAGES if s != stage])
        stub = _StageMachineStub(state, hf_upload=True)
        stub._run_state_path = str(tmp_path / "run_state.json")

        def failed_db():
            raise DatabaseWriteError("writer has failed")

        stub.db = types.SimpleNamespace(raise_if_failed=failed_db)
        stub._persist_run_state = types.MethodType(TrainingPipeline._persist_run_state, stub)
        stub._mark_stage_done = types.MethodType(TrainingPipeline._mark_stage_done, stub)
        stub._record_stage_failure = types.MethodType(TrainingPipeline._record_stage_failure, stub)

        with pytest.raises(DatabaseWriteError, match="writer has failed"):
            _execute_training_stages(stub)

        persisted = load_run_state(stub._run_state_path)
        assert persisted is not None
        assert persisted.is_stage_done(stage)
        assert persisted.stages_failed == []

    def test_fresh_run_executes_all_stages_in_order(self):
        stub = _StageMachineStub(self._state())
        _execute_training_stages(stub)
        assert stub.calls == [
            "train_beta_vae",
            "plot_vae_diagnostics",
            "_clear_latent_viz_data",
            "train_random_forest",
            "final_save",
            "plot_rf_diagnostics",
            "_clear_rf_caches",
        ]
        # hf_upload is opt-in and disabled by default: skipped, not marked done
        assert stub.run_state.stages_done == [s for s in TRAINING_STAGES if s != STAGE_HF_UPLOAD]
        assert stub.run_state.stages_failed == []

    def test_fresh_rf_invalidation_does_not_persist(self):
        pipeline = types.SimpleNamespace(
            run_state=self._state(), _persist_run_state=Mock(), db=Mock()
        )

        assert TrainingPipeline._invalidate_stages_from(pipeline, STAGE_RF_TRAIN) == []
        pipeline._persist_run_state.assert_not_called()
        pipeline.db.raise_if_failed.assert_not_called()

    def test_rf_invalidation_persists_before_checking_writer(self, tmp_path):
        path = str(tmp_path / "run_state.json")
        state = self._state(stages_done=list(TRAINING_STAGES))

        def failed_db():
            persisted = load_run_state(path)
            assert persisted is not None
            assert persisted.stages_done == [STAGE_VAE_ROUNDS, STAGE_VAE_PLOTS]
            raise DatabaseWriteError("writer has failed")

        pipeline = types.SimpleNamespace(
            run_state=state,
            _persist_run_state=lambda: save_run_state(state, path),
            db=types.SimpleNamespace(raise_if_failed=failed_db),
        )

        with pytest.raises(DatabaseWriteError, match="writer has failed"):
            TrainingPipeline._invalidate_stages_from(pipeline, STAGE_RF_TRAIN)

    def test_done_stages_are_skipped(self):
        trained = [STAGE_VAE_ROUNDS, STAGE_VAE_PLOTS, STAGE_RF_TRAIN]
        # An old-order manifest could finish RF plots before saving the models.
        legacy_state = self._state(stages_done=[*trained, STAGE_RF_PLOTS])
        legacy = _StageMachineStub(legacy_state)
        _execute_training_stages(legacy)
        assert legacy.calls == ["try_load_rf_for_resume", "final_save"]
        assert legacy_state.stages_done == [*trained, STAGE_RF_PLOTS, STAGE_FINAL_SAVE]

        state = self._state(completed_rounds=[1, 2], stages_done=trained)
        stub = _StageMachineStub(state)
        _execute_training_stages(stub)
        # rf_train skip must reload the persisted RF (final_save and rf_plots need it)
        assert stub.calls == [
            "try_load_rf_for_resume",
            "final_save",
            "plot_rf_diagnostics",
            "_clear_rf_caches",
        ]
        assert state.stages_done == [s for s in TRAINING_STAGES if s != STAGE_HF_UPLOAD]

    def test_vae_plot_failure_is_recorded_but_does_not_abort(self):
        stub = _StageMachineStub(self._state(), fail={"plot_vae_diagnostics"})
        _execute_training_stages(stub)
        assert "final_save" in stub.calls
        # The viz batch is freed even when the plot group fails
        assert "_clear_latent_viz_data" in stub.calls
        assert stub.run_state.stages_failed == [STAGE_VAE_PLOTS]
        assert not stub.run_state.is_stage_done(STAGE_VAE_PLOTS)
        assert stub.run_state.is_stage_done(STAGE_FINAL_SAVE)

    def test_rf_plot_failure_is_recorded_and_caches_cleared(self):
        stub = _StageMachineStub(self._state(), fail={"plot_rf_diagnostics"})
        _execute_training_stages(stub)
        assert stub.calls[-3:] == ["final_save", "plot_rf_diagnostics", "_clear_rf_caches"]
        assert stub.run_state.is_stage_done(STAGE_FINAL_SAVE)
        assert not stub.run_state.is_stage_done(STAGE_RF_PLOTS)
        assert stub.run_state.stages_failed == [STAGE_RF_PLOTS]

    @pytest.mark.parametrize("hf_upload", [False, True])
    def test_relaunch_after_rf_plot_interruption_runs_only_remaining_stages(
        self, monkeypatch, hf_upload
    ):
        state = self._state()
        first = _StageMachineStub(state, hf_upload=hf_upload)

        def interrupt():
            raise KeyboardInterrupt

        monkeypatch.setattr(first, "plot_rf_diagnostics", interrupt)
        with pytest.raises(KeyboardInterrupt):
            _execute_training_stages(first)
        assert state.is_stage_done(STAGE_FINAL_SAVE)
        assert not state.is_stage_done(STAGE_RF_PLOTS)
        assert state.stages_failed == []

        resumed = _StageMachineStub(state, hf_upload=hf_upload)
        _execute_training_stages(resumed)
        assert resumed.calls == [
            "try_load_rf_for_resume",
            "plot_rf_diagnostics",
            "_clear_rf_caches",
            *(["upload_to_hf"] if hf_upload else []),
        ]
        assert state.is_stage_done(STAGE_RF_PLOTS)
        assert state.is_stage_done(STAGE_HF_UPLOAD) == hf_upload

    def test_rf_train_failure_saves_vae_and_propagates(self):
        stub = _StageMachineStub(self._state(), fail={"train_random_forest"})
        with pytest.raises(RuntimeError, match="train_random_forest failed"):
            _execute_training_stages(stub)
        assert stub.rf_model is None  # partial RF state dropped before the best-effort save
        assert stub.calls[-1] == "save_models"
        assert not stub.run_state.is_stage_done(STAGE_RF_TRAIN)
        assert "final_save" not in stub.calls

    def test_rf_training_invalidation_repeats_downstream_stages(self, monkeypatch):
        state = self._state(stages_done=list(TRAINING_STAGES))
        stub = _StageMachineStub(state, rf_load_ok=False, hf_upload=True)

        def train_new_forest():
            stub.run_state.invalidate_from(STAGE_FINAL_SAVE)
            stub._invoke("train_random_forest")

        monkeypatch.setattr(stub, "train_random_forest", train_new_forest)
        _execute_training_stages(stub)
        assert stub.calls == [
            "try_load_rf_for_resume",
            "train_random_forest",
            "final_save",
            "plot_rf_diagnostics",
            "_clear_rf_caches",
            "upload_to_hf",
        ]
        assert state.stages_done == list(TRAINING_STAGES)

    def test_relaunch_after_plot_failure_retries_only_failed_stage(self):
        # First run: vae_plots fails, everything else succeeds
        state = self._state()
        first = _StageMachineStub(state, fail={"plot_vae_diagnostics"})
        _execute_training_stages(first)
        assert state.stages_failed == [STAGE_VAE_PLOTS]

        # Relaunch with the persisted state: only vae_plots re-runs (the rf_train skip still
        # reloads the persisted RF — cheap, and by design), and success clears the failure
        second = _StageMachineStub(state)
        _execute_training_stages(second)
        assert second.calls == [
            "plot_vae_diagnostics",
            "_clear_latent_viz_data",
            "try_load_rf_for_resume",
        ]
        assert state.stages_failed == []
        assert state.stages_done[-1] == STAGE_VAE_PLOTS  # re-marked after the retry

    def test_hf_upload_enabled_runs_last(self):
        stub = _StageMachineStub(self._state(), hf_upload=True)
        _execute_training_stages(stub)
        assert stub.calls[-4:] == [
            "final_save",
            "plot_rf_diagnostics",
            "_clear_rf_caches",
            "upload_to_hf",
        ]
        assert stub.run_state.stages_done == list(TRAINING_STAGES)
        assert stub.run_state.stages_failed == []

    def test_hf_upload_failure_recorded_but_never_fails_the_run(self):
        stub = _StageMachineStub(self._state(), fail={"upload_to_hf"}, hf_upload=True)
        _execute_training_stages(stub)  # must not raise — weights are already safe locally
        assert stub.run_state.stages_failed == [STAGE_HF_UPLOAD]
        assert not stub.run_state.is_stage_done(STAGE_HF_UPLOAD)
        assert stub.run_state.is_stage_done(STAGE_FINAL_SAVE)

    def test_rf_reload_success_keeps_downstream_stages_done(self):
        state = self._state(stages_done=list(TRAINING_STAGES))
        stub = _StageMachineStub(state, hf_upload=True)
        _execute_training_stages(stub)
        assert stub.calls == ["try_load_rf_for_resume"]
        assert state.stages_done == list(TRAINING_STAGES)

    def test_disabling_hf_upload_clears_stale_failure(self):
        # A previous --hf-upload attempt failed; the user re-runs without it. The stale
        # failure must be dropped so it can't force a nonzero exit forever.
        state = self._state(
            stages_done=[s for s in TRAINING_STAGES if s != STAGE_HF_UPLOAD],
            stages_failed=[STAGE_HF_UPLOAD],
        )
        stub = _StageMachineStub(state, hf_upload=False)
        _execute_training_stages(stub)
        assert "upload_to_hf" not in stub.calls
        assert "_clear_stage_failure" in stub.calls
        assert state.stages_failed == []
        assert not state.is_stage_done(STAGE_HF_UPLOAD)

    def test_pipeline_logs_completion_after_noncritical_failure(self, monkeypatch, caplog):
        pipeline = Mock(run_state=self._state(stages_failed=[STAGE_RF_PLOTS]))
        monkeypatch.setattr(train, "TrainingPipeline", Mock(return_value=pipeline))
        monkeypatch.setattr(train, "_execute_training_stages", Mock())

        with caplog.at_level(logging.INFO, logger=train.logger.name):
            assert train.run_training_pipeline(np.empty(0)) is pipeline

        assert caplog.record_tuples == [
            (
                train.logger.name,
                logging.WARNING,
                "Training pipeline finished, but non-critical stage(s) failed: rf_plots",
            ),
            (train.logger.name, logging.INFO, "Training complete!"),
        ]


class TestRFTrainingInvalidation:
    SWEEP = {
        "latent_variant": "z_mean_logvar_active",
        "active_dims": [0, 2],
        "calibration_active": True,
        "calibration_method": "isotonic",
    }

    @pytest.fixture
    def make_pipeline(self, tmp_path, monkeypatch):
        monkeypatch.setattr(train, "seed_tensorflow", Mock())
        monkeypatch.setattr(train.tf.keras.models, "load_model", Mock(return_value=Mock()))
        config = get_config()
        config.checkpoint.save_tag = "test_v1"
        config.hf.upload_after_training = False
        config.rf.n_jobs = 1
        path = str(tmp_path / "run_state.json")

        def make():
            pipeline = TrainingPipeline.__new__(TrainingPipeline)
            pipeline.config = config
            pipeline.db = None
            pipeline._resumed = True
            pipeline.rf_model = None
            pipeline._rf_loaded_from_tag = None
            pipeline._rf_forest_digest = None
            pipeline._rf_resume_failure = None
            pipeline.rf_training_skipped_from_tag = None
            pipeline._shutdown_round_producer = Mock()
            pipeline._clear_latent_viz_data = Mock()
            pipeline.data_generator = Mock()
            pipeline._run_state_path = path
            pipeline.run_state = load_run_state(path) or TrainingRunState(
                tag="test_v1", run_start_time=1.0
            )
            pipeline._persist_run_state = Mock(wraps=pipeline._persist_run_state)
            pipeline._rf_artifacts_cache = {}
            pipeline._rf_artifact_refusals = {}
            pipeline._rf_shap_cache = {}
            pipeline.vae = types.SimpleNamespace(encoder=Mock(), decoder=Mock())
            pipeline.vae.encoder.save.side_effect = lambda path: Path(path).write_bytes(b"encoder")
            pipeline.vae.decoder.save.side_effect = lambda path: Path(path).write_bytes(b"decoder")
            return pipeline

        return make

    @pytest.fixture
    def pipeline(self, make_pipeline):
        return make_pipeline()

    @staticmethod
    def _paths(pipeline):
        tag = pipeline.config.checkpoint.save_tag
        file_tag = display_tag(tag, get_machine_name())
        model_dir = Path(pipeline.config.model_path)
        return (
            model_dir / f"random_forest_{file_tag}.joblib",
            model_dir / f"rf_calibrator_{file_tag}.joblib",
            model_dir / f"rf_eval_artifacts_{file_tag}.joblib",
            Path(pipeline.config.output_path) / f"config_{file_tag}.json",
        )

    @staticmethod
    def _forest(variant="z"):
        forest = train.RandomForestModel()
        forest.model.set_params(n_estimators=2, n_jobs=1)
        forest.model.fit([[0], [1], [2], [3]], [0, 0, 1, 1])
        forest.model.aetherscan_latent_variant_ = variant
        forest.is_trained = True
        return forest

    @staticmethod
    def _calibrator():
        return train.fit_probability_calibrator(
            np.array([0.1, 0.9]), np.array([0, 1]), min_isotonic=2
        )

    @classmethod
    def _artifacts(cls, *, active=True):
        return {
            "latent_variant": cls.SWEEP["latent_variant"],
            "active_dims": cls.SWEEP["active_dims"],
            "calibration": {"active": active, "method": "isotonic" if active else None},
        }

    @staticmethod
    def _snapshot(paths):
        return [path.read_bytes() if path.exists() else None for path in paths]

    def _completed(self, pipeline, *, finished=True):
        pipeline.run_state.stages_done = list(TRAINING_STAGES[: 4 if finished else 3])
        pipeline._persist_run_state()

    def _finished(self, pipeline, *, eval_contents=None, preload=True, with_calibrator=True):
        self._completed(pipeline)
        forest, calibrator, artifacts, config = self._paths(pipeline)
        self._forest(self.SWEEP["latent_variant"]).save(str(forest))
        config.write_text(json.dumps({"rf": self.SWEEP}))
        if with_calibrator:
            joblib.dump(self._calibrator(), calibrator)
        if isinstance(eval_contents, dict):
            joblib.dump(eval_contents, artifacts)
        elif eval_contents is not None:
            artifacts.write_bytes(eval_contents)
        if preload:
            self._preload(pipeline)

    @staticmethod
    def _preload(pipeline):
        tag = pipeline.config.checkpoint.save_tag
        _touch_pair(pipeline.config.model_path, tag)
        pipeline.load_models(tag=tag)

    def _assert_sweep(self, pipeline):
        assert {key: getattr(pipeline.config.rf, key) for key in self.SWEEP} == self.SWEEP

    @pytest.mark.parametrize(
        "boundary", ["manifest", "config", "artifacts", "forest", "cal", "set"]
    )
    def test_rf_publication_boundaries(self, make_pipeline, monkeypatch, boundary, caplog):
        class InterruptedError(Exception):
            pass

        pipeline = make_pipeline()
        self._completed(pipeline)
        if boundary == "set":
            pipeline._mark_stage_done(STAGE_HF_UPLOAD)
        forest, calibrator, artifacts, config = self._paths(pipeline)
        self._forest().save(str(forest))
        joblib.dump({"method": "earlier"}, calibrator)
        joblib.dump({**self._artifacts(), "forest_sha256": "stale digest"}, artifacts)
        config.write_text(json.dumps({"rf": {"latent_variant": "z"}}))
        paths = (forest, calibrator, artifacts, config)
        old = self._snapshot(paths)
        pipeline.rf_model = self._forest(self.SWEEP["latent_variant"])
        original_remove, original_replace = os.remove, os.replace

        def remove(path, *args, **kwargs):
            path = Path(path)
            if path == config:
                persisted = load_run_state(pipeline._run_state_path)
                assert persisted.stages_done == list(TRAINING_STAGES[:3])
                assert self._snapshot(paths) == old
                if boundary == "manifest":
                    raise InterruptedError
            original_remove(path, *args, **kwargs)
            if (path == config and boundary == "config") or (
                path == artifacts and boundary == "artifacts"
            ):
                raise InterruptedError

        def replace(src, dst):
            step = {forest: "forest", calibrator: "cal", artifacts: "set"}.get(Path(dst))
            if step is not None:
                assert not config.exists()
                assert not artifacts.exists()
            original_replace(src, dst)
            if step == boundary:
                raise InterruptedError

        with monkeypatch.context() as patch:
            patch.setattr(os, "remove", remove)
            patch.setattr(os, "replace", replace)
            with pytest.raises(InterruptedError):
                pipeline._save_trained_forest(
                    pipeline.run_state.tag, self._artifacts(), {"method": "isotonic"}
                )

        assert config.exists() == (boundary == "manifest")
        assert artifacts.exists() == (boundary in {"manifest", "config", "set"})
        if boundary in {"manifest", "config", "artifacts"}:
            assert forest.read_bytes() == old[0]
        if boundary == "manifest":
            assert self._snapshot(paths) == old
        second = make_pipeline()
        assert second.try_load_rf_for_resume() == (boundary == "set")
        if boundary == "set":
            self._assert_sweep(second)
            assert second.rf_model.model.aetherscan_latent_variant_ == self.SWEEP["latent_variant"]
            assert "saved config" in caplog.text and "has been removed" in caplog.text
            warnings = [r.message for r in caplog.records if r.levelno == logging.WARNING]
            assert any(
                f"The copy uploaded to the Hub in '{pipeline.config.hf.repo_id}' under this "
                "tag is the previous forest; replacing it takes a launch with the upload "
                "enabled and --force-tag." in message
                for message in warnings
            )

    def test_fresh_publication_does_not_write_manifest_or_warn(self, pipeline, caplog):
        pipeline.rf_model = self._forest()
        pipeline._save_trained_forest(pipeline.run_state.tag, self._artifacts(active=False), None)

        pipeline._persist_run_state.assert_not_called()
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert self._paths(pipeline)[2].is_file()

    @pytest.mark.parametrize(
        "contents", [None, _TRUNCATED_JOBLIB, "legacy"], ids=["missing", "unreadable", "legacy"]
    )
    def test_unfinished_resume_starts_training_with_fresh_forest(
        self, pipeline, monkeypatch, caplog, contents
    ):
        self._completed(pipeline, finished=False)
        forest, _, artifacts, config = self._paths(pipeline)
        self._forest().save(str(forest))
        if contents == "legacy":
            joblib.dump(self._artifacts(), artifacts)
        elif contents is not None:
            artifacts.write_bytes(contents)
        self._preload(pipeline)
        old_model = pipeline.rf_model
        paths = self._paths(pipeline)
        before = self._snapshot(paths)

        class EnteredTraining(BaseException):
            pass

        def enter_training(*args, **kwargs):
            assert pipeline.rf_model is not old_model
            assert not pipeline.rf_model.is_trained
            raise EnteredTraining

        monkeypatch.setattr(train, "check_encoder_trained", enter_training)
        with pytest.raises(EnteredTraining):
            _execute_training_stages(pipeline)
        assert "RF training SKIPPED" not in caplog.text
        assert not config.exists()
        assert self._snapshot(paths) == before

    @pytest.mark.parametrize("contents", [None, _TRUNCATED_JOBLIB], ids=["missing", "unreadable"])
    @pytest.mark.parametrize("preload", [False, True], ids=["cold", "preloaded"])
    def test_finished_resume_without_eval_preserves_the_saved_forest(
        self, pipeline, monkeypatch, caplog, contents, preload
    ):
        self._finished(pipeline, eval_contents=contents, preload=preload)
        assert (pipeline.rf_model is not None) == preload
        paths = self._paths(pipeline)
        before = self._snapshot(paths)
        check_training = Mock()
        monkeypatch.setattr(train, "check_encoder_trained", check_training)
        pipeline.final_save = Mock()
        pipeline.save_models = Mock()
        pipeline.plot_rf_diagnostics = pipeline._load_rf_eval_artifacts

        _execute_training_stages(pipeline)

        check_training.assert_not_called()
        pipeline.final_save.assert_not_called()
        pipeline.save_models.assert_not_called()
        assert pipeline.rf_training_skipped_from_tag is None
        assert self._snapshot(paths) == before
        self._assert_sweep(pipeline)
        warnings = [r.message for r in caplog.records if "Reusing the finished" in r.message]
        assert len(warnings) == 1
        assert "RF plots require a readable eval file that matches the forest" in warnings[0]
        assert pipeline.run_state.stages_failed == [STAGE_RF_PLOTS]
        assert pipeline.rf_model.is_trained
        assert pipeline._rf_forest_digest == _file_digest(str(paths[0]))

    def test_transient_eval_failure_preserves_finished_forest_through_rf_plots(
        self, make_pipeline, monkeypatch, caplog
    ):
        pipeline = make_pipeline()
        self._finished(pipeline)
        forest, calibrator, artifact_file, _ = self._paths(pipeline)
        before = forest.read_bytes()
        features = np.arange(4).reshape(-1, 1)
        joblib.dump(
            {
                **self._artifacts(),
                "tag": pipeline.run_state.tag,
                "forest_sha256": _file_digest(str(forest)),
                "calibrator_sha256": _file_digest(str(calibrator)),
                "train_features": features,
                "val_features": features,
                "val_binary_labels": np.array([0, 0, 1, 1]),
            },
            artifact_file,
        )

        load = joblib.load
        reads = 0

        def fail_first_eval_read(path, *args, **kwargs):
            nonlocal reads
            if Path(path) == artifact_file:
                reads += 1
                if reads == 1:
                    raise OSError("transient read failure")
            return load(path, *args, **kwargs)

        @contextmanager
        def compute_without_pool(rf_path, n_workers, background=None):
            assert rf_path == str(forest)
            assert forest.read_bytes() == before

            def run_pass(kind, values, **kwargs):
                shape = (*values.shape, values.shape[1]) if kind == "interaction" else values.shape
                return np.arange(len(values)), np.zeros(shape), 0.0

            yield run_pass

        monkeypatch.setattr(train.joblib, "load", fail_first_eval_read)
        monkeypatch.setattr(train, "shap_pool", compute_without_pool)
        monkeypatch.setattr(
            train,
            "shap",
            types.SimpleNamespace(TreeExplainer=Mock(return_value=Mock(expected_value=0.5))),
        )
        # Keep the stage, evaluator and SHAP computation real. Skip only figure rendering.
        monkeypatch.setattr(pipeline, "_attempt_plots", Mock())
        pipeline.final_save = Mock()
        reload = Mock(wraps=pipeline.try_load_rf_for_resume)
        monkeypatch.setattr(pipeline, "try_load_rf_for_resume", reload)

        _execute_training_stages(pipeline)

        reload.assert_called_once_with()
        pipeline.final_save.assert_not_called()
        assert reads == 2
        assert "Reusing the finished Random Forest without its eval artifacts" in caplog.text
        assert pipeline.run_state.is_stage_done(STAGE_RF_PLOTS)
        assert forest.read_bytes() == before
        assert make_pipeline().try_load_rf_for_resume()

    @pytest.mark.parametrize("remembered", [False, True])
    def test_rf_plot_loader_rejects_artifacts_without_a_matching_digest(
        self, pipeline, monkeypatch, remembered
    ):
        self._finished(pipeline)
        forest, _, artifact_file, _ = self._paths(pipeline)
        if remembered:
            pipeline.train_random_forest()
        joblib.dump({**self._artifacts(), "forest_sha256": "different digest"}, artifact_file)
        load = Mock(wraps=joblib.load)
        monkeypatch.setattr(train.joblib, "load", load)
        refusal = f"RF eval artifacts at {artifact_file} do not match {forest}"

        for _ in range(10):
            with pytest.raises(ValueError) as refused:
                pipeline._load_rf_eval_artifacts()
            assert str(refused.value) == refusal
        load.assert_called_once_with(str(artifact_file))
        assert not pipeline._rf_artifacts_cache

        pipeline._clear_rf_caches()
        with pytest.raises(ValueError) as refused:
            pipeline._load_rf_eval_artifacts()
        assert str(refused.value) == refusal
        assert load.call_count == 2

        pipeline._save_trained_forest(pipeline.run_state.tag, self._artifacts(active=False), None)
        assert pipeline._load_rf_eval_artifacts()["forest_sha256"] == _file_digest(str(forest))
        assert load.call_count == 3

    @pytest.mark.parametrize("problem", ["forest", "calibrator", "different-calibrator"])
    def test_mismatched_set_refuses_reload_without_changing_model_or_config(
        self, pipeline, caplog, problem
    ):
        forest, calibrator, artifacts, _ = self._paths(pipeline)
        self._forest().save(str(forest))
        if problem == "different-calibrator":
            joblib.dump({"method": "different"}, calibrator)
        digest = "old forest" if problem == "forest" else _file_digest(str(forest))
        joblib.dump(
            {**self._artifacts(), "forest_sha256": digest, "calibrator_sha256": "expected"},
            artifacts,
        )
        self._preload(pipeline)
        model = pipeline.rf_model
        before = pipeline.config.to_dict()
        assert not pipeline.try_load_rf_for_resume()
        assert pipeline.rf_model is model
        assert pipeline.config.to_dict() == before
        assert pipeline._rf_forest_digest is None
        warnings = [r.message for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        path = forest if problem == "forest" else calibrator
        reason, failed_path, _ = pipeline._rf_resume_failure
        assert failed_path == str(path)
        assert reason == ("missing" if problem == "calibrator" else "mismatch")
        assert str(path) in warnings[0]
        if reason == "mismatch":
            assert str(artifacts) in warnings[0]

    @pytest.mark.parametrize(
        "problem",
        [
            "forest-digest",
            "torn-forest-mismatch",
            "unreadable-forest",
            "missing-calibrator",
            "legacy-missing-calibrator",
            "keep-missing-calibrator",
            "load-file-not-found",
            "calibrator-digest",
            "unreadable-calibrator",
            "missing-config",
            "unreadable-config",
        ],
    )
    def test_finished_rf_stage_refusal_stops_train_command(
        self, pipeline, monkeypatch, caplog, problem
    ):
        self._finished(pipeline, preload=False, with_calibrator="missing-calibrator" not in problem)
        forest, calibrator, artifacts, config = paths = self._paths(pipeline)
        if problem in {"unreadable-forest", "torn-forest-mismatch"}:
            forest.write_bytes(_TRUNCATED_JOBLIB)
        if problem not in {
            "torn-forest-mismatch",
            "keep-missing-calibrator",
            "load-file-not-found",
        }:
            self._preload(pipeline)

        if problem == "load-file-not-found":
            monkeypatch.setattr(
                train.RandomForestModel, "load", Mock(side_effect=FileNotFoundError("forest part"))
            )
        elif problem == "legacy-missing-calibrator":
            joblib.dump(self._artifacts(), artifacts)
        elif problem == "missing-config":
            config.unlink()
        elif problem == "unreadable-config":
            config.write_text("{")
        elif problem != "keep-missing-calibrator":
            digest = (
                "old forest"
                if problem in {"forest-digest", "torn-forest-mismatch"}
                else _file_digest(str(forest))
            )
            calibrated = "calibrator" in problem
            if problem in {"calibrator-digest", "unreadable-calibrator"}:
                joblib.dump({"method": "earlier"}, calibrator)
            if problem == "unreadable-calibrator":

                def digest_with_unreadable_calibrator(path):
                    if path == str(calibrator):
                        raise PermissionError("calibrator cannot be read")
                    return _file_digest(path)

                monkeypatch.setattr(train, "_file_digest", digest_with_unreadable_calibrator)
            joblib.dump({**self._artifacts(active=calibrated), "forest_sha256": digest}, artifacts)
        before = self._snapshot(paths)
        rf_settings = pipeline.config.to_dict()["rf"]
        manifest = Path(pipeline._run_state_path).read_bytes()
        pipeline.config.training.max_retries = 3
        pipeline.config.hf.upload_after_training = True
        pipeline.save_models = Mock()
        pipeline.plot_rf_diagnostics = Mock()
        pipeline.upload_to_hf = Mock()
        check_training = Mock()
        construct = Mock(return_value=pipeline)
        sleep = Mock()
        monkeypatch.setattr(train, "check_encoder_trained", check_training)
        monkeypatch.setattr(train, "TrainingPipeline", construct)
        monkeypatch.setattr(main, "time", types.SimpleNamespace(sleep=sleep))
        monkeypatch.setattr(main, "setup_gpu_strategy", object)
        monkeypatch.setattr(main, "stage_timer", lambda *args: nullcontext())
        monkeypatch.setattr(
            main,
            "DataPreprocessor",
            lambda: types.SimpleNamespace(load_train_data=lambda: np.empty(0)),
        )
        with pytest.raises(SystemExit) as refused:
            main.train_command()
        assert refused.value.code == 1
        construct.assert_called_once()
        sleep.assert_not_called()
        check_training.assert_not_called()
        pipeline.save_models.assert_not_called()
        pipeline.plot_rf_diagnostics.assert_not_called()
        pipeline.upload_to_hf.assert_not_called()
        assert self._snapshot(paths) == before
        assert pipeline.config.to_dict()["rf"] == rf_settings
        assert pipeline._rf_forest_digest is None
        assert Path(pipeline._run_state_path).read_bytes() == manifest
        (error,) = [r.message for r in caplog.records if r.levelno == logging.ERROR]
        assert (
            "start a new run (launch without --load-tag, --load-dir, --start-round and "
            "--restart-tag)." in error
        )
        reason, path, _ = pipeline._rf_resume_failure
        if problem == "forest-digest":
            assert (reason, path) == ("mismatch", str(forest))
            assert f"Remove {artifacts} to keep the forest without its RF plots" in error
        elif problem == "torn-forest-mismatch":
            assert (reason, path) == ("mismatch", str(forest))
            assert "Restore the file" in error and str(forest) in error
            assert f"Remove {artifacts}" not in error
        elif "calibrator" in problem:
            if problem == "keep-missing-calibrator":
                assert (reason, path) == ("missing", str(artifacts))
                assert pipeline.rf_model is None
            else:
                expected = {
                    "missing-calibrator": "missing",
                    "legacy-missing-calibrator": "missing",
                    "calibrator-digest": "mismatch",
                    "unreadable-calibrator": "unreadable",
                }
                assert (reason, path) == (expected[problem], str(calibrator))
            assert str(calibrator) in error
            assert "Restore the calibrator that belongs to this forest" in error
            assert f"Remove {artifacts}" not in error
        elif problem == "load-file-not-found":
            assert (reason, path) == ("missing", str(artifacts))
            assert "forest part" in error
            assert "Restore the file" in error and str(forest) in error
        elif problem == "unreadable-forest":
            assert (reason, path) == ("unreadable", str(forest))
            assert "Restore the file" in error and str(forest) in error
        else:
            assert (reason, path) == ("missing", str(artifacts))
            assert "Restore the file" in error and str(config) in error

    @pytest.mark.parametrize("preload", [False, True])
    def test_finished_run_can_replace_a_missing_forest(self, pipeline, monkeypatch, preload):
        self._finished(pipeline, preload=preload)
        forest, _, artifacts, _ = self._paths(pipeline)
        joblib.dump(
            {**self._artifacts(active=False), "forest_sha256": _file_digest(str(forest))},
            artifacts,
        )
        forest.unlink()
        if not preload:
            self._preload(pipeline)
        paths = self._paths(pipeline)
        before = self._snapshot(paths)

        class EnteredTraining(BaseException):
            pass

        def enter_training(*args, **kwargs):
            assert not pipeline.rf_model.is_trained
            raise EnteredTraining

        monkeypatch.setattr(train, "check_encoder_trained", enter_training)
        with pytest.raises(EnteredTraining):
            _execute_training_stages(pipeline)
        reason, path, _ = pipeline._rf_resume_failure
        assert (reason, path) == ("missing", str(forest))
        assert self._snapshot(paths) == before

    def test_publishing_uncalibrated_forest_removes_old_calibrator(self, pipeline):
        _, calibrator, artifacts, _ = self._paths(pipeline)
        joblib.dump({"method": "earlier"}, calibrator)
        pipeline.rf_model = self._forest()
        pipeline._save_trained_forest(pipeline.run_state.tag, self._artifacts(active=False), None)
        assert not calibrator.exists()
        assert joblib.load(artifacts)["calibrator_sha256"] is None
        assert pipeline.try_load_rf_for_resume()

    @pytest.mark.parametrize("stop", [False, True])
    def test_load_models_with_torn_forest(self, pipeline, monkeypatch, caplog, stop):
        forest, _, _, _ = self._paths(pipeline)
        forest.write_bytes(_TRUNCATED_JOBLIB)
        if stop:
            with monkeypatch.context() as patch:
                patch.setattr(
                    ResourceManager, "_instance", types.SimpleNamespace(_signal_exit_status=143)
                )
                with pytest.raises(ShutdownRequested):
                    self._preload(pipeline)
        else:
            self._preload(pipeline)
            assert f"Cannot load Random Forest at {forest}" in caplog.text
        assert pipeline.rf_model is None
        assert pipeline._rf_loaded_from_tag is None

    def test_final_save_leaves_verified_forest_bytes_untouched(self, make_pipeline, caplog):
        first = make_pipeline()
        forest, _, _, config = self._paths(first)
        first.rf_model = self._forest()
        first.rf_model.model.n_jobs = None  # Derived sklearn default before the relaunch.
        first._save_trained_forest(first.run_state.tag, self._artifacts(active=False), None)
        before = forest.read_bytes()
        resumed = make_pipeline()
        assert resumed.try_load_rf_for_resume()
        assert resumed.rf_model.model.n_jobs == 1
        with caplog.at_level(logging.INFO, logger=train.logger.name):
            resumed.final_save()
        assert forest.read_bytes() == before
        assert "already on disk" in caplog.text
        assert json.loads(config.read_text())["rf"]["active_dims"] == [0, 2]

    @pytest.mark.parametrize("prior_config", [None, '{"previous": true}'])
    def test_final_save_publishes_missing_forest_and_keeps_config_atomic(
        self, pipeline, monkeypatch, prior_config
    ):
        forest, _, _, config = self._paths(pipeline)
        pipeline.rf_model = self._forest()
        if prior_config is not None:
            config.write_text(prior_config)

        dump = json.dump

        def fail_config_dump(data, out, **kwargs):
            if Path(out.name).name.startswith(f"{config.name}."):
                out.write('{"rf": ')
                raise OSError("disk full")
            dump(data, out, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(train.json, "dump", fail_config_dump)
            with pytest.raises(OSError, match="disk full"):
                pipeline.final_save()
        assert joblib.load(forest).n_estimators == 2
        assert (config.read_text() if config.exists() else None) == prior_config
        assert not list(config.parent.glob(f"{config.name}.*.tmp"))
        pipeline.final_save()
        assert json.loads(config.read_text())["rf"]["n_jobs"] == 1

    def test_legacy_artifacts_load_with_one_warning(self, pipeline, caplog):
        forest, calibrator, artifacts, _ = self._paths(pipeline)
        self._forest().save(str(forest))
        joblib.dump(self._calibrator(), calibrator)
        joblib.dump(self._artifacts(), artifacts)
        assert pipeline.try_load_rf_for_resume()
        self._assert_sweep(pipeline)
        warnings = [r.message for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert "Cannot verify legacy" in warnings[0] and str(artifacts) in warnings[0]

    def test_unreadable_legacy_calibrator_refuses_finished_relaunch(self, pipeline):
        self._finished(pipeline, eval_contents=self._artifacts(), preload=False)
        _, calibrator, _, _ = self._paths(pipeline)
        calibrator.write_bytes(_TRUNCATED_JOBLIB)

        assert not pipeline.try_load_rf_for_resume()
        reason, path, detail = pipeline._rf_resume_failure
        assert (reason, path) == ("unreadable", str(calibrator))
        assert detail
        with pytest.raises(
            ResumeRefusedError, match="Restore the calibrator that belongs to this forest"
        ) as refused:
            pipeline.train_random_forest()
        assert f"{calibrator}: {detail}." in str(refused.value)

    def test_unreadable_saved_config_calibrator_refuses_reuse(self, pipeline):
        self._finished(pipeline, preload=False)
        forest, calibrator, _, config = self._paths(pipeline)
        calibrator.write_bytes(_TRUNCATED_JOBLIB)
        before = self._snapshot((forest, config))
        assert not pipeline.try_load_rf_for_resume()

        with pytest.raises(
            ResumeRefusedError, match="Restore the calibrator that belongs to this forest"
        ) as refused:
            pipeline._reuse_finished_forest(pipeline.run_state.tag)

        assert str(calibrator) in str(refused.value)
        assert self._snapshot((forest, config)) == before

    @pytest.mark.parametrize(
        ("error", "detail"),
        [
            (FileNotFoundError("missing at load"), "Calibrator is missing"),
            (OSError("unreadable at load"), "OSError: unreadable at load"),
        ],
        ids=["missing", "unreadable"],
    )
    def test_saved_config_calibrator_refusal_preserves_load_cause(
        self, pipeline, monkeypatch, error, detail
    ):
        self._finished(pipeline, with_calibrator=False)
        _, calibrator, _, _ = self._paths(pipeline)
        assert not pipeline.try_load_rf_for_resume()
        load = Mock(side_effect=error)
        monkeypatch.setattr(train.joblib, "load", load)

        with pytest.raises(
            ResumeRefusedError, match="Restore the calibrator that belongs to this forest"
        ) as refused:
            pipeline._reuse_finished_forest(pipeline.run_state.tag)

        load.assert_called_once_with(str(calibrator))
        assert f"{calibrator}: {detail}." in str(refused.value)
        assert refused.value.__cause__ is error

    def test_saved_config_calibrator_load_propagates_stop(self, pipeline, monkeypatch, caplog):
        self._finished(pipeline)
        _, calibrator, _, _ = self._paths(pipeline)
        assert not pipeline.try_load_rf_for_resume()
        error = OSError("calibrator read interrupted")
        caplog.clear()
        with monkeypatch.context() as patch:

            def stop_during_load(path):
                assert path == str(calibrator)
                patch.setattr(
                    ResourceManager, "_instance", types.SimpleNamespace(_signal_exit_status=143)
                )
                raise error

            patch.setattr(train.joblib, "load", stop_during_load)
            with pytest.raises(ShutdownRequested) as stopped:
                pipeline._reuse_finished_forest(pipeline.run_state.tag)

        assert stopped.value.args == (143,)
        assert stopped.value.__cause__ is error
        assert not caplog.records

    def test_saved_config_uncalibrated_forest_skips_calibrator_load(self, pipeline, monkeypatch):
        self._finished(pipeline, preload=False, with_calibrator=False)
        forest, calibrator, _, config = self._paths(pipeline)
        settings = {**self.SWEEP, "calibration_active": False, "calibration_method": None}
        config.write_text(json.dumps({"rf": settings}))
        assert not pipeline.try_load_rf_for_resume()
        load = Mock(wraps=joblib.load)
        monkeypatch.setattr(train.joblib, "load", load)

        assert pipeline._reuse_finished_forest(pipeline.run_state.tag)

        assert not calibrator.exists()
        assert all(Path(call.args[0]) != calibrator for call in load.call_args_list)
        assert pipeline.rf_model.is_trained
        assert pipeline._rf_forest_digest == _file_digest(str(forest))
        assert not pipeline.config.rf.calibration_active

    @pytest.mark.parametrize(
        "payload",
        [
            [],
            {"method": "isotonic"},
            {"method": "unknown", "model": None},
            {"method": "sigmoid", "model": None},
            {"method": "isotonic", "model": IsotonicRegression},
        ],
        ids=["list", "missing-model", "unknown-method", "missing-scoring-call", "estimator-class"],
    )
    @pytest.mark.parametrize("with_eval", [True, False], ids=["legacy-eval", "saved-config"])
    def test_wrong_calibrator_shape_refuses_finished_relaunch(self, pipeline, payload, with_eval):
        self._finished(
            pipeline,
            eval_contents=self._artifacts() if with_eval else None,
            preload=False,
            with_calibrator=False,
        )
        _, calibrator, _, _ = self._paths(pipeline)
        joblib.dump(payload, calibrator)
        detail = probability_calibrator_problem(payload)
        assert detail is not None

        assert not pipeline.try_load_rf_for_resume()
        if with_eval:
            assert pipeline._rf_resume_failure == ("unreadable", str(calibrator), detail)
        with pytest.raises(
            ResumeRefusedError, match="Restore the calibrator that belongs to this forest"
        ) as refused:
            pipeline.train_random_forest()
        assert f"{calibrator}: {detail}." in str(refused.value)

    @pytest.mark.parametrize("finished", [False, True], ids=["unfinished", "finished"])
    def test_relaunch_reports_calibrator_probe_failure(self, pipeline, monkeypatch, finished):
        self._finished(
            pipeline, eval_contents=None if finished else self._artifacts(), preload=False
        )
        if not finished:
            self._completed(pipeline, finished=False)
        _, calibrator, _, _ = self._paths(pipeline)
        monkeypatch.setattr(
            IsotonicRegression, "predict", Mock(side_effect=RuntimeError("model cannot score"))
        )
        detail = (
            "not a usable probability calibrator: its model could not map a probability "
            "(RuntimeError: model cannot score)"
        )

        assert not pipeline.try_load_rf_for_resume()
        if finished:
            with pytest.raises(ResumeRefusedError) as refused:
                pipeline._reuse_finished_forest(pipeline.run_state.tag)
            assert f"{calibrator}: {detail}." in str(refused.value)
        else:
            assert pipeline._rf_resume_failure == ("unreadable", str(calibrator), detail)

    @pytest.mark.parametrize(
        "recorded", ["isotonic", "sigmoid", None], ids=["matching", "mismatch", "unrecorded"]
    )
    @pytest.mark.parametrize("with_eval", [True, False], ids=["legacy-eval", "saved-config"])
    def test_recorded_calibrator_method(self, pipeline, recorded, with_eval):
        artifacts = self._artifacts()
        settings = self.SWEEP.copy()
        if recorded is None:
            artifacts["calibration"].pop("method")
            settings.pop("calibration_method")
        else:
            artifacts["calibration"]["method"] = recorded
            settings["calibration_method"] = recorded
        self._finished(pipeline, eval_contents=artifacts if with_eval else None, preload=False)
        _, calibrator, _, config = self._paths(pipeline)
        if not with_eval:
            config.write_text(json.dumps({"rf": settings}))

        loaded = pipeline.try_load_rf_for_resume()
        if recorded != "sigmoid":
            if with_eval:
                assert loaded
            else:
                assert not loaded
                assert pipeline._reuse_finished_forest(pipeline.run_state.tag)
            assert pipeline.rf_model.is_trained
            assert pipeline.config.rf.calibration_method == recorded
            return

        detail = "calibrator method 'isotonic' does not match the recorded 'sigmoid'"
        assert not loaded
        if with_eval:
            assert pipeline._rf_resume_failure == ("mismatch", str(calibrator), detail)
        with pytest.raises(
            ResumeRefusedError, match="Restore the calibrator that belongs to this forest"
        ) as refused:
            pipeline.train_random_forest()
        assert f"{calibrator}: {detail}." in str(refused.value)

    def test_finished_legacy_resume_skips_training_and_final_save(self, pipeline, caplog):
        self._finished(pipeline, eval_contents=self._artifacts(), preload=False)
        paths = self._paths(pipeline)
        before = self._snapshot(paths)
        pipeline.train_random_forest = Mock()
        pipeline.final_save = Mock()
        pipeline.plot_rf_diagnostics = Mock()

        _execute_training_stages(pipeline)

        pipeline.train_random_forest.assert_not_called()
        pipeline.final_save.assert_not_called()
        pipeline.plot_rf_diagnostics.assert_called_once_with()
        assert self._snapshot(paths) == before
        self._assert_sweep(pipeline)
        warnings = [r.message for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert "Cannot verify legacy" in warnings[0]

    def test_bound_inactive_set_warns_about_loose_calibrator(self, pipeline, caplog):
        forest, calibrator, artifacts, _ = self._paths(pipeline)
        self._forest().save(str(forest))
        joblib.dump({"method": "earlier"}, calibrator)
        joblib.dump(
            {**self._artifacts(active=False), "forest_sha256": _file_digest(str(forest))},
            artifacts,
        )
        assert pipeline.try_load_rf_for_resume()
        assert f"{calibrator} does not belong to this forest" in caplog.text
        assert calibrator.is_file()

    def test_reload_propagates_stop_from_artifact_load(self, pipeline, monkeypatch, caplog):
        forest, _, artifacts, _ = self._paths(pipeline)
        self._forest().save(str(forest))
        artifacts.write_bytes(_TRUNCATED_JOBLIB)
        caplog.clear()
        with monkeypatch.context() as patch:
            patch.setattr(
                ResourceManager, "_instance", types.SimpleNamespace(_signal_exit_status=143)
            )
            with pytest.raises(ShutdownRequested):
                pipeline.try_load_rf_for_resume()
        assert pipeline.rf_model is None
        assert not caplog.records

    def test_fresh_training_prelude_does_not_persist(self, pipeline, monkeypatch, caplog):
        class StopBeforeTraining(BaseException):
            pass

        pipeline._resumed = False
        caplog.set_level(logging.WARNING, logger=train.logger.name)
        monkeypatch.setattr(train, "check_encoder_trained", Mock(side_effect=StopBeforeTraining))
        with pytest.raises(StopBeforeTraining):
            pipeline.train_random_forest()

        pipeline._persist_run_state.assert_not_called()
        assert caplog.record_tuples == []

    @pytest.mark.parametrize("prior_variant", [False, True], ids=["absent", "existing"])
    def test_variant_dump_failure_does_not_publish_partial_forest(
        self, pipeline, monkeypatch, tmp_path, prior_variant
    ):
        pipeline._resumed = False
        pipeline._round_data_base_dir = str(tmp_path)
        pipeline._obtain_rf_dataset = Mock()
        pipeline.strategy = types.SimpleNamespace(num_replicas_in_sync=1)
        pipeline.config.rf.n_estimators = 2
        n_observations = pipeline.config.data.num_observations
        latent_dim = pipeline.config.beta_vae.latent_dim
        latents = np.zeros((8 * n_observations, latent_dim), dtype=np.float32)
        pipeline._distributed_encode = Mock(return_value=(latents, latents, latents))
        monkeypatch.setattr(train, "check_encoder_trained", Mock(return_value=True))
        monkeypatch.setattr(
            train,
            "load_round_arrays",
            Mock(
                return_value={
                    "labels": np.array(["false_no_signal", "true_only_eti"] * 8),
                }
            ),
        )
        monkeypatch.setattr(
            train,
            "prepare_distributed_train_dataset",
            Mock(
                return_value={
                    "train_dataset": None,
                    "val_dataset": None,
                    "n_train_trimmed": 8,
                    "n_val_trimmed": 8,
                    "train_steps": 1,
                    "accumulation_steps": 1,
                    "val_steps": 1,
                    "_train_holder": Mock(),
                    "train_indices": np.arange(8),
                    "val_indices": np.arange(8, 16),
                }
            ),
        )
        monkeypatch.setattr(
            train,
            "_rf_evaluation_indices",
            Mock(return_value=(np.arange(4), np.arange(4, 6), np.arange(6, 8), "row_shuffle")),
        )
        forest, _, _, _ = self._paths(pipeline)
        first, second = train.VARIANT_ORDER[:2]
        first_path, second_path = (
            forest.with_name(f"{forest.stem}_{variant}.joblib") for variant in (first, second)
        )
        if prior_variant:
            self._forest(second).save(str(second_path))
        before = self._snapshot((second_path,))
        dump = joblib.dump

        def fail_second_dump(model, path):
            if model.aetherscan_latent_variant_ == second:
                Path(path).write_bytes(_TRUNCATED_JOBLIB)
                raise OSError("disk full")
            return dump(model, path)

        monkeypatch.setattr(train.joblib, "dump", fail_second_dump)
        with pytest.raises(OSError, match="disk full"):
            pipeline.train_random_forest()

        assert joblib.load(first_path).aetherscan_latent_variant_ == first
        assert self._snapshot((second_path,)) == before
        assert not list(forest.parent.glob("*.tmp"))

    def test_reload_exit_keeps_stage_completions(self, pipeline, monkeypatch):
        completed = [STAGE_RF_TRAIN, STAGE_FINAL_SAVE]
        pipeline.run_state.stages_done = completed.copy()
        monkeypatch.setattr(pipeline, "try_load_rf_for_resume", Mock(return_value=True))
        pipeline.train_random_forest()
        pipeline.try_load_rf_for_resume.assert_called_once_with()
        pipeline._shutdown_round_producer.assert_called_once_with()
        assert pipeline.run_state.stages_done == completed
        pipeline._persist_run_state.assert_not_called()


class TestBuildEpochHistory:
    """#277 problem 6: the real global-epoch axis — gaps stay gaps, no positional compression."""

    def test_positions_use_real_epoch_numbers(self):
        stats = [
            {"stat_name": "total_loss", "round_number": 1, "epoch_number": 1, "value": 1.0},
            {"stat_name": "total_loss", "round_number": 1, "epoch_number": 2, "value": 2.0},
            {"stat_name": "total_loss", "round_number": 2, "epoch_number": 1, "value": 4.0},
        ]
        epochs, history = build_epoch_history(stats, epochs_per_round=3)
        assert list(epochs) == [1, 2, 3, 4]
        values = history["total_loss"]
        assert values[0] == 1.0 and values[1] == 2.0 and values[3] == 4.0
        # Round 1 epoch 3 never committed -> NaN gap, NOT round 2's value shifted left
        assert math.isnan(values[2])

    def test_gap_is_not_compressed(self):
        stats = [
            {"stat_name": "kl_loss", "round_number": 1, "epoch_number": 1, "value": 1.0},
            {"stat_name": "kl_loss", "round_number": 1, "epoch_number": 5, "value": 5.0},
        ]
        epochs, history = build_epoch_history(stats, epochs_per_round=10)
        assert list(epochs) == [1, 2, 3, 4, 5]
        values = history["kl_loss"]
        assert values[0] == 1.0 and values[4] == 5.0
        assert all(math.isnan(v) for v in values[1:4])

    def test_duplicate_rows_last_wins(self):
        stats = [
            {"stat_name": "lr", "round_number": 1, "epoch_number": 1, "value": 0.1},
            {"stat_name": "lr", "round_number": 1, "epoch_number": 1, "value": 0.2},
        ]
        _, history = build_epoch_history(stats, epochs_per_round=2)
        assert history["lr"] == [0.2]

    def test_rows_without_round_or_epoch_are_skipped(self):
        stats = [
            {"stat_name": "scalar", "round_number": None, "epoch_number": None, "value": 9.0},
            {"stat_name": "total_loss", "round_number": 1, "epoch_number": 1, "value": 1.0},
        ]
        epochs, history = build_epoch_history(stats, epochs_per_round=5)
        assert list(epochs) == [1]
        assert "scalar" not in history

    def test_empty_input(self):
        epochs, history = build_epoch_history([], epochs_per_round=5)
        assert list(epochs) == []
        assert history == {}


class TestPlotFlushGates:
    """#277 problem 5: a failed flush (or a pending bulk backlog) skips the plot — it never
    renders a partial result set. Raising is the skip mechanism: per-round callers catch and
    log; _run_plot_group records a non-critical failure."""

    @staticmethod
    def _pipeline_with_db(flush_ok: bool = True, backlog: int = 0):
        pipeline = TrainingPipeline.__new__(TrainingPipeline)
        config = get_config()
        config.checkpoint.save_tag = "test_20260101_000000"
        pipeline.config = config

        class _DBStub:
            def flush(self, timeout=None, *, strict=False):
                assert strict
                return flush_ok

            def injection_backlog_rows(self, max_round=None):
                return backlog

        pipeline.db = _DBStub()
        pipeline.start_time = 0.0
        return pipeline

    def test_loss_curves_skip_on_flush_failure(self):
        pipeline = self._pipeline_with_db(flush_ok=False)
        with pytest.raises(RuntimeError, match="skipping the beta-VAE loss curves"):
            pipeline.plot_beta_vae_loss_curves()

    def test_stability_skip_on_flush_failure(self):
        pipeline = self._pipeline_with_db(flush_ok=False)
        with pytest.raises(RuntimeError, match="skipping the training stability plot"):
            pipeline.plot_beta_vae_training_stability()

    def test_injection_skip_on_bulk_backlog(self):
        pipeline = self._pipeline_with_db(flush_ok=True, backlog=7)
        with pytest.raises(RuntimeError, match="bulk lane"):
            pipeline.plot_injection_stats(round_number=1)

    def test_injection_skip_on_flush_failure(self):
        pipeline = self._pipeline_with_db(flush_ok=False, backlog=0)
        with pytest.raises(RuntimeError, match="skipping injection"):
            pipeline.plot_injection_stats(round_number=1)

    def test_posterior_collapse_skip_on_flush_failure(self):
        pipeline = self._pipeline_with_db(flush_ok=False)
        with pytest.raises(RuntimeError, match="skipping the posterior-collapse plot"):
            pipeline.plot_posterior_collapse()

    def test_latent_space_gif_skip_on_flush_failure(self, tmp_path):
        pipeline = self._pipeline_with_db(flush_ok=False)
        with pytest.raises(RuntimeError, match="skipping the latent space GIF"):
            pipeline.plot_latent_space_gif(dir=str(tmp_path))


class TestLatentGifFitPoolGate:
    @pytest.fixture
    def pipeline_and_sweep(self, monkeypatch, tmp_path):
        pipeline = TrainingPipeline.__new__(TrainingPipeline)
        pipeline.config = get_config()
        pipeline.config.checkpoint.save_tag = "test_20260101_000000"
        pipeline.config.data.num_observations = 2
        pipeline.config.training.latent_viz_umap_n_neighbors = [5]
        pipeline.config.training.latent_viz_umap_min_dist = [0.1]
        pipeline.start_time = 0.0
        pipeline.db = Mock()
        pipeline.db.flush.return_value = True
        pipeline.db.query_latent_snapshot_keys.return_value = [
            {
                "model_name": "vae",
                "round_number": 1,
                "epoch_number": 1,
                "step_number": 1,
                "snr_base": 1,
                "snr_range": 1,
            }
        ]

        mkdtemp = train.tempfile.mkdtemp
        make_temp_dir = Mock(side_effect=lambda **kwargs: mkdtemp(dir=tmp_path, **kwargs))
        sweep = Mock(return_value=[])
        monkeypatch.setattr(train.tempfile, "mkdtemp", make_temp_dir)
        monkeypatch.setattr(train, "run_umap_gif_sweep", sweep)
        return pipeline, make_temp_dir, sweep

    @staticmethod
    def _set_snapshot(pipeline, cap, signal_types):
        pipeline.config.training.latent_viz_umap_fit_max_samples = cap
        pipeline.db.query_latent_snapshots.return_value = [
            {"signal_type": signal_type, "latent_vector": json.dumps([[0, 1], [2, 3]])}
            for signal_type in signal_types
        ]

    @pytest.mark.parametrize(
        ("cap", "signal_types", "expected", "cap_limits_fit"),
        [
            pytest.param(
                100,
                ["false_no_signal", "false_with_rfi", "true_only_eti"],
                [("cadence-level", 3)],
                False,
                id="cadence-too-small",
            ),
            pytest.param(
                100,
                ["false_no_signal"],
                [("obs-level", 2), ("cadence-level", 1)],
                False,
                id="both-too-small",
            ),
            pytest.param(
                2,
                ["false_no_signal"] * 4,
                [("obs-level", 2), ("cadence-level", 2)],
                True,
                id="both-limited-by-cap",
            ),
        ],
    )
    def test_undersized_pool_skips_sweep(
        self, cap, signal_types, expected, cap_limits_fit, pipeline_and_sweep, caplog
    ):
        pipeline, make_temp_dir, sweep = pipeline_and_sweep
        self._set_snapshot(pipeline, cap, signal_types)

        assert pipeline.plot_latent_space_gif() is None
        make_temp_dir.assert_not_called()
        sweep.assert_not_called()
        warnings = [
            record.getMessage()
            for record in caplog.records
            if record.name == train.__name__
            and record.levelno == logging.WARNING
            and "skipping GIF generation" in record.getMessage()
        ]
        assert len(warnings) == len(expected)
        for warning, (level, size) in zip(warnings, expected, strict=True):
            noun = "latent" if size == 1 else "latents"
            assert f"The {level} UMAP fit pool has {size} {noun} and needs" in warning
            assert ("--latent-viz-umap-fit-max-samples" in warning) == cap_limits_fit

    def test_pools_with_at_least_four_latents_reach_sweep(self, pipeline_and_sweep):
        pipeline, make_temp_dir, sweep = pipeline_and_sweep
        self._set_snapshot(
            pipeline, 100, ["false_no_signal", "false_with_rfi", "true_only_eti", "true_eti_rfi"]
        )

        assert pipeline.plot_latent_space_gif() is None
        make_temp_dir.assert_called_once_with(prefix="latent_gif_")
        sweep.assert_called_once()


class TestCheckPosteriorCollapse:
    """#282: advisory posterior-collapse guard (WARN, never fail)."""

    def test_healthy_round_passes(self, caplog):
        with caplog.at_level(logging.WARNING, logger="aetherscan.train"):
            flagged = check_posterior_collapse(
                kl_per_dim=np.array([0.5, 0.8, 0.3, 0.6]),
                low_kl_streaks=np.zeros(4),
                kl_epsilon=0.01,
                min_active_fraction=0.5,
                patience=5,
                tag="round_01",
            )
        assert flagged is False
        assert not [r for r in caplog.records if "POSTERIOR COLLAPSE" in r.message]

    def test_low_active_fraction_flags(self, caplog):
        with caplog.at_level(logging.WARNING, logger="aetherscan.train"):
            flagged = check_posterior_collapse(
                kl_per_dim=np.array([0.5, 0.001, 0.002, 0.003]),
                low_kl_streaks=np.zeros(4),
                kl_epsilon=0.01,
                min_active_fraction=0.5,
                patience=5,
                tag="round_02",
            )
        assert flagged is True
        assert any("POSTERIOR COLLAPSE" in r.message for r in caplog.records)

    def test_stuck_streak_flags_even_with_enough_active(self, caplog):
        with caplog.at_level(logging.WARNING, logger="aetherscan.train"):
            flagged = check_posterior_collapse(
                kl_per_dim=np.array([0.5, 0.8, 0.3, 0.001]),
                low_kl_streaks=np.array([0, 0, 0, 7]),
                kl_epsilon=0.01,
                min_active_fraction=0.5,
                patience=5,
                tag="round_03",
            )
        assert flagged is True
        assert any("dims stuck below epsilon" in r.message for r in caplog.records)


class TestCheckScreeningThreshold:
    """#282: the cascade's screen must lose ~zero recall vs MC-on-everything."""

    def test_safe_screen_passes(self, caplog):
        labels = np.array([1, 1, 0, 0])
        pass1 = np.array([0.9, 0.8, 0.2, 0.1])
        mc = np.array([0.995, 0.992, 0.3, 0.2])
        with caplog.at_level(logging.WARNING, logger="aetherscan.train"):
            stats = check_screening_threshold(
                test_labels=labels,
                pass1_probas=pass1,
                mc_mean_probas=mc,
                screening_threshold=0.5,
                science_threshold=0.99,
                recall_tolerance=0.0,
                tag="t",
            )
        assert stats["screen_recall_loss"] == pytest.approx(0.0)
        assert stats["screen_max_safe_threshold"] == pytest.approx(0.8)
        assert not [r for r in caplog.records if "UNSAFE" in r.message]

    def test_lossy_screen_warns_with_numbers(self, caplog):
        labels = np.array([1, 1, 0])
        pass1 = np.array([0.9, 0.3, 0.1])  # second positive rejected by the screen
        mc = np.array([0.995, 0.995, 0.2])  # ...but MC would have promoted it
        with caplog.at_level(logging.WARNING, logger="aetherscan.train"):
            stats = check_screening_threshold(
                test_labels=labels,
                pass1_probas=pass1,
                mc_mean_probas=mc,
                screening_threshold=0.5,
                science_threshold=0.99,
                recall_tolerance=0.0,
                tag="t",
            )
        assert stats["screen_recall_mc_everything"] == pytest.approx(1.0)
        assert stats["screen_recall_cascade"] == pytest.approx(0.5)
        assert stats["screen_max_safe_threshold"] == pytest.approx(0.3)
        assert any("SCREENING THRESHOLD UNSAFE" in r.message for r in caplog.records)


class TestLatentVariantSelectionPlot:
    """plot_rf_latent_variant_selection renders the #282 variant-selection figure straight from
    the in-memory metrics dict + winner name (no DB, no TF): the recall bar chart with the winner
    highlighted and — when the tie-break passed over a higher-recall variant — the tie band, plus
    the AUC/Brier/ECE/feature-count companions. Driven off a bare __new__ instance."""

    def _pipeline(self, tag):
        pipeline = TrainingPipeline.__new__(TrainingPipeline)
        pipeline.config = get_config()
        pipeline.config.checkpoint.save_tag = tag
        return pipeline

    def _variant_metrics(self):
        # Realistic #282 shape: the simplest variant (z_mean) sits a hair BELOW the top recall
        # (z / z_aug), so the tie-break can pick it and the plot's band spans the traded recall.
        recalls = {
            "z_mean": 0.9994,
            "z": 0.9996,
            "z_aug": 0.9996,
            "z_mean_total_kl": 0.9990,
            "z_mean_obs_logvar": 0.9992,
            "z_mean_dim_logvar": 0.9988,
            "z_mean_logvar_active": 0.9985,
            "z_mean_logvar": 0.9989,
        }
        feats = {
            "z_mean": 48,
            "z": 48,
            "z_aug": 48,
            "z_mean_total_kl": 49,
            "z_mean_obs_logvar": 54,
            "z_mean_dim_logvar": 56,
            "z_mean_logvar_active": 72,
            "z_mean_logvar": 96,
        }
        return {
            name: {
                "recall_at_fpr": recalls[name],
                "roc_auc": 0.990 + 0.001 * i,
                "brier": 0.010 + 0.001 * i,
                "ece": 0.020 + 0.001 * i,
                "n_features": feats[name],
            }
            for i, name in enumerate(recalls)
        }

    def test_writes_nonempty_png_with_tiebreak_winner(self):
        # winner (z_mean) has LOWER recall than the best (z): exercises the tie-band path.
        pipeline = self._pipeline("sel_tiebreak")
        pipeline.plot_rf_latent_variant_selection(self._variant_metrics(), "z_mean")
        path = os.path.join(
            pipeline._training_plots_dir(), "latent_variant_selection_sel_tiebreak.png"
        )
        assert os.path.exists(path)
        assert os.path.getsize(path) > 0

    def test_writes_nonempty_png_when_winner_is_top_recall(self):
        # winner == best (no tie-break): the band collapses; the figure must still render.
        pipeline = self._pipeline("sel_top")
        pipeline.plot_rf_latent_variant_selection(self._variant_metrics(), "z")
        path = os.path.join(pipeline._training_plots_dir(), "latent_variant_selection_sel_top.png")
        assert os.path.exists(path)
        assert os.path.getsize(path) > 0
