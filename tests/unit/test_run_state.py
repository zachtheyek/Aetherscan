"""Unit tests for aetherscan.run_state: manifest round-trip, atomic persistence, corrupt-file
downgrade, and the stage/round bookkeeping helpers that drive the training stage machine."""

from __future__ import annotations

import copy
import json
import logging
import os
from itertools import product
from unittest import mock

import pytest

from aetherscan import run_state, seeding
from aetherscan.config import (
    LEGACY_PROPOSAL,
    NORMALIZATION_CHOICES,
    PROPOSAL_CHOICES,
    TRANSFORM_VERSIONS,
    InferenceConfig,
    get_config,
)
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
    inference_config_fingerprint,
    load_run_state,
    preprocessing_config_fingerprint,
    run_state_path,
    save_run_state,
)


def test_cli_and_run_state_import_without_numpy():
    # The weekly docs workflow imports cli.py on a bare interpreter. cli.py imports this
    # module, which reaches the NumPy-importing seeding module only inside a function.
    import subprocess  # noqa: PLC0415
    import sys  # noqa: PLC0415

    code = "import sys; sys.modules['numpy'] = None; import aetherscan.cli, aetherscan.run_state"
    result = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        env={"PYTHONPATH": "src"},
    )
    assert result.returncode == 0, result.stderr


def test_normalization_fingerprints_match_master_by_default():
    payload = get_config().to_dict()
    bare = copy.deepcopy(payload)
    bare["data"].pop("normalization")
    bare["data"].pop("normalization_version")
    fingerprints = (config_fingerprint, inference_config_fingerprint)
    hashes = [{fingerprint(bare)} for fingerprint in fingerprints]
    for fingerprint in (*fingerprints, preprocessing_config_fingerprint):
        assert fingerprint(payload) == fingerprint(bare)

    for mode in NORMALIZATION_CHOICES[1:]:
        payload["data"]["normalization"] = mode
        for fingerprint, seen in zip(fingerprints, hashes, strict=True):
            explicit = fingerprint(payload)
            assert explicit not in seen
            seen.add(explicit)
            without_version = copy.deepcopy(payload)
            without_version["data"].pop("normalization_version")
            assert fingerprint(without_version) == explicit
            without_version["data"]["normalization_version"] = 2
            assert fingerprint(without_version) != explicit
        assert preprocessing_config_fingerprint(payload) == preprocessing_config_fingerprint(bare)


class TestRunStatePath:
    def test_layout(self, tmp_path):
        assert run_state_path(str(tmp_path), "test_v1") == str(tmp_path / "run_state_test_v1.json")


class TestRoundTrip:
    @pytest.mark.parametrize(
        "record",
        [
            None,
            [],
            {"round_01": {"encoder": "a" * 64}},
            {"final": {"encoder": "x", "decoder": "b" * 64}},
        ],
    )
    def test_checkpoint_digests_read_legacy_or_discard_damaged_record(
        self, tmp_path, caplog, record
    ):
        path = tmp_path / "run_state_train.json"
        payload = {"tag": "train", "run_start_time": 1.0, "completed_rounds": [1]}
        if record is not None:
            payload["checkpoint_digests"] = record
        path.write_text(json.dumps(payload))

        state = load_run_state(str(path))

        assert state.completed_rounds == [1]
        assert state.checkpoint_digests == {}
        warnings = [r.message for r in caplog.records if r.levelno == logging.WARNING]
        assert warnings == (
            []
            if record is None
            else [
                f"Run state at {path} has an invalid checkpoint_digests record — ignoring it."
                if isinstance(record, list)
                else f"Run state at {path} dropped 1 damaged checkpoint digest entry."
            ]
        )

    def test_checkpoint_digests_keep_valid_entries_and_report_damage_count(self, tmp_path, caplog):
        path = tmp_path / "run_state_train.json"
        valid = {"round_01": {"encoder": "a" * 64, "decoder": "b" * 64}}
        path.write_text(
            json.dumps(
                {
                    "tag": "train",
                    "run_start_time": 1.0,
                    "checkpoint_digests": {**valid, "round_02": [], "final": {"encoder": "c" * 64}},
                }
            )
        )

        assert load_run_state(str(path)).checkpoint_digests == valid
        assert [r.message for r in caplog.records if r.levelno == logging.WARNING] == [
            f"Run state at {path} dropped 2 damaged checkpoint digest entries."
        ]

    def test_save_then_load_preserves_all_fields(self, tmp_path):
        path = run_state_path(str(tmp_path), "test_v1")
        state = TrainingRunState(
            tag="test_v1",
            run_start_time=1234.5,
            attempt=3,
            completed_rounds=[1, 2],
            stages_done=[STAGE_VAE_ROUNDS],
            stages_failed=[STAGE_VAE_PLOTS],
        )
        save_run_state(state, path)
        assert load_run_state(path) == state

    def test_save_creates_parent_dirs(self, tmp_path):
        path = str(tmp_path / "nested" / "deeper" / "run_state_test_v1.json")
        save_run_state(TrainingRunState(tag="test_v1", run_start_time=1.0), path)
        assert load_run_state(path) is not None

    def test_missing_file_returns_none(self, tmp_path):
        assert load_run_state(str(tmp_path / "run_state_missing.json")) is None

    def test_corrupt_file_downgrades_to_none(self, tmp_path):
        path = str(tmp_path / "run_state_test_v1.json")
        with open(path, "w") as f:
            f.write("{ this is not json")
        assert load_run_state(path) is None

    def test_missing_required_field_downgrades_to_none(self, tmp_path):
        path = str(tmp_path / "run_state_test_v1.json")
        with open(path, "w") as f:
            json.dump({"tag": "test_v1"}, f)  # no run_start_time
        assert load_run_state(path) is None

    def test_completed_rounds_are_sorted_on_load(self, tmp_path):
        path = str(tmp_path / "run_state_test_v1.json")
        with open(path, "w") as f:
            json.dump({"tag": "test_v1", "run_start_time": 1.0, "completed_rounds": [3, 1, 2]}, f)
        assert load_run_state(path).completed_rounds == [1, 2, 3]


class TestAtomicity:
    def test_failed_write_leaves_previous_manifest_intact(self, tmp_path):
        path = run_state_path(str(tmp_path), "test_v1")
        original = TrainingRunState(tag="test_v1", run_start_time=1.0, completed_rounds=[1])
        save_run_state(original, path)

        updated = TrainingRunState(tag="test_v1", run_start_time=1.0, completed_rounds=[1, 2])
        with (
            mock.patch("aetherscan.run_state.json.dump", side_effect=OSError("disk full")),
            pytest.raises(OSError, match="disk full"),
        ):
            save_run_state(updated, path)

        # The previous manifest survives untouched and no .tmp litter is left behind
        assert load_run_state(path) == original
        assert not os.path.exists(path + ".tmp")

    def test_write_goes_through_tmp_then_replace(self, tmp_path):
        path = run_state_path(str(tmp_path), "test_v1")
        with mock.patch("aetherscan.run_state.os.replace", wraps=os.replace) as mock_replace:
            save_run_state(TrainingRunState(tag="test_v1", run_start_time=1.0), path)
        mock_replace.assert_called_once_with(path + ".tmp", path)


class TestBookkeeping:
    def test_invalidating_final_save_drops_only_final_checkpoint_digest(self):
        pair = {"encoder": "a" * 64, "decoder": "b" * 64}
        state = TrainingRunState(
            tag="test_v1", run_start_time=1.0, checkpoint_digests={"round_01": pair, "final": pair}
        )
        state.invalidate_from(STAGE_RF_PLOTS)
        assert "final" in state.checkpoint_digests
        state.invalidate_from(STAGE_FINAL_SAVE)
        assert state.checkpoint_digests == {"round_01": pair}

    def test_stage_names(self):
        assert TRAINING_STAGES == (
            STAGE_VAE_ROUNDS,
            STAGE_VAE_PLOTS,
            STAGE_RF_TRAIN,
            STAGE_FINAL_SAVE,
            STAGE_RF_PLOTS,
            STAGE_HF_UPLOAD,
        )

    def test_interrupted_upload_is_only_unfinished_when_enabled(self):
        state = TrainingRunState(
            tag="test_v1",
            run_start_time=1.0,
            stages_done=[stage for stage in TRAINING_STAGES if stage != STAGE_HF_UPLOAD],
        )
        assert state.is_unfinished(upload_enabled=True)
        assert not state.is_unfinished(upload_enabled=False)

        state.record_stage_failure(STAGE_HF_UPLOAD)
        assert state.is_unfinished(upload_enabled=True)
        assert state.is_unfinished(upload_enabled=False)

        state.mark_stage_done(STAGE_HF_UPLOAD)
        assert not state.is_unfinished(upload_enabled=True)
        assert not state.is_unfinished(upload_enabled=False)

    def test_mark_stage_done_is_idempotent(self):
        state = TrainingRunState(tag="test_v1", run_start_time=1.0)
        state.mark_stage_done(STAGE_VAE_ROUNDS)
        state.mark_stage_done(STAGE_VAE_ROUNDS)
        assert state.stages_done == [STAGE_VAE_ROUNDS]
        assert state.is_stage_done(STAGE_VAE_ROUNDS)
        assert not state.is_stage_done(STAGE_VAE_PLOTS)

    def test_invalidate_from_clears_successes_in_pipeline_order_and_keeps_failures(self):
        state = TrainingRunState(
            tag="test_v1",
            run_start_time=1.0,
            stages_done=[
                STAGE_HF_UPLOAD,
                STAGE_VAE_PLOTS,
                STAGE_RF_TRAIN,
                STAGE_VAE_ROUNDS,
                STAGE_FINAL_SAVE,
            ],
            stages_failed=[STAGE_RF_PLOTS],
        )
        assert state.invalidate_from(STAGE_RF_TRAIN) == [
            STAGE_RF_TRAIN,
            STAGE_FINAL_SAVE,
            STAGE_HF_UPLOAD,
        ]
        assert state.invalidate_from(STAGE_RF_TRAIN) == []
        assert state.stages_done == [STAGE_VAE_PLOTS, STAGE_VAE_ROUNDS]
        assert state.stages_failed == [STAGE_RF_PLOTS]

    def test_stage_success_clears_recorded_failure(self):
        state = TrainingRunState(tag="test_v1", run_start_time=1.0)
        state.record_stage_failure(STAGE_VAE_PLOTS)
        state.record_stage_failure(STAGE_VAE_PLOTS)
        assert state.stages_failed == [STAGE_VAE_PLOTS]
        state.mark_stage_done(STAGE_VAE_PLOTS)
        assert state.stages_failed == []
        assert state.is_stage_done(STAGE_VAE_PLOTS)

    def test_clear_stage_failure_drops_without_marking_done(self):
        state = TrainingRunState(tag="test_v1", run_start_time=1.0)
        state.record_stage_failure(STAGE_HF_UPLOAD)
        state.clear_stage_failure(STAGE_HF_UPLOAD)
        assert state.stages_failed == []
        assert not state.is_stage_done(STAGE_HF_UPLOAD)
        # Clearing an unrecorded stage is a no-op
        state.clear_stage_failure(STAGE_HF_UPLOAD)
        assert state.stages_failed == []

    def test_mark_round_completed_sorted_and_deduped(self):
        state = TrainingRunState(tag="test_v1", run_start_time=1.0)
        state.mark_round_completed(2)
        state.mark_round_completed(1)
        state.mark_round_completed(2)
        assert state.completed_rounds == [1, 2]

    def test_resume_round(self):
        state = TrainingRunState(tag="test_v1", run_start_time=1.0)
        assert state.resume_round == 1
        state.mark_round_completed(1)
        state.mark_round_completed(2)
        assert state.resume_round == 3


class TestConfigFingerprint:
    """Training configuration fields that do or do not affect its fingerprint."""

    BASE = {
        "paths": {"data_path": "/data", "output_path": "/out", "model_path": "/models"},
        "db": {"write_interval": 5.0},
        "manager": {"n_processes": 32, "chunks_per_worker": 4},
        "logger": {"slack_enabled": True},
        "beta_vae": {"beta": 1.5, "alpha": 10.0, "latent_dim": 8},
        "random_forest": {"n_estimators": 1000, "seed": 11},
        "data": {"num_target_backgrounds": 45000},
        "training": {"num_samples_beta_vae": 499200, "max_retries": 3, "retry_delay": 60},
        "gpu": {"num_replicas": None},
        "inference": {"max_retries": 3, "coarse_channel_log_interval": None},
        "hf": {
            "upload_after_training": False,
            "repo_id": "zachtheyek/aetherscan",
            "revision": None,
        },
        "checkpoint": {"save_tag": "final_v1", "load_tag": None, "start_round": 1},
    }

    def _mutate(self, section, key, value):
        d = copy.deepcopy(self.BASE)
        d[section][key] = value
        return d

    def test_stable_for_identical_config(self):
        assert config_fingerprint(self.BASE) == config_fingerprint(copy.deepcopy(self.BASE))

    @pytest.mark.parametrize(
        "section,key,value",
        [
            ("beta_vae", "beta", 2.0),
            ("beta_vae", "latent_dim", 16),
            ("random_forest", "n_estimators", 500),
            ("data", "num_target_backgrounds", 30000),
            ("training", "num_samples_beta_vae", 8192),
            ("gpu", "num_replicas", 6),
        ],
    )
    def test_result_affecting_change_flips_fingerprint(self, section, key, value):
        assert config_fingerprint(self._mutate(section, key, value)) != config_fingerprint(
            self.BASE
        )

    @pytest.mark.parametrize(
        "section,key,value",
        [
            ("paths", "data_path", "/elsewhere"),
            ("paths", "output_path", "/other_out"),
            ("db", "write_interval", 99.0),
            ("manager", "n_processes", 96),
            ("logger", "slack_enabled", False),
            ("inference", "max_retries", 9),
            # HF upload config never affects the training result — toggling --hf-upload or
            # changing its repo/revision must NOT discard the manifest (regression: #130).
            ("hf", "upload_after_training", True),
            ("hf", "repo_id", "other/repo"),
            ("checkpoint", "load_tag", "round_03"),
            ("checkpoint", "start_round", 4),
            ("training", "max_retries", 10),
            ("training", "retry_delay", 5),
        ],
    )
    def test_excluded_change_keeps_fingerprint(self, section, key, value):
        assert config_fingerprint(self._mutate(section, key, value)) == config_fingerprint(
            self.BASE
        )

    def test_fingerprint_round_trips_through_manifest(self, tmp_path):
        path = run_state_path(str(tmp_path), "final_v1")
        state = TrainingRunState(tag="final_v1", run_start_time=1.0, config_fingerprint="deadbeef")
        save_run_state(state, path)
        assert load_run_state(path).config_fingerprint == "deadbeef"


def _fingerprint_config(generator, mode, has_spec):
    config = {
        "paths": {"output_path": "/out"},
        "beta_vae": {"kernel_size": (3, 3)},
        "data": {
            "normalization": mode,
            "normalization_version": TRANSFORM_VERSIONS[mode],
            "background_dir": "/compiled",
            "width_bin": 16,
        },
        "training": {
            "generator": generator,
            "max_retries": 3,
            "hit_fraction": 0.25,
            "injection_spec": {"snr": {"min": 1, "max": 3}} if has_spec else None,
        },
    }
    if generator == "v2":
        config["training"]["background_identity"] = "compiled-id"
    return config


@pytest.mark.parametrize(
    ("generator", "mode", "without_spec", "with_spec"),
    [
        (
            "legacy",
            "legacy_split",
            "aa4ad9e7d74870fa40778a8232e165f6a92befff3c5fa0d348d1c59df2fee227",
            "aa4ad9e7d74870fa40778a8232e165f6a92befff3c5fa0d348d1c59df2fee227",
        ),
        (
            "legacy",
            "cadence_minmax_log",
            "008ccfd147cf4336606103c3b5815dfcaf6a096aaf1dbf8b2cea874bf48e0795",
            "008ccfd147cf4336606103c3b5815dfcaf6a096aaf1dbf8b2cea874bf48e0795",
        ),
        (
            "legacy",
            "observation_robust_log",
            "ac9bd84db2004e9d068d1fe8679334a29cd523717c49d27c842b562d7d940d8f",
            "ac9bd84db2004e9d068d1fe8679334a29cd523717c49d27c842b562d7d940d8f",
        ),
        (
            "legacy",
            "observation_minmax_log",
            "3128cc82b4a69ed07d0c499f618bf58950d610bb3ad8371a40ea9ef4a349c537",
            "3128cc82b4a69ed07d0c499f618bf58950d610bb3ad8371a40ea9ef4a349c537",
        ),
        (
            "v2",
            "legacy_split",
            "57838ca7f7e37411ca37d3661393e64dffdf2237cc7b51da3185989254d657a3",
            "0e2cac764324fa1f5c3d98f390819ca92bc86aa4b52b14517dc93a995b4d1c4b",
        ),
        (
            "v2",
            "cadence_minmax_log",
            "ee423f8aa065beaab4a18bb53d737c85008d3c2fdbeacb066fb6c101ef0c69d0",
            "5d62045eafba2c4934b7a4f233cdd58c6830dbb1004e3fbb7bc6ed63b189a541",
        ),
        (
            "v2",
            "observation_robust_log",
            "58ffd884a3622ceef1f2ca16fb8e106d0894aeca082188cace805a70bf4acaa8",
            "ab39344a804ddaab2b530d8463b714974a7842096e63dae0a265a4ba6583664f",
        ),
        (
            "v2",
            "observation_minmax_log",
            "06bb86e0ba9a077257aaad0d93b8af9b980a2ea40b0b6eb2558c7136c1bb327d",
            "d003d2c77e9cc58fab7cb143defad0cdfebf9dbcf2361d936f50baefa7a374d3",
        ),
    ],
)
def test_training_fingerprint_matches_base(generator, mode, without_spec, with_spec):
    assert config_fingerprint(_fingerprint_config(generator, mode, False)) == without_spec
    assert config_fingerprint(_fingerprint_config(generator, mode, True)) == with_spec


def test_training_fingerprint_pins_nondefault_root_seed():
    config = get_config()
    config.reproducibility.seed = 531
    assert config_fingerprint(config.to_dict()) == (
        "030a11699b7cc654ecc1ff6e8e9f35e59a141bde7f4fb225a67e14ccaa4ea421"
    )


def test_unseeded_training_config_snapshot_is_stable(monkeypatch):
    config = get_config()
    config.reproducibility.seed = None
    monkeypatch.setattr(seeding, "derive_seed", mock.Mock(side_effect=[101, 102]))
    first = config.to_dict()
    second = config.to_dict()

    snapshot = run_state.training_config_snapshot(first)
    assert snapshot == run_state.training_config_snapshot(second)
    assert snapshot["reproducibility"]["derived_rf_seed"] is None
    assert first["reproducibility"]["derived_rf_seed"] == 101
    assert second["reproducibility"]["derived_rf_seed"] == 102
    assert config_fingerprint(first) == config_fingerprint(second)

    config.rf.seed = 0
    assert (
        run_state.training_config_snapshot(config.to_dict())["reproducibility"]["derived_rf_seed"]
        == 0
    )


def test_training_differences_match_hash_equality():
    configs = []
    for generator, mode, has_spec in product(
        ("legacy", "v2"), NORMALIZATION_CHOICES, (False, True)
    ):
        original = _fingerprint_config(generator, mode, has_spec)
        configs.append(original)
        variant = json.loads(json.dumps(original))
        variant["paths"]["output_path"] = "/elsewhere"
        variant["data"]["background_dir"] = "/relocated"
        variant["data"]["normalization_version"] += 1
        variant["training"]["max_retries"] += 1
        variant["training"]["hit_fraction"] = 0.5
        configs.append(variant)

    for recorded, current in product(configs, repeat=2):
        assert (run_state.config_differences(recorded, current) == []) == (
            config_fingerprint(recorded) == config_fingerprint(current)
        )


def test_training_differences_report_sorted_dotted_keys_and_json_values():
    recorded = _fingerprint_config("v2", "legacy_split", True)
    current = _fingerprint_config("v2", "observation_robust_log", True)
    current["training"]["injection_spec"]["snr"] = {"min": 1.0, "step": 2}
    assert [
        (key, repr(old), repr(new))
        for key, old, new in run_state.config_differences(recorded, current)
    ] == [
        ("data.normalization", "'legacy_split'", "'observation_robust_log'"),
        ("training.injection_spec.snr.max", "3", "(not set)"),
        ("training.injection_spec.snr.min", "1", "1.0"),
        ("training.injection_spec.snr.step", "(not set)", "2"),
    ]


@pytest.mark.parametrize(
    ("section", "key", "old", "new"),
    [
        ("training", "generator", "legacy", "v2"),
        ("data", "normalization", "legacy_split", "observation_robust_log"),
    ],
)
def test_training_differences_omit_equal_values_when_the_view_changes(section, key, old, new):
    recorded = _fingerprint_config("legacy", "legacy_split", True)
    recorded["training"]["epochs_per_round"] = 4
    current = copy.deepcopy(recorded)
    current[section][key] = new

    assert run_state.config_differences(recorded, current) == [(f"{section}.{key}", old, new)]
    assert run_state.config_differences(current, recorded) == [(f"{section}.{key}", new, old)]
    assert config_fingerprint(recorded) != config_fingerprint(current)


def test_training_differences_name_the_changed_shard_by_index():
    recorded = _fingerprint_config("v2", "observation_robust_log", False)
    recorded["training"]["background_identity"] = {
        "shards": [{"a.npy": "a" * 64}, {"b.npy": "b" * 64}, {"c.npy": "c" * 64}]
    }
    current = copy.deepcopy(recorded)
    current["training"]["background_identity"]["shards"][2]["c.npy"] = "d" * 64

    assert run_state.config_differences(recorded, current) == [
        ("training.background_identity.shards[2].c.npy", "c" * 64, "d" * 64)
    ]


def test_training_run_config_round_trip_and_missing_key(tmp_path):
    path = tmp_path / "run_state_train.json"
    path.write_text('{"tag": "train", "run_start_time": 1.0}')
    state = load_run_state(str(path))
    assert state.run_config is None

    state.run_config = {"training": {"generator": "v2", "background_identity": {"shards": []}}}
    save_run_state(state, str(path))
    assert json.loads(path.read_text())["run_config"] == state.run_config
    assert load_run_state(str(path)).run_config == state.run_config


class TestInferenceConfigFingerprint:
    """inference_config_fingerprint(): the inference-side config-drift guard. The denylist must
    keep inert knobs (I/O, scheduling, retry, viz, and the coarse_channel_log_interval progress-log
    cadence) out of the hash, while result-affecting inference params and data-geometry changes
    flip it."""

    BASE = {
        "inference": {
            "classification_threshold": 0.99,
            "stat_threshold": 2048.0,
            "coarse_channel_log_interval": None,
            "max_retries": 3,
            "inference_viz_enabled": True,
        },
        "data": {
            "downsample_factor": 8,
            "width_bin": 4096,
            "num_observations": 6,
            "time_bins": 16,
        },
    }

    def _mutate(self, section, key, value):
        d = copy.deepcopy(self.BASE)
        d[section][key] = value
        return d

    def test_stable_for_identical_config(self):
        assert inference_config_fingerprint(self.BASE) == inference_config_fingerprint(
            copy.deepcopy(self.BASE)
        )

    @pytest.mark.parametrize(
        "section,key,value",
        [
            ("inference", "classification_threshold", 0.5),
            ("inference", "per_replica_batch_size", 128),
            ("inference", "stat_threshold", 1024.0),
            ("data", "downsample_factor", 4),
            ("data", "width_bin", 2048),
            ("data", "num_observations", 4),
            ("data", "time_bins", 32),
        ],
    )
    def test_result_affecting_change_flips_fingerprint(self, section, key, value):
        assert inference_config_fingerprint(self._mutate(section, key, value)) != (
            inference_config_fingerprint(self.BASE)
        )

    @pytest.mark.parametrize(
        "key,value",
        [
            # coarse_channel_log_interval is inert (progress-log cadence only); changing it must
            # NOT invalidate stage-aware resume. Regression guard for the
            # parallel_coarse_chans -> coarse_channel_log_interval rename: the denylist in
            # run_state.py must track the new field name, else this knob leaks into the hash and
            # a reused --save-tag needlessly re-infers every cadence.
            ("coarse_channel_log_interval", 8),
            ("max_retries", 9),
            ("inference_viz_enabled", False),
            # prefetch_depth is scheduling only (#298 N2): per-cadence results are
            # depth-invariant, so changing it must not force a re-inference on resume.
            ("prefetch_depth", 2),
            # #302/#301: retention + viz-scope knobs are result-invariant; they MUST be
            # denylisted or every 'inferred' resume row stales on upgrade.
            ("prune_stamps", False),
            ("inference_viz_scope", "new"),
        ],
    )
    def test_inert_inference_change_keeps_fingerprint(self, key, value):
        d = copy.deepcopy(self.BASE)
        d["inference"][key] = value
        assert inference_config_fingerprint(d) == inference_config_fingerprint(self.BASE)

    def test_new_keys_absent_hashes_like_present(self):
        """The load-bearing #301/#302 upgrade property the PR claims: a to_dict() that
        GAINS prune_stamps + inference_viz_scope must hash identically to a master-shaped
        dict WITHOUT them, for BOTH inference and preprocessing fingerprints — else the
        upgrade stales every 'inferred' resume row and renames every ED cache dir. This
        pins the claim (previously only asserted live)."""
        master_shaped = copy.deepcopy(self.BASE)  # no prune_stamps / inference_viz_scope
        branch_shaped = copy.deepcopy(self.BASE)
        branch_shaped["inference"]["prune_stamps"] = True
        branch_shaped["inference"]["inference_viz_scope"] = "full"
        assert inference_config_fingerprint(branch_shaped) == inference_config_fingerprint(
            master_shaped
        )
        assert preprocessing_config_fingerprint(branch_shaped) == preprocessing_config_fingerprint(
            master_shaped
        )


class TestPreprocessingConfigFingerprint:
    """preprocessing_config_fingerprint (#298 I3): keys the fingerprint-scoped stamp cache
    directory. Scoring/model knobs must NOT flip it (a new encoder/threshold reuses stamps —
    the whole point); ED-affecting keys and unknown new keys MUST flip it (fail-safe
    denylist: an unrecognized key over-invalidates rather than silently reusing stamps)."""

    BASE = {
        "inference": {
            "encoder_path": "/models/a/vae_encoder.keras",
            "rf_path": "/models/a/random_forest.joblib",
            "classification_threshold": 0.99,
            "screening_threshold": 0.5,
            "mc_draws": 32,
            "reference_cloud_size": 10000,
            "stat_threshold": 2048.0,
            "coarse_channel_width": 1048576,
            "bandpass_method": "pfb",
            "pfb_taps_per_channel": 12,
            "stamp_width": 4096,
            "overlap_fraction": 0.5,
            "cadence_group_by_cols": ["Target", "Session"],
            "max_retries": 3,
        },
        "data": {
            "downsample_factor": 8,
            "width_bin": 4096,
            "num_observations": 6,
            "time_bins": 16,
        },
    }

    def _mutate(self, section, key, value):
        d = copy.deepcopy(self.BASE)
        d[section][key] = value
        return d

    @pytest.mark.parametrize(
        "key,value",
        [
            ("encoder_path", "/models/b/vae_encoder.keras"),
            ("rf_path", "/models/b/random_forest.joblib"),
            ("classification_threshold", 0.5),
            ("per_replica_batch_size", 128),
            ("screening_threshold", 0.25),
            ("mc_draws", 64),
            ("reference_cloud_size", 0),
            ("max_retries", 9),
        ],
    )
    def test_scoring_and_inert_keys_keep_fingerprint(self, key, value):
        assert preprocessing_config_fingerprint(
            self._mutate("inference", key, value)
        ) == preprocessing_config_fingerprint(self.BASE)

    @pytest.mark.parametrize(
        "section,key,value",
        [
            ("inference", "stat_threshold", 1024.0),
            ("inference", "coarse_channel_width", 524288),
            ("inference", "bandpass_method", "spline"),
            ("inference", "pfb_taps_per_channel", 4),
            ("inference", "stamp_width", 2048),
            ("inference", "overlap_fraction", 0.25),
            ("inference", "cadence_group_by_cols", ["Target"]),
            ("data", "downsample_factor", 4),
            ("data", "width_bin", 2048),
        ],
    )
    def test_ed_affecting_change_flips_fingerprint(self, section, key, value):
        assert preprocessing_config_fingerprint(
            self._mutate(section, key, value)
        ) != preprocessing_config_fingerprint(self.BASE)

    def test_unknown_new_key_over_invalidates(self):
        # The denylist's fail-safe: a future inference field this module has never heard of
        # must flip the fingerprint (forcing a harmless re-preprocess), never reuse stamps.
        d = copy.deepcopy(self.BASE)
        d["inference"]["some_future_ed_knob"] = 7
        assert preprocessing_config_fingerprint(d) != preprocessing_config_fingerprint(self.BASE)

    def test_differs_from_inference_fingerprint_scope(self):
        # Scoring changes flip the RESUME fingerprint (re-infer) while keeping the
        # PREPROCESSING fingerprint (reuse stamps) — the two guards protect different things.
        changed = self._mutate("inference", "classification_threshold", 0.5)
        assert inference_config_fingerprint(changed) != inference_config_fingerprint(self.BASE)
        assert preprocessing_config_fingerprint(changed) == preprocessing_config_fingerprint(
            self.BASE
        )


def test_unseeded_inference_fingerprint_stays_stable():
    from aetherscan.config import get_config  # noqa: PLC0415

    config = get_config()
    config.reproducibility.seed = None
    first = config.to_dict()
    second = config.to_dict()
    assert (
        first["reproducibility"]["derived_rf_seed"] != second["reproducibility"]["derived_rf_seed"]
    )
    second["rf"]["seed"] = 123
    assert inference_config_fingerprint(first) == inference_config_fingerprint(second)
    second["reproducibility"]["seed"] = 7
    assert inference_config_fingerprint(first) != inference_config_fingerprint(second)
    second["reproducibility"]["seed"] = None
    second["reproducibility"]["tf_deterministic_ops"] = not second["reproducibility"][
        "tf_deterministic_ops"
    ]
    assert inference_config_fingerprint(first) != inference_config_fingerprint(second)


def test_shap_budget_does_not_change_training_fingerprint():
    config = get_config().to_dict()
    original = config_fingerprint(config)
    for minutes in (0.0, 60.0, 90.0):
        config["training"]["shap_time_budget_minutes"] = minutes
        assert config_fingerprint(config) == original


def test_training_differences_accept_manifest_without_shap_budget():
    current = get_config().to_dict()
    recorded = copy.deepcopy(current)
    del recorded["training"]["shap_time_budget_minutes"]
    assert run_state.config_differences(recorded, current) == []
    assert run_state.config_differences(current, recorded) == []


@pytest.mark.parametrize(
    "settings",
    [{}, {"decision_score": "mc_mean", "overlap_search": False, "classification_threshold": 0.8}],
)
def test_proposal_fingerprints_match_master_by_default(settings):
    payload = get_config().to_dict()
    payload["inference"].update(settings)
    legacy = copy.deepcopy(payload)
    assert legacy["inference"].pop("proposal") == "energy_detection"
    for fingerprint in (inference_config_fingerprint, preprocessing_config_fingerprint):
        assert fingerprint(payload) == fingerprint(legacy)
    payload["inference"]["proposal"] = "tile_grid"
    for fingerprint in (inference_config_fingerprint, preprocessing_config_fingerprint):
        assert fingerprint(payload) != fingerprint(legacy)


def test_legacy_proposal_names_energy_detection():
    # The constant says what configurations written before the setting meant. It is not the
    # default: editing it would change the fingerprint of every energy-detection run.
    assert LEGACY_PROPOSAL == "energy_detection"
    assert PROPOSAL_CHOICES == ("energy_detection", "tile_grid")


@pytest.mark.parametrize(
    "settings",
    [
        {},
        {"proposal": "tile_grid"},
        {"proposal": "tile_grid", "overlap_search": False, "classification_threshold": 0.8},
    ],
)
def test_skip_receiver_regions_fingerprints(settings, monkeypatch):
    payload = get_config().to_dict()
    payload["inference"].update(settings)
    legacy = copy.deepcopy(payload)
    assert legacy["inference"].pop("skip_receiver_regions") is False
    fingerprints = (inference_config_fingerprint, preprocessing_config_fingerprint)
    for fingerprint in fingerprints:
        assert fingerprint(payload) == fingerprint(legacy)
    payload["inference"]["skip_receiver_regions"] = True
    for fingerprint in fingerprints:
        assert fingerprint(payload) != fingerprint(legacy)

    # With the setting on, the receiver table is part of both fingerprints: a revised table
    # is a changed run. With the setting off it is not hashed.
    skipping = [fingerprint(payload) for fingerprint in fingerprints]
    plain = [fingerprint(legacy) for fingerprint in fingerprints]
    revised = copy.deepcopy(run_state.RECEIVER_BANDS)
    revised["L"]["notches_mhz"] = ((1200.0, 1341.0),)
    monkeypatch.setattr(run_state, "RECEIVER_BANDS", revised)
    assert [fingerprint(legacy) for fingerprint in fingerprints] == plain
    for fingerprint, before in zip(fingerprints, skipping, strict=True):
        assert fingerprint(payload) != before


def test_proposal_fingerprints_use_legacy_value_after_default_changes(monkeypatch):
    monkeypatch.setattr(InferenceConfig, "proposal", "tile_grid")
    legacy = get_config().to_dict()
    legacy["inference"].pop("proposal")
    config = copy.deepcopy(legacy)
    for fingerprint in (inference_config_fingerprint, preprocessing_config_fingerprint):
        config["inference"]["proposal"] = "energy_detection"
        assert fingerprint(config) == fingerprint(legacy)
        config["inference"]["proposal"] = "tile_grid"
        assert fingerprint(config) != fingerprint(legacy)
