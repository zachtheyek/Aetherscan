"""Unit tests for aetherscan.tag_guards: the fail-early save-tag dedup guard matrix (local
train/inference collisions, resumable-run exemptions, --force-tag override, HF-side check)."""

from __future__ import annotations

import argparse
import errno
import fcntl
import json
import os
from datetime import datetime
from unittest.mock import Mock

import psutil
import pytest

from aetherscan import hf_hub, owned_tmp, tag_guards
from aetherscan.config import get_config
from aetherscan.db import get_machine_name
from aetherscan.display_tag import display_tag
from aetherscan.manager import init_manager
from aetherscan.manager.manager import ShutdownRequested
from aetherscan.run_state import (
    STAGE_FINAL_SAVE,
    STAGE_HF_UPLOAD,
    STAGE_RF_PLOTS,
    STAGE_VAE_PLOTS,
    TRAINING_STAGES,
    TrainingRunState,
    run_state_path,
    save_run_state,
)
from aetherscan.tag_guards import (
    enforce_tag_guards,
    find_inference_tag_collisions,
    find_train_tag_collisions,
)

TAG = "test_v5"


class _FakeDb:
    """Stands in for the Database singleton: query methods return canned row lists."""

    def __init__(self, training_rows=0, inference_rows=0, manifest_rows=0):
        self._training = [{"tag": TAG}] * training_rows
        self._inference = [{"tag": TAG}] * inference_rows
        self._manifest = [{"tag": TAG}] * manifest_rows

    def query_training_stat(self, tag=None, columns=None, **kwargs):
        return list(self._training)

    def query_inference_result(self, tag=None, columns=None, **kwargs):
        return list(self._inference)

    def query_inference_cadences(self, tag=None, columns=None, **kwargs):
        return list(self._manifest)


@pytest.fixture
def fake_db(monkeypatch):
    db = _FakeDb()
    monkeypatch.setattr(tag_guards, "get_db", lambda: db)
    return db


def _args(command, save_tag=TAG, **kwargs):
    return argparse.Namespace(command=command, save_tag=save_tag, **kwargs)


def _touch(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("stub")


def _set_tag(tag=TAG, force=False):
    config = get_config()
    config.checkpoint.save_tag = tag
    config.checkpoint.force_tag = force
    return config


@pytest.fixture
def interrupted_upload_tag():
    tag = "train_20261230_010203"
    config = _set_tag(tag)
    file_tag = display_tag(tag, get_machine_name())
    _touch(os.path.join(config.model_path, f"vae_encoder_{file_tag}.keras"))
    _touch(os.path.join(config.output_path, f"config_{file_tag}.json"))
    state = TrainingRunState(
        tag=tag,
        run_start_time=1.0,
        stages_done=[stage for stage in TRAINING_STAGES if stage != STAGE_HF_UPLOAD],
    )
    save_run_state(state, run_state_path(config.output_path, file_tag))
    return tag


class TestHoldTag:
    def test_second_open_refuses_with_live_holder_and_preserves_record(self, tmp_path):
        tag_guards.hold_tag(str(tmp_path), TAG, command="train", tag=TAG)
        path = tmp_path / "logs" / f"aetherscan_{TAG}.lock"
        record = path.read_bytes()
        [line] = record.splitlines()
        holder = json.loads(line)
        pid = os.getpid()
        scope, start = owned_tmp.process_identity(pid)
        assert holder == {
            "pid": pid,
            "start": start,
            "scope": scope,
            "command": "train",
            "tag": TAG,
            "started_at": holder["started_at"],
        }
        assert datetime.fromisoformat(holder["started_at"]).utcoffset() is not None

        with pytest.raises(tag_guards.TagHeldError) as exc:
            tag_guards.hold_tag(str(tmp_path), TAG, command="train", tag=TAG)

        assert str(exc.value).splitlines() == [
            f"Tag {TAG!r} ({str(path)!r}) is held by PID {pid} "
            f"(train, started {holder['started_at']})"
        ]
        assert path.read_bytes() == record

    @pytest.mark.parametrize(
        ("changes", "details"),
        [
            pytest.param({"started_at": "yesterday"}, " (train)", id="bad-timestamp"),
            pytest.param({"command": "two words"}, None, id="bad-command"),
            pytest.param({"command": "delete"}, None, id="unknown-command"),
            pytest.param({"command": 7, "started_at": None}, "", id="neither"),
        ],
    )
    def test_live_holder_is_named_whatever_the_rest_of_its_record(
        self, tmp_path, monkeypatch, changes, details
    ):
        # The PID is what a reader needs: a malformed command or timestamp is left out of
        # the message, it does not turn a live holder into "another process".
        path = tmp_path / "logs" / f"aetherscan_{TAG}.lock"
        path.parent.mkdir()
        monkeypatch.setattr(owned_tmp, "process_is_live", lambda pid, start: True)
        record = {
            "pid": 12345,
            "start": 42,
            "scope": owned_tmp.owner_scope(),
            "started_at": "2026-01-01T00:00:00+00:00",
            "command": "train",
            "tag": TAG,
        } | changes
        with path.open("w") as holder:
            fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)
            holder.write(f"{json.dumps(record)}\n")
            holder.flush()
            with pytest.raises(tag_guards.TagHeldError) as exc:
                tag_guards.hold_tag(str(tmp_path), TAG, command="train", tag=TAG)

        if details is None:
            details = " (started 2026-01-01T00:00:00+00:00)"
        assert str(exc.value) == f"Tag {TAG!r} ({str(path)!r}) is held by PID 12345{details}"

    @pytest.mark.parametrize("pid", [True, 0, -3, "12345", 1.5])
    def test_record_without_a_usable_pid_is_another_process(self, tmp_path, monkeypatch, pid):
        path = tmp_path / "logs" / f"aetherscan_{TAG}.lock"
        path.parent.mkdir()
        check_live = Mock(return_value=True)
        monkeypatch.setattr(owned_tmp, "process_is_live", check_live)
        record = {"pid": pid, "start": 42, "scope": owned_tmp.owner_scope()}
        with path.open("w") as holder:
            fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)
            holder.write(f"{json.dumps(record)}\n")
            holder.flush()
            with pytest.raises(tag_guards.TagHeldError) as exc:
                tag_guards.hold_tag(str(tmp_path), TAG, command="train", tag=TAG)

        check_live.assert_not_called()
        assert str(exc.value) == f"Tag {TAG!r} ({str(path)!r}) is held by another process"

    @pytest.mark.parametrize("shape", ["cut-inside", "valid-prefix"])
    def test_a_file_longer_than_a_record_is_not_a_record(self, tmp_path, monkeypatch, shape):
        # Whether the limit falls inside the JSON or after a complete, valid record followed
        # by more: a file longer than the limit names nobody.
        path = tmp_path / "logs" / f"aetherscan_{TAG}.lock"
        path.parent.mkdir()
        monkeypatch.setattr(owned_tmp, "process_is_live", lambda pid, start: True)
        record = {"pid": 12345, "start": 42, "scope": owned_tmp.owner_scope()}
        if shape == "cut-inside":
            text = json.dumps(record | {"pad": "x" * 5000})
        else:
            valid = json.dumps(record)
            text = valid + " " * (tag_guards._LOCK_RECORD_LIMIT - len(valid)) + "x"
            assert json.loads(text[: tag_guards._LOCK_RECORD_LIMIT]) == record
        with path.open("w") as holder:
            fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)
            holder.write(text)
            holder.flush()
            with pytest.raises(tag_guards.TagHeldError) as exc:
                tag_guards.hold_tag(str(tmp_path), TAG, command="train", tag=TAG)

        assert str(exc.value).endswith("is held by another process")

    @pytest.mark.parametrize("code", ["EWOULDBLOCK", "EAGAIN"])
    def test_a_plain_oserror_with_a_contention_code_is_a_held_tag(
        self, tmp_path, monkeypatch, code
    ):
        # Not every platform raises BlockingIOError for a lock that is taken. (OSError(errno,
        # ...) would itself become a BlockingIOError, so the code is set on a plain one.)
        error = OSError("lock busy")
        error.errno = getattr(errno, code)
        assert type(error) is OSError
        monkeypatch.setattr(fcntl, "flock", Mock(side_effect=error))

        with pytest.raises(tag_guards.TagHeldError) as exc:
            tag_guards.hold_tag(str(tmp_path), TAG, command="train", tag=TAG)

        assert str(exc.value).endswith("is held by another process")
        assert tag_guards._tag_locks == []

    def test_different_tags_can_be_held_and_closed_tag_records_new_holder(self, tmp_path):
        output = str(tmp_path)
        other = f"{TAG}_other"
        tag_guards.hold_tag(output, TAG, command="inference", tag=TAG)
        tag_guards.hold_tag(output, other, command="train", tag=other)
        path = tmp_path / "logs" / f"aetherscan_{TAG}.lock"
        first = json.loads(path.read_text())
        inode = path.stat().st_ino
        assert first["command"] == "inference"
        assert json.loads((path.parent / f"aetherscan_{other}.lock").read_text())["tag"] == other
        with pytest.raises(tag_guards.TagHeldError):
            tag_guards.hold_tag(output, TAG, command="train", tag=TAG)

        tag_guards._reset()
        assert path.stat().st_ino == inode
        tag_guards.hold_tag(output, TAG, command="train", tag=TAG)

        assert path.stat().st_ino == inode
        assert json.loads(path.read_text())["command"] == "train"

    @pytest.mark.parametrize("identity_failure", ["foreign-process-table", "access-denied"])
    def test_unreadable_identity_still_holds_tag(self, tmp_path, monkeypatch, identity_failure):
        if identity_failure == "foreign-process-table":
            monkeypatch.setattr(owned_tmp, "process_table_is_ours", lambda: False)
        else:
            monkeypatch.setattr(
                owned_tmp, "process_identity", Mock(side_effect=psutil.AccessDenied)
            )

        output = str(tmp_path)
        assert tag_guards.hold_tag(output, TAG, command="train", tag=TAG) is None
        path = tmp_path / "logs" / f"aetherscan_{TAG}.lock"
        assert json.loads(path.read_text())["start"] is None

        with pytest.raises(tag_guards.TagHeldError) as exc:
            tag_guards.hold_tag(output, TAG, command="train", tag=TAG)

        assert str(exc.value).splitlines() == [
            f"Tag {TAG!r} ({str(path)!r}) is held by another process"
        ]

    @pytest.mark.parametrize(
        "corruption",
        [
            pytest.param(None, id="exited-holder"),
            pytest.param("not JSON\n", id="unparsable"),
            pytest.param("[" * 200_000, id="deeply-nested"),
        ],
    )
    def test_contended_lock_reports_orphan_or_generic(self, tmp_path, monkeypatch, corruption):
        path = tmp_path / "logs" / f"aetherscan_{TAG}.lock"
        path.parent.mkdir()
        pid, start = 12345, 42
        check_live = Mock(return_value=False)
        monkeypatch.setattr(owned_tmp, "process_is_live", check_live)
        record = {
            "pid": pid,
            "start": start,
            "scope": owned_tmp.owner_scope(),
            "started_at": "2026-01-01T00:00:00+00:00",
            "command": "train",
            "tag": TAG,
        }
        with path.open("w") as holder:
            fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)
            holder.write(f"{json.dumps(record)}\n" if corruption is None else corruption)
            holder.flush()
            with pytest.raises(tag_guards.TagHeldError) as exc:
                tag_guards.hold_tag(str(tmp_path), TAG, command="train", tag=TAG)

        if corruption is not None:
            check_live.assert_not_called()
            suffix = "is held by another process"
        else:
            check_live.assert_called_once_with(pid, start)
            suffix = (
                f"was last recorded for PID {pid}, which is no longer running; a process of "
                "that run that has not exited yet, or a start that has only just taken the tag, "
                "still holds it. Try again in a moment; if it stays held, stop the run's remaining "
                "processes with utils/kill_pipeline.sh"
            )
        assert str(exc.value).splitlines() == [f"Tag {TAG!r} ({str(path)!r}) {suffix}"]

    @pytest.mark.parametrize("code", ["ENOLCK", "ENOSYS", "EOPNOTSUPP", "ENOTSUP"])
    def test_unsupported_lock_returns_warning_without_overwriting(
        self, tmp_path, monkeypatch, code
    ):
        path = tmp_path / "logs" / f"aetherscan_{TAG}.lock"
        path.parent.mkdir()
        path.write_text("previous holder\n")
        monkeypatch.setattr(fcntl, "flock", Mock(side_effect=OSError(getattr(errno, code), code)))
        descriptors = set(os.listdir("/dev/fd"))

        assert tag_guards.hold_tag(str(tmp_path), TAG, command="train", tag=TAG) == (
            "this file system cannot hold a tag: a second start of the same tag will not be refused"
        )
        assert path.read_text() == "previous holder\n"
        # Nothing is held, so nothing stays open.
        assert set(os.listdir("/dev/fd")) == descriptors
        assert tag_guards._tag_locks == []

    def test_permission_error_propagates(self, tmp_path, monkeypatch):
        error = PermissionError(errno.EACCES, "denied")
        monkeypatch.setattr(fcntl, "flock", Mock(side_effect=error))

        with pytest.raises(PermissionError) as exc:
            tag_guards.hold_tag(str(tmp_path), TAG, command="train", tag=TAG)

        assert exc.value is error


class TestFindTrainTagCollisions:
    def test_clean_slate_has_no_collisions(self, fake_db):
        assert find_train_tag_collisions(TAG) == []

    def test_encoder_artifact_collides(self, fake_db):
        config = get_config()
        _touch(os.path.join(config.model_path, f"vae_encoder_{TAG}.keras"))
        collisions = find_train_tag_collisions(TAG)
        assert len(collisions) == 1
        assert "vae_encoder" in collisions[0]

    def test_config_json_collides(self, fake_db):
        config = get_config()
        _touch(os.path.join(config.output_path, f"config_{TAG}.json"))
        assert any("config_" in c for c in find_train_tag_collisions(TAG))

    def test_db_rows_collide(self, fake_db):
        fake_db._training = [{"tag": TAG}] * 3
        collisions = find_train_tag_collisions(TAG)
        assert any("3 non-superseded training_stats" in c for c in collisions)

    def test_all_three_reported_together(self, fake_db):
        config = get_config()
        _touch(os.path.join(config.model_path, f"vae_encoder_{TAG}.keras"))
        _touch(os.path.join(config.output_path, f"config_{TAG}.json"))
        fake_db._training = [{"tag": TAG}]
        assert len(find_train_tag_collisions(TAG)) == 3


class TestFindInferenceTagCollisions:
    def test_clean_slate_has_no_collisions(self, fake_db):
        assert find_inference_tag_collisions(TAG) == []

    def test_completed_run_config_json_collides(self, fake_db):
        config = get_config()
        _touch(os.path.join(config.output_path, f"config_{TAG}.json"))
        assert any("completed run marker" in c for c in find_inference_tag_collisions(TAG))

    def test_legacy_db_rows_without_manifest_collide(self, fake_db):
        fake_db._inference = [{"tag": TAG}] * 2
        collisions = find_inference_tag_collisions(TAG)
        assert any("inference_results" in c for c in collisions)

    def test_manifest_rows_mark_resumable_run_not_collision(self, fake_db):
        # An in-progress streaming run: manifest rows exist, no completed-run config JSON.
        # Same-tag DB state is exactly what the resume flow consumes — never a collision.
        fake_db._manifest = [{"tag": TAG}]
        fake_db._inference = [{"tag": TAG}] * 10
        assert find_inference_tag_collisions(TAG) == []


class TestEnforceTagGuardsTrain:
    def test_default_datetime_tag_skips_guard(self, fake_db):
        # args.save_tag is None -> skip the completed-run guard.
        config = _set_tag()
        _touch(os.path.join(config.model_path, f"vae_encoder_{TAG}.keras"))
        enforce_tag_guards(_args("train", save_tag=None))  # must not exit

    def test_explicit_tag_with_collision_exits(self, fake_db, caplog):
        tag = "train_20261230_010203"
        config = _set_tag(tag)
        file_tag = display_tag(tag, get_machine_name())
        _touch(os.path.join(config.model_path, f"vae_encoder_{file_tag}.keras"))
        with pytest.raises(SystemExit) as excinfo:
            enforce_tag_guards(_args("train", save_tag=tag))
        assert excinfo.value.code == 1
        assert "drop --load-tag and pick a new --save-tag" in caplog.text
        assert (
            "this tag has no run-state manifest marking an unfinished run on this host, so there "
            "is nothing to resume under it" in caplog.text
        )

    def test_explicit_tag_clean_slate_passes(self, fake_db):
        _set_tag()
        enforce_tag_guards(_args("train"))

    def test_resumable_manifest_exempts_same_tag_retry(self, fake_db):
        config = _set_tag()
        _touch(os.path.join(config.model_path, f"vae_encoder_{TAG}.keras"))
        with open(run_state_path(config.output_path, TAG), "w") as f:
            json.dump({"tag": TAG, "run_start_time": 1.0}, f)
        enforce_tag_guards(_args("train"))  # must not exit

    def test_collision_exempt_during_rf_plots_and_active_after_completion(self, fake_db):
        config = _set_tag()
        _touch(os.path.join(config.model_path, f"vae_encoder_{TAG}.keras"))
        path = run_state_path(config.output_path, TAG)
        manifest = {
            "tag": TAG,
            "run_start_time": 1.0,
            "stages_done": [s for s in TRAINING_STAGES[:-1] if s != STAGE_RF_PLOTS],
        }
        with open(path, "w") as f:
            json.dump(manifest, f)
        enforce_tag_guards(_args("train"))  # interrupted without a recorded failure

        for stages_done in (TRAINING_STAGES[:-1], TRAINING_STAGES):
            with open(path, "w") as f:
                json.dump({**manifest, "stages_done": stages_done}, f)
            with pytest.raises(SystemExit) as excinfo:
                enforce_tag_guards(_args("train"))
            assert excinfo.value.code == 1

    @pytest.mark.parametrize(
        ("save_tag", "upload_enabled"),
        [
            pytest.param(TAG, True, id="explicit-enabled"),
            pytest.param(None, True, id="omitted-enabled"),
            pytest.param(None, False, id="omitted-disabled"),
        ],
    )
    def test_relaunch_after_interrupted_upload_is_let_through(
        self, fake_db, interrupted_upload_tag, monkeypatch, upload_enabled, save_tag
    ):
        config = get_config()
        config.hf.upload_after_training = upload_enabled
        check_hub = Mock(return_value=False)
        monkeypatch.setattr(hf_hub, "hf_tag_exists", check_hub)

        enforce_tag_guards(_args("train", save_tag=save_tag, load_tag=interrupted_upload_tag))

        if upload_enabled:
            check_hub.assert_called_once_with(config.hf.repo_id, interrupted_upload_tag)
        else:
            check_hub.assert_not_called()

    def test_relaunch_after_interrupted_upload_without_the_upload_is_refused(
        self, fake_db, interrupted_upload_tag, monkeypatch, caplog
    ):
        # Without the upload the run is complete: its own files are a collision.
        config = get_config()
        config.hf.upload_after_training = False
        check_hub = Mock(return_value=False)
        monkeypatch.setattr(hf_hub, "hf_tag_exists", check_hub)
        args = _args("train", save_tag=TAG, load_tag=interrupted_upload_tag)

        with pytest.raises(SystemExit) as excinfo:
            enforce_tag_guards(args)
        assert excinfo.value.code == 1
        assert "pending Hub upload (interrupted or never enabled)" in caplog.text
        assert (
            f"Re-run with --load-tag {interrupted_upload_tag} and --hf-upload to finish it."
            in caplog.text
        )
        assert (
            "With upload disabled, the run is complete and the tag collides with its own files."
            in caplog.text
        )

        config.checkpoint.force_tag = True
        enforce_tag_guards(args)
        check_hub.assert_not_called()

    def test_manifest_with_pending_failure_stays_resumable(self, fake_db):
        # final_save done but a non-critical stage still failed -> resumable (the relaunch
        # retries the failed stage), so the collision guard stays exempt.
        config = _set_tag()
        _touch(os.path.join(config.model_path, f"vae_encoder_{TAG}.keras"))
        with open(run_state_path(config.output_path, TAG), "w") as f:
            json.dump(
                {
                    "tag": TAG,
                    "run_start_time": 1.0,
                    "stages_done": [STAGE_FINAL_SAVE],
                    "stages_failed": [STAGE_VAE_PLOTS],
                },
                f,
            )
        enforce_tag_guards(_args("train"))  # must not exit

    def test_force_tag_overrides_collision(self, fake_db):
        config = _set_tag(force=True)
        _touch(os.path.join(config.model_path, f"vae_encoder_{TAG}.keras"))
        enforce_tag_guards(_args("train"))  # must not exit


class TestEnforceTagGuardsHf:
    def test_hf_collision_exits_when_upload_enabled(self, fake_db, monkeypatch):
        config = _set_tag()
        config.hf.upload_after_training = True
        monkeypatch.setattr(hf_hub, "hf_tag_exists", lambda repo_id, tag: True)
        with pytest.raises(SystemExit):
            enforce_tag_guards(_args("train"))

    def test_hf_check_runs_even_for_default_tags(self, fake_db, monkeypatch):
        config = _set_tag()
        config.hf.upload_after_training = True
        monkeypatch.setattr(hf_hub, "hf_tag_exists", lambda repo_id, tag: True)
        with pytest.raises(SystemExit):
            enforce_tag_guards(_args("train", save_tag=None))

    def test_hf_collision_after_interrupted_upload_explains_force_tag(
        self, fake_db, interrupted_upload_tag, monkeypatch, caplog
    ):
        config = get_config()
        config.hf.upload_after_training = True
        monkeypatch.setattr(hf_hub, "hf_tag_exists", lambda repo_id, tag: True)
        args = _args("train", save_tag=None, load_tag=interrupted_upload_tag)

        with pytest.raises(SystemExit) as excinfo:
            enforce_tag_guards(args)
        assert excinfo.value.code == 1
        assert "may be from this run's interrupted upload" in caplog.text
        assert "Re-run this command with --force-tag to move it." in caplog.text

        config.checkpoint.force_tag = True
        enforce_tag_guards(args)

    @pytest.mark.parametrize(
        ("stages_done", "stages_failed"),
        [
            pytest.param(
                [stage for stage in TRAINING_STAGES if stage != STAGE_HF_UPLOAD],
                [STAGE_HF_UPLOAD],
                id="upload-failed",
            ),
            pytest.param(
                [stage for stage in TRAINING_STAGES if stage != STAGE_HF_UPLOAD],
                [STAGE_RF_PLOTS],
                id="another-failure-pending",
            ),
            pytest.param(TRAINING_STAGES, [], id="upload-done"),
            pytest.param(
                [
                    stage
                    for stage in TRAINING_STAGES
                    if stage not in (STAGE_RF_PLOTS, STAGE_HF_UPLOAD)
                ],
                [],
                id="rf-plots-incomplete",
            ),
        ],
    )
    def test_hf_collision_uses_generic_message(
        self, fake_db, interrupted_upload_tag, monkeypatch, caplog, stages_done, stages_failed
    ):
        config = get_config()
        config.hf.upload_after_training = True
        tag = interrupted_upload_tag
        state = TrainingRunState(
            tag=tag, run_start_time=1.0, stages_done=list(stages_done), stages_failed=stages_failed
        )
        save_run_state(
            state, run_state_path(config.output_path, display_tag(tag, get_machine_name()))
        )
        monkeypatch.setattr(hf_hub, "hf_tag_exists", lambda repo_id, tag: True)

        with pytest.raises(SystemExit) as excinfo:
            enforce_tag_guards(_args("train", save_tag=None, load_tag=tag))
        assert excinfo.value.code == 1
        assert (
            "Options: drop --load-tag and pick a new --save-tag, or pass --force-tag to move the "
            "HF tag." in caplog.text
        )
        assert "interrupted upload" not in caplog.text

    def test_hf_clean_tag_passes(self, fake_db, monkeypatch):
        config = _set_tag()
        config.hf.upload_after_training = True
        monkeypatch.setattr(hf_hub, "hf_tag_exists", lambda repo_id, tag: False)
        enforce_tag_guards(_args("train"))

    def test_hf_check_failure_warns_but_does_not_block(self, fake_db, monkeypatch):
        config = _set_tag()
        config.hf.upload_after_training = True

        def boom(repo_id, tag):
            raise ConnectionError("no network")

        monkeypatch.setattr(hf_hub, "hf_tag_exists", boom)
        enforce_tag_guards(_args("train"))  # must not exit

    def test_hf_check_failure_propagates_pending_shutdown(self, fake_db, monkeypatch, caplog):
        config = _set_tag()
        config.hf.upload_after_training = True
        manager = init_manager()
        error = ConnectionError("Hub check failed during shutdown")

        def interrupted_check(repo_id, tag):
            manager._signal_exit_status = 143
            raise error

        monkeypatch.setattr(hf_hub, "hf_tag_exists", interrupted_check)
        with pytest.raises(ShutdownRequested) as excinfo:
            enforce_tag_guards(_args("train"))
        assert excinfo.value.args == (143,)
        assert excinfo.value.__cause__ is error
        assert "Could not check HF repo" not in caplog.text

    def test_hf_collision_with_force_passes(self, fake_db, monkeypatch):
        config = _set_tag(force=True)
        config.hf.upload_after_training = True
        monkeypatch.setattr(hf_hub, "hf_tag_exists", lambda repo_id, tag: True)
        enforce_tag_guards(_args("train"))

    def test_hf_check_skipped_when_upload_disabled(self, fake_db, monkeypatch):
        _set_tag()

        def boom(repo_id, tag):
            raise AssertionError("HF must not be contacted when --hf-upload is off")

        monkeypatch.setattr(hf_hub, "hf_tag_exists", boom)
        enforce_tag_guards(_args("train"))


class TestEnforceTagGuardsInference:
    def test_completed_run_collision_exits(self, fake_db, caplog):
        config = _set_tag()
        _touch(os.path.join(config.output_path, f"config_{TAG}.json"))
        with pytest.raises(SystemExit):
            enforce_tag_guards(_args("inference"))
        # An inference tag is not adopted from a load tag: a new --save-tag is a real option.
        assert "  - pick a new --save-tag" in caplog.text
        assert "drop --load-tag" not in caplog.text

    def test_resumable_manifest_rows_pass(self, fake_db):
        _set_tag()
        fake_db._manifest = [{"tag": TAG}]
        fake_db._inference = [{"tag": TAG}] * 4
        enforce_tag_guards(_args("inference"))

    def test_default_tag_skips_guard(self, fake_db):
        config = _set_tag()
        _touch(os.path.join(config.output_path, f"config_{TAG}.json"))
        enforce_tag_guards(_args("inference", save_tag=None))

    def test_force_tag_overrides(self, fake_db):
        config = _set_tag(force=True)
        _touch(os.path.join(config.output_path, f"config_{TAG}.json"))
        enforce_tag_guards(_args("inference"))
