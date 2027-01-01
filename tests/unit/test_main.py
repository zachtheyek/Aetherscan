"""Unit tests for main.py glue that isn't reachable through the higher-level commands: the
terminal training-status / exit-code contract (_report_final_training_status), non-retryable
streaming-inference failures, the stage-aware inference retry state machine (manifest-driven
skip, per-cadence failure containment, supersede-on-retry) with the GPU pipeline and
preprocessing stubbed out, and the end-of-run benchmark-report Slack hook
(_post_benchmark_report)."""

from __future__ import annotations

import csv
import errno
import fcntl
import hashlib
import io
import json
import logging
import math
import os
import sqlite3
import sys
import threading
import time
import types
from concurrent.futures import Future
from contextlib import nullcontext
from datetime import datetime
from multiprocessing import TimeoutError
from pathlib import Path
from unittest.mock import Mock, call

import h5py
import numpy as np
import psutil
import pytest
from test_tile_reader import install_inline_tile_pool

from aetherscan import (
    cli,
    data_generation_v2,
    inference,
    location_probe,
    main,
    owned_tmp,
    tag_guards,
    tile_grid,
    tile_reader,
)
from aetherscan.backgrounds import TOOL_VERSION
from aetherscan.benchmark import stage_timer
from aetherscan.candidate_figures import (
    candidate_frequency_range_mhz,
    candidate_sidecar_path,
    load_display_cadence,
)
from aetherscan.config import LEGACY_NORMALIZATION, get_config
from aetherscan.data_generation import log_norm
from aetherscan.db import get_db, get_machine_name
from aetherscan.display_tag import display_tag
from aetherscan.inference import (
    InferencePassError,
    InferencePipeline,
    PermanentCadenceInferenceError,
    ReferenceCloudReservoir,
)
from aetherscan.logger import get_logger, shutdown_logger
from aetherscan.main import NonRetryableInferenceError, _run_streaming_csv_inference
from aetherscan.manager import get_manager, init_manager
from aetherscan.preprocessing import (
    CadenceGroup,
    CadenceResult,
    DataPreprocessor,
    LoadedInferenceData,
    PendingCadence,
    _observation_file_stats,
    observation_file_identities,
    refusal_provenance_matches,
    resolve_cadence_geometry,
)
from aetherscan.receiver_bands import region_record
from aetherscan.run_state import (
    STAGE_HF_UPLOAD,
    STAGE_RF_PLOTS,
    STAGE_RF_TRAIN,
    STAGE_VAE_PLOTS,
    TRAINING_STAGES,
    TrainingRunState,
    config_fingerprint,
    inference_config_fingerprint,
    load_run_state,
    run_state_path,
    save_run_state,
    training_config_snapshot,
)
from aetherscan.seeding import cadence_content_key, legacy_file_content_key
from aetherscan.signal_model import InjectionSpec
from aetherscan.train import ResumeRefusedError, TrainingPipeline, _execute_training_stages


@pytest.fixture
def startup_without_pipeline(monkeypatch):
    monkeypatch.setattr(cli, "datetime", types.SimpleNamespace(now=lambda: datetime(2026, 1, 1)))
    for hook in (
        "load_dotenv",
        "init_manager",
        "register_logger",
        "resolve_inference_artifacts",
        "validate_args",
        "init_db",
        "init_monitor",
        "get_manager",
        "launch_dashboard",
        "enforce_tag_guards",
        "train_command",
        "inference_command",
    ):
        monkeypatch.setattr(main, hook, lambda *args, **kwargs: None)


@pytest.mark.parametrize(
    ("command", "adopts", "force"),
    [
        pytest.param("train", False, False, id="fresh-train"),
        pytest.param("train", True, False, id="adopted-train"),
        pytest.param("train", True, True, id="force-adopted-train"),
        pytest.param("inference", False, False, id="fresh-inference"),
    ],
)
def test_startup_refuses_held_tag_before_manifest_and_logger(
    monkeypatch, tmp_path, capsys, startup_without_pipeline, command, adopts, force
):
    prefix = "train" if command == "train" else "inf"
    tag = f"{prefix}_20260101_000000"
    file_tag = display_tag(tag, main.get_machine_name())
    output = tmp_path / "overridden-output"
    lock = output / "logs" / f"aetherscan_{file_tag}.lock"
    lock.parent.mkdir(parents=True)
    argv = ["aetherscan", command, "--output-path", str(output)]
    if adopts:
        argv += ["--load-tag", tag]
    if force:
        argv += ["--force-tag"]
    monkeypatch.setattr(sys, "argv", argv)
    init_logger, load_manifest = Mock(), Mock()
    monkeypatch.setattr(main, "init_logger", init_logger)
    monkeypatch.setattr(main, "load_training_resume_manifest", load_manifest)

    with lock.open("w") as holder:
        fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(SystemExit) as exc:
            main._run_command()

    assert exc.value.code == 1
    assert capsys.readouterr().err.splitlines() == [
        f"Tag {tag!r} ({str(lock)!r}) is held by another process"
    ]
    init_logger.assert_not_called()
    load_manifest.assert_not_called()


def test_startup_names_the_live_holder_of_a_tag(
    monkeypatch, tmp_path, capsys, startup_without_pipeline
):
    # The message a user sees when the run is alive: taken by the real hold_tag (a second
    # open in this process is refused like another process would be), read by the real start.
    tag = "train_20260101_000000"
    file_tag = display_tag(tag, main.get_machine_name())
    output = tmp_path / "overridden-output"
    argv = ["aetherscan", "train", "--output-path", str(output), "--load-tag", tag]
    monkeypatch.setattr(sys, "argv", argv)
    init_logger, load_manifest = Mock(), Mock()
    monkeypatch.setattr(main, "init_logger", init_logger)
    monkeypatch.setattr(main, "load_training_resume_manifest", load_manifest)
    tag_guards.hold_tag(str(output), file_tag, command="train", tag=tag)
    lock = output / "logs" / f"aetherscan_{file_tag}.lock"
    started = json.loads(lock.read_text())["started_at"]

    with pytest.raises(SystemExit) as exc:
        main._run_command()

    assert exc.value.code == 1
    assert capsys.readouterr().err.splitlines() == [
        f"Tag {tag!r} ({str(lock)!r}) is held by PID {os.getpid()} (train, started {started})"
    ]
    init_logger.assert_not_called()
    load_manifest.assert_not_called()


@pytest.mark.parametrize("identity_failure", ["foreign-process-table", "access-denied"])
def test_startup_with_unreadable_lock_identity_reaches_logger(
    monkeypatch, tmp_path, capsys, startup_without_pipeline, identity_failure
):
    if identity_failure == "foreign-process-table":
        monkeypatch.setattr(owned_tmp, "process_table_is_ours", lambda: False)
    else:
        monkeypatch.setattr(owned_tmp, "process_identity", Mock(side_effect=psutil.AccessDenied))
    monkeypatch.setattr(sys, "argv", ["aetherscan", "train", "--output-path", str(tmp_path)])
    init_logger = Mock()
    monkeypatch.setattr(main, "init_logger", init_logger)
    tag = "train_20260101_000000"
    file_tag = display_tag(tag, main.get_machine_name())
    log = tmp_path / "logs" / f"aetherscan_{file_tag}.log"
    lock = log.with_suffix(".lock")

    main._run_command()

    init_logger.assert_called_once_with(log_path=str(log), append=False)
    assert json.loads(lock.read_text())["start"] is None
    assert not capsys.readouterr().err
    with pytest.raises(SystemExit) as exc:
        main._run_command()

    assert exc.value.code == 1
    assert capsys.readouterr().err.splitlines() == [
        f"Tag {tag!r} ({str(lock)!r}) is held by another process"
    ]
    init_logger.assert_called_once()


def test_startup_reports_machine_name_error_on_one_line(
    monkeypatch, capsys, startup_without_pipeline
):
    monkeypatch.setattr(sys, "argv", ["aetherscan", "train"])
    monkeypatch.setattr(main, "get_machine_name", Mock(side_effect=KeyError("uid not found")))
    init_logger = Mock()
    monkeypatch.setattr(main, "init_logger", init_logger)

    with pytest.raises(SystemExit) as exc:
        main._run_command()

    assert exc.value.code == 1
    assert capsys.readouterr().err.splitlines() == [
        "Failed to hold tag 'train_20260101_000000': KeyError: 'uid not found'"
    ]
    init_logger.assert_not_called()


@pytest.mark.parametrize("unsupported", [False, True], ids=["locking", "unsupported"])
def test_startup_locks_before_manifest_and_logger_then_warns_once_if_unsupported(
    monkeypatch, startup_without_pipeline, unsupported
):
    tag = "train_20260101_000000"
    monkeypatch.setattr(sys, "argv", ["aetherscan", "train", "--load-tag", tag])
    calls = Mock()
    flock = fcntl.flock

    def lock(fd, flags):
        calls.lock(flags)
        if unsupported:
            raise OSError(errno.ENOLCK, "locking unavailable")
        flock(fd, flags)

    monkeypatch.setattr(fcntl, "flock", lock)
    manifest = TrainingRunState(tag=tag, run_start_time=1.0)
    monkeypatch.setattr(main, "load_training_resume_manifest", lambda *args: calls.manifest())
    calls.manifest.return_value = manifest
    monkeypatch.setattr(main, "init_logger", lambda **kwargs: calls.logger())
    monkeypatch.setattr(main.logger, "warning", calls.warning)

    main._run_command()

    expected = Mock()
    expected.lock(fcntl.LOCK_EX | fcntl.LOCK_NB)
    expected.manifest()
    expected.logger()
    if unsupported:
        expected.warning(
            "this file system cannot hold a tag: a second start of the same tag will not be refused"
        )
    assert calls.mock_calls == expected.mock_calls


@pytest.mark.parametrize("run_config", [[], {"training": None}, "oops", None])
def test_training_relaunch_treats_malformed_run_config_as_absent(
    monkeypatch, startup_without_pipeline, run_config, caplog
):
    config = get_config()
    tag = "train_20260101_000000"
    path = run_state_path(config.output_path, display_tag(tag, main.get_machine_name()))
    Path(path).write_text(json.dumps({"tag": tag, "run_start_time": 1.0, "run_config": run_config}))
    monkeypatch.setattr(sys, "argv", ["aetherscan", "train", "--load-tag", tag])
    restore = Mock(wraps=main.restore_run_options)
    monkeypatch.setattr(main, "restore_run_options", restore)
    monkeypatch.setattr(main, "init_logger", Mock())
    started = Mock()
    monkeypatch.setattr(main, "train_command", started)

    with caplog.at_level(logging.WARNING, logger="aetherscan.run_state"):
        main._run_command()

    # A null is how an absent record reads; anything else that is not a record is damaged.
    expected = (
        []
        if run_config is None
        else [f"Run state at {path} has a damaged run_config — using the fingerprint only"]
    )
    assert [
        message for name, _, message in caplog.record_tuples if name == "aetherscan.run_state"
    ] == expected
    assert load_run_state(path).run_config is None
    restore.assert_not_called()
    started.assert_called_once_with()


def test_training_relaunch_refuses_unknown_recorded_normalization(
    monkeypatch, startup_without_pipeline
):
    config = get_config()
    tag = "train_20260101_000000"
    recorded = config.to_dict()
    recorded["data"]["normalization"] = "retired_transform"
    path = Path(run_state_path(config.output_path, display_tag(tag, main.get_machine_name())))
    save_run_state(
        TrainingRunState(
            tag=tag,
            run_start_time=1.0,
            config_fingerprint=config_fingerprint(recorded),
            run_config=training_config_snapshot(recorded),
        ),
        str(path),
    )
    before = path.read_bytes()
    monkeypatch.setattr(sys, "argv", ["aetherscan", "train", "--load-tag", tag])
    monkeypatch.setattr(main, "init_logger", Mock())
    pipeline = TrainingPipeline.__new__(TrainingPipeline)
    pipeline.config, pipeline.db = config, Mock()
    monkeypatch.setattr(main, "train_command", pipeline._init_run_state)

    with pytest.raises(ResumeRefusedError) as refused:
        main._run_command()

    assert str(refused.value).splitlines()[1:-1] == [
        "  data.normalization: recorded 'retired_transform', this launch 'legacy_split'"
    ]
    assert config.data.normalization == LEGACY_NORMALIZATION
    assert path.read_bytes() == before


@pytest.mark.parametrize("relocated", [False, True], ids=["omitted-options", "moved-background"])
def test_training_relaunch_restores_manifest_options_before_validation(
    monkeypatch, tmp_path, caplog, startup_without_pipeline, relocated
):
    config = get_config()
    monkeypatch.setattr(cli.shutil, "disk_usage", lambda *_: types.SimpleNamespace(free=10**12))
    tag = "train_20260101_000000"
    compiled = tmp_path / "compiled"
    compiled.mkdir()
    shard, index = compiled / "shard.npy", compiled / "shard.csv"
    np.save(shard, np.ones((3, 6, 16, config.data.width_bin), dtype=np.float32))
    rows = [
        {
            "plate_id": f"plate_{i}",
            "partition_group": f"session_{i}",
            "partition_stratum": "L",
            "source_id": f"source_{i}",
            "session": f"session_{i}",
            "category": "random",
            "band": "L",
            "foff_hz": 2.79,
            "tsamp_s": 15.0,
            "observation_start_mjd": json.dumps([60000 + j * 330 / 86400 for j in range(6)]),
            "noise_std": json.dumps([1.0] * 6),
        }
        for i in range(3)
    ]
    with index.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    checksums = {
        file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in (shard, index)
    }
    identity = {"catalog_sha256": checksums[index.name], "shards": [checksums]}
    (compiled / "manifest.json").write_text(
        json.dumps(
            {
                "tool_version": TOOL_VERSION,
                "complete": True,
                "catalog_sha256": identity["catalog_sha256"],
                "shards": [{"npy": shard.name, "csv": index.name, "sha256": checksums}],
            }
        )
    )
    spec_file = tmp_path / "injection.json"
    spec_file.write_text('{"fwhm_max_hz": 50}')
    parser = cli.setup_argument_parser()
    cli.apply_args_to_config(
        parser.parse_args(
            [
                "train",
                "--generator",
                "v2",
                "--background-dir",
                str(compiled),
                "--normalization",
                "observation_robust_log",
                "--injection-spec",
                str(spec_file),
            ]
        )
    )
    config.checkpoint.save_tag = tag
    spec = json.loads(json.dumps({**InjectionSpec().to_dict(), "fwhm_max_hz": 50}))
    spec_file.unlink()

    def initialize_attempt():
        pipeline = TrainingPipeline.__new__(TrainingPipeline)
        pipeline.config = get_config()
        pipeline.db = Mock()
        pipeline._v2_generation = data_generation_v2.GenerationV2.from_config(pipeline.config)
        pipeline._init_run_state()

    initialize_attempt()
    config.training.generator = "legacy"
    config.training.injection_spec = None
    config.data.background_dir = None
    config.data.normalization = LEGACY_NORMALIZATION
    config.data.normalization_version = 99

    argv = ["aetherscan", "train", "--load-tag", tag]
    if relocated:
        moved = compiled.rename(tmp_path / "moved")
        argv.extend(["--background-dir", str(moved)])
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(main, "init_logger", Mock())
    monkeypatch.setattr(main, "validate_args", cli.validate_args)
    monkeypatch.setattr(main, "train_command", initialize_attempt)

    with caplog.at_level(logging.INFO, logger="aetherscan.main"):
        main._run_command()

    assert config.training.generator == "v2"
    assert config.training.injection_spec == spec
    assert config.data.normalization == "observation_robust_log"
    assert config.data.normalization_version == 1
    assert config.data.background_dir == str(moved if relocated else compiled)
    path = run_state_path(config.output_path, display_tag(tag, main.get_machine_name()))
    state = load_run_state(path)
    assert state.attempt == 2
    assert state.run_config["training"]["background_identity"] == identity
    assert state.run_config["training"]["injection_spec"] == spec
    assert state.run_config["data"]["background_dir"] == str(compiled)
    background_note = "" if relocated else f"background-dir {compiled}, "
    assert [
        record.message
        for record in caplog.records
        if record.message.startswith("Options taken from the run's manifest")
    ] == [
        f"Options taken from the run's manifest: generator v2, {background_note}"
        "normalization observation_robust_log, injection-spec restored"
    ]


@pytest.mark.parametrize("command", ["inference", "train"])
def test_startup_only_restores_options_for_full_tag_train(
    monkeypatch, startup_without_pipeline, command
):
    monkeypatch.setattr(sys, "argv", ["aetherscan", command])
    load_manifest, restore = Mock(), Mock()
    monkeypatch.setattr(main, "load_training_resume_manifest", load_manifest)
    monkeypatch.setattr(main, "restore_run_options", restore, raising=False)
    monkeypatch.setattr(main, "init_logger", Mock())

    main._run_command()

    load_manifest.assert_not_called()
    restore.assert_not_called()


@pytest.mark.parametrize(
    "previous_log", [None, "", "Interrupted mid-line"], ids=["missing", "empty", "partial-line"]
)
def test_training_relaunch_keeps_all_attempts(monkeypatch, startup_without_pipeline, previous_log):
    tag = "train_20260101_000000"
    file_tag = display_tag(tag, main.get_machine_name())
    output = get_config().output_path
    path = Path(output) / "logs" / f"aetherscan_{file_tag}.log"
    save_run_state(TrainingRunState(tag=tag, run_start_time=1.0), run_state_path(output, file_tag))
    if previous_log is not None:
        path.parent.mkdir()
        path.write_text(previous_log)
    monkeypatch.setattr(sys, "argv", ["aetherscan", "train", "--load-tag", tag])

    previous_lines = (previous_log or "").splitlines()
    marker_count = 0
    for attempt in range(3):
        monkeypatch.setattr(
            main, "train_command", lambda attempt=attempt: main.logger.info(f"Attempt {attempt}")
        )
        try:
            main.main()
        finally:
            shutdown_logger()
            tag_guards._reset()  # Each relaunch simulates a new process.

        lines = path.read_text().splitlines()
        assert lines[: len(previous_lines)] == previous_lines
        if previous_lines:
            marker_count += 1
            marker = lines[len(previous_lines)]
            timestamp, _, _, message = marker.split(" | ")
            datetime.strptime(timestamp, "%Y-%m-%d %H:%M:%S,%f")
            assert f"New process continues this run's log (PID {os.getpid()})" in message
        assert sum("New process continues" in line for line in lines) == marker_count
        assert lines[-1].endswith(f"Attempt {attempt}")
        previous_lines = lines


@pytest.mark.parametrize(
    ("command_args", "tag"),
    [
        pytest.param(["inference"], "inf_20260101_000000", id="inference"),
        pytest.param(
            ["train", "--load-dir", "checkpoints", "--load-tag", "round_01"],
            "train_20260101_000000",
            id="round-checkpoint",
        ),
    ],
)
def test_startup_without_an_adopted_tag_truncates(
    monkeypatch, startup_without_pipeline, command_args, tag
):
    file_tag = display_tag(tag, main.get_machine_name())
    path = Path(get_config().output_path) / "logs" / f"aetherscan_{file_tag}.log"
    path.parent.mkdir()
    path.write_text("Earlier file contents\n")
    monkeypatch.setattr(sys, "argv", ["aetherscan", *command_args])

    try:
        main.main()
        assert get_config().checkpoint.save_tag == tag
    finally:
        shutdown_logger()

    contents = path.read_text()
    assert "Logger initialized at" in contents
    assert "Earlier file contents" not in contents
    assert "New process continues" not in contents


def test_lines_appended_by_another_process_survive_the_first_writer(
    monkeypatch, startup_without_pipeline
):
    """A relaunch that adopts a live run's tag appends to its log; the live run must not then
    write over those lines (it did while a fresh log was opened without O_APPEND)."""
    file_tag = display_tag("train_20260101_000000", main.get_machine_name())
    path = Path(get_config().output_path) / "logs" / f"aetherscan_{file_tag}.log"

    def command():
        main.logger.info("First line of the running process")
        deadline = time.monotonic() + 10
        while "First line of the running process" not in path.read_text():
            assert time.monotonic() < deadline, "the listener did not write the first line"
            time.sleep(0.01)
        with open(path, "a") as other_process:
            other_process.write("Line appended by a relaunch\n")
        main.logger.info("Second line of the running process")

    monkeypatch.setattr(main, "train_command", command)
    monkeypatch.setattr(sys, "argv", ["aetherscan", "train"])
    try:
        main.main()
    finally:
        shutdown_logger()

    lines = path.read_text().splitlines()
    # The other process's line is whole and in its place between this process's two.
    assert "Line appended by a relaunch" in lines
    other = lines.index("Line appended by a relaunch")
    assert any("First line of the running process" in line for line in lines[:other])
    assert any("Second line of the running process" in line for line in lines[other + 1 :])


@pytest.mark.parametrize("use_override", [False, True])
def test_startup_log_uses_effective_output_path(
    monkeypatch, tmp_path, startup_without_pipeline, use_override
):
    config = get_config()
    default = Path(config.output_path)
    output = tmp_path / "override" if use_override else default
    argv = ["aetherscan", "train"]
    if use_override:
        argv += ["--output-path", str(output)]
    monkeypatch.setattr(sys, "argv", argv)
    file_tag = display_tag("train_20260101_000000", main.get_machine_name())
    log_path = output / "logs" / f"aetherscan_{file_tag}.log"
    before_overrides = []
    monkeypatch.setattr(
        main,
        "validate_args",
        lambda args: before_overrides.append((config.output_path, get_logger().log_path)),
    )

    try:
        main.main()
    finally:
        shutdown_logger()

    # The log was opened under the effective path while the config still held the default.
    assert before_overrides == [(str(default), str(log_path))]
    assert config.output_path == str(output)
    assert list((output / "logs").glob("*.log")) == [log_path]
    if use_override:
        assert list(default.iterdir()) == []


def test_log_follows_an_output_path_through_a_symlink(
    monkeypatch, tmp_path, startup_without_pipeline
):
    """`link/../out` is `real/out` to the file system and `out` to a lexical normalisation.
    The log belongs where a plain open of the given path puts the run's other outputs."""
    (tmp_path / "real" / "sub").mkdir(parents=True)
    (tmp_path / "link").symlink_to(tmp_path / "real" / "sub")
    given = f"{tmp_path}/link/../out"
    monkeypatch.setattr(sys, "argv", ["aetherscan", "train", "--output-path", given])
    file_tag = display_tag("train_20260101_000000", main.get_machine_name())

    try:
        main.main()
        reported = get_logger().log_path
    finally:
        shutdown_logger()

    physical = tmp_path / "real" / "out" / "logs" / f"aetherscan_{file_tag}.log"
    assert "Logger initialized at" in physical.read_text()
    assert not (tmp_path / "out").exists()
    # The run reports the path it was given, which names that same file.
    assert reported == f"{given}/logs/aetherscan_{file_tag}.log"
    assert os.path.samefile(reported, physical)


def test_an_output_path_that_is_not_a_directory_touches_no_other_log(
    monkeypatch, tmp_path, capsys, startup_without_pipeline
):
    """`file/../out` is an error to the file system and `out` to a lexical normalisation. The
    start must fail on the path as given and leave a same-named log under `out` alone."""
    (tmp_path / "ordinary-file").write_text("not a directory")
    file_tag = display_tag("train_20260101_000000", main.get_machine_name())
    bystander = tmp_path / "out" / "logs" / f"aetherscan_{file_tag}.log"
    bystander.parent.mkdir(parents=True)
    bystander.write_text("Another run's log\n")
    given = f"{tmp_path}/ordinary-file/../out"
    monkeypatch.setattr(sys, "argv", ["aetherscan", "train", "--output-path", given])

    with pytest.raises(SystemExit) as exc:
        main.main()

    assert exc.value.code == 1
    [message] = capsys.readouterr().err.splitlines()
    assert message.startswith("Failed to hold tag 'train_20260101_000000': ")
    assert "NotADirectoryError" in message
    assert bystander.read_text() == "Another run's log\n"


@pytest.mark.parametrize("adopts", [False, True], ids=["fresh", "adopted"])
def test_log_that_is_a_pipe_is_opened_as_before(monkeypatch, startup_without_pipeline, adopts):
    """A log name that is a pipe (or a device) has nothing to empty, no end to continue from and
    cannot be truncated or sought; the run starts and writes to it, as it did before."""
    tag = "train_20260101_000000"
    file_tag = display_tag(tag, main.get_machine_name())
    output = get_config().output_path
    path = Path(output) / "logs" / f"aetherscan_{file_tag}.log"
    path.parent.mkdir()
    os.mkfifo(path)
    argv = ["aetherscan", "train"]
    if adopts:
        save_run_state(
            TrainingRunState(tag=tag, run_start_time=1.0), run_state_path(output, file_tag)
        )
        argv += ["--load-tag", tag]
    monkeypatch.setattr(sys, "argv", argv)
    # A reader that is already there, so that the logger's open does not wait for one, and a
    # writer of the test's own, so that the reader sees the end only when the test says so.
    # The reader drains while the run writes: a full pipe would block the logger's flush.
    chunks: list[bytes] = []
    reader = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    try:
        keepalive = os.open(path, os.O_WRONLY)
        try:
            os.set_blocking(reader, True)

            def drain():
                while chunk := os.read(reader, 1 << 16):
                    chunks.append(chunk)

            drainer = threading.Thread(target=drain, daemon=True)
            drainer.start()
            try:
                main.main()
            finally:
                shutdown_logger()
        finally:
            # The end of the pipe for the reader, once the logger's descriptor is closed too.
            os.close(keepalive)
        drainer.join(timeout=10)
    finally:
        os.close(reader)

    written = b"".join(chunks)
    assert not drainer.is_alive()
    assert b"Logger initialized at" in written
    assert b"New process continues" not in written


def test_logger_failure_after_stderr_was_replaced_reaches_the_original_stream(
    monkeypatch, capsys, startup_without_pipeline
):
    """The logger replaces sys.stderr while it starts; a failure after that must still be told
    to the stream the process started with, not to the replacement."""
    replacement = io.StringIO()

    def failing_init_logger(**kwargs):
        sys.stderr = replacement
        raise RuntimeError("listener did not start")

    monkeypatch.setattr(main, "init_logger", failing_init_logger)
    monkeypatch.setattr(sys, "argv", ["aetherscan", "train"])

    with pytest.raises(SystemExit) as exc:
        main.main()

    assert exc.value.code == 1
    assert replacement.getvalue() == ""
    [message] = capsys.readouterr().err.splitlines()
    assert message.startswith("Failed to initialize logger at ")
    assert message.endswith(": RuntimeError: listener did not start")


def test_startup_log_directory_failure_reports_path_and_exits(
    monkeypatch, tmp_path, capsys, startup_without_pipeline
):
    (tmp_path / "logs").touch()
    monkeypatch.setattr(sys, "argv", ["aetherscan", "train", "--output-path", str(tmp_path)])
    with pytest.raises(SystemExit) as exc:
        main.main()

    assert exc.value.code == 1
    [message] = capsys.readouterr().err.splitlines()
    assert message.startswith("Failed to hold tag 'train_20260101_000000': FileExistsError: ")
    assert str(tmp_path / "logs") in message


@pytest.mark.parametrize(("cli_width", "resolved_width"), [(None, 1033216), (516608, 516608)])
def test_main_config_path_only_cli_width_overrides(
    tmp_path, monkeypatch, cli_width, resolved_width
):
    snapshot = tmp_path / "released.json"
    snapshot.write_text(json.dumps({"inference": {"coarse_channel_width": 1048576}}))
    encoder, forest = tmp_path / "encoder.keras", tmp_path / "forest.joblib"
    encoder.touch()
    forest.touch()
    argv = [
        "aetherscan",
        "inference",
        "--config-path",
        str(snapshot),
        "--encoder-path",
        str(encoder),
        "--rf-path",
        str(forest),
    ]
    catalog = tmp_path / "catalog.csv"
    catalog.touch()
    argv.extend(["--inference-files", str(catalog)])
    if cli_width is not None:
        argv.extend(["--coarse-channel-width", str(cli_width)])
    monkeypatch.setattr(sys, "argv", argv)
    for startup in (
        "load_dotenv",
        "init_logger",
        "init_manager",
        "register_logger",
        "init_db",
        "init_monitor",
        "launch_dashboard",
        "enforce_tag_guards",
    ):
        monkeypatch.setattr(main, startup, lambda *args, **kwargs: None)

    def check_geometry():
        config = get_config()
        assert config.inference.coarse_channel_width == cli_width
        nchans = 64 * 1033216
        header = {"fch1": 2251.46, "foff": -2.835503418452676e-6, "nchans": nchans}
        observations = [(f"obs{i}.h5", header, (16, 1, nchans)) for i in range(6)]
        geometry = resolve_cadence_geometry(
            observations,
            time_bins=config.data.time_bins,
            bandwidth_mhz=config.inference.coarse_channel_bandwidth_mhz,
            width_override=config.inference.coarse_channel_width,
        )
        assert geometry.coarse_channel_width == resolved_width

    monkeypatch.setattr(main, "inference_command", check_geometry)
    main.main()


def _pipeline_with(stages_failed, stages_done=TRAINING_STAGES[:-1]):
    state = TrainingRunState(
        tag="t",
        run_start_time=1.0,
        stages_done=list(stages_done),
        stages_failed=list(stages_failed),
    )
    return types.SimpleNamespace(run_state=state)


class TestReportFinalTrainingStatus:
    def test_success_when_no_failed_stages(self):
        # No permanently-failed stage -> returns normally, no SystemExit.
        main._report_final_training_status(_pipeline_with([]))

    def test_exits_nonzero_when_rf_plots_are_unfinished_without_failure(self, caplog):
        pipeline = _pipeline_with([], [s for s in TRAINING_STAGES[:-1] if s != STAGE_RF_PLOTS])
        with pytest.raises(SystemExit) as exc:
            main._report_final_training_status(pipeline)
        assert exc.value.code == 1
        assert "required stages are incomplete" in caplog.text

    def test_exits_nonzero_when_enabled_upload_is_unfinished_without_failure(self, caplog):
        get_config().hf.upload_after_training = True
        pipeline = _pipeline_with([])
        pipeline.run_state.tag = "train_20261230_010203"
        with pytest.raises(SystemExit) as exc:
            main._report_final_training_status(pipeline)
        assert exc.value.code == 1
        assert "required stages are incomplete" in caplog.text
        assert (
            "Re-run the same command with --load-tag train_20261230_010203 to resume."
            in caplog.text
        )

    def test_success_when_enabled_upload_is_done(self):
        get_config().hf.upload_after_training = True
        main._report_final_training_status(_pipeline_with([], TRAINING_STAGES))

    def test_exits_nonzero_and_names_failed_upload(self, caplog):
        get_config().hf.upload_after_training = True
        with pytest.raises(SystemExit) as exc:
            main._report_final_training_status(_pipeline_with([STAGE_HF_UPLOAD]))
        assert exc.value.code == 1
        assert STAGE_HF_UPLOAD in caplog.text

    def test_success_when_stage_machine_clears_stale_disabled_upload_failure(self):
        pipeline = _pipeline_with([STAGE_HF_UPLOAD])
        pipeline.config = get_config()
        pipeline.config.hf.upload_after_training = False
        pipeline.try_load_rf_for_resume = lambda: True
        pipeline._clear_stage_failure = pipeline.run_state.clear_stage_failure

        _execute_training_stages(pipeline)

        assert pipeline.run_state.stages_failed == []
        assert not pipeline.run_state.is_stage_done(STAGE_HF_UPLOAD)
        main._report_final_training_status(pipeline)

    @pytest.mark.parametrize(
        "failed", [[STAGE_VAE_PLOTS], [STAGE_RF_PLOTS], [STAGE_VAE_PLOTS, STAGE_RF_PLOTS]]
    )
    def test_exits_nonzero_on_failed_plot_stage(self, failed):
        with pytest.raises(SystemExit) as exc:
            main._report_final_training_status(_pipeline_with(failed))
        assert exc.value.code == 1

    def test_exits_nonzero_when_pipeline_is_none(self):
        # Degenerate no-pipeline path must never report a false success.
        with pytest.raises(SystemExit) as exc:
            main._report_final_training_status(None)
        assert exc.value.code == 1

    def test_rf_skip_annotates_success_instead_of_unqualified(self, caplog):
        # A run whose RF stage was skipped (pre-loaded already-trained RF, issue #142) still
        # exits 0, but the terminal message must be the skip warning, not plain success.
        pipeline = _pipeline_with([])
        pipeline.rf_training_skipped_from_tag = "test_v27"
        with caplog.at_level(logging.INFO, logger="aetherscan.main"):
            main._report_final_training_status(pipeline)  # no SystemExit
        assert any("SKIPPED" in r.message and "test_v27" in r.message for r in caplog.records)
        assert not any("completed successfully" in r.message for r in caplog.records)

    @pytest.mark.parametrize(
        ("mutator", "value", "initial_failed", "expected"),
        [
            ("_mark_round_completed", 1, [], ([1], [], [])),
            ("_mark_stage_done", STAGE_RF_TRAIN, [STAGE_RF_TRAIN], ([], [STAGE_RF_TRAIN], [])),
            ("_record_stage_failure", STAGE_VAE_PLOTS, [], ([], [], [STAGE_VAE_PLOTS])),
            ("_clear_stage_failure", STAGE_RF_PLOTS, [STAGE_RF_PLOTS], ([], [], [])),
        ],
    )
    def test_manifest_mutators_persist_before_checking_writer(
        self, tmp_path, mutator, value, initial_failed, expected
    ):
        from aetherscan.train import TrainingPipeline  # noqa: PLC0415

        path = str(tmp_path / "run_state.json")

        def failed_db():
            persisted = load_run_state(path)
            assert persisted is not None
            assert (
                persisted.completed_rounds,
                persisted.stages_done,
                persisted.stages_failed,
            ) == expected
            raise main.DatabaseWriteError("write retry limit exceeded")

        pipeline = TrainingPipeline.__new__(TrainingPipeline)
        pipeline.run_state = _pipeline_with(initial_failed, stages_done=()).run_state
        pipeline._run_state_path = path
        pipeline.db = types.SimpleNamespace(raise_if_failed=failed_db)
        with pytest.raises(main.DatabaseWriteError, match="write retry limit exceeded"):
            getattr(pipeline, mutator)(value)

    def test_inline_row_rejection_does_not_end_training(self, monkeypatch, caplog):
        from aetherscan.db.db import Database  # noqa: PLC0415

        database = Database()
        config = get_config()
        config.training.max_retries = 1

        def train(*args, **kwargs):
            database.write_injection_stats_bulk(
                [{"stat_name": [], "value": 4.0}, {"stat_name": "valid", "value": 5.0}],
                tag="inline",
            )
            return _pipeline_with([])

        monkeypatch.setattr(main, "setup_gpu_strategy", object)
        monkeypatch.setattr(main, "stage_timer", lambda *args: nullcontext())
        monkeypatch.setattr(
            main,
            "DataPreprocessor",
            lambda: types.SimpleNamespace(load_train_data=lambda: np.empty(0)),
        )
        monkeypatch.setattr(main, "run_training_pipeline", train)
        monkeypatch.setattr(main, "_post_benchmark_report", lambda tag: None)
        main.train_command()

        assert "Rejected 1 of the buffered rows for injection_stats" in caplog.text
        assert [row["stat_name"] for row in database.query_injection_stat(tag="inline")] == [
            "valid"
        ]
        assert database.flush()
        assert database.pending_row_loss_counts() == (1, 0)
        assert not database.flush(strict=True)
        assert database.flush(strict=True)


@pytest.fixture
def initialized_runtime():
    """DataPreprocessor needs live db + manager singletons; conftest tears them down.
    Returns the Database so tests can flush/query the run manifest."""
    from aetherscan.db import init_db  # noqa: PLC0415

    init_manager()
    return init_db()


@pytest.fixture
def receiver_report_run(initialized_runtime, monkeypatch, caplog):
    config = get_config()
    config.checkpoint.save_tag = "receiver_report"
    config.data.inference_files = ["catalog.csv"]
    config.inference.cadence_group_by_cols = ["Target", " BAND "]
    config.inference.skip_receiver_regions = True
    config.inference.max_retries = 2
    config.inference.retry_delay = 0
    monkeypatch.setattr(main, "setup_gpu_strategy", object)
    monkeypatch.setattr(main, "DataPreprocessor", object)
    monkeypatch.setattr(main, "_post_benchmark_report", Mock())
    monkeypatch.setattr(main, "_post_perband_report", Mock())
    caplog.set_level(logging.INFO, logger=main.__name__)
    totals = {"n_cadences": 2, "n_cadence_snippets": 12, "n_processed": 12, "n_candidates": 1}
    run_pass = Mock(return_value=totals)
    monkeypatch.setattr(main, "_run_streaming_csv_inference", run_pass)
    return config, initialized_runtime, run_pass, totals


@pytest.mark.parametrize(
    "mode",
    [
        "enabled",
        "disabled",
        "retry",
        "unsuccessful",
        "nothing_scored",
        "database_failure",
        "no_plan",
        "flush_fails",
    ],
)
def test_receiver_skip_report(receiver_report_run, monkeypatch, caplog, mode):
    config, db, run_pass, totals = receiver_report_run
    config.inference.skip_receiver_regions = mode != "disabled"
    tag = config.checkpoint.save_tag
    fingerprint = inference_config_fingerprint(config.to_dict())

    def unit(path, label, skip_reason=None):
        group = types.SimpleNamespace(key=("target", label))
        return types.SimpleNamespace(group=group, npy_path=path, skip_reason=skip_reason)

    units = [
        unit("l1", " l "),
        unit("l2", "L"),
        unit("l3", "L"),
        unit("l4", "L"),
        unit("l5", "L", "no_searchable_channels"),
        unit("l6", "L"),
        unit("s1", "S", "no_searchable_tiles"),
        unit("s2", "s", "no_searchable_channels"),
        unit("k1", "K", "no_searchable_tiles"),
        unit("x1", "X", "no_hits"),  # refused for another reason
        unit("x2", "X", "no_searchable_tiles"),
        unit("c1", "C"),
        unit("c2", "C"),
        unit("c3", "C"),
    ]

    def write(path, status, summary=None, *, row_tag=tag, row_fingerprint=fingerprint):
        db.write_inference_cadence(
            npy_path=path,
            tag=row_tag,
            status=status,
            cadence_key=("unused", path),
            confidence_summary=summary,
            config_fingerprint=row_fingerprint,
        )

    def tiles(band, total, skipped):
        return {"receiver_band": band, "n_grid_tiles": total, "n_skipped_tiles": skipped}

    write("l1", "inferred", tiles("L", 8, 1))
    write("l1", "inferred", tiles("L", 8, 2))  # the later score of a path stands
    write(
        "l2",
        "inferred",
        {"receiver_band": "L", "n_coarse_channels": 10, "n_skipped_coarse_channels": 5},
    )
    write("l2", "failed", tiles("L", 8, 7))  # only scores are read
    write("l3", "inferred", tiles("L", 10, 9))
    write("l3", "failed", row_fingerprint=None)  # scoring it again failed: the score stands
    write("l4", "preprocessed", row_fingerprint=None)
    write("l4", "inferred", tiles("L", 8, 4), row_tag="another_tag")
    write("l6", "inferred", tiles("L", 8, 6))
    assert db.mark_superseded("inference_cadences", tag, npy_path="l6")
    write("c1", "inferred", tiles("C", 8, 2), row_fingerprint="old")  # another configuration
    write("c2", "inferred", tiles("S", 8, 2))  # another label
    # A refusal row left by an earlier attempt: this attempt's unit was not refused.
    write("c3", "skipped_no_searchable_tiles")
    write("unplanned", "inferred", tiles("L", 8, 7))

    calls = []
    real_flush, real_query = db.flush, db.query_inference_cadences

    def flush(*args, **kwargs):
        calls.append("flush")
        return False if mode == "flush_fails" else real_flush(*args, **kwargs)

    def query(*args, **kwargs):
        calls.append(("query", kwargs["tag"]))
        # The query promises no order: the later score of a path must win by its id.
        return real_query(*args, **kwargs)[::-1]

    monkeypatch.setattr(db, "flush", flush)
    monkeypatch.setattr(db, "query_inference_cadences", query)

    def pass_with_plan(*args, receiver_plan, **kwargs):
        # The pass empties the plan when it starts and fills it after its resume checks.
        receiver_plan.clear()
        if mode == "no_plan":
            raise NonRetryableInferenceError("No cadence work units")
        if mode == "retry" and run_pass.call_count == 1:
            receiver_plan.append(unit("old", "OLD", "no_searchable_tiles"))
            raise RuntimeError("retry this pass")
        receiver_plan.extend(units)
        if mode == "unsuccessful":
            raise RuntimeError("both passes failed")
        if mode == "nothing_scored":
            raise NonRetryableInferenceError("No cadence results produced by preprocessing")
        if mode == "database_failure":
            raise main.DatabaseWriteError("write failed")
        return totals

    run_pass.side_effect = pass_with_plan
    if mode in {"unsuccessful", "nothing_scored", "database_failure", "no_plan"}:
        with pytest.raises(SystemExit) as caught:
            main.inference_command()
        assert caught.value.code == 1
    else:
        main.inference_command()
        assert "Inference completed successfully!" in caplog.messages
    assert run_pass.call_count == (2 if mode in {"retry", "unsuccessful"} else 1)
    report = [
        (record.levelno, record.getMessage())
        for record in caplog.records
        if record.getMessage().startswith("Receiver regions")
    ]
    if mode in {"disabled", "database_failure", "no_plan"}:
        assert calls == []
        assert report == []
    elif mode == "flush_fails":
        # Rows still queued would be missed: no flush, no report.
        assert calls == ["flush"]
        assert report == [
            (
                logging.WARNING,
                "Receiver regions summary could not be made "
                "(the inference manifest could not be flushed)",
            )
        ]
    else:
        # Also after a failed command: the report is what explains a run that scored nothing.
        assert calls == ["flush", ("query", tag)]
        assert report == [
            (
                logging.INFO,
                "Receiver regions, band 'C': 3 cadence(s), 0 left out entirely, no cadence scored",
            ),
            (
                logging.INFO,
                "Receiver regions, band 'K': 1 cadence(s), 1 left out entirely, no cadence scored",
            ),
            (
                logging.WARNING,
                "Receiver regions, band 'K': all 1 cadence(s) have no searchable frequency "
                "under this label. Check the catalogue's band column.",
            ),
            (
                logging.INFO,
                "Receiver regions, band 'L': 6 cadence(s), 1 left out entirely, "
                "skipped share of the 3 scored: min 0.250 / median 0.500 / max 0.900",
            ),
            (
                logging.INFO,
                "Receiver regions, band 'S': 2 cadence(s), 2 left out entirely, no cadence scored",
            ),
            (
                logging.WARNING,
                "Receiver regions, band 'S': all 2 cadence(s) have no searchable frequency "
                "under this label. Check the catalogue's band column.",
            ),
            (
                logging.INFO,
                "Receiver regions, band 'X': 2 cadence(s), 1 left out entirely, no cadence scored",
            ),
        ]


@pytest.mark.parametrize("shutdown", [False, True], ids=["best_effort", "shutdown"])
def test_receiver_skip_report_error(receiver_report_run, monkeypatch, caplog, shutdown):
    _, _, run_pass, totals = receiver_report_run
    error = RuntimeError("report broke")

    def pass_with_plan(*args, receiver_plan, **kwargs):
        group = types.SimpleNamespace(key=("target", "L"))
        receiver_plan.append(types.SimpleNamespace(group=group, npy_path="p", skip_reason=None))
        return totals

    run_pass.side_effect = pass_with_plan

    def fail_report(facts):
        if shutdown:
            manager = get_manager()
            monkeypatch.setattr(manager, "_signal_exit_status", 143)
        raise error

    monkeypatch.setattr(main, "summarize_receiver_skips", fail_report)
    warning = "Receiver regions summary could not be made (report broke)"

    if shutdown:
        with pytest.raises(main.ShutdownRequested) as caught:
            main.inference_command()
        assert caught.value.args == (143,)
        assert caught.value.__cause__ is error
        assert warning not in caplog.messages
    else:
        assert main.inference_command() is None
        assert "Inference completed successfully!" in caplog.messages
        assert "    Candidates found: 1" in caplog.messages
        assert [
            record.getMessage() for record in caplog.records if record.levelno == logging.WARNING
        ] == [warning]
    run_pass.assert_called_once()


@pytest.mark.parametrize("mode", ["filtered", "unfiltered", "short_sidecar", "long_sidecar"])
def test_candidates_keep_stamp_rows_after_validity_filter(tmp_path, initialized_runtime, mode):
    config = get_config()
    config.data.width_bin = 64
    config.data.downsample_factor = 8
    config.checkpoint.save_tag = "stamp_indices"
    db = initialized_runtime
    unit = _StubPreprocessor(tmp_path, [("TGT", "1")]).units[0]
    stamps = np.random.default_rng(461).uniform(1, 10, size=(3, 6, 16, 8)).astype(np.float32)
    if mode != "unfiltered":
        stamps[1, 0, 0, 0] = np.nan
    np.save(unit.npy_path, stamps)
    metadata_path = DataPreprocessor.cadence_metadata_path(unit.npy_path)
    metadata = {
        "header": {"fch1": 1500.0, "foff": -0.5},
        "stamp_starts": [100, 200, 300],
        "stamp_width": 64,
        "stamp_frequencies_mhz": [1434.0, 1384.0, 1334.0],
    }
    if mode == "short_sidecar":
        # A sidecar that happens to match the compacted length is still malformed.
        metadata["stamp_frequencies_mhz"].pop()
    elif mode == "long_sidecar":
        metadata["stamp_frequencies_mhz"].append(1284.0)
    with open(metadata_path, "w") as f:
        json.dump(metadata, f)
    cadence = CadenceResult(
        npy_path=unit.npy_path,
        h5_paths=unit.group.h5_paths,
        key=unit.group.key,
        n_hits=len(stamps),
        metadata_path=metadata_path,
    )
    kept_rows = [0, 1, 2] if mode == "unfiltered" else [0, 2]
    expected = np.stack([log_norm(stamps[idx]) for idx in kept_rows])

    def encode(data, **_):
        assert mode in {"filtered", "unfiltered"}, "Malformed metadata must fail before encoding"
        np.testing.assert_allclose(data, expected)
        latents = np.zeros((data.shape[0] * 6, 1), dtype=np.float32)
        return latents, latents

    pipeline = InferencePipeline.__new__(InferencePipeline)
    pipeline.config, pipeline.db = config, db
    pipeline.latent_dim, pipeline.num_observations = 1, 6
    pipeline.encoder = object()
    pipeline._distributed_encode = encode
    pipeline.rf_model = types.SimpleNamespace(
        model=types.SimpleNamespace(
            predict_proba=lambda features: np.tile([0.005, 0.995], (len(features), 1))
        )
    )
    config.beta_vae.latent_dim = 1
    config.inference.mc_draws = 2
    pipeline.calibrator = None
    pipeline._reference_reservoir = ReferenceCloudReservoir(capacity=0)

    loaded = DataPreprocessor().load_inference_data(unit.npy_path, parallel=False)
    np.testing.assert_array_equal(loaded.snippet_indices, kept_rows)
    if mode in {"short_sidecar", "long_sidecar"}:
        frequency_count = len(metadata["stamp_frequencies_mhz"])
        with pytest.raises(
            PermanentCadenceInferenceError,
            match=rf"stamp_frequencies_mhz has {frequency_count} entries.*has 3 rows",
        ):
            main._infer_cadence(pipeline, unit, cadence, "test", loaded)
        assert db.flush(timeout=10)
        assert db.query_inference_result(tag="stamp_indices") == []
        return

    results = main._infer_cadence(pipeline, unit, cadence, "test", loaded)
    assert db.flush(timeout=10)
    [manifest] = db.query_inference_cadences(tag="stamp_indices", status="inferred")
    assert json.loads(manifest["confidence_summary"])["n_load_rejected"] == 3 - len(kept_rows)
    rows = sorted(
        db.query_inference_result(tag="stamp_indices"), key=lambda row: row["snippet_index"]
    )
    assert [(row["snippet_index"], row["frequency_mhz"]) for row in rows] == [
        (idx, metadata["stamp_frequencies_mhz"][idx]) for idx in kept_rows
    ]
    assert candidate_frequency_range_mhz(rows[-1]) == (1350.0, 1318.5)
    for row, pixels in zip(rows, expected, strict=True):
        np.testing.assert_allclose(
            load_display_cadence(unit.npy_path, row["snippet_index"], LEGACY_NORMALIZATION),
            pixels,
        )

    main._prune_cadence_stamps(cadence, results, collector=None)
    assert not Path(unit.npy_path).exists()
    with np.load(candidate_sidecar_path(unit.npy_path)) as sidecar:
        np.testing.assert_array_equal(sidecar["snippet_indices"], kept_rows)
        np.testing.assert_array_equal(sidecar["stamps"], stamps[kept_rows])
    for row, pixels in zip(rows, expected, strict=True):
        np.testing.assert_allclose(
            load_display_cadence(unit.npy_path, row["snippet_index"], LEGACY_NORMALIZATION),
            pixels,
        )


class TestStreamingInferenceNonRetryable:
    def test_empty_catalog_raises_non_retryable(self, initialized_runtime):
        # No inference_files configured -> plan_cadences yields no units. This is a
        # permanent (config) failure: the retry loop in inference_command re-raises
        # NonRetryableInferenceError immediately instead of burning retry attempts.
        # The raise happens before any model loading, so no strategy is needed.
        preprocessor = DataPreprocessor()
        with pytest.raises(NonRetryableInferenceError, match="No cadence work units"):
            _run_streaming_csv_inference(preprocessor, strategy=None)

    def test_non_retryable_error_is_an_exception_subclass(self):
        # Sanity: it must be catchable as a plain Exception (cleanup paths) while being
        # distinguishable from transient failures by the retry loop.
        assert issubclass(NonRetryableInferenceError, RuntimeError)

    @pytest.mark.parametrize("legacy", [False, True])
    @pytest.mark.parametrize(
        "error_type", [main.DatabaseWriteError, main.DatabaseCommitOutcomeUnknownError]
    )
    def test_scoring_database_failure_ends_run_without_input_failure(
        self, stubbed_streaming, monkeypatch, caplog, legacy, error_type
    ):
        db, make_preprocessor = stubbed_streaming
        preprocessor = make_preprocessor(keys=[("A", "1")])
        unit = preprocessor.units[0]
        config = get_config()
        config.inference.max_retries = 2
        config.inference.retry_delay = 0
        if legacy:
            preprocessor.process_pending_cadence(unit)
            config.data.test_files = [unit.npy_path]
            monkeypatch.setattr(
                DataPreprocessor,
                "load_inference_data",
                lambda self, filepath: preprocessor.load_inference_data(filepath),
            )
        else:
            config.data.inference_files = ["test.csv"]
            monkeypatch.setattr(main, "DataPreprocessor", lambda: preprocessor)
        attempts = []

        def fail_scoring(self, data, npy_path, **kwargs):
            attempts.append(npy_path)
            raise error_type("database failed while scoring")

        monkeypatch.setattr(_StubPipeline, "run_inference", fail_scoring)
        monkeypatch.setattr(main, "setup_gpu_strategy", object)
        with pytest.raises(SystemExit) as exc:
            main.inference_command()

        assert exc.value.code == 1
        assert attempts == [unit.npy_path]
        assert "Inference failed permanently: database failed while scoring" in caplog.text
        assert "continuing with remaining cadences" not in caplog.text
        assert "scoring failure" not in caplog.text
        assert db.flush(timeout=5)
        assert db.query_inference_cadences(npy_path=unit.npy_path, status="failed") == []

    def test_escaped_permanent_error_ends_without_retry(
        self, stubbed_streaming, monkeypatch, caplog
    ):
        _, make_preprocessor = stubbed_streaming
        config = get_config()
        config.data.inference_files = ["catalog.csv"]
        config.inference.max_retries = 3
        config.inference.retry_delay = 0
        calls = []

        def fail_pass(*args, **kwargs):
            calls.append("attempt")
            raise PermanentCadenceInferenceError("invalid stamp metadata")

        monkeypatch.setattr(main, "DataPreprocessor", make_preprocessor)
        monkeypatch.setattr(main, "setup_gpu_strategy", object)
        monkeypatch.setattr(main, "_run_streaming_csv_inference", fail_pass)
        monkeypatch.setattr(main, "_post_benchmark_report", lambda tag: calls.append("benchmark"))
        monkeypatch.setattr(main, "_post_perband_report", lambda tag: calls.append("per-band"))

        with pytest.raises(SystemExit) as exc:
            main.inference_command()

        assert exc.value.code == 1
        assert calls == ["attempt", "benchmark", "per-band"]
        assert (
            "PermanentCadenceInferenceError: invalid stamp metadata"
            in caplog.records[-1].getMessage()
        )

    @pytest.mark.parametrize("permanent_reason", ["mismatch", "all_rejected", "bad_width"])
    def test_permanent_cadence_failure_does_not_stop_or_retry_the_catalog(
        self, stubbed_streaming, monkeypatch, caplog, permanent_reason
    ):
        db, make_preprocessor = stubbed_streaming
        keys = [("A", "1"), ("B", "2"), ("C", "3")]
        if permanent_reason != "all_rejected":
            keys.append(("D", "4"))  # Force a retry of just the transient failure.
        preprocessor = make_preprocessor(keys=keys)
        first, bad, last, *transient = preprocessor.units
        process = preprocessor.process_pending_cadence

        def process_with_bad_stamps(unit):
            cadence = process(unit)
            if unit == bad:
                if permanent_reason == "mismatch":
                    _write_long_frequency_sidecar(cadence.metadata_path)
                elif permanent_reason == "bad_width":
                    np.save(unit.npy_path, np.ones((4, 6, 16, 7), dtype=np.float32))
                else:
                    np.save(unit.npy_path, np.zeros((4, 6, 16, 8), dtype=np.float32))
            return cadence

        def fail_if_encoded(data, **_):
            pytest.fail("Mismatched metadata reached the encoder")

        config = get_config()
        config.data.inference_files = ["catalog.csv"]
        config.data.width_bin = 64
        config.data.downsample_factor = 8
        config.inference.max_retries = 2
        config.inference.retry_delay = 0
        config.inference.inference_viz_enabled = True
        guard = InferencePipeline.__new__(InferencePipeline)
        guard.config = config
        guard.encoder, guard.rf_model = object(), object()
        guard._distributed_encode = fail_if_encoded
        score = _StubPipeline.run_inference

        def score_or_validate(self, data, npy_path, snippet_indices, **kwargs):
            if npy_path == bad.npy_path and permanent_reason == "mismatch":
                return guard.run_inference(
                    data, npy_path, snippet_indices=snippet_indices, **kwargs
                )
            return score(self, data, npy_path, snippet_indices, **kwargs)

        _StubPipeline._fail_paths = {unit.npy_path for unit in transient}
        monkeypatch.setattr(_StubPipeline, "run_inference", score_or_validate)
        monkeypatch.setattr(main, "setup_gpu_strategy", object)
        monkeypatch.setattr(main, "DataPreprocessor", lambda: preprocessor)
        monkeypatch.setattr(preprocessor, "process_pending_cadence", process_with_bad_stamps)
        load = DataPreprocessor().load_inference_data
        loaded_paths = []

        def record_load(filepath, parallel=True):
            loaded_paths.append(filepath)
            return load(filepath, parallel=parallel)

        monkeypatch.setattr(preprocessor, "load_inference_data", record_load)
        figures = []
        monkeypatch.setattr(
            main,
            "render_inference_visualizations",
            lambda collector, preprocessor, totals: figures.append(totals["n_cadences"]),
        )
        reports = []
        monkeypatch.setattr(
            main, "_log_report_exclusion_summary", lambda config: reports.append("summary")
        )

        def post_benchmark(tag):
            [snapshot] = list(Path(config.output_path).glob("config_*.json"))
            assert json.loads(snapshot.read_text())["data"]["inference_files"] == ["catalog.csv"]
            assert "Candidates found: 2" in caplog.text
            reports.append("benchmark")

        monkeypatch.setattr(main, "_post_benchmark_report", post_benchmark)
        monkeypatch.setattr(main, "_post_perband_report", lambda tag: reports.append("per-band"))
        caplog.set_level(logging.INFO, logger=main.__name__)

        with pytest.raises(SystemExit) as exc:
            main.inference_command()
        assert exc.value.code == 1
        assert reports == ["summary", "benchmark", "per-band"]
        assert figures == ([] if transient else [2])
        finalized = [paths for pipe in _StubPipeline.instances for paths in pipe.finalized_paths]
        assert [sorted(paths) for paths in finalized] == (
            [] if transient else [[first.npy_path, last.npy_path]]
        )
        assert "Inference completed successfully" not in caplog.text
        assert preprocessor.processed_keys.count(bad.group.key) == 1
        assert loaded_paths.count(bad.npy_path) == 1
        assert sorted(path for pipe in _StubPipeline.instances for path in pipe.inferred_paths) == [
            first.npy_path,
            last.npy_path,
        ]
        assert len(_StubPipeline.instances) == (2 if transient else 1)
        assert db.flush(timeout=10)
        [failed] = db.query_inference_cadences(
            tag="test_v1", status="failed", npy_path=bad.npy_path
        )
        summary = json.loads(failed["confidence_summary"])
        assert failed["n_stamps"] == 4
        if permanent_reason == "mismatch":
            assert "has 5 entries" in summary["failure_reason"]
            assert "has 4 rows" in summary["failure_reason"]
        elif permanent_reason == "bad_width":
            assert "InvalidInferenceDataError" in summary["failure_reason"]
            assert "unsupported stored width 7" in summary["failure_reason"]
        else:
            assert summary["n_load_rejected"] == 4
            assert (
                summary["failure_reason"]
                == "PermanentCadenceInferenceError: all 4 rows rejected by the load-time validity filter"
            )
        final_error = caplog.records[-1].getMessage()
        assert "Permanent failures" in final_error and bad.npy_path in final_error
        assert summary["failure_reason"] in final_error
        if transient:
            assert preprocessor.processed_keys.count(transient[0].group.key) == 2
            assert "Transient failures" in final_error and transient[0].npy_path in final_error
            assert "simulated mid-cadence death" in final_error


def _write_long_frequency_sidecar(metadata_path):
    path = Path(metadata_path)
    metadata = json.loads(path.read_text())
    metadata["stamp_frequencies_mhz"] = [1500.0] * 5
    path.write_text(json.dumps(metadata))


class _StubPreprocessor:
    """DataPreprocessor stand-in: fixed work units, canned per-cadence stamp arrays, no
    pools. Writes real .npy/.json artifacts so the resume/viz plumbing sees real files."""

    def __init__(self, tmp_path, keys, n_stamps=4, width=8):
        self.tmp_path = tmp_path
        self.n_stamps = n_stamps
        self.width = width
        self.units = [self._make_unit(key) for key in keys]
        self.processed_keys: list[tuple] = []
        self.loaded_paths: list[str] = []
        self.load_parallel_flags: list[bool] = []

    def _make_unit(self, key):
        group = CadenceGroup(
            key=key,
            h5_paths=[f"/data/{key[0]}_{i}.h5" for i in range(6)],
            csv_path="catalog.csv",
            expected_obs=6,
            is_valid=True,
        )
        return PendingCadence(group=group, npy_path=str(self.tmp_path / f"{key[0]}.npy"))

    def plan_cadences(self):
        return list(self.units)

    def start_energy_detection_pool(self):
        pass

    def stop_energy_detection_pool(self):
        pass

    def process_pending_cadence(self, unit):
        self.processed_keys.append(unit.group.key)
        rng = np.random.default_rng(3)
        stamps = rng.random((self.n_stamps, 6, 16, self.width)).astype(np.float32)
        np.save(unit.npy_path, stamps)
        metadata_path = DataPreprocessor.cadence_metadata_path(unit.npy_path)
        with open(metadata_path, "w") as f:
            json.dump(
                {
                    "h5_paths": unit.group.h5_paths,
                    "key": list(unit.group.key),
                    "stamp_starts": list(range(self.n_stamps)),
                },
                f,
            )
        return CadenceResult(
            npy_path=unit.npy_path,
            h5_paths=unit.group.h5_paths,
            key=unit.group.key,
            n_hits=self.n_stamps,
            metadata_path=metadata_path,
            # Mirrors the real _process_cadence: a freshly written .npy is prunable (#302)
            freshly_extracted=True,
        )

    def load_inference_data(self, filepath, parallel=True):
        self.loaded_paths.append(filepath)
        self.load_parallel_flags.append(parallel)
        data = np.load(filepath)
        return LoadedInferenceData(data, np.arange(len(data)), len(data), 0)


class _StubPipeline:
    """InferencePipeline stand-in recording which cadences reached the inference stage.
    Raises for any npy_path in fail_paths (simulating a mid-cadence death)."""

    instances: list = []

    def __init__(self, strategy=None, *, reference_reservoir=None):
        self.strategy = strategy
        self.inferred_paths: list[str] = []
        self.cadence_keys: list[int | None] = []
        self.stamp_starts: list[list[int] | None] = []
        self.finalized_paths: list[list[str]] = []
        self.fail_paths: set[str] = set(type(self)._fail_paths)
        type(self).instances.append(self)

    _fail_paths: set = set()

    def run_inference(
        self, data, npy_path, snippet_indices, cadence_key=None, *, write_buffer=None, **provenance
    ):
        if len(data) == 0:
            pytest.fail("The scorer must only receive usable stamps")
        if npy_path in self.fail_paths:
            raise RuntimeError("simulated mid-cadence death")
        self.inferred_paths.append(npy_path)
        self.cadence_keys.append(cadence_key)
        self.stamp_starts.append(provenance.get("stamp_starts"))
        n = data.shape[0]
        proba = np.linspace(0.05, 0.95, n)
        predictions = (proba > 0.9).astype(int)
        # Mirror the real pipeline's side effect: positives land in inference_results, so
        # supersede-on-retry tests gate on actual candidate rows (not an empty query)
        db = get_db()
        tag = get_config().checkpoint.save_tag
        for idx in np.nonzero(predictions)[0]:
            db.write_inference_result(
                npy_path,
                int(snippet_indices[idx]),
                1,
                float(proba[idx]),
                tag=tag,
                write_buffer=write_buffer,
            )
        return {
            "n_cadence_snippets": n,
            "n_processed": n,
            "n_candidates": int(predictions.sum()),
            "proba_true": proba,
            "predictions": predictions,
            "snippet_indices": snippet_indices,
            "latents": np.zeros((n * 6, 8), dtype=np.float32),
        }

    def finalize_reference_cloud(self):
        self.finalized_paths.append(self.inferred_paths.copy())


@pytest.fixture
def stubbed_streaming(tmp_path, initialized_runtime, monkeypatch):
    """Wire the streaming loop to the stubs; viz disabled (smoke-tested separately in
    test_inference_viz.py). Returns (db, make_preprocessor)."""
    db = initialized_runtime
    config = get_config()
    config.inference.inference_viz_enabled = False
    config.checkpoint.save_tag = "test_v1"
    monkeypatch.setattr(main, "InferencePipeline", _StubPipeline)
    _StubPipeline.instances = []
    _StubPipeline._fail_paths = set()

    def make_preprocessor(keys=(("A", "1"), ("B", "2"))):
        return _StubPreprocessor(tmp_path, list(keys))

    return db, make_preprocessor


@pytest.fixture
def streaming_reference_snapshot(stubbed_streaming, monkeypatch):
    config = get_config()
    config.inference.mc_draws = 2
    config.inference.reference_cloud_size = 5
    config.beta_vae.latent_dim = 1

    def models(pipeline, **kwargs):
        pipeline.encoder = object()
        pipeline.calibrator = None
        pipeline.rf_model = types.SimpleNamespace(
            model=types.SimpleNamespace(
                predict_proba=lambda features: np.tile([0.95, 0.05], (len(features), 1))
            )
        )

    def encode(pipeline, data, **_):
        means = np.zeros((len(data) * pipeline.num_observations, 1), dtype=np.float32)
        return means, means

    monkeypatch.setattr(inference, "seed_tensorflow", lambda *args: None)
    monkeypatch.setattr(InferencePipeline, "init_models", models)
    monkeypatch.setattr(InferencePipeline, "_distributed_encode", encode)
    strategy = types.SimpleNamespace(num_replicas_in_sync=1)
    db, make_preprocessor = stubbed_streaming
    return db, make_preprocessor, strategy


@pytest.mark.parametrize("skip", [False, True])
def test_cascade_inferred_summary_and_changed_band(stubbed_streaming, monkeypatch, skip):
    db, make_preprocessor = stubbed_streaming
    config = get_config()
    config.inference.skip_receiver_regions = skip
    config.inference.cadence_group_by_cols = ["Target", "Band"]
    preprocessor = make_preprocessor(keys=[("A", " l ")])
    [unit] = preprocessor.units
    process = preprocessor.process_pending_cadence

    def write_sidecar(unit):
        result = process(unit)
        if skip:
            path = Path(result.metadata_path)
            metadata = json.loads(path.read_text())
            metadata["receiver_regions"] = {
                "band": "L",
                "known_band": True,
                "range_mhz": [1100, 1900],
                "notches_mhz": [[1200, 1340]],
                "n_coarse_channels": 6,
                "n_skipped_coarse_channels": 1,
            }
            path.write_text(json.dumps(metadata))
        return result

    monkeypatch.setattr(preprocessor, "process_pending_cadence", write_sidecar)
    receiver_plan = ["an earlier attempt's unit"]
    _run_streaming_csv_inference(preprocessor, None, receiver_plan=receiver_plan)
    # An attempt empties the plan when it starts, and fills it only with skipping on: with
    # the units themselves, which preprocessing marks when it refuses them.
    assert len(receiver_plan) == skip and all(planned is unit for planned in receiver_plan)
    assert db.flush()
    [row] = db.query_inference_cadences(tag="test_v1", status="inferred")
    summary = json.loads(row["confidence_summary"])
    receiver_fields = {"receiver_band": "L", "n_coarse_channels": 6, "n_skipped_coarse_channels": 1}
    assert {key: summary[key] for key in receiver_fields.keys() & summary.keys()} == (
        receiver_fields if skip else {}
    )

    unit.group.key = ("A", "S")
    if skip:
        with pytest.raises(
            NonRetryableInferenceError, match="was scored under receiver band 'L'.*gives 'S'"
        ):
            _run_streaming_csv_inference(preprocessor, None, receiver_plan=receiver_plan)
        # Refused at a resume check: the earlier attempt's plan is gone and none replaces it.
        assert receiver_plan == []
    else:
        _run_streaming_csv_inference(preprocessor, None)
    assert preprocessor.processed_keys == [("A", " l ")]


def test_receiver_report_counts_what_the_attempt_refused(
    stubbed_streaming, tmp_path, monkeypatch, caplog
):
    """Preprocessing marks a unit it refuses, the pass hands its units over, and the report
    counts them: a catalogue whose label leaves out every cadence gets its warning. A
    relaunch gets it again: a refusal for lack of searchable frequency is not among the
    statuses the pass reads back, so it is never resumed, whatever its provenance. (The
    tile grid's refusal: the test below.)"""
    reason = "no_searchable_channels"
    db, make_preprocessor = stubbed_streaming
    config = get_config()
    config.inference.skip_receiver_regions = True
    config.inference.cadence_group_by_cols = ["Target", "Band"]
    preprocessor = make_preprocessor(keys=[("A", " s "), ("B", "S")])
    tag = config.checkpoint.save_tag
    fingerprint = inference_config_fingerprint(config.to_dict())
    for number, unit in enumerate(preprocessor.units):
        paths = [str(tmp_path / f"cadence_{number}_observation_{i}.h5") for i in range(6)]
        for path in paths:
            Path(path).write_bytes(b"observation")
        unit.group.h5_paths = paths
    examined = []

    def refuse(unit):
        # What process_pending_cadence does for such a cadence: the mark, and a refusal
        # row with the file provenance by which a resumable refusal is recognised.
        examined.append(unit.group.key)
        unit.skip_reason = reason
        paths = unit.group.h5_paths
        assert db.mark_superseded("inference_cadences", tag, npy_path=unit.npy_path)
        db.write_inference_cadence(
            npy_path=unit.npy_path,
            tag=tag,
            status=f"skipped_{reason}",
            cadence_key=unit.group.key,
            cadence_identity=DataPreprocessor.cadence_identity(paths),
            confidence_summary={"h5_paths": paths, "h5_file_stats": _observation_file_stats(paths)},
            config_fingerprint=fingerprint,
        )

    monkeypatch.setattr(preprocessor, "process_pending_cadence", refuse)
    for launch in range(2):
        if launch:
            # What the relaunch finds: each cadence's refusal live under the tag and the
            # current configuration, with provenance that matches its files. A resumable
            # status in that state would be resumed.
            assert db.flush()
            for unit in preprocessor.units:
                [row] = db.query_inference_cadences(tag=tag, npy_path=unit.npy_path)
                assert row["status"] == f"skipped_{reason}"
                assert row["config_fingerprint"] == fingerprint
                assert refusal_provenance_matches(unit.group.h5_paths, row["confidence_summary"])
        for unit in preprocessor.units:
            unit.skip_reason = None  # the real planner builds new units for every attempt
        receiver_plan = []
        caplog.clear()
        with pytest.raises(NonRetryableInferenceError, match="No cadence results"):
            _run_streaming_csv_inference(preprocessor, None, receiver_plan=receiver_plan)
        with caplog.at_level(logging.INFO, logger=main.__name__):
            main._log_receiver_skip_summary(config, receiver_plan)
        assert [
            (record.levelno, record.getMessage())
            for record in caplog.records
            if record.getMessage().startswith("Receiver regions")
        ] == [
            (
                logging.INFO,
                "Receiver regions, band 'S': 2 cadence(s), 2 left out entirely, no cadence scored",
            ),
            (
                logging.WARNING,
                "Receiver regions, band 'S': all 2 cadence(s) have no searchable frequency "
                "under this label. Check the catalogue's band column.",
            ),
        ]
    # Both launches examined both cadences: nothing was resumed.
    assert sorted(examined) == [("A", " s "), ("A", " s "), ("B", "S"), ("B", "S")]


@pytest.mark.parametrize(
    ("changed_path", "changed_fingerprint"),
    [
        pytest.param(True, True, id="new-path-and-config"),
        pytest.param(True, False, id="new-path"),
        pytest.param(False, True, id="same-path-new-config"),
    ],
)
def test_cascade_changed_band_precedes_resume(stubbed_streaming, changed_path, changed_fingerprint):
    db, make_preprocessor = stubbed_streaming
    config = get_config()
    config.inference.skip_receiver_regions = True
    config.inference.cadence_group_by_cols = ["Target", "Band"]
    preprocessor = make_preprocessor(keys=[("A", "S")])
    [unit] = preprocessor.units
    paths = unit.group.h5_paths
    filename = DataPreprocessor._cadence_npy_filename
    unit.npy_path = str(Path(unit.npy_path).with_name(filename(paths, region_record("S"))))
    old_path = unit.npy_path
    if changed_path:
        old_path = str(Path(unit.npy_path).with_name(filename(paths, region_record("L"))))
        assert old_path != unit.npy_path
    old_fingerprint = inference_config_fingerprint(config.to_dict())
    db.write_inference_cadence(
        npy_path=old_path,
        tag=config.checkpoint.save_tag,
        status="inferred",
        cadence_identity=DataPreprocessor.cadence_identity(paths),
        cadence_key=("A", "L"),
        confidence_summary={"receiver_band": "L"},
        config_fingerprint=old_fingerprint,
    )
    assert db.flush()
    original_rows = db.query_inference_cadences(tag=config.checkpoint.save_tag)
    if changed_fingerprint:
        config.inference.classification_threshold = 0.7
        assert old_fingerprint != inference_config_fingerprint(config.to_dict())

    with pytest.raises(
        NonRetryableInferenceError,
        match="was scored under receiver band 'L'.*gives 'S'.*Use a new --save-tag",
    ):
        _run_streaming_csv_inference(preprocessor, None)
    assert preprocessor.processed_keys == []
    assert _StubPipeline.instances == []
    assert db.query_inference_cadences(tag=config.checkpoint.save_tag) == original_rows


@pytest.mark.parametrize(
    ("identity", "summary", "same_fingerprint"),
    [
        pytest.param(False, {"receiver_band": "L"}, True, id="no-identity"),
        pytest.param("72f0b7fd2a1c", {"receiver_band": "L"}, True, id="truncated-identity"),
        pytest.param(" ", {"receiver_band": "L"}, True, id="blank-identity"),
        pytest.param(b"\x00" * 32, {"receiver_band": "L"}, True, id="non-text-identity"),
        pytest.param(True, {}, True, id="no-band"),
        pytest.param(True, {"receiver_band": 7}, True, id="non-string-band"),
        pytest.param(True, None, True, id="no-summary"),
        # Scored under another configuration (for example with the setting off): the row is
        # not expected to name a band, and the existing refusal for such rows applies.
        pytest.param(True, {}, False, id="no-band-other-config"),
    ],
)
def test_cascade_resume_refuses_scored_rows_without_band_or_identity(
    stubbed_streaming, identity, summary, same_fingerprint
):
    """With the setting on, a cascade stamp path is keyed by the band, so an earlier row of a
    cadence is found by its identity. A scored row under the current configuration that
    lacks either cannot be checked against the one-band-per-cadence rule: refuse the tag."""
    db, make_preprocessor = stubbed_streaming
    config = get_config()
    config.inference.skip_receiver_regions = True
    config.inference.cadence_group_by_cols = ["Target", "Band"]
    preprocessor = make_preprocessor(keys=[("A", "S")])
    [unit] = preprocessor.units
    paths = unit.group.h5_paths
    filename = DataPreprocessor._cadence_npy_filename
    unit.npy_path = str(Path(unit.npy_path).with_name(filename(paths, region_record("S"))))
    old_path = str(Path(unit.npy_path).with_name(filename(paths, region_record("L"))))
    db.write_inference_cadence(
        npy_path=old_path,
        tag=config.checkpoint.save_tag,
        status="inferred",
        cadence_identity=(
            DataPreprocessor.cadence_identity(paths) if identity is True else (identity or None)
        ),
        cadence_key=("A", "L"),
        confidence_summary=summary,
        config_fingerprint=(
            inference_config_fingerprint(config.to_dict()) if same_fingerprint else "other"
        ),
    )
    assert db.flush()
    original_rows = db.query_inference_cadences(tag=config.checkpoint.save_tag)

    message = (
        "has no readable receiver band or cadence identity.*Use a new --save-tag"
        if same_fingerprint
        else "outside the current catalog scored under a different inference config"
    )
    with pytest.raises(NonRetryableInferenceError, match=message) as error:
        _run_streaming_csv_inference(preprocessor, None)
    assert old_path in str(error.value)
    assert preprocessor.processed_keys == []
    assert _StubPipeline.instances == []
    assert db.query_inference_cadences(tag=config.checkpoint.save_tag) == original_rows


@pytest.mark.parametrize(
    ("skip", "mixed"),
    [
        pytest.param(True, None, id="skipping"),
        pytest.param(False, None, id="off"),
        pytest.param(True, "scored", id="path-also-holds-a-scored-row"),
        pytest.param(True, "scored-same-cadence", id="path-also-holds-its-own-scored-row"),
        pytest.param(True, "unscored", id="path-also-holds-another-cadence"),
    ],
)
def test_cascade_resume_retires_a_refusal_recorded_under_another_band(
    stubbed_streaming, monkeypatch, skip, mixed
):
    """A cadence refused or failed under one band label is planned again under the corrected
    label's stamp path. Rows are superseded by path, so the old state is retired at resume;
    scored rows, other cadences and other directories are left alone, and so is a path that
    also holds a scored row or a row of another cadence."""
    db, make_preprocessor = stubbed_streaming
    config = get_config()
    config.inference.skip_receiver_regions = skip
    config.inference.cadence_group_by_cols = ["Target", "Band"]
    preprocessor = make_preprocessor(keys=[("A", "S")])
    [unit] = preprocessor.units
    paths = unit.group.h5_paths
    filename = DataPreprocessor._cadence_npy_filename
    unit.npy_path = str(Path(unit.npy_path).with_name(filename(paths, region_record("S"))))
    old_path = str(Path(unit.npy_path).with_name(filename(paths, region_record("L"))))
    identity = DataPreprocessor.cadence_identity(paths)
    tag = config.checkpoint.save_tag
    fingerprint = inference_config_fingerprint(config.to_dict())
    elsewhere = str(Path(unit.npy_path).parent.parent / "other_dir" / Path(old_path).name)
    other_cadence = str(Path(unit.npy_path).with_name("0123456789ab.npy"))
    stale = [("skipped_no_searchable_channels", old_path), ("failed", old_path)]
    kept = [
        ("skipped_no_hits", elsewhere, identity),
        ("skipped_no_hits", other_cadence, "f" * 64),
    ]
    for status, path in stale:
        db.write_inference_cadence(
            npy_path=path,
            tag=tag,
            status=status,
            cadence_identity=identity,
            cadence_key=("A", "L"),
            config_fingerprint=fingerprint,
        )
    for status, path, row_identity in kept:
        db.write_inference_cadence(
            npy_path=path,
            tag=tag,
            status=status,
            cadence_identity=row_identity,
            cadence_key=("B", "L"),
            config_fingerprint=fingerprint,
        )
    if mixed is not None:
        # An inconsistent manifest: the stale path also holds a row that must survive.
        db.write_inference_cadence(
            npy_path=old_path,
            tag=tag,
            status="skipped_no_hits" if mixed == "unscored" else "inferred",
            cadence_identity=identity if mixed == "scored-same-cadence" else "e" * 64,
            cadence_key=("C", "L"),
            confidence_summary=None if mixed == "unscored" else {"receiver_band": "S"},
            config_fingerprint=fingerprint,
        )
    assert db.flush()
    retired = skip and mixed is None
    # An earlier attempt of the same command failed for good under the other label.
    failures = {old_path: "PermanentCadenceInferenceError: earlier attempt"} if retired else {}
    process = preprocessor.process_pending_cadence

    def write_sidecar(unit):
        # The stub's sidecar gets the receiver record the scoring side requires.
        result = process(unit)
        if skip:
            path = Path(result.metadata_path)
            metadata = json.loads(path.read_text())
            metadata["receiver_regions"] = {
                **region_record("S"),
                "n_coarse_channels": 6,
                "n_skipped_coarse_channels": 1,
            }
            path.write_text(json.dumps(metadata))
        return result

    monkeypatch.setattr(preprocessor, "process_pending_cadence", write_sidecar)
    _run_streaming_csv_inference(preprocessor, None, permanent_failures=failures)
    assert failures == {}
    assert preprocessor.processed_keys == [("A", "S")]
    assert db.flush()
    live = {(row["status"], row["npy_path"]) for row in db.query_inference_cadences(tag=tag)}
    assert {(status, path) for status, path, _ in kept} <= live
    assert ("inferred", unit.npy_path) in live
    # Off, names do not depend on the band and nothing is retired by this rule.
    assert ({(status, path) for status, path in stale} <= live) is (not retired)
    every = db.query_inference_cadences(tag=tag, npy_path=old_path, include_superseded=True)
    assert {row["superseded"] for row in every} == ({1} if retired else {0})
    assert len(every) == (2 if mixed is None else 3)


def test_cascade_resume_keeps_a_refusal_at_the_planned_path(
    stubbed_streaming, tmp_path, monkeypatch
):
    """The retirement of stale rows never touches a cadence's rows under its present path:
    a resumable input refusal recorded there stays live and is resumed."""
    db, make_preprocessor = stubbed_streaming
    config = get_config()
    config.inference.skip_receiver_regions = True
    config.inference.cadence_group_by_cols = ["Target", "Band"]
    preprocessor = make_preprocessor(keys=[("A", "S"), ("B", " s ")])
    refused, second = preprocessor.units
    paths = [str(tmp_path / f"observation_{i}.h5") for i in range(6)]
    for path in paths:
        Path(path).write_bytes(b"observation")
    refused.group.h5_paths = paths
    filename = DataPreprocessor._cadence_npy_filename
    refused.npy_path = str(Path(refused.npy_path).with_name(filename(paths, region_record("S"))))
    tag = config.checkpoint.save_tag
    db.write_inference_cadence(
        npy_path=refused.npy_path,
        tag=tag,
        status="skipped_invalid_observation",
        cadence_identity=DataPreprocessor.cadence_identity(paths),
        cadence_key=("A", "S"),
        confidence_summary={"h5_paths": paths, "h5_file_stats": _observation_file_stats(paths)},
        config_fingerprint=inference_config_fingerprint(config.to_dict()),
    )
    assert db.flush()
    process = preprocessor.process_pending_cadence

    def write_sidecar(unit):
        # The stub's sidecar gets the receiver record the scoring side requires.
        result = process(unit)
        path = Path(result.metadata_path)
        metadata = json.loads(path.read_text())
        metadata["receiver_regions"] = {
            **region_record("S"),
            "n_coarse_channels": 6,
            "n_skipped_coarse_channels": 1,
        }
        path.write_text(json.dumps(metadata))
        return result

    monkeypatch.setattr(preprocessor, "process_pending_cadence", write_sidecar)
    receiver_plan = ["an earlier attempt's unit"]
    totals = _run_streaming_csv_inference(preprocessor, None, receiver_plan=receiver_plan)
    assert len(receiver_plan) == 2
    assert receiver_plan[0] is refused and receiver_plan[1] is second
    assert totals["n_resumed_refusals"] == 1
    assert preprocessor.processed_keys == [("B", " s ")]
    assert db.flush()
    [row] = db.query_inference_cadences(tag=tag, npy_path=refused.npy_path, include_superseded=True)
    assert (row["status"], row["superseded"]) == ("skipped_invalid_observation", 0)


@pytest.mark.parametrize(
    ("skip", "field", "value", "error"),
    [
        (True, None, None, None),
        (True, "band", "S", "does not match"),
        (True, "known_band", 1, "does not match"),
        (True, "range_mhz", [1100, 1899], "does not match"),
        (True, "notches_mhz", [], "does not match"),
        (True, "n_skipped_coarse_channels", 6, "invalid coarse channel counts"),
        (False, None, None, "requires receiver-region skipping"),
    ],
)
def test_cascade_load_receiver_provenance(stubbed_streaming, skip, field, value, error):
    _, make_preprocessor = stubbed_streaming
    config = get_config()
    config.inference.skip_receiver_regions = skip
    config.inference.cadence_group_by_cols = ["Target", "Band"]
    preprocessor = make_preprocessor(keys=[("A", " l ")])
    [unit] = preprocessor.units
    result = preprocessor.process_pending_cadence(unit)
    path = Path(result.metadata_path)
    metadata = json.loads(path.read_text())
    receiver = {
        "band": "L",
        "known_band": True,
        "range_mhz": [1100, 1900],
        "notches_mhz": [[1200, 1340]],
        "n_coarse_channels": 6,
        "n_skipped_coarse_channels": 1,
    }
    if field is not None:
        receiver[field] = value
    metadata["receiver_regions"] = receiver
    path.write_text(json.dumps(metadata))
    if error is None:
        *_, recorded = main._load_cadence_provenance(result, result.n_hits, config)
        assert recorded == receiver
    else:
        with pytest.raises(main.PermanentCadenceInferenceError, match=f"stamp sidecar.*{error}"):
            main._load_cadence_provenance(result, result.n_hits, config)


def test_reference_snapshot_precedes_manifest_commit(streaming_reference_snapshot, monkeypatch):
    db, make_preprocessor, strategy = streaming_reference_snapshot
    monkeypatch.setattr(main, "InferencePipeline", InferencePipeline)
    preprocessor = make_preprocessor(keys=[("A", "1")])
    [unit] = preprocessor.units
    commit = db.commit_inference_cadence
    commits = []

    def check_snapshot(*args, **kwargs):
        [snapshot] = Path(get_config().output_path).glob("inference_reference_cloud_state_*.npz")
        with np.load(snapshot) as state:
            assert set(state["covered"]) == {cadence_content_key(unit.group.h5_paths)}
        commits.append(kwargs["npy_path"])
        return commit(*args, **kwargs)

    monkeypatch.setattr(db, "commit_inference_cadence", check_snapshot)
    _run_streaming_csv_inference(preprocessor, strategy)
    assert commits == [unit.npy_path]
    assert db.flush()
    stages = db.query_pipeline_stages(tag="test_v1")
    prefix = f"inference.infer_cadence_{unit.index:03d}."
    scored = [row for row in stages if row["stage"].startswith(prefix)]
    assert sorted(row["stage"].removeprefix(prefix) for row in scored) == [
        "db_write",
        "encode",
        "reference_cloud_snapshot",
        "rf",
    ]
    assert all(row["metadata"] is None for row in scored)


def test_reference_snapshot_legacy_file_coverage_precedes_result_write(
    streaming_reference_snapshot, tmp_path, monkeypatch
):
    _, make_preprocessor, strategy = streaming_reference_snapshot
    monkeypatch.setattr(main, "InferencePipeline", InferencePipeline)
    preprocessor = make_preprocessor()
    source = preprocessor.process_pending_cadence(preprocessor.units[0])
    first = Path(source.npy_path)
    second = tmp_path / "other" / first.name
    second.parent.mkdir()
    second.write_bytes(first.read_bytes())
    alias = tmp_path / "alias.npy"
    alias.symlink_to(first)
    assert legacy_file_content_key(str(first)) == legacy_file_content_key(str(second))
    assert legacy_file_content_key(str(first)) != legacy_file_content_key(str(alias))
    config = get_config()
    config.data.test_files = [str(first), str(first), str(alias), str(second)]
    write = InferencePipeline._write_inference_results
    writes = []

    def check_snapshot(pipeline, **kwargs):
        [snapshot] = Path(config.output_path).glob("inference_reference_cloud_state_*.npz")
        with np.load(snapshot) as state:
            writes.append((len(state["covered"]), int(state["rejects_seen"])))
        return write(pipeline, **kwargs)

    monkeypatch.setattr(InferencePipeline, "_write_inference_results", check_snapshot)
    totals = main._run_legacy_test_files_inference(preprocessor, strategy)
    n = preprocessor.n_stamps
    assert totals["n_processed"] == 4 * n
    assert writes == [(1, n), (1, n), (1, n), (2, 2 * n)]
    restored = ReferenceCloudReservoir.load(config)
    assert restored.cadences_offered == 2
    assert set(restored.arrays()[3][:, 0]) == {legacy_file_content_key(str(first))}


def test_reference_snapshot_legacy_coverage_offers_resized_file_again(
    streaming_reference_snapshot, tmp_path, monkeypatch
):
    _, make_preprocessor, strategy = streaming_reference_snapshot
    monkeypatch.setattr(main, "InferencePipeline", InferencePipeline)
    config = get_config()
    path = tmp_path / "resized.npy"
    config.data.test_files = [str(path)]
    preprocessor = make_preprocessor()
    for n_rows in (2, 3):
        np.save(path, np.zeros((n_rows, 6, 16, 8), dtype=np.float32))
        assert (
            main._run_legacy_test_files_inference(preprocessor, strategy)["n_processed"] == n_rows
        )
    reservoir = ReferenceCloudReservoir.load(config)
    assert reservoir.cadences_offered == 2
    assert reservoir.seen == 5


def test_reference_snapshot_write_failure_fails_cadence(streaming_reference_snapshot, monkeypatch):
    db, make_preprocessor, strategy = streaming_reference_snapshot
    monkeypatch.setattr(main, "InferencePipeline", InferencePipeline)
    replace = os.replace

    def fail_snapshot(src, dst):
        if Path(dst).name.startswith("inference_reference_cloud_state_"):
            raise OSError("simulated snapshot write failure")
        replace(src, dst)

    preprocessor = make_preprocessor(keys=[("A", "1")])
    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail_snapshot)
        with pytest.raises(inference.InferencePassError, match="simulated snapshot write failure"):
            _run_streaming_csv_inference(preprocessor, strategy)
    assert db.flush(strict=True)
    assert db.query_inference_cadences(status="inferred") == []
    assert len(db.query_inference_cadences(status="failed")) == 1
    assert list(Path(get_config().output_path).glob("inference_reference_cloud_state_*")) == []
    assert _run_streaming_csv_inference(preprocessor, strategy)["n_cadences"] == 1
    assert ReferenceCloudReservoir.load(get_config()).seen == preprocessor.n_stamps


def test_reference_snapshot_legacy_completed_cadences_are_known_gaps(
    streaming_reference_snapshot, monkeypatch, caplog
):
    _, make_preprocessor, strategy = streaming_reference_snapshot
    old = make_preprocessor(keys=[("A", "1")])
    _run_streaming_csv_inference(old, strategy)
    monkeypatch.setattr(main, "InferencePipeline", InferencePipeline)
    caplog.clear()
    resumed = make_preprocessor()
    assert _run_streaming_csv_inference(resumed, strategy)["n_skipped"] == 1
    assert resumed.processed_keys == [("B", "2")]
    warnings = [r.message for r in caplog.records if "known gaps" in r.message]
    assert len(warnings) == 1 and "1 completed cadence(s)" in warnings[0]

    reservoir = ReferenceCloudReservoir.load(get_config())
    assert reservoir.known_gaps == {cadence_content_key(old.units[0].group.h5_paths)}
    with np.load(reservoir.snapshot_path) as state:
        assert state["known_gaps"].dtype == np.uint64
    assert reservoir.covered == {cadence_content_key(resumed.units[1].group.h5_paths)}
    [cloud] = Path(get_config().output_path).glob("inference_reference_cloud_test_v1*.npz")
    cloud.unlink()  # Simulate interruption after all cadence commits, before finalization.
    caplog.clear()
    assert _run_streaming_csv_inference(make_preprocessor(), strategy)["n_skipped"] == 2
    assert not any("known gaps" in r.message for r in caplog.records)
    with np.load(cloud) as result:
        assert int(result["n_contributing_cadences"]) == 1


@pytest.mark.parametrize("stamps_present", [True, False])
def test_reference_snapshot_older_copy_repairs_only_uncovered_cadences(
    streaming_reference_snapshot, monkeypatch, caplog, stamps_present
):
    db, make_preprocessor, strategy = streaming_reference_snapshot
    monkeypatch.setattr(main, "InferencePipeline", InferencePipeline)
    _run_streaming_csv_inference(make_preprocessor(keys=[("A", "1")]), strategy)
    [snapshot] = Path(get_config().output_path).glob("inference_reference_cloud_state_*.npz")
    old_snapshot = snapshot.read_bytes()
    _run_streaming_csv_inference(make_preprocessor(), strategy)
    snapshot.write_bytes(old_snapshot)

    resumed = make_preprocessor()
    missing = resumed.units[1]
    if not stamps_present:
        Path(missing.npy_path).unlink()
    caplog.clear()
    assert _run_streaming_csv_inference(resumed, strategy)["n_skipped"] == (
        1 if stamps_present else 2
    )
    warnings = [
        r.message for r in caplog.records if "missing from the reference-cloud" in r.message
    ]
    assert len(warnings) == 1 and "('B', '2')" in warnings[0]
    reservoir = ReferenceCloudReservoir.load(get_config())
    if stamps_present:
        assert resumed.processed_keys == [("B", "2")]
        assert reservoir.cadences_offered == 2
        assert not reservoir.known_gaps
    else:
        assert "Recording a known gap" in warnings[0]
        assert resumed.processed_keys == []
        assert reservoir.cadences_offered == 1
        assert reservoir.known_gaps == {cadence_content_key(missing.group.h5_paths)}
        assert len(db.query_inference_cadences(tag="test_v1", status="inferred")) == 2
        [cloud] = snapshot.parent.glob("inference_reference_cloud_test_v1*.npz")
        with np.load(cloud) as result:
            assert int(result["n_contributing_cadences"]) == 1


@pytest.mark.parametrize("cloud_state", ["current", "missing", "older"])
def test_reference_snapshot_all_skipped_only_finalizes_stale_cloud(
    streaming_reference_snapshot, monkeypatch, caplog, cloud_state
):
    _, make_preprocessor, strategy = streaming_reference_snapshot
    monkeypatch.setattr(main, "InferencePipeline", InferencePipeline)
    _run_streaming_csv_inference(make_preprocessor(), strategy)
    output = Path(get_config().output_path)
    [cloud] = output.glob("inference_reference_cloud_test_v1*.npz")
    [snapshot] = output.glob("inference_reference_cloud_state_*.npz")
    snapshot_mtime = snapshot.stat().st_mtime_ns
    if cloud_state == "missing":
        cloud.unlink()
    else:
        cloud_mtime = snapshot_mtime if cloud_state == "current" else snapshot_mtime - 10**9
        os.utime(cloud, ns=(cloud_mtime, cloud_mtime))

    build = Mock(wraps=InferencePipeline)
    monkeypatch.setattr(main, "InferencePipeline", build)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="aetherscan.main"):
        assert _run_streaming_csv_inference(make_preprocessor(), strategy)["n_skipped"] == 2
    assert build.call_count == (0 if cloud_state == "current" else 1)
    infos = [r for r in caplog.records if "nothing pending; loading the models" in r.message]
    assert len(infos) == build.call_count
    assert cloud.stat().st_mtime_ns >= snapshot_mtime


def test_reference_snapshot_records_completed_gap_outside_catalog(
    streaming_reference_snapshot, monkeypatch
):
    _, make_preprocessor, strategy = streaming_reference_snapshot
    previous = make_preprocessor(keys=[("A", "1")])
    _run_streaming_csv_inference(previous, strategy)
    monkeypatch.setattr(main, "InferencePipeline", InferencePipeline)
    current = make_preprocessor(keys=[("B", "2")])
    _run_streaming_csv_inference(current, strategy)

    reservoir = ReferenceCloudReservoir.load(get_config())
    assert reservoir.known_gaps == {cadence_content_key(previous.units[0].group.h5_paths)}
    assert reservoir.covered == {cadence_content_key(current.units[0].group.h5_paths)}


def test_reference_snapshot_stale_manifest_rows_are_not_known_gaps(
    streaming_reference_snapshot, monkeypatch, caplog
):
    _, make_preprocessor, strategy = streaming_reference_snapshot
    monkeypatch.setattr(main, "InferencePipeline", InferencePipeline)
    _run_streaming_csv_inference(make_preprocessor(), strategy)
    config = get_config()
    config.inference.screening_threshold = 0.2
    caplog.clear()

    resumed = make_preprocessor()
    assert _run_streaming_csv_inference(resumed, strategy)["n_skipped"] == 0
    assert set(resumed.processed_keys) == {("A", "1"), ("B", "2")}
    warnings = [
        r.message for r in caplog.records if "Refused reference-cloud snapshot" in r.message
    ]
    assert len(warnings) == 1 and "config_fingerprint" in warnings[0]
    reservoir = ReferenceCloudReservoir.load(config)
    assert reservoir.known_gaps == set()
    assert reservoir.covered == {cadence_content_key(unit.group.h5_paths) for unit in resumed.units}
    assert reservoir.seen == 2 * resumed.n_stamps


class TestShutdown:
    def test_streaming_success_inside_handler_stops_pool_and_clears_session(
        self, stubbed_streaming, monkeypatch
    ):
        _, make_preprocessor = stubbed_streaming
        preprocessor = make_preprocessor(keys=[("A", "1")])
        events = []
        monkeypatch.setattr(
            preprocessor, "stop_energy_detection_pool", lambda: events.append("pool stopped")
        )
        monkeypatch.setattr(
            main.tf.keras.backend, "clear_session", lambda: events.append("TF session cleared")
        )
        try:
            raise main.ShutdownRequested(143)
        except main.ShutdownRequested:
            assert _run_streaming_csv_inference(preprocessor, strategy=None)["n_cadences"] == 1
        assert events == ["pool stopped", "TF session cleared"]

    @pytest.mark.parametrize(
        ("stage", "method"),
        [
            (STAGE_VAE_PLOTS, "plot_vae_diagnostics"),
            (STAGE_RF_PLOTS, "plot_rf_diagnostics"),
            (STAGE_HF_UPLOAD, "upload_to_hf"),
        ],
    )
    def test_replaced_shutdown_does_not_record_a_failed_training_stage(self, stage, method):
        manager = init_manager()
        error = RuntimeError("training unwind failed")
        failures = []

        def interrupted_stage():
            manager._signal_exit_status = 143
            raise error

        pipeline = types.SimpleNamespace(
            run_state=types.SimpleNamespace(is_stage_done=lambda name: name != stage),
            config=types.SimpleNamespace(hf=types.SimpleNamespace(upload_after_training=True)),
            try_load_rf_for_resume=lambda: True,
            _record_stage_failure=failures.append,
            _clear_latent_viz_data=lambda: None,
            _clear_rf_caches=lambda: None,
        )
        setattr(pipeline, method, interrupted_stage)
        with pytest.raises(main.ShutdownRequested) as caught:
            _execute_training_stages(pipeline)
        assert caught.value.__cause__ is error
        assert failures == []

    @pytest.mark.parametrize("command", ["train", "inference"])
    def test_pending_shutdown_bypasses_retry_after_replaced_error(self, command, monkeypatch):
        manager = init_manager()
        config = get_config()
        settings = config.training if command == "train" else config.inference
        settings.max_retries = 3
        config.data.inference_files = ["unused.csv"]
        error = RuntimeError("unwind failed")
        attempts = []

        def fail_attempt(*args, **kwargs):
            attempts.append(command)
            manager._signal_exit_status = 143
            raise error

        monkeypatch.setattr(main, "setup_gpu_strategy", object)
        monkeypatch.setattr(
            main,
            "DataPreprocessor",
            lambda: types.SimpleNamespace(load_train_data=lambda: np.zeros(1)),
        )
        monkeypatch.setattr(main, "run_training_pipeline", fail_attempt)
        monkeypatch.setattr(main, "_run_streaming_csv_inference", fail_attempt)
        monkeypatch.setattr(
            main, "time", types.SimpleNamespace(sleep=lambda _: pytest.fail("retry slept"))
        )
        with pytest.raises(main.ShutdownRequested) as caught:
            getattr(main, f"{command}_command")()
        assert caught.value.args == (143,)
        assert caught.value.__cause__ is error
        assert attempts == [command]

    def test_main_dispatch_unwinds_to_manager_cleanup(self, monkeypatch):
        manager = init_manager()
        events = []

        def command():
            try:
                manager._signal_exit_status = 143
                raise main.ShutdownRequested(143)
            finally:
                events.append("unwound")

        def exit_process(status):
            raise SystemExit(status)

        monkeypatch.setattr(main, "_run_command", command)
        monkeypatch.setattr(manager, "_cleanup_resources", lambda: events.append("cleanup"))
        monkeypatch.setattr(manager, "_exit_after_cleanup", exit_process)
        with pytest.raises(SystemExit) as exc:
            main.main()
        assert exc.value.code == 143
        assert events == ["unwound", "cleanup"]

    def test_streaming_shutdown_skips_local_drain_and_teardown(
        self, stubbed_streaming, monkeypatch
    ):
        _, make_preprocessor = stubbed_streaming
        preprocessor = make_preprocessor(keys=[("A", "1")])

        def interrupt(**kwargs):
            raise main.ShutdownRequested(143)

        monkeypatch.setattr(main, "InferencePipeline", interrupt)
        monkeypatch.setattr(main, "_submit_cadence_prefetch", lambda *_: Future())
        monkeypatch.setattr(main, "wait", lambda *_, **__: pytest.fail("prefetch was drained"))
        monkeypatch.setattr(
            preprocessor, "stop_energy_detection_pool", lambda: pytest.fail("pool stopped locally")
        )
        monkeypatch.setattr(
            main.tf.keras.backend,
            "clear_session",
            lambda: pytest.fail("TF session cleared locally"),
        )
        with pytest.raises(main.ShutdownRequested):
            _run_streaming_csv_inference(preprocessor, strategy=None)

    def test_streaming_error_drains_prefetch_before_teardown(self, stubbed_streaming, monkeypatch):
        _, make_preprocessor = stubbed_streaming
        preprocessor = make_preprocessor(keys=[("A", "1")])
        future = Future()
        events = []

        def fail_load(**kwargs):
            raise OSError("model load failed")

        def complete_prefetch(in_flight, *, timeout):
            assert set(in_flight) == {future}
            future.set_result((None, None))
            events.append("drained")
            return {future}, set()

        monkeypatch.setattr(main, "InferencePipeline", fail_load)
        monkeypatch.setattr(main, "_submit_cadence_prefetch", lambda *_: future)
        monkeypatch.setattr(main, "wait", complete_prefetch)
        monkeypatch.setattr(
            preprocessor, "stop_energy_detection_pool", lambda: events.append("pool stopped")
        )
        monkeypatch.setattr(
            main.tf.keras.backend, "clear_session", lambda: events.append("TF session cleared")
        )
        with pytest.raises(OSError, match="model load failed"):
            _run_streaming_csv_inference(preprocessor, strategy=None)
        assert events == ["drained", "pool stopped", "TF session cleared"]

    def test_prefetch_helper_uses_daemon_thread(self, monkeypatch):
        monkeypatch.setattr(main, "_prefetch_cadence", lambda *_: threading.current_thread().daemon)
        assert main._submit_cadence_prefetch(None, None).result(timeout=5) is True


class TestStreamingResumeStateMachine:
    def test_all_cadences_no_stamps_is_non_retryable(self, stubbed_streaming, monkeypatch):
        _, make_preprocessor = stubbed_streaming
        preprocessor = make_preprocessor()
        monkeypatch.setattr(_StubPreprocessor, "process_pending_cadence", lambda self, unit: None)
        with pytest.raises(NonRetryableInferenceError, match="No cadence results"):
            _run_streaming_csv_inference(preprocessor, strategy=None)

    def test_all_rows_rejected_records_count_and_reason(
        self, stubbed_streaming, monkeypatch, caplog
    ):
        db, make_preprocessor = stubbed_streaming
        preprocessor = make_preprocessor(keys=[("A", "1")])
        config = get_config()
        config.data.width_bin = 64
        config.data.downsample_factor = 8
        process = preprocessor.process_pending_cadence

        def process_invalid_stamps(unit):
            cadence = process(unit)
            np.save(cadence.npy_path, np.zeros((4, 6, 16, 8), dtype=np.float32))
            return cadence

        monkeypatch.setattr(preprocessor, "process_pending_cadence", process_invalid_stamps)
        monkeypatch.setattr(
            preprocessor, "load_inference_data", DataPreprocessor().load_inference_data
        )
        with pytest.raises(RuntimeError, match="Inference stage failed"):
            _run_streaming_csv_inference(preprocessor, strategy=None)

        assert db.flush(timeout=10)
        [failed] = db.query_inference_cadences(tag="test_v1", status="failed")
        assert json.loads(failed["confidence_summary"]) == {
            "failure_reason": "PermanentCadenceInferenceError: all 4 rows rejected by the load-time validity filter",
            "n_load_rejected": 4,
        }
        assert _StubPipeline.instances[0].inferred_paths == []
        assert "all 4 rows rejected by the load-time validity filter" in caplog.text

    def test_fresh_run_infers_all_and_writes_manifest(self, stubbed_streaming):
        db, make_preprocessor = stubbed_streaming
        preprocessor = make_preprocessor()
        preprocessor.units[0].group.h5_paths.reverse()

        totals = _run_streaming_csv_inference(preprocessor, strategy=None)

        assert totals["n_cadences"] == 2
        assert totals["n_skipped"] == 0
        assert totals["n_cadence_snippets"] == 8
        # The streaming loader must run sequentially (parallel=False): the prefetch thread
        # already saturates the CPU with the persistent energy-detection pool.
        assert preprocessor.load_parallel_flags == [False, False]
        assert db.flush(timeout=10) is True
        rows = db.query_inference_cadences(tag="test_v1", status="inferred")
        assert len(rows) == 2
        assert all(r["n_stamps"] == 4 for r in rows)
        assert all(json.loads(r["confidence_summary"])["n"] == 4 for r in rows)
        identities = {row["npy_path"]: row["cadence_identity"] for row in rows}
        assert identities == {
            unit.npy_path: DataPreprocessor.cadence_identity(unit.group.h5_paths)
            for unit in preprocessor.units
        }

    @pytest.mark.parametrize("unrelated_row_rejection", [False, True])
    def test_inferred_cadence_skipped_on_retry(
        self, stubbed_streaming, monkeypatch, unrelated_row_rejection
    ):
        """A live 'inferred' manifest row short-circuits the whole cadence: neither
        preprocessing nor inference runs for it, and its stored aggregates fold into the
        totals."""
        db, make_preprocessor = stubbed_streaming
        infer = _StubPipeline.run_inference

        def infer_with_bad_stat(self, *args, **kwargs):
            db.write_training_stat(None, "s", 1.0, tag="rejected")
            return infer(self, *args, **kwargs)

        if unrelated_row_rejection:
            monkeypatch.setattr(_StubPipeline, "run_inference", infer_with_bad_stat)
        first = make_preprocessor()
        _run_streaming_csv_inference(first, strategy=None)

        second = make_preprocessor()
        totals = _run_streaming_csv_inference(second, strategy=None)

        assert totals["n_skipped"] == 2
        assert totals["n_cadences"] == 2
        assert totals["n_cadence_snippets"] == 8  # from manifest aggregates
        assert second.processed_keys == []  # preprocessing never ran
        # No second pipeline was even constructed (nothing pending -> no model load)
        assert len(_StubPipeline.instances) == 1
        if unrelated_row_rejection:
            assert db.pending_row_loss_counts() == (2, 0)
            assert not db.flush(strict=True)
        assert db.pending_row_loss_counts() == (0, 0)
        assert db.flush(strict=True)

    def test_changed_config_reinfers_instead_of_reusing_stale(self, stubbed_streaming):
        """A reused save-tag with a CHANGED inference config must NOT skip already-inferred
        cadences: the manifest's config_fingerprint mismatches, so they are re-inferred rather
        than silently serving stale results (guards the #122-class sticky-manifest footgun on
        the inference side)."""
        db, make_preprocessor = stubbed_streaming
        config = get_config()

        first = make_preprocessor()
        _run_streaming_csv_inference(first, strategy=None)
        assert db.flush(timeout=10) is True
        fp_before = {
            r["config_fingerprint"]
            for r in db.query_inference_cadences(tag="test_v1", status="inferred")
        }

        # Change a result-affecting inference knob under the SAME save-tag.
        config.inference.classification_threshold = 0.123

        second = make_preprocessor()
        totals = _run_streaming_csv_inference(second, strategy=None)

        assert totals["n_skipped"] == 0  # live 'inferred' rows are NOT reused under the new config
        assert totals["n_cadences"] == 2
        assert second.processed_keys == [("A", "1"), ("B", "2")]  # both re-preprocessed
        assert len(_StubPipeline.instances) == 2  # a second pipeline was built (re-inference ran)

        assert db.flush(timeout=10) is True
        live = db.query_inference_cadences(tag="test_v1", status="inferred")
        assert len(live) == 2  # stale rows superseded, fresh rows live
        fp_after = {r["config_fingerprint"] for r in live}
        assert fp_after.isdisjoint(fp_before)  # fresh rows carry the new config fingerprint

    def test_changed_decision_rule_cannot_resume_on_a_subset(self, stubbed_streaming):
        db, make_preprocessor = stubbed_streaming
        first = make_preprocessor(keys=[(target, "1") for target in "ABCDE"])
        _run_streaming_csv_inference(first, strategy=None)
        assert db.flush(timeout=10)
        get_config().inference.decision_score = "mc_mean"

        subset = make_preprocessor(keys=[("A", "1")])
        with pytest.raises(
            NonRetryableInferenceError, match="4 cadence.*outside the current catalog"
        ) as exc:
            _run_streaming_csv_inference(subset, strategy=None)

        message = str(exc.value)
        assert all(unit.npy_path in message for unit in first.units[1:4])
        assert first.units[4].npy_path not in message
        assert "--save-tag" in message and "original settings" in message
        assert subset.processed_keys == []
        assert len(db.query_inference_cadences(tag="test_v1", status="inferred")) == 5

    @pytest.mark.parametrize("sidecar", [None, "{", "[]", "{}", '{"stamp_starts": [1]}'])
    def test_unreadable_stamp_metadata_fails_one_cadence(
        self, stubbed_streaming, monkeypatch, caplog, sidecar
    ):
        db, make_preprocessor = stubbed_streaming
        preprocessor = make_preprocessor()
        bad, good = preprocessor.units
        process = preprocessor.process_pending_cadence

        def damaged_sidecar(unit):
            result = process(unit)
            if unit == bad:
                path = Path(result.metadata_path)
                if sidecar is None:
                    path.unlink()
                else:
                    path.write_text(sidecar)
            return result

        config = get_config()
        config.data.inference_files = ["catalog.csv"]
        config.inference.max_retries = 2
        config.inference.retry_delay = 0
        reports = []
        monkeypatch.setattr(preprocessor, "process_pending_cadence", damaged_sidecar)
        monkeypatch.setattr(main, "setup_gpu_strategy", object)
        monkeypatch.setattr(main, "DataPreprocessor", lambda: preprocessor)
        monkeypatch.setattr(main, "_post_benchmark_report", reports.append)
        monkeypatch.setattr(main, "_post_perband_report", reports.append)
        with (
            caplog.at_level(logging.INFO, logger=main.__name__),
            pytest.raises(SystemExit) as exc,
        ):
            main.inference_command()

        assert exc.value.code == 1
        assert sorted(preprocessor.processed_keys) == sorted([bad.group.key, good.group.key])
        [pipeline] = _StubPipeline.instances
        assert pipeline.inferred_paths == [good.npy_path]
        assert reports == ["test_v1", "test_v1"]
        assert "Inference completed with failures" in caplog.text
        assert db.flush(timeout=10)
        [failed] = db.query_inference_cadences(tag="test_v1", status="failed")
        reason = json.loads(failed["confidence_summary"])["failure_reason"]
        assert reason.startswith("PermanentCadenceInferenceError")
        assert DataPreprocessor.cadence_metadata_path(bad.npy_path) in reason
        if sidecar == "{}":
            assert "missing stamp_starts" in reason
        elif sidecar == '{"stamp_starts": [1]}':
            assert "stamp_starts has length 1; the stamp file's row count is 4" in reason
        [inferred] = db.query_inference_cadences(tag="test_v1", status="inferred")
        assert inferred["npy_path"] == good.npy_path

    def test_failed_cadence_recorded_and_retried_alone(self, stubbed_streaming, monkeypatch):
        """Inference-stage containment: cadence B's failure doesn't abort cadence A; the
        pass raises so the retry loop re-attempts, and the retry re-runs ONLY B."""
        db, make_preprocessor = stubbed_streaming
        first = make_preprocessor()
        fail_path = first.units[1].npy_path
        _StubPipeline._fail_paths = {fail_path}
        score = _StubPipeline.run_inference

        def score_or_fail(self, data, npy_path, *args, **kwargs):
            if npy_path in self.fail_paths:
                raise ValueError()
            return score(self, data, npy_path, *args, **kwargs)

        monkeypatch.setattr(_StubPipeline, "run_inference", score_or_fail)

        with pytest.raises(RuntimeError, match="failed for 1 cadence"):
            _run_streaming_csv_inference(first, strategy=None)

        assert db.flush(timeout=10) is True
        assert [
            r["npy_path"] for r in db.query_inference_cadences(tag="test_v1", status="inferred")
        ] == [first.units[0].npy_path]
        [failed] = db.query_inference_cadences(tag="test_v1", status="failed")
        assert failed["npy_path"] == fail_path
        assert failed["cadence_identity"] == DataPreprocessor.cadence_identity(
            first.units[1].group.h5_paths
        )
        assert json.loads(failed["confidence_summary"])["failure_reason"] == "ValueError"

        # Retry pass: A skipped via manifest, B re-attempted and now succeeds
        _StubPipeline._fail_paths = set()
        second = make_preprocessor()
        totals = _run_streaming_csv_inference(second, strategy=None)

        assert totals["n_skipped"] == 1
        assert totals["n_cadences"] == 2
        retry_pipeline = _StubPipeline.instances[-1]
        assert retry_pipeline.inferred_paths == [fail_path]
        # B's 'failed' row was superseded by the fresh 'inferred' row
        assert db.flush(timeout=10) is True
        b_rows = db.query_inference_cadences(tag="test_v1", npy_path=fail_path)
        assert [r["status"] for r in b_rows] == ["inferred"]

    def test_list_predictions_keeps_candidate_pixels(self, stubbed_streaming):
        _, make_preprocessor = stubbed_streaming
        preprocessor = make_preprocessor(keys=[("A", "1")])
        cadence = preprocessor.process_pending_cadence(preprocessor.units[0])
        stamp_path = Path(cadence.npy_path)
        expected = np.load(stamp_path)[[3]]

        main._prune_cadence_stamps(
            cadence, {"snippet_indices": np.array([0, 3]), "predictions": [0, 1]}, collector=None
        )

        assert not stamp_path.exists()
        with np.load(candidate_sidecar_path(cadence.npy_path)) as sidecar:
            np.testing.assert_array_equal(sidecar["snippet_indices"], [3])
            np.testing.assert_array_equal(sidecar["stamps"], expected)

    def test_replaced_shutdown_does_not_record_a_failed_cadence(
        self, stubbed_streaming, monkeypatch
    ):
        db, make_preprocessor = stubbed_streaming
        manager = init_manager()
        error = RuntimeError("inference unwind failed")
        attempts = []

        def interrupted_inference(pipeline, unit, *args, **kwargs):
            attempts.append(unit.group.key)
            manager._signal_exit_status = 143
            raise error

        monkeypatch.setattr(main, "_infer_cadence", interrupted_inference)
        preprocessor = make_preprocessor(keys=[("A", "1"), ("B", "2")])
        with pytest.raises(main.ShutdownRequested) as caught:
            _run_streaming_csv_inference(preprocessor, strategy=None)
        assert caught.value.args == (143,)
        assert caught.value.__cause__ is error
        assert len(attempts) == 1
        assert db.flush(timeout=10) is True
        assert db.query_inference_cadences(tag="test_v1", status="failed") == []

    def test_prune_off_by_default_keeps_stamps(self, stubbed_streaming):
        """#399: the None default resolves OFF — a default-configured run retains every
        stamp .npy so the fingerprint-scoped cache serves re-scores out of the box."""
        db, make_preprocessor = stubbed_streaming
        assert get_config().inference.prune_stamps is None  # default
        preprocessor = make_preprocessor()
        _run_streaming_csv_inference(preprocessor, strategy=None)
        for unit in preprocessor.units:
            assert os.path.exists(unit.npy_path)

    def test_explicit_prune_deletes_npy_keeps_metadata_and_sidecar(self, stubbed_streaming):
        """#302 (+#399 default flip): with --prune-stamps, after a successful pass every
        freshly-extracted stamp .npy is gone, the metadata .json stays, each candidate's
        snippet is sidecarred, and the manifest-driven resume still skips everything on
        the next pass without touching the missing .npy."""
        from aetherscan.candidate_figures import candidate_sidecar_path  # noqa: PLC0415

        db, make_preprocessor = stubbed_streaming
        get_config().inference.prune_stamps = True
        preprocessor = make_preprocessor()

        _run_streaming_csv_inference(preprocessor, strategy=None)

        for unit in preprocessor.units:
            assert not os.path.exists(unit.npy_path)  # pruned
            assert os.path.exists(DataPreprocessor.cadence_metadata_path(unit.npy_path))
            # The stub scores exactly one candidate per cadence (proba > 0.9)
            sidecar = candidate_sidecar_path(unit.npy_path)
            assert os.path.exists(sidecar)
            with np.load(sidecar) as loaded:
                assert loaded["snippet_indices"].tolist() == [3]
                assert loaded["stamps"].shape == (1, 6, 16, 8)

        # Resume rides the DB row, never the pruned .npy
        second = make_preprocessor()
        totals = _run_streaming_csv_inference(second, strategy=None)
        assert totals["n_skipped"] == 2
        assert second.processed_keys == []

    def test_no_prune_flag_keeps_all_stamps(self, stubbed_streaming):
        db, make_preprocessor = stubbed_streaming
        get_config().inference.prune_stamps = False
        preprocessor = make_preprocessor()
        _run_streaming_csv_inference(preprocessor, strategy=None)
        for unit in preprocessor.units:
            assert os.path.exists(unit.npy_path)

    def test_explicit_output_dir_defaults_prune_off(self, stubbed_streaming, tmp_path):
        """An operator-curated --preprocess-output-dir with the default (off) pruning is
        never destroyed — pruning stays OFF unless --prune-stamps is passed explicitly."""
        db, make_preprocessor = stubbed_streaming
        get_config().inference.preprocess_output_dir = str(tmp_path)
        preprocessor = make_preprocessor()
        _run_streaming_csv_inference(preprocessor, strategy=None)
        for unit in preprocessor.units:
            assert os.path.exists(unit.npy_path)

    def test_handed_cache_never_pruned(self, stubbed_streaming, monkeypatch):
        """Only freshly-extracted stamps are prunable: a cadence resumed from a
        pre-existing .npy (freshly_extracted=False) keeps its stamps even with pruning
        ON."""
        db, make_preprocessor = stubbed_streaming
        get_config().inference.prune_stamps = True
        preprocessor = make_preprocessor()
        original = preprocessor.process_pending_cadence

        def resume_like(unit):
            result = original(unit)
            result.freshly_extracted = False
            return result

        monkeypatch.setattr(preprocessor, "process_pending_cadence", resume_like)
        _run_streaming_csv_inference(preprocessor, strategy=None)
        for unit in preprocessor.units:
            assert os.path.exists(unit.npy_path)

    def test_resolve_prune_stamps_matrix(self):
        """#399: None resolves OFF regardless of the cache dir; explicit flags win."""
        config = get_config()
        config.inference.prune_stamps = None
        config.inference.preprocess_output_dir = None
        assert main._resolve_prune_stamps(config) is False  # default: keep stamps
        config.inference.preprocess_output_dir = "/some/dir"
        assert main._resolve_prune_stamps(config) is False
        config.inference.prune_stamps = True
        assert main._resolve_prune_stamps(config) is True  # explicit ON beats explicit dir
        config.inference.prune_stamps = True
        config.inference.preprocess_output_dir = None
        assert main._resolve_prune_stamps(config) is True  # explicit ON, default dir
        config.inference.prune_stamps = False
        assert main._resolve_prune_stamps(config) is False  # explicit OFF

    def test_prune_failure_keeps_stamps_and_run_continues(self, stubbed_streaming, monkeypatch):
        """Pruning is best-effort: a sidecar-write failure must keep the stamps and never
        fail the cadence or the pass."""
        db, make_preprocessor = stubbed_streaming

        def boom(npy_path, snippet_indices):
            raise OSError("simulated sidecar write failure")

        monkeypatch.setattr(main, "write_candidate_snippet_sidecar", boom)
        preprocessor = make_preprocessor()
        totals = _run_streaming_csv_inference(preprocessor, strategy=None)
        assert totals["n_cadences"] == 2
        for unit in preprocessor.units:
            assert os.path.exists(unit.npy_path)  # kept on failure

    @pytest.mark.parametrize("fail_manifest", [False, True])
    def test_prune_requires_atomic_cadence_commit(
        self, stubbed_streaming, monkeypatch, caplog, fail_manifest
    ):
        db, make_preprocessor = stubbed_streaming
        get_config().inference.prune_stamps = True
        preprocessor = make_preprocessor(keys=[("A", "1")])
        path = preprocessor.units[0].npy_path
        if fail_manifest:
            with db._get_connection() as conn:
                conn.execute("""
                    CREATE TRIGGER fail_inferred BEFORE INSERT ON inference_cadences
                    WHEN NEW.status = 'inferred'
                    BEGIN SELECT RAISE(ABORT, 'injected manifest failure'); END
                    """)

        observed = []

        def prune(cadence_result, results, collector):
            manifests = db.query_inference_cadences(npy_path=path, status="inferred")
            candidates = db.query_inference_result(npy_path=path)
            observed.append((len(manifests), len(candidates), results["n_candidates"]))
            os.unlink(cadence_result.npy_path)

        monkeypatch.setattr(main, "_prune_cadence_stamps", prune)
        if fail_manifest:
            with pytest.raises(RuntimeError, match=r"Inference stage failed for 1 cadence"):
                _run_streaming_csv_inference(preprocessor, strategy=None)
            assert "injected manifest failure" in caplog.text
            assert db.flush(timeout=5)
            assert observed == []
            assert os.path.exists(path)
            assert db.query_inference_cadences(npy_path=path, status="inferred") == []
            assert db.query_inference_result(npy_path=path, include_superseded=True) == []
        else:
            _run_streaming_csv_inference(preprocessor, strategy=None)
            assert observed == [(1, 1, 1)]
            assert not os.path.exists(path)

    def test_unknown_cadence_commit_exits_without_recording_failure_or_pruning(
        self, stubbed_streaming, monkeypatch, caplog
    ):
        db, make_preprocessor = stubbed_streaming
        config = get_config()
        config.inference.prune_stamps = True
        config.inference.max_retries = 2
        config.data.inference_files = ["test.csv"]
        preprocessor = make_preprocessor(keys=[("A", "1")])
        path = preprocessor.units[0].npy_path
        attempts = []

        def unknown_commit(rows, *, tag, npy_path):
            attempts.append(npy_path)
            raise main.DatabaseCommitOutcomeUnknownError("blocked commit")

        monkeypatch.setattr(db, "commit_inference_cadence", unknown_commit)
        monkeypatch.setattr(main, "setup_gpu_strategy", object)
        monkeypatch.setattr(main, "DataPreprocessor", lambda: preprocessor)
        monkeypatch.setattr(
            main, "_prune_cadence_stamps", lambda cadence, *_: os.unlink(cadence.npy_path)
        )
        with pytest.raises(SystemExit) as exc:
            main.inference_command()
        assert exc.value.code == 1
        assert attempts == [path]
        assert db.flush(timeout=5)
        assert db.query_inference_cadences(npy_path=path, status="failed") == []
        assert os.path.exists(path)
        assert "Commit outcome is unknown for cadence" in caplog.text

    @pytest.mark.parametrize(
        "error_type", [main.DatabaseWriteError, main.DatabaseCommitOutcomeUnknownError]
    )
    def test_prefetched_database_failure_exits_nonzero(
        self, stubbed_streaming, monkeypatch, caplog, error_type
    ):
        db, make_preprocessor = stubbed_streaming
        config = get_config()
        config.data.inference_files = ["test.csv"]
        config.inference.max_retries = 2
        preprocessor = make_preprocessor(keys=[("A", "1")])
        preprocessor.process_pending_cadence = types.MethodType(
            DataPreprocessor.process_pending_cadence, preprocessor
        )
        attempts = []

        def fail_cadence(group, npy_path, h5_file_stats=None):
            attempts.append(npy_path)
            raise error_type("database failed while recording stamps")

        # The stub cadence's observations do not exist; their pre-read statistics are not
        # what this test is about.
        monkeypatch.setattr(
            "aetherscan.preprocessing._observation_file_stats",
            lambda paths: [{"size": 1, "mtime": 0.0} for _ in paths],
        )
        monkeypatch.setattr(preprocessor, "_process_cadence", fail_cadence, raising=False)
        monkeypatch.setattr(main, "setup_gpu_strategy", object)
        monkeypatch.setattr(main, "DataPreprocessor", lambda: preprocessor)
        with (
            caplog.at_level(logging.INFO, logger="aetherscan.main"),
            pytest.raises(SystemExit) as exc,
        ):
            main.inference_command()
        assert exc.value.code == 1
        assert attempts == [preprocessor.units[0].npy_path]
        assert "Inference failed permanently: database failed while recording stamps" in caplog.text
        assert "no stamps produced" not in caplog.text
        assert db.query_inference_cadences() == []

    def test_prefetched_replaced_shutdown_does_not_record_a_refusal(
        self, stubbed_streaming, monkeypatch
    ):
        db, make_preprocessor = stubbed_streaming
        manager = init_manager()
        preprocessor = make_preprocessor(keys=[("A", "1")])
        preprocessor.process_pending_cadence = types.MethodType(
            DataPreprocessor.process_pending_cadence, preprocessor
        )
        error = RuntimeError("preprocessing unwind failed")

        def interrupted_cadence(group, npy_path, h5_file_stats=None):
            manager._signal_exit_status = 143
            raise error

        monkeypatch.setattr("aetherscan.preprocessing._observation_file_stats", lambda paths: [])
        monkeypatch.setattr(preprocessor, "_process_cadence", interrupted_cadence, raising=False)
        with pytest.raises(main.ShutdownRequested) as caught:
            _run_streaming_csv_inference(preprocessor, strategy=None)
        assert caught.value.__cause__ is error
        assert db.flush(timeout=10) is True
        assert db.query_inference_cadences() == []

    def test_prefetch_depth_2_completes_all_cadences(self, stubbed_streaming):
        """#298 N2 + #401: at depth 2 every cadence is inferred exactly once and the
        totals/manifest are complete — consumption order is completion order, so only
        the SET of inferred cadences is contractual, not their sequence."""
        db, make_preprocessor = stubbed_streaming
        get_config().inference.prefetch_depth = 2
        preprocessor = make_preprocessor(keys=[("A", "1"), ("B", "2"), ("C", "3"), ("D", "4")])

        totals = _run_streaming_csv_inference(preprocessor, strategy=None)

        assert totals["n_cadences"] == 4
        pipeline = _StubPipeline.instances[-1]
        assert sorted(pipeline.inferred_paths) == sorted(u.npy_path for u in preprocessor.units)
        assert db.flush(timeout=10) is True
        assert len(db.query_inference_cadences(tag="test_v1", status="inferred")) == 4

    def test_completion_order_consumes_fast_cadence_before_straggler(self, stubbed_streaming):
        """#401: with depth 2, a slow first cadence must NOT head-of-line-block the fast
        second one — the fast cadence is inferred while the straggler still preprocesses.
        (Under the old strict-catalog-order consumption this asserted the reverse.)"""
        import time as _time  # noqa: PLC0415

        db, make_preprocessor = stubbed_streaming
        get_config().inference.prefetch_depth = 2
        preprocessor = make_preprocessor(keys=[("SLOW", "1"), ("FAST", "2")])
        slow_path = preprocessor.units[0].npy_path
        original = preprocessor.process_pending_cadence

        def stalling(unit):
            if unit.npy_path == slow_path:
                _time.sleep(0.8)
            return original(unit)

        preprocessor.process_pending_cadence = stalling

        totals = _run_streaming_csv_inference(preprocessor, strategy=None)

        assert totals["n_cadences"] == 2
        pipeline = _StubPipeline.instances[-1]
        fast_path = preprocessor.units[1].npy_path
        assert pipeline.inferred_paths == [fast_path, slow_path]

    def test_prefetch_load_failure_falls_back_to_inference_thread(self, stubbed_streaming):
        """#298 I5-overlap: a prefetch-side load failure must not abort the pass one
        iteration later — the inference thread retries the load under its own per-cadence
        containment."""
        db, make_preprocessor = stubbed_streaming
        preprocessor = make_preprocessor()
        fail_once_path = preprocessor.units[0].npy_path
        original_load = preprocessor.load_inference_data
        failed: list[str] = []

        def flaky_load(filepath, parallel=True):
            if filepath == fail_once_path and fail_once_path not in failed:
                failed.append(fail_once_path)
                raise OSError("simulated transient read failure")
            return original_load(filepath, parallel=parallel)

        preprocessor.load_inference_data = flaky_load

        totals = _run_streaming_csv_inference(preprocessor, strategy=None)

        assert totals["n_cadences"] == 2
        assert failed == [fail_once_path]  # prefetch failed once, fallback succeeded
        assert db.flush(timeout=10) is True
        assert len(db.query_inference_cadences(tag="test_v1", status="inferred")) == 2

    def test_stale_inference_results_superseded_on_retry(self, stubbed_streaming):
        """Partial positives written by a dead attempt must be flagged before the re-run's
        rows land, so candidates can't double up."""
        db, make_preprocessor = stubbed_streaming
        preprocessor = make_preprocessor(keys=[("A", "1")])
        npy_path = preprocessor.units[0].npy_path

        # Simulate a dead attempt's partial write for this cadence under the same tag
        db.write_inference_result(npy_path, 0, 1, 0.999, tag="test_v1")
        assert db.flush(timeout=10) is True

        _run_streaming_csv_inference(preprocessor, strategy=None)
        assert db.flush(timeout=10) is True

        # Exactly the fresh attempt's candidate row is live (the stub writes one positive
        # per cadence at confidence 0.95): no double-up, and it wasn't swept up by the
        # supersede that retired the stale row
        live = db.query_inference_result(tag="test_v1", npy_path=npy_path)
        assert len(live) == 1
        assert live[0]["superseded"] == 0
        assert live[0]["confidence"] == pytest.approx(0.95)
        everything = db.query_inference_result(
            tag="test_v1", npy_path=npy_path, include_superseded=True
        )
        stale = [r for r in everything if r["superseded"] == 1]
        assert len(stale) == 1
        assert stale[0]["confidence"] == 0.999

    @pytest.mark.parametrize(
        ("status", "change", "retry"),
        [
            ("skipped_grid_mismatch", None, False),
            ("skipped_short_observation", None, False),
            ("skipped_unresolved_channelisation", None, False),
            ("skipped_invalid_observation", None, False),
            ("skipped_grid_mismatch", "fingerprint", True),
            ("skipped_preprocessing_error", None, True),
            ("skipped_short_observation", "size", True),
            ("skipped_short_observation", "mtime", True),
            ("skipped_short_observation", "missing_file", True),
            ("skipped_short_observation", "no_provenance", True),
        ],
    )
    def test_resume_respects_preprocessing_skip_reason_and_files(
        self, stubbed_streaming, tmp_path, caplog, status, change, retry
    ):
        db, make_preprocessor = stubbed_streaming
        preprocessor = make_preprocessor()
        unit = preprocessor.units[0]
        paths = [str(tmp_path / f"observation_{i}.h5") for i in range(6)]
        for path in paths:
            Path(path).write_bytes(b"observation")
        unit.group.h5_paths = paths
        provenance = {
            "h5_paths": paths,
            "h5_file_stats": [
                {"size": stat.st_size, "mtime": stat.st_mtime} for stat in map(os.stat, paths)
            ],
        }
        changed_path = Path(paths[-1])
        before = changed_path.stat()
        if change == "size":
            changed_path.write_bytes(b"observation data")
            os.utime(changed_path, ns=(before.st_atime_ns, before.st_mtime_ns))
        elif change == "mtime":
            os.utime(changed_path, (before.st_atime, before.st_mtime + 10))
        elif change == "missing_file":
            changed_path.unlink()
        config = get_config()
        fingerprint = inference_config_fingerprint(config.to_dict())
        db.write_inference_cadence(
            npy_path=unit.npy_path,
            status=status,
            tag=config.checkpoint.save_tag,
            config_fingerprint="older" if change == "fingerprint" else fingerprint,
            confidence_summary=None if change == "no_provenance" else provenance,
        )

        with caplog.at_level(logging.INFO, logger="aetherscan.main"):
            totals = _run_streaming_csv_inference(preprocessor, strategy=None)

        assert sorted(preprocessor.processed_keys) == (
            [("A", "1"), ("B", "2")] if retry else [("B", "2")]
        )
        assert totals["n_cadences"] == (2 if retry else 1)
        assert totals["n_skipped"] == 0
        assert totals["n_resumed_refusals"] == (0 if retry else 1)
        assert f"{0 if retry else 1} resumed refusals" in caplog.text

    def test_preprocessing_artifact_resume_skips_reprocessing(self, stubbed_streaming, tmp_path):
        """A cadence with a stamp .npy on disk resumes off it: the real
        DataPreprocessor.process_pending_cadence returns the stored stamp count without
        re-running energy detection. (Preprocessing-artifact resume only — the streaming
        loop's handoff of the resumed cadence to the inference stage is not exercised
        here.)"""
        db, make_preprocessor = stubbed_streaming
        stub = make_preprocessor(keys=[("A", "1")])
        unit = stub.units[0]
        stub.process_pending_cadence(unit)  # lay down .npy + metadata, no manifest row

        real = DataPreprocessor()
        result = real.process_pending_cadence(unit)
        assert result is not None
        assert result.n_hits == 4  # from the existing .npy, not a re-run

    def test_viz_collection_failure_never_fails_the_pass(self, stubbed_streaming, monkeypatch):
        """A collector bug must degrade the plots, not the science: cadences still complete
        (and resume) normally when record_processed / record_skipped raise."""
        db, make_preprocessor = stubbed_streaming
        get_config().inference.inference_viz_enabled = True

        class _ExplodingCollector:
            def __init__(self, *args, **kwargs):
                self.records: list = []

            def record_processed(self, *args, **kwargs):
                raise RuntimeError("simulated collector bug")

            def record_skipped(self, *args, **kwargs):
                raise RuntimeError("simulated collector bug")

        monkeypatch.setattr(main, "InferenceVizCollector", _ExplodingCollector)
        monkeypatch.setattr(main, "render_inference_visualizations", lambda *a, **k: None)

        totals = _run_streaming_csv_inference(make_preprocessor(), strategy=None)
        assert totals["n_cadences"] == 2  # record_processed raised for both; pass unaffected

        # Retry pass resumes both cadences off the manifest -> exercises the
        # record_skipped guard the same way
        totals = _run_streaming_csv_inference(make_preprocessor(), strategy=None)
        assert totals["n_skipped"] == 2


class TestLegacyTestFilesSupersede:
    @pytest.mark.parametrize("with_input_failure", [False, True])
    def test_rejected_legacy_result_fails_inference(
        self, stubbed_streaming, tmp_path, monkeypatch, caplog, with_input_failure
    ):
        database, _ = stubbed_streaming
        config = get_config()
        config.data.inference_files = None
        config.data.width_bin = 64
        config.data.downsample_factor = 8
        config.manager.n_processes = 1
        config.inference.max_retries = 1
        tag = "legacy_rejection"
        config.checkpoint.save_tag = tag
        stamp_file = tmp_path / "legacy.npy"
        np.save(stamp_file, np.ones((2, 6, 16, 8), dtype=np.float32))
        config.data.test_files = [str(stamp_file)]
        if with_input_failure:
            bad_file = tmp_path / "bad_width.npy"
            np.save(bad_file, np.ones((2, 6, 16, 7), dtype=np.float32))
            config.data.test_files.append(str(bad_file))

        def score(self, data, npy_path, **kwargs):
            database.write_inference_result(npy_path, 0, 1, 0.99, tag=tag)
            database.write_inference_result(npy_path, 1, 1, 0.98, target=[], tag=tag)
            return {"n_cadence_snippets": 2, "n_processed": 2, "n_candidates": 2}

        monkeypatch.setattr(main, "setup_gpu_strategy", object)
        monkeypatch.setattr(_StubPipeline, "run_inference", score)
        monkeypatch.setattr(main, "_post_benchmark_report", lambda tag: None)
        monkeypatch.setattr(main, "_post_perband_report", lambda tag: None)

        with pytest.raises(SystemExit) as exc:
            main.inference_command()

        assert exc.value.code == 1
        assert "Rejected 1 of the buffered rows for inference_results" in caplog.text
        assert f"Database flush failed for inference results from {stamp_file}" in caplog.text
        assert [row["snippet_index"] for row in database.query_inference_result(tag=tag)] == [0]

    def test_legacy_scores_stamp_file_with_mismatched_sidecar(self, stubbed_streaming, caplog):
        db, make_preprocessor = stubbed_streaming
        stub = make_preprocessor()
        cadences = [stub.process_pending_cadence(unit) for unit in stub.units]
        _write_long_frequency_sidecar(cadences[0].metadata_path)
        config = get_config()
        config.data.width_bin = 64
        config.data.downsample_factor = 8
        config.manager.n_processes = 1
        config.data.test_files = [cadence.npy_path for cadence in cadences]

        totals = main._run_legacy_test_files_inference(DataPreprocessor(), strategy=None)

        assert totals["n_candidates"] == 2
        assert db.flush(timeout=10)
        rows = db.query_inference_result(tag="test_v1")
        assert {row["npy_path"] for row in rows} == set(config.data.test_files)
        assert all(row["frequency_mhz"] is None for row in rows)
        assert any(
            record.levelno == logging.WARNING
            and cadences[0].metadata_path in record.getMessage()
            and "has 5 entries" in record.getMessage()
            and "has 4 rows" in record.getMessage()
            for record in caplog.records
        )

    @pytest.mark.parametrize("stage", ["load", "score"])
    @pytest.mark.parametrize("error_type", [RuntimeError, PermanentCadenceInferenceError])
    def test_replaced_shutdown_does_not_record_a_failed_file(
        self, stubbed_streaming, monkeypatch, stage, error_type
    ):
        # A signal's exception can be replaced by another on its way out of a file's load or
        # scoring. That file was interrupted, not failed: it is not recorded under either
        # failure class, and the loop does not go on to the next file.
        _, make_preprocessor = stubbed_streaming
        manager = init_manager()
        stub = make_preprocessor(keys=[("A", "1"), ("B", "2")])
        for unit in stub.units:
            stub.process_pending_cadence(unit)
        get_config().data.test_files = [unit.npy_path for unit in stub.units]
        error = error_type("unwind failed")
        attempts = []

        def interrupted(*args, **kwargs):
            attempts.append(args)
            manager._signal_exit_status = 143
            raise error

        if stage == "load":
            monkeypatch.setattr(stub, "load_inference_data", interrupted)
        else:
            monkeypatch.setattr(_StubPipeline, "run_inference", interrupted)
        permanent_failures: dict[str, str] = {}
        with pytest.raises(main.ShutdownRequested) as caught:
            main._run_legacy_test_files_inference(
                stub, strategy=None, permanent_failures=permanent_failures
            )
        assert caught.value.args == (143,)
        assert caught.value.__cause__ is error
        assert len(attempts) == 1
        assert permanent_failures == {}

    @pytest.mark.parametrize("n_files", [1, 2])
    def test_stale_rows_superseded_before_rerun(self, stubbed_streaming, n_files):
        """The legacy --test-files path must retire a dead attempt's partial positives
        before the re-run's rows land — one live set for the npy_path, no duplicates
        (mirrors _infer_cadence's supersede-on-retry step on the streaming path)."""
        db, make_preprocessor = stubbed_streaming
        stub = make_preprocessor(keys=[("A", "1"), ("B", "2")][:n_files])
        unit = stub.units[0]
        for test_unit in stub.units:
            stub.process_pending_cadence(test_unit)
        get_config().data.test_files = [test_unit.npy_path for test_unit in stub.units]

        # Simulate a dead attempt's partial write for this file under the same tag
        db.write_inference_result(unit.npy_path, 0, 1, 0.999, tag="test_v1")
        assert db.flush(timeout=10) is True

        Path(DataPreprocessor.cadence_metadata_path(unit.npy_path)).unlink()
        if n_files > 1:
            other_sidecar = Path(DataPreprocessor.cadence_metadata_path(stub.units[1].npy_path))
            metadata = json.loads(other_sidecar.read_text())
            metadata["stamp_starts"] = [10, 20, 30, 40]
            other_sidecar.write_text(json.dumps(metadata))

        results = main._run_legacy_test_files_inference(stub, strategy=None)
        assert results["n_candidates"] == n_files
        [pipeline] = _StubPipeline.instances
        assert pipeline.cadence_keys == [legacy_file_content_key(u.npy_path) for u in stub.units]
        assert pipeline.stamp_starts == [None, [10, 20, 30, 40]][:n_files]
        assert pipeline.finalized_paths == [[test_unit.npy_path for test_unit in stub.units]]

        assert db.flush(timeout=10) is True
        rows = db.query_inference_result(tag="test_v1")
        assert sorted((row["npy_path"], row["snippet_index"]) for row in rows) == [
            (test_unit.npy_path, 3) for test_unit in stub.units
        ]
        live = db.query_inference_result(tag="test_v1", npy_path=unit.npy_path)
        assert len(live) == 1  # exactly the fresh attempt's row survives un-superseded
        assert live[0]["superseded"] == 0
        assert live[0]["confidence"] == pytest.approx(0.95)
        everything = db.query_inference_result(
            tag="test_v1", npy_path=unit.npy_path, include_superseded=True
        )
        stale = [r for r in everything if r["superseded"] == 1]
        assert [r["confidence"] for r in stale] == [0.999]
        assert {row["stage"] for row in db.query_pipeline_stages(tag="test_v1")} == {
            f"inference.infer_file_{index:03d}{suffix}"
            for index in range(n_files)
            for suffix in ("", ".load_lognorm")
        }

    @pytest.mark.parametrize("legacy", [False, True])
    @pytest.mark.parametrize("bad_file", ["missing", "bad_width", "wrong_rank"])
    def test_load_failure_is_classified_and_reported(
        self, stubbed_streaming, monkeypatch, caplog, legacy, bad_file
    ):
        db, make_preprocessor = stubbed_streaming
        stub = make_preprocessor(keys=[("A", "1"), ("B", "2"), ("C", "3")])
        first, bad, last = stub.units
        config = get_config()
        config.data.width_bin = 64
        config.data.downsample_factor = 8
        config.manager.n_processes = 1
        config.inference.max_retries = 2
        config.inference.retry_delay = 0
        process = stub.process_pending_cadence

        def process_with_bad_file(unit):
            cadence = process(unit)
            if unit == bad:
                if bad_file == "missing":
                    Path(unit.npy_path).unlink()
                elif bad_file == "bad_width":
                    np.save(unit.npy_path, np.ones((4, 6, 16, 7), dtype=np.float32))
                else:
                    np.save(unit.npy_path, np.ones((6, 16, 8), dtype=np.float32))
            elif legacy and unit == last:
                # Legacy runs can mix downsampled and full-width stamp files.
                np.save(unit.npy_path, np.ones((4, 6, 16, 64), dtype=np.float32))
            return cadence

        load = DataPreprocessor().load_inference_data
        loads = []

        def record_load(filepath, parallel=True):
            loads.append(filepath)
            loaded = load(filepath, parallel=parallel)
            assert loaded.data.shape == (4, 6, 16, 8)
            return loaded

        if legacy:
            for unit in stub.units:
                process_with_bad_file(unit)
            config.data.test_files = [unit.npy_path for unit in stub.units]
            monkeypatch.setattr(
                DataPreprocessor,
                "load_inference_data",
                lambda self, filepath: record_load(filepath),
            )
        else:
            config.data.inference_files = ["catalog.csv"]
            monkeypatch.setattr(stub, "process_pending_cadence", process_with_bad_file)
            monkeypatch.setattr(stub, "load_inference_data", record_load)
            monkeypatch.setattr(main, "DataPreprocessor", lambda: stub)
        monkeypatch.setattr(main, "setup_gpu_strategy", object)
        reports = []
        monkeypatch.setattr(main, "_post_benchmark_report", reports.append)
        monkeypatch.setattr(main, "_post_perband_report", reports.append)

        with pytest.raises(SystemExit) as exc:
            main.inference_command()

        assert exc.value.code == 1
        permanent = bad_file != "missing"
        assert len(_StubPipeline.instances) == (1 if permanent else 2)
        assert loads.count(bad.npy_path) == (1 if permanent else (2 if legacy else 4))
        assert reports == ["test_v1", "test_v1"]
        assert db.flush(timeout=10)
        assert {row["npy_path"] for row in db.query_inference_result(tag="test_v1")} == {
            first.npy_path,
            last.npy_path,
        }
        reason = {
            "missing": "file not found",
            "bad_width": "stored width 7",
            "wrong_rank": "(6, 16, 8)",
        }[bad_file]
        final_error = caplog.records[-1].getMessage()
        assert ("Permanent failures" if permanent else "Transient failures") in final_error
        assert bad.npy_path in final_error and reason in final_error
        if legacy:
            kind = "permanent" if permanent else "transient"
            assert f"Test file {bad.npy_path}: {kind} load failure" in caplog.text
        else:
            failed_rows = db.query_inference_cadences(npy_path=bad.npy_path, status="failed")
            assert len(failed_rows) == (1 if permanent else 2)
            for row in failed_rows:
                failure = json.loads(row["confidence_summary"])["failure_reason"]
                assert bad.npy_path in failure and reason in failure

    @pytest.mark.parametrize("transient_stage", [None, "load", "scoring"])
    def test_permanent_test_file_failure_does_not_stop_or_retry_other_files(
        self, stubbed_streaming, monkeypatch, caplog, transient_stage
    ):
        db, make_preprocessor = stubbed_streaming
        keys = [("A", "1"), ("B", "2"), ("C", "3")]
        if transient_stage is not None:
            keys.append(("D", "4"))
        stub = make_preprocessor(keys=keys)
        cadences = [stub.process_pending_cadence(unit) for unit in stub.units]
        first, bad, *transient, last = cadences
        np.save(bad.npy_path, np.zeros((4, 6, 16, 8), dtype=np.float32))
        reason = "all 4 rows rejected by the load-time validity filter"
        config = get_config()
        config.data.width_bin = 64
        config.data.downsample_factor = 8
        config.manager.n_processes = 1
        config.data.test_files = [cadence.npy_path for cadence in cadences]
        config.inference.max_retries = 2
        config.inference.retry_delay = 0
        if transient_stage == "scoring":
            _StubPipeline._fail_paths = {transient[0].npy_path}
        load = DataPreprocessor.load_inference_data
        loaded_paths = []

        def record_load(self, filepath):
            loaded_paths.append(filepath)
            if transient_stage == "load" and filepath == transient[0].npy_path:
                raise OSError("simulated load failure")
            return load(self, filepath)

        score = _StubPipeline.run_inference

        def score_after_failures(self, data, npy_path, *args, **kwargs):
            if npy_path == last.npy_path and transient:
                assert any(
                    record.levelno == logging.ERROR
                    and f"transient {transient_stage} failure" in record.getMessage()
                    and transient[0].npy_path in record.getMessage()
                    for record in caplog.records
                )
            return score(self, data, npy_path, *args, **kwargs)

        monkeypatch.setattr(DataPreprocessor, "load_inference_data", record_load)
        monkeypatch.setattr(_StubPipeline, "run_inference", score_after_failures)
        monkeypatch.setattr(main, "setup_gpu_strategy", object)
        monkeypatch.setattr(main, "_post_benchmark_report", lambda tag: None)
        monkeypatch.setattr(main, "_post_perband_report", lambda tag: None)

        with pytest.raises(SystemExit) as exc:
            main.inference_command()
        assert exc.value.code == 1
        assert loaded_paths.count(bad.npy_path) == 1
        assert len(_StubPipeline.instances) == (2 if transient else 1)
        if transient:
            assert loaded_paths.count(transient[0].npy_path) == 2
        assert db.flush(timeout=10)
        assert {row["npy_path"] for row in db.query_inference_result(tag="test_v1")} == {
            first.npy_path,
            last.npy_path,
        }
        final_error = caplog.records[-1].getMessage()
        assert "Permanent failures" in final_error and bad.npy_path in final_error
        assert reason in final_error
        if transient:
            assert "Transient failures" in final_error and transient[0].npy_path in final_error
            detail = (
                "simulated load failure"
                if transient_stage == "load"
                else "simulated mid-cadence death"
            )
            assert detail in final_error

    @pytest.mark.parametrize("legacy", [False, True])
    def test_inference_with_no_work_fails_once(
        self, stubbed_streaming, monkeypatch, caplog, legacy
    ):
        _, make_preprocessor = stubbed_streaming
        stub = make_preprocessor(keys=[("A", "1")])
        calls = []
        config = get_config()
        config.inference.max_retries = 3
        config.inference.retry_delay = 0
        monkeypatch.setattr(main, "setup_gpu_strategy", object)
        if legacy:

            def never_score(*args, **kwargs):
                pytest.fail("Empty legacy configuration opened an inference pass")

            config.data.test_files = []
            monkeypatch.setattr(main, "_run_legacy_test_files_inference", never_score)
            reason = "nothing to load for inference"
        else:
            config.data.inference_files = ["catalog.csv"]

            def process_without_stamps(unit):
                calls.append(unit.npy_path)

            monkeypatch.setattr(stub, "process_pending_cadence", process_without_stamps)
            monkeypatch.setattr(main, "DataPreprocessor", lambda: stub)
            reason = "No cadence results produced by preprocessing"

        with pytest.raises(SystemExit) as exc:
            main.inference_command()
        assert exc.value.code == 1
        assert calls == ([] if legacy else [stub.units[0].npy_path])
        assert reason in caplog.records[-1].getMessage()

    def test_zero_attempts_reports_then_exits(self, initialized_runtime, monkeypatch, caplog):
        config = get_config()
        config.data.inference_files = ["catalog.csv"]
        config.inference.max_retries = 0
        config.checkpoint.save_tag = "zero_attempts"
        reports = []

        def never_score(*args, **kwargs):
            pytest.fail("Zero attempts must not open an inference pass")

        monkeypatch.setattr(main, "setup_gpu_strategy", object)
        monkeypatch.setattr(main, "_run_streaming_csv_inference", never_score)
        monkeypatch.setattr(main, "_post_benchmark_report", lambda tag: reports.append("benchmark"))
        monkeypatch.setattr(main, "_post_perband_report", lambda tag: reports.append("per-band"))
        caplog.set_level(logging.INFO, logger=main.__name__)

        with pytest.raises(SystemExit) as exc:
            main.inference_command()

        assert exc.value.code == 1
        assert "Inference completed successfully" not in caplog.text
        assert "Scoring totals unavailable" in caplog.text
        assert reports == ["benchmark", "per-band"]
        assert "No inference attempts were configured" in caplog.records[-1].getMessage()

    def test_all_legacy_files_permanently_failed_reports_once(
        self, stubbed_streaming, tmp_path, monkeypatch, caplog
    ):
        config = get_config()
        config.data.width_bin = 64
        config.data.downsample_factor = 8
        config.inference.max_retries = 3
        files = [tmp_path / "wrong_width.npy", tmp_path / "empty.npy"]
        np.save(files[0], np.ones((1, 6, 16, 7), dtype=np.float32))
        np.save(files[1], np.ones((0, 6, 16, 8), dtype=np.float32))
        config.data.test_files = [str(path) for path in files]
        reports = []
        monkeypatch.setattr(main, "setup_gpu_strategy", object)
        monkeypatch.setattr(main, "_post_benchmark_report", reports.append)
        monkeypatch.setattr(main, "_post_perband_report", reports.append)
        caplog.set_level(logging.INFO, logger=main.__name__)

        with pytest.raises(SystemExit) as exc:
            main.inference_command()

        assert exc.value.code == 1
        assert _StubPipeline.instances == []
        assert caplog.text.count("Inference attempt:") == 1
        assert reports == ["test_v1", "test_v1"]
        assert "Processed: 0" in caplog.text
        [final_error] = [r.message for r in caplog.records if "Permanent failures:" in r.message]
        assert "stored width 7" in final_error and str(files[0]) in final_error
        assert "no rows to score" in final_error and str(files[1]) in final_error


class TestPostBenchmarkReport:
    """End-of-run benchmark-report hook: flush -> render PNG -> Slack upload, fully guarded."""

    @pytest.fixture
    def slack_upload(self, monkeypatch):
        """Stub main.get_logger with a recording uploader; returns the recorded calls."""
        calls = []

        def upload(png_path, title=None, message=None, **kwargs):
            calls.append({"png_path": png_path, "title": title, "message": message})
            return True

        fake_logger = types.SimpleNamespace(upload_image_to_slack=upload)
        monkeypatch.setattr(main, "get_logger", lambda: fake_logger)
        return calls

    def _png_path(self, tag):
        return os.path.join(get_config().output_path, "plots", f"benchmark_report_{tag}.png")

    def test_renders_png_and_uploads(self, initialized_runtime, slack_upload):
        # The span is still sitting in the async DB write queue when the hook runs — the
        # hook's own db.flush() must drain it before the report tool reads the DB
        with stage_timer("train.load_backgrounds", tag="test_v1"):
            pass

        main._post_benchmark_report("test_v1")

        png_path = self._png_path("test_v1")
        assert os.path.exists(png_path)
        assert len(slack_upload) == 1
        assert slack_upload[0]["png_path"] == png_path
        assert "test_v1" in slack_upload[0]["title"]

    def test_disabled_by_config_skips_everything(self, initialized_runtime, slack_upload):
        get_config().monitor.benchmark_report_enabled = False
        with stage_timer("train.load_backgrounds", tag="test_v1"):
            pass

        main._post_benchmark_report("test_v1")

        assert slack_upload == []
        assert not os.path.exists(self._png_path("test_v1"))

    def test_no_stage_rows_skips_upload(self, initialized_runtime, slack_upload):
        main._post_benchmark_report("test_v1")
        assert slack_upload == []
        assert not os.path.exists(self._png_path("test_v1"))

    def test_exception_inside_hook_is_swallowed(self, initialized_runtime, monkeypatch):
        # Any blow-up inside the hook (here: resolving the Slack logger) must never
        # escape and fail an otherwise-finished run
        def boom():
            raise RuntimeError("boom")

        monkeypatch.setattr(main, "get_logger", boom)
        with stage_timer("train.load_backgrounds", tag="test_v1"):
            pass
        main._post_benchmark_report("test_v1")  # must not raise

    def test_system_exit_from_report_tool_is_swallowed(self, monkeypatch, tmp_path):
        # A DB file predating the benchmarking schema (no pipeline_stages table) makes the
        # report tool's load_rows raise SystemExit — which is NOT an Exception subclass,
        # so the hook must swallow it explicitly rather than kill the run
        legacy_db = tmp_path / "legacy.db"
        sqlite3.connect(str(legacy_db)).close()
        fake_db = types.SimpleNamespace(db_path=str(legacy_db), flush=lambda timeout=None: True)
        monkeypatch.setattr(main, "get_db", lambda: fake_db)
        main._post_benchmark_report("test_v1")  # must not raise

    def test_missing_report_script_skips_without_raising(
        self, initialized_runtime, slack_upload, monkeypatch
    ):
        # A pip-installed package without the repo checkout alongside has no utils/
        # directory next to src/aetherscan — the report_path.exists() guard must skip
        # gracefully (warn + return) rather than blow up on the missing file.
        monkeypatch.setattr(main.Path, "exists", lambda self: False)
        with stage_timer("train.load_backgrounds", tag="test_v1"):
            pass
        main._post_benchmark_report("test_v1")  # must not raise
        assert slack_upload == []


class TestPrefetchRamPreflight:
    """#408: catalog-derived RAM preflight — warn, never clamp. The estimate keys on the
    bands actually present in the pending catalog, so an X-band-only catalog stays quiet
    where a C-band one warns on the same small host."""

    def _units(self, bands, group_by_cols=None):
        cols = group_by_cols or ["Target", "Session", "Band", "Cadence ID", "Frequency"]
        band_slot = next((i for i, c in enumerate(cols) if c.strip().lower() == "band"), None)
        units = []
        for i, band in enumerate(bands):
            key = [f"T{i}", "S1", "?", str(i), "1400"][: len(cols)]
            if band_slot is not None:
                key[band_slot] = band
            group = CadenceGroup(
                key=tuple(key),
                h5_paths=[f"/x/{i}_{j}.h5" for j in range(6)],
                csv_path="catalog.csv",
                expected_obs=6,
                is_valid=True,
            )
            units.append(PendingCadence(group=group, npy_path=f"/x/{i}.npy", index=i + 1))
        return units, cols

    def test_c_band_catalog_warns_on_small_host_with_suggestion(self):
        units, cols = self._units(["C", "X"])
        # depth 4 -> 5 in-flight x 65 GB = 325 GB > 90% of 288 GB
        message = main._prefetch_ram_preflight(units, cols, depth=4, total_ram_gb=288.0)
        assert message is not None
        assert "325 GB" in message
        assert "driven by band C" in message
        # 0.9 * 288 // 65 = 3 -> suggested depth 2 (3 in-flight fit the budget)
        assert "--prefetch-depth 2" in message

    def test_x_band_only_catalog_quiet_on_same_host(self):
        units, cols = self._units(["X", "X", "X"])
        # 5 in-flight x 8 GB = 40 GB, far under the budget
        assert main._prefetch_ram_preflight(units, cols, depth=4, total_ram_gb=288.0) is None

    def test_lowercase_band_column_matches(self):
        # Group-by column names are user-supplied CSV headers; the lookup must be
        # case-insensitive like derive_cadence_provenance (review note) — a catalog
        # headed 'band' must NOT fall to the conservative unknown-band branch
        units, cols = self._units(
            ["X"], group_by_cols=["Target", "Session", "band", "Cadence ID", "Frequency"]
        )
        assert main._prefetch_ram_preflight(units, cols, depth=4, total_ram_gb=288.0) is None

    def test_large_host_quiet_even_for_c_band(self):
        units, cols = self._units(["C"])
        # blpc3-scale: 325 GB < 0.9 * 503 GB
        assert main._prefetch_ram_preflight(units, cols, depth=4, total_ram_gb=503.0) is None

    def test_unknown_band_and_missing_band_column_are_conservative(self):
        units, cols = self._units(["Q"])  # not in the table -> C-band worst case
        assert main._prefetch_ram_preflight(units, cols, depth=4, total_ram_gb=288.0) is not None
        # No band group-by column at all -> conservative too
        units2, no_band_cols = self._units(["X"], group_by_cols=["Target", "Session", "Cadence ID"])
        assert (
            main._prefetch_ram_preflight(units2, no_band_cols, depth=4, total_ram_gb=288.0)
            is not None
        )

    def test_empty_pending_and_degenerate_inputs_return_none(self):
        units, cols = self._units(["C"])
        assert main._prefetch_ram_preflight([], cols, depth=4, total_ram_gb=288.0) is None
        assert main._prefetch_ram_preflight(units, cols, depth=0, total_ram_gb=288.0) is None
        assert main._prefetch_ram_preflight(units, cols, depth=4, total_ram_gb=0.0) is None

    def test_no_step_down_edge_says_so_instead_of_suggesting_current_depth(self):
        units, cols = self._units(["C"])
        # 65 GB host: even depth 1 (2 in-flight = 130 GB) exceeds the budget; the old
        # floor would have "suggested" the depth the user is already at (review note) —
        # the honest message is that no depth fits
        message = main._prefetch_ram_preflight(units, cols, depth=1, total_ram_gb=65.0)
        assert message is not None
        assert "no --prefetch-depth fits" in message
        assert "consider --prefetch-depth" not in message

    def test_nothing_fits_at_depth_ge_2_does_not_suggest_a_rejected_depth(self):
        # Second-pass review catch: on a 100 GB host at depth 4 the budget holds exactly
        # one in-flight cadence (90 // 65 = 1, raw candidate 0) — the pre-fix clamp lifted
        # 0 to 1 and recommended a depth whose own worst case (2 x 65 = 130 GB) the
        # arithmetic rejects. The unclamped test must fall through to the honest branch.
        units, cols = self._units(["C"])
        message = main._prefetch_ram_preflight(units, cols, depth=4, total_ram_gb=100.0)
        assert message is not None
        assert "no --prefetch-depth fits" in message
        assert "consider --prefetch-depth" not in message

    def test_unknown_band_message_names_the_assumption_not_a_question_mark(self):
        # Catalogs grouped without a band column must not render "driven by band ? of ?"
        units, no_band_cols = self._units(["X"], group_by_cols=["Target", "Session", "Cadence ID"])
        message = main._prefetch_ram_preflight(units, no_band_cols, depth=4, total_ram_gb=288.0)
        assert message is not None
        assert "unknown-band worst case" in message
        assert "band ? of" not in message

    def test_call_site_wiring_logs_warning_through_streaming_loop(
        self, stubbed_streaming, monkeypatch, caplog
    ):
        """The whole preflight call is exception-guarded, so a wiring regression (argument
        order, units) would silently degrade to an INFO line — pin the happy path end to
        end: a small-host run through _run_streaming_csv_inference must emit the WARNING
        (the stub cadences' 2-tuple keys have no band slot -> conservative branch)."""
        import psutil  # noqa: PLC0415

        db, make_preprocessor = stubbed_streaming
        fake = types.SimpleNamespace(total=int(100e9))  # 100 GB host, C worst case
        monkeypatch.setattr(psutil, "virtual_memory", lambda: fake)
        preprocessor = make_preprocessor()
        with caplog.at_level(logging.WARNING, logger="aetherscan.main"):
            _run_streaming_csv_inference(preprocessor, strategy=None)
        assert any("RAM preflight" in record.message for record in caplog.records)


def test_undecodable_legacy_sidecar_is_a_permanent_failure(tmp_path):
    # With content keys the sidecar decides a stamp's random draws, so a sidecar that cannot
    # be read must fail its file loudly instead of silently changing the keys. Bytes that are
    # not valid UTF-8 raise UnicodeDecodeError, a ValueError that is not a JSONDecodeError.
    stamps = tmp_path / "stamps.npy"
    stamps.touch()
    sidecar = Path(DataPreprocessor.cadence_metadata_path(str(stamps)))
    sidecar.write_bytes(b"\xff\xfe{not json")
    with pytest.raises(PermanentCadenceInferenceError, match="Could not read test file stamp"):
        main._legacy_test_file_stamp_starts(str(stamps), 4)


class TestReviewUnseeded:
    def test_unseeded_full_resume_skips(self, stubbed_streaming):
        db, make_preprocessor = stubbed_streaming
        get_config().reproducibility.seed = None
        _run_streaming_csv_inference(make_preprocessor(), strategy=None)
        assert db.flush(timeout=10)
        second = make_preprocessor()
        totals = _run_streaming_csv_inference(second, strategy=None)
        assert totals["n_skipped"] == 2, totals

    def test_unseeded_subset_resume_allowed(self, stubbed_streaming):
        db, make_preprocessor = stubbed_streaming
        get_config().reproducibility.seed = None
        _run_streaming_csv_inference(make_preprocessor(), strategy=None)
        assert db.flush(timeout=10)
        totals = _run_streaming_csv_inference(make_preprocessor(keys=[("A", "1")]), strategy=None)
        assert totals["n_skipped"] == 1


@pytest.mark.parametrize(
    ("saved_rule", "cli_rule", "draws"), [("mc_mean", "deterministic", 0), (None, "mc_mean", 32)]
)
def test_startup_cli_decision_score_overrides_saved_rule(
    tmp_path, monkeypatch, caplog, saved_rule, cli_rule, draws
):
    encoder, forest, saved = [
        tmp_path / name for name in ("encoder.keras", "rf.joblib", "cfg.json")
    ]
    encoder.touch()
    forest.touch()
    stamps = tmp_path / "stamps.npy"
    np.save(stamps, np.ones((1, 6, 16, 8), dtype=np.float32))
    settings = {"decision_score": saved_rule} if saved_rule is not None else {}
    saved.write_text(json.dumps({"inference": settings}))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "aetherscan",
            "inference",
            "--test-files",
            str(stamps),
            "--encoder-path",
            str(encoder),
            "--rf-path",
            str(forest),
            "--config-path",
            str(saved),
            "--decision-score",
            cli_rule,
            "--mc-draws",
            str(draws),
        ],
    )
    for hook in (
        "load_dotenv",
        "init_logger",
        "init_manager",
        "register_logger",
        "init_db",
        "init_monitor",
        "launch_dashboard",
        "enforce_tag_guards",
        "get_manager",
    ):
        monkeypatch.setattr(main, hook, lambda *args, **kwargs: None)
    started = []
    monkeypatch.setattr(main, "inference_command", lambda: started.append(get_config().inference))

    with caplog.at_level(logging.INFO):
        main.main()

    [settings] = started
    assert settings.decision_score == cli_rule
    assert settings.mc_draws == draws
    assert "Saved config loaded" in caplog.text
    assert "Pass --decision-score mc_mean" not in caplog.text


@pytest.mark.parametrize("has_sidecar", [False, True])
def test_legacy_warns_once_when_stamp_keys_are_row_positions(tmp_path, caplog, has_sidecar):
    path = str(tmp_path / "legacy.npy")
    if has_sidecar:
        Path(DataPreprocessor.cadence_metadata_path(path)).write_text("{}")
    with caplog.at_level(logging.WARNING, logger="aetherscan.main"):
        assert main._legacy_test_file_stamp_starts(path, 4) is None
    assert (
        sum(
            path in r.message and "Stamp keys are row positions" in r.message
            for r in caplog.records
        )
        == 1
    )


@pytest.fixture(params=[1, 2], ids=["sequential", "pooled"])
def tile_streaming(
    streaming_reference_snapshot, monkeypatch, make_h5_observation, make_inference_csv, request
):
    db, _, strategy = streaming_reference_snapshot
    config = get_config()
    config.manager.n_processes = request.param
    manager = get_manager()
    if manager is None:
        raise ValueError("get_manager() returned None")
    fake = None
    if request.param == 2:
        fake = install_inline_tile_pool(monkeypatch, manager)
    else:
        for name in ("create_pool", "create_shared_memory"):
            monkeypatch.setattr(manager, name, Mock(side_effect=AssertionError(name)))
    config.data.inference_files = ["tiles.csv"]
    config.inference.proposal = "tile_grid"
    config.inference.overlap_search = False
    config.inference.coarse_channel_width = 4096
    config.inference.prefetch_depth = 1
    config.inference.per_replica_batch_size = 2
    monkeypatch.setattr(main, "InferencePipeline", InferencePipeline)
    monkeypatch.setattr(tile_grid, "TILE_BLOCK_BYTES", 2 * 196608)

    def scores(config, model, calibrator, mean, logvar, identities):
        indices = identities[:, 1] // 4096
        candidates = (indices % 3 == 0) & (config.inference.classification_threshold < 1)
        proba = (indices + 1) / 10
        return inference.StampScores(proba, proba, candidates, proba, proba, proba, candidates)

    def encode(pipeline, data, *, quiet):
        # Every block of a tile cadence asks the encoder for its progress line at DEBUG.
        assert quiet is True
        means = data[:, 0, 0, 0].repeat(pipeline.num_observations).reshape(-1, 1)
        return means, np.full_like(means, -1)

    monkeypatch.setattr(InferencePipeline, "_distributed_encode", encode)
    monkeypatch.setattr(inference, "score_stamps", scores)

    def make_preprocessor(targets=("A",), *, n_chans=6 * 4096):
        groups = []
        for target in targets:
            paths = [
                str(make_h5_observation(f"{target}-{i}.h5", n_chans=n_chans)) for i in range(6)
            ]
            fields = [target, "session", "L", "1", "8421"]
            groups.append(
                (dict(zip(config.inference.cadence_group_by_cols, fields, strict=True)), paths)
            )
        make_inference_csv("tiles.csv", groups)
        return DataPreprocessor()

    reader = None

    def infer_tile(pipeline, *args):
        nonlocal reader
        if fake is not None and reader is None:
            step = strategy.num_replicas_in_sync * config.inference.per_replica_batch_size
            reader = tile_reader.TileBlockReader(config, tile_grid.block_tile_count(config, step))
        return main._infer_tile_cadence(pipeline, *args, reader=reader)

    yield db, strategy, make_preprocessor, infer_tile, fake
    if reader is not None:
        reader.close()


def _invalidate_tiles(unit, indices):
    with h5py.File(unit.group.h5_paths[0], "r+") as handle:
        for index in indices:
            start = 4096 * index
            handle["data"][0, 0, start : start + 8] = -1


_TILE_STAGE_NAMES = (
    "read_tiles",
    "normalize_tiles",
    "wait_tiles",
    "encode",
    "rf",
    "reference_cloud_snapshot",
    "db_write",
)


# Whole blocks without a valid tile (first, middle, last), and blocks that keep one valid
# tile: the candidate tile 3 is then the first valid row of its block but its second tile.
@pytest.mark.parametrize("invalid", [(), (0, 1), (2, 3), (4, 5), (2,), (0, 5), (1, 2, 4)])
@pytest.mark.parametrize("keep_candidates", [True, False])
def test_infer_tile_cadence(tile_streaming, monkeypatch, invalid, keep_candidates):
    db, strategy, make_preprocessor, infer_tile, fake = tile_streaming
    config = get_config()
    if not keep_candidates:
        config.inference.classification_threshold = 1
    preprocessor = make_preprocessor()
    [unit] = preprocessor.plan_cadences()
    _invalidate_tiles(unit, invalid)
    cadence = preprocessor.process_pending_cadence(unit)
    fingerprint = inference_config_fingerprint(config.to_dict())
    pipeline = InferencePipeline(strategy=strategy)
    recorder = Mock()
    run = pipeline.run_inference
    scores = []

    def capture_score(**kwargs):
        if fake is not None:
            shared = any(
                np.shares_memory(kwargs["data"], slot) for slot in tile_reader._TILE_NORMALIZED
            )
            assert shared == (len(kwargs["data"]) == 2)
        scores.append({**kwargs, "data": kwargs["data"].copy()})
        return run(**kwargs)

    recorder.attach_mock(Mock(side_effect=capture_score), "score")
    recorder.attach_mock(Mock(wraps=pipeline.complete_split_cadence), "complete")
    recorder.attach_mock(Mock(wraps=main.write_candidate_snippets), "pixels")
    recorder.attach_mock(Mock(wraps=db.commit_inference_cadence), "commit")
    monkeypatch.setattr(pipeline, "run_inference", recorder.score)
    monkeypatch.setattr(pipeline, "complete_split_cadence", recorder.complete)
    monkeypatch.setattr(main, "write_candidate_snippets", recorder.pixels)
    monkeypatch.setattr(db, "commit_inference_cadence", recorder.commit)

    result = infer_tile(pipeline, unit, cadence, fingerprint)

    expected_indices = [i for i in range(6) if i not in invalid]
    starts = np.arange(6, dtype=np.int64) * 4096
    assert recorder.score.call_count == len({index // 2 for index in expected_indices})
    calls = scores
    assert [name for name, _, _ in recorder.mock_calls] == (
        ["score"] * len(calls) + ["complete"] + (["pixels"] if keep_candidates else []) + ["commit"]
    )
    assert recorder.complete.call_args.args == (cadence_content_key(cadence.h5_paths),)
    assert "stage_totals" in recorder.complete.call_args.kwargs
    ctx = location_probe.ProbeContext(
        cadence.h5_paths,
        location_probe.resolve_geometry(cadence.h5_paths, config),
        config,
        lambda power: power,
        "spline",
        location_probe.resolve_data_dtypes(cadence.h5_paths),
    )
    for block in calls:
        assert block["n_file_rows"] == 6
        assert block["completes_cadence"] is False and block["quiet"] is True
        indices = block["snippet_indices"]
        assert indices.dtype == np.int64
        assert isinstance(block["stamp_starts"], np.ndarray)
        assert block["stamp_starts"].dtype == np.int64
        np.testing.assert_array_equal(block["stamp_starts"], starts)
        assert block["stamp_starts"] is calls[0]["stamp_starts"]
        assert block["write_buffer"] is calls[0]["write_buffer"]
        for actual, index in zip(block["data"], indices, strict=True):
            start = int(starts[index])
            expected = location_probe.prepare_stamp(ctx, start, start + 4096)
            np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))

    np.testing.assert_array_equal(
        np.concatenate([b["snippet_indices"] for b in calls]), expected_indices
    )
    np.testing.assert_array_equal(result["snippet_indices"], expected_indices)
    for key in ("proba_true", "screening_probas", "mc_mean", "mc_std"):
        np.testing.assert_array_equal(result[key], (np.asarray(expected_indices) + 1) / 10)
    np.testing.assert_array_equal(
        result["latents"],
        np.concatenate([b["data"][:, 0, 0, 0].repeat(6).reshape(-1, 1) for b in calls]),
    )
    expected_candidates = [i for i in expected_indices if i % 3 == 0] if keep_candidates else []
    assert result["n_candidates"] == len(expected_candidates)
    np.testing.assert_array_equal(
        result["predictions"], np.isin(expected_indices, expected_candidates)
    )
    path = Path(candidate_sidecar_path(cadence.npy_path))
    if keep_candidates:
        with np.load(path) as sidecar:
            np.testing.assert_array_equal(sidecar["snippet_indices"], expected_candidates)
            assert sidecar["snippet_indices"].dtype == np.int64
            assert sidecar["stamps"].dtype == np.float32
            raw = tile_grid.read_tile_block(ctx, starts[expected_candidates])
            np.testing.assert_array_equal(sidecar["stamps"].view(np.uint32), raw.view(np.uint32))
        display = load_display_cadence(
            cadence.npy_path, expected_candidates[0], config.data.normalization
        )
        first_start = int(starts[expected_candidates[0]])
        np.testing.assert_array_equal(
            display, location_probe.prepare_stamp(ctx, first_start, first_start + 4096)
        )
    else:
        assert not path.exists()
    assert not Path(cadence.npy_path).exists()
    [row] = db.query_inference_cadences(tag="test_v1", status="inferred")
    assert (
        row["n_stamps"]
        == result["n_processed"]
        == result["n_cadence_snippets"]
        == len(expected_indices)
    )
    summary = json.loads(row["confidence_summary"])
    assert summary["n_load_rejected"] == len(invalid)
    assert summary["n_tiles"] == 6 and summary["proposal"] == "tile_grid"
    assert not {"receiver_band", "n_grid_tiles", "n_skipped_tiles"}.intersection(summary)
    if invalid:
        ranges = summary["rejected_tile_ranges"]
        assert tuple(index for first, last in ranges for index in range(first, last + 1)) == invalid
        assert all(right[0] > left[1] + 1 for left, right in zip(ranges, ranges[1:], strict=False))
    else:
        assert "rejected_tile_ranges" not in summary
    prefix = f"inference.infer_cadence_{unit.index:03d}"
    assert db.flush()
    stages = db.query_pipeline_stages(tag="test_v1")
    [parent] = [stage for stage in stages if stage["stage"] == prefix]
    for name in _TILE_STAGE_NAMES:
        [stage] = [stage for stage in stages if stage["stage"] == f"{prefix}.{name}"]
        assert stage["start_time"] <= stage["end_time"]
        assert stage["start_time"] == parent["start_time"]
        metadata = {"blocks": 3, "accumulated": True}
        if fake is not None and name in ("read_tiles", "normalize_tiles"):
            metadata["worker_time"] = True
        assert json.loads(stage["metadata"]) == metadata
        if name == "wait_tiles" and fake is None:
            assert stage["start_time"] == stage["end_time"]


@pytest.fixture
def receiver_region_cadence(tile_streaming):
    _, _, make_preprocessor, _, _ = tile_streaming
    config = get_config()
    config.inference.skip_receiver_regions = True
    preprocessor = make_preprocessor()
    [unit] = preprocessor.plan_cadences()
    for path in unit.group.h5_paths:
        with h5py.File(path, "r+") as handle:
            handle["data"].attrs.update(fch1=1148.0, foff=52 / 4096)
    return unit, preprocessor.process_pending_cadence(unit)


@pytest.mark.parametrize("rejected", [0, 2])
def test_tile_rejection_ranges_use_kept_indices(tile_streaming, rejected):
    db, strategy, make_preprocessor, infer_tile, _ = tile_streaming
    config = get_config()
    config.inference.skip_receiver_regions = True
    preprocessor = make_preprocessor(n_chans=5 * 4096)
    [unit] = preprocessor.plan_cadences()
    for path in unit.group.h5_paths:
        with h5py.File(path, "r+") as handle:
            handle["data"].attrs.update(fch1=1200.0, foff=52 / 4096)
    _invalidate_tiles(unit, [rejected + 2])
    cadence = preprocessor.process_pending_cadence(unit)
    assert cadence.n_hits == 3
    result = infer_tile(
        InferencePipeline(strategy=strategy),
        unit,
        cadence,
        inference_config_fingerprint(config.to_dict()),
    )
    assert result["snippet_indices"].tolist() == [i for i in range(3) if i != rejected]
    [row] = db.query_inference_cadences(tag="test_v1", status="inferred")
    summary = json.loads(row["confidence_summary"])
    assert summary["n_load_rejected"] == 1
    assert summary["rejected_tile_ranges"] == [[rejected, rejected]]


@pytest.mark.parametrize("skip", [False, True], ids=["full-grid", "kept-grid"])
@pytest.mark.parametrize("axis", ["nchans", "fch1", "foff"])
def test_tile_sidecar_geometry_must_match_planner(tile_streaming, monkeypatch, skip, axis):
    _, _, make_preprocessor, _, _ = tile_streaming
    config = get_config()
    config.inference.skip_receiver_regions = skip
    preprocessor = make_preprocessor()
    [unit] = preprocessor.plan_cadences()
    for path in unit.group.h5_paths:
        with h5py.File(path, "r+") as handle:
            handle["data"].attrs.update(fch1=1148.0, foff=52 / 4096)
    cadence = preprocessor.process_pending_cadence(unit)
    path = Path(cadence.metadata_path)
    metadata = json.loads(path.read_text())
    geometry = metadata["geometry"]
    geometry[axis] += {"nchans": 4096, "fch1": 52.0, "foff": 8 / 4096}[axis]
    nchans, fch1, foff = (geometry[key] for key in ("nchans", "fch1", "foff"))
    full = tile_grid.tile_starts(nchans, 4096, 4096)
    starts = tile_grid.searchable_starts(full, fch1, foff, 4096, "L") if skip else full
    if skip:
        metadata["receiver_regions"] = tile_grid.receiver_region_record(
            "L", len(full), len(full) - len(starts)
        )
    cadence.n_hits = metadata["n_tiles"] = len(starts)
    metadata["stamp_starts"] = starts.tolist()
    metadata["stamp_frequencies_mhz"] = (fch1 + foff * (starts + 2048)).tolist()
    path.write_text(json.dumps(metadata))
    build_grid = Mock(side_effect=AssertionError("built a grid from a corrupt sidecar"))
    monkeypatch.setattr(tile_grid, "tile_starts", build_grid)
    with pytest.raises(PermanentCadenceInferenceError, match="geometry does not match the planned"):
        main._load_cadence_provenance(cadence, cadence.n_hits, config, grid=True)
    build_grid.assert_not_called()


def test_tile_cadence_requires_planned_geometry(tile_streaming):
    _, _, make_preprocessor, _, _ = tile_streaming
    preprocessor = make_preprocessor()
    [unit] = preprocessor.plan_cadences()
    cadence = preprocessor.process_pending_cadence(unit)
    cadence.tile_geometry = None
    with pytest.raises(ValueError, match="missing its planned geometry"):
        main._load_cadence_provenance(cadence, cadence.n_hits, get_config(), grid=True)


def test_infer_tile_cadence_skips_receiver_regions(
    tile_streaming, receiver_region_cadence, monkeypatch, caplog
):
    db, strategy, _, infer_tile, fake = tile_streaming
    config = get_config()
    unit, cadence = receiver_region_cadence
    starts = 4096 * np.array([0, 3, 4, 5])
    expected_blocks = [[0], [12288, 16384], [20480]]
    pipeline = InferencePipeline(strategy=strategy)
    score = Mock(wraps=pipeline.run_inference)
    monkeypatch.setattr(pipeline, "run_inference", score)
    read = location_probe.HDF5LocationReader.read_span
    spans = []

    def read_span(self, paths, time_bins, start, end):
        spans.append((paths, start, end))
        return read(self, paths, time_bins, start, end)

    with monkeypatch.context() as spies, caplog.at_level(logging.INFO, logger=main.__name__):
        if fake is None:
            spies.setattr(location_probe.HDF5LocationReader, "read_span", read_span)
        result = infer_tile(pipeline, unit, cadence, inference_config_fingerprint(config.to_dict()))

    calls = [call.kwargs for call in score.call_args_list]
    np.testing.assert_array_equal(
        np.concatenate([c["stamp_starts"][c["snippet_indices"]] for c in calls]), starts
    )
    np.testing.assert_array_equal(np.concatenate([c["snippet_indices"] for c in calls]), range(4))
    np.testing.assert_array_equal(result["snippet_indices"], range(4))
    if fake is None:
        assert spans == [
            ([path], block[0], block[-1] + 4096)
            for block in expected_blocks
            for path in cadence.h5_paths
        ]
    else:
        reads = [
            (args[2], args[3].tolist())
            for fn, args in (task.args for task in fake.pool.apply_async.call_args_list)
            if fn is tile_reader._read_tile_file
        ]
        assert reads == [(path, block) for block in expected_blocks for path in cadence.h5_paths]
    assert "scoring 4 tiles in 3 block(s)" in caplog.text

    source = tile_grid.TileSource(
        cadence.h5_paths, config, location_probe.resolve_data_dtypes(cadence.h5_paths)
    )
    rows = db.query_inference_result(tag="test_v1")
    assert sorted(row["snippet_index"] for row in rows) == [0, 1]
    with np.load(candidate_sidecar_path(cadence.npy_path)) as sidecar:
        np.testing.assert_array_equal(sidecar["snippet_indices"], [0, 1])
        raw = np.concatenate([tile_grid.read_tile_block(source, starts[i : i + 1]) for i in (0, 1)])
        np.testing.assert_array_equal(sidecar["stamps"].view(np.uint32), raw.view(np.uint32))
    [row] = db.query_inference_cadences(tag="test_v1", status="inferred")
    summary = json.loads(row["confidence_summary"])
    assert summary["n_tiles"] == 4
    assert summary["receiver_band"] == "L"
    assert summary["n_grid_tiles"] == 6
    assert summary["n_skipped_tiles"] == 2


@pytest.mark.parametrize(
    ("field", "value"),
    [
        pytest.param("stamp_starts", [0, 1, 2, 3, 4, 5], id="full-grid"),
        pytest.param("stamp_starts", [0, 4, 5], id="missing-kept-tile"),
        pytest.param("stamp_starts", [0, 1, 3, 4, 5], id="added-skipped-tile"),
        pytest.param("receiver_regions", None, id="missing-receiver-record"),
        pytest.param("receiver_regions", [], id="receiver-not-an-object"),
        pytest.param("band", "S", id="wrong-band"),
        pytest.param("known_band", False, id="wrong-known-band"),
        pytest.param("known_band", 1, id="integer-known-band"),
        pytest.param("range_mhz", [1101, 1900], id="wrong-range"),
        pytest.param("notches_mhz", [], id="wrong-notches"),
        pytest.param("n_grid_tiles", 7, id="wrong-grid-count"),
        pytest.param("n_grid_tiles", 6.0, id="float-grid-count"),
        pytest.param("n_skipped_tiles", 1, id="wrong-skipped-count"),
        pytest.param("n_skipped_tiles", -1, id="negative-skipped-count"),
        pytest.param("n_skipped_tiles", 2.0, id="float-skipped-count"),
        pytest.param("n_skipped_tiles", True, id="bool-skipped-count"),
    ],
)
def test_tile_cadence_refuses_invalid_receiver_sidecar(
    tile_streaming, receiver_region_cadence, monkeypatch, field, value
):
    _, strategy, _, infer_tile, _ = tile_streaming
    unit, cadence = receiver_region_cadence
    path = Path(cadence.metadata_path)
    metadata = json.loads(path.read_text())
    if field == "stamp_starts":
        starts = [4096 * i for i in value]
        cadence.n_hits = metadata["n_tiles"] = len(starts)
        metadata[field] = starts
        geometry = metadata["geometry"]
        metadata["stamp_frequencies_mhz"] = [
            geometry["fch1"] + geometry["foff"] * (start + 2048) for start in starts
        ]
    elif field == "receiver_regions" and value is None:
        del metadata[field]
    elif field == "receiver_regions":
        metadata[field] = value
    else:
        metadata["receiver_regions"][field] = value
    path.write_text(json.dumps(metadata))
    grid = Mock(wraps=tile_grid.tile_starts)
    monkeypatch.setattr(tile_grid, "tile_starts", grid)
    pipeline = InferencePipeline(strategy=strategy)
    score = Mock(side_effect=AssertionError("scored"))
    monkeypatch.setattr(pipeline, "run_inference", score)
    invalid = "stamp_starts" if field == "stamp_starts" else "receiver_regions"
    with pytest.raises(
        PermanentCadenceInferenceError, match=f"sidecar .* is unusable \\({invalid}"
    ):
        infer_tile(pipeline, unit, cadence, "test fingerprint")
    if field == "n_grid_tiles":
        grid.assert_not_called()
    score.assert_not_called()


def test_infer_tile_cadence_with_overlapping_tiles(tile_streaming, monkeypatch, caplog):
    # The production default: tiles half a stamp width apart. A block is then a run of
    # tiles one grid step apart, not one stamp width apart.
    db, strategy, make_preprocessor, infer_tile, fake = tile_streaming
    config = get_config()
    config.inference.overlap_search = True
    assert tile_grid.tile_stride(config) == 2048
    preprocessor = make_preprocessor()
    [unit] = preprocessor.plan_cadences()
    cadence = preprocessor.process_pending_cadence(unit)
    starts = 2048 * np.arange(11)
    expected_blocks = [starts[i : i + 2].tolist() for i in range(0, 11, 2)]
    pipeline = InferencePipeline(strategy=strategy)
    score = Mock(wraps=pipeline.run_inference)
    monkeypatch.setattr(pipeline, "run_inference", score)
    read = location_probe.HDF5LocationReader.read_span
    spans = []

    def read_span(self, paths, time_bins, start, end):
        spans.append((paths, start, end))
        return read(self, paths, time_bins, start, end)

    with monkeypatch.context() as spies, caplog.at_level(logging.INFO, logger=main.__name__):
        if fake is None:
            spies.setattr(location_probe.HDF5LocationReader, "read_span", read_span)
        result = infer_tile(pipeline, unit, cadence, inference_config_fingerprint(config.to_dict()))

    assert "scoring 11 tiles in 6 block(s)" in caplog.text
    calls = [call.kwargs for call in score.call_args_list]
    np.testing.assert_array_equal(np.concatenate([c["snippet_indices"] for c in calls]), range(11))
    np.testing.assert_array_equal(calls[0]["stamp_starts"], starts)
    np.testing.assert_array_equal(result["snippet_indices"], range(11))
    if fake is None:
        assert spans == [
            ([path], block[0], block[-1] + 4096)
            for block in expected_blocks
            for path in cadence.h5_paths
        ]
    else:
        reads = [
            (args[2], args[3].tolist())
            for fn, args in (task.args for task in fake.pool.apply_async.call_args_list)
            if fn is tile_reader._read_tile_file
        ]
        assert reads == [(path, block) for block in expected_blocks for path in cadence.h5_paths]

    source = tile_grid.TileSource(
        cadence.h5_paths, config, location_probe.resolve_data_dtypes(cadence.h5_paths)
    )
    candidates = sorted(row["snippet_index"] for row in db.query_inference_result(tag="test_v1"))
    assert candidates
    with np.load(candidate_sidecar_path(cadence.npy_path)) as sidecar:
        np.testing.assert_array_equal(sidecar["snippet_indices"], candidates)
        raw = np.concatenate(
            [tile_grid.read_tile_block(source, starts[i : i + 1]) for i in candidates]
        )
        np.testing.assert_array_equal(sidecar["stamps"].view(np.uint32), raw.view(np.uint32))
    [row] = db.query_inference_cadences(tag="test_v1", status="inferred")
    assert json.loads(row["confidence_summary"])["n_tiles"] == 11


@pytest.mark.parametrize("failure", ["all_invalid", "scoring", "completion"])
def test_tile_cadence_failure_before_publication(tile_streaming, monkeypatch, failure):
    db, strategy, make_preprocessor, infer_tile, fake = tile_streaming
    preprocessor = make_preprocessor()
    [unit] = preprocessor.plan_cadences()
    pipeline = InferencePipeline(strategy=strategy)
    if failure == "all_invalid":
        _invalidate_tiles(unit, range(6))
    cadence = preprocessor.process_pending_cadence(unit)
    run = pipeline.run_inference
    score = Mock()
    complete = Mock(wraps=pipeline.complete_split_cadence)
    discard = Mock(wraps=pipeline.discard_open_cadence)

    def score_block(**kwargs):
        if failure == "scoring" and score.call_count == 2:
            raise RuntimeError("second block failed")
        return run(**kwargs)

    score.side_effect = score_block
    if failure == "completion":
        complete.side_effect = RuntimeError("completion failed")
    monkeypatch.setattr(pipeline, "run_inference", score)
    monkeypatch.setattr(pipeline, "complete_split_cadence", complete)
    monkeypatch.setattr(pipeline, "discard_open_cadence", discard)
    commit = Mock()
    monkeypatch.setattr(db, "commit_inference_cadence", commit)

    expected = {
        "all_invalid": (PermanentCadenceInferenceError, "all 6 tiles were rejected"),
        "scoring": (RuntimeError, "second block failed"),
        "completion": (RuntimeError, "completion failed"),
    }
    error, match = expected[failure]
    with pytest.raises(error, match=match):
        infer_tile(pipeline, unit, cadence, "test fingerprint")

    assert score.call_count == {"all_invalid": 0, "scoring": 2, "completion": 3}[failure]
    assert complete.call_count == int(failure == "completion")
    assert discard.call_count == int(failure != "all_invalid")
    commit.assert_not_called()
    assert not Path(candidate_sidecar_path(cadence.npy_path)).exists()
    assert pipeline._reference_reservoir.seen == 0


def test_tile_cadence_replays_after_pixel_file_failure(tile_streaming, monkeypatch):
    db, strategy, make_preprocessor, infer_tile, fake = tile_streaming
    preprocessor = make_preprocessor()
    [unit] = preprocessor.plan_cadences()
    cadence = preprocessor.process_pending_cadence(unit)
    pipeline = InferencePipeline(strategy=strategy)
    write = main.write_candidate_snippets
    attempt = Mock(side_effect=[OSError("disk full"), None])
    monkeypatch.setattr(
        main, "write_candidate_snippets", lambda *a, **kw: attempt() or write(*a, **kw)
    )
    discard = Mock(wraps=pipeline.discard_open_cadence)
    monkeypatch.setattr(pipeline, "discard_open_cadence", discard)
    fingerprint = inference_config_fingerprint(get_config().to_dict())
    with pytest.raises(OSError, match="disk full"):
        infer_tile(pipeline, unit, cadence, fingerprint)

    # The cadence was completed before the file was written: its coverage stays, nothing
    # is committed, and there is no pixel file yet.
    reservoir = pipeline._reference_reservoir
    before = reservoir.arrays()
    seen = reservoir.seen
    assert reservoir.covered == {cadence_content_key(cadence.h5_paths)}
    sidecar = Path(candidate_sidecar_path(cadence.npy_path))
    assert not sidecar.exists()
    assert not db.query_inference_cadences(tag="test_v1", status="inferred")

    result = infer_tile(pipeline, unit, cadence, fingerprint)
    assert result["n_candidates"] == 2 and sidecar.exists()
    [row] = db.query_inference_cadences(tag="test_v1", status="inferred")
    assert row["n_candidates"] == 2
    assert reservoir.seen == seen
    for actual, expected in zip(reservoir.arrays(), before, strict=True):
        np.testing.assert_array_equal(actual, expected)
    discard.assert_not_called()


def test_tile_cadence_refuses_buffers_sized_for_another_block(tile_streaming, monkeypatch):
    # The buffers are sized before the models are loaded; a pipeline that steps differently
    # must not read or score into them.
    _, strategy, make_preprocessor, _, _ = tile_streaming
    preprocessor = make_preprocessor()
    [unit] = preprocessor.plan_cadences()
    cadence = preprocessor.process_pending_cadence(unit)
    pipeline = InferencePipeline(strategy=strategy)
    score = Mock(side_effect=AssertionError("scored"))
    monkeypatch.setattr(pipeline, "run_inference", score)
    step = pipeline.num_replicas * pipeline.per_replica_inf_batch_size
    right = tile_grid.block_tile_count(get_config(), step)
    reader = Mock(block_tiles=right + step)
    with pytest.raises(RuntimeError, match=f"hold {right + step} tiles .* needs {right}"):
        main._infer_tile_cadence(pipeline, unit, cadence, "test fingerprint", reader=reader)
    score.assert_not_called()
    reader.submit.assert_not_called()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("stamp_starts", [-4096, 0, 4096, 8192, 12288, 16384]),
        ("stamp_starts", [0.5, 4096, 8192, 12288, 16384, 20480]),
        ("stamp_starts", [False, 4096, 8192, 12288, 16384, 20480]),
        ("n_tiles", 9),
        ("stamp_starts", [0, 4096]),
        ("stamp_starts", [0, 4096, 8192, 4096, 16384, 20480]),
        ("stamp_starts", [0, 4096, 4096, 12288, 16384, 20480]),
        ("stamp_starts", [0, 4096, 8192, 12284, 16380, 20476]),
        ("stamp_starts", [0, 4096, 8192, 12288, 16384, 24576]),
        ("geometry", None),
        ("geometry", []),
        ("geometry", {"nchans": 24576.0}),
        ("proposal", "energy_detection"),
        ("h5_paths", "reverse"),
        ("inference_config_fingerprint", "another run"),
        ("stamp_width", 2048),
        ("tile_stride", 2048),
        ("stamp_starts", [0, 8, 4096]),
        ("stamp_frequencies_mhz", None),
        ("stamp_frequencies_mhz", "invalid"),
        ("stamp_frequencies_mhz", [1.0]),
        ("stamp_frequencies_mhz", [0.0] * 6),
        ("stamp_frequencies_mhz", "one-ulp"),
        ("h5_file_identities", None),
        ("h5_file_identities", [[1, 2, 3]] * 5),
        ("h5_file_identities", [[1.0, 2, 3]] * 6),
        ("h5_file_identities", [[True, 2, 3]] * 6),
        ("receiver_regions", tile_grid.receiver_region_record("L", 6, 0)),
    ],
    ids=[
        "negative",
        "not-integers",
        "bool-start",
        "wrong-n-tiles",
        "too-few",
        "decreasing",
        "repeated",
        "wrong-phase",
        "past-band",
        "no-geometry",
        "malformed-geometry",
        "noninteger-nchans",
        "wrong-proposal",
        "reordered-paths",
        "wrong-fingerprint",
        "wrong-width",
        "wrong-stride",
        "wrong-grid",
        "missing-frequencies",
        "invalid-frequencies",
        "short-frequencies",
        "wrong-frequencies",
        "one-ulp-frequency",
        "missing-identities",
        "short-identities",
        "float-identities",
        "bool-identities",
        "unexpected-receiver-record",
    ],
)
def test_tile_cadence_refuses_an_unusable_grid_in_the_sidecar(
    tile_streaming, monkeypatch, field, value
):
    _, strategy, make_preprocessor, infer_tile, fake = tile_streaming
    wrong_grid = field == "stamp_starts" and value == [0, 8, 4096]
    if wrong_grid:
        get_config().inference.overlap_search = True
    preprocessor = make_preprocessor(n_chans=8192 if wrong_grid else 6 * 4096)
    [unit] = preprocessor.plan_cadences()
    cadence = preprocessor.process_pending_cadence(unit)
    path = Path(cadence.metadata_path)
    metadata = json.loads(path.read_text())
    if value is None:
        del metadata[field]
    elif field == "h5_paths":
        metadata[field].reverse()
    elif value == "one-ulp":
        # The comparison is exact: the planner's expression, to the last bit.
        metadata[field][0] = math.nextafter(metadata[field][0], math.inf)
    else:
        metadata[field] = value
    if wrong_grid:
        geometry = metadata["geometry"]
        metadata["stamp_frequencies_mhz"] = [
            geometry["fch1"] + geometry["foff"] * (start + 2048) for start in value
        ]
    path.write_text(json.dumps(metadata))
    pipeline = InferencePipeline(strategy=strategy)
    score = Mock(side_effect=AssertionError("scored"))
    monkeypatch.setattr(pipeline, "run_inference", score)
    with pytest.raises(
        PermanentCadenceInferenceError,
        match=r"tile sidecar .* is unusable .*A new run plans this cadence again",
    ):
        infer_tile(pipeline, unit, cadence, "test fingerprint")
    score.assert_not_called()


def test_tile_cadence_replays_after_commit_failure(tile_streaming, monkeypatch):
    db, strategy, make_preprocessor, infer_tile, fake = tile_streaming
    preprocessor = make_preprocessor()
    [unit] = preprocessor.plan_cadences()
    cadence = preprocessor.process_pending_cadence(unit)
    pipeline = InferencePipeline(strategy=strategy)
    commit = db.commit_inference_cadence
    attempt = Mock(side_effect=[False, True])
    monkeypatch.setattr(
        db, "commit_inference_cadence", lambda *a, **kw: attempt() and commit(*a, **kw)
    )
    discard = Mock(wraps=pipeline.discard_open_cadence)
    monkeypatch.setattr(pipeline, "discard_open_cadence", discard)
    fingerprint = inference_config_fingerprint(get_config().to_dict())
    with pytest.raises(RuntimeError, match="Database write failed"):
        infer_tile(pipeline, unit, cadence, fingerprint)

    reservoir = pipeline._reference_reservoir
    before = reservoir.arrays()
    assert reservoir.covered == {cadence_content_key(cadence.h5_paths)}
    seen = reservoir.seen
    state_path = Path(reservoir.snapshot_path)
    snapshot = state_path.read_bytes()
    sidecar = Path(candidate_sidecar_path(cadence.npy_path))
    pixels = sidecar.read_bytes()
    assert not db.query_inference_cadences(tag="test_v1", status="inferred")

    result = infer_tile(pipeline, unit, cadence, fingerprint)
    assert result["n_candidates"] == 2
    assert attempt.call_count == 2
    [row] = db.query_inference_cadences(tag="test_v1", status="inferred")
    assert row["n_candidates"] == 2
    assert reservoir.seen == seen
    assert reservoir.covered == {cadence_content_key(cadence.h5_paths)}
    for actual, expected in zip(reservoir.arrays(), before, strict=True):
        np.testing.assert_array_equal(actual, expected)
    assert state_path.read_bytes() == snapshot
    assert sidecar.read_bytes() == pixels
    discard.assert_not_called()


def test_tile_streaming_resume_and_changed_config_guard(tile_streaming, monkeypatch, caplog):
    db, strategy, make_preprocessor, infer_tile, fake = tile_streaming
    preprocessor = make_preprocessor(("A", "B"))
    for name in ("start_energy_detection_pool", "load_inference_data"):
        monkeypatch.setattr(preprocessor, name, Mock(side_effect=AssertionError(name)))
    for name in ("_prune_cadence_stamps", "_prefetch_ram_preflight"):
        monkeypatch.setattr(main, name, Mock(side_effect=AssertionError(name)))
    get_config().inference.prune_stamps = True
    caplog.set_level(logging.INFO)
    totals = _run_streaming_csv_inference(preprocessor, strategy)
    assert totals["n_cadences"] == 2 and totals["n_candidates"] == 4
    assert totals["n_skipped"] == 0
    rows = db.query_inference_cadences(tag="test_v1", status="inferred")
    assert len(rows) == 2
    for row in rows:
        assert row["n_stamps"] == 6
        assert not Path(row["npy_path"]).exists()
    candidates = db.query_inference_result(tag="test_v1", prediction=1)
    assert sorted(row["snippet_index"] for row in candidates) == [0, 0, 3, 3]
    for row in candidates:
        metadata = json.loads(Path(preprocessor.cadence_metadata_path(row["npy_path"])).read_text())
        center = metadata["header"]["fch1"] + metadata["header"]["foff"] * (
            row["snippet_index"] * 4096 + 2048
        )
        assert row["frequency_mhz"] == center
    assert sum("scoring 6 tiles in 3 block(s)" in message for message in caplog.messages) == 2
    assert "Running inference on " not in caplog.text
    assert "Running Random Forest classification" not in caplog.text
    assert "Prepared " not in caplog.text
    assert "Stamp-cache pruning does not apply" in caplog.text
    preprocessor.start_energy_detection_pool.assert_not_called()
    preprocessor.load_inference_data.assert_not_called()
    main._prefetch_ram_preflight.assert_not_called()
    main._prune_cadence_stamps.assert_not_called()

    monkeypatch.setattr(
        preprocessor, "process_pending_cadence", Mock(side_effect=AssertionError("resume"))
    )
    resumed = _run_streaming_csv_inference(preprocessor, strategy)
    assert resumed["n_skipped"] == 2 and resumed["n_candidates"] == 4
    preprocessor.process_pending_cadence.assert_not_called()

    get_config().inference.classification_threshold = 0.5
    with pytest.raises(NonRetryableInferenceError, match="new --save-tag"):
        _run_streaming_csv_inference(preprocessor, strategy)


def test_receiver_report_warns_again_when_a_tile_run_is_relaunched(tile_streaming, caplog):
    """The tile grid end to end: the real planner builds new units for each launch, real
    preprocessing refuses and marks them, and the relaunch does not resume the refusals
    (they are live, of the current configuration, and their file provenance matches)."""
    db, strategy, make_preprocessor, _, _ = tile_streaming
    config = get_config()
    config.inference.skip_receiver_regions = True
    tag = config.checkpoint.save_tag
    preprocessor = make_preprocessor(("A", "B"))
    for unit in preprocessor.plan_cadences():
        for path in unit.group.h5_paths:
            with h5py.File(path, "r+") as handle:
                # 2000 to 2312 MHz: wholly above the L receiver's range.
                handle["data"].attrs.update(fch1=2000.0, foff=52 / 4096)
    plans = []
    for launch in range(2):
        if launch:
            assert db.flush()
            for unit in plans[0]:
                [row] = db.query_inference_cadences(tag=tag, npy_path=unit.npy_path)
                assert row["status"] == "skipped_no_searchable_tiles"
                assert row["config_fingerprint"] == inference_config_fingerprint(config.to_dict())
                assert refusal_provenance_matches(unit.group.h5_paths, row["confidence_summary"])
        receiver_plan = []
        caplog.clear()
        with pytest.raises(NonRetryableInferenceError, match="No cadence results"):
            _run_streaming_csv_inference(preprocessor, strategy, receiver_plan=receiver_plan)
        plans.append(receiver_plan)
        assert [unit.skip_reason for unit in receiver_plan] == ["no_searchable_tiles"] * 2
        with caplog.at_level(logging.INFO, logger=main.__name__):
            main._log_receiver_skip_summary(config, receiver_plan)
        assert [
            (record.levelno, record.getMessage())
            for record in caplog.records
            if record.getMessage().startswith("Receiver regions")
        ] == [
            (
                logging.INFO,
                "Receiver regions, band 'L': 2 cadence(s), 2 left out entirely, no cadence scored",
            ),
            (
                logging.WARNING,
                "Receiver regions, band 'L': all 2 cadence(s) have no searchable frequency "
                "under this label. Check the catalogue's band column.",
            ),
        ]
    # The relaunch planned new units, and preprocessing examined each of them again.
    assert all(new is not old for new, old in zip(plans[1], plans[0], strict=True))


@pytest.mark.parametrize(
    ("skip", "original_band", "new_band", "refusal"),
    [
        pytest.param(
            True,
            "L",
            "S",
            "was scored under receiver band 'L' and the catalogue now gives 'S'",
            id="changed-band",
        ),
        pytest.param(True, "L", " l ", None, id="equivalent-band"),
        pytest.param(False, "L", "S", None, id="skipping-disabled"),
        pytest.param(True, None, None, None, id="unchanged-ragged-catalogue"),
        pytest.param(
            True,
            "None",
            None,
            "was scored under receiver band 'NONE' and the catalogue now gives ''",
            id="literal-none-to-missing",
        ),
        pytest.param(
            True,
            None,
            "None",
            "was scored under receiver band '' and the catalogue now gives 'NONE'",
            id="missing-to-literal-none",
        ),
    ],
)
def test_tile_retry_checks_recorded_receiver_band(
    tile_streaming, monkeypatch, skip, original_band, new_band, refusal
):
    db, strategy, make_preprocessor, _, fake = tile_streaming
    config = get_config()
    config.inference.skip_receiver_regions = skip
    preprocessor = make_preprocessor(("A", "B"))
    first, second = preprocessor.plan_cadences()
    for unit in (first, second):
        for path in unit.group.h5_paths:
            with h5py.File(path, "r+") as handle:
                handle["data"].attrs.update(fch1=1770.0, foff=52 / 4096)

    columns = config.inference.cadence_group_by_cols
    band_index = columns.index("Band")
    catalogue = Path(first.group.csv_path)

    def write_catalogue(first_band):
        with catalogue.open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(
                [
                    *(col for col in columns if col != "Band"),
                    config.inference.cadence_h5_path_col,
                    "Band",
                ]
            )
            for unit in (first, second):
                fields = [value for i, value in enumerate(unit.group.key) if i != band_index]
                band = first_band if unit is first else "L"
                for path in unit.group.h5_paths:
                    # Omit the trailing field entirely so DictReader returns None for it.
                    row = [*fields, path]
                    if band is not None:
                        row.append(band)
                    writer.writerow(row)

    write_catalogue(original_band)
    bad_path = second.group.h5_paths[0]
    fail_once = Mock(side_effect=OSError("transient tile read error"))
    if fake is None:
        read = tile_grid.read_tile_block

        def read_block(context, starts):
            if context.h5_paths[0] == bad_path and not fail_once.called:
                fail_once()
            return read(context, starts)

        monkeypatch.setattr(tile_grid, "read_tile_block", read_block)
    else:
        read_file = tile_reader._read_tile_file

        def read_one_file(slot, observation, path, starts, kwargs, dtype):
            if path == bad_path and not fail_once.called:
                fail_once()
            return read_file(slot, observation, path, starts, kwargs, dtype)

        monkeypatch.setattr(tile_reader, "_read_tile_file", read_one_file)

    with pytest.raises(InferencePassError, match="transient tile read error"):
        _run_streaming_csv_inference(preprocessor, strategy)
    fail_once.assert_called_once()
    assert db.flush()
    query = db.query_inference_cadences
    [completed] = query(tag="test_v1", status="inferred")
    assert completed["npy_path"] == first.npy_path
    assert completed["n_stamps"] == (3 if skip and original_band == "L" else 6)
    assert json.loads(completed["cadence_key"])[band_index] == str(original_band)
    [failed] = query(tag="test_v1", status="failed")
    assert failed["npy_path"] == second.npy_path
    rows_before = query(npy_path=first.npy_path, include_superseded=True)
    sidecar = Path(preprocessor.cadence_metadata_path(first.npy_path))
    sidecar_before = sidecar.read_bytes()
    if skip:
        applied_band = "" if original_band is None else original_band.upper()
        assert json.loads(completed["confidence_summary"])["receiver_band"] == applied_band
        assert json.loads(sidecar_before)["receiver_regions"]["band"] == applied_band

    if new_band != original_band:
        write_catalogue(new_band)

    process = Mock(wraps=preprocessor.process_pending_cadence)
    monkeypatch.setattr(preprocessor, "process_pending_cadence", process)
    if refusal:
        with pytest.raises(NonRetryableInferenceError, match=f"{refusal}.*new --save-tag") as error:
            _run_streaming_csv_inference(preprocessor, strategy)
        assert "Cadence ('A'," in str(error.value)
        process.assert_not_called()
        assert query(tag="test_v1", status="failed") == [failed]
        assert query(tag="test_v1", status="inferred") == [completed]
    else:
        totals = _run_streaming_csv_inference(preprocessor, strategy)
        assert totals["n_cadences"] == 2 and totals["n_skipped"] == 1
        assert process.call_count == 1 and process.call_args.args[0].npy_path == second.npy_path
        assert {row["npy_path"] for row in query(tag="test_v1", status="inferred")} == {
            first.npy_path,
            second.npy_path,
        }
    assert query(npy_path=first.npy_path, include_superseded=True) == rows_before
    assert sidecar.read_bytes() == sidecar_before


@pytest.mark.parametrize("tile_streaming", [1], ids=["sequential"], indirect=True)
@pytest.mark.parametrize(
    "summary",
    [None, "{", "[]", "{}", '{"receiver_band": 1}'],
    ids=["no-summary", "malformed-json", "not-an-object", "missing-band", "non-string-band"],
)
def test_tile_resume_refuses_unreadable_receiver_band(tile_streaming, monkeypatch, summary):
    db, strategy, make_preprocessor, _, _ = tile_streaming
    config = get_config()
    config.inference.skip_receiver_regions = True
    preprocessor = make_preprocessor()
    [unit] = preprocessor.plan_cadences()
    row = {
        "npy_path": unit.npy_path,
        "status": "inferred",
        "config_fingerprint": inference_config_fingerprint(config.to_dict()),
        "cadence_key": json.dumps(unit.group.key),
        "confidence_summary": summary,
    }
    monkeypatch.setattr(db, "query_inference_cadences", Mock(return_value=[row]))
    process = Mock(side_effect=AssertionError("should refuse before planning any tiles"))
    monkeypatch.setattr(preprocessor, "process_pending_cadence", process)
    with pytest.raises(
        NonRetryableInferenceError, match="has no readable receiver band.*new --save-tag"
    ):
        _run_streaming_csv_inference(preprocessor, strategy)
    process.assert_not_called()


def test_tile_streaming_with_the_figure_suite(tile_streaming, monkeypatch, caplog):
    _, strategy, make_preprocessor, infer_tile, fake = tile_streaming
    config = get_config()
    config.inference.inference_viz_enabled = True
    # One cadence, two candidates: below the figures' pool threshold, so nothing here starts
    # a process pool.
    preprocessor = make_preprocessor()
    collectors = []
    render = main.render_inference_visualizations

    def capture(collector, *args, **kwargs):
        collectors.append(collector)
        return render(collector, *args, **kwargs)

    monkeypatch.setattr(main, "render_inference_visualizations", capture)
    caplog.set_level(logging.INFO)
    totals = _run_streaming_csv_inference(preprocessor, strategy)
    assert totals["n_cadences"] == 1 and totals["n_candidates"] == 2

    # Nothing of the suite fails or warns on tile sidecars (the test harness has no Slack
    # logger, which is the one warning it produces itself).
    suite = [
        record
        for record in caplog.records
        if record.levelno >= logging.WARNING and record.name != "aetherscan.logger.logger"
    ]
    assert [(record.name, record.getMessage()) for record in suite] == []
    assert sum("Tile proposal skips" in message for message in caplog.messages) == 1

    plots = Path(config.output_path) / "plots" / "inference" / "test_v1"
    written = {path.name for path in plots.iterdir() if path.is_file()}
    for name in (
        "confidence_distribution_test_v1.png",
        "candidate_frequency_map_test_v1.png",
        "candidate_gallery_test_v1.png",
        "candidate_triage_test_v1.csv",
        "candidate_events_test_v1.csv",
        "candidate_events_test_v1.json",
        "candidate_event_stamps_test_v1.csv",
        "candidate_uncertainty_test_v1.png",
        "inference_summary_test_v1.png",
    ):
        assert name in written
    assert len(list((plots / "events").glob("candidate_event_*.png"))) == 2
    # The event list reads the tile sidecars' geometry: no row is "unusable" for lacking a
    # detection statistic, and each event is anchored at a tile's centre.
    report = json.loads((plots / "candidate_events_test_v1.json").read_text())
    assert report["counts"]["sidecar_unusable"] == 0
    assert report["counts"]["cadences_without_hit_list"] == 0
    assert {event["anchor_source"] for event in report["events"]} == {"tile_center"}
    assert all(event["n_ed_hits"] is None for event in report["events"])
    assert all(event["ed_statistic_max"] is None for event in report["events"])
    # The published CSV leaves the two detection columns empty for events of tiles.
    with (plots / "candidate_events_test_v1.csv").open(newline="") as handle:
        published = list(csv.DictReader(handle))
    assert len(published) == len(report["events"]) == 2
    assert {row["anchor_source"] for row in published} == {"tile_center"}
    assert {(row["n_ed_hits"], row["ed_statistic_max"]) for row in published} == {("", "")}
    # The candidates' figures read their pixels from the kept file: no stamp file exists.
    assert {f"candidate_{index}_test_v1.png" for index in range(2)} <= written
    for stem in (
        "ed_stat_distributions",
        "ed_hit_spectrum",
        "bandpass_flattening",
        "stamp_gallery",
        "preproc_funnel",
    ):
        assert not [name for name in written if name.startswith(stem)]

    # The collector's records do not keep a float per tile.
    [collector] = collectors
    [record] = collector.records
    assert "stamp_frequencies_mhz" not in record.provenance
    assert record.provenance["target"] == "A"


def test_tile_streaming_refuses_a_stamp_file_at_a_tile_path(tile_streaming):
    _, strategy, make_preprocessor, infer_tile, fake = tile_streaming
    preprocessor = make_preprocessor()
    [unit] = preprocessor.plan_cadences()
    Path(unit.npy_path).write_bytes(b"stamps of an energy-detection run")
    # Not worth a retry: the file is there on every attempt.
    with pytest.raises(NonRetryableInferenceError, match="already exists"):
        _run_streaming_csv_inference(preprocessor, strategy)
    assert not Path(preprocessor.cadence_metadata_path(unit.npy_path)).exists()


def test_stamp_run_in_a_tile_directory_is_not_retried(tile_streaming):
    _, strategy, make_preprocessor, _, _ = tile_streaming
    preprocessor = make_preprocessor()
    [unit] = preprocessor.plan_cadences()
    directory = Path(unit.npy_path).parent
    config = get_config()
    config.inference.proposal = "energy_detection"
    config.inference.preprocess_output_dir = str(directory)
    # Not worth a retry: the marker is there on every attempt.
    with pytest.raises(NonRetryableInferenceError, match="holds a tile-grid run's files"):
        _run_streaming_csv_inference(preprocessor, strategy)
    assert sorted(path.name for path in directory.iterdir()) == [".tile_grid"]


@pytest.mark.parametrize("all_invalid", [True, False], ids=["all-invalid", "score-failed"])
def test_tile_streaming_failure_does_not_stop_next_cadence(
    tile_streaming, monkeypatch, all_invalid
):
    db, strategy, make_preprocessor, infer_tile, fake = tile_streaming
    preprocessor = make_preprocessor(("A", "B"))
    failed, succeeding = preprocessor.plan_cadences()
    _invalidate_tiles(failed, range(6) if all_invalid else [0, 2])
    if all_invalid:
        reason = "all 6 tiles were rejected by the validity filter"
        failure_type = "PermanentCadenceInferenceError"
    else:
        reason = "scoring failed after the first block"
        failure_type = "RuntimeError"
        run = InferencePipeline.run_inference

        def fail_second_block(pipeline, **kwargs):
            if kwargs["npy_path"] == failed.npy_path and kwargs["snippet_indices"][0] >= 2:
                raise RuntimeError(reason)
            return run(pipeline, **kwargs)

        monkeypatch.setattr(InferencePipeline, "run_inference", fail_second_block)
    with pytest.raises(inference.InferencePassError, match=reason):
        _run_streaming_csv_inference(preprocessor, strategy)
    assert db.flush()
    [failed_row] = db.query_inference_cadences(tag="test_v1", status="failed")
    [inferred] = db.query_inference_cadences(tag="test_v1", status="inferred")
    assert failed_row["npy_path"] == failed.npy_path and failed_row["n_stamps"] == 6
    assert json.loads(failed_row["confidence_summary"]) == {
        "failure_reason": f"{failure_type}: {reason}",
    }
    assert inferred["npy_path"] == succeeding.npy_path


@pytest.mark.parametrize(
    ("section", "field", "value", "message"),
    [
        ("data", "time_bins", 12, "16-time-bin model geometry"),
        ("data", "time_bins", 16.0, r"data\.time_bins must be a positive integer"),
        ("data", "downsample_factor", 0, "downsample_factor must be a positive integer"),
        (
            "inference",
            "cadence_expected_obs",
            5,
            r"cadence_expected_obs=5 must equal data\.num_observations=6",
        ),
        # Callers that configure inference in code bypass the CLI checks.
        ("inference", "overlap_fraction", 0.3, "Invalid tile stride 1228"),
        ("inference", "overlap_fraction", None, "Unusable tile-grid setting"),
    ],
)
def test_tile_streaming_validates_geometry_before_planning(
    initialized_runtime, section, field, value, message
):
    config = get_config()
    config.inference.proposal = "tile_grid"
    setattr(getattr(config, section), field, value)
    preprocessor = Mock()
    with pytest.raises(NonRetryableInferenceError, match=message):
        _run_streaming_csv_inference(preprocessor, strategy=None)
    preprocessor.plan_cadences.assert_not_called()


def test_tile_candidate_files_are_isolated_by_tag(tile_streaming, monkeypatch):
    db, strategy, make_preprocessor, _, _ = tile_streaming
    config = get_config()
    preprocessor = make_preprocessor()
    base = Path(config.data_path) / "cache" / "tiles"
    fingerprint = inference_config_fingerprint(config.to_dict())
    candidate_by_tag = {"test_v1": 0, "test_v2": 3}

    def score(config, model, calibrator, mean, logvar, identities):
        candidates = identities[:, 1] == candidate_by_tag[config.checkpoint.save_tag] * 4096
        proba = candidates.astype(float)
        return inference.StampScores(proba, proba, candidates, proba, proba, proba, candidates)

    monkeypatch.setattr(inference, "score_stamps", score)
    for tag in candidate_by_tag:
        config.checkpoint.save_tag = tag
        totals = _run_streaming_csv_inference(preprocessor, strategy)
        assert totals["n_candidates"] == 1

    for tag, index in candidate_by_tag.items():
        [row] = db.query_inference_result(tag=tag, prediction=1)
        assert row["snippet_index"] == index
        with np.load(candidate_sidecar_path(row["npy_path"])) as pixels:
            np.testing.assert_array_equal(pixels["snippet_indices"], [index])
        run_display_tag = display_tag(tag, get_machine_name())
        assert Path(row["npy_path"]).parent == base / run_display_tag / f"run_{fingerprint[:12]}"
        assert load_display_cadence(row["npy_path"], index, config.data.normalization).shape == (
            6,
            16,
            512,
        )


@pytest.mark.parametrize("preserve_mtime", [False, True], ids=["mtime-changed", "inode-only"])
def test_tile_replans_after_observations_change_between_blocks(
    tile_streaming, monkeypatch, preserve_mtime
):
    db, strategy, make_preprocessor, _, fake = tile_streaming
    preprocessor = make_preprocessor()
    [unit] = preprocessor.plan_cadences()
    paths = unit.group.h5_paths
    observation = Path(paths[0])
    metadata_path = Path(preprocessor.cadence_metadata_path(unit.npy_path))
    pixels_path = Path(candidate_sidecar_path(unit.npy_path))
    original_stats = _observation_file_stats(paths)
    original_identities = observation_file_identities(paths)
    pipelines = []
    replaced = False
    read = tile_grid.read_tile_block
    read_file = tile_reader._read_tile_file

    def make_pipeline(**kwargs):
        pipeline = InferencePipeline(**kwargs)
        pipelines.append(pipeline)
        return pipeline

    def replace_before_a_later_block(starts):
        # Once, before the first read of a block after the first one.
        nonlocal replaced
        if replaced or starts[0] == 0:
            return
        replaced = True
        if fake is None:
            # The pooled path reads ahead: nothing is scored yet when its second block is read.
            assert pipelines[0]._reference_reservoir.seen > 0
        replacement = observation.with_suffix(".replacement")
        replacement.write_bytes(observation.read_bytes())
        with h5py.File(replacement, "r+") as handle:
            handle["data"][0, 0, 4096] += 1
        stat = observation.stat()
        mtime = stat.st_mtime_ns if preserve_mtime else stat.st_mtime_ns + 2_000_000_000
        os.utime(replacement, ns=(stat.st_atime_ns, mtime))
        os.replace(replacement, observation)

    def read_block(context, starts):
        replace_before_a_later_block(starts)
        return read(context, starts)

    def read_one_file(slot, index, path, starts, kwargs, dtype):
        replace_before_a_later_block(starts)
        return read_file(slot, index, path, starts, kwargs, dtype)

    monkeypatch.setattr(main, "InferencePipeline", make_pipeline)
    monkeypatch.setattr(tile_grid, "read_tile_block", read_block)
    monkeypatch.setattr(tile_reader, "_read_tile_file", read_one_file)
    commit = Mock(wraps=db.commit_inference_cadence)
    monkeypatch.setattr(db, "commit_inference_cadence", commit)
    with pytest.raises(inference.InferencePassError) as error:
        _run_streaming_csv_inference(preprocessor, strategy)
    assert f"Observation file {observation} changed while the cadence" in str(error.value)

    commit.assert_not_called()
    assert not db.query_inference_result(tag="test_v1", prediction=1)
    assert not db.query_inference_cadences(tag="test_v1", status="inferred")
    assert not pixels_path.exists()
    metadata = json.loads(metadata_path.read_text())
    assert metadata["h5_file_stats"] == original_stats
    assert metadata["h5_file_identities"] == original_identities
    reservoir = pipelines[0]._reference_reservoir
    assert reservoir.seen == 0
    assert not reservoir.covered
    assert not len(reservoir.arrays()[0])

    new_stats = _observation_file_stats(paths)
    new_identities = observation_file_identities(paths)
    assert new_identities[0][0] != original_identities[0][0]
    # The error gives both sets of values, so a refusal can be diagnosed.
    assert f"planned {original_identities[0]}, now {new_identities[0]}" in str(error.value)
    if preserve_mtime:
        assert new_stats == original_stats
        assert new_identities[0][1:] == original_identities[0][1:]
    else:
        assert new_stats != original_stats
    totals = _run_streaming_csv_inference(preprocessor, strategy)
    assert totals["n_candidates"] == 2
    commit.assert_called_once()
    assert pixels_path.exists()
    metadata = json.loads(metadata_path.read_text())
    assert metadata["h5_file_stats"] == new_stats
    assert metadata["h5_file_identities"] == new_identities


def test_tile_streaming_records_accumulated_stage_durations(tile_streaming, monkeypatch):
    db, strategy, make_preprocessor, _, fake = tile_streaming
    preprocessor = make_preprocessor()
    [unit] = preprocessor.plan_cadences()
    timings = {"read_tiles": 1.5, "normalize_tiles": 2.5, "wait_tiles": 0.5}
    if fake is not None:
        original = tile_reader.TileBlockReader.result

        def result(reader, block):
            raw, normalized, valid, _ = original(reader, block)
            return raw, normalized, valid, timings

        monkeypatch.setattr(tile_reader.TileBlockReader, "result", result)

    _run_streaming_csv_inference(preprocessor, strategy)
    assert db.flush()
    prefix = f"inference.infer_cadence_{unit.index:03d}."
    stages = db.query_pipeline_stages(
        tag="test_v1", stage=[f"{prefix}{name}" for name in _TILE_STAGE_NAMES]
    )
    assert sorted(row["stage"] for row in stages) == sorted(
        f"{prefix}{name}" for name in _TILE_STAGE_NAMES
    )
    n_blocks = 3
    for row in stages:
        name = row["stage"].removeprefix(prefix)
        metadata = {"blocks": n_blocks, "accumulated": True}
        if fake is not None and name in ("read_tiles", "normalize_tiles"):
            metadata["worker_time"] = True
        assert json.loads(row["metadata"]) == metadata
        if fake is not None and name in timings:
            assert row["duration_s"] == pytest.approx(n_blocks * timings[name])
        elif name == "wait_tiles":
            assert row["duration_s"] == 0
        else:
            assert row["duration_s"] > 0


@pytest.mark.parametrize("tile_streaming", [2], ids=["pooled"], indirect=True)
def test_tile_streaming_passes_each_files_chunk_cache_keywords(tile_streaming, monkeypatch):
    _, strategy, make_preprocessor, _, fake = tile_streaming
    preprocessor = make_preprocessor()
    [unit] = preprocessor.plan_cadences()
    paths = unit.group.h5_paths
    keywords = {path: {"rdcc_nbytes": 4096 + i} for i, path in enumerate(paths)}
    cache = Mock(side_effect=lambda path, time_bins: keywords[path])
    monkeypatch.setattr(main, "_chunk_cache_kwargs", cache)

    _run_streaming_csv_inference(preprocessor, strategy)

    assert cache.call_args_list == [call(path, get_config().data.time_bins) for path in paths]
    reads = [
        (args[2], args[4])
        for fn, args in (task.args for task in fake.pool.apply_async.call_args_list)
        if fn is tile_reader._read_tile_file
    ]
    assert reads == list(keywords.items()) * 3


@pytest.mark.parametrize("tile_streaming", [2], ids=["pooled"], indirect=True)
def test_tile_streaming_ends_the_pass_when_a_worker_is_lost(tile_streaming, monkeypatch):
    db, strategy, make_preprocessor, _, fake = tile_streaming
    preprocessor = make_preprocessor(("A", "B"))
    first, second = preprocessor.plan_cadences()
    lose_worker = Mock(side_effect=tile_reader.TileWorkerLostError("worker exited"))
    discard = Mock()
    monkeypatch.setattr(tile_reader.TileBlockReader, "result", lose_worker)
    monkeypatch.setattr(InferencePipeline, "discard_open_cadence", discard)

    with pytest.raises(tile_reader.TileWorkerLostError, match="worker exited"):
        _run_streaming_csv_inference(preprocessor, strategy)

    assert db.flush()
    assert not db.query_inference_cadences(tag="test_v1", status="inferred")
    assert not db.query_inference_cadences(tag="test_v1", status="failed")
    preprocessed = db.query_inference_cadences(tag="test_v1", status="preprocessed")
    assert {row["npy_path"] for row in preprocessed} == {first.npy_path, second.npy_path}
    lose_worker.assert_called_once()
    discard.assert_called_once()
    reads = {
        args[2]
        for fn, args in (task.args for task in fake.pool.apply_async.call_args_list)
        if fn is tile_reader._read_tile_file
    }
    assert reads == set(first.group.h5_paths)
    assert fake.events == ["allocate"] * 4 + ["start pool", "close pool"] + ["free"] * 4


@pytest.mark.parametrize("tile_streaming", [2], ids=["pooled"], indirect=True)
def test_tile_streaming_drains_a_failed_worker_and_scores_the_next_cadence(
    tile_streaming, monkeypatch
):
    db, strategy, make_preprocessor, _, fake = tile_streaming
    preprocessor = make_preprocessor(("A", "B"))
    first, second = preprocessor.plan_cadences()
    bad_path = first.group.h5_paths[0]
    read_file = tile_reader._read_tile_file
    submit = tile_reader.TileBlockReader.submit
    result = tile_reader.TileBlockReader.result
    drain = tile_reader.TileBlockReader.drain
    active = set()
    scored_starts = []
    abandoned_counts = []
    cache = Mock(wraps=main._chunk_cache_kwargs)
    monkeypatch.setattr(main, "_chunk_cache_kwargs", cache)

    def fail_second_block(slot, observation, path, starts, kwargs, dtype):
        if path == bad_path and starts[0] == 2 * 4096:
            raise RuntimeError("tile read failed")
        return read_file(slot, observation, path, starts, kwargs, dtype)

    def track_submit(reader, paths, *args):
        block = submit(reader, paths, *args)
        active.add(block.slot)
        return block

    def score_next(reader, handle):
        scored_starts.append(len(active))
        assert 0 < len(active) <= tile_reader.TILE_BLOCKS_IN_FLIGHT
        active.remove(handle.slot)
        return result(reader, handle)

    def track_drain(reader):
        abandoned_counts.append(len(active))
        drain(reader)
        active.clear()

    discard = Mock()
    original_discard = InferencePipeline.discard_open_cadence

    def track_discard(pipeline):
        discard()
        original_discard(pipeline)

    monkeypatch.setattr(tile_reader, "_read_tile_file", fail_second_block)
    monkeypatch.setattr(tile_reader.TileBlockReader, "submit", track_submit)
    monkeypatch.setattr(tile_reader.TileBlockReader, "result", score_next)
    monkeypatch.setattr(tile_reader.TileBlockReader, "drain", track_drain)
    monkeypatch.setattr(InferencePipeline, "discard_open_cadence", track_discard)

    with pytest.raises(InferencePassError, match="tile read failed"):
        _run_streaming_csv_inference(preprocessor, strategy)

    assert scored_starts == [2, 2, 2, 2, 1]
    assert abandoned_counts == [1, 0]
    discard.assert_called_once()
    assert cache.call_args_list == [
        call(path, get_config().data.time_bins)
        for unit in (first, second)
        for path in unit.group.h5_paths
    ]
    assert fake.events == ["allocate"] * 4 + ["start pool", "close pool"] + ["free"] * 4
    [failed] = db.query_inference_cadences(tag="test_v1", status="failed")
    [inferred] = db.query_inference_cadences(tag="test_v1", status="inferred")
    assert (failed["npy_path"], inferred["npy_path"]) == (first.npy_path, second.npy_path)
    assert not Path(candidate_sidecar_path(first.npy_path)).exists()
    assert Path(candidate_sidecar_path(second.npy_path)).exists()


@pytest.mark.parametrize("tile_streaming", [2], ids=["pooled"], indirect=True)
def test_tile_streaming_unwinds_if_shutdown_is_requested_while_waiting(tile_streaming, monkeypatch):
    db, strategy, make_preprocessor, _, fake = tile_streaming
    preprocessor = make_preprocessor()
    [unit] = preprocessor.plan_cadences()
    manager = get_manager()
    real_result = tile_reader.TileBlockReader.result
    readers = []

    def request_stop(*, timeout):
        assert timeout > 0
        monkeypatch.setattr(manager, "_signal_exit_status", 143)
        raise TimeoutError

    get = Mock(side_effect=request_stop)

    def result(reader, handle):
        readers.append(reader)
        handle.tasks[0] = types.SimpleNamespace(get=get, ready=lambda: False)
        return real_result(reader, handle)

    monkeypatch.setattr(tile_reader.TileBlockReader, "result", result)
    scorer = Mock(side_effect=AssertionError("scorer called after shutdown"))
    monkeypatch.setattr(InferencePipeline, "run_inference", scorer)
    try:
        with pytest.raises(main.ShutdownRequested) as error:
            _run_streaming_csv_inference(preprocessor, strategy)
        assert error.value.args == (143,)
        get.assert_called_once()
        scorer.assert_not_called()
        assert not db.query_inference_cadences(tag="test_v1", status="failed")
        assert db.flush()
        prefix = f"inference.infer_cadence_{unit.index:03d}"
        expected_names = sorted(f"{prefix}.{name}" for name in _TILE_STAGE_NAMES)
        stages = db.query_pipeline_stages(tag="test_v1", stage=[prefix, *expected_names])
        assert sorted(row["stage"] for row in stages) == [prefix, *expected_names]
        [parent] = [row for row in stages if row["stage"] == prefix]
        assert json.loads(parent["metadata"])["status"] == "failed"
        assert "close pool" not in fake.events  # The runtime owns teardown on shutdown.
    finally:
        for reader in readers:
            reader.close()
