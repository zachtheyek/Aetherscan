# NOTE: come back to this later

"""Unit tests for aetherscan.cli: tag pattern, validation matrix, cross-param solver, and
apply_saved_config precedence (defaults < saved config < CLI args)."""

from __future__ import annotations

import argparse
import ast
import collections
import json
import logging
import random
import re
import runpy
import shlex
import sys
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from aetherscan import cli
from aetherscan.cli import (
    _LOAD_TAG_PATTERN,
    _SAVE_TAG_PATTERN,
    _build_suggestion_block,
    _check_cross_constraints,
    _solve_cross_param_constraints,
    apply_args_to_config,
    apply_saved_config,
    collect_validation_errors,
    propose_simple_fix,
    resolve_save_tag,
    setup_argument_parser,
)
from aetherscan.config import (
    TRANSFORM_VERSIONS,
    BetaVAEConfig,
    Config,
    DataConfig,
    InferenceConfig,
    TrainingConfig,
    get_config,
)
from aetherscan.normalization import normalize_for_inference, normalize_for_training

# The blpc3 smoke config from the repo's known-good runbook: divisible for exactly 5 replicas.
# Mirrored by _SMOKE_FLAGS in tests/integration/test_train_smoke.py (which runs it for real on
# the cluster) — keep the two in sync.
_SMOKE_FLAGS_5_REPLICAS = [
    "--per-replica-batch-size",
    "4",
    "--per-replica-val-batch-size",
    "4",
    "--effective-batch-size",
    "20",
    "--num-samples-beta-vae",
    "200",
    "--num-samples-rf",
    "200",
    "--latent-viz-num-cadences-per-type",
    "5",
]


def _parse(argv):
    return setup_argument_parser().parse_args(argv)


def _cross_param_errors(args, num_replicas):
    errors = collect_validation_errors(args, num_replicas)
    return [e for e in errors if e.fix_kind == "cross_param"]


@pytest.fixture(autouse=True)
def _ample_disk_space(monkeypatch):
    """The round-data disk-budget check reads the real filesystem via shutil.disk_usage (the
    full-scale default config needs ~650 GB free — more than CI runners or dev boxes have).
    Pin it to a huge value so validation tests are machine-independent; tests that exercise
    the check itself (TestRoundDataFlags) patch their own values on top."""
    usage = collections.namedtuple("usage", ["total", "used", "free"])
    monkeypatch.setattr(cli.shutil, "disk_usage", lambda path: usage(2**60, 0, 2**60))


def test_validation_error_flags_match_their_subcommand_and_destination():
    """Every error the validator can construct names a flag its own subcommand has.

    ValidationError.cli_flag is what both suggestion surfaces print. This walks the syntax
    tree of collect_validation_errors(), takes every ValidationError(...) it constructs, and
    checks that the flag is an option of the subcommand(s) the check runs for AND that the
    option's argparse destination is the error's own field (so --seed for rf.seed fails).

    If this fails after adding a check: give the error extra={"flag": "<the real option>"}
    when the option's name differs from the field's, and list the destination in
    renamed_destinations below. A field built dynamically must come from a literal tuple in
    a for loop, or from a validation helper's call sites, for the walk to resolve it.
    """
    tree = ast.parse(Path(cli.__file__).read_text(encoding="utf-8"))
    validator = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "collect_validation_errors"
    )
    parents = {child: node for node in ast.walk(validator) for child in ast.iter_child_nodes(node)}
    remaining = {
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "ValidationError"
    }

    def field_values(node, expression):
        if isinstance(expression, ast.Constant):
            return [ast.literal_eval(expression)]
        prefix = ""
        if isinstance(expression, ast.JoinedStr):
            literal, formatted = expression.values
            prefix = ast.literal_eval(literal)
            assert isinstance(formatted, ast.FormattedValue) and formatted.format_spec is None
            expression = formatted.value
        assert isinstance(expression, ast.Name)
        while not isinstance(node, ast.For):
            node = parents[node]
        targets = node.target.elts if isinstance(node.target, ast.Tuple) else [node.target]
        index = next(
            i
            for i, target in enumerate(targets)
            if isinstance(target, ast.Name) and target.id == expression.id
        )
        rows = node.iter
        if isinstance(rows, ast.Name):
            rows = next(
                stmt.value
                for stmt in ast.walk(validator)
                if isinstance(stmt, ast.Assign)
                and any(
                    isinstance(target, ast.Name) and target.id == rows.id for target in stmt.targets
                )
            )
        assert isinstance(rows, ast.Tuple)
        return [
            prefix
            + ast.literal_eval(row.elts[index] if isinstance(node.target, ast.Tuple) else row)
            for row in rows.elts
        ]

    subparsers = next(
        action.choices
        for action in setup_argument_parser()._actions
        if isinstance(action, argparse._SubParsersAction)
    )
    destinations = {
        command: {
            option: action.dest for action in parser._actions for option in action.option_strings
        }
        for command, parser in subparsers.items()
    }
    # Config field names with intentionally different argparse destinations.
    renamed_destinations = {
        "beta_vae.alpha": "vae_alpha",
        "beta_vae.beta": "vae_beta",
        "beta_vae.dense_layer_size": "vae_dense_layer_size",
        "beta_vae.kernel_size": "vae_kernel_size",
        "beta_vae.latent_dim": "vae_latent_dim",
        "hf.repo_id": "hf_repo_id",
        "inference.report_exclude_frequency_ranges": "report_exclude_frequency_range",
        "rf.max_features": "rf_max_features",
        "rf.n_estimators": "rf_n_estimators",
        "rf.n_jobs": "rf_n_jobs",
        "rf.seed": "rf_seed",
        "training.reduction_factor": "lr_reduction_factor",
    }

    def commands_for(statement):
        if isinstance(statement, ast.If):
            for command in subparsers:
                if ast.unparse(statement.test) == f"cmd == {command!r}":
                    return (command,)
        return tuple(subparsers)

    helper_checks = collections.defaultdict(list)
    for statement in validator.body:
        for node in ast.walk(statement):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in ("require_positive", "require_finite")
            ):
                flag = next(
                    (kw.value for kw in node.keywords if kw.arg == "flag"), ast.Constant(None)
                )
                for field in field_values(node, node.args[0]):
                    helper_checks[node.func.id].append(
                        (field, ast.literal_eval(flag), commands_for(statement))
                    )

    issues = []
    for statement in validator.body:
        for node in ast.walk(statement):
            if node not in remaining:
                continue
            remaining.remove(node)
            kwargs = {kw.arg: kw.value for kw in node.keywords}
            extra = kwargs.get("extra", ast.Dict(keys=[], values=[]))
            if isinstance(extra, ast.Name):
                # A helper's field, flag and subcommand come from its call sites.
                helper = parents[node]
                while not isinstance(helper, ast.FunctionDef):
                    helper = parents[helper]
                assert helper.name in helper_checks
                assert ast.unparse(kwargs["field"]) == "field_name"
                assert any(
                    ast.unparse(line) == "extra: dict[str, Any] = {'flag': flag} if flag else {}"
                    for line in ast.walk(helper)
                    if isinstance(line, ast.AnnAssign)
                ), f"{helper.name} no longer builds its flag override from its flag parameter"
                cases = helper_checks[helper.name]
            else:
                assert isinstance(extra, ast.Dict)
                flag = next(
                    (
                        ast.literal_eval(value)
                        for key, value in zip(extra.keys, extra.values, strict=True)
                        if ast.literal_eval(key) == "flag"
                    ),
                    None,
                )
                cases = [
                    (field, flag, commands_for(statement))
                    for field in field_values(node, kwargs["field"])
                ]
            for field, flag, commands in cases:
                error = cli.ValidationError(
                    field, None, "", "", extra={"flag": flag} if flag else {}
                )
                if field == "training.partition_period":
                    # This internal v2 partitioning setting has no CLI option.
                    # The solver can adjust other fields but never proposes a value for this one.
                    error.fix_kind = ast.literal_eval(kwargs["fix_kind"])
                    assert error.fix_kind == "cross_param" and flag is None
                    assert "partition_period" not in cli._CROSS_PARAM_FIELDS
                    assert propose_simple_fix(error) is None
                    continue
                dest = renamed_destinations.get(field, field.split(".", 1)[1])
                for command in commands:
                    actual = destinations[command].get(error.cli_flag)
                    if actual != dest:
                        issues.append(
                            f"{command}:{field} uses {error.cli_flag} ({actual}), expected {dest}"
                        )
    # The solver's proposals are not built from an error. cli_flag_for must give each of its
    # names a real option; that both emitters print what it gives is checked by
    # test_solver_proposals_name_real_options_on_both_surfaces.
    for name in (*cli._CROSS_PARAM_FIELDS, "train_val_split"):
        flag = cli.cli_flag_for(f"training.{name}")
        actual = destinations["train"].get(flag)
        if actual != name:
            issues.append(f"train:training.{name} (solver) uses {flag} ({actual}), expected {name}")
    assert not remaining, "ValidationError calls outside the audited validator"
    assert not issues, "\n".join(issues)


def test_cli_flag_falls_back_to_the_field_name_when_no_flag_is_given():
    assert cli.cli_flag_for("training.effective_batch_size") == "--effective-batch-size"
    assert cli.cli_flag_for("rf.seed", "rf-seed") == "--rf-seed"
    for extra in ({}, {"flag": None}, {"flag": ""}):
        assert cli.ValidationError("rf.n_jobs", 0, "", "format", extra=extra).cli_flag == "--n-jobs"


def _float_option_cases():
    subparsers = next(
        action.choices
        for action in setup_argument_parser()._actions
        if isinstance(action, argparse._SubParsersAction)
    )
    for command, parser in subparsers.items():
        for action in parser._actions:
            if action.type is not float:
                continue
            flag = action.option_strings[0]
            count = 2 if action.nargs in ("+", "*") else action.nargs
            for index in range(count) if isinstance(count, int) else (None,):
                suffix = "" if index is None else f"[{index}]"
                yield pytest.param(command, action, count, index, id=f"{command}-{flag}{suffix}")


@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
@pytest.mark.parametrize("command,action,count,index", _float_option_cases())
def test_nonfinite_float_options(command, action, count, index, value):
    flag = action.option_strings[0]
    if index is None:
        args = _parse([command, f"{flag}={value}"])
    else:
        values = [str((i + 1) / (count + 1)) for i in range(count)]
        args = _parse([command, flag, *values])
        # Argparse sees a separate '-inf' token as option-like. Test the validator with
        # the parsed list shape so every position still exercises all three values.
        parsed = getattr(args, action.dest)
        if isinstance(action, argparse._AppendAction):
            parsed = parsed[0]
        parsed[index] = float(value)
    [error] = [e for e in collect_validation_errors(args, 4) if e.cli_flag == flag]
    assert value in error.message


@pytest.mark.parametrize("generator", ["legacy", "v2"])
@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_nonfinite_train_val_split(generator, value, monkeypatch):
    monkeypatch.setattr(cli, "_resolve_num_replicas", lambda args: 4)
    args = _parse(
        ["train", "--generator", generator, f"--train-val-split={value}", "--epochs-per-round=0"]
    )
    message = f"--train-val-split must satisfy 0 <= split <= 1, got {value}"
    errors = collect_validation_errors(args, 4)
    [split_error] = [e for e in errors if e.field == "training.train_val_split"]
    assert split_error.message == message
    assert split_error.fix_kind == "range"
    assert propose_simple_fix(split_error) is None
    assert any(e.field == "training.epochs_per_round" for e in errors)
    assert not any(e.extra.get("cross_replica") for e in errors)
    with pytest.raises(ValueError, match="^Invalid arguments detected:") as exc_info:
        cli.validate_args(args)
    assert f"  - {message}" in str(exc_info.value).splitlines()
    suggestions = str(exc_info.value).partition("\n\nSuggested fixes")[2]
    assert "--epochs-per-round 1" in suggestions
    assert "--train-val-split" not in suggestions
    assert (
        _solve_cross_param_constraints(cli._cross_param_base(args, get_config().training), [4])
        is None
    )


def test_finite_out_of_range_train_val_split_still_gets_a_clamped_fix():
    args = _parse(["train", "--train-val-split=1.5"])
    [error] = [e for e in collect_validation_errors(args, 4) if e.cli_flag == "--train-val-split"]
    assert propose_simple_fix(error) == 1.0


@pytest.mark.parametrize(
    "argv,flag,suggestion",
    [
        (["train", "--latent-traversal-max-sigma=-inf"], "--latent-traversal-max-sigma", 3.0),
        (["inference", "--stat-threshold=-inf"], "--stat-threshold", 1),
        (
            ["train", "--curriculum-schedule", "exponential", "--exponential-decay-rate=inf"],
            "--exponential-decay-rate",
            -0.01,
        ),
        (["train", "--min-pct-improvement=-inf"], "--min-pct-improvement", 0.0),
    ],
)
def test_nonfinite_current_can_get_a_fixed_suggestion(argv, flag, suggestion):
    [error] = [e for e in collect_validation_errors(_parse(argv), 4) if e.cli_flag == flag]
    assert propose_simple_fix(error) == suggestion


@pytest.mark.parametrize(
    "fix_kind,current,details",
    [
        ("clamp_low", 0.0, {"min_val": float("inf")}),
        ("clamp_high", 2.0, {"max_val": float("-inf")}),
        ("range", 2.0, {"min_val": float("nan"), "max_val": 1.0}),
        ("enum", "invalid", {"allowed": (float("nan"),)}),
        ("divisibility", 1, {"divisor": float("inf")}),
    ],
)
def test_simple_fix_rejects_nonfinite_suggestion(fix_kind, current, details):
    error = cli.ValidationError("training.train_val_split", current, "", fix_kind, **details)
    assert propose_simple_fix(error) is None


@pytest.mark.parametrize(
    "command,flag,field",
    [
        ("train", "--vae-beta", "beta_vae.beta"),
        ("train", "--vae-alpha", "beta_vae.alpha"),
        ("train", "--freq-resolution", "data.freq_resolution"),
        ("train", "--time-resolution", "data.time_resolution"),
        (
            "train",
            "--plot-injection-outlier-percentile",
            "training.plot_injection_outlier_percentile",
        ),
        ("train", "--latent-traversal-max-sigma", "training.latent_traversal_max_sigma"),
        ("train", "--exponential-decay-rate", "training.exponential_decay_rate"),
        ("train", "--base-learning-rate", "training.base_learning_rate"),
        ("train", "--min-learning-rate", "training.min_learning_rate"),
        ("train", "--min-pct-improvement", "training.min_pct_improvement"),
        ("inference", "--stat-threshold", "inference.stat_threshold"),
    ],
)
def test_new_nonfinite_error_message(command, flag, field):
    [error] = [
        e for e in collect_validation_errors(_parse([command, flag, "nan"]), 4) if e.field == field
    ]
    assert error.cli_flag == flag
    assert error.fix_kind == "format"
    assert error.message == f"{flag} must be a finite number, got nan"


@pytest.mark.parametrize(
    "base_rate,expected",
    [
        (
            "0.001",
            [("--min-learning-rate", "--min-learning-rate must be a finite number, got inf")],
        ),
        (
            "-inf",
            [
                ("--base-learning-rate", "--base-learning-rate must be a finite number, got -inf"),
                ("--min-learning-rate", "--min-learning-rate must be a finite number, got inf"),
            ],
        ),
    ],
)
def test_nonfinite_learning_rates_are_reported_individually(base_rate, expected):
    args = _parse(["train", f"--base-learning-rate={base_rate}", "--min-learning-rate=inf"])
    assert [
        (e.cli_flag, e.message)
        for e in collect_validation_errors(args, 4)
        if "learning-rate" in e.message
    ] == expected


def test_finite_learning_rates_are_compared():
    args = _parse(["train", "--base-learning-rate=0.001", "--min-learning-rate=0.01"])
    [error] = [e for e in collect_validation_errors(args, 4) if "learning-rate" in e.message]
    assert error.cli_flag == "--base-learning-rate"
    assert error.message == "--base-learning-rate (0.001) must be >= --min-learning-rate (0.01)"
    assert propose_simple_fix(error) == 0.01


@pytest.mark.parametrize("decision_score", ["mc_mean", "deterministic"])
def test_nonfinite_classification_threshold_is_not_compared(decision_score, caplog):
    args = _parse(
        ["inference", f"--decision-score={decision_score}", "--classification-threshold=-inf"]
    )
    with caplog.at_level(logging.WARNING, logger="aetherscan.cli"):
        errors = collect_validation_errors(args, 4)
    [error] = [
        e for e in errors if e.cli_flag in ("--classification-threshold", "--screening-threshold")
    ]
    assert error.message == "--classification-threshold must satisfy 0 <= threshold <= 1, got -inf"
    assert "exceeds the classification threshold" not in caplog.text


class TestTagPattern:
    @pytest.mark.parametrize("tag", ["test", "train", "inf", "bench"])
    def test_save_tag_accepted_prefixes(self, tag):
        assert _SAVE_TAG_PATTERN.match(tag)

    @pytest.mark.parametrize(
        "tag",
        ["final_v1", "test_v1", "round_01", "train_20260101_000000", "TRAIN", " train", "", "prod"],
    )
    def test_save_tag_rejected(self, tag):
        # --save-tag is a bare command prefix only; a full/round tag or old-scheme tag is rejected.
        assert not _SAVE_TAG_PATTERN.match(tag)

    @pytest.mark.parametrize(
        "tag",
        [
            "train_20260712_123456",
            "test_20260101_000000",
            "inf_20991231_235959",
            "bench_20260712_123456",
            "round_01",
            "round_5",
        ],
    )
    def test_load_tag_accepted(self, tag):
        assert _LOAD_TAG_PATTERN.match(tag)

    @pytest.mark.parametrize(
        "tag",
        [
            "final_v1",  # old scheme, retired
            "test_v1",  # old scheme
            "20260712_123456",  # bare datetime, retired
            "train",  # a bare prefix isn't a full load tag
            "train_2026",  # incomplete datetime
            "TRAIN_20260101_000000",  # wrong case
            "20260712-123456",  # wrong separator
            "round_",  # missing round number
            " train_20260101_000000",  # leading whitespace
            "",
        ],
    )
    def test_load_tag_rejected(self, tag):
        assert not _LOAD_TAG_PATTERN.match(tag)


class TestResolveSaveTag:
    def test_prefix_gets_datetime_appended(self):
        tag = resolve_save_tag("train", "test", None)
        assert tag.startswith("test_") and _LOAD_TAG_PATTERN.match(tag)

    def test_omitted_defaults_to_subcommand(self):
        assert resolve_save_tag("train", None, None).startswith("train_")
        assert resolve_save_tag("inference", None, None).startswith("inf_")

    def test_full_load_tag_is_adopted_verbatim(self):
        # A full {cmd}_{datetime} --load-tag resumes that run in place → its tag is adopted.
        assert (
            resolve_save_tag("train", "train", "train_20260101_120000") == "train_20260101_120000"
        )

    def test_round_load_tag_does_not_adopt(self):
        # round_XX seeds a fresh run — the save-tag is freshly stamped, not adopted.
        tag = resolve_save_tag("train", "train", "round_05")
        assert tag.startswith("train_") and tag != "round_05"

    @pytest.mark.parametrize("command", [None, "benchmark"])
    def test_underivable_prefix_raises(self, command):
        # No --save-tag and a command with no default prefix: refuse rather than emit an
        # unloadable tag (main() guards the None case earlier via the required subparser).
        with pytest.raises(ValueError, match="Cannot derive a save-tag prefix"):
            resolve_save_tag(command, None, None)


class TestCrossReplicaDivisibilityMatrix:
    """The default config divides cleanly across 4, 5, AND 6 replicas (issue #254 — Option B
    defaults); the blpc3 smoke config is valid for 5 only. collect_validation_errors must
    reproduce that matrix exactly."""

    @pytest.mark.parametrize("num_replicas", [4, 5, 6])
    def test_defaults_valid_for_4_5_6_replicas(self, num_replicas):
        assert _cross_param_errors(_parse(["train"]), num_replicas) == []

    def test_smoke_config_valid_for_5_replicas(self):
        assert _cross_param_errors(_parse(["train", *_SMOKE_FLAGS_5_REPLICAS]), 5) == []

    @pytest.mark.parametrize("num_replicas", [4, 6])
    def test_smoke_config_invalid_for_4_and_6_replicas(self, num_replicas):
        assert _cross_param_errors(_parse(["train", *_SMOKE_FLAGS_5_REPLICAS]), num_replicas)

    def test_unknown_replica_count_skips_cross_checks(self):
        # num_replicas=None (no GPUs detectable) must skip the divisibility section entirely,
        # even for a config that would fail on any replica count.
        assert _cross_param_errors(_parse(["train", *_SMOKE_FLAGS_5_REPLICAS]), None) == []

    @pytest.mark.parametrize(
        "field", ["per_replica_batch_size", "effective_batch_size", "per_replica_val_batch_size"]
    )
    def test_batch_solver_handles_zero_configured_size(self, field):
        base = {
            "num_samples_beta_vae": 499200,
            "num_samples_rf": 99840,
            "train_val_split": 0.8,
            "per_replica_batch_size": 128,
            "effective_batch_size": 7680,
            "per_replica_val_batch_size": 64,
        }
        base[field] = 0
        # The guard: a zero size is not a candidate (and is never taken modulo anything).
        assert cli._check_cross_constraints(**base, num_replicas_list=[4]) is False
        solution = _solve_cross_param_constraints(base, [4])
        assert solution is not None
        assert solution[field] > 0
        assert cli._check_cross_constraints(**solution, num_replicas_list=[4]) is True


def test_cross_param_base_takes_training_sizes_from_a_train_namespace_only():
    # Both subcommands have --per-replica-batch-size; the inference one is a different field.
    training = get_config().training
    for command, expected in (("train", 100), ("inference", training.per_replica_batch_size)):
        args = _parse([command, "--per-replica-batch-size", "100"])
        assert cli._cross_param_base(args, training)["per_replica_batch_size"] == expected
    assert cli._cross_param_base(None, training)["per_replica_batch_size"] == (
        training.per_replica_batch_size
    )


def test_cross_replica_checks_mark_errors_for_the_solver():
    tree = ast.parse(Path(cli.__file__).read_text(encoding="utf-8"))
    validator = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "collect_validation_errors"
    )
    replica_checks = next(
        node
        for node in ast.walk(validator)
        if isinstance(node, ast.If) and ast.unparse(node.test) == "num_replicas is None"
    )
    found = 0
    for node in ast.walk(replica_checks):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "ValidationError"
        ):
            continue
        kwargs = {kw.arg: kw.value for kw in node.keywords}
        field = ast.literal_eval(kwargs["field"])
        extra = kwargs.get("extra", ast.Dict(keys=[], values=[]))
        marked = any(
            ast.literal_eval(key) == "cross_replica" and ast.literal_eval(value) is True
            for key, value in zip(extra.keys, extra.values, strict=True)
        )
        # v2 partition errors are constructed here because the checks need the row counts.
        assert marked == (field != "training.partition_period"), field
        found += marked
    # Not vacuous: the block holds ten checks today, and a helper that hid them would show here.
    assert found >= 10


class TestLegacyVaeSplit:
    _BOUNDARY_FLAGS = [
        "--num-samples-beta-vae",
        "20000",
        "--num-samples-rf",
        "20000",
        "--per-replica-batch-size",
        "100",
        "--effective-batch-size",
        "1000",
        "--per-replica-val-batch-size",
        "4000",
        "--latent-viz-num-cadences-per-type",
        "1000",
    ]

    def test_global_validation_batch_limit(self):
        args = _parse(["train", *self._BOUNDARY_FLAGS])
        assert not [e for e in collect_validation_errors(args, 1) if e.extra.get("cross_replica")]

        args.per_replica_val_batch_size = 4001
        [error] = [
            e
            for e in collect_validation_errors(args, 1)
            if e.field == "training.per_replica_val_batch_size" and e.extra.get("cross_replica")
        ]
        assert (
            "must be <= num_samples_beta_vae * (1 - train_val_split) (20000 * 0.2 = 4000)"
            in error.message
        )

    def test_split_equations_preserve_fraction_precision(self):
        args = _parse(
            [
                "train",
                "--num-samples-beta-vae",
                "80000",
                "--num-samples-rf",
                "80000",
                "--train-val-split",
                "0.12345",
                "--effective-batch-size",
                "9877",
                "--per-replica-val-batch-size",
                "70125",
            ]
        )
        messages = [error.message for error in collect_validation_errors(args, 1)]
        for equation in (
            "num_samples_beta_vae * (1 - train_val_split) (80000 * 0.87655 = 70124)",
            "num_samples_rf * train_val_split (80000 * 0.12345 = 9876)",
            "num_samples_rf * (1 - train_val_split) (80000 * 0.87655 = 70124)",
        ):
            assert any(equation in message for message in messages), messages

    def test_rf_train_equation_preserves_full_fraction(self):
        # A fraction of 4097/8192 gives an exact cut for 8192 rows per label.
        args = _parse(
            [
                "train",
                "--num-samples-rf",
                "32768",
                "--train-val-split",
                "0.5001220703125",
                "--effective-batch-size",
                "16389",
            ]
        )
        assert any(
            "num_samples_rf * train_val_split (32768 * 0.5001220703125 = 16388)" in error.message
            for error in collect_validation_errors(args, 1)
        )

    def test_latent_batch_limit(self):
        args = _parse(["train", *self._BOUNDARY_FLAGS])
        args.per_replica_val_batch_size = 4
        assert not [e for e in collect_validation_errors(args, 1) if e.extra.get("cross_replica")]

        args.latent_viz_num_cadences_per_type = 1001  # One more cadence per label adds four rows.
        [error] = [
            e
            for e in collect_validation_errors(args, 1)
            if e.field == "training.latent_viz_num_cadences_per_type"
            and e.extra.get("cross_replica")
        ]
        assert "must be <=" in error.message
        assert "(4000)" in error.message

    @pytest.mark.parametrize("above_limit", [229, 232])
    def test_effective_batch_limit(self, above_limit):
        args = _parse(
            [
                "train",
                "--num-samples-beta-vae",
                "400",
                "--num-samples-rf",
                "688",
                "--train-val-split",
                "0.58",
                "--per-replica-batch-size",
                "1",
                "--effective-batch-size",
                "228",
                "--per-replica-val-batch-size",
                "43",
                "--latent-viz-num-cadences-per-type",
                "43",
            ]
        )
        assert not [e for e in collect_validation_errors(args, 1) if e.extra.get("cross_replica")]

        args.effective_batch_size = above_limit
        [error] = [
            e
            for e in collect_validation_errors(args, 1)
            if e.field == "training.effective_batch_size" and e.extra.get("cross_replica")
        ]
        assert "<= effective_batch_size <=" in error.message
        assert "(228 rows after truncating training per label)" in error.message

    def test_large_training_split_explains_truncation(self):
        args = _parse(
            [
                "train",
                "--num-samples-beta-vae",
                "999999996",
                "--train-val-split",
                "0.9",
                "--per-replica-batch-size",
                "1",
                "--effective-batch-size",
                "899999997",
            ]
        )
        [error] = [
            e
            for e in collect_validation_errors(args, 1)
            if e.field == "training.effective_batch_size"
            and "<= effective_batch_size <=" in e.message
        ]
        assert "(899999996 rows after truncating training per label)" in error.message

    def test_split_sizes_agree_with_runtime(self):
        from aetherscan.train import _training_indices  # noqa: PLC0415

        rng = random.Random(569)
        split_rng = np.random.default_rng(569)
        signal_types = ("false_no_signal", "false_with_rfi", "true_only_eti", "true_eti_rfi")
        fractions = [0.5, 0.58, 0.6, 0.7, 0.75, 0.8, 0.82, 0.9] * 32
        fractions += [rng.random() for _ in range(64)]
        for train_fraction in fractions:
            vae_per_label, rf_per_label = rng.sample(range(2, 1001), 2)
            sizes = cli._legacy_split_sizes(4 * vae_per_label, 4 * rf_per_label, train_fraction)
            expected = []
            for per_label in (vae_per_label, rf_per_label):
                labels = np.repeat(signal_types, per_label)
                _, _, n_train, n_val = _training_indices(
                    labels, None, train_fraction, 1, 1, split_rng
                )
                expected.extend((n_train, n_val))
            assert sizes == tuple(expected), (vae_per_label, rf_per_label, train_fraction)
            assert all(isinstance(size, int) for size in sizes)

    def test_solver_uses_runtime_split_divisors(self):
        base = {
            "num_samples_beta_vae": 400,
            "num_samples_rf": 688,
            "train_val_split": 0.58,
            "per_replica_batch_size": 1,
            "effective_batch_size": 232,
            "per_replica_val_batch_size": 43,
        }
        assert _solve_cross_param_constraints(base | {"latent_total": 172}, [1]) == (
            base | {"effective_batch_size": 228}
        )


def test_legacy_checker_matches_marked_replica_errors():
    rng = random.Random(565)
    defaults = _parse(["train", "--generator", "legacy"])
    smoke = _parse(["train", "--generator", "legacy", *_SMOKE_FLAGS_5_REPLICAS])
    training = get_config().training
    outcomes = collections.Counter()
    alone = set()

    def check(args, replicas):
        marked = [
            error
            for error in collect_validation_errors(args, replicas)
            if error.extra.get("cross_replica") is True
        ]
        base = cli._cross_param_base(args, training)
        # A count that is not a multiple of 4 is a rule of its own in the validator; the
        # checker keeps it for both counts because the solver varies them.
        multiples = base["num_samples_beta_vae"] % 4 == 0 and base["num_samples_rf"] % 4 == 0
        expected = not marked and multiples
        assert _check_cross_constraints(**base, num_replicas_list=[replicas]) is expected, (
            replicas,
            base,
        )
        outcomes[expected] += 1
        # A marked rule stands alone when it is the checker's only reason to refuse.
        if len(marked) == 1 and multiples:
            # Plain equations and explained counts can describe the same check.
            message = re.sub(r"(train_val_split\)?) \([^)]*\)", r"\1 (N)", marked[0].message)
            alone.add(re.sub(r"\d+(?:\.\d+)?", "N", message))

    for replicas in range(1, 9):
        for center in (defaults, smoke):
            base = cli._cross_param_base(center, training)
            global_train = base["per_replica_batch_size"] * replicas
            global_val = base["per_replica_val_batch_size"] * replicas
            effective = global_train * max(1, round(base["effective_batch_size"] / global_train))
            # At a 4/5 split, multiples of 5 * effective preserve both VAE divisors.
            sample_unit = 5 * effective
            vae_units = max(1, round(base["num_samples_beta_vae"] / sample_unit))
            rf_units = max(1, round(base["num_samples_rf"] / sample_unit))
            latent_unit = global_val // 4
            latent_units = min(
                base["latent_total"] // global_val, vae_units * effective // global_val
            )
            valid = vars(center) | {
                "train_val_split": 0.8,
                "effective_batch_size": effective,
                "num_samples_beta_vae": vae_units * sample_unit,
                "num_samples_rf": rf_units * sample_unit,
                "latent_viz_num_cadences_per_type": max(1, latent_units // 2) * latent_unit,
            }
            for _ in range(8):
                counts = {
                    "num_samples_beta_vae": (vae_units + rng.randrange(4)) * sample_unit,
                    "num_samples_rf": (rf_units + rng.randrange(4)) * sample_unit,
                }
                check(argparse.Namespace(**(valid | counts)), replicas)

            nsb = valid["num_samples_beta_vae"]
            for changes in (
                {"effective_batch_size": global_train - 1},
                {"effective_batch_size": nsb + 1},
                {"per_replica_val_batch_size": nsb},
                {"num_samples_rf": global_val},
                {"num_samples_rf": 5 * global_val, "effective_batch_size": 5 * effective},
                {"latent_viz_num_cadences_per_type": nsb // 4 + 1},
                {"effective_batch_size": effective + 1},
                {"num_samples_beta_vae": nsb + 4},
                {"num_samples_rf": valid["num_samples_rf"] + 1},
                {"num_samples_rf": valid["num_samples_rf"] + 4},
                {"latent_viz_num_cadences_per_type": valid["latent_viz_num_cadences_per_type"] + 1},
            ):
                check(argparse.Namespace(**(valid | changes)), replicas)

    # Small boundary cases exercise per-label cuts independently of balance.
    edge = vars(defaults) | {
        "train_val_split": 0.8,
        "num_samples_beta_vae": 24,
        "num_samples_rf": 8,
        "per_replica_batch_size": 1,
        "effective_batch_size": 1,
        "per_replica_val_batch_size": 1,
        "latent_viz_num_cadences_per_type": 1,
    }
    for changes in (
        {},  # Both RF splits have four rows.
        {"num_samples_rf": 9},  # An odd RF total with no marked error: the checker refuses it.
        {"num_samples_rf": 6},  # Even, not a multiple of 4, no marked error: refused too.
        {"num_samples_beta_vae": 26},  # The same for the VAE count.
        {"num_samples_rf": 2},  # The RF training split is empty.
        {"num_samples_beta_vae": 100, "num_samples_rf": 100, "per_replica_val_batch_size": 20},
        # Zero VAE training rows isolate the training limit from training divisibility.
        {
            "train_val_split": 0.25,
            "num_samples_beta_vae": 8,
            "num_samples_rf": 100,
            "effective_batch_size": 20,
        },
        {
            "train_val_split": 0.82,
            "num_samples_beta_vae": 244,
            "num_samples_rf": 24,
            "effective_batch_size": 20,
        },
        # Isolate the latent limit, then four of the divisibility checks (the forest's two
        # rules follow, with counts that are multiples of 4).
        {"num_samples_beta_vae": 20, "latent_viz_num_cadences_per_type": 2},
        {
            "train_val_split": 0.75,
            "num_samples_beta_vae": 32,
            "per_replica_batch_size": 2,
            "effective_batch_size": 3,
        },
        {"effective_batch_size": 3},
        {
            "train_val_split": 0.75,
            "num_samples_beta_vae": 48,
            "num_samples_rf": 64,
            "per_replica_val_batch_size": 8,
            "latent_viz_num_cadences_per_type": 2,
        },
        {"train_val_split": 0.75, "num_samples_rf": 12, "per_replica_val_batch_size": 3},
        # The RF validation floor alone: four RF validation rows cannot fill a batch of six.
        {
            "train_val_split": 0.75,
            "num_samples_beta_vae": 48,
            "num_samples_rf": 12,
            "per_replica_val_batch_size": 6,
            "latent_viz_num_cadences_per_type": 3,
        },
        # The RF divisibility rule alone with a multiple of 4.
        {
            "train_val_split": 0.75,
            "num_samples_beta_vae": 32,
            "num_samples_rf": 36,
            "per_replica_val_batch_size": 8,
            "latent_viz_num_cadences_per_type": 2,
        },
    ):
        check(argparse.Namespace(**(edge | changes)), 1)

    # Both outcomes in number, and every marked legacy rule alone at least once: a rule the
    # checker lacked could otherwise hide behind another one that the same sizes break.
    assert min(outcomes[True], outcomes[False]) >= 100, outcomes
    # Nine of the ten rules can fail in isolation. If the VAE validation split has rows,
    # an oversized batch also fails VAE divisibility. At split 1.0 both validation splits
    # are empty, so the RF validation floor also fails.
    assert len(alone) == 9, sorted(alone)
    # Without a latent total, eight fits and nine is refused. This pair cannot isolate
    # the VAE batch limit because nine also fails VAE validation divisibility.
    assert _check_cross_constraints(24, 72, 0.8, 1, 1, 8, [1])
    assert not _check_cross_constraints(24, 72, 0.8, 1, 1, 9, [1])


class TestRfTrainSplitFloor:
    """#297: the RF stage trims its stratified train split to a
    multiple of effective_batch_size at runtime; below one full batch it trims to zero and
    the run dies at rf_train AFTER the beta-VAE rounds trained. Parse-time validation must
    catch it. Divisibility is deliberately NOT required — the defaults themselves rely on
    the trim (79,872 % 7,680 != 0)."""

    @pytest.mark.parametrize("num_replicas", [4, 5, 6])
    def test_issue_297_repro_rejected(self, num_replicas):
        # The verbatim #297 repro: --num-samples-rf 1600 passed every parse-time check
        # (1600 % 4 == 0, val side 320 >= gval) yet 1600 * 0.8 = 1280 < 7680 dies at runtime.
        errors = _cross_param_errors(_parse(["train", "--num-samples-rf", "1600"]), num_replicas)
        assert any(
            e.field == "training.num_samples_rf" and "train_val_split" in e.message for e in errors
        )

    def test_exactly_one_effective_batch_passes(self):
        # Boundary: 9600 * 0.8 == 7680 == effective_batch_size — one full batch survives
        # the trim, so the floor check must not fire.
        errors = _cross_param_errors(_parse(["train", "--num-samples-rf", "9600"]), 5)
        assert not any(
            e.field == "training.num_samples_rf" and "train_val_split" in e.message for e in errors
        )

    def test_effective_batch_exceeds_runtime_rf_train_count(self):
        args = _parse(
            [
                "train",
                "--num-samples-beta-vae",
                "200",
                "--num-samples-rf",
                "100",
                "--train-val-split",
                "0.82",
                "--per-replica-batch-size",
                "1",
                "--effective-batch-size",
                "82",
                "--per-replica-val-batch-size",
                "4",
                "--latent-viz-num-cadences-per-type",
                "1",
            ]
        )
        [error] = [e for e in collect_validation_errors(args, 1) if e.extra.get("cross_replica")]
        assert error.field == "training.num_samples_rf"
        assert (
            "num_samples_rf * train_val_split (80 rows after truncating training per label) "
            "must be >= --effective-batch-size (82)" in error.message
        )

    def test_defaults_unaffected_by_floor(self):
        # 99,840 * 0.8 = 79,872 >= 7,680 but NOT divisible by it — the runtime trim covers
        # that by design, so the floor check must stay a >= check, never a divisibility one.
        assert _cross_param_errors(_parse(["train"]), 5) == []

    def test_solver_checker_mirrors_floor(self):
        # _check_cross_constraints is the single source of truth for suggested fixes — it
        # must reject the same configs the validator rejects (else the solver could suggest
        # a config that dies at rf_train).
        base = {
            "num_samples_beta_vae": 499200,
            "train_val_split": 0.8,
            "per_replica_batch_size": 128,
            "effective_batch_size": 7680,
            "per_replica_val_batch_size": 64,
            "num_replicas_list": [5],
        }
        assert _check_cross_constraints(num_samples_rf=1600, **base) is False
        assert _check_cross_constraints(num_samples_rf=9600, **base) is True


def test_rf_validation_floor_uses_runtime_remainder():
    args = _parse(
        [
            "train",
            "--num-samples-beta-vae",
            "100",
            "--num-samples-rf",
            "100",
            "--train-val-split",
            "0.82",
            "--per-replica-batch-size",
            "1",
            "--effective-batch-size",
            "20",
            "--per-replica-val-batch-size",
            "20",
            "--latent-viz-num-cadences-per-type",
            "5",
        ]
    )
    assert not [e for e in collect_validation_errors(args, 1) if e.extra.get("cross_replica")]

    args.per_replica_val_batch_size = 21
    [error] = [
        e
        for e in collect_validation_errors(args, 1)
        if e.field == "training.num_samples_rf" and "must be >=" in e.message
    ]
    assert (
        "num_samples_rf * (1 - train_val_split) "
        "(20 rows left after the per-label training cuts) "
        "must be >= per_replica_val_batch_size * num_replicas (21 * 1 = 21)" in error.message
    )


class TestTrainingSizeValidation:
    _DATA = DataConfig()
    _TRAINING = TrainingConfig()
    _SIZE_OPTIONS = [
        ("--num-training-rounds", "training.num_training_rounds", 1),
        ("--epochs-per-round", "training.epochs_per_round", 1),
        ("--num-samples-beta-vae", "training.num_samples_beta_vae", _TRAINING.num_samples_beta_vae),
        ("--num-samples-rf", "training.num_samples_rf", _TRAINING.num_samples_rf),
        (
            "--per-replica-batch-size",
            "training.per_replica_batch_size",
            _TRAINING.per_replica_batch_size,
        ),
        (
            "--per-replica-val-batch-size",
            "training.per_replica_val_batch_size",
            _TRAINING.per_replica_val_batch_size,
        ),
        ("--effective-batch-size", "training.effective_batch_size", _TRAINING.effective_batch_size),
        (
            "--signal-injection-chunk-size",
            "training.signal_injection_chunk_size",
            _TRAINING.signal_injection_chunk_size,
        ),
        (
            "--latent-viz-num-cadences-per-type",
            "training.latent_viz_num_cadences_per_type",
            _TRAINING.latent_viz_num_cadences_per_type,
        ),
        (
            "--latent-viz-umap-fit-max-samples",
            "training.latent_viz_umap_fit_max_samples",
            _TRAINING.latent_viz_umap_fit_max_samples,
        ),
        ("--vae-latent-dim", "beta_vae.latent_dim", 1),
        ("--vae-dense-layer-size", "beta_vae.dense_layer_size", BetaVAEConfig().dense_layer_size),
        ("--rf-n-estimators", "rf.n_estimators", 1),
        ("--num-observations", "data.num_observations", _DATA.num_observations),
        ("--time-bins", "data.time_bins", _DATA.time_bins),
        ("--width-bin", "data.width_bin", _DATA.width_bin),
        ("--downsample-factor", "data.downsample_factor", _DATA.downsample_factor),
        ("--num-target-backgrounds", "data.num_target_backgrounds", 1),
        ("--background-load-chunk-size", "data.background_load_chunk_size", 1),
        ("--max-chunks-per-file", "data.max_chunks_per_file", 1),
    ]

    @pytest.mark.parametrize("num_replicas", [None, 4])
    @pytest.mark.parametrize("value", ["0", "-4"])
    @pytest.mark.parametrize(("flag", "field", "suggestion"), _SIZE_OPTIONS)
    def test_nonpositive_size_rejected(self, flag, field, suggestion, value, num_replicas):
        config = get_config()
        for name in config.data.train_files:
            Path(config.get_training_file_path(name)).touch()
        args = _parse(["train", flag, value])
        # The standalone utility applies overrides before asking for suggestions.
        apply_args_to_config(args)
        errors = collect_validation_errors(args, num_replicas)
        field_errors = [e for e in errors if e.field == field]
        assert len(field_errors) == 1
        error = field_errors[0]
        assert error.cli_flag == flag
        assert error.message == f"{flag} must be >= 1, got {value}"
        assert (error.fix_kind, error.min_val) == ("clamp_low", 1)
        assert propose_simple_fix(error) == suggestion
        assert f"      {flag} {suggestion}" in _build_suggestion_block(
            field_errors, num_replicas, args
        )
        assert (
            collect_validation_errors(_parse(["train", flag, str(suggestion)]), num_replicas) == []
        )

    @pytest.mark.parametrize(
        ("argv", "field"),
        [
            ([flag, "1"], field)
            for flag, field, _ in _SIZE_OPTIONS
            if flag not in {"--width-bin", "--vae-dense-layer-size"}
        ]
        + [
            (
                ["--width-bin", "1", "--downsample-factor", "1", "--vae-dense-layer-size", "1"],
                "data.width_bin",
            ),
            (
                ["--vae-dense-layer-size", "1", "--width-bin", str(_DATA.downsample_factor)],
                "beta_vae.dense_layer_size",
            ),
            (["--vae-kernel-size", "1", "1"], "beta_vae.kernel_size"),
            (["--rf-n-jobs", "1"], "rf.n_jobs"),
            (["--latent-viz-step-interval", "1"], "training.latent_viz_step_interval"),
        ],
    )
    def test_one_is_accepted_by_size_bound(self, argv, field):
        errors = collect_validation_errors(_parse(["train", *argv]), 4)
        # Batch and sample divisibility can require coordinated changes.
        assert not any(
            e.field == field and e.fix_kind not in {"cross_param", "divisibility"} for e in errors
        )

    @pytest.mark.parametrize(
        ("argv", "division"),
        [
            (["--width-bin", "4", "--vae-dense-layer-size", "0"], "4 // 8"),
            (["--downsample-factor", "8192"], "4096 // 8192"),
            (["--width-bin", "4", "--downsample-factor", "16"], "4 // 16"),
        ],
    )
    def test_zero_width_frame_is_rejected(self, argv, division):
        errors = collect_validation_errors(_parse(["train", *argv]), 4)
        frame_errors = [
            e for e in errors if e.field in {"data.width_bin", "data.downsample_factor"}
        ]
        assert [(e.field, e.message) for e in frame_errors] == [
            (
                "data.width_bin",
                "The downsampled frame (--width-bin // --downsample-factor) "
                f"must be at least 1 bin wide, got {division} = 0",
            )
        ]
        dense_errors = [e for e in errors if e.field == "beta_vae.dense_layer_size"]
        if "--vae-dense-layer-size" in argv:
            assert len(dense_errors) == 1
            assert dense_errors[0].message == "--vae-dense-layer-size must be >= 1, got 0"
        else:
            assert dense_errors == []

    @pytest.mark.parametrize("kernel", [("0", "3"), ("3", "-1")])
    def test_nonpositive_kernel_size_rejected(self, kernel):
        errors = collect_validation_errors(_parse(["train", "--vae-kernel-size", *kernel]), None)
        assert any(e.field == "beta_vae.kernel_size" for e in errors)

    @pytest.mark.parametrize(
        ("flag", "field"),
        [
            ("--rf-n-jobs", "rf.n_jobs"),
            ("--latent-viz-step-interval", "training.latent_viz_step_interval"),
        ],
    )
    def test_zero_rejected_for_nonzero_settings(self, flag, field):
        errors = collect_validation_errors(_parse(["train", flag, "0"]), None)
        assert any(e.field == field and e.fix_kind == "clamp_low" for e in errors)

    def test_dense_layer_suggestion_is_the_frame_width_when_there_is_one(self):
        # 2048 // 8 = 256: not the default (512), which the default-width case cannot tell apart.
        argv = ["train", "--width-bin", "2048", "--vae-dense-layer-size", "0"]
        errors = collect_validation_errors(_parse(argv), 4)
        (error,) = [e for e in errors if e.field == "beta_vae.dense_layer_size"]
        assert (error.fix_kind, error.min_val, propose_simple_fix(error)) == ("clamp_low", 1, 256)

    def test_rf_jobs_range_message_does_not_offer_zero(self, monkeypatch):
        monkeypatch.setattr(cli.os, "cpu_count", lambda: 4)
        errors = collect_validation_errors(_parse(["train", "--rf-n-jobs", "-2"]), 4)
        assert [e.message for e in errors if e.field == "rf.n_jobs"] == [
            "--rf-n-jobs must be -1 or between 1 and cpu_count (4), got -2"
        ]

    @pytest.mark.parametrize(
        ("argv", "field", "message"),
        [
            (
                ["--latent-viz-umap-n-neighbors", "1", "15"],
                "training.latent_viz_umap_n_neighbors",
                "--latent-viz-umap-n-neighbors entries must be >= 2, got [1, 15]",
            ),
            (
                ["--latent-viz-umap-n-neighbors", "0"],
                "training.latent_viz_umap_n_neighbors",
                "--latent-viz-umap-n-neighbors entries must be >= 2, got [0]",
            ),
            (
                ["--latent-viz-umap-min-dist", "-0.1", "0.5"],
                "training.latent_viz_umap_min_dist",
                "--latent-viz-umap-min-dist entries must be between 0 and 1, got [-0.1, 0.5]",
            ),
            (
                ["--latent-viz-umap-min-dist", "1.01"],
                "training.latent_viz_umap_min_dist",
                "--latent-viz-umap-min-dist entries must be between 0 and 1, got [1.01]",
            ),
        ],
    )
    def test_umap_sweep_values_umap_would_refuse_are_rejected(self, argv, field, message):
        # umap-learn raises for these when the first latent plot fits, after a round trained.
        errors = collect_validation_errors(_parse(["train", *argv]), 4)
        assert [(e.message, e.fix_kind) for e in errors if e.field == field] == [
            (message, "format")
        ]

    @pytest.mark.parametrize(
        "argv",
        [
            ["--latent-viz-umap-n-neighbors", "2", "500"],
            ["--latent-viz-umap-min-dist", "0", "1"],
        ],
    )
    def test_umap_sweep_values_at_the_bounds_are_accepted(self, argv):
        errors = collect_validation_errors(_parse(["train", *argv]), 4)
        assert not [e for e in errors if e.field.startswith("training.latent_viz_umap")]

    @pytest.mark.parametrize("schedule", ["exponential", "step"])
    def test_zero_rounds_reported_against_total(self, schedule, monkeypatch):
        config = get_config()
        for name in config.data.train_files:
            Path(config.get_training_file_path(name)).touch()
        monkeypatch.setattr(cli, "_resolve_num_replicas", lambda args: 4)

        with pytest.raises(ValueError, match="--num-training-rounds must be >= 1, got 0") as exc:
            cli.validate_args(
                _parse(["train", "--num-training-rounds", "0", "--curriculum-schedule", schedule])
            )
        original_errors = str(exc.value).split("\n\n", 1)[0]
        assert "--start-round" not in original_errors
        assert "--step-easy-rounds" not in original_errors
        assert "--step-hard-rounds" not in original_errors
        assert "      --num-training-rounds 1" in str(exc.value)

        monkeypatch.setattr(config.training, "num_training_rounds", 0)
        with pytest.raises(ValueError, match="--num-training-rounds must be >= 1, got 0"):
            cli.validate_args(_parse(["train"]))
        cli.validate_args(_parse(["train", "--num-training-rounds", "1"]))

    def test_start_round_still_checked_for_valid_total(self):
        errors = collect_validation_errors(
            _parse(["train", "--num-training-rounds", "1", "--start-round", "2"]), None
        )
        assert any(e.field == "checkpoint.start_round" and e.max_val == 1 for e in errors)

    @pytest.mark.parametrize(
        "flags",
        [
            [],
            ["--num-training-rounds", "1"],
            [
                "--num-training-rounds",
                "1",
                "--curriculum-schedule",
                "step",
                "--step-easy-rounds",
                "0",
                "--step-hard-rounds",
                "1",
            ],
            [
                "--rf-n-jobs",
                "-1",
                "--latent-viz-step-interval",
                "-1",
                "--retry-delay",
                "0",
                "--nccl-num-packs",
                "0",
                "--plot-injection-subsampling-count",
                "0",
                "--latent-viz-gif-max-frames",
                "0",
                "--latent-viz-gif-duration-ms",
                "0",
            ],
        ],
    )
    def test_training_boundaries_and_defaults_validate(self, flags, monkeypatch):
        config = get_config()
        for name in config.data.train_files:
            Path(config.get_training_file_path(name)).touch()
        monkeypatch.setattr(cli, "_resolve_num_replicas", lambda args: 4)
        cli.validate_args(_parse(["train", *flags]))

    def test_v2_ignores_legacy_background_sizes(self):
        errors = collect_validation_errors(
            _parse(
                [
                    "train",
                    "--generator",
                    "v2",
                    "--num-target-backgrounds",
                    "0",
                    "--background-load-chunk-size",
                    "0",
                    "--max-chunks-per-file",
                    "0",
                ]
            ),
            None,
        )
        assert errors == []

    def test_deterministic_inference_accepts_zero_mc_draws(self, monkeypatch):
        config = get_config()
        for name in config.data.test_files:
            Path(config.get_test_file_path(name)).touch()
        monkeypatch.setattr(cli, "_resolve_num_replicas", lambda args: None)
        cli.validate_args(
            _parse(["inference", "--decision-score", "deterministic", "--mc-draws", "0"])
        )


@pytest.mark.parametrize(
    ("argv", "field", "kind", "fix"),
    [
        (["--vae-latent-dim", "0"], "beta_vae.latent_dim", "clamp_low", "--vae-latent-dim 1"),
        (["--rf-n-estimators", "0"], "rf.n_estimators", "clamp_low", "--rf-n-estimators 1"),
        (["--rf-n-jobs", "0"], "rf.n_jobs", "clamp_low", "--rf-n-jobs 1"),
        (["--rf-n-jobs", "-2"], "rf.n_jobs", "range", "--rf-n-jobs -1"),
        (["--rf-n-jobs", "5"], "rf.n_jobs", "range", "--rf-n-jobs 4"),
        (
            ["--width-bin", "2048"],
            "beta_vae.dense_layer_size",
            "range",
            "--vae-dense-layer-size 256",
        ),
        (["--rf-seed", "-1"], "rf.seed", "clamp_low", "--rf-seed 0"),
    ],
)
def test_custom_suggestion_flags_match_utility_output(argv, field, kind, fix, monkeypatch, capsys):
    config = get_config()
    for name in config.data.train_files:
        Path(config.get_training_file_path(name)).touch()
    monkeypatch.setattr(cli, "_resolve_num_replicas", lambda args: 1)
    monkeypatch.setattr(cli.os, "cpu_count", lambda: 4)
    args = _parse(["train", *argv])
    errors = collect_validation_errors(args, 1)
    assert [(e.field, e.fix_kind) for e in errors] == [(field, kind)]
    # The message and the suggestion name the same option.
    assert errors[0].cli_flag == fix.split()[0]
    assert errors[0].cli_flag in errors[0].message
    with pytest.raises(ValueError) as exc:
        cli.validate_args(args)
    assert str(exc.value).split("report):\n", 1)[1].splitlines() == [f"      {fix}"]

    script = Path(__file__).resolve().parents[2] / "utils" / "find_optimal_configs.py"
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(sys, "argv", [str(script), "train", *argv])
    main = runpy.run_path(str(script))["main"]
    assert main() == 1
    suggestions = capsys.readouterr().out.split(
        "Proposed pipeline CLI flags to apply all fixes:\n", 1
    )[1]
    assert suggestions.splitlines() == [f"  {fix}"]


def test_validate_args_suggests_fixes_for_unapplied_overrides(monkeypatch):
    config = get_config()
    for name in config.data.train_files:
        Path(config.get_training_file_path(name)).touch()
    monkeypatch.setattr(cli, "_resolve_num_replicas", lambda args: 4)
    args = _parse(["train", *_SMOKE_FLAGS_5_REPLICAS])
    before = config.to_dict()

    with pytest.raises(ValueError) as exc:
        cli.validate_args(args)

    assert config.to_dict() == before
    assert "Suggested fixes" in str(exc.value)
    suggestions = str(exc.value).split("report):\n", 1)[1]
    assert [line.rstrip(" \\").strip() for line in suggestions.splitlines()] == [
        "--effective-batch-size 16",
        "--per-replica-val-batch-size 5",
    ]


def test_validate_args_suggests_fixes_when_defaults_also_violate_constraints(monkeypatch):
    config = get_config()
    for name in config.data.train_files:
        Path(config.get_training_file_path(name)).touch()
    monkeypatch.setattr(cli, "_resolve_num_replicas", lambda args: 8)
    assert _cross_param_errors(_parse(["train"]), 8)
    # The per-label cut is 64 of 78, giving 256 VAE training rows and 56 validation rows.
    argv = [
        "train",
        "--num-samples-beta-vae",
        "312",
        "--num-samples-rf",
        "336",
        "--train-val-split",
        "0.83",
        "--per-replica-batch-size",
        "4",
        "--per-replica-val-batch-size",
        "7",
        "--latent-viz-num-cadences-per-type",
        "14",
        "--effective-batch-size",
    ]
    cli.validate_args(_parse([*argv, "32"]))

    with pytest.raises(ValueError) as exc:
        cli.validate_args(_parse([*argv, "31"]))

    assert "Suggested fixes" in str(exc.value)
    assert str(exc.value).split("report):\n", 1)[1].splitlines() == [
        "      --effective-batch-size 32"
    ]


@pytest.mark.parametrize(
    ("flags", "replicas", "violation", "error_kinds"),
    [
        pytest.param(
            _SMOKE_FLAGS_5_REPLICAS, 4, "must be divisible by", ["cross_param"] * 4, id="smoke"
        ),
        pytest.param(
            ["--effective-batch-size", "520", "--num-samples-rf", "1024"],
            4,
            "num_samples_rf * (1 - train_val_split)",
            None,
            id="rf-validation-floor",
        ),
        pytest.param(
            ["--latent-viz-num-cadences-per-type", "25024"],
            4,
            "num_samples_beta_vae * (1 - train_val_split)",
            None,
            id="latent-validation-limit",
        ),
        # The count also breaks a simple rule. On one replica the solver could keep it and fit
        # the validation batch to it, which the simple fix would then break: it must move the
        # count to a value that passes both, and its value is the one proposal for that option.
        pytest.param(
            ["--num-samples-rf", "99870"],
            1,
            "must be divisible by per_replica_val_batch_size",
            ["cross_param", "divisibility"],
            id="count-not-a-multiple-of-four",
        ),
        # The same far from the solver's grid, where no grid count fits the latent batch: the
        # count's neighbouring multiples of 4 have to be candidates.
        pytest.param(
            [
                "--num-samples-beta-vae",
                "625006",
                "--per-replica-batch-size",
                "1",
                "--effective-batch-size",
                "1",
                "--latent-viz-num-cadences-per-type",
                "31000",
            ],
            1,
            "must be divisible by per_replica_val_batch_size",
            None,
            id="count-off-the-grid",
        ),
    ],
)
def test_solver_proposals_name_real_options_on_both_surfaces(
    flags, replicas, violation, error_kinds, monkeypatch, capsys
):
    """A cross-replica violation: each emitter prints the solver's fix under options that exist."""
    config = get_config()
    for name in config.data.train_files:
        Path(config.get_training_file_path(name)).touch()
    argv = ["train", *flags]
    args = _parse(argv)
    monkeypatch.setattr(cli, "_resolve_num_replicas", lambda args: replicas)
    errors = collect_validation_errors(args, replicas)
    if error_kinds is not None:
        assert sorted(e.fix_kind for e in errors) == error_kinds
    assert any(e.extra.get("cross_replica") is True and violation in e.message for e in errors)
    train = next(
        action.choices
        for action in setup_argument_parser()._actions
        if isinstance(action, argparse._SubParsersAction)
    )["train"]
    destinations = {
        option: action.dest for action in train._actions for option in action.option_strings
    }
    solver_fields = {*cli._CROSS_PARAM_FIELDS, "train_val_split"}

    def proposals(lines):
        # One "--flag value" per line; every line but the last ends in a continuation.
        return sorted(tuple(line.split()[:2]) for line in lines)

    with pytest.raises(ValueError) as exc:
        cli.validate_args(args)
    assert "Suggested fixes" in str(exc.value)
    inline_block = str(exc.value).split("report):\n", 1)[1]
    inline = proposals(inline_block.splitlines())
    script = Path(__file__).resolve().parents[2] / "utils" / "find_optimal_configs.py"
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(sys, "argv", [str(script), "--num-gpus", str(replicas), *argv])
    assert runpy.run_path(str(script))["main"]() == 1
    printed = capsys.readouterr().out.split("Proposed pipeline CLI flags to apply all fixes:\n", 1)[
        1
    ]
    utility = proposals(printed.splitlines())
    # The same options with the same values on both surfaces, each a solver field's own
    # option, and together a fix: applied to the command line they leave no violation.
    assert inline and inline == utility
    assert len({flag for flag, _ in inline}) == len(inline)
    for flag, _ in inline:
        assert destinations.get(flag) in solver_fields, flag
    fixed = _parse([*argv, *(part for pair in inline for part in pair)])
    assert collect_validation_errors(fixed, replicas) == []


@pytest.mark.parametrize(
    ("field", "count", "others"),
    [
        ("num_samples_rf", 99866, {}),
        ("num_samples_rf", 99869, {}),
        (
            "num_samples_beta_vae",
            625006,
            {"per_replica_batch_size": 1, "effective_batch_size": 1, "latent_total": 124000},
        ),
    ],
)
def test_solver_moves_a_count_to_a_neighbouring_multiple_of_four(field, count, others):
    """The check refuses such a count; the grid alone would move it by hundreds of rows or fail."""
    defaults = _parse(["train", "--generator", "legacy"])
    base = cli._cross_param_base(defaults, get_config().training) | {field: count} | others
    solution = _solve_cross_param_constraints(base, [1])
    assert solution is not None
    assert solution[field] % 4 == 0 and abs(solution[field] - count) < 4
    assert _check_cross_constraints(
        **solution, num_replicas_list=[1], latent_total=base["latent_total"]
    )


@pytest.mark.parametrize("generator_flag", [["--generator", "v2"], []], ids=["cli", "config"])
def test_v2_replica_errors_skip_solver_on_both_surfaces(generator_flag, monkeypatch, capsys):
    if not generator_flag:
        monkeypatch.setattr(get_config().training, "generator", "v2")
    argv = ["train", *generator_flag, "--effective-batch-size", "520"]
    args = _parse(argv)
    monkeypatch.setattr(cli, "_resolve_num_replicas", lambda args: 4)
    solver = Mock(wraps=cli._solve_cross_param_constraints)
    monkeypatch.setattr(cli, "_solve_cross_param_constraints", solver)
    [error] = [e for e in collect_validation_errors(args, 4) if e.extra.get("cross_replica")]

    with pytest.raises(ValueError) as exc:
        cli.validate_args(args)
    assert error.message in str(exc.value)
    assert "Suggested fixes" not in str(exc.value)

    script = Path(__file__).resolve().parents[2] / "utils" / "find_optimal_configs.py"
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(sys, "argv", [str(script), "--num-gpus", "4", *argv])
    assert runpy.run_path(str(script))["main"]() == 1
    output = capsys.readouterr().out
    assert error.message in output
    note = (
        "No coordinated fix is computed for generator v2 "
        "(its row partitions are not modelled by the solver)."
    )
    assert str(exc.value).splitlines().count(note) == 1
    assert output.splitlines().count(note) == 1
    assert "Proposed pipeline CLI flags" not in output
    solver.assert_not_called()


@pytest.fixture
def suggestion_inputs(make_inference_csv):
    config = get_config()
    for name in config.data.train_files:
        Path(config.get_training_file_path(name)).touch()
    return make_inference_csv("suggestions.csv").name


def _suggestion_argv(body):
    return [
        token
        for line in body.splitlines()
        if line.lstrip().startswith("--")
        for token in shlex.split(line.strip().rstrip("\\"))
    ]


@pytest.fixture
def printed_suggestion_blocks(monkeypatch, capsys):
    script = Path(__file__).resolve().parents[2] / "utils" / "find_optimal_configs.py"
    monkeypatch.setattr(sys, "path", sys.path.copy())
    main = runpy.run_path(str(script))["main"]

    def run(argv, replicas):
        with monkeypatch.context() as isolated:
            isolated.setattr(cli, "_resolve_num_replicas", lambda args: replicas)
            with pytest.raises(ValueError, match="Invalid arguments detected") as exc:
                cli.validate_args(_parse(argv))
            inline = str(exc.value).partition("\n\n")[2]
            inline = inline.removeprefix(
                "Suggested fixes (run `python utils/find_optimal_configs.py` for the full report):\n"
            )
            isolated.setattr(Config, "_instance", None)
            isolated.setattr(sys, "argv", [str(script), "--num-gpus", str(replicas), *argv])
            assert main() == 1
            output = capsys.readouterr().out
        _, _, closing = output.rpartition("-" * 80 + "\n")
        heading, _, utility = closing.strip().partition("\n")
        return inline, utility, heading, output

    return run


@pytest.mark.parametrize(
    ("replicas", "command", "expected", "partial"),
    [
        pytest.param(
            1,
            "train --num-samples-rf 99869 --per-replica-val-batch-size 1",
            "--num-samples-rf 99868",
            False,
            id="two-rf-rules",
        ),
        pytest.param(
            3,
            "train --num-samples-rf 99870 --per-replica-val-batch-size 1",
            "--num-samples-rf 102528",
            False,
            id="new-replica-error",
        ),
        pytest.param(
            1,
            "inference --inference-files suggestions.csv --stamp-width 4101",
            "--stamp-width 4096",
            False,
            id="two-stamp-rules",
        ),
        pytest.param(
            1,
            "train --num-samples-beta-vae 625001 --train-val-split .5 "
            "--per-replica-batch-size 3 --effective-batch-size 3 --per-replica-val-batch-size 1 "
            "--latent-viz-num-cadences-per-type 76000",
            "--num-samples-beta-vae 625000",
            True,
            id="exhausted-grid",
        ),
        pytest.param(
            1,
            "inference --inference-files suggestions.csv --stamp-width 0",
            "--stamp-width 4096",
            False,
            id="zero-stamp-width",
        ),
        pytest.param(
            1,
            "inference --inference-files suggestions.csv --stamp-width -8",
            "--stamp-width 4096",
            False,
            id="negative-stamp-width",
        ),
        pytest.param(
            1,
            "train --num-samples-beta-vae 625000 --train-val-split .5 "
            "--per-replica-batch-size 3 --effective-batch-size 3 --per-replica-val-batch-size 1 "
            "--latent-viz-num-cadences-per-type 76000",
            "",
            True,
            id="exhausted-grid-without-changes",
        ),
        pytest.param(
            1,
            "train --generator v2 --num-samples-beta-vae 1092 --num-samples-rf 1351 "
            "--per-replica-val-batch-size 16 --latent-viz-num-cadences-per-type 10 "
            "--train-val-split=1 --curriculum-schedule bogus",
            "--num-samples-rf 1352 --curriculum-schedule exponential",
            False,
            id="preexisting-v2-error-with-changed-message",
        ),
        pytest.param(
            1,
            "inference --inference-files suggestions.csv --stamp-width 100 "
            "--detection-window-size 120 --detection-step-size 150",
            "--stamp-width 4096 --detection-step-size 120",
            False,
            id="chained-detection-rules",
        ),
        pytest.param(
            1,
            "inference --inference-files suggestions.csv --hf-repo-id invalid --overlap-fraction 2",
            "--overlap-fraction 1",
            False,
            id="preexisting-manual-error",
        ),
    ],
)
def test_inline_and_utility_print_the_same_revalidated_set(
    replicas,
    command,
    expected,
    partial,
    suggestion_inputs,
    printed_suggestion_blocks,
):
    argv = shlex.split(command)
    inline, utility, heading, output = printed_suggestion_blocks(argv, replicas)
    assert [line.strip() for line in inline.splitlines()] == [
        line.strip() for line in utility.splitlines()
    ]
    assert _suggestion_argv(inline) == shlex.split(expected)
    remaining = collect_validation_errors(_parse([*argv, *_suggestion_argv(inline)]), replicas)

    assert ("These changes do not resolve every problem above." in inline) == bool(
        partial and expected
    )
    if partial:
        [error] = remaining
        assert (error.message in inline) == bool(expected)
        assert inline.count("No valid configuration found within search ranges.") == 1
        assert heading == (
            "Proposed pipeline CLI flags (partial, see below):"
            if expected
            else "No automated fixes proposed (violations require manual resolution)."
        )
    else:
        assert heading == "Proposed pipeline CLI flags to apply all fixes:"
        if "--hf-repo-id" in argv:
            [error] = remaining
            assert error.fix_kind == "format" and propose_simple_fix(error) is None
        elif "v2" in argv:
            assert any("1352" in error.message for error in remaining)
        else:
            assert not remaining
    if "4101" in argv:
        assert "suggested for this violation alone: 4104" in output
    if "102528" in expected:
        assert "Searched for a coordinated patch across 1 replica count(s)." in output
        assert "Replica-coupled options in the proposed set:" in output


def test_revalidated_suggestions_property(suggestion_inputs, printed_suggestion_blocks):
    rng = random.Random(572)
    parser = setup_argument_parser()
    for index in range(120):
        replicas = index % 8 + 1
        generator = "legacy" if (index // 8) % 2 == 0 else "v2"
        if index % 3:
            argv = [
                "train",
                f"--generator={generator}",
                "--n-processes=0",
                f"--num-samples-rf={rng.randrange(150, 350)}",
                f"--num-samples-beta-vae={rng.randrange(150, 350)}",
                f"--effective-batch-size={rng.choice([3, 4, 16, 32])}",
                f"--per-replica-batch-size={rng.choice([-1, 0, 1, 2, 3, 4])}",
                f"--per-replica-val-batch-size={rng.choice([1, 2, 3, 4])}",
                "--latent-viz-num-cadences-per-type=5",
            ]
        else:
            argv = [
                "inference",
                f"--inference-files={suggestion_inputs}",
                "--n-processes=0",
                f"--stamp-width={rng.choice([-8, 0, rng.randrange(4080, 4112)])}",
                f"--detection-window-size={rng.randrange(4080, 4112)}",
                f"--overlap-fraction={rng.choice([-1, 0, 1, 2])}",
            ]
        args = parser.parse_args(argv)
        errors = collect_validation_errors(args, replicas)
        assert errors
        keys = {(error.field, error.fix_kind, error.cli_flag) for error in errors}
        inline, utility, heading, _ = printed_suggestion_blocks(argv, replicas)
        assert [line.strip() for line in inline.splitlines()] == [
            line.strip() for line in utility.splitlines()
        ]
        for block in (inline, utility):
            tokens = _suggestion_argv(block)
            assert tokens
            fixed = parser.parse_args([*argv, *tokens])
            remaining = collect_validation_errors(fixed, replicas)
            unresolved = [
                error.message
                for error in remaining
                if propose_simple_fix(error) is not None
                or cli._should_solve_cross_replica([error], fixed, get_config().training)
                or (error.field, error.fix_kind, error.cli_flag) not in keys
            ]
            assert ("These changes do not resolve every problem above." in block) == bool(
                unresolved
            ), argv
            assert ("partial, see below" in heading) == bool(unresolved), argv
            if "These changes do not resolve every problem above." not in block:
                # Independent of how "unresolved" is defined: nothing a proposer can still
                # act on is left by a set that is not called partial.
                assert [e for e in remaining if propose_simple_fix(e) is not None] == [], argv
            listed = [
                line.strip().removeprefix("- ")
                for line in block.splitlines()
                if line.strip().startswith("- ") and "more problem(s) remain." not in line
            ]
            assert listed == unresolved[:3], argv


def test_utility_suggestions_hold_for_every_requested_replica_count(
    suggestion_inputs, monkeypatch, capsys
):
    # The utility checks one set against several replica counts at once (--num-gpus a,b):
    # its header must say "partial" exactly when a count still has an unresolved error.
    script = Path(__file__).resolve().parents[2] / "utils" / "find_optimal_configs.py"
    monkeypatch.setattr(sys, "path", sys.path.copy())
    main = runpy.run_path(str(script))["main"]
    rng = random.Random(5722)
    parser = setup_argument_parser()
    complete = partial = 0
    for _ in range(24):
        counts = sorted(rng.sample(range(1, 9), 2))
        argv = [
            "train",
            "--n-processes=0",
            f"--num-samples-rf={rng.randrange(99860, 99880)}",
            f"--per-replica-val-batch-size={rng.choice([1, 2, 3])}",
            f"--effective-batch-size={rng.choice([3072, 3073, 4096])}",
        ]
        args = parser.parse_args(argv)
        keys = {
            (error.field, error.fix_kind, error.cli_flag)
            for count in counts
            for error in collect_validation_errors(args, count)
        }
        if not keys:
            continue
        with monkeypatch.context() as isolated:
            isolated.setattr(Config, "_instance", None)
            isolated.setattr(
                sys, "argv", [str(script), "--num-gpus", ",".join(map(str, counts)), *argv]
            )
            assert main() == 1
            output = capsys.readouterr().out
        _, _, closing = output.rpartition("-" * 80 + "\n")
        heading, _, block = closing.strip().partition("\n")
        tokens = _suggestion_argv(block)
        if not tokens:
            continue
        fixed = parser.parse_args([*argv, *tokens])
        remaining = [error for count in counts for error in collect_validation_errors(fixed, count)]
        unresolved = [
            error.message
            for error in remaining
            if propose_simple_fix(error) is not None
            or cli._should_solve_cross_replica([error], fixed, get_config().training)
            or (error.field, error.fix_kind, error.cli_flag) not in keys
        ]
        assert ("partial, see below" in heading) == bool(unresolved), (argv, counts)
        if "partial, see below" not in heading:
            assert [e for e in remaining if propose_simple_fix(e) is not None] == [], argv
        assert ("These changes do not resolve every problem above." in block) == bool(unresolved), (
            argv,
            counts,
        )
        complete += not unresolved
        partial += bool(unresolved)
    # The sample must exercise the claim, not skip past it.
    assert complete >= 10, (complete, partial)


def test_suggestions_accept_a_namespace_missing_a_proposed_destination(suggestion_inputs):
    args = argparse.Namespace(command="inference", inference_files=[suggestion_inputs])
    get_config().inference.stamp_width = 0
    result = cli.build_suggestion_set(args, [1], collect_validation_errors(args, 1))
    assert result.flags == {"--stamp-width": 4096}
    assert result.complete


@pytest.mark.parametrize("find_final_patch", [True, False], ids=["patch-found", "search-exhausted"])
def test_search_note_describes_the_final_solver_base(
    find_final_patch, suggestion_inputs, monkeypatch
):
    args = _parse(["train", "--num-samples-rf", "99869", "--per-replica-val-batch-size", "1"])

    def solve(base, replica_counts):
        if find_final_patch and base["num_samples_rf"] == 99868:
            return {**base, "num_samples_rf": 102528}
        return None

    solver = Mock(side_effect=solve)
    monkeypatch.setattr(cli, "_solve_cross_param_constraints", solver)
    result = cli.build_suggestion_set(args, [3], collect_validation_errors(args, 3))

    assert [call.args[0]["num_samples_rf"] for call in solver.call_args_list] == [99869, 99868]
    assert result.searched
    assert result.coordinated == find_final_patch
    assert result.complete == find_final_patch
    assert result.flags == {"--num-samples-rf": 102528 if find_final_patch else 99868}
    assert result.notes == (
        [] if find_final_patch else ["No valid configuration found within search ranges."]
    )


def test_v2_skip_note_disappears_when_a_simple_fix_clears_the_replica_error():
    args = _parse(
        shlex.split(
            "train --generator v2 --num-samples-beta-vae 400 --num-samples-rf 19 "
            "--per-replica-batch-size 1 --effective-batch-size 1 "
            "--per-replica-val-batch-size 6 --latent-viz-num-cadences-per-type 3"
        )
    )
    errors = collect_validation_errors(args, 1)
    [replica_error] = [error for error in errors if error.extra.get("cross_replica")]
    assert "v2 RF validation and test rows (5)" in replica_error.message

    result = cli.build_suggestion_set(args, [1], errors)

    assert result.flags == {"--num-samples-rf": 20}
    assert not result.remaining
    assert not result.notes
    assert not result.searched


def test_suggestion_round_applies_only_the_first_simple_proposal(monkeypatch):
    args = _parse(["inference", "--n-processes", "0", "--stamp-width", "0"])
    errors = [
        cli.ValidationError("manager.n_processes", 0, "processes", "clamp_low"),
        cli.ValidationError("inference.stamp_width", 0, "stamp width", "clamp_low"),
    ]
    monkeypatch.setattr(cli, "_MAX_SUGGESTION_ROUNDS", 1)
    monkeypatch.setattr(cli, "propose_simple_fix", lambda error: 1)
    recheck = Mock(return_value=errors[1:])
    monkeypatch.setattr(cli, "collect_validation_errors", recheck)

    result = cli.build_suggestion_set(args, [1], errors)

    assert result.flags == {"--n-processes": 1}
    assert not result.complete
    (candidate, _), _ = recheck.call_args
    assert (candidate.n_processes, candidate.stamp_width) == (1, 0)


def test_a_proposal_for_a_flag_the_subcommand_lacks_is_skipped():
    # A check that names a flag its parser does not have must not turn the validation
    # report into a KeyError: the proposal is not applied and the error stays unresolved.
    args = _parse(["inference", "--n-processes", "1"])
    error = cli.ValidationError("training.not_an_option", 0, "made up", "clamp_low", min_val=1)
    assert error.cli_flag == "--not-an-option"
    assert propose_simple_fix(error) == 1

    result = cli.build_suggestion_set(args, [1], [error])

    assert result.flags == {}
    assert result.unresolved == [error]
    assert result.status_lines() == []


def test_a_coordinated_patch_with_an_unknown_flag_is_not_applied_in_part(monkeypatch):
    args = _parse(["train", "--num-samples-rf", "100"])
    error = cli.ValidationError(
        "training.num_samples_rf", 100, "replica rule", "cross_param", extra={"cross_replica": True}
    )
    monkeypatch.setattr(cli, "collect_validation_errors", Mock(return_value=[error]))
    monkeypatch.setattr(
        cli,
        "_solve_cross_param_constraints",
        lambda base, counts: {
            **base,
            "num_samples_rf": 104,
            "effective_batch_size": base["effective_batch_size"] * 2,
        },
    )
    real_flag_for = cli.cli_flag_for
    monkeypatch.setattr(
        cli,
        "cli_flag_for",
        lambda field, flag=None: (
            "--not-an-option" if field == "training.num_samples_rf" else real_flag_for(field, flag)
        ),
    )

    result = cli.build_suggestion_set(args, [1], [error])

    # Not the half of the patch whose flag the parser knows.
    assert result.flags == {}
    assert not result.coordinated
    assert result.unresolved == [error]


def test_coordinated_search_has_a_bound_of_its_own(monkeypatch):
    # Every round moves a replica-coupled option, so every round offers the solver a new
    # base. It is consulted for the first few only, and no note claims a search of the
    # final base that never ran.
    args = _parse(["train", "--num-samples-rf", "100"])

    def collect(candidate, replicas):
        value = candidate.num_samples_rf
        return [
            cli.ValidationError(
                "training.num_samples_rf",
                value,
                f"replica rule at {value}",
                "cross_param",
                extra={"cross_replica": True},
            ),
            cli.ValidationError(
                "training.num_samples_rf",
                value,
                f"simple rule at {value}",
                "clamp_low",
                min_val=value + 4,
            ),
        ]

    errors = collect(args, 1)
    monkeypatch.setattr(cli, "collect_validation_errors", Mock(side_effect=collect))
    solver = Mock(return_value=None)
    monkeypatch.setattr(cli, "_solve_cross_param_constraints", solver)

    result = cli.build_suggestion_set(args, [1], errors)

    assert solver.call_count == cli._MAX_SUGGESTION_SOLVES == 8
    assert result.flags == {"--num-samples-rf": 100 + 4 * cli._MAX_SUGGESTION_ROUNDS}
    assert not result.complete
    assert result.searched
    assert result.notes == []


def test_suggestion_loop_stops_on_a_repeated_state(suggestion_inputs, monkeypatch):
    monkeypatch.setattr(get_config().data, "width_bin", 4097)
    args = _parse(["inference", "--inference-files", suggestion_inputs, "--stamp-width", "4099"])
    errors = collect_validation_errors(args, 1)
    collect = Mock(wraps=collect_validation_errors)
    monkeypatch.setattr(cli, "collect_validation_errors", collect)

    result = cli.build_suggestion_set(args, [1], errors)

    assert not result.complete
    assert collect.call_count == 2
    assert result.flags == {"--stamp-width": 4096}
    assert "must equal" in result.unresolved[0].message
    assert args.stamp_width == 4099


def test_suggestion_loop_bounds_distinct_states_and_lists_three_errors(monkeypatch):
    args = _parse(["inference", "--n-processes", "0"])

    def collect(candidate, replicas):
        value = candidate.n_processes
        return [
            cli.ValidationError(
                "manager.n_processes",
                value,
                f"problem {index} at {value}",
                "clamp_low",
                min_val=value + 1,
            )
            for index in range(5)
        ]

    errors = collect(args, 1)
    stub = Mock(side_effect=collect)
    monkeypatch.setattr(cli, "collect_validation_errors", stub)

    block = _build_suggestion_block(errors, 1, args)

    assert stub.call_count == cli._MAX_SUGGESTION_ROUNDS == 64
    assert _suggestion_argv(block) == ["--n-processes", str(cli._MAX_SUGGESTION_ROUNDS)]
    assert "These changes do not resolve every problem above." in block
    assert block.count("  - problem ") == 3
    assert "2 more problem(s) remain." in block
    assert args.n_processes == 0


@pytest.mark.parametrize(
    ("argv", "violation", "fix"),
    [
        pytest.param(
            [
                "inference",
                "--per-replica-batch-size",
                "100",
                "--decision-score",
                "mc_mean",
                "--screening-threshold",
                "0.9",
                "--classification-threshold",
                "0.5",
            ],
            "--screening-threshold (0.9) must not exceed --classification-threshold (0.5)",
            None,
            id="inference-thresholds",
        ),
        pytest.param(
            ["train", "--unseeded", "--seed", "1", "--per-replica-batch-size", "0"],
            "--unseeded and --seed are mutually exclusive",
            f"--per-replica-batch-size {TrainingConfig().per_replica_batch_size}",
            id="seed-conflict-and-nonpositive-batch",
        ),
        pytest.param(
            ["train", "--unseeded", "--seed", "1"],
            "--unseeded and --seed are mutually exclusive",
            None,
            id="seed-conflict-with-valid-sizes",
        ),
    ],
)
def test_unrelated_cross_parameter_errors_do_not_trigger_solver(
    argv, violation, fix, monkeypatch, capsys
):
    config = get_config()
    for name in config.data.train_files:
        Path(config.get_training_file_path(name)).touch()
    for name in config.data.test_files:
        Path(config.get_test_file_path(name)).touch()
    before = config.to_dict()
    monkeypatch.setattr(cli, "_resolve_num_replicas", lambda args: 4)
    solver = Mock(wraps=cli._solve_cross_param_constraints)
    monkeypatch.setattr(cli, "_solve_cross_param_constraints", solver)

    with pytest.raises(ValueError) as exc:
        cli.validate_args(_parse(argv))

    message = str(exc.value)
    assert config.to_dict() == before
    script = Path(__file__).resolve().parents[2] / "utils" / "find_optimal_configs.py"
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(sys, "argv", [str(script), "--num-gpus", "4", *argv])
    assert runpy.run_path(str(script))["main"]() == 1
    output = capsys.readouterr().out
    if argv[0] == "inference":
        assert config.to_dict()["training"] == before["training"]

    assert violation in message
    assert "1 cross-parameter violation(s):" in output
    assert violation in output
    if fix is None:
        assert "Suggested fixes" not in message
        assert "Proposed pipeline CLI flags" not in output
        assert "No automated fixes proposed (violations require manual resolution)." in output
    else:
        assert message.split("report):\n", 1)[1].splitlines() == [f"      {fix}"]
        suggestions = output.split("Proposed pipeline CLI flags to apply all fixes:\n", 1)[1]
        assert suggestions.splitlines() == [f"  {fix}"]
        assert "No automated fixes proposed for these cross-parameter violations." in output
    assert "Searched for a coordinated patch" not in output
    assert "Delta" not in output
    solver.assert_not_called()


class TestSemanticChecks:
    @pytest.mark.parametrize("generator", [None, "legacy", "v2"])
    @pytest.mark.parametrize(
        ("flag", "field"),
        [
            ("--background-dir", "data.background_dir"),
            ("--injection-spec", "training.injection_spec"),
        ],
    )
    def test_v2_only_training_flags_require_v2(self, generator, flag, field):
        argv = ["train", flag, "path"]
        if generator is not None:
            argv.extend(["--generator", generator])
        errors = collect_validation_errors(_parse(argv), None)
        messages = [error.message for error in errors if error.field == field]
        assert messages == ([] if generator == "v2" else [f"{flag} requires --generator v2"])

    @pytest.mark.parametrize(
        "argv", [["--train-val-split", "0.99"], ["--num-samples-beta-vae", "4"]]
    )
    def test_v2_partition_that_cannot_be_filled_is_reported(self, argv):
        # With the replica count known, the v2 branch asks partition_rows for the row counts.
        # A setting it refuses (a partition left empty) has to come back as a validation
        # error like any other; it used to raise TypeError while building that error.
        errors = collect_validation_errors(_parse(["train", "--generator", "v2", *argv]), 1)
        reported = [e for e in errors if e.field == "training.partition_period"]
        assert reported and all(e.fix_kind == "cross_param" for e in reported)

    @pytest.mark.parametrize(
        ("split", "vae_train", "vae_val", "rf_train", "rf_val"),
        [
            pytest.param("0.99", "99.0", "1.0", 102, 2, id="partition-fallback"),
            pytest.param("0.0", "0.0", "100.0", 0, 104, id="partition-skipped"),
        ],
    )
    def test_v2_estimated_split_messages(self, split, vae_train, vae_val, rf_train, rf_val):
        # At 0.99 the VAE partition has no validation rows for period 20 and raises.
        # At 0.0 the partition call is skipped, so the rounded RF val estimate is used.
        args = _parse(
            [
                "train",
                "--generator",
                "v2",
                "--num-samples-beta-vae",
                "100",
                "--num-samples-rf",
                "104",
                "--train-val-split",
                split,
                "--per-replica-batch-size",
                "1",
                "--effective-batch-size",
                "104",
                "--per-replica-val-batch-size",
                "105",
            ]
        )
        messages = [
            error.message
            for error in collect_validation_errors(args, 1)
            if error.field
            in {
                "training.effective_batch_size",
                "training.per_replica_val_batch_size",
                "training.num_samples_rf",
            }
        ]
        assert messages == [
            "--effective-batch-size (104) must satisfy per_replica_batch_size * num_replicas "
            "(1 * 1 = 1) <= effective_batch_size <= "
            f"num_samples_beta_vae * train_val_split (100 * {split} = {vae_train})",
            "--per-replica-val-batch-size * num_replicas (105 * 1 = 105) must be <= "
            "num_samples_beta_vae * (1 - train_val_split) "
            f"(100 * {1 - float(split):.4f} = {vae_val})",
            f"v2 RF validation and test rows ({rf_val}) must be >= "
            "per_replica_val_batch_size * num_replicas (105 * 1 = 105)",
            f"v2 RF train rows ({rf_train}) must be >= --effective-batch-size (104) — "
            "the RF train split trims to a multiple of the effective batch, "
            "so below one batch it trims to zero and rf_train fails at runtime",
        ]

    def test_save_tag_format_error(self):
        errors = collect_validation_errors(_parse(["train", "--save-tag", "bogus"]), None)
        assert any(e.field == "checkpoint.save_tag" and e.fix_kind == "format" for e in errors)

    def test_load_tag_format_error(self):
        errors = collect_validation_errors(_parse(["train", "--load-tag", "bogus"]), None)
        assert any(e.field == "checkpoint.load_tag" and e.fix_kind == "format" for e in errors)

    def test_round_load_tag_without_checkpoints_load_dir_rejected(self):
        # The #142 resume footgun: per-round checkpoints live under checkpoints/, so a bare
        # `--load-tag round_XX` would search the models root and silently load a stale model.
        errors = collect_validation_errors(_parse(["train", "--load-tag", "round_01"]), None)
        assert any(e.field == "checkpoint.load_dir" and e.fix_kind == "cross_param" for e in errors)

    def test_round_load_tag_with_checkpoints_load_dir_passes(self):
        errors = collect_validation_errors(
            _parse(["train", "--load-tag", "round_01", "--load-dir", "checkpoints"]), None
        )
        assert not any(e.field == "checkpoint.load_dir" for e in errors)

    def test_full_load_tag_without_load_dir_passes(self):
        # A full run tag's final model legitimately lives in the models root — no load-dir required.
        errors = collect_validation_errors(
            _parse(["train", "--load-tag", "train_20260101_120000"]), None
        )
        assert not any(e.field == "checkpoint.load_dir" for e in errors)

    @pytest.mark.parametrize(
        ("args", "valid"),
        [
            ([], False),
            (["--load-tag", "round_01", "--load-dir", "checkpoints"], False),
            (["--load-tag", "train_20260101_120000"], True),
        ],
    )
    def test_restart_tag_requires_full_load_tag(self, args, valid):
        errors = collect_validation_errors(_parse(["train", "--restart-tag", *args]), None)
        messages = [error.message for error in errors if error.field == "checkpoint.restart_tag"]
        assert messages == (
            [] if valid else ["--restart-tag requires --load-tag with a full run tag"]
        )

    def test_num_samples_divisible_by_4(self):
        errors = collect_validation_errors(_parse(["train", "--num-samples-beta-vae", "202"]), None)
        assert any(e.field == "training.num_samples_beta_vae" and e.divisor == 4 for e in errors)

    def test_negative_seed_rejected(self):
        errors = collect_validation_errors(_parse(["train", "--seed", "-1"]), None)
        assert any(e.field == "reproducibility.seed" and e.fix_kind == "clamp_low" for e in errors)

    def test_viz_scope_domain_checked_at_config_level(self):
        # The CLI's choices= covers the flag path; the validator covers programmatic sets
        # (review note on #305): a typo'd scope must error, not silently render full
        get_config().inference.inference_viz_scope = "typo"
        errors = collect_validation_errors(_parse(["inference"]), None)
        assert any(e.field == "inference.inference_viz_scope" for e in errors)
        get_config().inference.inference_viz_scope = "new"
        clean = collect_validation_errors(_parse(["inference"]), None)
        assert not any(e.field == "inference.inference_viz_scope" for e in clean)

    @pytest.mark.parametrize("command", ["train", "inference"])
    def test_n_processes_floor_on_both_subcommands(self, command):
        errors = collect_validation_errors(_parse([command, "--n-processes", "0"]), None)
        assert any(e.field == "manager.n_processes" and e.fix_kind == "clamp_low" for e in errors)
        clean = collect_validation_errors(_parse([command, "--n-processes", "4"]), None)
        assert not any(e.field == "manager.n_processes" for e in clean)

    def test_negative_seed_rejected_on_inference_too(self):
        # #279: --seed is a shared flag; the bound applies on the inference subparser as well
        errors = collect_validation_errors(_parse(["inference", "--seed", "-1"]), None)
        assert any(e.field == "reproducibility.seed" and e.fix_kind == "clamp_low" for e in errors)

    @pytest.mark.parametrize("seed", ["0", "42"])
    def test_non_negative_seed_passes(self, seed):
        errors = collect_validation_errors(_parse(["train", "--seed", seed]), None)
        assert not any(e.field == "reproducibility.seed" for e in errors)

    def test_negative_rf_seed_rejected(self):
        errors = collect_validation_errors(_parse(["train", "--rf-seed", "-1"]), None)
        assert any(e.field == "rf.seed" and e.fix_kind == "clamp_low" for e in errors)

    def test_deterministic_ops_defaults_on(self):
        # #298: determinism is the default; disabling is an explicit CLI act
        config = get_config()
        assert config.reproducibility.tf_deterministic_ops is True
        assert config.reproducibility.seed == 11

    def test_unseeded_opt_out_sets_seed_none(self):
        args = _parse(["inference", "--unseeded"])
        apply_args_to_config(args)
        assert get_config().reproducibility.seed is None

    def test_no_tf_deterministic_ops_opt_out(self):
        args = _parse(["inference", "--no-tf-deterministic-ops"])
        apply_args_to_config(args)
        assert get_config().reproducibility.tf_deterministic_ops is False

    def test_unseeded_and_seed_mutually_exclusive(self):
        errors = collect_validation_errors(_parse(["inference", "--unseeded", "--seed", "7"]), None)
        assert any(
            e.field == "reproducibility.seed" and e.fix_kind == "cross_param" for e in errors
        )

    def test_unseeded_alone_passes_validation(self):
        errors = collect_validation_errors(_parse(["inference", "--unseeded"]), None)
        assert not any(e.field == "reproducibility.seed" for e in errors)

    def test_curriculum_schedule_enum(self):
        errors = collect_validation_errors(
            _parse(["train", "--curriculum-schedule", "sigmoid"]), None
        )
        assert any(
            e.field == "training.curriculum_schedule" and e.fix_kind == "enum" for e in errors
        )

    def test_step_schedule_sum_constraint(self):
        argv = [
            "train",
            "--curriculum-schedule",
            "step",
            "--num-training-rounds",
            "10",
            "--step-easy-rounds",
            "3",
            "--step-hard-rounds",
            "4",
        ]
        errors = collect_validation_errors(_parse(argv), None)
        assert any(
            e.field == "training.step_easy_rounds" and e.fix_kind == "cross_param" for e in errors
        )

    def test_snr_curriculum_ordering(self):
        argv = ["train", "--initial-snr-range", "5", "--final-snr-range", "10"]
        errors = collect_validation_errors(_parse(argv), None)
        assert any(e.field == "training.initial_snr_range" for e in errors)

    def test_stamp_gallery_top_k_bounds(self):
        errors = collect_validation_errors(
            _parse(["inference", "--stamp-gallery-top-k", "0"]), None
        )
        assert any(e.field == "inference.stamp_gallery_top_k" for e in errors)

    def test_max_candidate_plots_bounds(self):
        errors = collect_validation_errors(
            _parse(["inference", "--max-candidate-plots", "-1"]), None
        )
        assert any(e.field == "inference.max_candidate_plots" for e in errors)

    def test_viz_flags_route_to_inference_config(self):
        config = get_config()
        apply_args_to_config(
            _parse(
                [
                    "inference",
                    "--no-inference-viz",
                    "--stamp-gallery-top-k",
                    "6",
                    "--max-candidate-plots",
                    "10",
                ]
            )
        )
        assert config.inference.inference_viz_enabled is False
        assert config.inference.stamp_gallery_top_k == 6
        assert config.inference.max_candidate_plots == 10

    def test_viz_flags_omitted_keep_defaults(self):
        config = get_config()
        apply_args_to_config(_parse(["inference"]))
        assert config.inference.inference_viz_enabled is True
        assert config.inference.stamp_gallery_top_k == 12
        assert config.inference.max_candidate_plots == 50

    def test_missing_train_files_reported(self):
        errors = collect_validation_errors(_parse(["train"]), None)
        # Default train_files don't exist under the tmp data path.
        file_errors = [e for e in errors if e.fix_kind == "file_exists"]
        assert {e.field for e in file_errors} == {"data.train_files"}
        assert len(file_errors) == len(get_config().data.train_files)

    def test_existing_train_files_pass(self, tmp_path):
        config = get_config()
        for filename in config.data.train_files:
            (tmp_path / "data" / "training" / filename).touch()
        errors = collect_validation_errors(_parse(["train"]), None)
        assert [e for e in errors if e.fix_kind == "file_exists"] == []

    def test_inference_artifact_trio_omitted_is_valid(self):
        # No local artifact paths -> resolution is handled upstream (HF download in main.py),
        # so validation must not demand them.
        errors = collect_validation_errors(_parse(["inference"]), None)
        artifact_fields = {"inference.encoder_path", "inference.rf_path", "inference.config_path"}
        assert not artifact_fields & {e.field for e in errors}

    def test_inference_artifact_partial_trio_rejected(self, tmp_path):
        encoder = tmp_path / "vae_encoder_test_v1.keras"
        encoder.touch()
        errors = collect_validation_errors(
            _parse(["inference", "--encoder-path", str(encoder)]), None
        )
        fields = {e.field for e in errors if e.fix_kind == "file_exists"}
        # The two missing paths are reported; the provided one passes.
        assert {"inference.rf_path", "inference.config_path"} <= fields
        assert "inference.encoder_path" not in fields

    def test_inference_artifact_partial_trio_from_config_rejected(self, tmp_path):
        # The trio check must count paths sourced from a loaded saved config (the
        # `_resolve(args, ..., config.inference.*)` fallback), not just CLI flags: a
        # config-side encoder_path with no flags is still a partial trio.
        encoder = tmp_path / "vae_encoder_test_v1.keras"
        encoder.touch()
        get_config().inference.encoder_path = str(encoder)
        errors = collect_validation_errors(_parse(["inference"]), None)
        fields = {e.field for e in errors if e.fix_kind == "file_exists"}
        assert {"inference.rf_path", "inference.config_path"} <= fields
        assert "inference.encoder_path" not in fields

    def test_inference_artifact_full_trio_must_exist_on_disk(self):
        errors = collect_validation_errors(
            _parse(
                [
                    "inference",
                    "--encoder-path",
                    "/nonexistent/e.keras",
                    "--rf-path",
                    "/nonexistent/r.joblib",
                    "--config-path",
                    "/nonexistent/c.json",
                ]
            ),
            None,
        )
        fields = {e.field for e in errors if e.fix_kind == "file_exists"}
        assert {
            "inference.encoder_path",
            "inference.rf_path",
            "inference.config_path",
        } <= fields

    @pytest.mark.parametrize("command", ["train", "inference"])
    def test_hf_repo_id_format_rejected(self, command):
        errors = collect_validation_errors(_parse([command, "--hf-repo-id", "not-a-repo-id"]), None)
        assert any(e.field == "hf.repo_id" for e in errors)

    @pytest.mark.parametrize("repo_id", ["zachtheyek/aetherscan", "org-name/repo.name-1"])
    def test_hf_repo_id_valid_values_pass(self, repo_id):
        errors = collect_validation_errors(_parse(["train", "--hf-repo-id", repo_id]), None)
        assert [e for e in errors if e.field == "hf.repo_id"] == []

    def test_inference_stamp_width_must_match_width_bin(self, make_inference_csv):
        csv_path = make_inference_csv("subset.csv")
        argv = [
            "inference",
            "--inference-files",
            csv_path.name,
            "--stamp-width",
            "2048",  # width_bin default is 4096
        ]
        errors = collect_validation_errors(_parse(argv), None)
        assert any(e.field == "inference.stamp_width" for e in errors)

    def test_inference_stamp_width_must_be_divisible_by_downsample_factor(self, make_inference_csv):
        # store_downsampled_stamps defaults on, so the stored width (stamp_width //
        # downsample_factor) must be exact; a stamp_width indivisible by the default
        # downsample_factor (8) is rejected. Distinct from the equality check above, which the
        # 2048 case only exercised because 2048 happens to divide 8.
        csv_path = make_inference_csv("subset.csv")
        argv = [
            "inference",
            "--inference-files",
            csv_path.name,
            "--stamp-width",
            "4095",  # not a multiple of the default downsample_factor (8)
        ]
        errors = collect_validation_errors(_parse(argv), None)
        assert any("divisible by" in e.message and "downsample-factor" in e.message for e in errors)

    def test_bandpass_method_enum(self):
        errors = collect_validation_errors(
            _parse(["inference", "--bandpass-method", "median"]), None
        )
        assert any(e.field == "inference.bandpass_method" for e in errors)

    @pytest.mark.parametrize("method", ["pfb", "spline"])
    def test_bandpass_method_valid_values_pass(self, method):
        errors = collect_validation_errors(_parse(["inference", "--bandpass-method", method]), None)
        assert [e for e in errors if e.field == "inference.bandpass_method"] == []

    def test_pfb_taps_per_channel_must_be_positive(self):
        errors = collect_validation_errors(
            _parse(["inference", "--pfb-taps-per-channel", "0"]), None
        )
        assert any(e.field == "inference.pfb_taps_per_channel" for e in errors)


_IGNORED_TEST_FILES_NOTICE = "--test-files is ignored: --inference-files takes precedence"


class TestInferenceInputValidation:
    def test_configured_catalog_works_without_default_test_array(self, make_inference_csv):
        csv_path = make_inference_csv()
        get_config().data.inference_files = [csv_path.name]

        assert collect_validation_errors(_parse(["inference"]), None) == []

    def test_missing_catalog_reports_only_catalog_error(self, tmp_path):
        args = _parse(["inference", "--inference-files", "missing.csv"])
        missing_path = tmp_path / "data" / "inference" / "missing.csv"

        assert collect_validation_errors(args, None) == [
            cli.ValidationError(
                field="data.inference_files",
                current="missing.csv",
                message=f"--inference-files: file does not exist on disk: {missing_path}",
                fix_kind="file_exists",
            )
        ]

    def test_legacy_mode_reports_missing_test_array(self, tmp_path):
        args = _parse(["inference", "--test-files", "missing.npy"])
        missing_path = tmp_path / "data" / "testing" / "missing.npy"

        assert collect_validation_errors(args, None) == [
            cli.ValidationError(
                field="data.test_files",
                current="missing.npy",
                message=f"--test-files: file does not exist on disk: {missing_path}",
                fix_kind="file_exists",
            )
        ]

    def test_catalog_flag_takes_precedence_over_test_files_flag(self, make_inference_csv, caplog):
        csv_path = make_inference_csv()
        args = _parse(
            ["inference", "--test-files", "missing.npy", "--inference-files", csv_path.name]
        )

        with caplog.at_level(logging.WARNING, logger="aetherscan.cli"):
            assert collect_validation_errors(args, None) == []
        # The operator is told that one of the two inputs they named is not used.
        assert _IGNORED_TEST_FILES_NOTICE in [record.getMessage() for record in caplog.records]

    def test_catalog_alone_logs_no_notice_about_test_files(self, make_inference_csv, caplog):
        args = _parse(["inference", "--inference-files", make_inference_csv().name])

        with caplog.at_level(logging.WARNING, logger="aetherscan.cli"):
            assert collect_validation_errors(args, None) == []
        assert _IGNORED_TEST_FILES_NOTICE not in [record.getMessage() for record in caplog.records]

    def test_both_inputs_missing_reports_only_the_catalog(self, tmp_path):
        args = _parse(
            ["inference", "--inference-files", "missing.csv", "--test-files", "missing.npy"]
        )
        missing_path = tmp_path / "data" / "inference" / "missing.csv"

        assert collect_validation_errors(args, None) == [
            cli.ValidationError(
                field="data.inference_files",
                current="missing.csv",
                message=f"--inference-files: file does not exist on disk: {missing_path}",
                fix_kind="file_exists",
            )
        ]

    def test_empty_catalog_list_reports_catalog_error(self):
        get_config().data.inference_files = []

        assert collect_validation_errors(_parse(["inference"]), None) == [
            cli.ValidationError(
                field="data.inference_files",
                current=[],
                message="--inference-files must specify at least one catalog file",
                fix_kind="format",
            )
        ]


class TestCrossParamSolver:
    # A config valid for 4 and 6 replicas but not 5 — the shape of the pre-Option-B defaults.
    _BASE_4_6 = {
        "num_samples_beta_vae": 499200,
        "num_samples_rf": 99840,
        "train_val_split": 0.8,
        "per_replica_batch_size": 128,
        "effective_batch_size": 3072,
        "per_replica_val_batch_size": 80,
    }
    _LATENT_TOTAL = 960  # latent_viz_num_cadences_per_type (240) * 4

    def test_check_cross_constraints_matrix(self):
        assert _check_cross_constraints(**self._BASE_4_6, num_replicas_list=[4])
        assert _check_cross_constraints(**self._BASE_4_6, num_replicas_list=[6])
        assert not _check_cross_constraints(**self._BASE_4_6, num_replicas_list=[5])

    def test_check_cross_constraints_latent_is_optional_and_enforced(self):
        # per_replica_val_batch_size 13 -> global 78 on 6 GPUs, which divides the val split and
        # num_samples_rf (both 99840) but NOT latent_viz*4 = 960.
        base = {**self._BASE_4_6, "per_replica_val_batch_size": 13}
        assert _check_cross_constraints(**base, num_replicas_list=[6])  # latent skipped by default
        assert not _check_cross_constraints(**base, num_replicas_list=[6], latent_total=960)

    def test_solver_returns_base_when_already_valid(self):
        assert _solve_cross_param_constraints(self._BASE_4_6, [4, 6]) == self._BASE_4_6

    def test_solver_keeps_data_and_batch_when_fixing_5_replicas(self):
        # The signature failure (valid for 6, not 5): the solver must keep the data sizes and the
        # throughput-optimal per-replica batch, moving only the two divisibility-bound batches.
        base = {**self._BASE_4_6, "latent_total": self._LATENT_TOTAL}
        sol = _solve_cross_param_constraints(base, [5])
        assert sol is not None
        assert sol["num_samples_beta_vae"] == base["num_samples_beta_vae"]
        assert sol["num_samples_rf"] == base["num_samples_rf"]
        assert sol["per_replica_batch_size"] == base["per_replica_batch_size"]
        assert sol["train_val_split"] == base["train_val_split"]
        assert _check_cross_constraints(
            **sol, num_replicas_list=[5], latent_total=self._LATENT_TOTAL
        )

    def test_solver_is_latent_aware(self):
        # Every proposed global val batch must divide latent_total when it is supplied.
        base = {**self._BASE_4_6, "effective_batch_size": 3070, "latent_total": self._LATENT_TOTAL}
        sol = _solve_cross_param_constraints(base, [5])
        assert sol is not None
        assert self._LATENT_TOTAL % (sol["per_replica_val_batch_size"] * 5) == 0

    def test_solver_satisfies_all_requested_replica_counts(self):
        # A multi-count solve must hold for every requested replica count simultaneously.
        base = {**self._BASE_4_6, "effective_batch_size": 3070, "latent_total": self._LATENT_TOTAL}
        sol = _solve_cross_param_constraints(base, [4, 5, 6])
        assert sol is not None
        fields = {k: sol[k] for k in self._BASE_4_6}
        for nr in (4, 5, 6):
            assert _check_cross_constraints(
                **fields, num_replicas_list=[nr], latent_total=self._LATENT_TOTAL
            )

    def test_solver_respects_candidate_budget(self):
        # The budget is a backstop; zero means bail before checking any candidate.
        base = {**self._BASE_4_6, "effective_batch_size": 3070}
        assert _solve_cross_param_constraints(base, [5], max_candidates=0) is None

    def test_solver_picks_the_l1_nearest_not_the_first_valid(self):
        # Strict L1-minimality guard: for the 5-GPU fix, keeping the data sizes + per-replica batch,
        # the nearest valid effective batch to 3072 is 2560 (2560 divides the 399360 train split and
        # is a multiple of 128*5=640; 3840 is the next one up and is farther), and the val batch lands
        # 16 from 80 (64 or 96). A refactor that returned the first valid candidate instead of the
        # closest would drift off these exact values.
        base = {**self._BASE_4_6, "latent_total": self._LATENT_TOTAL}
        sol = _solve_cross_param_constraints(base, [5])
        assert sol is not None
        assert sol["per_replica_batch_size"] == 128
        assert sol["effective_batch_size"] == 2560
        assert abs(sol["per_replica_val_batch_size"] - 80) == 16


@pytest.mark.parametrize("value", ["0", "-0.5", "nan", "inf", "-inf"])
def test_coarse_bandwidth_rejects_nonpositive_or_nonfinite_values(value):
    args = _parse(["inference", f"--coarse-channel-bandwidth-mhz={value}"])
    [error] = [
        error
        for error in collect_validation_errors(args, 1)
        if error.field == "inference.coarse_channel_bandwidth_mhz"
    ]
    assert "positive and finite" in error.message


def test_coarse_bandwidth_cli_overrides_runtime_default():
    args = _parse(["inference", "--coarse-channel-bandwidth-mhz", "0.5"])
    assert not any(
        error.field == "inference.coarse_channel_bandwidth_mhz"
        for error in collect_validation_errors(args, 1)
    )
    apply_args_to_config(args)
    assert get_config().inference.coarse_channel_bandwidth_mhz == 0.5
    assert get_config().inference.coarse_channel_width is None


class TestApplySavedConfigPrecedence:
    def test_allowlisted_fields_override_defaults(self, tmp_path):
        """#303: model-contract fields layer from the saved config (defaults < saved),
        host/run-scoped ones do NOT — training params and paths always come from
        env+defaults+CLI."""
        saved = {
            "beta_vae": {"latent_dim": 16},
            # screening_threshold explicitly included (#305 note): it is result-affecting
            # and fingerprinted, so it MUST layer — previously no test asserted it did.
            "inference": {"mc_draws": 64, "stat_threshold": 4096.0, "screening_threshold": 0.7},
            "data": {"downsample_factor": 4},
            "rf": {"latent_variant": "z_mean_obs_logvar"},
            "training": {"num_training_rounds": 7, "snr_base": 33},
            "data_path": "/saved/data/path",
        }
        path = tmp_path / "saved_config.json"
        path.write_text(json.dumps(saved))

        config = get_config()
        default_rounds = config.training.num_training_rounds
        default_snr = config.training.snr_base
        default_data_path = config.data_path
        apply_saved_config(str(path))

        assert config.beta_vae.latent_dim == 16
        assert config.inference.mc_draws == 64
        assert config.inference.stat_threshold == 4096.0
        assert config.inference.screening_threshold == 0.7
        assert config.data.downsample_factor == 4
        assert config.rf.latent_variant == "z_mean_obs_logvar"
        # Never layered: training section + top-level (legacy flat) paths
        assert config.training.num_training_rounds == default_rounds
        assert config.training.snr_base == default_snr
        assert config.data_path == default_data_path

    def test_checkpoint_section_is_never_applied(self, tmp_path):
        """Regression: a saved *training* config's checkpoint section (most damagingly
        save_tag) must never leak onto the singleton — an inference run layering the
        training config would otherwise masquerade under the training run's tag."""
        config = get_config()
        config.checkpoint.save_tag = "20260712_010203"  # this run's own tag
        original_load_dir = config.checkpoint.load_dir
        original_load_tag = config.checkpoint.load_tag
        original_start_round = config.checkpoint.start_round

        saved = {
            "checkpoint": {
                "save_tag": "final_v9",
                "load_dir": "/somewhere/else",
                "load_tag": "round_05",
                "start_round": 6,
            },
            "beta_vae": {"latent_dim": 16},
        }
        path = tmp_path / "saved_config.json"
        path.write_text(json.dumps(saved))
        apply_saved_config(str(path))

        assert config.checkpoint.save_tag == "20260712_010203"
        assert config.checkpoint.load_dir == original_load_dir
        assert config.checkpoint.load_tag == original_load_tag
        assert config.checkpoint.start_round == original_start_round
        # Non-checkpoint sections still layer normally.
        assert config.beta_vae.latent_dim == 16

    def test_cli_args_override_saved_config(self, tmp_path):
        saved = {"beta_vae": {"latent_dim": 16}, "inference": {"mc_draws": 64}}
        path = tmp_path / "saved_config.json"
        path.write_text(json.dumps(saved))
        apply_saved_config(str(path))

        args = _parse(["train", "--vae-latent-dim", "32"])
        apply_args_to_config(args)
        config = get_config()
        assert config.beta_vae.latent_dim == 32  # CLI wins over saved
        assert config.inference.mc_draws == 64  # saved wins over default (32)

    def test_unknown_keys_and_fields_skipped(self, tmp_path):
        saved = {
            "not_a_section": {"whatever": 1},
            "inference": {"not_a_field": 123, "mc_draws": 21},
        }
        path = tmp_path / "saved_config.json"
        path.write_text(json.dumps(saved))
        apply_saved_config(str(path))
        config = get_config()
        assert config.inference.mc_draws == 21
        assert not hasattr(config.inference, "not_a_field")
        assert not hasattr(config, "not_a_section")

    def test_manager_section_never_layered(self, tmp_path, caplog):
        """#303, the confirmed v1 footgun: a config saved on 96-core bla0 carries
        manager.n_processes=96 and used to layer it wholesale onto 32-core blpc3,
        3x-oversubscribing the ED pool with no CLI rescue. The manager section must never
        layer, the ignored difference must be visible in the startup diff log, and the
        new --n-processes flag is the operator override."""
        config = get_config()
        default_nproc = config.manager.n_processes

        saved = {"manager": {"n_processes": 9999}}
        path = tmp_path / "saved_config.json"
        path.write_text(json.dumps(saved))
        with caplog.at_level(logging.INFO, logger="aetherscan.cli"):
            apply_saved_config(str(path))

        assert config.manager.n_processes == default_nproc
        assert any(
            "NOT layered" in r.message and "manager.n_processes" in r.message
            for r in caplog.records
        )

        apply_args_to_config(_parse(["inference", "--n-processes", "8"]))
        assert config.manager.n_processes == 8

    def test_paths_never_layered_nested_or_flat(self, tmp_path):
        """Paths always come from env+defaults+CLI (#303): neither the current nested
        'paths' form (never applied historically — to_dict nests it and Config has no
        matching attribute) nor a legacy flat form may re-point this host's layout."""
        config = get_config()
        defaults = (config.data_path, config.model_path, config.output_path)

        saved = {
            "paths": {"data_path": "/train/host/data", "model_path": "/train/host/models"},
            "model_path": "/train/host/models",
            "output_path": "/train/host/outputs",
        }
        path = tmp_path / "saved_config.json"
        path.write_text(json.dumps(saved))
        apply_saved_config(str(path))
        assert (config.data_path, config.model_path, config.output_path) == defaults

    def test_rf_contract_layers_but_host_and_seed_fields_do_not(self, tmp_path):
        config = get_config()
        default_n_jobs = config.rf.n_jobs
        default_seed = config.rf.seed
        saved = {
            "rf": {
                "latent_variant": "z_mean_logvar",
                "active_dims": [0, 2, 5],
                "calibration_active": True,
                "calibration_method": "isotonic",
                "n_jobs": 96,
                "seed": 1234,
            }
        }
        path = tmp_path / "saved_config.json"
        path.write_text(json.dumps(saved))
        apply_saved_config(str(path))

        assert config.rf.latent_variant == "z_mean_logvar"
        assert config.rf.active_dims == [0, 2, 5]
        assert config.rf.calibration_active is True
        assert config.rf.calibration_method == "isotonic"
        assert config.rf.n_jobs == default_n_jobs
        assert config.rf.seed == default_seed

    def test_inference_and_data_allowlists(self):
        """Pin the scored inference settings and the restored data contract. This catches
        drift between the lists. It does not determine which fields should be fingerprinted
        or exempt from model restore."""
        from dataclasses import fields as dc_fields  # noqa: PLC0415

        from aetherscan.cli import _SAVED_CONFIG_FIELD_ALLOWLIST  # noqa: PLC0415
        from aetherscan.config import InferenceConfig  # noqa: PLC0415
        from aetherscan.run_state import (  # noqa: PLC0415
            _INFERENCE_FINGERPRINT_EXCLUDE_INFERENCE_KEYS,
        )

        inference_fields = {f.name for f in dc_fields(InferenceConfig)}
        fingerprinted = inference_fields - _INFERENCE_FINGERPRINT_EXCLUDE_INFERENCE_KEYS
        assert "proposal" in fingerprinted
        assert (
            fingerprinted
            - {
                "encoder_path",
                "rf_path",
                "config_path",
                "per_replica_batch_size",
                "coarse_channel_width",
                "coarse_channel_bandwidth_mhz",
            }
            == _SAVED_CONFIG_FIELD_ALLOWLIST["inference"]
        )
        assert _SAVED_CONFIG_FIELD_ALLOWLIST["data"] == {
            "downsample_factor",
            "width_bin",
            "num_observations",
            "time_bins",
            "normalization",
            "normalization_version",
        }

    def test_rf_and_beta_vae_allowlists_pinned_to_literals(self):
        """#305 note: the inference/data sub-allowlists are pinned above,
        but the rf field allowlist and the beta_vae SECTION allowlist are hardcoded literals
        (rf is not in any fingerprint), so nothing else pins them. Freeze them here: a change
        to the deployed-representation contract must be a deliberate test edit, not silent."""
        from aetherscan.cli import (  # noqa: PLC0415
            _SAVED_CONFIG_FIELD_ALLOWLIST,
            _SAVED_CONFIG_SECTION_ALLOWLIST,
        )

        assert _SAVED_CONFIG_FIELD_ALLOWLIST["rf"] == frozenset(
            {"latent_variant", "active_dims", "calibration_active", "calibration_method"}
        )
        assert frozenset({"beta_vae"}) == _SAVED_CONFIG_SECTION_ALLOWLIST

    def test_host_tuning_knobs_never_layered(self, tmp_path):
        """#298 I4: batching/prefetch are host tuning, not model provenance — a config
        saved by a pre-#298 training run must not re-impose its per_replica_batch_size
        (2048) over the corrected default; shape-critical fields still layer."""
        config = get_config()
        default_batch = config.inference.per_replica_batch_size
        default_depth = config.inference.prefetch_depth

        saved = {
            "inference": {
                "per_replica_batch_size": 2048,
                "prefetch_depth": 7,
                "classification_threshold": 0.42,
            }
        }
        path = tmp_path / "saved_config.json"
        path.write_text(json.dumps(saved))
        apply_saved_config(str(path))

        assert config.inference.per_replica_batch_size == default_batch
        assert config.inference.prefetch_depth == default_depth
        assert config.inference.classification_threshold == 0.42  # still layered

    def test_reproducibility_never_layered(self, tmp_path):
        """#298: determinism defaults ON — a config saved by a pre-#298 training run
        (tf_deterministic_ops false) must not silently disable it on inference; opting
        out is a CLI act (--no-tf-deterministic-ops / --unseeded), never a config-path
        side effect."""
        config = get_config()

        saved = {"reproducibility": {"seed": 99, "tf_deterministic_ops": False}}
        path = tmp_path / "saved_config.json"
        path.write_text(json.dumps(saved))
        apply_saved_config(str(path))

        assert config.reproducibility.seed == 11
        assert config.reproducibility.tf_deterministic_ops is True

    @pytest.mark.parametrize("monitor", [{}, {"dashboard_address": "0.0.0.0"}])
    def test_snapshot_dashboard_address_is_run_local(self, tmp_path, monitor):
        saved = {
            "monitor": {"dashboard_enabled": True, "dashboard_port": 8501, **monitor},
            "inference": {"classification_threshold": 0.42},
        }
        path = tmp_path / "saved_config.json"
        path.write_text(json.dumps(saved))
        apply_saved_config(str(path))

        config = get_config()
        assert config.inference.classification_threshold == 0.42
        assert config.monitor.dashboard_address == "127.0.0.1"

    def test_missing_file_raises(self):
        with pytest.raises(ValueError, match="does not exist"):
            apply_saved_config("/nonexistent/config.json")

    def test_malformed_json_raises(self, tmp_path):
        path = tmp_path / "bad.json"
        path.write_text("{not json")
        with pytest.raises(ValueError, match="not valid JSON"):
            apply_saved_config(str(path))


class TestApplyArgsToConfig:
    def test_none_args_leave_defaults(self):
        config = get_config()
        default_rounds = config.training.num_training_rounds
        apply_args_to_config(_parse(["train"]))
        assert config.training.num_training_rounds == default_rounds

    def test_mode_scoped_flags_route_to_correct_section(self):
        # --per-replica-batch-size / --max-retries exist in both subparsers; the command
        # gates which config section receives them.
        config = get_config()
        apply_args_to_config(_parse(["train", "--per-replica-batch-size", "64"]))
        assert config.training.per_replica_batch_size == 64

        inference_default = config.inference.per_replica_batch_size
        apply_args_to_config(_parse(["inference", "--per-replica-batch-size", "32"]))
        assert config.inference.per_replica_batch_size == 32
        assert config.training.per_replica_batch_size == 64  # untouched by inference flag
        assert inference_default != 32

    def test_load_tag_infers_start_round(self):
        config = get_config()
        apply_args_to_config(_parse(["train", "--load-tag", "round_03"]))
        assert config.checkpoint.start_round == 4

    def test_seed_flags_apply_to_reproducibility_config(self):
        config = get_config()
        assert config.reproducibility.seed == 11  # #279: reproducible out of the box
        assert config.reproducibility.tf_deterministic_ops is True  # #298: det by default
        apply_args_to_config(_parse(["train", "--seed", "123", "--tf-deterministic-ops"]))
        assert config.reproducibility.seed == 123
        assert config.reproducibility.tf_deterministic_ops is True
        # Omitting both flags leaves the applied values untouched (None-guarded application)
        apply_args_to_config(_parse(["train"]))
        assert config.reproducibility.seed == 123
        assert config.reproducibility.tf_deterministic_ops is True
        apply_args_to_config(_parse(["train", "--no-tf-deterministic-ops"]))
        assert config.reproducibility.tf_deterministic_ops is False

    def test_seed_flags_apply_from_inference_subparser(self):
        # #279: inference is seedable/pinnable from the CLI (the original gap)
        config = get_config()
        apply_args_to_config(_parse(["inference", "--seed", "321", "--tf-deterministic-ops"]))
        assert config.reproducibility.seed == 321
        assert config.reproducibility.tf_deterministic_ops is True

    def test_rf_seed_override_applies_with_deprecation(self, caplog):
        config = get_config()
        assert config.rf.seed is None  # derived from the root by default
        with caplog.at_level(logging.WARNING, logger="aetherscan.cli"):
            apply_args_to_config(_parse(["train", "--rf-seed", "77"]))
        assert config.rf.seed == 77
        assert any("DEPRECATED" in r.message for r in caplog.records)
        assert config.resolved_rf_seed() == 77

    def test_rf_seed_derives_from_root_when_not_overridden(self):
        from aetherscan.seeding import STREAM_RF, derive_seed  # noqa: PLC0415

        config = get_config()
        apply_args_to_config(_parse(["train", "--seed", "123"]))
        assert config.rf.seed is None
        assert config.resolved_rf_seed() == derive_seed(123, STREAM_RF)

    def test_bandpass_flags_apply_to_inference_config(self):
        config = get_config()
        # Preset True so --no-bandpass-debug-plot has something to force off.
        config.inference.bandpass_debug_plot = True
        apply_args_to_config(
            _parse(
                [
                    "inference",
                    "--bandpass-method",
                    "spline",
                    "--pfb-taps-per-channel",
                    "8",
                    "--no-bandpass-debug-plot",
                ]
            )
        )
        assert config.inference.bandpass_method == "spline"
        assert config.inference.pfb_taps_per_channel == 8
        assert config.inference.bandpass_debug_plot is False

    def test_bandpass_debug_plot_omitted_preserves_default(self):
        # BooleanOptionalAction default=None: omitting the flag must not clobber the config
        # value (the "is not None" apply guard is what preserves it).
        config = get_config()
        config.inference.bandpass_debug_plot = True
        apply_args_to_config(_parse(["inference"]))
        assert config.inference.bandpass_debug_plot is True

    def test_hf_flags_route_to_hf_section(self):
        config = get_config()
        assert config.hf.upload_after_training is False  # default: local-only
        apply_args_to_config(_parse(["train", "--hf-upload", "--hf-repo-id", "other/repo"]))
        assert config.hf.upload_after_training is True
        assert config.hf.repo_id == "other/repo"

        apply_args_to_config(_parse(["train", "--no-hf-upload"]))
        assert config.hf.upload_after_training is False

        apply_args_to_config(_parse(["inference", "--hf-revision", "v0.1.0"]))
        assert config.hf.revision == "v0.1.0"

    def test_force_tag_routes_to_checkpoint_section(self):
        config = get_config()
        assert config.checkpoint.force_tag is False
        apply_args_to_config(_parse(["train", "--force-tag"]))
        assert config.checkpoint.force_tag is True
        # Omitting the flag leaves the config value untouched (tri-state BooleanOptionalAction)
        apply_args_to_config(_parse(["inference"]))
        assert config.checkpoint.force_tag is True

    def test_restart_tag_routes_only_from_training_to_checkpoint_section(self):
        config = get_config()
        parser = setup_argument_parser()
        args = parser.parse_args(["train", "--load-tag", "train_20260101_120000", "--restart-tag"])
        apply_args_to_config(args)
        assert config.checkpoint.restart_tag is True
        assert config.checkpoint.force_tag is False
        with pytest.raises(SystemExit) as error:
            parser.parse_args(["inference", "--restart-tag"])
        assert error.value.code == 2

    def test_benchmark_report_flag_routes_to_monitor_section(self):
        config = get_config()
        assert config.monitor.benchmark_report_enabled is True  # default: on
        apply_args_to_config(_parse(["train", "--no-benchmark-report"]))
        assert config.monitor.benchmark_report_enabled is False
        # Omitting the flag leaves the config value untouched (tri-state BooleanOptionalAction)
        apply_args_to_config(_parse(["inference"]))
        assert config.monitor.benchmark_report_enabled is False
        apply_args_to_config(_parse(["inference", "--benchmark-report"]))
        assert config.monitor.benchmark_report_enabled is True


@pytest.mark.parametrize("command", ["train", "inference"])
@pytest.mark.parametrize(
    ("address", "valid"),
    [("localhost", True), ("0.0.0.0", True), ("::1", True), ("", False), ("example.org", False)],
)
def test_dashboard_address_flag(command, address, valid):
    args = _parse([command, "--dashboard-address", address])
    errors = collect_validation_errors(args, num_replicas=None)
    address_errors = [e for e in errors if e.field == "monitor.dashboard_address"]
    if valid:
        assert not address_errors
        apply_args_to_config(args)
        config = get_config()
        assert config.monitor.dashboard_address == address
        assert config.to_dict()["monitor"]["dashboard_address"] == address
    else:
        assert len(address_errors) == 1
        assert "IP address or localhost" in address_errors[0].message


class TestLatentTraversalFlags:
    """Flags and validation for the latent-dimension traversal plot (PLAN PR-05)."""

    def test_flags_apply_to_config(self):
        apply_args_to_config(
            _parse(
                [
                    "train",
                    "--latent-traversal-every-round",
                    "--latent-traversal-num-steps",
                    "9",
                    "--latent-traversal-max-sigma",
                    "2.5",
                ]
            )
        )
        config = get_config()
        assert config.training.latent_traversal_every_round is True
        assert config.training.latent_traversal_num_steps == 9
        assert config.training.latent_traversal_max_sigma == 2.5

    def test_defaults_preserved_when_omitted(self):
        apply_args_to_config(_parse(["train"]))
        config = get_config()
        assert config.training.latent_traversal_every_round is False
        assert config.training.latent_traversal_num_steps == 7
        assert config.training.latent_traversal_max_sigma == 3.0

    def test_no_flag_forces_off(self):
        apply_args_to_config(_parse(["train", "--no-latent-traversal-every-round"]))
        assert get_config().training.latent_traversal_every_round is False

    @staticmethod
    def _traversal_errors(argv):
        return [
            e
            for e in collect_validation_errors(_parse(argv), None)
            if e.field.startswith("training.latent_traversal")
        ]

    @pytest.mark.parametrize("steps", [3, 5, 7, 9])
    def test_odd_step_counts_accepted(self, steps):
        assert self._traversal_errors(["train", "--latent-traversal-num-steps", str(steps)]) == []

    @pytest.mark.parametrize("steps", [-1, 0, 1, 2, 4, 6, 8])
    def test_even_or_too_small_step_counts_rejected(self, steps):
        errors = self._traversal_errors(["train", "--latent-traversal-num-steps", str(steps)])
        assert len(errors) == 1
        assert errors[0].field == "training.latent_traversal_num_steps"
        assert "odd" in errors[0].message

    @pytest.mark.parametrize("max_sigma", ["0.5", "1", "3.0", "10"])
    def test_positive_max_sigma_accepted(self, max_sigma):
        assert self._traversal_errors(["train", "--latent-traversal-max-sigma", max_sigma]) == []

    @pytest.mark.parametrize("max_sigma", ["0", "0.0", "-1.5"])
    def test_nonpositive_max_sigma_rejected(self, max_sigma):
        errors = self._traversal_errors(["train", "--latent-traversal-max-sigma", max_sigma])
        assert len(errors) == 1
        assert errors[0].field == "training.latent_traversal_max_sigma"

    def test_defaults_pass_validation(self):
        assert self._traversal_errors(["train"]) == []


class TestRoundDataFlags:
    """Flags and validation for the disk-backed round-data pipeline (round_data.py)."""

    def test_flags_apply_to_config(self):
        apply_args_to_config(
            _parse(
                [
                    "train",
                    "--round-data-dir",
                    "/scratch/rounds",
                    "--no-overlap-data-generation",
                    "--keep-round-data",
                    "--data-gen-task-size",
                    "128",
                ]
            )
        )
        config = get_config()
        assert config.training.round_data_dir == "/scratch/rounds"
        assert config.training.overlap_data_generation is False
        assert config.training.keep_round_data is True
        assert config.training.data_gen_task_size == 128

    def test_defaults_preserved_when_omitted(self):
        apply_args_to_config(_parse(["train"]))
        config = get_config()
        assert config.training.round_data_dir is None
        assert config.training.overlap_data_generation is True
        assert config.training.keep_round_data is False
        assert config.training.data_gen_task_size == 64

    def test_data_gen_task_size_below_one_rejected(self):
        errors = collect_validation_errors(_parse(["train", "--data-gen-task-size", "0"]), None)
        assert any(
            e.field == "training.data_gen_task_size" and e.fix_kind == "clamp_low" for e in errors
        )

    def _patch_free_bytes(self, monkeypatch, free_bytes):
        usage = collections.namedtuple("usage", ["total", "used", "free"])
        monkeypatch.setattr(
            cli.shutil, "disk_usage", lambda path: usage(free_bytes * 2, free_bytes, free_bytes)
        )

    def test_disk_budget_error_when_insufficient(self, monkeypatch):
        config = get_config()
        # Mirror the validator's dtype-aware estimate (round_array_dtype default is float16
        # since 2026-07-29) — a fixed fp32 estimate would set the threshold 2x too high
        round_nbytes = cli._estimate_round_data_nbytes(
            config.training.num_samples_beta_vae,
            config.data.num_observations,
            config.data.time_bins,
            config.data.width_bin // config.data.downsample_factor,
            bytes_per_element=2 if config.training.round_array_dtype == "float16" else 4,
        )
        # Between 1.1x and 2.2x one round: fails with overlap (default), passes without
        self._patch_free_bytes(monkeypatch, int(1.5 * round_nbytes))

        errors = collect_validation_errors(_parse(["train"]), None)
        disk_errors = [e for e in errors if e.field == "training.round_data_dir"]
        assert len(disk_errors) == 1
        assert "GB free" in disk_errors[0].message

        errors = collect_validation_errors(_parse(["train", "--no-overlap-data-generation"]), None)
        assert not any(e.field == "training.round_data_dir" for e in errors)

    def test_disk_budget_ok_when_sufficient(self, monkeypatch):
        config = get_config()
        round_nbytes = cli._estimate_round_data_nbytes(
            config.training.num_samples_beta_vae,
            config.data.num_observations,
            config.data.time_bins,
            config.data.width_bin // config.data.downsample_factor,
            bytes_per_element=2 if config.training.round_array_dtype == "float16" else 4,
        )
        self._patch_free_bytes(monkeypatch, int(10 * round_nbytes))
        errors = collect_validation_errors(_parse(["train"]), None)
        assert not any(e.field == "training.round_data_dir" for e in errors)

    def test_estimate_scales_with_sample_count(self):
        one = cli._estimate_round_data_nbytes(4, 6, 16, 512)
        two = cli._estimate_round_data_nbytes(8, 6, 16, 512)
        assert two == 2 * one
        # 3 arrays x n x 6 x 16 x 512 float32 + n x U20 labels
        assert one == 3 * 4 * 6 * 16 * 512 * 4 + 4 * 80

    def test_nearest_existing_ancestor(self, tmp_path):
        missing = tmp_path / "a" / "b" / "c"
        assert cli._nearest_existing_ancestor(str(missing)) == str(tmp_path)
        assert cli._nearest_existing_ancestor(str(tmp_path)) == str(tmp_path)


class TestPrefetchDepthValidation:
    """--prefetch-depth must be >= 1 (#298 N2): 0 would leave the streaming loop with no
    in-flight prefetch and nothing to consume."""

    def test_zero_rejected(self):
        errors = collect_validation_errors(_parse(["inference", "--prefetch-depth", "0"]), None)
        assert any(
            e.field == "inference.prefetch_depth" and e.fix_kind == "clamp_low" and e.min_val == 1
            for e in errors
        )

    def test_negative_rejected(self):
        errors = collect_validation_errors(_parse(["inference", "--prefetch-depth", "-1"]), None)
        assert any(e.field == "inference.prefetch_depth" for e in errors)

    def test_depth_two_accepted(self):
        errors = collect_validation_errors(_parse(["inference", "--prefetch-depth", "2"]), None)
        assert not any(e.field == "inference.prefetch_depth" for e in errors)


class TestMaxRetriesValidation:
    """--max-retries must be >= 1: 0 would run zero attempts and exit 0 having trained nothing."""

    def test_zero_rejected(self):
        errors = collect_validation_errors(_parse(["train", "--max-retries", "0"]), None)
        assert any(
            e.field == "training.max_retries" and e.fix_kind == "clamp_low" and e.min_val == 1
            for e in errors
        )

    def test_negative_rejected(self):
        errors = collect_validation_errors(_parse(["train", "--max-retries", "-2"]), None)
        assert any(e.field == "training.max_retries" for e in errors)

    def test_one_accepted(self):
        errors = collect_validation_errors(_parse(["train", "--max-retries", "1"]), None)
        assert not any(e.field == "training.max_retries" for e in errors)

    def test_inference_zero_rejected(self):
        # The inference retry loop is the same shape: zero attempts would score nothing.
        errors = collect_validation_errors(_parse(["inference", "--max-retries", "0"]), None)
        assert any(
            e.field == "inference.max_retries" and e.fix_kind == "clamp_low" and e.min_val == 1
            for e in errors
        )

    def test_inference_one_accepted(self):
        errors = collect_validation_errors(_parse(["inference", "--max-retries", "1"]), None)
        assert not any(e.field == "inference.max_retries" for e in errors)


class TestReportExcludeFrequencyRangeValidation:
    """#395: report-time exclusion ranges must be finite, positive, ordered pairs; the
    flag is repeatable and lands on config as [[start, end], ...]."""

    FLAG = "--report-exclude-frequency-range"

    def test_valid_single_range_accepted(self):
        errors = collect_validation_errors(_parse(["inference", self.FLAG, "1616", "1626.5"]), None)
        assert not any(e.field == "inference.report_exclude_frequency_ranges" for e in errors)

    def test_valid_repeated_ranges_accepted(self):
        args = _parse(["inference", self.FLAG, "1616", "1626.5", self.FLAG, "1575", "1576"])
        assert args.report_exclude_frequency_range == [[1616.0, 1626.5], [1575.0, 1576.0]]
        errors = collect_validation_errors(args, None)
        assert not any(e.field == "inference.report_exclude_frequency_ranges" for e in errors)

    @pytest.mark.parametrize(
        "pair",
        [
            ["1626.5", "1616"],  # start >= end
            ["1616", "1616"],  # zero-width
            ["-5", "10"],  # negative
            ["0", "10"],  # zero start
            ["inf", "2000"],  # inf parses as float
            ["1616", "nan"],  # so does nan
        ],
    )
    def test_malformed_ranges_rejected(self, pair):
        errors = collect_validation_errors(_parse(["inference", self.FLAG, *pair]), None)
        assert any(
            e.field == "inference.report_exclude_frequency_ranges" and e.fix_kind == "format"
            for e in errors
        )

    def test_non_numeric_rejected_at_parse_time(self):
        with pytest.raises(SystemExit):
            _parse(["inference", self.FLAG, "iridium", "1626.5"])

    def test_one_bad_range_among_good_rejected(self):
        errors = collect_validation_errors(
            _parse(["inference", self.FLAG, "1616", "1626.5", self.FLAG, "10", "5"]), None
        )
        assert any(e.field == "inference.report_exclude_frequency_ranges" for e in errors)


def test_normalization_is_train_only_and_follows_saved_model(tmp_path):
    config = get_config()
    choice = "observation_robust_log"
    assert config.data.normalization == "legacy_split"
    apply_args_to_config(_parse(["train", "--normalization", choice]))
    assert config.to_dict()["data"]["normalization"] == choice
    assert config.to_dict()["data"]["normalization_version"] == 1
    with pytest.raises(SystemExit):
        _parse(["inference", "--normalization", choice])

    model = tmp_path / "model.json"
    model.write_text(json.dumps({"data": {"normalization": choice}}))
    apply_saved_config(str(model))
    apply_args_to_config(_parse(["inference"]))
    assert config.data.normalization == choice
    assert config.data.normalization_version == 1
    model.write_text(json.dumps({"data": {}}))
    apply_saved_config(str(model))
    assert config.data.normalization == "legacy_split"
    model.write_text(json.dumps({"data": {"normalization": "unknown"}}))
    with pytest.raises(ValueError, match="normalization"):
        apply_saved_config(str(model))


def test_all_normalization_flag_choices_can_be_dispatched():
    parser = setup_argument_parser()
    subparsers = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    flag = next(
        a for a in subparsers.choices["train"]._actions if "--normalization" in a.option_strings
    )
    cadence = np.arange(1, 25, dtype=np.float32).reshape(6, 2, 2)
    for choice in flag.choices:
        mode = parser.parse_args(["train", "--normalization", choice]).normalization
        trained, _ = normalize_for_training(mode, cadence)
        inferred = normalize_for_inference(mode, cadence)
        assert trained.shape == inferred.shape == cadence.shape


@pytest.mark.parametrize("mode", ["legacy_split", "observation_robust_log"])
def test_saved_model_rejects_incompatible_normalization_version(tmp_path, mode):
    model = tmp_path / "model.json"
    model.write_text(json.dumps({"data": {"normalization": mode, "normalization_version": 9}}))
    with pytest.raises(ValueError, match=rf"{mode}.*saved version 9.*code version 1"):
        apply_saved_config(str(model))


def test_training_saves_the_current_version_and_older_configs_mean_v1(tmp_path, monkeypatch):
    mode = "observation_robust_log"
    monkeypatch.setitem(TRANSFORM_VERSIONS, mode, 2)
    apply_args_to_config(_parse(["train", "--normalization", mode]))
    data = get_config().to_dict()["data"]
    assert data["normalization_version"] == 2

    model = tmp_path / "model.json"
    model.write_text(json.dumps({"data": data}))
    apply_saved_config(str(model))
    assert get_config().data.normalization_version == 2

    data.pop("normalization_version")
    model.write_text(json.dumps({"data": data}))
    with pytest.raises(ValueError, match="saved version 1, code version 2"):
        apply_saved_config(str(model))


def test_deterministic_screen_above_threshold_warns_and_preserves_candidates(caplog):
    args = setup_argument_parser().parse_args(
        [
            "inference",
            "--decision-score",
            "deterministic",
            "--classification-threshold",
            "0.5",
            "--screening-threshold",
            "0.9",
        ]
    )
    with caplog.at_level("WARNING", logger="aetherscan.cli"):
        errors = collect_validation_errors(args, num_replicas=None)
    assert not any(error.field == "inference.screening_threshold" for error in errors)
    assert "are kept" in caplog.text
    assert "no Monte-Carlo spread" in caplog.text


def test_shap_cli_settings_are_applied():
    args = _parse(
        [
            "train",
            "--shap-time-budget-minutes",
            "0",
            "--shap-max-samples-summary",
            "31",
            "--shap-max-samples-interaction",
            "7",
        ]
    )
    assert not [
        error
        for error in collect_validation_errors(args, None)
        if error.field.startswith("training.shap_")
    ]
    apply_args_to_config(args)
    config = get_config().training
    assert config.shap_time_budget_minutes == 0.0
    assert config.shap_max_samples_summary == 31
    assert config.shap_max_samples_interaction == 7


@pytest.mark.parametrize(
    ("flag", "value"),
    [
        ("shap-time-budget-minutes", "-1"),
        ("shap-time-budget-minutes", "nan"),
        ("shap-time-budget-minutes", "inf"),
        ("shap-max-samples-summary", "0"),
        ("shap-max-samples-interaction", "-2"),
    ],
)
def test_shap_cli_validation(flag, value):
    args = _parse(["train", f"--{flag}={value}"])
    assert any(error.cli_flag == f"--{flag}" for error in collect_validation_errors(args, None))


def test_proposal_cli_and_saved_config(tmp_path, caplog, capsys, monkeypatch):
    config = get_config()
    apply_args_to_config(_parse(["inference"]))
    assert (
        config.inference.proposal == config.to_dict()["inference"]["proposal"] == "energy_detection"
    )

    apply_args_to_config(_parse(["inference", "--proposal", "tile_grid"]))
    saved = config.to_dict()
    assert config.inference.proposal == saved["inference"]["proposal"] == "tile_grid"
    path = tmp_path / "config.json"
    path.write_text(json.dumps(saved))
    apply_args_to_config(_parse(["inference", "--proposal", "energy_detection"]))
    apply_saved_config(str(path))
    assert config.inference.proposal == "tile_grid"

    monkeypatch.setattr(InferenceConfig, "proposal", "tile_grid")
    saved["inference"].pop("proposal")
    path.write_text(json.dumps(saved))
    caplog.clear()
    apply_saved_config(str(path))
    assert config.inference.proposal == "energy_detection"
    assert "proposal" not in caplog.text

    with pytest.raises(SystemExit) as error:
        _parse(["inference", "--proposal", "invalid"])
    assert error.value.code == 2
    message = capsys.readouterr().err
    assert "energy_detection" in message and "tile_grid" in message

    errors = collect_validation_errors(
        argparse.Namespace(command="inference", proposal="invalid"), 1
    )
    [error] = [error for error in errors if error.field == "inference.proposal"]
    assert "energy_detection" in error.message and "tile_grid" in error.message


def test_skip_receiver_regions_cli_and_saved_config(tmp_path):
    config = get_config()
    default_args = _parse(["inference"])
    assert default_args.skip_receiver_regions is None
    assert config.inference.skip_receiver_regions is False
    apply_args_to_config(_parse(["inference", "--skip-receiver-regions"]))
    saved = config.to_dict()
    assert saved["inference"]["skip_receiver_regions"] is True
    apply_args_to_config(_parse(["inference", "--no-skip-receiver-regions"]))
    assert config.inference.skip_receiver_regions is False

    path = tmp_path / "config.json"
    path.write_text(json.dumps(saved))
    apply_saved_config(str(path))
    apply_args_to_config(default_args)
    assert config.inference.skip_receiver_regions is True
    del saved["inference"]["skip_receiver_regions"]
    path.write_text(json.dumps(saved))
    apply_saved_config(str(path))
    assert config.inference.skip_receiver_regions is False


@pytest.mark.parametrize("saved", ["false", "true", 1, 0, None])
@pytest.mark.parametrize("flag", [None, "--skip-receiver-regions", "--no-skip-receiver-regions"])
def test_skip_receiver_regions_refuses_nonboolean_saved_values(tmp_path, saved, flag):
    config = get_config()
    payload = config.to_dict()
    payload["inference"]["skip_receiver_regions"] = saved
    path = tmp_path / "config.json"
    path.write_text(json.dumps(payload))
    apply_saved_config(str(path))
    options = ["inference", "--inference-files", "catalog.csv", "--proposal", "tile_grid"]
    args = _parse(options if flag is None else [*options, flag])
    errors = [
        error
        for error in collect_validation_errors(args, 1)
        if error.field == "inference.skip_receiver_regions"
    ]
    if flag is None:
        [error] = errors
        assert type(error.current) is type(saved)
        assert error.current == saved
        assert "must be a boolean" in error.message
    else:
        assert errors == []
        apply_args_to_config(args)
        assert config.inference.skip_receiver_regions is (flag == "--skip-receiver-regions")


@pytest.mark.parametrize("proposal_args", [[], ["--proposal", "tile_grid"]])
def test_skip_receiver_regions_accepts_either_proposal(proposal_args):
    config = get_config()
    config.inference.skip_receiver_regions = True
    args = ["inference", "--inference-files", "catalog.csv", *proposal_args]
    for flags in ([], ["--skip-receiver-regions"], ["--no-skip-receiver-regions"]):
        errors = [
            error
            for error in collect_validation_errors(_parse([*args, *flags]), 1)
            if error.field == "inference.skip_receiver_regions"
        ]
        assert errors == []


@pytest.mark.parametrize("proposal", ["energy_detection", "tile_grid"])
def test_skip_receiver_regions_needs_a_catalogue(proposal):
    """--test-files scores stamp files that exist: no band label, and nothing to skip."""
    config = get_config()
    config.inference.skip_receiver_regions = True
    args = ["inference", "--test-files", "stamps.npy", "--proposal", proposal]
    # The saved value alone, the flag, and the flag that turns the setting off.
    for flags in ([], ["--skip-receiver-regions"], ["--no-skip-receiver-regions"]):
        errors = [
            error
            for error in collect_validation_errors(_parse([*args, *flags]), 1)
            if error.field == "inference.skip_receiver_regions"
        ]
        if flags == ["--no-skip-receiver-regions"]:
            assert errors == []
        else:
            [error] = errors
            assert error.fix_kind == "cross_param"
            assert "--skip-receiver-regions needs --inference-files" in error.message


@pytest.mark.parametrize("source", ["flag", "saved"])
@pytest.mark.parametrize("proposal", ["energy_detection", "tile_grid"])
@pytest.mark.parametrize(
    ("columns", "found"),
    [
        pytest.param(None, None, id="default-columns"),
        pytest.param(["Target", "Band"], None, id="band-column"),
        pytest.param(["Target", " bAnD "], None, id="band-column-any-case"),
        pytest.param(["Target", "Session"], 0, id="no-band-column"),
        pytest.param(["Target", "Bands"], 0, id="similar-name"),
        pytest.param(["Target", "Band", "band"], 2, id="two-band-columns"),
    ],
)
def test_skip_receiver_regions_needs_the_band_column(columns, found, source, proposal):
    """The receiver band is read from the cadence group key: without the band column the
    setting would skip nothing and say nothing, and with two the later would win."""
    config = get_config()
    config.inference.skip_receiver_regions = True
    args = ["inference", "--inference-files", "catalog.csv", "--proposal", proposal]
    if columns is not None and source == "flag":
        args += ["--cadence-group-by-cols", *columns]
    elif columns is not None:
        config.inference.cadence_group_by_cols = columns
    # The saved value alone, the flag, and the flag that turns the setting off.
    for flags in ([], ["--skip-receiver-regions"], ["--no-skip-receiver-regions"]):
        errors = [
            error
            for error in collect_validation_errors(_parse([*args, *flags]), 1)
            if error.field == "inference.skip_receiver_regions"
        ]
        if found is not None and flags != ["--no-skip-receiver-regions"]:
            [error] = errors
            assert error.fix_kind == "cross_param"
            assert (
                "needs exactly one Band column in --cadence-group-by-cols "
                f"(found {found})" in error.message
            )
        else:
            assert errors == []


@pytest.mark.parametrize("saved", [None, "Band", {"Band": True}], ids=["null", "string", "object"])
def test_skip_receiver_regions_refuses_grouping_columns_that_are_not_a_list(saved):
    config = get_config()
    config.inference.cadence_group_by_cols = saved
    args = ["inference", "--inference-files", "catalog.csv", "--proposal", "tile_grid"]
    [error] = [
        error
        for error in collect_validation_errors(_parse([*args, "--skip-receiver-regions"]), 1)
        if error.field == "inference.skip_receiver_regions"
    ]
    assert "needs exactly one Band column in --cadence-group-by-cols (found 0)" in error.message


@pytest.mark.parametrize(
    ("proposal", "inference_files", "refused"),
    [
        ("tile_grid", None, True),
        ("tile_grid", ["catalog.csv"], False),
        ("energy_detection", None, False),
    ],
)
def test_tile_proposal_needs_a_catalogue(proposal, inference_files, refused):
    # The --test-files path has no tile branch: the setting would be ignored there and
    # would still change the fingerprints.
    args = argparse.Namespace(
        command="inference", proposal=proposal, inference_files=inference_files
    )
    messages = [
        error.message
        for error in collect_validation_errors(args, 1)
        if error.field == "inference.proposal"
    ]
    assert len(messages) == int(refused)
    if refused:
        assert "--inference-files" in messages[0] and "--test-files" in messages[0]


@pytest.mark.parametrize(
    ("proposal_args", "fraction", "refused"),
    [
        (["--proposal", "tile_grid"], 0.3, True),
        ([], 0.3, False),
        (["--proposal", "tile_grid"], 0.5, False),
    ],
)
def test_tile_grid_overlap_stride_validation(proposal_args, fraction, refused):
    args = _parse(
        [
            "inference",
            "--inference-files",
            "catalog.csv",
            *proposal_args,
            "--store-downsampled-stamps",
            "--overlap-fraction",
            str(fraction),
        ]
    )
    errors = [
        error
        for error in collect_validation_errors(args, 1)
        if error.field == "inference.overlap_fraction"
    ]
    assert len(errors) == int(refused)
    if refused:
        [error] = errors
        assert error.current == fraction
        assert error.fix_kind == "cross_param"
        assert "Invalid tile stride 1228" in error.message


@pytest.mark.parametrize("proposal", ["tile_grid", "energy_detection"])
def test_tile_grid_observation_count_validation(proposal):
    args = _parse(
        [
            "inference",
            "--inference-files",
            "catalog.csv",
            "--proposal",
            proposal,
            "--cadence-expected-obs",
            "5",
        ]
    )
    errors = [
        error
        for error in collect_validation_errors(args, 1)
        if error.field == "inference.cadence_expected_obs"
    ]
    assert len(errors) == int(proposal == "tile_grid")
    if proposal == "tile_grid":
        [error] = errors
        assert error.current == 5
        assert error.fix_kind == "cross_param"
        assert (
            "inference.cadence_expected_obs=5 must equal data.num_observations=6" in error.message
        )


@pytest.mark.parametrize("proposal", ["tile_grid", "energy_detection"])
@pytest.mark.parametrize(
    ("data", "inference_settings", "field", "message", "cascade_message"),
    [
        ({"num_observations": 5}, {}, "data.num_observations", "six-observation", None),
        ({"time_bins": 12}, {}, "data.time_bins", "16-time-bin", None),
        (
            {"width_bin": 2048},
            {},
            "inference.stamp_width",
            "Saved config mismatch",
            "--stamp-width (4096) must equal --width-bin (2048)",
        ),
        (
            {"width_bin": 4095},
            {"stamp_width": 4095},
            "inference.stamp_width",
            "stamp_width=4095 is not divisible by downsample_factor=8",
            "--stamp-width (4095) must be divisible by --downsample-factor (8)",
        ),
        (
            {"downsample_factor": 4},
            {},
            "data.width_bin",
            "1024 frequency bins",
            None,
        ),
        ({"downsample_factor": 0}, {}, "data.downsample_factor", "positive integer", None),
        ({"downsample_factor": -8}, {}, "data.downsample_factor", "positive integer", None),
        ({"downsample_factor": 8.0}, {}, "data.downsample_factor", "positive integer", None),
        ({"downsample_factor": True}, {}, "data.downsample_factor", "positive integer", None),
    ],
)
def test_tile_grid_validates_saved_geometry(
    tmp_path, proposal, data, inference_settings, field, message, cascade_message
):
    path = tmp_path / "saved.json"
    path.write_text(
        json.dumps(
            {
                "data": data,
                "inference": {"decision_score": "deterministic", **inference_settings},
            }
        )
    )
    apply_saved_config(str(path))
    args = _parse(["inference", "--inference-files", "catalog.csv", "--proposal", proposal])
    errors = collect_validation_errors(args, 1)
    if proposal == "tile_grid":
        matching = [
            error
            for error in errors
            if error.field == "inference.config_path" and message in error.message
        ]
        [error] = matching
        assert error.fix_kind == "cross_param"
    else:
        messages = [error.message for error in errors if error.field == field]
        if cascade_message is None:
            assert messages == []
        else:
            assert len(messages) == 1 and cascade_message in messages[0]


@pytest.mark.parametrize("value", [16.0, 6.0, None, True])
@pytest.mark.parametrize(
    ("section", "field"),
    [
        ("data", "num_observations"),
        ("data", "time_bins"),
        ("inference", "stamp_width"),
        ("data", "width_bin"),
        ("data", "downsample_factor"),
    ],
)
def test_tile_grid_rejects_noninteger_saved_geometry(tmp_path, section, field, value):
    path = tmp_path / "saved.json"
    saved = {"data": {}, "inference": {"decision_score": "deterministic"}}
    saved[section][field] = value
    path.write_text(json.dumps(saved))
    apply_saved_config(str(path))
    args = _parse(["inference", "--inference-files", "catalog.csv", "--proposal", "tile_grid"])
    message = f"{section}.{field} must be a positive integer, got {value!r}"
    [error] = [error for error in collect_validation_errors(args, 1) if error.message == message]
    assert error.field == "inference.config_path"
    assert error.fix_kind == "cross_param"

    args.proposal = "energy_detection"
    assert all(error.message != message for error in collect_validation_errors(args, 1))
