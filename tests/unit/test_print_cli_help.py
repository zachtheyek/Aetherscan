"""Unit tests for utils/print_cli_help.py: per-target output against the live argparse
parser, the default 80-column width, and rejection of an unknown target."""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType

import pytest

from aetherscan.cli import setup_argument_parser

_SCRIPT = Path(__file__).resolve().parents[2] / "utils" / "print_cli_help.py"


@pytest.fixture
def print_cli_help(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.setenv("COLUMNS", "80")
    spec = importlib.util.spec_from_file_location("print_cli_help", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("target", ["top", "train", "inference", "all"])
def test_print_cli_help_matches_parser(
    target: str,
    print_cli_help: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    parser = setup_argument_parser()
    subparsers = next(
        action.choices
        for action in parser._actions
        if isinstance(action, argparse._SubParsersAction)
    )
    parsers = {"top": parser, "train": subparsers["train"], "inference": subparsers["inference"]}
    parser.prog = ""
    subparsers["train"].prog = "train"
    subparsers["inference"].prog = "inference"
    expected = (
        "\n".join(item.format_help() for item in parsers.values())
        if target == "all"
        else parsers[target].format_help()
    )

    monkeypatch.setattr(sys, "argv", [str(_SCRIPT), target])
    print_cli_help.main()
    out = capsys.readouterr().out
    assert out == expected
    # Anchors that do not come from the code under test.
    if target in ("train", "inference"):
        assert out.startswith(f"usage: {target} [-h]")
    else:
        assert out.startswith("usage: [-h]")
        assert "{train,inference}" in out
    if target == "all":
        assert out.index("usage: train [-h]") < out.index("usage: inference [-h]")


def _train_help_at(
    columns: str | None, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> str:
    """The script's `train` output with COLUMNS unset (None) or set, loaded afresh each time."""
    # Without COLUMNS argparse asks the terminal, and under pytest's capture that falls back
    # to 80, the script's own default. Make the fallback 200 so the output shows which won.
    monkeypatch.setattr(os, "get_terminal_size", lambda fd=1: os.terminal_size((200, 24)))
    if columns is None:
        # setenv first so monkeypatch has an undo entry: the script's setdefault writes
        # COLUMNS back into os.environ, and delenv alone would leave it set after teardown.
        monkeypatch.setenv("COLUMNS", "80")
        monkeypatch.delenv("COLUMNS")
    else:
        monkeypatch.setenv("COLUMNS", columns)
    spec = importlib.util.spec_from_file_location("print_cli_help_width", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(sys, "argv", [str(_SCRIPT), "train"])
    module.main()
    return capsys.readouterr().out


def test_print_cli_help_wraps_at_80_columns_unless_told_otherwise(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    by_default = _train_help_at(None, monkeypatch, capsys)
    assert os.environ["COLUMNS"] == "80"
    assert by_default == _train_help_at("80", monkeypatch, capsys)
    assert by_default != _train_help_at("200", monkeypatch, capsys)


def test_print_cli_help_rejects_unknown_target(
    print_cli_help: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", [str(_SCRIPT), "unknown"])
    with pytest.raises(SystemExit) as exc:
        print_cli_help.main()

    assert exc.value.code == 1
    assert "Unknown target: 'unknown'" in capsys.readouterr().err
