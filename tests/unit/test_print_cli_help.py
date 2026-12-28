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
    assert capsys.readouterr().out == expected


def test_print_cli_help_defaults_to_80_columns(monkeypatch: pytest.MonkeyPatch) -> None:
    # argparse reads COLUMNS when it formats; the script sets it only when it is unset.
    monkeypatch.delenv("COLUMNS", raising=False)
    spec = importlib.util.spec_from_file_location("print_cli_help_default_width", _SCRIPT)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
    assert os.environ["COLUMNS"] == "80"


def test_print_cli_help_rejects_unknown_target(
    print_cli_help: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", [str(_SCRIPT), "unknown"])
    with pytest.raises(SystemExit) as exc:
        print_cli_help.main()

    assert exc.value.code == 1
    assert "Unknown target: 'unknown'" in capsys.readouterr().err
