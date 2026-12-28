#!/usr/bin/env python3
"""
Print argparse --help output for Aetherscan's top-level, train, and inference parsers.

Uses short program names (e.g. `train`) and defaults COLUMNS to 80 for consistent wrapping.
Invoke as
`PYTHONPATH=src python utils/print_cli_help.py [top|train|inference|all]`; the default `all`
emits all three blocks separated by blank lines. Imports only aetherscan.config and
aetherscan.cli (both stdlib-only), so it doesn't require TensorFlow or the conda env.
"""

from __future__ import annotations

import argparse
import os
import sys

# Pin terminal width so argparse wraps deterministically regardless of where
# this runs (CI, container, local terminal). Must be set before any argparse
# parser is constructed — argparse reads COLUMNS at HelpFormatter init time.
os.environ.setdefault("COLUMNS", "80")

from aetherscan.cli import setup_argument_parser  # noqa: E402
from aetherscan.config import init_config  # noqa: E402


def _emit(parser: argparse.ArgumentParser, prog: str) -> None:
    """Print help for `parser` with `parser.prog` overridden to `prog`."""
    saved = parser.prog
    parser.prog = prog
    try:
        parser.print_help()
    finally:
        parser.prog = saved


def main() -> None:
    init_config()
    parser = setup_argument_parser()

    subparsers: dict[str, argparse.ArgumentParser] = {
        name: action.choices[name]
        for action in parser._actions
        if isinstance(action, argparse._SubParsersAction)
        for name in action.choices
    }

    target = sys.argv[1] if len(sys.argv) > 1 else "all"
    valid = {"top", "train", "inference", "all"}
    if target not in valid:
        sys.stderr.write(f"Unknown target: {target!r}. Use one of: {sorted(valid)}.\n")
        sys.exit(1)

    emit_top = target in ("top", "all")
    emit_train = target in ("train", "all")
    emit_inf = target in ("inference", "all")

    first = True
    if emit_top:
        _emit(parser, "")
        first = False
    if emit_train:
        if not first:
            print()
        _emit(subparsers["train"], "train")
        first = False
    if emit_inf:
        if not first:
            print()
        _emit(subparsers["inference"], "inference")


if __name__ == "__main__":
    main()
