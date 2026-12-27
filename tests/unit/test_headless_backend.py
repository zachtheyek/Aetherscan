"""Check the Matplotlib default in a fresh interpreter."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest


@pytest.mark.parametrize(("override", "expected"), [(None, "Agg"), ("", "Agg"), ("svg", "svg")])
def test_import_selects_headless_backend(override, expected):
    env = dict(os.environ)
    env.pop("MPLBACKEND", None)
    env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)
    if override is not None:
        env["MPLBACKEND"] = override

    child = subprocess.run(
        [
            sys.executable,
            "-c",
            "import aetherscan, os, matplotlib; "
            "print(os.environ.get('MPLBACKEND')); print(matplotlib.get_backend())",
        ],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
        check=True,
    )
    assert child.stdout.lower().splitlines() == [expected.lower(), expected.lower()]
