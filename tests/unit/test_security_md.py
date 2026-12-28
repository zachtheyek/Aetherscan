"""SECURITY.md carries one program that a reader pastes during a token rotation.

Nothing else reads it, so these tests do: the block has to be one command, and its program
has to parse exactly as the raw file has it (it once sat indented inside the list, which
Python refuses) and name requests that the pinned Slack client has.
"""

from __future__ import annotations

import ast
import shlex
from pathlib import Path

import pytest

_SECURITY = Path(__file__).resolve().parents[2] / "SECURITY.md"
_REQUESTS = {"auth_test", "conversations_list", "chat_postMessage"}


def _slack_check_program() -> str:
    text = _SECURITY.read_text(encoding="utf-8")
    step = text.index("7. Verify the new token by asking Slack")
    start = text.index("\n```bash\n", step) + len("\n```bash\n")
    argv = shlex.split(text[start : text.index("\n```\n", start) + 1])
    assert argv[:3] == ["./utils/run_container.sh", "python", "-c"]
    assert len(argv) == 4, "the program must be the one quoted argument of the command"
    return argv[3]


def test_slack_token_check_pastes_from_the_raw_file():
    tree = ast.parse(_slack_check_program())
    called = {
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    assert called >= _REQUESTS


def test_slack_token_check_uses_requests_the_client_has():
    web_client = pytest.importorskip("slack_sdk").WebClient
    assert all(callable(getattr(web_client, name, None)) for name in _REQUESTS)
