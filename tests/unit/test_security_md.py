"""SECURITY.md carries one program that a reader pastes during a token rotation.

Nothing else reads it, so these tests do: the block has to be one command, and its program
has to parse exactly as the raw file has it (it once sat indented inside the list, which
Python refuses) and name requests that the pinned Slack client has.
"""

from __future__ import annotations

import ast
import re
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


def _slack_requests() -> set[str]:
    tree = ast.parse(_slack_check_program())
    return {
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "client"
    }


def test_slack_token_check_pastes_from_the_raw_file():
    assert _slack_requests() == _REQUESTS


def test_slack_token_check_uses_requests_the_client_has():
    web_client = pytest.importorskip("slack_sdk").WebClient
    missing = sorted(n for n in _slack_requests() if not callable(getattr(web_client, n, None)))
    assert not missing, f"not on the pinned WebClient: {missing}"


def _granted_scopes() -> set[str]:
    """The scope list of step 5: what follows "scopes:" up to the end of that sentence."""
    text = _SECURITY.read_text(encoding="utf-8")
    reinstall = next(line for line in text.splitlines() if line.startswith("5. Reinstall the "))
    return set(re.findall(r"`([a-z:.-]+)`", reinstall.split("scopes:", 1)[1].split(". ", 1)[0]))


def test_scopes_named_in_the_check_come_from_the_reinstall_step():
    """Step 7's text names scopes; step 5 is the list they come from. Keep the two in step.

    Step 5 also grants nothing the pipeline's Slack code does not use (least privilege).
    """
    text = _SECURITY.read_text(encoding="utf-8")
    granted = _granted_scopes()
    start = text.index("7. Verify the new token by asking Slack")
    scope = r"`((?:channels|chat|files|groups):[a-z.]+)`"
    named = set(re.findall(scope, text[start : text.index("\n---\n", start)]))
    assert {"channels:read", "chat:write", "groups:read"} <= named <= granted
    # Every scope of the reinstall step is one the pipeline's Slack code uses: listing
    # channels (public and private), posting, and uploading plots. Nothing else is granted.
    assert granted == {"channels:read", "chat:write", "files:write", "groups:read"}


def test_the_repo_context_skill_lists_the_same_scopes():
    skill = _SECURITY.parent / ".claude" / "skills" / "aetherscan-repo-context" / "SKILL.md"
    line = next(
        line
        for line in skill.read_text(encoding="utf-8").splitlines()
        if "reinstall with scopes" in line
    )
    listed = re.search(r"reinstall with scopes `([^`]+)`", line).group(1)
    assert {scope.strip() for scope in listed.split(",")} == _granted_scopes()
