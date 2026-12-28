"""Exercise the weekly refusal reporter against execution files and a fake GitHub CLI."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / ".github/actions/report-refused-actions/report.sh"
JQ = shutil.which("jq")
if JQ is None:
    pytest.skip("report.sh requires jq", allow_module_level=True)
BASH = shutil.which("bash")
if BASH is None:
    pytest.skip("report.sh requires Bash", allow_module_level=True)

MARKER = "<!-- aetherscan-update-docs week=2026-W53 -->"
ISSUE_BODY = f"{MARKER}\n\nWeekly report.\n"
RUN_URL = "https://github.com/example/aetherscan/actions/runs/123"
FAKE_GH = """\
import json
import os
import sys
from pathlib import Path

root = Path(__file__).parent
args = sys.argv[1:]
if args == ["--version"]:
    print("fake gh")
    sys.exit(0)
with (root / "gh.log").open("a") as log:
    print(json.dumps(args), file=log)
assert os.environ["GH_TOKEN"] == "fake-workflow-token"
assert os.environ["GH_REPO"] == "example/aetherscan"
if args[1] == os.environ.get("FAKE_GH_FAIL"):
    sys.exit("simulated gh failure")
body = root / "issue-body"
if args == ["issue", "list", "--state", "open", "--limit", "200", "--json", "number,body"]:
    print((root / "issues.json").read_text())
elif args == ["issue", "view", "42", "--json", "body,state"]:
    print(json.dumps({"body": body.read_text(), "state": (root / "issue-state").read_text()}))
elif args == ["issue", "edit", "42", "--body-file", "-"]:
    body.write_text(sys.stdin.read())
else:
    sys.exit(f"Unexpected gh arguments: {args}")
"""


@pytest.fixture
def report_env(tmp_path: Path) -> dict[str, str]:
    gh = tmp_path / "gh"
    gh.write_text(f"#!{sys.executable}\n{FAKE_GH}")
    gh.chmod(0o755)
    # The isolated PATH has no real gh to fall back to.
    (tmp_path / "jq").symlink_to(JQ)
    shell_env = {"PATH": str(tmp_path)}
    probe = subprocess.run(
        [BASH, "-c", "type -t gh; type -P gh; gh --version"],
        env=shell_env,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if probe.returncode != 0 or probe.stdout.splitlines() != ["file", str(gh), "fake gh"]:
        pytest.skip(
            "fake gh cannot be executed from this temporary directory "
            "(mounted noexec?); pass --basetemp on a filesystem that allows execution"
        )

    (tmp_path / "gh.log").touch()
    (tmp_path / "issue-body").write_text(ISSUE_BODY)
    (tmp_path / "issue-state").write_text("OPEN")
    (tmp_path / "issues.json").write_text(
        json.dumps([{"number": 41, "body": None}, {"number": 42, "body": ISSUE_BODY}])
    )
    return {
        **shell_env,
        "EXECUTION_FILE": str(tmp_path / "execution.json"),
        "ISSUE_MARKER": MARKER,
        "GH_TOKEN": "fake-workflow-token",
        "GH_REPO": "example/aetherscan",
        "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
        "GITHUB_SERVER_URL": "https://github.com",
        "GITHUB_REPOSITORY": "example/aetherscan",
        "GITHUB_RUN_ID": "123",
    }


def _write_result(report_env: dict[str, str], *denials: dict[str, object]) -> None:
    Path(report_env["EXECUTION_FILE"]).write_text(
        json.dumps(
            [
                {"type": "result", "permission_denials": [{"tool_name": "EarlierResult"}]},
                {"type": "result", "permission_denials": denials},
                {"type": "assistant", "message": "Not a result"},
            ]
        )
    )


def _run_report(report_env: dict[str, str]) -> str:
    result = subprocess.run(
        [BASH, str(SCRIPT)], env=report_env, capture_output=True, text=True, timeout=10, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stderr == ""
    return result.stdout


def test_no_refusals(tmp_path: Path, report_env: dict[str, str]) -> None:
    _write_result(report_env)

    assert _run_report(report_env) == ""
    assert (tmp_path / "summary").read_text() == "no refused actions\n"
    assert (tmp_path / "gh.log").read_text() == ""


def test_refusals_are_counted_and_identical_lines_collapsed(
    tmp_path: Path, report_env: dict[str, str]
) -> None:
    bash = {"tool_name": "Bash", "tool_use_id": "a", "tool_input": {"command": "gh issue comment"}}
    _write_result(
        report_env,
        bash,
        {**bash, "tool_use_id": "b"},
        {"tool_name": "Edit", "tool_use_id": "c", "tool_input": {"file_path": "README.md"}},
    )

    assert _run_report(report_env).startswith("::warning::3 assistant actions refused")
    assert (tmp_path / "summary").read_text().splitlines() == [
        "### Refused actions (3)",
        "",
        "    Bash: gh issue comment (2x)",
        "    Edit: file_path (1x)",
    ]
    body = (tmp_path / "issue-body").read_text()
    assert body.startswith(ISSUE_BODY)
    assert body.count("**Refused actions:**") == 1
    assert "allow-list refused 3" in body
    assert "report above may therefore be incomplete" in body
    assert RUN_URL in body


def test_run_twice_adds_one_footer(tmp_path: Path, report_env: dict[str, str]) -> None:
    _write_result(report_env, {"tool_name": "Read", "tool_input": {"file_path": "README.md"}})

    _run_report(report_env)
    updated = (tmp_path / "issue-body").read_text()
    _run_report(report_env)

    assert updated != ISSUE_BODY
    assert (tmp_path / "issue-body").read_text() == updated
    assert (tmp_path / "gh.log").read_text().count('"edit"') == 1


@pytest.mark.parametrize("state", ["missing", "closed"])
def test_no_open_issue_with_marker(tmp_path: Path, report_env: dict[str, str], state: str) -> None:
    if state == "missing":
        (tmp_path / "issues.json").write_text(json.dumps([{"number": 41, "body": "Other issue"}]))
    else:
        (tmp_path / "issue-state").write_text("CLOSED")
    _write_result(report_env, {"tool_name": "Read", "tool_input": {"file_path": "README.md"}})

    assert _run_report(report_env).startswith("::warning::1 assistant action refused")
    assert "Read: file_path (1x)" in (tmp_path / "summary").read_text()
    assert '"edit"' not in (tmp_path / "gh.log").read_text()
    assert (tmp_path / "issue-body").read_text() == ISSUE_BODY


@pytest.mark.parametrize(
    ("failure", "warning"),
    [
        ("list", "Could not list open issues for the refused-actions footer."),
        ("parse", "Could not parse the open issue list for the refused-actions footer."),
        ("view", "Could not read the issue for the refused-actions footer."),
        ("edit", "Could not append the refused-actions footer to the issue."),
    ],
)
def test_issue_footer_failures_keep_refusal_summary(
    tmp_path: Path, report_env: dict[str, str], failure: str, warning: str
) -> None:
    if failure == "parse":
        (tmp_path / "issues.json").write_text("not json")
    else:
        report_env["FAKE_GH_FAIL"] = failure
    _write_result(report_env, {"tool_name": "Read", "tool_input": {"file_path": "README.md"}})

    assert _run_report(report_env).splitlines() == [
        "::warning::1 assistant action refused by the allow-list. See the job summary.",
        f"::warning::{warning}",
    ]
    assert "Read: file_path (1x)" in (tmp_path / "summary").read_text()
    assert (tmp_path / "issue-body").read_text() == ISSUE_BODY


@pytest.mark.parametrize(
    "contents", [None, '[{"type":"assistant"}]', '[{"type":"result"}]', "invalid JSON"]
)
def test_unknown_refusals(tmp_path: Path, report_env: dict[str, str], contents: str | None) -> None:
    if contents is not None:
        Path(report_env["EXECUTION_FILE"]).write_text(contents)

    assert _run_report(report_env).startswith("::warning::Refused actions unknown")
    assert not (tmp_path / "summary").exists()
    assert (tmp_path / "gh.log").read_text() == ""


def test_bash_is_truncated_and_other_inputs_are_redacted(
    tmp_path: Path, report_env: dict[str, str]
) -> None:
    command = "echo\n" + "x" * 210 + "never-show-command-tail"
    secret = "ghp_looks_like_a_secret"
    _write_result(
        report_env,
        {"tool_name": "Bash", "tool_input": {"command": command}},
        {"tool_name": "WebFetch", "tool_input": {"url": secret}},
    )

    output = _run_report(report_env)
    summary = (tmp_path / "summary").read_text()
    assert summary.splitlines()[2:] == [
        f"    Bash: echo {'x' * 195} (1x)",
        "    WebFetch: url (1x)",
    ]
    gh_received = (tmp_path / "gh.log").read_text() + (tmp_path / "issue-body").read_text()
    for private in (secret, "never-show-command-tail"):
        assert private not in output + summary + gh_received


def test_malformed_refusal_keeps_other_details(tmp_path: Path, report_env: dict[str, str]) -> None:
    _write_result(
        report_env,
        {"tool_name": "Edit", "tool_input": "unexpected"},
        {"tool_name": "Bash", "tool_input": {"command": 123}},
        {"tool_name": "Read", "tool_input": {"file_path": "README.md"}},
    )

    assert _run_report(report_env).startswith("::warning::3 assistant actions refused")
    assert (tmp_path / "summary").read_text().splitlines() == [
        "### Refused actions (3)",
        "",
        "    Bash: (details unavailable) (1x)",
        "    Edit: (details unavailable) (1x)",
        "    Read: file_path (1x)",
    ]
