"""Exercise the weekly refusal reporter against execution files and a fake GitHub CLI."""

from __future__ import annotations

import json
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

GITHUB_DIR = Path(__file__).resolve().parents[2] / ".github"
ACTION_DIR = GITHUB_DIR / "actions/report-refused-actions"
SCRIPT = ACTION_DIR / "report.sh"
WEEKLY_WORKFLOWS = ["claude-dependency-check", "claude-flaky-test-tracker", "claude-update-docs"]

MARKER = "<!-- aetherscan-update-docs week=2026-W53 -->"
ISSUE_BODY = f"{MARKER}\n\nWeekly report.\n"
RUN_URL = "https://github.com/example/aetherscan/actions/runs/123"
UNKNOWN = "::warning::Refused actions unknown. See the job summary.\n"
NO_FOOTER = "No open issue carries this week's marker, so no footer was added."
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
    if os.environ.get("FAKE_GH_FAIL") == "decision":
        print(json.dumps({"body": 123, "state": "OPEN"}))
    else:
        print(json.dumps({"body": body.read_text(), "state": (root / "issue-state").read_text()}))
elif args == ["issue", "edit", "42", "--body-file", "-"]:
    body.write_text(sys.stdin.read())
else:
    sys.exit(f"Unexpected gh arguments: {args}")
"""


@pytest.fixture
def report_env(tmp_path: Path) -> dict[str, str]:
    jq = shutil.which("jq")
    if jq is None:
        pytest.skip("report.sh requires jq")
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("report.sh requires Bash")
    gh = tmp_path / "gh"
    gh.write_text(f"#!{sys.executable}\n{FAKE_GH}")
    gh.chmod(0o755)
    # The isolated PATH has no real gh to fall back to.
    (tmp_path / "jq").symlink_to(jq)
    shell_env = {"PATH": str(tmp_path)}
    probe = subprocess.run(
        [bash, "-c", "type -t gh; type -P gh; gh --version"],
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
                {"type": "result", "permission_denials": denials},
                {"type": "assistant", "message": "Not a result"},
            ]
        )
    )


def _run_report(report_env: dict[str, str]) -> str:
    bash = shutil.which("bash")
    assert bash is not None
    result = subprocess.run(
        [bash, str(SCRIPT)], env=report_env, capture_output=True, text=True, timeout=10, check=False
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


def test_json_lines_refusals_are_counted(tmp_path: Path, report_env: dict[str, str]) -> None:
    messages = [
        {"type": "assistant", "message": "Not a result"},
        {
            "type": "result",
            "permission_denials": [
                {"tool_name": "Read", "tool_input": {"path": "README.md"}},
                {"tool_name": "Bash", "tool_input": {"command": "echo two"}},
            ],
        },
    ]
    Path(report_env["EXECUTION_FILE"]).write_text("".join(f"{json.dumps(m)}\n" for m in messages))

    assert _run_report(report_env) == (
        "::warning::2 assistant actions refused by the allow-list. See the job summary.\n"
    )
    assert (tmp_path / "summary").read_text().splitlines() == [
        "### Refused actions (2)",
        "",
        "    Bash: echo two (1x)",
        "    Read: path (1x)",
    ]
    body = (tmp_path / "issue-body").read_text()
    assert body.count("**Refused actions:**") == 1
    assert "allow-list refused 2 of the run’s actions." in body
    assert RUN_URL in body


@pytest.mark.parametrize(
    ("earlier_id", "later_id", "later_command", "expected"),
    [
        ("a", "b", "echo second", 2),
        ("a", "a", "echo second", 1),
        (None, None, "echo second", 2),
        (None, None, "echo first", 1),
    ],
    ids=["distinct-ids", "repeated-id", "distinct-entries-without-ids", "repeat-without-id"],
)
def test_merges_result_lists(
    tmp_path: Path,
    report_env: dict[str, str],
    earlier_id: str | None,
    later_id: str | None,
    later_command: str,
    expected: int,
) -> None:
    messages: list[object] = [None]
    for command, tool_id in [("echo first", earlier_id), (later_command, later_id)]:
        refusal: dict[str, object] = {"tool_name": "Bash", "tool_input": {"command": command}}
        if tool_id is not None:
            refusal["tool_use_id"] = tool_id
        messages.append({"type": "result", "permission_denials": [refusal]})
    Path(report_env["EXECUTION_FILE"]).write_text(json.dumps(messages))

    assert _run_report(report_env).startswith(f"::warning::{expected} assistant action")
    summary = (tmp_path / "summary").read_text()
    assert summary.splitlines()[0] == f"### Refused actions ({expected})"
    assert summary.count("Bash: echo") == expected
    assert f"allow-list refused {expected}" in (tmp_path / "issue-body").read_text()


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

    assert _run_report(report_env) == (
        "::warning::1 assistant action refused by the allow-list. See the job summary.\n"
    )
    summary = (tmp_path / "summary").read_text()
    assert "Read: file_path (1x)" in summary
    assert summary.splitlines().count(NO_FOOTER) == 1
    assert '"edit"' not in (tmp_path / "gh.log").read_text()
    assert (tmp_path / "issue-body").read_text() == ISSUE_BODY


@pytest.mark.parametrize(
    ("failure", "warning"),
    [
        ("list", "Could not list open issues for the refused-actions footer."),
        ("parse", "Could not parse the open issue list for the refused-actions footer."),
        ("view", "Could not read the issue for the refused-actions footer."),
        ("decision", "Could not determine whether to append the refused-actions footer."),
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
    ("contents", "reason", "structure"),
    [
        (None, "The execution file does not exist or cannot be read.", None),
        ("", "The execution file is not valid JSON.", None),
        ("invalid JSON", "The execution file is not valid JSON.", None),
        (
            '{"type":"result","permission_denials":[{}]}\n{"type":"result"',
            "The execution file is not valid JSON.",
            None,
        ),
        ("null", "The execution file is not the expected list of messages.", "JSON type: null"),
        (
            '{"transcript\\nkey\\u2028x\\u2029y":"hidden-value"}',
            "The execution file is not the expected list of messages.",
            "JSON type: object; keys: [transcript key x y]",
        ),
        (
            '[{"type":"result","permission_denials":[{}]}]\n' * 2,
            "No result message carries a list of refused actions.",
            "JSON type: array; entries: 2; message types: [non-object=2]; result keys: []",
        ),
        (
            '[{"type":"result","permission_denials":null},123]',
            "No result message carries a list of refused actions.",
            "JSON type: array; entries: 2; message types: [non-object=1, result=1]; "
            "result keys: [permission_denials, type]",
        ),
        (
            '[{"type":"assistant"},{"type":"assistant"},{"type":"hidden-value"}]',
            "No result message carries a list of refused actions.",
            "JSON type: array; entries: 3; message types: [assistant=2, other=1]; result keys: []",
        ),
        (
            '[{"type":"result","cost":"hidden-value"},{"type":"result","permission_denials":null}]',
            "No result message carries a list of refused actions.",
            "JSON type: array; entries: 2; message types: [result=2]; "
            "result keys: [cost, permission_denials, type]",
        ),
    ],
)
def test_unknown_refusals(
    tmp_path: Path,
    report_env: dict[str, str],
    contents: str | None,
    reason: str,
    structure: str | None,
) -> None:
    if contents is not None:
        Path(report_env["EXECUTION_FILE"]).write_text(contents)

    assert _run_report(report_env) == UNKNOWN
    expected = f"### Refused actions: unknown\n\n{reason}\n"
    if structure is not None:
        expected += f"\n    {structure}\n"
    assert (tmp_path / "summary").read_text() == expected
    assert (tmp_path / "gh.log").read_text() == ""


def test_structure_is_capped(tmp_path: Path, report_env: dict[str, str]) -> None:
    Path(report_env["EXECUTION_FILE"]).write_text(json.dumps({"x" * 600: "hidden-value"}))

    assert _run_report(report_env) == UNKNOWN
    structure = (tmp_path / "summary").read_text().splitlines()[-1].removeprefix("    ")
    assert structure == ("JSON type: object; keys: [" + "x" * 600)[:500]


def test_no_execution_file_path(tmp_path: Path, report_env: dict[str, str]) -> None:
    report_env["EXECUTION_FILE"] = ""

    assert _run_report(report_env) == UNKNOWN
    assert (tmp_path / "summary").read_text() == (
        "### Refused actions: unknown\n\nThe assistant step gave no execution file path.\n"
    )
    assert (tmp_path / "gh.log").read_text() == ""


@pytest.mark.parametrize("marker", ["", " \t\n"])
def test_blank_marker_skips_gh(tmp_path: Path, report_env: dict[str, str], marker: str) -> None:
    report_env["ISSUE_MARKER"] = marker
    _write_result(report_env, {"tool_name": "Read", "tool_input": {"path": "README.md"}})

    output = _run_report(report_env)
    assert "::warning::The weekly issue marker is blank." in output
    assert "Read: path (1x)" in (tmp_path / "summary").read_text()
    assert (tmp_path / "gh.log").read_text() == ""


def test_summary_path_is_optional(tmp_path: Path, report_env: dict[str, str]) -> None:
    del report_env["GITHUB_STEP_SUMMARY"]
    _write_result(report_env, {"tool_name": "Read", "tool_input": {"path": "README.md"}})

    assert _run_report(report_env).startswith("::warning::1 assistant action refused")
    assert not (tmp_path / "summary").exists()
    assert RUN_URL in (tmp_path / "issue-body").read_text()


@pytest.mark.parametrize(
    "summary_path", ["missing/summary", "."], ids=["missing-parent", "directory"]
)
def test_unwritable_summary_still_appends_footer(
    tmp_path: Path, report_env: dict[str, str], summary_path: str
) -> None:
    report_env["GITHUB_STEP_SUMMARY"] = str(tmp_path / summary_path)
    _write_result(report_env, {"tool_name": "Read", "tool_input": {"path": "README.md"}})

    assert _run_report(report_env) == (
        "::warning::1 assistant action refused by the allow-list. See the job summary.\n"
    )
    assert '"edit"' in (tmp_path / "gh.log").read_text()
    assert RUN_URL in (tmp_path / "issue-body").read_text()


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
        f"    Bash: echo {'x' * 195} [truncated] (1x)",
        "    WebFetch: url (1x)",
    ]
    gh_received = (tmp_path / "gh.log").read_text() + (tmp_path / "issue-body").read_text()
    for private in (secret, "never-show-command-tail"):
        assert private not in output + summary + gh_received


@pytest.mark.parametrize(("length", "suffix"), [(200, ""), (201, " [truncated]")])
def test_bash_truncation_boundary(
    tmp_path: Path, report_env: dict[str, str], length: int, suffix: str
) -> None:
    _write_result(report_env, {"tool_name": "Bash", "tool_input": {"command": "x" * length}})

    _run_report(report_env)
    assert (tmp_path / "summary").read_text().splitlines()[
        2
    ] == f"    Bash: {'x' * 200}{suffix} (1x)"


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


@pytest.mark.parametrize("name", WEEKLY_WORKFLOWS)
def test_weekly_reporter_wiring(name: str) -> None:
    workflow = yaml.safe_load((GITHUB_DIR / "workflows" / f"{name}.yml").read_text())
    job = workflow["jobs"][name]
    steps = job["steps"]
    (assistant,) = [step for step in steps if step.get("id") == "claude"]
    assert assistant["uses"].startswith("anthropics/claude-code-action@")
    args = assistant["with"]["claude_args"].splitlines()
    (allowed_at,) = [i for i, line in enumerate(args) if line.startswith("--allowedTools ")]
    assert args[allowed_at - 1 : allowed_at] == ["--permission-mode default"]
    _, allow_list = shlex.split(args[allowed_at])
    tools = {tool.strip() for tool in allow_list.split(",")}
    file_writers = {"Edit", "Write", "MultiEdit", "NotebookEdit"}
    assert file_writers.isdisjoint(tool.partition("(")[0] for tool in tools)
    assert tools.isdisjoint({"Bash", "Bash(*)", "Bash(:*)"})
    # The Bash rules the guide names as able to write files.
    writers = ("Bash(gh run download", "Bash(gh pr checkout", "Bash(git checkout")
    assert not [tool for tool in tools if tool.startswith(writers)]
    # And for rules nobody has thought of yet: every Bash rule is a `gh` command.
    assert all(tool.startswith("Bash(gh ") for tool in tools if tool.startswith("Bash"))
    (reporter,) = [step for step in steps if step.get("name") == "Report refused actions"]
    assert steps.index(assistant) < steps.index(reporter)
    assert reporter["uses"] == "./.github/actions/report-refused-actions"
    assert reporter["if"] == "${{ !cancelled() && steps.reporter_check.conclusion == 'success' }}"
    assert reporter["with"]["execution_file"] == "${{ steps.claude.outputs.execution_file }}"
    assert reporter["with"]["github_token"] == "${{ github.token }}"
    assert job["permissions"]["issues"] == "write"

    (checkout,) = [step for step in steps if step.get("uses", "").startswith("actions/checkout@")]
    assert steps.index(checkout) < steps.index(assistant)
    assert checkout["if"] == assistant["if"]
    assert {"path", "sparse-checkout"}.isdisjoint(checkout.get("with", {}))

    # The reporter's files are recorded between checkout and the assistant, compared between
    # the assistant and the reporter, and the reporter runs only after a successful check.
    (record,) = [step for step in steps if step.get("id") == "reporter_digest"]
    (check,) = [step for step in steps if step.get("id") == "reporter_check"]
    order = [steps.index(step) for step in (checkout, record, assistant, check, reporter)]
    assert order == sorted(order)
    assert record["if"] == checkout["if"]
    assert check["if"] == "${{ !cancelled() && steps.claude.conclusion != 'skipped' }}"
    assert check["env"] == {"EXPECTED": "${{ steps.reporter_digest.outputs.digest }}"}
    digest = re.compile(r'"\$\(cat (.+?) \| sha256sum \| cut -d. . -f1\)"', re.DOTALL)
    (recorded,) = digest.findall(record["run"])
    (checked,) = digest.findall(check["run"])
    assert recorded == checked
    assert {
        Path(path).name for path in re.findall(r"\S+/report-refused-actions/(\S+)", checked)
    } == {path.name for path in ACTION_DIR.iterdir()}
    assert "git " not in check["run"]

    (guard,) = [step["run"] for step in steps if step.get("id") == "guard"]
    (guard_marker,) = re.findall(r'^MARKER="(<!-- .*? -->)"$', guard, re.MULTILINE)
    assert 'grep -qF "$MARKER"' in guard
    week_expression = "${{ steps.guard.outputs.week }}"
    marker = reporter["with"]["issue_marker"].replace(week_expression, "<WEEK>")
    prompt = assistant["with"]["prompt"].replace(week_expression, "<WEEK>")
    assert week_expression in reporter["with"]["issue_marker"]
    assert marker == guard_marker.replace("$WEEK", "<WEEK>")
    assert f"`{marker}`" in prompt


@pytest.mark.parametrize("name", WEEKLY_WORKFLOWS)
@pytest.mark.parametrize("flags", ["-e", "-eo pipefail"], ids=["default-shell", "shell-bash"])
def test_reporter_integrity_steps(name: str, flags: str, tmp_path: Path) -> None:
    """Run the two inline scripts under the runner's shells: the check passes only on unchanged files.

    A `run:` step without `shell:` is `bash -e {0}`; with `shell: bash` it is
    `bash --noprofile --norc -eo pipefail {0}`. The steps name no shell, and must hold in both.
    """
    bash, sha256sum = shutil.which("bash"), shutil.which("sha256sum")
    if bash is None or sha256sum is None:
        pytest.skip("the integrity steps need bash and sha256sum")
    workflow = yaml.safe_load((GITHUB_DIR / "workflows" / f"{name}.yml").read_text())
    steps = {step.get("id"): step for step in workflow["jobs"][name]["steps"]}
    copy = tmp_path / ".github/actions/report-refused-actions"
    shutil.copytree(ACTION_DIR, copy)

    def run(step: str, **env: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [bash, "--noprofile", "--norc", *flags.split(), "-c", steps[step]["run"]],
            cwd=tmp_path,
            env={"PATH": f"{Path(bash).parent}:{Path(sha256sum).parent}:/usr/bin:/bin", **env},
            capture_output=True,
            text=True,
            check=False,
        )

    output = tmp_path / "output"
    assert run("reporter_digest", GITHUB_OUTPUT=str(output)).returncode == 0
    (expected,) = re.findall(r"^digest=([0-9a-f]{64})$", output.read_text(), re.MULTILINE)

    unchanged = run("reporter_check", EXPECTED=expected)
    assert (unchanged.returncode, unchanged.stdout) == (0, "")
    assert run("reporter_check", EXPECTED="").returncode == 1
    with (copy / "report.sh").open("a") as script:
        script.write("true\n")
    changed = run("reporter_check", EXPECTED=expected)
    assert changed.returncode == 1 and changed.stdout.startswith("::error::")
    shutil.copy(ACTION_DIR / "report.sh", copy / "report.sh")
    assert run("reporter_check", EXPECTED=expected).returncode == 0
    (copy / "action.yml").unlink()
    assert run("reporter_check", EXPECTED=expected).returncode == 1


def test_composite_passes_inputs_to_script() -> None:
    action = yaml.safe_load((ACTION_DIR / "action.yml").read_text())
    assert action["runs"]["using"] == "composite"
    (step,) = action["runs"]["steps"]
    assert step["run"] == 'bash "$GITHUB_ACTION_PATH/report.sh"'
    assert step["env"]["EXECUTION_FILE"] == "${{ inputs.execution_file }}"
    assert step["env"]["ISSUE_MARKER"] == "${{ inputs.issue_marker }}"
    assert step["env"]["GH_TOKEN"] == "${{ inputs.github_token }}"
