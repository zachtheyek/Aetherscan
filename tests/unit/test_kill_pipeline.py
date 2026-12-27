"""Exercise run selection and signals against small, real process trees."""

from __future__ import annotations

import contextlib
import os
import select
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "utils" / "kill_pipeline.sh"
BASH = shutil.which("bash")
if BASH is None:
    pytest.skip("kill_pipeline.sh requires Bash 4 or newer", allow_module_level=True)
if subprocess.run([BASH, "-c", "((BASH_VERSINFO[0] >= 4))"], check=False).returncode:
    pytest.skip(
        "kill_pipeline.sh uses mapfile and requires Bash 4 or newer", allow_module_level=True
    )
if shutil.which("pgrep") is None:
    pytest.skip("kill_pipeline.sh requires pgrep", allow_module_level=True)
if (
    subprocess.run(
        ["pgrep", "-u", str(os.geteuid()), "-P", str(os.getpid()), "."],
        capture_output=True,
        check=False,
    ).returncode
    > 1
    or subprocess.run(
        ["ps", "-o", "stat=", "-p", str(os.getpid())],
        capture_output=True,
        check=False,
    ).returncode
):
    pytest.skip(
        "kill_pipeline.sh tests require process listing via pgrep and ps", allow_module_level=True
    )


FIXTURE_MAIN = """\
import os
import signal
import sys
from pathlib import Path

child = os.fork()
if child == 0:
    while True:
        signal.pause()

pidfile = None
if "--producer-dir" in sys.argv:
    pidfile = Path(sys.argv[sys.argv.index("--producer-dir") + 1]) / "producer.pid"
    pidfile.parent.mkdir(parents=True, exist_ok=True)
    pidfile.write_text(str(child))

def stop(signum, frame):
    os.kill(child, signal.SIGTERM)
    os.waitpid(child, 0)
    if pidfile:
        pidfile.unlink()
    sys.exit(143)

signal.signal(signal.SIGTERM, signal.SIG_IGN if "--ignore-term" in sys.argv else stop)
print(os.getpid(), child, flush=True)
while True:
    signal.pause()
"""

FULL_A = "test_fixture_20261227_010000"
FULL_B = "inf_fixture_20261227_010000"


@pytest.fixture
def processes(tmp_path):
    package = tmp_path / "aetherscan"
    package.mkdir()
    (package / "__init__.py").touch()
    (package / "main.py").write_text(FIXTURE_MAIN)
    root = tmp_path / "round_data"
    started = []

    def start(command):
        # Keep a shell parent for the main, which classifies Python-parented
        # processes as workers. A separate session lets teardown reach both PIDs.
        proc = subprocess.Popen(
            [BASH, "-c", '"$@" & wait "$!"', "fixture", sys.executable, *command],
            cwd=tmp_path,
            env={**os.environ, "PYTHONPATH": str(tmp_path)},
            stdout=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        record = [proc, ()]
        started.append(record)
        assert select.select([proc.stdout], [], [], 10)[0], "fixture never became ready"
        pids = tuple(map(int, proc.stdout.readline().split()))
        assert pids, "fixture exited before reporting its PIDs"
        record[1] = pids
        return proc, pids

    def tree(save_tag, *, full_tag=None, load_tag=None, ignore_term=False):
        command = ["-m", "aetherscan.main", "inference", "--save-tag", save_tag]
        if load_tag:
            command.extend(["--load-tag", load_tag])
        if full_tag:
            command.extend(["--producer-dir", str(root / full_tag)])
        if ignore_term:
            command.append("--ignore-term")
        return start(command)

    def orphan(full_tag):
        _, (pid,) = start(
            [
                "-c",
                "import os, signal; print(os.getpid(), flush=True); signal.pause()",
            ]
        )
        pidfile = root / full_tag / "producer.pid"
        pidfile.parent.mkdir(parents=True)
        pidfile.write_text(str(pid))
        return pid

    try:
        yield root, tree, orphan
    finally:
        # Every process by PID, then the group: a group whose members have all exited
        # answers with an error on some systems, and one failure must not spare the rest.
        for proc, pids in started:
            for pid in pids:
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.kill(pid, signal.SIGKILL)
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=10)
            proc.stdout.close()


def stop(root, *args):
    return subprocess.run(
        [BASH, str(SCRIPT), "--round-data-root", str(root), "--timeout", "3", *args],
        capture_output=True,
        text=True,
        timeout=12,
        check=False,
    )


def alive(pid):
    result = subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True, check=False
    )
    state = result.stdout.strip()
    return result.returncode == 0 and bool(state) and not state.startswith("Z")


def assert_status(result, expected):
    assert result.returncode == expected, result.stdout + result.stderr


@pytest.mark.parametrize("selector", ["--pid", "--tag", "--dry-run"])
def test_select_one_live_run(processes, selector):
    root, tree, _ = processes
    _, a = tree("test", full_tag=FULL_A)
    _, b = tree("inf")
    if selector == "--dry-run":
        result = stop(root, "--pid", str(a[0]), "--dry-run")
        assert_status(result, 0)
        assert "No signals sent" in result.stdout
        assert all(map(alive, a))
    else:
        result = stop(root, selector, str(a[0]) if selector == "--pid" else FULL_A)
        assert_status(result, 0)
        assert result.stdout.rstrip().endswith("stopped gracefully.")
        assert not any(map(alive, a))
    assert all(map(alive, b))


def test_ambiguous_main_processes(processes):
    root, tree, _ = processes
    _, a = tree("test", load_tag=FULL_A)
    _, b = tree("inf")
    result = stop(root)
    assert_status(result, 3)
    for pids, tag in ((a, "test"), (b, "inf")):
        assert f"PID {pids[0]} | started" in result.stderr
        assert f"--save-tag={tag}" in result.stderr
    assert "Choose with --pid or --tag" in result.stderr
    assert f"--load-tag={FULL_A}" in result.stderr
    assert all(map(alive, (*a, *b)))


@pytest.mark.parametrize(
    ("kind", "error"),
    [
        ("stale", "does not exist"),
        ("worker", "is a worker"),
        ("shell", "not a Python Aetherscan main"),
    ],
)
def test_invalid_main_pid(processes, kind, error):
    root, tree, _ = processes
    shell, a = tree("test")
    _, b = tree("inf")
    pid = {"stale": 2147483647, "worker": a[1], "shell": shell.pid}[kind]
    result = stop(root, "--pid", str(pid))
    assert_status(result, 3)
    assert error in result.stderr
    assert all(map(alive, (*a, *b)))


def test_escalation(processes):
    root, tree, _ = processes
    _, a = tree("test", full_tag=FULL_A, ignore_term=True)
    _, b = tree("inf")
    result = stop(root, "--tag", FULL_A, "--timeout", "1")
    assert_status(result, 0)
    assert result.stdout.rstrip().endswith("killed after the grace period.")
    assert not any(map(alive, a))
    assert all(map(alive, b))


def test_tag_selects_orphan(processes):
    root, tree, orphan = processes
    pid = orphan(FULL_A)
    _, b = tree("inf", full_tag=FULL_B)
    result = stop(root, "--tag", FULL_A)
    assert_status(result, 0)
    assert result.stdout.rstrip().endswith("Orphaned producer stopped gracefully.")
    assert not alive(pid)
    assert not (root / FULL_A / "producer.pid").exists()
    assert (root / FULL_B / "producer.pid").exists()
    assert all(map(alive, b))


@pytest.mark.parametrize("stale", [False, True])
def test_tag_without_live_producer(processes, stale):
    root, tree, _ = processes
    _, a = tree("test", full_tag=FULL_A)
    _, b = tree("inf")
    tag = "unknown"
    pidfile = root / tag / "producer.pid"
    if stale:
        pidfile.parent.mkdir()
        pidfile.write_text("2147483647")
        assert_status(stop(root, "--tag", tag, "--dry-run"), 3)
        assert pidfile.exists()
    result = stop(root, "--tag", tag)
    assert_status(result, 3)
    assert "No live producer is recorded" in result.stderr
    assert "Use --pid" in result.stderr
    assert f"PID {a[0]} | started" in result.stderr
    assert f"PID {b[0]} | started" in result.stderr
    assert not pidfile.exists()
    assert all(map(alive, (*a, *b)))


def test_ambiguous_orphans(processes):
    # With no selector the script looks for a main process of this user first. A real run
    # on this machine would be that process, and the preview below would describe it.
    if subprocess.run(
        ["pgrep", "-u", str(os.geteuid()), "-f", "--", r"-m[[:space:]]+aetherscan\.main"],
        capture_output=True,
        check=False,
    ).stdout.strip():
        pytest.skip("an Aetherscan run of this user is live on this machine")
    root, _, orphan = processes
    a, b = orphan(FULL_A), orphan(FULL_B)
    # Preview so that a real run starting under the test user's UID is safe.
    result = stop(root, "--dry-run")
    assert_status(result, 3)
    assert f"{FULL_A} (PID {a})" in result.stderr
    assert f"{FULL_B} (PID {b})" in result.stderr
    assert alive(a) and alive(b)


def test_conflicting_selectors(processes):
    root, tree, _ = processes
    _, a = tree("test", full_tag=FULL_A)
    result = stop(root, "--pid", str(a[0]), "--tag", FULL_A)
    assert_status(result, 2)
    assert "choose one selector" in result.stderr
    assert all(map(alive, a))
