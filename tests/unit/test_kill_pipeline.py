"""Exercise run selection and signals against small, real process trees."""

from __future__ import annotations

import contextlib
import os
import select
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "utils" / "kill_pipeline.sh"
BASH = shutil.which("bash")
if BASH is None:
    pytest.skip("kill_pipeline.sh requires Bash 4 or newer", allow_module_level=True)
if subprocess.run([BASH, "-c", "((BASH_VERSINFO[0] >= 4))"], check=False).returncode:
    pytest.skip(
        "kill_pipeline.sh uses associative arrays and requires Bash 4 or newer",
        allow_module_level=True,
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
import subprocess
import sys
import time
from pathlib import Path

if "--producer-dir" in sys.argv:
    producer = subprocess.Popen([
        sys.executable, "-c", "import signal; spawn_main = signal.pause; spawn_main()",
        "--multiprocessing-fork",
    ])
    children = [producer.pid]
else:
    children = []
    for _ in range(int(sys.argv[sys.argv.index("--children") + 1])):
        child = os.fork()
        if child == 0:
            while True:
                signal.pause()
        children.append(child)

pidfile = None
if "--producer-dir" in sys.argv:
    pidfile = Path(sys.argv[sys.argv.index("--producer-dir") + 1]) / "producer.pid"
    pidfile.parent.mkdir(parents=True, exist_ok=True)
    pidfile.write_text(str(children[0]))

def stop(signum, frame):
    for child in children:
        os.kill(child, signal.SIGTERM)
    for child in children:
        os.waitpid(child, 0)
    if "--late-child" in sys.argv:
        late = os.fork()
        if late == 0:
            while True:
                signal.pause()
        Path(sys.argv[sys.argv.index("--late-child") + 1]).write_text(str(late))
        time.sleep(2.25)
    if pidfile:
        pidfile.unlink()
    sys.exit(143)

signal.signal(signal.SIGTERM, signal.SIG_IGN if "--ignore-term" in sys.argv else stop)
print(os.getpid(), *children, flush=True)
while True:
    signal.pause()
"""

FIXTURE_PRODUCER = [
    "-c",
    "import os, signal; spawn_main = signal.pause; print(os.getpid(), flush=True); spawn_main()",
    "--multiprocessing-fork",
]

PS_WRAPPER = """\
#!/bin/sh
if [ -n "$FIXTURE_PS_LOG" ]; then
    printf '%s\\n' "$*" >> "$FIXTURE_PS_LOG"
fi
case "$FIXTURE_PS_MODE:$*" in
    warning:*)
        echo 'ERROR: ld.so: object fixture.so from LD_PRELOAD cannot be preloaded: ignored.' >&2
        ;;
    garbage-parent:*"comm="*|garbage-snapshot:"-e "*)
        if [ ! -e "$FIXTURE_PS_ONCE" ]; then
            : > "$FIXTURE_PS_ONCE"
            echo 'garbage from ps'
            exit 0
        fi
        ;;
esac
exec "$FIXTURE_PS" "$@"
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

    # Limit real pgrep to the fixtures' process groups, even for automatic selection
    # if another run starts under this UID while the tests are executing. (Process groups,
    # not sessions: both the procps and the BSD pgrep can filter on those.)
    pgrep = shutil.which("pgrep")
    fixture_bin = tmp_path / "bin"
    fixture_bin.mkdir()
    scoped_pgrep = fixture_bin / "pgrep"
    scoped_pgrep.write_text('#!/bin/sh\nexec "$FIXTURE_PGREP" -g "$FIXTURE_GROUPS" "$@"\n')
    scoped_pgrep.chmod(0o755)
    ps_wrapper = fixture_bin / "ps"
    ps_wrapper.write_text(PS_WRAPPER)
    ps_wrapper.chmod(0o755)
    # The pgrep wrapper is what keeps these tests away from every other process of this
    # user. Bash passes over a file that it may not execute (a temporary directory mounted
    # noexec, as on the cluster's /tmp) and silently runs the real tool, which sees them
    # all: an automatic selection then picks, and signals, a real run. So the tests run only
    # where the script is certain to get the wrappers.
    # A shell function of the same name would win over PATH (exported functions arrive as
    # BASH_FUNC_* variables, BASH_ENV and ENV name start-up files), so none reaches the script.
    script_env = {
        name: value
        for name, value in os.environ.items()
        if name not in ("BASH_ENV", "ENV") and not name.startswith("BASH_FUNC_")
    }
    script_env["PATH"] = f"{fixture_bin}{os.pathsep}{os.environ['PATH']}"
    resolved = subprocess.run(
        [BASH, "-c", "type -t pgrep; type -P pgrep; type -t ps; type -P ps"],
        env=script_env,
        capture_output=True,
        text=True,
        check=False,
    ).stdout.split()
    if resolved != ["file", str(scoped_pgrep), "file", str(ps_wrapper)]:
        pytest.skip(
            "the process-scoping wrappers cannot be executed from this temporary directory "
            "(mounted noexec?); pass --basetemp on a filesystem that allows execution"
        )

    def start(command, *, python_parent=False, reparented=False):
        env = {**os.environ, "PYTHONPATH": str(tmp_path)}
        command = [sys.executable, *command]
        if python_parent:
            # python_parent may name the interpreter to launch the driver with.
            launcher = [
                sys.executable if python_parent is True else str(python_parent),
                "-c",
                "import subprocess, sys; sys.exit(subprocess.call(sys.argv[1:]))",
                *command,
            ]
        elif reparented:
            # The shell exits at once: init or a subreaper takes the command over.
            launcher = [BASH, "-c", '"$@" &', "fixture", *command]
        else:
            launcher = [BASH, "-c", '"$@" & wait "$!"', "fixture", *command]
        proc = subprocess.Popen(
            launcher,
            cwd=tmp_path,
            env=env,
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

    def tree(
        save_tag,
        *,
        full_tag=None,
        load_tag=None,
        ignore_term=False,
        python_parent=False,
        late_child=None,
        children=1,
    ):
        command = [
            "-m",
            "aetherscan.main",
            "inference",
            "--save-tag",
            save_tag,
            "--children",
            str(children),
        ]
        if load_tag:
            command.extend(["--load-tag", load_tag])
        if full_tag:
            command.extend(["--producer-dir", str(root / full_tag)])
        if ignore_term:
            command.append("--ignore-term")
        if late_child:
            command.extend(["--late-child", str(late_child)])
        return start(command, python_parent=python_parent)

    def orphan(full_tag, *, reparented=False):
        launcher, (pid,) = start(FIXTURE_PRODUCER, reparented=reparented)
        if reparented:
            # Once the launcher has been reaped, the kernel has handed its child over.
            launcher.wait(timeout=10)
            assert _parent(pid) not in (launcher.pid, os.getpid())
        pidfile = root / full_tag / "producer.pid"
        pidfile.parent.mkdir(parents=True)
        pidfile.write_text(str(pid))
        return pid

    def run(*args, ps_mode="", ps_log=None):
        once = tmp_path / "ps-once"
        command = [BASH, str(SCRIPT), "--round-data-root", str(root), "--timeout", "3", *args]
        env = {
            **script_env,
            "FIXTURE_PGREP": pgrep,
            "FIXTURE_PS": shutil.which("ps"),
            "FIXTURE_PS_MODE": ps_mode,
            "FIXTURE_PS_ONCE": str(once),
            "FIXTURE_GROUPS": ",".join(str(proc.pid) for proc, _ in started) or "0",
        }

        def invoke(*extra, log=""):
            return subprocess.run(
                [*command, *extra],
                env={**env, "FIXTURE_PS_LOG": log},
                start_new_session=True,
                capture_output=True,
                text=True,
                timeout=12,
                check=False,
            )

        if not {"--pid", "--tag", "--dry-run"} & set(args):
            # A second scope that does not depend on the wrappers: before an automatic
            # selection may signal anything, a dry run must name a process of this fixture.
            ours = {pid for proc, pids in started for pid in (proc.pid, *pids)}
            for line in invoke("--dry-run").stdout.splitlines():
                label, _, rest = line.partition(": ")
                if (
                    label in ("Main process", "Orphaned producer")
                    and int(rest.split()[0]) not in ours
                ):
                    pytest.fail(
                        f"automatic selection chose PID {rest.split()[0]}, which this test did "
                        "not start; nothing was signalled"
                    )
        once.unlink(missing_ok=True)
        return invoke(log=str(ps_log) if ps_log else "")

    try:
        yield root, tree, orphan, run, start
    finally:
        for proc, pids in started:
            # The group id is the launcher's PID. It is the fixture's for as long as the
            # launcher, or a recorded process still in that group, exists; once they are all
            # gone the number can belong to anybody.
            if proc.poll() is None or any(_in_group(pid, proc.pid) for pid in pids):
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(proc.pid, signal.SIGKILL)
            for pid in pids:
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    if os.getsid(pid) == proc.pid:
                        os.kill(pid, signal.SIGKILL)
            proc.wait(timeout=10)
            proc.stdout.close()


def _in_group(pid, group):
    try:
        return os.getpgid(pid) == group
    except ProcessLookupError:
        return False


def _exited_pid():
    """A PID that was valid a moment ago and belongs to nobody now."""
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait(timeout=10)
    return child.pid


def _parent(pid):
    result = subprocess.run(
        ["ps", "-o", "ppid=", "-p", str(pid)], capture_output=True, text=True, check=False
    )
    return int(result.stdout.strip() or 0)


def alive(pid):
    result = subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True, check=False
    )
    state = result.stdout.strip()
    return result.returncode == 0 and bool(state) and not state.startswith("Z")


def assert_status(result, expected):
    assert result.returncode == expected, result.stdout + result.stderr


def test_fixture_refuses_to_signal_a_process_it_did_not_start(processes, tmp_path):
    # The guard behind every automatic selection in this module. The stand-in is started
    # outside the fixture's records and the wrapper is pointed at its process group alone,
    # so the script can select nothing else even if the guard were broken.
    _, _, _, run, _ = processes
    foreign = subprocess.Popen(
        [sys.executable, "-m", "aetherscan.main", "inference", "--save-tag", "foreign"]
        + ["--children", "0"],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(tmp_path)},
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        assert select.select([foreign.stdout], [], [], 10)[0], "stand-in never became ready"
        assert int(foreign.stdout.readline()) == foreign.pid
        (tmp_path / "bin" / "pgrep").write_text(
            f'#!/bin/sh\nexec "$FIXTURE_PGREP" -g {foreign.pid} "$@"\n'
        )
        preview = run("--dry-run")
        assert_status(preview, 0)
        assert f"Main process: {foreign.pid}" in preview.stdout
        with pytest.raises(pytest.fail.Exception, match="did not start; nothing was signalled"):
            run()
        assert alive(foreign.pid)
    finally:
        foreign.kill()
        foreign.wait(timeout=10)
        foreign.stdout.close()


@pytest.mark.parametrize("selector", ["--pid", "--tag", "--dry-run"])
def test_select_one_live_run(processes, selector):
    _, tree, _, run, _ = processes
    _, a = tree("test", full_tag=FULL_A)
    _, b = tree("inf")
    if selector == "--dry-run":
        result = run("--pid", str(a[0]), "--dry-run")
        assert_status(result, 0)
        assert "No signals sent" in result.stdout
        assert all(map(alive, a))
    else:
        result = run(selector, str(a[0]) if selector == "--pid" else FULL_A)
        assert_status(result, 0)
        assert result.stdout.rstrip().endswith("stopped gracefully.")
        assert not any(map(alive, a))
    assert all(map(alive, b))


def test_ambiguous_main_processes(processes):
    _, tree, _, run, _ = processes
    _, a = tree("test", load_tag=FULL_A)
    _, b = tree("inf")
    result = run()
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
    _, tree, _, run, _ = processes
    shell, a = tree("test")
    _, b = tree("inf")
    pid = {"stale": _exited_pid(), "worker": a[1], "shell": shell.pid}[kind]
    result = run("--pid", str(pid))
    assert_status(result, 3)
    assert error in result.stderr
    assert all(map(alive, (*a, *b)))


def test_escalation(processes):
    _, tree, _, run, _ = processes
    _, a = tree("test", full_tag=FULL_A, ignore_term=True)
    _, b = tree("inf")
    result = run("--tag", FULL_A, "--timeout", "1")
    assert_status(result, 0)
    assert result.stdout.rstrip().endswith("killed after the grace period.")
    assert not any(map(alive, a))
    assert all(map(alive, b))


def test_pidfile_written_by_a_slower_clock_is_still_believed(processes):
    # The pidfile's time is the file server's, the start time the node's: half a minute of
    # skew must not turn a live producer into a stale pidfile.
    root, tree, _, run, _ = processes
    _, (main, producer) = tree("test", full_tag=FULL_A)
    pidfile = root / FULL_A / "producer.pid"
    behind = pidfile.stat().st_mtime - 30
    os.utime(pidfile, (behind, behind))
    result = run("--tag", FULL_A, "--dry-run")
    assert_status(result, 0)
    assert f"Main process: {main}" in result.stdout
    assert alive(main) and alive(producer)


def test_tag_selects_orphan(processes):
    root, tree, orphan, run, _ = processes
    pid = orphan(FULL_A)
    _, b = tree("inf", full_tag=FULL_B)
    result = run("--tag", FULL_A)
    assert_status(result, 0)
    assert result.stdout.rstrip().endswith("Orphaned producer stopped gracefully.")
    assert not alive(pid)
    assert not (root / FULL_A / "producer.pid").exists()
    assert (root / FULL_B / "producer.pid").exists()
    assert all(map(alive, b))


@pytest.mark.parametrize("selector", ["--tag", None])
def test_producer_handed_to_init_is_an_orphan(processes, selector):
    # The real shape of an orphan: its parent is gone, so init (PID 1) or a subreaper owns
    # it. The script decides by looking at that process, whatever its PID.
    root, _, orphan, run, _ = processes
    pid = orphan(FULL_A, reparented=True)
    result = run(*(("--tag", FULL_A) if selector else ()))
    assert_status(result, 0)
    assert f"Orphaned producer: {pid}" in result.stdout
    assert result.stdout.rstrip().endswith("Orphaned producer stopped gracefully.")
    assert not alive(pid)
    assert not (root / FULL_A / "producer.pid").exists()


@pytest.mark.parametrize("stale", [False, True])
def test_tag_without_live_producer(processes, stale):
    root, tree, _, run, _ = processes
    _, a = tree("test", full_tag=FULL_A)
    _, b = tree("inf")
    tag = "unknown"
    pidfile = root / tag / "producer.pid"
    if stale:
        pidfile.parent.mkdir()
        pidfile.write_text(str(_exited_pid()))
        assert_status(run("--tag", tag, "--dry-run"), 3)
        assert pidfile.exists()
    result = run("--tag", tag)
    assert_status(result, 3)
    assert "No live producer is recorded" in result.stderr
    assert "Use --pid" in result.stderr
    assert "Live Aetherscan main processes for UID" in result.stderr
    assert f"PID {a[0]} | started" in result.stderr
    assert f"PID {b[0]} | started" in result.stderr
    assert pidfile.exists() == stale
    if stale:
        assert "left in place" in result.stderr
    assert all(map(alive, (*a, *b)))


def test_ambiguous_orphans(processes):
    _, _, orphan, run, _ = processes
    a, b = orphan(FULL_A), orphan(FULL_B)
    result = run("--dry-run")
    assert_status(result, 3)
    assert f"{FULL_A} (PID {a})" in result.stderr
    assert f"{FULL_B} (PID {b})" in result.stderr
    assert alive(a) and alive(b)


def test_conflicting_selectors(processes):
    _, tree, _, run, _ = processes
    _, a = tree("test", full_tag=FULL_A)
    result = run("--pid", str(a[0]), "--tag", FULL_A)
    assert_status(result, 2)
    assert "choose one selector" in result.stderr
    assert all(map(alive, a))


@pytest.mark.parametrize("selector", ["--tag", "--pid", None])
def test_main_started_by_python_driver(processes, selector):
    _, tree, _, run, _ = processes
    _, (main, child) = tree("test", full_tag=FULL_A, python_parent=True)
    args = {
        "--tag": ("--tag", FULL_A),
        "--pid": ("--pid", str(main)),
        None: (),
    }[selector]
    result = run(*args)
    assert_status(result, 0)
    assert f"Main process: {main}" in result.stdout
    assert "Orphaned producer" not in result.stdout
    assert not alive(main) and not alive(child)


@pytest.mark.parametrize("selector", ["--tag", None])
def test_newer_process_in_stale_pidfile(processes, selector):
    root, _, orphan, run, _ = processes
    pid = orphan(FULL_A)
    pidfile = root / FULL_A / "producer.pid"
    older = int(pidfile.stat().st_mtime) - 600
    os.utime(pidfile, (older, older))
    result = run("--tag", FULL_A) if selector else run()
    assert_status(result, 3 if selector else 0)
    assert "left in place" in result.stderr
    assert pidfile.read_text() == str(pid)
    assert alive(pid)
    if selector is None:
        assert result.stdout.strip() == "Nothing to stop."


@pytest.mark.parametrize("entry", ["garbage", "0", "-12", "9" * 32, "sleep", "python"])
def test_invalid_producer_pidfiles_are_left_in_place(processes, entry):
    root, _, _, run, start = processes
    pid = None
    if entry == "sleep":
        _, (pid,) = start(
            [
                "-c",
                "import subprocess; p = subprocess.Popen(['sleep', '30']); print(p.pid, flush=True); p.wait()",
            ]
        )
    elif entry == "python":
        _, (pid,) = start(
            ["-c", "import os, signal; print(os.getpid(), flush=True); signal.pause()"]
        )
    pidfile = root / FULL_A / "producer.pid"
    pidfile.parent.mkdir(parents=True)
    value = str(pid) if pid else entry
    pidfile.write_text(value)

    result = run("--tag", FULL_A)
    assert_status(result, 3)
    assert "left in place" in result.stderr
    assert "No live Aetherscan main process for UID" in result.stderr
    assert "Live Aetherscan main processes" not in result.stderr
    assert pidfile.read_text() == value
    if pid:
        assert alive(pid)


def test_automatic_sole_main(processes):
    _, tree, _, run, _ = processes
    _, pids = tree("inf")
    result = run()
    assert_status(result, 0)
    assert result.stdout.rstrip().endswith("stopped gracefully.")
    assert not any(map(alive, pids))


def test_automatic_sole_orphan_removes_only_its_pidfile(processes):
    root, _, orphan, run, _ = processes
    pid = orphan(FULL_A)
    stale = root / FULL_B / "producer.pid"
    stale.parent.mkdir(parents=True)
    stale.write_text("garbage")
    result = run()
    assert_status(result, 0)
    assert result.stdout.rstrip().endswith("Orphaned producer stopped gracefully.")
    assert not alive(pid)
    assert not (root / FULL_A / "producer.pid").exists()
    assert stale.read_text() == "garbage"


def test_automatic_no_targets(processes):
    _, _, _, run, _ = processes
    result = run()
    assert_status(result, 0)
    assert result.stdout.strip() == "Nothing to stop."


def test_force(processes):
    _, tree, _, run, _ = processes
    _, pids = tree("inf", ignore_term=True)
    result = run("--pid", str(pids[0]), "--force")
    assert_status(result, 0)
    assert result.stdout.rstrip().endswith("killed by SIGKILL.")
    assert "Sending SIGTERM" not in result.stdout
    assert "Grace period" not in result.stdout
    assert not any(map(alive, pids))


def test_timeout_overflow_is_a_usage_error(processes):
    _, _, _, run, _ = processes
    result = run("--timeout", "9223372036854775808", "--dry-run")
    assert_status(result, 2)
    assert "86400" in result.stderr


def test_child_started_during_shutdown_is_tracked(processes):
    root, tree, _, run, _ = processes
    late_child = root.parent / "late.pid"
    launcher, (main, _) = tree("inf", late_child=late_child)
    try:
        result = run("--pid", str(main), "--timeout", "4")
        assert_status(result, 0)
        assert result.stdout.rstrip().endswith("killed after the grace period.")
        assert not alive(int(late_child.read_text()))
    finally:
        # The late child is in no record the teardown has. If the script lost track of it
        # (the regression this test is for), end it here, and only while it is still in
        # the fixture's session.
        with contextlib.suppress(ProcessLookupError, ValueError, OSError):
            late = int(late_child.read_text())
            if os.getsid(late) == launcher.pid:
                os.kill(late, signal.SIGKILL)


@pytest.mark.parametrize("selector", ["--tag", "--pid", None])
def test_ps_stderr_warning_does_not_affect_selection(processes, selector):
    _, tree, _, run, _ = processes
    _, (main, producer) = tree("test", full_tag=FULL_A)
    args = {"--tag": ("--tag", FULL_A), "--pid": ("--pid", str(main)), None: ()}[selector]
    result = run(*args, ps_mode="warning")
    assert_status(result, 0)
    assert f"Main process: {main}" in result.stdout
    assert "Orphaned producer" not in result.stdout
    assert not alive(main) and not alive(producer)


@pytest.mark.parametrize("mode", ["garbage-parent", "garbage-snapshot"])
def test_malformed_ps_record_fails_closed(processes, mode):
    root, tree, _, run, _ = processes
    _, (main, producer) = tree("test", full_tag=FULL_A)
    result = run("--tag", FULL_A, ps_mode=mode)
    assert_status(result, 3)
    assert "malformed ps record" in result.stderr
    assert (root / FULL_A / "producer.pid").exists()
    assert alive(main) and alive(producer)


def test_driver_arguments_are_not_the_interpreter_invocation(processes):
    _, tree, _, run, _ = processes
    driver, (main, child) = tree("test", python_parent=True)
    result = run("--dry-run")
    assert_status(result, 0)
    assert f"Main process: {main}" in result.stdout
    assert f"Main process: {driver.pid}" not in result.stdout
    assert_status(run("--pid", str(driver.pid), "--dry-run"), 3)
    assert_status(run("--pid", str(main), "--dry-run"), 0)
    assert all(map(alive, (driver.pid, main, child)))


@pytest.mark.parametrize(
    ("touched", "interpreter"), [(False, "python"), (True, "python"), (False, "Python")]
)
def test_producer_with_unrelated_python_parent_is_left_alone(
    processes, tmp_path, touched, interpreter
):
    root, _, _, run, start = processes
    python_parent = True
    if interpreter != "python":
        # The macOS framework interpreter is called "Python": a parent that is missed by
        # name would make a live run's producer an orphan.
        python_parent = tmp_path / "interpreters" / interpreter
        python_parent.parent.mkdir()
        python_parent.symlink_to(sys.executable)
    driver, (producer,) = start(FIXTURE_PRODUCER, python_parent=python_parent)
    pidfile = root / FULL_A / "producer.pid"
    pidfile.parent.mkdir(parents=True)
    pidfile.write_text(str(producer))
    if touched:
        now = time.time() + 5
        os.utime(pidfile, (now, now))

    selected = run("--tag", FULL_A)
    assert_status(selected, 3)
    automatic = run()
    assert_status(automatic, 0)
    assert automatic.stdout.strip() == "Nothing to stop."
    for result in (selected, automatic):
        assert f"Python parent (PID {driver.pid})" in result.stderr
        assert "not this run's main" in result.stderr
    assert pidfile.read_text() == str(producer)
    assert alive(driver.pid) and alive(producer)


def test_grace_period_uses_one_process_listing_per_iteration(processes):
    root, tree, _, run, _ = processes
    counts = []
    for children in (1, 5):
        _, pids = tree("test", ignore_term=True, children=children)
        log = root.parent / f"ps-{children}.log"
        started = time.monotonic()
        result = run("--pid", str(pids[0]), "--timeout", "2", ps_log=log)
        elapsed = time.monotonic() - started
        assert_status(result, 0)
        assert result.stdout.rstrip().endswith("killed after the grace period.")
        assert 2 <= elapsed < 8
        calls = log.read_text().splitlines()
        # One listing before the signal, one per second of the wait (two to three seconds
        # for --timeout 2, checked at both ends) and one after SIGKILL.
        assert 1 <= sum(call.startswith("-e ") for call in calls) <= 6
        assert len(calls) <= 11
        counts.append(len(calls))
        assert not any(map(alive, pids))
    assert counts[1] <= counts[0] + 1
