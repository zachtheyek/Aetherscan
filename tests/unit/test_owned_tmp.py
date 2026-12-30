from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import psutil
import pytest

from aetherscan import owned_tmp
from aetherscan.candidate_figures import write_candidate_snippet_sidecar

_HEX = "0123456789abcdef0123456789abcdef"
_REAL_TABLE_CHECK = owned_tmp.process_table_is_ours


@pytest.fixture(autouse=True)
def _the_process_table_is_ours(monkeypatch):
    """The tests of names and sweeps are about owners, so the process table they read is taken
    to be ours unless a test says otherwise. Run where /proc is not ours (the configuration
    #539 is about), only the tests of the check itself then fail, and they say why."""
    monkeypatch.setattr(owned_tmp, "process_table_is_ours", lambda: True)


@pytest.mark.parametrize(
    ("filename", "suffix", "prefix"),
    [
        ("cadence.candidates.npz", "", "cadence.candidates.npz"),
        ("cadence.npy", ".npy", "cadence"),
        ("vae_encoder_final.keras", ".keras", "vae_encoder_final"),
    ],
)
def test_name_round_trip(tmp_path, monkeypatch, filename, suffix, prefix):
    monkeypatch.setattr(owned_tmp.socket, "gethostname", lambda: "bl.pc_3")
    scope = owned_tmp.owner_scope()
    assert re.fullmatch(r"bl-pc-3(?:-ns[0-9]+)?(?:-b[0-9a-f]{8})?", scope)
    path = Path(owned_tmp.build_tmp_path(str(tmp_path / filename), suffix=suffix))
    start = owned_tmp._process_start(os.getpid())
    assert path.parent == tmp_path
    assert re.fullmatch(
        rf"{re.escape(prefix)}\.{scope}\.{os.getpid()}\.{start}\.[0-9a-f]{{32}}\.tmp{re.escape(suffix)}",
        path.name,
    )
    assert owned_tmp.parse_tmp_owner(str(path)) == (scope, os.getpid(), start)


def test_keras_temporary_name_and_sweep(tmp_path, monkeypatch):
    target = tmp_path / "vae_encoder_final.keras"
    target.write_bytes(b"published model")
    monkeypatch.setattr(owned_tmp, "_process_start", lambda pid: 100)
    with owned_tmp.owned_tmp_path(str(target), suffix=".keras") as tmp:
        path = Path(tmp)
        assert path.parent == target.parent
        assert path.name.startswith(f"{target.stem}.") and path.name.endswith(".tmp.keras")
        assert owned_tmp.parse_tmp_owner(tmp) == (owned_tmp.owner_scope(), os.getpid(), 100)
        path.write_bytes(b"partial model")
        owned_tmp.sweep_abandoned_tmps(str(tmp_path), stem=target.stem)
        assert path.exists()
        monkeypatch.setattr(owned_tmp, "_process_start", lambda pid: None)
        owned_tmp.sweep_abandoned_tmps(str(tmp_path), stem=target.stem)
        assert not path.exists()

    unowned = owned_tmp.build_tmp_path(str(target), suffix=".keras")
    assert owned_tmp.parse_tmp_owner(unowned) is None
    Path(unowned).touch()
    old = time.time() - 2 * 86400
    os.utime(unowned, (old, old))
    owned_tmp.sweep_abandoned_tmps(str(tmp_path), stem=target.stem)
    assert not Path(unowned).exists()
    assert target.read_bytes() == b"published model"


@pytest.mark.parametrize("failure", [None, PermissionError("hidden"), ValueError("unparsable")])
def test_unreadable_own_start_falls_back_to_a_name_without_owner(tmp_path, monkeypatch, failure):
    # A process that cannot read its own entry in the process table must still be able to
    # write: its temporary then carries no owner and is judged by age alone.
    def unreadable(pid):
        if failure is not None:
            raise failure

    monkeypatch.setattr(owned_tmp, "_process_start", unreadable)
    path = Path(owned_tmp.build_tmp_path(str(tmp_path / "cadence.npy"), suffix=".npy"))

    assert re.fullmatch(rf"cadence\.unowned\.{os.getpid()}\.[0-9a-f]{{32}}\.tmp\.npy", path.name)
    assert owned_tmp.parse_tmp_owner(str(path)) is None
    path.touch()
    owned_tmp.sweep_abandoned_tmps(str(tmp_path))
    assert path.exists()


@pytest.mark.parametrize("suffix", [".tmp.npy", ".tmp"])
def test_old_format_has_no_owner(suffix):
    assert owned_tmp.parse_tmp_owner(f"cadence.12345.{_HEX}{suffix}") is None


def test_scope_includes_namespace_and_boot_id(monkeypatch):
    monkeypatch.setattr(owned_tmp.socket, "gethostname", lambda: "bl.pc_3")

    def stat(path):
        assert path == "/proc/self/ns/pid"
        return SimpleNamespace(st_ino=4026531836)

    def boot_id(path, *, encoding):
        assert path == Path("/proc/sys/kernel/random/boot_id")
        return "abcd1234-1234-1234-1234-123456abcdef\n"

    with monkeypatch.context() as patch:
        patch.setattr(owned_tmp.os, "stat", stat)
        patch.setattr(Path, "read_text", boot_id)
        assert owned_tmp.owner_scope() == "bl-pc-3-ns4026531836-babcd1234"


def test_proc_stat_parses_parentheses_and_matches_ticks_exactly(tmp_path, monkeypatch):
    monkeypatch.setattr(owned_tmp, "_USE_PROC_STAT", True)

    def read_stat(path):
        assert path == Path(f"/proc/{os.getpid()}/stat")
        return b"42 (radio ) ( worker) R" + b" 0" * 18 + b" 12345 999"

    monkeypatch.setattr(Path, "read_bytes", read_stat)
    monkeypatch.setattr(
        owned_tmp.psutil, "Process", lambda *args: pytest.fail("used wall-clock start time")
    )
    live = Path(owned_tmp.build_tmp_path(str(tmp_path / "cadence.npy"), suffix=".npy"))
    scope, pid, start = owned_tmp.parse_tmp_owner(str(live))
    assert start == 12345
    stale = tmp_path / f"cadence.{scope}.{pid}.{start - 1}.{_HEX}.tmp.npy"
    stale.touch()
    live.touch()
    os.utime(live, (time.time() - 2 * 86400,) * 2)

    owned_tmp.sweep_abandoned_tmps(str(tmp_path))

    assert live.exists()
    assert not stale.exists()


@pytest.mark.skipif(not owned_tmp._USE_PROC_STAT, reason="requires real Linux procfs")
def test_linux_owner_survives_changed_psutil_boot_time(tmp_path, monkeypatch):
    real_create_time = psutil.Process.create_time
    pid = os.getpid()
    live = Path(owned_tmp.build_tmp_path(str(tmp_path / "cadence.npy"), suffix=".npy"))
    ticks = Path(f"/proc/{pid}/stat").read_bytes().rsplit(b")", 1)[1].split()[19]
    assert owned_tmp.parse_tmp_owner(str(live)) == (owned_tmp.owner_scope(), pid, int(ticks))
    live.touch()
    os.utime(live, (time.time() - 2 * 86400,) * 2)
    monkeypatch.setattr(psutil.Process, "create_time", lambda proc: real_create_time(proc) + 300)

    owned_tmp.sweep_abandoned_tmps(str(tmp_path))

    assert live.exists()


def test_remove_live_temps_unlinks_under_blocked_writer(tmp_path, caplog):
    target = tmp_path / "cadence.npy"
    ready = threading.Event()
    release = threading.Event()
    paths = []

    def write():
        with owned_tmp.owned_tmp_path(str(target), suffix=".npy") as path:
            paths.append(Path(path))
            with open(path, "wb") as file:
                file.write(b"stamps")
                file.flush()
                ready.set()
                assert release.wait(timeout=10)
                file.write(b"more stamps")
            os.replace(path, target)

    with ThreadPoolExecutor(max_workers=1) as executor:
        writer = executor.submit(write)
        try:
            assert ready.wait(timeout=10)
            assert paths[0].exists()
            with caplog.at_level(logging.INFO, logger=owned_tmp.__name__):
                assert owned_tmp.remove_live_tmps() == 1
                assert owned_tmp.remove_live_tmps() == 0
            assert not paths[0].exists()
        finally:
            release.set()
        with pytest.raises(FileNotFoundError):
            writer.result(timeout=10)

    assert not target.exists() and not paths[0].exists()
    assert not owned_tmp._live_tmps
    assert [(r.levelno, r.message) for r in caplog.records] == [
        (logging.INFO, "Removed 1 open cache temporaries (6 bytes)")
    ]
    # A later write can still register and publish.
    with owned_tmp.owned_tmp_path(str(target)) as path:
        Path(path).touch()
        os.replace(path, target)
    assert target.exists()


@pytest.mark.parametrize("fail", [False, True])
def test_registry_is_empty_after_write(tmp_path, fail):
    target = tmp_path / "cadence.npy"

    def write():
        with owned_tmp.owned_tmp_path(str(target), suffix=".npy") as path:
            assert path in owned_tmp._live_tmps
            Path(path).write_bytes(b"stamps")
            if fail:
                raise RuntimeError("write failed")
            os.replace(path, target)

    if fail:
        with pytest.raises(RuntimeError, match="write failed"):
            write()
    else:
        write()
    assert not owned_tmp._live_tmps
    assert target.exists() == (not fail)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires os.fork")
def test_forked_child_cannot_remove_parent_temps(tmp_path):
    script = """
import os
import sys
from pathlib import Path
from aetherscan.owned_tmp import owned_tmp_path, remove_live_tmps

class ChildUnwind(Exception):
    pass

try:
    with owned_tmp_path(sys.argv[1]) as tmp:
        Path(tmp).write_bytes(b"parent's stamps")
        pid = os.fork()
        if pid == 0:
            assert remove_live_tmps() == 0
            raise ChildUnwind
        assert os.waitpid(pid, 0) == (pid, 0)
        assert Path(tmp).read_bytes() == b"parent's stamps"
        assert remove_live_tmps() == 1
except ChildUnwind:
    os._exit(0 if Path(tmp).exists() else 1)
"""
    subprocess.run(
        [sys.executable, "-c", script, str(tmp_path / "cadence.npy")],
        cwd=Path(owned_tmp.__file__).resolve().parents[1],
        check=True,
        timeout=10,
    )


@pytest.fixture
def live_tmp(tmp_path):
    return Path(owned_tmp.build_tmp_path(str(tmp_path / "cadence.npy"), suffix=".npy"))


@pytest.mark.parametrize("old", [False, True])
def test_live_owner_is_kept(tmp_path, live_tmp, old, caplog):
    live_tmp.touch()
    if old:
        os.utime(live_tmp, (time.time() - 2 * 86400,) * 2)
    owned_tmp.sweep_abandoned_tmps(str(tmp_path))
    assert live_tmp.exists()
    assert not caplog.records


def test_exited_owner_is_removed_while_young(tmp_path, caplog):
    with subprocess.Popen(
        [sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE
    ) as child:
        start = owned_tmp._process_start(child.pid)
        path = tmp_path / f"cadence.{owned_tmp.owner_scope()}.{child.pid}.{start}.{_HEX}.tmp.npy"
        path.write_bytes(b"1234")
        child.communicate(timeout=5)

    owned_tmp.sweep_abandoned_tmps(str(tmp_path))

    assert not path.exists()
    assert [(r.levelno, r.message) for r in caplog.records] == [
        (
            logging.WARNING,
            f"Removed abandoned temporary {path} (4 bytes): its owner process is gone",
        )
    ]


def test_no_owner_is_written_under_a_process_table_that_is_not_ours(tmp_path, monkeypatch):
    """Under a /proc of another PID namespace the entry under our PID is a stranger's: its
    start time must not go into the name (#539). The name without an owner is used, as when
    the entry cannot be read at all."""
    target = str(tmp_path / "cadence.npy")
    looked_up = []

    def strangers_start(pid):  # what a foreign table answers under our PID
        looked_up.append(pid)
        return 4242

    monkeypatch.setattr(owned_tmp, "_process_start", strangers_start)
    monkeypatch.setattr(owned_tmp, "process_table_is_ours", lambda: True)
    scope, pid, start = owned_tmp.parse_tmp_owner(owned_tmp.build_tmp_path(target, suffix=".npy"))
    assert (pid, start) == (os.getpid(), 4242)

    looked_up.clear()
    monkeypatch.setattr(owned_tmp, "process_table_is_ours", lambda: False)
    name = owned_tmp.build_tmp_path(target, suffix=".npy")
    assert owned_tmp.parse_tmp_owner(name) is None
    assert owned_tmp._LEGACY_NAME.search(name)
    assert looked_up == []


@pytest.mark.parametrize(
    "target",
    ["cadence.npy", "cadence.node-ns1-b12345678.1.npy", "cadence.1.2.npy", "a.b.c.7.npy"],
)
def test_a_name_without_an_owner_is_never_read_as_one_with_an_owner(tmp_path, monkeypatch, target):
    """Whatever the target is called. Without the marker, the tail of a target such as
    "x.<a scope>.1" read as scope and PID, and the writer's PID as a start time: a sweep with
    a matching scope then judged a live writer's temporary by PID 1 and removed it."""
    monkeypatch.setattr(owned_tmp, "process_table_is_ours", lambda: False)
    for suffix in (".npy", ""):
        name = owned_tmp.build_tmp_path(str(tmp_path / target), suffix=suffix)
        assert owned_tmp.parse_tmp_owner(name) is None, name
        assert owned_tmp._LEGACY_NAME.search(Path(name).name), name


@pytest.mark.parametrize("old", [False, True])
def test_owners_are_judged_by_age_alone_under_a_process_table_that_is_not_ours(
    tmp_path, monkeypatch, caplog, old
):
    """A live writer's PID is a stranger's, or nobody's, in a /proc that numbers processes
    differently: "its owner process is gone" would remove a temporary that is being filled
    (#539). Its age decides there, as for every owner that cannot be judged."""
    path = tmp_path / f"cadence.{owned_tmp.owner_scope()}.{os.getpid()}.7.{_HEX}.tmp.npy"
    path.write_bytes(b"1234")  # the writer is this process, alive; the table shows another
    if old:
        os.utime(path, (time.time() - 2 * 86400,) * 2)
    monkeypatch.setattr(owned_tmp, "process_table_is_ours", lambda: False)
    looked_up = []

    def strangers_start(pid):
        looked_up.append(pid)
        return 4242  # not the 7 in the name: read as "the owner is gone" if it were used

    monkeypatch.setattr(owned_tmp, "_process_start", strangers_start)

    owned_tmp.sweep_abandoned_tmps(str(tmp_path))

    assert looked_up == []  # no PID is looked up there
    assert path.exists() is not old
    assert [r.message for r in caplog.records] == (
        [f"Removed abandoned temporary {path} (4 bytes): older than 24 hours"] if old else []
    )


def test_a_writer_that_could_not_name_itself_is_judged_by_age_where_the_table_is_ours(
    tmp_path, monkeypatch, caplog
):
    """The two views can differ within one scope: the writer saw a /proc that was not its
    own and wrote no owner; the sweeper sees its own. The fresh file of the live writer
    stays, because nothing in its name can be looked up."""
    monkeypatch.setattr(owned_tmp, "process_table_is_ours", lambda: False)
    path = Path(owned_tmp.build_tmp_path(str(tmp_path / "cadence.npy"), suffix=".npy"))
    path.write_bytes(b"1234")
    monkeypatch.setattr(owned_tmp, "process_table_is_ours", lambda: True)
    monkeypatch.setattr(owned_tmp, "_process_start", lambda pid: pytest.fail(f"looked up {pid}"))

    owned_tmp.sweep_abandoned_tmps(str(tmp_path))

    assert path.exists()
    assert not caplog.records


def test_reused_pid_is_removed_while_young(tmp_path, live_tmp):
    _, pid, start = owned_tmp.parse_tmp_owner(str(live_tmp))
    stale = live_tmp.with_name(live_tmp.name.replace(f".{pid}.{start}.", f".{pid}.{start - 300}."))
    stale.touch()

    owned_tmp.sweep_abandoned_tmps(str(tmp_path))

    assert not stale.exists()


def test_uninspectable_owner_is_kept(tmp_path, live_tmp, monkeypatch, caplog):
    live_tmp.touch()
    os.utime(live_tmp, (time.time() - 2 * 86400,) * 2)

    def deny_access(pid):
        raise psutil.AccessDenied(pid)

    monkeypatch.setattr(owned_tmp, "_process_start", deny_access)
    owned_tmp.sweep_abandoned_tmps(str(tmp_path))
    assert live_tmp.exists()
    assert not caplog.records


@pytest.mark.parametrize(
    "owner",
    [
        "remote-host.12345.123456",
        "local-host-ns1-babcd1234.12345.123456",
        "local-host-ns2-b1234abcd.12345.123456",
        "12345",
    ],
    ids=["another-host", "another-pid-namespace", "another-boot", "old-format"],
)
@pytest.mark.parametrize("old", [False, True])
def test_owners_that_cannot_be_judged_use_mtime(tmp_path, monkeypatch, caplog, owner, old):
    # PID 12345 does not have to exist here: none of these owners is looked up.
    monkeypatch.setattr(owned_tmp, "owner_scope", lambda: "local-host-ns2-babcd1234")
    monkeypatch.setattr(
        owned_tmp, "_process_start", lambda pid: pytest.fail("looked up a foreign owner")
    )
    path = tmp_path / f"cadence.{owner}.{_HEX}.tmp"
    path.touch()
    if old:
        os.utime(path, (time.time() - 2 * 86400,) * 2)

    owned_tmp.sweep_abandoned_tmps(str(tmp_path))

    assert path.exists() == (not old)
    assert [r.message for r in caplog.records] == (
        [f"Removed abandoned temporary {path} (0 bytes): older than 24 hours"] if old else []
    )


def test_another_users_file_is_not_judged_by_a_missing_process(tmp_path, monkeypatch, caplog):
    # Where other users' processes are hidden, "no such process" says nothing about them.
    with subprocess.Popen([sys.executable, "-c", "pass"]) as child:
        assert child.wait(timeout=10) == 0
    scope = owned_tmp.owner_scope()
    young = tmp_path / f"young.{scope}.{child.pid}.1.{_HEX}.tmp.npy"
    old = tmp_path / f"old.{scope}.{child.pid}.1.{_HEX}.tmp.npy"
    for path in (young, old):
        path.touch()
    os.utime(old, (time.time() - 2 * 86400,) * 2)
    monkeypatch.setattr(owned_tmp.os, "getuid", lambda: os.stat(young).st_uid + 1)

    owned_tmp.sweep_abandoned_tmps(str(tmp_path))

    assert young.exists() and not old.exists()
    assert [r.message for r in caplog.records] == [
        f"Removed abandoned temporary {old} (0 bytes): older than 24 hours"
    ]


def test_sweep_touches_only_names_this_code_writes(tmp_path, caplog):
    expired = (time.time() - 2 * 86400,) * 2
    foreign = [
        tmp_path / "notes.tmp",
        tmp_path / "cadence.tmp.npy",
        tmp_path / "download.12345.part.tmp",
        tmp_path / "cadence.12345.deadbeef.tmp.npy",
    ]
    ours = tmp_path / f"cadence.12345.{_HEX}.tmp.npy"
    for path in (*foreign, ours):
        path.touch()
        os.utime(path, expired)

    owned_tmp.sweep_abandoned_tmps(str(tmp_path))

    assert all(path.exists() for path in foreign)
    assert not ours.exists()
    assert len(caplog.records) == 1


def test_cadence_sweep_continues_after_remove_failure(tmp_path, monkeypatch, caplog):
    paths = [
        tmp_path / name
        for name in (
            f"cad.12345.{_HEX}.tmp.npy",
            f"cad.json.12345.{_HEX}.tmp",
            f"cad.candidates.npz.12345.{_HEX}.tmp",
            f"other.12345.{_HEX}.tmp",
        )
    ]
    for path in paths:
        path.touch()
        os.utime(path, (time.time() - 2 * 86400,) * 2)

    real_remove = os.remove

    def remove(path):
        if path == str(paths[0]):
            raise PermissionError(path)
        real_remove(path)

    monkeypatch.setattr(owned_tmp.os, "remove", remove)
    owned_tmp.sweep_abandoned_tmps(str(tmp_path), stem="cad", context="Cadence A/L: ")
    assert [path.exists() for path in paths] == [True, False, False, True]
    # The caller's context (the cadence, for the per-cadence sweep) leads each line.
    assert {r.message for r in caplog.records} == {
        f"Cadence A/L: Removed abandoned temporary {path} (0 bytes): older than 24 hours"
        for path in paths[1:3]
    }
    assert len(caplog.records) == 2


@pytest.mark.parametrize("stage", ["write", "replace"])
def test_candidate_sidecar_cleans_tmp_on_failure(tmp_path, monkeypatch, stage):
    cache = tmp_path / "stamps"
    cache.mkdir()
    npy_path = cache / "cadence.npy"
    np.save(npy_path, np.ones((1, 6, 2, 2), dtype=np.float32))

    def fail_write(file, **kwargs):
        file.write(b"partial")
        raise OSError("sidecar write failed")

    def fail_replace(source, target):
        assert os.path.getsize(source) > 0
        raise OSError("sidecar replace failed")

    if stage == "write":
        monkeypatch.setattr(np, "savez", fail_write)
    else:
        monkeypatch.setattr(os, "replace", fail_replace)

    with pytest.raises(OSError, match=f"sidecar {stage} failed"):
        write_candidate_snippet_sidecar(str(npy_path), [0])

    assert list(cache.iterdir()) == [npy_path]


def test_process_identity_names_one_process_until_it_exits():
    # The pair that round_data records for a producer: a PID with its start time, and the
    # scope in which the PID means anything.
    pid = os.getpid()
    scope, start = owned_tmp.process_identity(pid)
    assert scope == owned_tmp.owner_scope()
    assert start == owned_tmp._process_start(pid)
    assert owned_tmp.process_is_live(pid, start)
    # The same PID with another start time is another process (PID reuse): exactly, with no
    # allowance, on every platform. A process may be signalled on this answer.
    assert not owned_tmp.process_is_live(pid, start + 1)
    assert not owned_tmp.process_is_live(pid, start - 1)


def test_process_identity_of_a_dead_pid():
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    start = owned_tmp._process_start(child.pid)
    child.wait()
    assert owned_tmp.process_identity(child.pid) is None
    if start is not None:
        assert not owned_tmp.process_is_live(child.pid, start)


def _proc_status(monkeypatch, content):
    """Make /proc/self/status read as `content` (None: the file cannot be read)."""
    real = Path.read_bytes

    def _read_bytes(self):
        if str(self) == "/proc/self/status":
            if content is None:
                raise FileNotFoundError(str(self))
            return content
        return real(self)

    monkeypatch.setattr(owned_tmp.Path, "read_bytes", _read_bytes)


def test_identities_are_refused_when_proc_numbers_processes_differently(monkeypatch):
    """A /proc that belongs to another PID namespace shows other processes under our PIDs,
    while a signal goes by our own numbering. The kernel lists this process's PID in every
    namespace from that of the procfs down to our own (NStgid): one entry, ours, means the
    table is ours. No identity may be read otherwise, so that nothing is signalled on the
    strength of one."""
    pid = os.getpid()
    monkeypatch.setattr(owned_tmp, "process_table_is_ours", _REAL_TABLE_CHECK)
    monkeypatch.setattr(owned_tmp, "_USE_PROC_STAT", True)
    monkeypatch.setattr(owned_tmp, "_process_start", lambda _pid: 4242)

    def status(*numbers, name=b"python"):
        entries = b"\t".join(str(number).encode() for number in numbers)
        return b"Name:\t" + name + b"\nNStgid:\t" + entries + b"\nNSpid:\t" + entries + b"\n"

    _proc_status(monkeypatch, status(pid))
    assert owned_tmp.process_table_is_ours()
    assert owned_tmp.process_identity(pid) == (owned_tmp.owner_scope(), 4242)
    assert owned_tmp.process_is_live(pid, 4242)

    # A process name that is not ASCII does not make the table foreign.
    _proc_status(monkeypatch, status(pid, name="détecteur".encode()))
    assert owned_tmp.process_table_is_ours()

    # An outer procfs: our number there first, our own last.
    _proc_status(monkeypatch, status(pid + 1000, pid))
    assert not owned_tmp.process_table_is_ours()
    with pytest.raises(OSError, match="another PID namespace"):
        owned_tmp.process_identity(pid)
    with pytest.raises(OSError, match="another PID namespace"):
        owned_tmp.process_is_live(pid, 4242)

    # The same number in both namespaces: equal numbers are not the same namespace.
    _proc_status(monkeypatch, status(pid, pid))
    assert not owned_tmp.process_table_is_ours()

    # The file cannot be read at all.
    _proc_status(monkeypatch, None)
    assert not owned_tmp.process_table_is_ours()

    # A kernel without the line (before 4.1): it cannot be established, so the answer is no,
    # also when /proc/self happens to carry our number.
    _proc_status(monkeypatch, b"Name:\tpython\n")
    monkeypatch.setattr(owned_tmp.os, "readlink", lambda path: str(pid))
    assert not owned_tmp.process_table_is_ours()

    # Without procfs (psutil asks the kernel directly) there is nothing to compare.
    monkeypatch.setattr(owned_tmp, "_USE_PROC_STAT", False)
    assert owned_tmp.process_identity(pid) == (owned_tmp.owner_scope(), 4242)


@pytest.mark.skipif(not Path("/proc/self/status").is_file(), reason="needs procfs")
def test_the_real_process_table_is_ours(monkeypatch):
    """On the real /proc of the test machine (and of the release container). If this fails,
    the machine shows a /proc that is not its own, and that is the finding."""
    monkeypatch.setattr(owned_tmp, "process_table_is_ours", _REAL_TABLE_CHECK)
    assert owned_tmp.process_table_is_ours()
    assert owned_tmp.process_identity(os.getpid()) is not None
