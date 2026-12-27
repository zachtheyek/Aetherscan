from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import pytest

from aetherscan import owned_tmp
from aetherscan.candidate_figures import write_candidate_snippet_sidecar

_HEX = "0123456789abcdef0123456789abcdef"


@pytest.mark.parametrize("npy_suffix", [True, False])
def test_name_round_trip(tmp_path, monkeypatch, npy_suffix):
    monkeypatch.setattr(owned_tmp.socket, "gethostname", lambda: "bl.pc_3")
    scope = owned_tmp._owner_scope()
    # Linux adds the PID namespace: two containers can share a host name, not a PID space.
    namespace = r"-ns[0-9]+" if os.path.exists("/proc/self/ns/pid") else ""
    assert re.fullmatch(rf"bl-pc-3{namespace}", scope)
    target = tmp_path / ("cadence.npy" if npy_suffix else "cadence.candidates.npz")
    path = Path(owned_tmp.build_tmp_path(str(target), npy_suffix=npy_suffix))
    start = int(psutil.Process().create_time() * 100)
    prefix = target.stem if npy_suffix else target.name
    suffix = ".tmp.npy" if npy_suffix else ".tmp"
    assert path.parent == tmp_path
    assert re.fullmatch(
        rf"{re.escape(prefix)}\.{scope}\.{os.getpid()}\.{start}\.[0-9a-f]{{32}}{re.escape(suffix)}",
        path.name,
    )
    assert owned_tmp.parse_tmp_owner(str(path)) == (scope, os.getpid(), start)


@pytest.mark.parametrize("suffix", [".tmp.npy", ".tmp"])
def test_old_format_has_no_owner(suffix):
    assert owned_tmp.parse_tmp_owner(f"cadence.12345.{_HEX}{suffix}") is None


@pytest.fixture
def live_tmp(tmp_path):
    return Path(owned_tmp.build_tmp_path(str(tmp_path / "cadence.npy"), npy_suffix=True))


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
        start = int(psutil.Process(child.pid).create_time() * 100)
        path = tmp_path / f"cadence.{owned_tmp._owner_scope()}.{child.pid}.{start}.{_HEX}.tmp.npy"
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

    monkeypatch.setattr(owned_tmp.psutil, "Process", deny_access)
    owned_tmp.sweep_abandoned_tmps(str(tmp_path))
    assert live_tmp.exists()
    assert not caplog.records


@pytest.mark.parametrize(
    "owner",
    ["remote-host.12345.123456", "local-host-ns1.12345.123456", "12345"],
    ids=["another-host", "another-pid-namespace", "old-format"],
)
@pytest.mark.parametrize("old", [False, True])
def test_owners_that_cannot_be_judged_use_mtime(tmp_path, monkeypatch, caplog, owner, old):
    # PID 12345 does not have to exist here: none of these owners is looked up.
    monkeypatch.setattr(owned_tmp, "_owner_scope", lambda: "local-host-ns2")
    monkeypatch.setattr(
        owned_tmp.psutil, "Process", lambda pid: pytest.fail("looked up a foreign owner")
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
    scope = owned_tmp._owner_scope()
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
    owned_tmp.sweep_abandoned_tmps(str(tmp_path), stem="cad")
    assert [path.exists() for path in paths] == [True, False, False, True]
    assert {r.message for r in caplog.records} == {
        f"Removed abandoned temporary {path} (0 bytes): older than 24 hours" for path in paths[1:3]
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
