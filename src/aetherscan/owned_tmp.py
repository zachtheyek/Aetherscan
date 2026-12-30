"""
Temporaries in the shared caches: named after their writer, removed by it, reclaimed once it
is gone (#472).

The stamp cache and the PFB response cache are shared by every run that uses the same data
path, so each write goes to a temporary of its own and is published with os.replace. The
temporary's name says who is writing it, which lets a later run tell a file that a live run
is still filling from one that a dead run left behind:

    <target>.<scope>.<pid>.<start>.<hex>.tmp      (.tmp.npy for arrays, .tmp.keras for VAE models)

`scope` includes the host name, PID namespace and boot ID where available. The writer's
start time lets a sweep tell whether a PID has been reused. A writer that cannot name
itself writes `<target>.unowned.<pid>.<hex>.tmp`: the word in front of the PID is not a
number, so whatever the target is called, that name can never be read as one with an owner.

A writer removes its own temporary when the write raises. Run cleanup removes registered
temporaries after the pools stop. A sweep reclaims what a hard kill left behind: immediately
when the owner is known to be gone and the file belongs to this user, and after 24 hours when
the owner cannot be judged from here (another host or PID namespace, another user's file, a
name from before this scheme, or a /proc that does not number processes as this process
does, #539). A local owner whose process exists but cannot be inspected counts as alive: its
file is kept whatever its age, and a later sweep reclaims it once that process is gone. The
sweep matches only the file name formats written by this cache code.
"""

from __future__ import annotations

import glob
import logging
import os
import re
import socket
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Literal

import psutil

logger = logging.getLogger(__name__)

# Fallback for temporaries whose owner cannot be judged from this process.
_STALE_TMP_MAX_AGE_S = 24 * 3600
_TMP_ENDING = r"\.tmp(?:\.(?:npy|keras))?\Z"
_OWNER_TOKEN = re.compile(r"\.([A-Za-z0-9-]+)\.([1-9][0-9]*)\.([0-9]+)\.[0-9a-f]{32}" + _TMP_ENDING)
# The format before the owner token, <target>.<pid>.<hex>.tmp, and the one a writer that
# cannot name itself uses now, <target>.unowned.<pid>.<hex>.tmp (see build_tmp_path).
_LEGACY_NAME = re.compile(r"\.[1-9][0-9]*\.[0-9a-f]{32}" + _TMP_ENDING)
_UNOWNED = "unowned"
_USE_PROC_STAT = Path("/proc/self/stat").is_file()
_live_tmps: set[str] = set()
_live_tmps_lock = threading.Lock()


def _reset() -> None:
    with _live_tmps_lock:
        _live_tmps.clear()


def _reset_after_fork() -> None:
    global _live_tmps_lock
    _live_tmps_lock = threading.Lock()
    _reset()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_after_fork)


def owner_scope() -> str:
    """Identify the host, PID namespace and boot where a PID can be checked."""
    scope = re.sub(r"[^A-Za-z0-9-]", "-", socket.gethostname())
    # Two containers on one host can share the host name and still number their processes
    # separately. No such file outside Linux: the host name alone, then.
    with suppress(OSError):
        scope += f"-ns{os.stat('/proc/self/ns/pid').st_ino}"
    with suppress(OSError):
        boot = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii")[:8]
        if re.fullmatch(r"[0-9a-f]{8}", boot):
            scope += f"-b{boot}"
    return scope


def _process_start(pid: int) -> int | None:
    """Read start ticks from procfs or centiseconds from psutil; return None for a dead PID."""
    try:
        if _USE_PROC_STAT:
            stat = Path(f"/proc/{pid}/stat").read_bytes()
            # Field 3 follows the last ')'; field 22 is starttime.
            return int(stat.rsplit(b")", 1)[1].split()[19])
        return int(psutil.Process(pid).create_time() * 100)
    except (FileNotFoundError, ProcessLookupError, psutil.NoSuchProcess):
        return None


def process_table_is_ours() -> bool:
    """
    Whether /proc numbers processes as this process does. A procfs that belongs to another
    PID namespace (an outer one, seen from inside a container that did not mount its own)
    shows OTHER processes under our PIDs, while a signal goes by our own numbering: an
    identity read there would be a stranger's, twice over and consistently.

    The kernel says so itself: the NStgid line of /proc/self/status lists this process's PID
    in every namespace from the one that procfs belongs to down to our own. One entry, our
    PID, means that procfs is our namespace's. Without that line (a kernel before 4.1) it
    cannot be established, and the answer is no: comparing /proc/self with getpid() would
    be fooled by the same number in two namespaces.
    """
    if not _USE_PROC_STAT:
        return True
    try:
        # Bytes: the file also holds the process name, which need not be ASCII.
        for line in Path("/proc/self/status").read_bytes().splitlines():
            if line.startswith(b"NStgid:"):
                return line.split()[1:] == [str(os.getpid()).encode("ascii")]
    except OSError:
        pass
    return False


def _require_our_process_table() -> None:
    if not process_table_is_ours():
        raise OSError(
            "/proc cannot be matched to this process's PIDs (it belongs to another PID "
            "namespace, or the kernel is older than 4.1); a PID cannot be identified here"
        )


def process_identity(pid: int) -> tuple[str, int] | None:
    """
    (scope, start) of a live process: together with its PID they name that one process for as
    long as it exists, whatever takes the PID afterwards. None for a dead PID. A process table
    that cannot be read, or that numbers processes differently from this process (see
    process_table_is_ours), raises (OSError, psutil.Error, ValueError or IndexError).
    """
    _require_our_process_table()
    start = _process_start(pid)
    return None if start is None else (owner_scope(), start)


def process_is_live(pid: int, start: int) -> bool:
    """
    Whether the PID is still held by the process that process_identity() reported `start` for
    in this scope: the same start time exactly, with no allowance. Raises like
    process_identity() when the process cannot be read.
    """
    _require_our_process_table()
    return _process_start(pid) == start


def build_tmp_path(target: str, *, suffix: Literal["", ".npy", ".keras"] = "") -> str:
    """Build a unique sibling path tagged with the creating process's identity."""
    stem = os.path.splitext(target)[0] if suffix else target
    pid = os.getpid()
    try:
        # Under a /proc that numbers processes differently the entry under our PID is
        # another process's, or nobody's (#539): no owner is written then.
        start = _process_start(pid) if process_table_is_ours() else None
    except (OSError, psutil.Error, ValueError, IndexError):
        start = None
    if start is None:
        # This process cannot read its own entry in the process table. A write must not
        # fail for that: use a name without an owner, which a sweep judges by age alone.
        # The marker keeps the owner pattern from matching whatever the target is called:
        # with a target such as "x.<a scope>.1.npy" the bare "<stem>.<pid>.<hex>" would read
        # as scope, PID 1 and this PID as a start time, and a sweep would judge it by PID 1.
        return f"{stem}.{_UNOWNED}.{pid}.{uuid.uuid4().hex}.tmp{suffix}"
    return f"{stem}.{owner_scope()}.{pid}.{start}.{uuid.uuid4().hex}.tmp{suffix}"


def parse_tmp_owner(path: str) -> tuple[str, int, int] | None:
    """Return (scope, PID, start ticks or centiseconds) for an owner-tagged name."""
    match = _OWNER_TOKEN.search(os.path.basename(path))
    if match is None:
        return None
    scope, pid, start = match.groups()
    return scope, int(pid), int(start)


@contextmanager
def owned_tmp_path(target: str, *, suffix: Literal["", ".npy", ".keras"] = "") -> Iterator[str]:
    """Yield a temporary for the caller to publish with os.replace; clean up on failure."""
    path = build_tmp_path(target, suffix=suffix)
    owner_pid = os.getpid()
    try:
        with _live_tmps_lock:
            _live_tmps.add(path)
        yield path
    except BaseException:
        if os.getpid() == owner_pid:
            with suppress(OSError):
                os.remove(path)
        raise
    finally:
        with _live_tmps_lock:
            _live_tmps.discard(path)


def remove_live_tmps() -> int:
    """Remove files still registered by this process at cleanup time."""
    with _live_tmps_lock:
        paths = tuple(_live_tmps)
        _live_tmps.clear()
    removed = total_bytes = 0
    for path in paths:
        size = 0
        with suppress(OSError):
            size = os.stat(path).st_size
        try:
            os.remove(path)
        except OSError:
            continue
        removed += 1
        total_bytes += size
    if removed:
        logger.info(f"Removed {removed} open cache temporaries ({total_bytes:,} bytes)")
    return removed


def _abandonment_reason(
    path: str, info: os.stat_result, cutoff: float, scope: str, table_is_ours: bool
) -> str | None:
    owner = parse_tmp_owner(path)
    # The owner's PID is looked up in /proc. Where /proc numbers processes differently, a
    # live writer's PID is a stranger's there, or nobody's: it would be judged gone (#539).
    if owner is not None and owner[0] == scope and table_is_ours:
        _, pid, start = owner
        try:
            live_start = _process_start(pid)
        except (OSError, psutil.AccessDenied, ValueError, IndexError):
            return None
        tolerance = 0 if _USE_PROC_STAT else 200
        if live_start is not None and abs(live_start - start) <= tolerance:
            return None
        # A process of our own would be visible to us. Another user's may only be hidden.
        if info.st_uid == os.getuid():
            return "its owner process is gone"
    if info.st_mtime < cutoff:
        return "older than 24 hours"
    return None


def sweep_abandoned_tmps(directory: str, *, stem: str | None = None, context: str = "") -> None:
    """Reclaim abandoned temporaries in a cache directory or for a single cadence stem.

    `context` goes in front of each log line, for example to name the cadence.
    """
    pattern = "*" if stem is None else f"{glob.escape(stem)}.*"
    prefix = os.path.join(glob.escape(directory or "."), pattern)
    cutoff = time.time() - _STALE_TMP_MAX_AGE_S
    scope = owner_scope()  # the same for every file of this sweep
    table_is_ours = process_table_is_ours()
    for path in glob.iglob(f"{prefix}.tmp*"):
        name = os.path.basename(path)
        if _OWNER_TOKEN.search(name) is None and _LEGACY_NAME.search(name) is None:
            continue  # not a temporary this code wrote
        try:
            info = os.stat(path)
            reason = _abandonment_reason(path, info, cutoff, scope, table_is_ours)
            if reason is None:
                continue
            os.remove(path)
        except OSError:
            continue
        logger.warning(
            f"{context}Removed abandoned temporary {path} ({info.st_size:,} bytes): {reason}"
        )
