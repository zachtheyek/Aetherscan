"""
Temporaries in the shared caches: named after their writer, removed by it, reclaimed once it
is gone (#472).

The stamp cache and the PFB response cache are shared by every run that uses the same data
path, so each write goes to a temporary of its own and is published with os.replace. The
temporary's name says who is writing it, which lets a later run tell a file that a live run
is still filling from one that a dead run left behind:

    <target>.<scope>.<pid>.<start>.<hex>.tmp      (.tmp.npy for the stamp array)

`scope` is the host name with the PID namespace, the range over which a PID identifies a
process; `start` is the writer's start time, so a reused PID does not protect a dead run's
file.

A writer removes its own temporary when the write ends in any exception, a shutdown request
included (owned_tmp_path). A sweep removes what is left behind by writers that could not: at
once when the owner is a process of this scope and this user that no longer exists, and after
24 hours when the owner cannot be judged from here (another machine or PID namespace, another
user's process, a name from before this scheme). A live owner's file is never removed,
however old it looks. Only names in one of the two formats this code has ever written are
touched.
"""

from __future__ import annotations

import glob
import logging
import os
import re
import socket
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager, suppress

import psutil

logger = logging.getLogger(__name__)

# Fallback for temporaries whose owner cannot be judged from this process.
_STALE_TMP_MAX_AGE_S = 24 * 3600
_OWNER_TOKEN = re.compile(
    r"\.([A-Za-z0-9-]+)\.([1-9][0-9]*)\.([0-9]+)\.[0-9a-f]{32}\.tmp(?:\.npy)?\Z"
)
# The format before the owner token: <target>.<pid>.<hex>.tmp
_LEGACY_NAME = re.compile(r"\.[1-9][0-9]*\.[0-9a-f]{32}\.tmp(?:\.npy)?\Z")


def _owner_scope() -> str:
    """Host name and PID namespace: the range over which a PID identifies a process."""
    scope = re.sub(r"[^A-Za-z0-9-]", "-", socket.gethostname())
    # Two containers on one host can share the host name and still number their processes
    # separately. No such file outside Linux: the host name alone, then.
    with suppress(OSError):
        scope += f"-ns{os.stat('/proc/self/ns/pid').st_ino}"
    return scope


def build_tmp_path(target: str, *, npy_suffix: bool = False) -> str:
    """Build a unique sibling path tagged with the creating process's identity."""
    stem = os.path.splitext(target)[0] if npy_suffix else target
    suffix = ".tmp.npy" if npy_suffix else ".tmp"
    start = int(psutil.Process().create_time() * 100)
    return f"{stem}.{_owner_scope()}.{os.getpid()}.{start}.{uuid.uuid4().hex}{suffix}"


def parse_tmp_owner(path: str) -> tuple[str, int, int] | None:
    """Return (scope, PID, start in centiseconds), if the name carries an owner token."""
    match = _OWNER_TOKEN.search(os.path.basename(path))
    if match is None:
        return None
    scope, pid, start = match.groups()
    return scope, int(pid), int(start)


@contextmanager
def owned_tmp_path(target: str, *, npy_suffix: bool = False) -> Iterator[str]:
    """Yield a temporary for the caller to publish with os.replace; clean up on failure."""
    path = build_tmp_path(target, npy_suffix=npy_suffix)
    try:
        yield path
    except BaseException:
        with suppress(OSError):
            os.remove(path)
        raise


def _abandonment_reason(path: str, info: os.stat_result, cutoff: float) -> str | None:
    owner = parse_tmp_owner(path)
    if owner is not None and owner[0] == _owner_scope():
        _, pid, start = owner
        try:
            if abs(psutil.Process(pid).create_time() - start / 100) <= 2:
                return None
        except psutil.AccessDenied:
            return None
        except psutil.NoSuchProcess:
            pass
        # A process of our own would be visible to us. Another user's may only be hidden.
        if info.st_uid == os.getuid():
            return "its owner process is gone"
    if info.st_mtime < cutoff:
        return "older than 24 hours"
    return None


def sweep_abandoned_tmps(directory: str, *, stem: str | None = None) -> None:
    """Reclaim abandoned temporaries in a cache directory or for a single cadence stem."""
    pattern = "*" if stem is None else f"{glob.escape(stem)}.*"
    prefix = os.path.join(glob.escape(directory), pattern)
    cutoff = time.time() - _STALE_TMP_MAX_AGE_S
    for path in glob.glob(f"{prefix}.tmp.npy") + glob.glob(f"{prefix}.tmp"):
        name = os.path.basename(path)
        if _OWNER_TOKEN.search(name) is None and _LEGACY_NAME.search(name) is None:
            continue  # not a temporary this code wrote
        try:
            info = os.stat(path)
            reason = _abandonment_reason(path, info, cutoff)
            if reason is None:
                continue
            os.remove(path)
        except OSError:
            continue
        logger.warning(f"Removed abandoned temporary {path} ({info.st_size:,} bytes): {reason}")
