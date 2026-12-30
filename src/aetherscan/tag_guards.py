"""
Fail-early save-tag dedup guards.

Reusing a save_tag silently mixes a new run's artifacts, config JSON, and DB rows with a
previous run's — the stale-artifact confusion the cluster runbook used to work around by
manually incrementing test_vNN tags. These guards hard-stop a run at startup (before any
expensive work or writes) when its resolved save-tag collides with a completed run's state,
while staying out of the way of the two legitimate same-tag flows:

- Training retries/relaunches: a run-state manifest (run_state_{tag}.json) exempts the local
  guard while a required stage is incomplete or a failure is pending. The stage order is
  vae_rounds, vae_plots, rf_train, final_save, rf_plots, then optional hf_upload. Saving before
  RF plots makes the models and config available even if plotting is interrupted.
- Inference resume: manifest rows in the inference_cadences DB table mark an in-progress
  streaming run. Only a completed run — evidenced by its saved config_{tag}.json, written at
  the very end of a successful pass — or stale legacy-path DB rows count as collisions.

Two starts in the same second can resolve to the same tag. hold_tag() takes a nonblocking
advisory lock beside the log before a start can read or write the tag's state. The lock stays
held for the process lifetime, including retries. It is scoped to the output root and host's
display tag, so runs with different output roots or hosts can share model and data roots
without contending for this lock. On local file systems a forked child can keep the lock after
its parent exits; where flock is emulated with POSIX record locks (NFS) it is not expected to.
Exec/spawn children do not inherit it. A file system without flock support allows the run to
proceed with a warning. --force-tag overrides the completed-run guards only.

enforce_tag_guards() is called from main() immediately before command dispatch
(post-validation, post-DB-init, pre-any-work).
"""

from __future__ import annotations

import argparse
import contextlib
import errno
import fcntl
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import TextIO

import psutil

from aetherscan import owned_tmp
from aetherscan.config import get_config
from aetherscan.db import get_db, get_machine_name
from aetherscan.display_tag import display_tag
from aetherscan.logger import log_path_for_tag
from aetherscan.manager.manager import raise_if_shutdown_requested
from aetherscan.run_state import (
    STAGE_HF_UPLOAD,
    TrainingRunState,
    load_run_state,
    run_state_path,
)

logger = logging.getLogger(__name__)
_tag_locks: list[TextIO] = []


class TagHeldError(RuntimeError):
    """The tag's lock is held by a running process."""


# The holder's record is one short line. A contender reads no more of the file than this,
# and a file that is longer is not a record.
_LOCK_RECORD_LIMIT = 4096


def _holder_details(record: dict) -> str:
    """' (train, started <ISO time>)' from a holder's record, leaving out what is malformed."""
    details = []
    command = record.get("command")
    if command in ("train", "inference"):
        details.append(command)
    with contextlib.suppress(KeyError, TypeError, ValueError):
        details.append(f"started {datetime.fromisoformat(record['started_at']).isoformat()}")
    return f" ({', '.join(details)})" if details else ""


def _describe_lock_holder(lock: TextIO) -> str:
    try:
        lock.seek(0)
        text = lock.read(_LOCK_RECORD_LIMIT + 1)
        if len(text) > _LOCK_RECORD_LIMIT:
            return "is held by another process"
        record = json.loads(text)
        pid, start = record["pid"], record["start"]
        if (
            record["scope"] != owned_tmp.owner_scope()
            or isinstance(pid, bool)
            or not isinstance(pid, int)
            or pid <= 0
            or isinstance(start, bool)
            or not isinstance(start, int)
            or start < 0
        ):
            return "is held by another process"
        live = owned_tmp.process_is_live(pid, start)
    except (OSError, ValueError, KeyError, TypeError, IndexError, RecursionError, psutil.Error):
        return "is held by another process"

    if live:
        return f"is held by PID {pid}{_holder_details(record)}"
    return (
        f"was last recorded for PID {pid}, which is no longer running; a process of that run "
        "that has not exited yet, or a start that has only just taken the tag, still holds it. "
        "Try again in a moment; if it stays held, stop the run's remaining processes with "
        "utils/kill_pipeline.sh"
    )


def hold_tag(output_path: str, file_tag: str, *, command: str, tag: str) -> str | None:
    """Hold the tag until exit, or return a warning when flock is unsupported."""
    path = Path(log_path_for_tag(output_path, file_tag)).with_suffix(".lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.open("a+", encoding="utf-8")
    held = False
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            if isinstance(e, BlockingIOError) or e.errno in (errno.EWOULDBLOCK, errno.EAGAIN):
                raise TagHeldError(
                    f"Tag {tag!r} ({str(path)!r}) {_describe_lock_holder(lock)}"
                ) from e
            if e.errno in (errno.ENOLCK, errno.ENOSYS, errno.EOPNOTSUPP, errno.ENOTSUP):
                return (
                    "this file system cannot hold a tag: a second start of the same tag "
                    "will not be refused"
                )
            raise

        pid = os.getpid()
        try:
            identity = owned_tmp.process_identity(pid)
        except (OSError, psutil.Error, ValueError, IndexError):
            identity = None
        scope, start = identity if identity is not None else (owned_tmp.owner_scope(), None)
        record = {
            "pid": pid,
            "start": start,
            "scope": scope,
            "command": command,
            "tag": tag,
            "started_at": datetime.now(timezone.utc).isoformat(),
        }
        lock.seek(0)
        lock.truncate()
        lock.write(f"{json.dumps(record)}\n")
        lock.flush()
        _tag_locks.append(lock)
        held = True
    finally:
        if not held:
            lock.close()
    return None


def _reset() -> None:
    """Close the locks between tests, which simulate separate processes."""
    while _tag_locks:
        _tag_locks.pop().close()


def find_train_tag_collisions(tag: str) -> list[str]:
    """
    Human-readable descriptions of existing training state that would collide with `tag`:
    the final encoder artifact under model_path, the saved config JSON under output_path,
    and non-superseded training_stats DB rows. Empty list = no collisions.
    """
    config = get_config()
    if config is None:
        raise ValueError("get_config() returned None")
    db = get_db()
    collisions: list[str] = []

    encoder_path = os.path.join(
        config.model_path, f"vae_encoder_{display_tag(tag, get_machine_name())}.keras"
    )
    if os.path.exists(encoder_path):
        collisions.append(f"model artifact exists: {encoder_path}")

    config_path = os.path.join(
        config.output_path, f"config_{display_tag(tag, get_machine_name())}.json"
    )
    if os.path.exists(config_path):
        collisions.append(f"saved run config exists: {config_path}")

    if db is not None:
        rows = db.query_training_stat(tag=tag, columns=["tag"])
        if rows:
            collisions.append(
                f"{len(rows)} non-superseded training_stats DB row(s) carry tag '{tag}'"
            )

    return collisions


def find_inference_tag_collisions(tag: str) -> list[str]:
    """
    Collisions scoped to what inference writes. A saved config_{tag}.json marks a *completed*
    run under this tag (it is written at the very end of a successful pass) — reusing its tag
    is always a collision. DB rows alone are only a collision on the legacy --test-files path
    (no inference_cadences manifest rows): with manifest rows present, same-tag DB state is
    exactly what the streaming path's resume flow consumes, so it must not be flagged.
    """
    config = get_config()
    if config is None:
        raise ValueError("get_config() returned None")
    db = get_db()
    collisions: list[str] = []

    config_path = os.path.join(
        config.output_path, f"config_{display_tag(tag, get_machine_name())}.json"
    )
    if os.path.exists(config_path):
        collisions.append(f"saved run config exists (completed run marker): {config_path}")

    if db is not None and not db.query_inference_cadences(tag=tag, columns=["tag"]):
        rows = db.query_inference_result(tag=tag, columns=["tag"])
        if rows:
            collisions.append(
                f"{len(rows)} non-superseded inference_results DB row(s) carry tag '{tag}' "
                f"(no resumable run manifest)"
            )

    return collisions


def _exit_on_collisions(
    tag: str,
    collisions: list[str],
    resume_hint: str,
    *,
    new_tag_hint: str = "pick a new --save-tag",
) -> None:
    """Log the collision list plus the user's options, then hard-exit."""
    logger.error("=" * 60)
    logger.error(f"--save-tag '{tag}' collides with existing state from a previous run:")
    for collision in collisions:
        logger.error(f"  - {collision}")
    logger.error("Options:")
    logger.error(f"  - {new_tag_hint}")
    logger.error(f"  - {resume_hint}")
    logger.error("  - pass --force-tag to consciously override this guard")
    logger.error("=" * 60)
    sys.exit(1)


def _upload_pending_after_training(state: TrainingRunState | None) -> bool:
    return (
        state is not None
        and not state.is_unfinished(upload_enabled=False)
        and not state.is_stage_done(STAGE_HF_UPLOAD)
    )


def _guard_hf_tag(tag: str, force: bool, state: TrainingRunState | None) -> None:
    """
    HF-side dedup guard, run at startup when --hf-upload is enabled so a tag collision on the
    Hub surfaces now, not after ~30 h of training. A failed check (network/auth) only warns:
    the upload stage itself is non-critical, so its guard must not block training either.
    """
    config = get_config()
    if config is None:
        raise ValueError("get_config() returned None")
    repo_id = config.hf.repo_id
    from aetherscan.hf_hub import hf_tag_exists  # noqa: PLC0415

    try:
        exists = hf_tag_exists(repo_id, tag)
    except Exception as e:
        raise_if_shutdown_requested(e)
        logger.warning(f"Could not check HF repo '{repo_id}' for tag collisions ({e}) — proceeding")
        return
    if not exists:
        return
    if force:
        logger.warning(
            f"Tag '{tag}' already exists on HF repo '{repo_id}' — --force-tag set, the "
            f"upload stage will move it to the new commit"
        )
        return
    logger.error("=" * 60)
    logger.error(f"--hf-upload is enabled but tag '{tag}' already exists on HF repo '{repo_id}'.")
    if _upload_pending_after_training(state):
        logger.error(
            "The Hub tag may be from this run's interrupted upload. "
            "Re-run this command with --force-tag to move it."
        )
    else:
        logger.error(
            "Options: drop --load-tag and pick a new --save-tag, or pass --force-tag to move "
            "the HF tag."
        )
    logger.error("=" * 60)
    sys.exit(1)


def enforce_tag_guards(args: argparse.Namespace) -> None:
    """
    Fail-early save-tag dedup guards, dispatched by mode (see module docstring). Reads the
    post-apply config singleton for the effective tag/force values and `args` only to learn
    whether --save-tag was explicitly provided (the local completed-run guards are skipped
    for default datetime tags).
    """
    config = get_config()
    if config is None:
        raise ValueError("get_config() returned None")
    tag = config.checkpoint.save_tag
    force = bool(config.checkpoint.force_tag)
    explicit = getattr(args, "save_tag", None) is not None
    command = getattr(args, "command", None)

    if command == "train" and (explicit or config.hf.upload_after_training):
        manifest_path = run_state_path(config.output_path, display_tag(tag, get_machine_name()))
        state = load_run_state(manifest_path)
        if explicit:
            # The manifest persists on success, so only an unfinished run exempts the guard.
            if state is not None and state.is_unfinished(
                upload_enabled=config.hf.upload_after_training
            ):
                logger.info(
                    f"Run-state manifest at {manifest_path} marks an unfinished run — tag "
                    f"'{tag}' is resumable, skipping the collision guard"
                )
            else:
                collisions = find_train_tag_collisions(tag)
                if collisions and force:
                    logger.warning(
                        f"--force-tag set: proceeding despite {len(collisions)} "
                        f"collision(s) on tag '{tag}'"
                    )
                elif collisions:
                    if _upload_pending_after_training(state):
                        resume_hint = (
                            "this run has a pending Hub upload (interrupted or never enabled). "
                            f"Re-run with --load-tag {tag} and --hf-upload to finish it. "
                            "With upload disabled, the run is complete and the tag collides with "
                            "its own files."
                        )
                    else:
                        resume_hint = (
                            "this tag has no run-state manifest marking an unfinished run on "
                            "this host, so there is nothing to resume under it"
                        )
                    # A colliding training tag is always an adopted --load-tag (a bare
                    # --save-tag mints a new one), and an adopted tag ignores --save-tag.
                    _exit_on_collisions(
                        tag,
                        collisions,
                        resume_hint,
                        new_tag_hint="drop --load-tag and pick a new --save-tag",
                    )
        if config.hf.upload_after_training:
            _guard_hf_tag(tag, force, state)

    elif command == "inference" and explicit:
        collisions = find_inference_tag_collisions(tag)
        if collisions and force:
            logger.warning(
                f"--force-tag set: proceeding despite {len(collisions)} collision(s) on tag '{tag}'"
            )
        elif collisions:
            _exit_on_collisions(
                tag,
                collisions,
                "an in-progress run (manifest rows, no saved config JSON) resumes by "
                "re-running its identical command",
            )
