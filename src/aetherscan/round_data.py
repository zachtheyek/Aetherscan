"""
Disk-backed (memmap) round datasets for Aetherscan training.

Each training round's data lives on disk as .npy memmaps under
{round_data_dir}/{save_tag}/round_{k:02d}/ instead of ~294 GB of main-process RAM:
workers write generated cadences straight into the memmaps, training reads them back
through np.load(mmap_mode="r"), and the OS page cache keeps steady-state reads at
RAM speed while remaining evictable under memory pressure (no more OOM kills).

This module owns:
- RoundDataPaths: the on-disk layout of one round's dataset.
- The atomic `.done` manifest protocol (written only after all workers finish, via
  .tmp -> os.replace like preprocessing's _extract_stamps_worker).
- Startup archive/reuse/delete semantics for a tag's round-data directory.
- RoundDataProducer: a dedicated process that generates round k+1 while round k
  trains (and pre-generates the RF dataset while the last round trains), streaming
  stats back to the main process (DB writes stay in main — the DB queue is a thread
  queue.Queue, not process-safe).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import math
import multiprocessing
import os
import queue
import re
import shutil
import signal
import sys
import threading
import time
import traceback
from dataclasses import dataclass
from logging.handlers import QueueListener

import numpy as np
import psutil

from aetherscan.benchmark import record_stage, round_stage_name
from aetherscan.config import LEGACY_NORMALIZATION
from aetherscan.logger import init_worker_logging
from aetherscan.logger.logger import stop_listener_within
from aetherscan.manager import get_manager
from aetherscan.manager.manager import block_shutdown_retry_for_children
from aetherscan.normalization import TRANSFORM_VERSIONS
from aetherscan.owned_tmp import (
    owner_scope,
    process_identity,
    process_is_live,
    process_table_is_ours,
)

logger = logging.getLogger(__name__)

# The producer process is started with the SPAWN method, not fork: the training parent holds
# deep TF / NCCL / gRPC / CUDA thread state whose locks a forked child can inherit in a locked
# state — an early producer prototype deadlocked on a futex before reaching its own code. A
# spawned child runs a fresh interpreter with none of that baggage (its own pool workers are
# then forked from the clean single-threaded producer, which is safe).
_MP_CONTEXT = multiprocessing.get_context("spawn")

# Directory-name pattern for one round's dataset (1-based, mirrors checkpoint round_XX tags)
_ROUND_DIR_PATTERN = re.compile(r"^round_(\d+)$")

# Number of values sampled per array for the manifest's cheap corruption check
_MANIFEST_SAMPLE_COUNT = 8

# Pidfile written next to a tag's round dirs by RoundDataProducer.start() (removed on graceful
# shutdown). An ungraceful main-process death (SIGKILL/OOM) leaves the producer orphaned with
# an argv of `... spawn_main ...` that no process-discovery pattern can attribute to Aetherscan
# — this file is what lets utils/kill_pipeline.sh find the tree.
_PRODUCER_PIDFILE = "producer.pid"

# Written next to the pidfile: the producer's PID with its start time, the same pair for the
# main that started it, and the scope (host, PID namespace, boot) in which those PIDs mean
# anything. A PID alone can be held by another process later; with its start time it names one
# process, with no clock but the kernel's (#523). reap_stale_producer() decides by this record;
# the kill script still reads the pidfile.
_PRODUCER_RECORD = "producer.json"

# For a pidfile without a record (written by a version before the record, or when the record
# could not be written): how far a process's start may lie after the pidfile's modification
# time for it still to be, possibly, the producer. The two come from different clocks: the
# start is this node's, the file's time is that of whatever holds the round-data directory (a
# file server, perhaps). A minute survives ordinary skew; utils/kill_pipeline.sh allows the
# same (PIDFILE_CLOCK_SLACK).
_PIDFILE_CLOCK_SLACK_S = 60.0

# NOTE: a process that has exited can be reported as a zombie or as "dead" (state X in
# /proc/<pid>/stat) before it disappears. Neither runs. A test for the zombie state alone
# reads a process in the other one as running (#649).
_EXITED_STATUSES = (psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD)

# How long the producer's request loop waits on its queue before re-checking that the parent
# process is still alive (see the ppid watch in _producer_main).
_PARENT_POLL_INTERVAL_S = 5.0


@dataclass(frozen=True)
class RoundDataPaths:
    """On-disk layout of one round's dataset: {main,true,false,labels}.npy, sibling
    {main,true,false}_lognorm.npy parameter arrays, + a .done manifest."""

    round_dir: str
    round_idx: int

    @classmethod
    def for_round(cls, base_dir: str, round_idx: int) -> RoundDataPaths:
        """Build the paths for 1-based round `round_idx` under `base_dir` (round_{k:02d})."""
        return cls(round_dir=os.path.join(base_dir, f"round_{round_idx:02d}"), round_idx=round_idx)

    @property
    def main_path(self) -> str:
        return os.path.join(self.round_dir, "main.npy")

    @property
    def true_path(self) -> str:
        return os.path.join(self.round_dir, "true.npy")

    @property
    def false_path(self) -> str:
        return os.path.join(self.round_dir, "false.npy")

    @property
    def labels_path(self) -> str:
        return os.path.join(self.round_dir, "labels.npy")

    @property
    def partition_path(self) -> str:
        return os.path.join(self.round_dir, "partition.npy")

    @property
    def injection_paths(self) -> dict[str, str]:
        return {
            name: os.path.join(self.round_dir, f"injections_{name}.npy")
            for name in self.array_paths
        }

    @property
    def done_path(self) -> str:
        return os.path.join(self.round_dir, f"round_{self.round_idx:02d}.done")

    @property
    def array_paths(self) -> dict[str, str]:
        """Mapping of array name -> .npy path for the three cadence arrays."""
        return {"main": self.main_path, "true": self.true_path, "false": self.false_path}

    @property
    def lognorm_paths(self) -> dict[str, str]:
        """Mapping of array name -> sibling .npy path holding that array's per-observation
        (min_log, range_log) log-norm parameters, shape (n_samples, num_observations, 2)."""
        return {
            name: os.path.join(self.round_dir, f"{name}_lognorm.npy")
            for name in ("main", "true", "false")
        }


def _array_checksum(arr: np.ndarray) -> dict:
    """
    Cheap, sha-less checksum for a (possibly huge) memmap: total element count plus a few
    deterministically-sampled flat-index values. Positions are derived from the element count,
    so validation re-samples the same spots without storing an RNG state.

    NOTE: this is a smoke test, not integrity protection. It reliably catches truncation and
    gross corruption (wrong element count, shape, swapped arrays), but sub-threshold damage
    slips through: a randomly corrupted fraction f of one array is only detected with
    probability 1-(1-f)^_MANIFEST_SAMPLE_COUNT (e.g. a single lost page in a ~90 GB array is
    ~never sampled). That is acceptable because a crash leaves NO manifest at all (the dir is
    then treated as garbage and regenerated), so the checksum only guards against same-run
    disk/NFS corruption between writing .done and reading it back — not power-loss/torn-page
    scenarios. If stronger guarantees are ever needed, upgrade to a full content hash.
    """
    # NOTE: reshape(-1) is a zero-copy view here (and in validate_done_manifest) because
    # open_memmap/np.save arrays are always C-contiguous; on a non-contiguous array it would
    # silently materialize a full in-RAM copy — switch to .ravel()/.flat if the layout ever changes
    flat = arr.reshape(-1)
    n = int(flat.size)
    rng = np.random.default_rng(n)
    positions = sorted({int(i) for i in rng.integers(0, n, size=min(_MANIFEST_SAMPLE_COUNT, n))})
    if arr.dtype.kind in ("U", "S"):
        samples = [[i, str(flat[i])] for i in positions]
    else:
        samples = [[i, float(flat[i])] for i in positions]
    return {"elements": n, "samples": samples}


def _checksum_value_matches(recorded, actual) -> bool:
    """Compare one manifest sample against the on-disk value (NaN == NaN counts as a match)."""
    if isinstance(recorded, str):
        return recorded == str(actual)
    actual = float(actual)
    return recorded == actual or (math.isnan(recorded) and math.isnan(actual))


def _manifest_paths(paths: RoundDataPaths) -> dict[str, str]:
    """Every array the .done manifest covers: cadence arrays, lognorm siblings, labels."""
    return {
        **paths.array_paths,
        **{f"{name}_lognorm": p for name, p in paths.lognorm_paths.items()},
        "labels": paths.labels_path,
    }


def v2_sidecar_hashes(paths: RoundDataPaths) -> dict[str, str]:
    """Fingerprint the small, row-aligned provenance sidecars in full."""
    sidecars = {
        "labels": paths.labels_path,
        "partition": paths.partition_path,
        **{f"injections_{name}": path for name, path in paths.injection_paths.items()},
    }
    return {name: _file_digest(path) for name, path in sidecars.items()}


def _file_digest(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_manifest(
    paths: RoundDataPaths,
    n_samples: int,
    snr_base: float,
    snr_range: float,
    wall_time_s: float,
    chunk_count: int,
    array_dtype: str = "float32",
    *,
    normalization: str,
) -> dict:
    """Assemble the .done manifest dict by re-opening the finished arrays read-only.
    `array_dtype` is the requested cadence-array dtype; the per-array `dtypes` map records
    what is actually on disk (labels/lognorm sidecars stay float32/U regardless)."""
    shapes: dict[str, list[int]] = {}
    dtypes: dict[str, str] = {}
    checksums: dict[str, dict] = {}
    for name, path in _manifest_paths(paths).items():
        arr = np.load(path, mmap_mode="r")
        shapes[name] = list(arr.shape)
        dtypes[name] = str(arr.dtype)
        checksums[name] = _array_checksum(arr)
        del arr
    return {
        "round_idx": paths.round_idx,
        "n_samples": int(n_samples),
        "shapes": shapes,
        "dtypes": dtypes,
        "array_dtype": str(array_dtype),
        "normalization": {"name": normalization, "version": TRANSFORM_VERSIONS[normalization]},
        "snr_base": float(snr_base),
        "snr_range": float(snr_range),
        "checksums": checksums,
        "wall_time_s": float(wall_time_s),
        "chunk_count": int(chunk_count),
        "created_at": time.time(),
    }


def write_done_manifest(paths: RoundDataPaths, manifest: dict) -> None:
    """Write the manifest atomically (.tmp -> os.replace) so a crash can't leave a partial
    .done file — a round dir either has a complete manifest or is treated as garbage."""
    tmp_path = paths.done_path + ".tmp"
    with open(tmp_path, "w") as f:
        json.dump(manifest, f, indent=2)
    os.replace(tmp_path, paths.done_path)
    logger.info(f"Wrote round-data manifest: {paths.done_path}")


def validate_done_manifest(
    paths: RoundDataPaths,
    expected_n_samples: int | None = None,
    expected_array_dtype: str | None = None,
    *,
    expected_normalization: str,
    expected_v2: dict | None = None,
) -> dict | None:
    """
    Validate a round dir's .done manifest against the arrays on disk. Returns the manifest
    dict when everything checks out (round index, optional expected sample count, per-array
    existence, shape, element count, and the sampled checksum values), else None.
    Older manifests carry the original legacy normalization at version 1.

    For legacy rounds, validation does not compare the requested S/N range.
    For v2 reuse, the expected request includes the range and other generation inputs.
    Startup deletes rounds at or after the resume point for either generator.
    """
    try:
        if not os.path.isfile(paths.done_path):
            return None
        with open(paths.done_path) as f:
            manifest = json.load(f)

        generator = "legacy" if expected_v2 is None else "v2"
        if manifest.get("generator", "legacy") != generator:
            logger.warning(f"Manifest generator mismatch in {paths.done_path}; regenerating")
            return None
        if manifest.get("round_idx") != paths.round_idx:
            logger.warning(f"Manifest round_idx mismatch in {paths.done_path}")
            return None
        if expected_n_samples is not None and manifest.get("n_samples") != expected_n_samples:
            logger.warning(
                f"Manifest n_samples ({manifest.get('n_samples')}) != expected "
                f"({expected_n_samples}) in {paths.done_path}"
            )
            return None
        normalization = manifest.get("normalization", {"name": LEGACY_NORMALIZATION, "version": 1})
        expected = {
            "name": expected_normalization,
            "version": TRANSFORM_VERSIONS[expected_normalization],
        }
        if normalization != expected:
            logger.warning(
                f"Manifest normalization ({normalization}) != expected ({expected}) "
                f"in {paths.done_path}"
            )
            return None
        if expected_v2 is not None:
            for key, value in expected_v2.items():
                if manifest.get(key) != value:
                    logger.warning(f"Manifest {key} mismatch in {paths.done_path}; regenerating")
                    return None
            if not isinstance(manifest.get("round_seed"), int) or not isinstance(
                manifest.get("generation_counts"), dict
            ):
                logger.warning(
                    f"Manifest v2 generation metadata missing in {paths.done_path}; regenerating"
                )
                return None
            if manifest.get("sidecar_hashes") != v2_sidecar_hashes(paths):
                logger.warning(f"Manifest sidecar mismatch in {paths.done_path}; regenerating")
                return None
        # Cadence-array dtype gate: a dir generated under a different round_array_dtype must
        # not be silently reused (a float16 round fed to a float32-config resume — or vice
        # versa — changes input numerics mid-run). Manifests predating the dtypes key are all
        # float32 rounds.
        if expected_array_dtype is not None:
            manifest_dtype = manifest.get("array_dtype", "float32")
            if manifest_dtype != expected_array_dtype:
                logger.warning(
                    f"Manifest array_dtype ({manifest_dtype}) != expected "
                    f"({expected_array_dtype}) in {paths.done_path}"
                )
                return None

        manifest_dtypes = manifest.get("dtypes")
        for name, path in _manifest_paths(paths).items():
            if not os.path.isfile(path):
                logger.warning(f"Manifest array missing on disk: {path}")
                return None
            arr = np.load(path, mmap_mode="r")
            try:
                if list(arr.shape) != manifest["shapes"][name]:
                    logger.warning(f"Shape mismatch for {path}")
                    return None
                if manifest_dtypes is not None and str(arr.dtype) != manifest_dtypes[name]:
                    logger.warning(f"Dtype mismatch for {path}")
                    return None
                checksum = manifest["checksums"][name]
                if int(arr.size) != checksum["elements"]:
                    logger.warning(f"Element-count mismatch for {path}")
                    return None
                flat = arr.reshape(-1)
                for position, recorded in checksum["samples"]:
                    if not _checksum_value_matches(recorded, flat[position]):
                        logger.warning(f"Sampled-value mismatch for {path} at {position}")
                        return None
            finally:
                del arr

        return manifest
    except Exception as e:
        logger.warning(f"Failed to validate round-data manifest {paths.done_path}: {e}")
        return None


def load_round_arrays(paths: RoundDataPaths) -> dict[str, np.ndarray]:
    """
    Open one round's arrays for training. The three cadence arrays come back as
    copy-on-write memmaps (np.load(mmap_mode="c")) so nothing is pulled into RAM until
    batches gather it — the OS page cache keeps hot pages resident and evicts them under
    memory pressure instead of OOM-killing the process. mmap_mode="c" (MAP_PRIVATE) rather
    than "r": reads behave identically and the on-disk files stay write-protected, but the
    mapping is writable from numpy's point of view, which lets train._as_cpu_tensor export
    it zero-copy over dlpack for the graph-side gather (numpy refuses dlpack export of
    read-only arrays; nothing ever writes, so no private pages are materialized). Labels and
    the main array's log-norm parameters ("lognorm", consumed by the latent-traversal plot)
    are small (~24 MB for the main array at full scale) and loaded eagerly.
    """
    arrays = {
        "concatenated": np.load(paths.main_path, mmap_mode="c"),
        "true": np.load(paths.true_path, mmap_mode="c"),
        "false": np.load(paths.false_path, mmap_mode="c"),
        "labels": np.load(paths.labels_path),
        "lognorm": np.load(paths.lognorm_paths["main"]),
    }
    if os.path.isfile(paths.partition_path):
        arrays["partition"] = np.load(paths.partition_path, mmap_mode="r", allow_pickle=False)
    return arrays


def _write_producer_record(base_dir: str, pid: int) -> None:
    """Record who the producer is and who started it (this process); see _PRODUCER_RECORD."""
    path = os.path.join(base_dir, _PRODUCER_RECORD)
    # An earlier producer's record must never stand next to this one's pidfile.
    with contextlib.suppress(FileNotFoundError):
        os.remove(path)
    try:
        producer, main = process_identity(pid), process_identity(os.getpid())
    except (OSError, psutil.Error, ValueError, IndexError):
        producer = main = None
    if producer is None or main is None:
        # The process table cannot be read from here. The producer still starts; its pidfile
        # then stands alone, and a later run will not signal a process on a PID alone.
        return
    record = {
        "scope": producer[0],
        "pid": pid,
        "start": producer[1],
        "main_pid": os.getpid(),
        "main_start": main[1],
    }
    _save_producer_record(record, base_dir)


def _read_producer_record(base_dir: str) -> dict | None:
    """
    The producer record, or None if there is none or the file is not one (the pidfile alone
    is then all there is). An error reading it is raised.
    """
    try:
        with open(os.path.join(base_dir, _PRODUCER_RECORD)) as f:
            record = json.load(f)
    except FileNotFoundError:
        return None
    except (ValueError, RecursionError):  # not JSON, or not text
        return None
    numbers = ("pid", "start", "main_pid", "main_start")
    if not (
        isinstance(record, dict)
        and isinstance(record.get("scope"), str)
        and all(type(record.get(key)) is int and record[key] >= 0 for key in numbers)
        and record["pid"] > 0
        and record["main_pid"] > 0
    ):
        return None
    stopping = record.setdefault("stopping", [])
    if not (
        isinstance(stopping, list)
        and all(
            isinstance(entry, list)
            and len(entry) == 2
            and all(type(n) is int for n in entry)
            and entry[0] > 0
            and entry[1] >= 0
            for entry in stopping
        )
    ):
        return None
    return record


def _save_producer_record(record: dict, base_dir: str) -> None:
    path = os.path.join(base_dir, _PRODUCER_RECORD)
    tmp = f"{path}.tmp"
    try:
        with open(tmp, "w") as f:
            json.dump(record, f)
        os.replace(tmp, path)
    except OSError:
        with contextlib.suppress(OSError):
            os.remove(tmp)
        raise


def _exact_process(pid: int, start: int) -> psutil.Process | None:
    """
    A handle on the process `pid` that started at `start`, or None if that process is not
    running (it is gone, it has exited and is reported as a zombie or as dead, or the PID
    belongs to another process now). The handle is
    taken before the start time is compared, so it is that process's: psutil refuses to list
    children or send a signal through it once the PID has been reused.
    """
    try:
        proc = psutil.Process(pid)
        if process_is_live(pid, start) and proc.status() not in _EXITED_STATUSES:
            return proc
    except psutil.NoSuchProcess:
        pass
    return None


def _identities(processes: list[psutil.Process]) -> dict[int, int]:
    """{pid: start} of those of the given processes that are running."""
    found = {}
    for process in processes:
        identity = process_identity(process.pid)
        # Read between two looks at the handle (psutil pinned it to one process when it
        # was constructed; is_running() checks that again), so the start time is this
        # process's. The order matters: read first, then look.
        if identity is not None and process.is_running():
            found[process.pid] = identity[1]
    return found


def _children(proc: psutil.Process, start: int) -> list[psutil.Process]:
    """
    The descendants of the process `proc` that started at `start`. psutil checks the handle
    and then scans the process table; if the PID is another process's by the end of the scan,
    the scan may have listed that process's children, and NoSuchProcess is raised. A process
    that merely exited during the scan still has its children returned: they are the ones
    that have to be stopped.
    """
    children = proc.children(recursive=True)
    identity = process_identity(proc.pid)
    if identity is not None and identity[1] != start:
        raise psutil.NoSuchProcess(proc.pid)
    return children


def _settle_recorded_producer(record: dict, base_dir: str, term_timeout: float) -> str | None:
    """
    Decide by the producer record, which identifies its processes by PID and start time.
    Stops an orphaned producer's tree. Returns why the directory must not be cleared, or None
    once it is established that none of the recorded processes is running.

    The producer and the workers found with it are written into the record before the first
    signal, and workers found at the second look before anything is killed, so that an
    attempt that is cut short leaves the next one knowing of them. Workers are only ever
    found through a producer that is still there: those of a producer that has gone are not
    known (they finish the task in hand and exit when they cannot report it).
    """
    path = os.path.join(base_dir, _PRODUCER_RECORD)
    if record["scope"] != owner_scope():
        # Another host, PID namespace or boot: these PIDs name nothing here, and what they
        # named cannot be looked at from here.
        logger.info(f"Producer record {path} is from another host, container or boot; dropped")
        return None

    pid, start, main_pid = record["pid"], record["start"], record["main_pid"]
    # What an earlier attempt set out to stop and did not see go.
    targets = {entry[0]: entry[1] for entry in record["stopping"]}
    errors = []
    proc = _exact_process(pid, start)
    if proc is not None:
        try:
            if (
                main_pid != os.getpid()
                and proc.ppid() == main_pid
                and process_is_live(main_pid, record["main_start"])
            ):
                return (
                    f"Round-data directory {base_dir} is in use: producer PID {pid} recorded "
                    f"in {path} is running under the main that started it (PID {main_pid}), "
                    f"so a run with this tag is still alive. Stop that run first "
                    f"(utils/kill_pipeline.sh --tag {os.path.basename(base_dir)} "
                    f"--round-data-root {os.path.dirname(base_dir)})."
                )
            # Its main is gone, or its main is this process and it is left from an earlier
            # attempt: an orphan either way.
            logger.warning(f"Reaping orphaned RoundDataProducer (PID {pid}) recorded in {path}")
            # Its workers are found while it is alive: once it dies they reparent and can no
            # longer be found through it. A PID found now is that process now, whatever an
            # earlier attempt recorded for it.
            found = _identities([proc, *_children(proc, start)])
            targets = found | {p: s for p, s in targets.items() if p not in found}
            record["stopping"] = [[p, s] for p, s in targets.items()]
            _save_producer_record(record, base_dir)
            # SIGTERM first, so that the producer's handler reaps its own pool.
            proc.terminate()
            with contextlib.suppress(psutil.TimeoutExpired):
                proc.wait(timeout=term_timeout)
            # A producer that outlived the grace period may have started workers during it.
            # If this look fails, the tree is not known and nothing more is signalled: the
            # producer has been asked to stop and reaps its own pool when it does.
            late = _identities(_children(proc, start))
            if late.items() - targets.items():
                targets |= late
                record["stopping"] = [[p, s] for p, s in targets.items()]
                try:
                    _save_producer_record(record, base_dir)
                except OSError as e:
                    # Known in full, though not written down: killed all the same. Left
                    # alone, they would outlive a producer that has been told to stop.
                    logger.warning(f"Could not record the workers found for {path}: {e!r}")
                    errors.append(e)
        except psutil.NoSuchProcess:
            pass  # it went while it was being handled; what was found of its tree is below

    # SIGKILL for whatever of the tree still runs, the producer first: once it is gone, its
    # pool cannot replace a worker that is killed. One target that cannot be signalled or
    # inspected does not spare the others.
    for target_pid, target_start in targets.items():
        try:
            target = _exact_process(target_pid, target_start)
            if target is not None:
                target.kill()
        except psutil.NoSuchProcess:
            pass
        except Exception as e:
            logger.warning(f"Could not stop PID {target_pid} recorded in {path}: {e!r}")
            errors.append(e)
    # A signal sent is not a process gone: wait until none of them runs.
    running = dict(targets)
    deadline = time.monotonic() + term_timeout
    while not errors:
        try:
            running = {p: s for p, s in targets.items() if _exact_process(p, s) is not None}
        except Exception as e:
            logger.warning(f"Could not look at the processes recorded in {path}: {e!r}")
            errors.append(e)
            break
        if not running or time.monotonic() >= deadline:
            break
        time.sleep(0.05)
    if running:
        # What the next attempt has to signal and check again (best effort: all of it but
        # workers whose record failed above is on disk already).
        record["stopping"] = [[p, s] for p, s in running.items()]
        with contextlib.suppress(OSError):
            _save_producer_record(record, base_dir)
    if errors:
        raise errors[0]
    if running:
        return (
            f"The producer recorded in {path} was signalled, but {len(running)} process(es) "
            f"of its tree are still running ({', '.join(map(str, running))}). Not clearing "
            f"{base_dir} under them; the next start signals and checks them again."
        )
    return None


def _may_be_producer(proc: psutil.Process, written: float) -> bool:
    """
    For a pidfile without a record: whether the process that holds the recorded PID could be
    the producer, by the conditions utils/kill_pipeline.sh puts on the process itself. It is
    this user's and has not exited (the script tests for a zombie; a process reported as dead
    is treated the same here, #649); it was already running when the pidfile was written, at
    `written` (a process created later than that, beyond the allowance for two clocks, cannot
    be it; whole seconds, as the script compares them); and its command line is a
    multiprocessing spawn child's, which the producer's is (so is that of the workers forked
    from a producer). A command line that cannot be seen rules nothing out.
    """
    if proc.uids().real != os.getuid() or proc.status() in _EXITED_STATUSES:
        return False
    if math.floor(proc.create_time()) > math.floor(written) + _PIDFILE_CLOCK_SLACK_S:
        return False
    cmdline = proc.cmdline()
    if not cmdline:
        return True
    return "--multiprocessing-fork" in cmdline and any("spawn_main(" in arg for arg in cmdline)


def _settle_bare_pidfile(recorded: str, written: float, base_dir: str) -> str | None:
    """
    Decide by a pidfile that has no record of its process next to it. It names a PID and
    nothing else, and no process is signalled on that: if the process that holds the PID
    could be the producer, the directory is not cleared and the user is told what to do.
    """
    pidfile = os.path.join(base_dir, _PRODUCER_PIDFILE)
    # A positive 32-bit PID, as the kill script reads it; anything else names no process.
    if not (re.fullmatch(r"[1-9][0-9]{0,9}", recorded) and int(recorded) <= 2**31 - 1):
        return None
    pid = int(recorded)
    try:
        if not _may_be_producer(psutil.Process(pid), written):
            return None
    except psutil.NoSuchProcess:
        return None  # already gone — the common case (producer exited via its own ppid watch)
    return (
        f"PID {pid}, recorded in {pidfile}, may be a producer of this tag that is still "
        f"running. The pidfile has no producer record for that process next to it, so the "
        f"process cannot be identified and is not signalled from here. Not clearing "
        f"{base_dir} under it. utils/kill_pipeline.sh --tag {os.path.basename(base_dir)} "
        f"--round-data-root {os.path.dirname(base_dir)} stops an orphaned producer; if it "
        f"declines, check PID {pid} and stop it yourself. If PID {pid} has nothing to do "
        f"with this tag, remove the pidfile."
    )


def reap_stale_producer(base_dir: str, term_timeout: float = 5.0) -> None:
    """
    Restart-race guard: a previous run's producer that survived an ungraceful main-process
    death (see the files written by RoundDataProducer.start()) may still be writing into
    this tag's round_XX dirs — racing prepare_round_data_dir's rmtree against those live
    writes corrupts the very dirs this run is about to regenerate or reuse. Stop that tree
    before any deletion happens, and remove the pidfile and the producer record.

    Only a process that the record identifies exactly is signalled. Raises RuntimeError, and
    leaves both files where they are, whenever it is not established that no producer is
    writing there: the recorded producer runs under the main that started it (a run with this
    tag is still alive); a file or a process could not be inspected; part of the tree was
    still running after the kill; or a pidfile without a record of its process names a
    process that could be the producer.
    """
    pidfile = os.path.join(base_dir, _PRODUCER_PIDFILE)
    try:
        record = _read_producer_record(base_dir)
        try:
            # Content and time from one open: one view of the file, whatever removes it later.
            with open(pidfile, "rb") as f:
                recorded = f.read().decode("ascii", "replace").strip()
                written = os.fstat(f.fileno()).st_mtime
        except FileNotFoundError:
            recorded = written = None
    except OSError as e:
        raise RuntimeError(
            f"Could not read the producer's files in {base_dir}: {e!r}. Not clearing the "
            f"directory under a producer that may be alive."
        ) from e
    if (record is not None or recorded is not None) and not process_table_is_ours():
        # Either file would be judged by PIDs looked up among another namespace's processes:
        # a PID that is missing there, or a stranger that "cannot be the producer", would
        # clear the way under a producer that is alive.
        raise RuntimeError(
            f"Cannot tell whether the producer recorded in {base_dir} is still running: /proc "
            f"cannot be matched to this process's PIDs (it belongs to another PID namespace, "
            f"or the kernel is older than 4.1), so the PIDs in {pidfile} and "
            f"{_PRODUCER_RECORD} cannot be looked up from here. Not clearing the directory "
            f"under a producer that may be alive. Make sure from the host, or from a shell "
            f"whose /proc matches, that no producer of this tag is running; then remove both "
            f"files and start again. Running where /proc belongs to the process's own PID "
            f"namespace avoids this."
        )
    refusal = None
    try:
        if record is not None:
            refusal = _settle_recorded_producer(record, base_dir, term_timeout)
        # A pidfile that names another PID than the record is evidence of its own: a version
        # without the record wrote it later (the kill script removes a pidfile and leaves the
        # record), or it was never replaced. The record says nothing about that process.
        if (
            refusal is None
            and recorded is not None
            and (record is None or recorded != str(record["pid"]))
        ):
            refusal = _settle_bare_pidfile(recorded, written, base_dir)
    except Exception as e:
        # Neither confirmed gone nor ruled out.
        raise RuntimeError(
            f"Could not establish whether the producer recorded in {base_dir} is still "
            f"running, or could not stop it: {e!r}. Not clearing the directory under a "
            f"producer that may be alive. Check the processes named in {pidfile} and in "
            f"{_PRODUCER_RECORD}; once they are gone, remove both files and start again."
        ) from e
    if refusal is not None:
        raise RuntimeError(refusal)

    # The pidfile first, and the record only once the pidfile is gone: a pidfile must not be
    # left standing alone, since on its own it names a PID and nothing else.
    try:
        os.remove(pidfile)
    except FileNotFoundError:
        pass
    except OSError:
        return
    for name in (_PRODUCER_RECORD, f"{_PRODUCER_RECORD}.tmp"):
        with contextlib.suppress(OSError):
            os.remove(os.path.join(base_dir, name))


def prepare_round_data_dir(
    base_dir: str,
    start_round: int,
    expected_array_dtype: str = "float32",
    *,
    expected_normalization: str,
    expected_v2: bool = False,
) -> None:
    """
    Startup cleanup of a tag's round-data directory, mirroring checkpoint-archiving semantics
    (train.archive_directory) for resumable runs — except entries are deleted rather than
    archived (a round is ~295 GB; archiving would silently double the disk budget):

    - any orphaned producer recorded in the tag's pidfile is reaped first (it could still be
      writing into the round dirs this cleanup is about to delete or validate); if the
      recorded producer belongs to a run that is still alive, or cannot be ruled out, this
      raises RuntimeError and deletes nothing,
    - round dirs with index >= start_round are deleted (regenerated by this run),
    - round dirs with index < start_round are kept only if their .done manifest validates
      for inspection. Dirs with missing or corrupt manifests or a
      mismatched normalisation contract are deleted,
    - any non-round entry (e.g. a stale RF dataset dir) is deleted.
    """
    os.makedirs(base_dir, exist_ok=True)
    reap_stale_producer(base_dir)

    for entry in sorted(os.listdir(base_dir)):
        entry_path = os.path.join(base_dir, entry)
        if not os.path.isdir(entry_path):
            continue
        match = _ROUND_DIR_PATTERN.match(entry)
        if match is None:
            logger.info(f"Deleting stale round-data entry: {entry_path}")
            shutil.rmtree(entry_path, ignore_errors=True)
            continue
        round_idx = int(match.group(1))
        if round_idx >= start_round:
            logger.info(f"Deleting round-data dir for round >= {start_round}: {entry_path}")
            shutil.rmtree(entry_path, ignore_errors=True)
        elif (
            validate_done_manifest(
                RoundDataPaths(entry_path, round_idx),
                expected_array_dtype=expected_array_dtype,
                expected_normalization=expected_normalization,
                expected_v2={} if expected_v2 else None,
            )
            is None
        ):
            logger.info(f"Deleting round-data dir with missing/invalid manifest: {entry_path}")
            shutil.rmtree(entry_path, ignore_errors=True)
        else:
            logger.info(f"Keeping validated round-data dir: {entry_path}")


# ---------------------------------------------------------------------------
# RoundDataProducer — background generation process
# ---------------------------------------------------------------------------

_PR_SET_PDEATHSIG = 1  # linux/prctl.h

# How long the producer gives its pool's own teardown before it ends the workers and itself
# without it. Shorter than shutdown()'s default join, so that a producer that can still act
# settles this itself.
_POOL_TEARDOWN_GRACE_S = 5.0

# How long await_round() gives the drainer to finish reading after the producer has died.
_DEAD_PRODUCER_GRACE_S = 10.0


def _kill_pool_workers() -> None:
    """SIGKILL every multiprocessing child of this process: the producer's pool workers.

    Written for the producer's SIGTERM handler, so it takes no lock, logs nothing and waits
    for nothing. Pool.terminate() does all three: it takes the task queue's read lock and
    keeps it, signals the workers, and joins each one without a timeout, so one worker that
    does not die holds the producer for good (#524). The workers need no exit path of their
    own: their mappings and descriptors go with the process, and a round that was being
    written has no `.done`.

    This is the second cover, for a worker that cannot run its own watch (stopped, say). It
    works from a snapshot, so a worker the pool starts at this very moment can be missed:
    that one ends through the watch (_init_producer_worker). Process.kill() and not a signal
    to the bare PID: it sends nothing once the pool's own thread has reaped that worker.
    """
    for worker in multiprocessing.active_children():
        with contextlib.suppress(Exception):
            worker.kill()


def _exit_when_producer_dies(alive) -> None:
    """Thread body in a pool worker: wait on a pipe that nobody writes to; leave at EOF."""
    with contextlib.suppress(Exception):
        alive.recv_bytes()
    os._exit(1)


def _init_producer_worker(alive, initializer, *initargs) -> None:
    """Initializer of the producer's pool workers: die with the producer, then `initializer`.

    A worker waits for work on the task queue's read lock, a semaphore. Once a producer that
    holds it is gone (it takes it in Pool.terminate()), the worker's main thread sleeps for
    good, and nothing signals it: this is the worker that #524 found three hours after a
    passing test. So every worker gets `alive`, the read end of a pipe whose only write end
    the producer holds and never uses, and a thread that waits on it: when the producer
    dies, whatever kills it, the pipe closes and the thread ends the process. That does not
    depend on the platform, on which thread of the producer started the worker (a kernel
    parent-death signal follows the starting thread, and the pool starts replacements from a
    thread that ends before the workers do), or on the main thread, as long as the process
    runs and the main thread lets other threads run, which one asleep on a lock does. A
    STOPPED worker cannot run its watch: it ends when it is continued, or through the
    producer's handler and deadline and shutdown()'s sweep, all of which kill it directly.

    The pool is a spawn pool (_MP_CONTEXT), so a worker inherits only what it is given: the
    read end, never the write end. SIGTERM is set to the default action here, before anything
    else: nothing to do under spawn, and it means that no worker can ever run the producer's
    handler (which removes the spool that its siblings load), whatever starts the workers.
    """
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    threading.Thread(
        target=_exit_when_producer_dies, args=(alive,), name="ProducerDeathWatch", daemon=True
    ).start()
    initializer(*initargs)


def _remove_spool_within(pool_files, seconds: float = 1.0) -> None:
    """Remove the v2 spool on a thread of its own, waiting at most `seconds` for it: a file
    system that does not answer must not hold the deadline's way out. Not for the SIGTERM
    handler: starting a thread there re-enters whatever thread-start code the interrupted
    frame was in (an audit hook that holds a lock, for one), and can wait for good."""
    with contextlib.suppress(Exception):
        remover = threading.Thread(target=pool_files.close, daemon=True)
        remover.start()
        remover.join(seconds)


def _die_on_sigterm(pool_files) -> None:
    """The producer's SIGTERM handler: end the workers, remove the spool, die by the signal.

    DO NOT LOG ANYTHING HERE: the log QueueHandler's feeder thread needs the GIL, which may
    be held elsewhere, and a blocked handler deadlocks termination. Nothing here may take a
    lock, start a thread or wait, either: the handler runs on top of whatever the main thread
    was doing, the pool's own teardown included. The one exception is the removal of the v2
    spool, a single unlink in the system's temporary directory, which waits for that file
    system (as on the ordinary way out); it comes after the workers have been sent SIGKILL
    (the handler does not wait for them to be gone).
    """
    # The workers directly, never Pool.terminate() (see _kill_pool_workers), and before
    # anything that touches a file system.
    with contextlib.suppress(Exception):
        _kill_pool_workers()
    # The spool: its workers have loaded it, and nothing else removes it.
    with contextlib.suppress(Exception):
        pool_files.close()
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    os.kill(os.getpid(), signal.SIGTERM)


def _abandon_pool_teardown(pool_files) -> None:
    """Timer body: the pool's teardown has not returned within its grace.

    Pool.terminate() waits for good on a worker that does not die, or on the task queue's
    lock when a worker died holding it. End the workers and this process without going back
    through the pool: a normal exit would wait on the same things again. The workers first;
    the spool's removal gets a moment on a thread of its own, so that a file system that
    does not answer cannot hold the exit.
    """
    with contextlib.suppress(Exception):
        _kill_pool_workers()
    _remove_spool_within(pool_files)
    os._exit(1)


def _tear_down_pool(pool, pool_files) -> None:
    """The pool's own teardown, under a deadline of its own (see _abandon_pool_teardown):
    nobody may be left to send this process a signal."""
    deadline = threading.Timer(_POOL_TEARDOWN_GRACE_S, _abandon_pool_teardown, (pool_files,))
    deadline.daemon = True
    deadline.start()
    try:
        pool.terminate()
        pool.join()
    except Exception:
        # Nothing may have signalled the workers, and the interpreter's exit would join
        # whatever is left of them without a timeout: leave the same way as at the deadline.
        _abandon_pool_teardown(pool_files)
    deadline.cancel()


def _default_generate(paths, round_idx, snr_base, snr_range, pool, params, stats_cb, progress_cb):
    """Real generation entry point for the producer process (test hooks can replace it)."""
    if (v2 := params.get("v2")) is not None:
        from aetherscan.data_generation_v2 import generate_round_v2  # noqa: PLC0415

        return generate_round_v2(
            v2,
            paths,
            params["n_samples"],
            snr_base,
            snr_range,
            round_idx,
            pool=pool,
            stats_cb=stats_cb,
            progress_cb=progress_cb,
        )
    # Deferred import: data_generation pulls in setigen/scipy, which the parent may not need
    # at round_data import time (cli.py must stay stdlib-importable via config/cli only).
    from aetherscan.data_generation import generate_round_to_memmap  # noqa: PLC0415

    return generate_round_to_memmap(
        paths=paths,
        n_samples=params["n_samples"],
        snr_base=snr_base,
        snr_range=snr_range,
        width_bin=params["width_bin"],
        num_observations=params["num_observations"],
        time_bins=params["time_bins"],
        chunk_size=params["chunk_size"],
        task_size=params["task_size"],
        freq_resolution=params["freq_resolution"],
        time_resolution=params["time_resolution"],
        pool=pool,
        round_num=round_idx,
        seed=params["seed"],
        stats_cb=stats_cb,
        progress_cb=progress_cb,
        array_dtype=params.get("array_dtype", "float32"),
        normalization=params["normalization"],
    )


def _producer_main(
    request_queue,
    result_queue,
    params: dict,
    generate_fn=None,
    log_queue=None,
    parent_pid: int | None = None,
    poll_interval: float = _PARENT_POLL_INTERVAL_S,
) -> None:
    """
    Producer process entry point (spawn-started — see _MP_CONTEXT). Owns a private worker pool
    (workers attach to the background-plate shared memory created by the main process) and
    generates rounds on request, isolated from the main process's GIL (TF's prefetch threads no
    longer slow generation down, and generation no longer steals cycles from training).

    Protocol (multiprocessing.Queues):
    - in:  ("generate", round_idx, snr_base, snr_range[, overrides]) | ("shutdown",)
           `overrides` (optional dict, absent on plain round requests — the historical
           4-tuple shape) customizes one request without touching `params`:
           - "dir_name": write into {base_dir}/{dir_name} (paths round_idx pinned to 0 —
             see the request loop) instead of round_{round_idx:02d}
           - "n_samples": per-request sample count (the RF dataset is num_samples_rf,
             not the num_samples_beta_vae this producer was constructed with)
    - out: ("stats", round_idx, segment_dict)            per class-segment per chunk
           ("progress", round_idx, chunk, n_chunks)      per chunk
           ("timing", round_idx, start_ts, end_ts)       generation wall-clock span, sent
                                                         before "done" (skipped on reuse —
                                                         no generation happened); the
                                                         main-process drainer records it as
                                                         a pipeline_stages row (this
                                                         process can't reach the DB writer
                                                         queue, a thread queue.Queue)
           ("done", round_idx, manifest)                 on success (or valid reuse)
           ("error", round_idx, traceback_str)           on failure (producer keeps serving)
           ("shutdown_ack",)                             right before a graceful exit

    `log_queue` is a spawn-context multiprocessing queue relayed into the main process's
    logging pipeline by RoundDataProducer.start() — a spawned child has no inherited Logger
    singleton, so it (and its pool workers) attach QueueHandlers to this queue explicitly.
    `generate_fn` is a test seam: when provided, no worker pool is created and the stub is
    called in place of the real memmap generation (see tests/unit/test_round_data.py).

    `parent_pid` is the PID of the process this producer must not outlive (passed by
    RoundDataProducer.start(); defaults to os.getppid() for the thread-driven tests, where
    it never changes). The request loop polls it every `poll_interval` seconds: an
    ungraceful parent death (SIGKILL/OOM — no cleanup runs, no "shutdown" is ever sent)
    reparents this process, and the watch terminates the pool and exits instead of leaving
    an orphan generating at full CPU and pinning the background SHM forever.
    """
    if parent_pid is None:
        parent_pid = os.getppid()

    # Files the worker pool reads at start-up; they must outlive the pool (a replaced worker
    # reads them again) and are removed when it is torn down.
    pool_files = contextlib.ExitStack()

    is_main_thread = threading.current_thread() is threading.main_thread()
    if is_main_thread:
        signal.signal(signal.SIGUSR2, signal.SIG_IGN)
        # The log queue is a multiprocessing.Queue — safe to use from this process.
        init_worker_logging(log_queue)

        # Ignore SIGINT: the main process's ResourceManager coordinates Ctrl-C cleanup.
        signal.signal(signal.SIGINT, signal.SIG_IGN)

        # WARN: DO NOT LOG ANYTHING IN THIS HANDLER, and nothing in it may take a lock,
        # start a thread or wait (see _die_on_sigterm).
        signal.signal(signal.SIGTERM, lambda signum, frame: _die_on_sigterm(pool_files))

        if sys.platform == "linux":
            # Belt-and-braces (Linux only): ask the kernel to SIGTERM this process the moment
            # its parent dies — covers mid-generation parent death, when the request-loop
            # ppid watch below isn't polling. PR_SET_PDEATHSIG is set here in the child's
            # main entry (it fires when the thread that started this process ends, and it
            # is not passed on to this process's children: the pool workers have their own
            # watch, see _init_producer_worker).
            with contextlib.suppress(Exception):
                import ctypes  # noqa: PLC0415

                ctypes.CDLL("libc.so.6", use_errno=True).prctl(
                    _PR_SET_PDEATHSIG, signal.SIGTERM, 0, 0, 0
                )

    pool = None
    if generate_fn is None:
        generate_fn = _default_generate
        # The workers' death watch (_init_producer_worker): each gets the read end; the
        # write end stays here, unused, for as long as this process lives.
        alive_reader, alive_writer = _MP_CONTEXT.Pipe(duplex=False)
        if (v2 := params.get("v2")) is not None:
            from aetherscan.data_generation_v2 import (  # noqa: PLC0415
                init_v2_worker,
                spooled_background_pool,
            )

            if v2.workers > 1:
                # A path, not the pool: large initializer arguments make a spawn-started
                # pool start its workers one at a time (see spooled_background_pool).
                spool = pool_files.enter_context(spooled_background_pool(v2.background))
                pool = _MP_CONTEXT.Pool(
                    processes=v2.workers,
                    initializer=_init_producer_worker,
                    initargs=(alive_reader, init_v2_worker, spool, log_queue),
                )
        else:
            from aetherscan.data_generation import _init_worker  # noqa: PLC0415

            pool = _MP_CONTEXT.Pool(
                processes=max(1, params["n_processes"]),
                initializer=_init_producer_worker,
                initargs=(
                    alive_reader,
                    _init_worker,
                    params["shm_name"],
                    tuple(params["background_shape"]),
                    np.dtype(params["background_dtype"]),
                    log_queue,
                ),
            )

    logger.info(f"RoundDataProducer started (PID {os.getpid()})")

    try:
        while True:
            try:
                message = request_queue.get(timeout=poll_interval)
            except queue.Empty:
                # Parent-death watch: reparenting (to init or a subreaper) changes our ppid.
                # Exit without a shutdown_ack — there is no one left to ack to.
                if os.getppid() != parent_pid:
                    logger.warning(
                        "RoundDataProducer: parent process died; terminating pool and exiting"
                    )
                    break
                continue
            if message[0] == "shutdown":
                logger.info("RoundDataProducer received shutdown request")
                result_queue.put(("shutdown_ack",))
                break
            if message[0] != "generate":
                logger.warning(f"RoundDataProducer ignoring unknown message: {message[0]!r}")
                continue

            _, round_idx, snr_base, snr_range = message[:4]
            overrides = message[4] if len(message) > 4 else {}
            n_samples = overrides.get("n_samples", params["n_samples"])
            # The override rides a shallow copy so generate_fn keeps its params-dict
            # signature; plain round requests pass `params` through untouched
            request_params = (
                params if n_samples == params["n_samples"] else {**params, "n_samples": n_samples}
            )
            dir_name = overrides.get("dir_name")
            if dir_name is None:
                paths = RoundDataPaths.for_round(params["base_dir"], round_idx)
            else:
                # Explicit-dir request (the RF dataset). paths.round_idx is pinned to 0 to
                # mirror train_random_forest's rf_paths exactly — same round_00.done name,
                # same manifest round_idx — so the parent's validate_done_manifest accepts
                # the result no matter which side generated it. The MESSAGE round_idx is the
                # request's seed identity, not a dir index: it reaches generate_fn as
                # round_num (for the RF set the num_training_rounds+1 sentinel — the SAME
                # value train_random_forest's in-process path passes), so per-task seeds
                # derive identically and the arrays are byte-identical to in-process
                # generation. Keep in sync with train._obtain_rf_dataset.
                paths = RoundDataPaths(os.path.join(params["base_dir"], dir_name), 0)

            existing = validate_done_manifest(
                paths,
                expected_n_samples=n_samples,
                expected_array_dtype=params.get("array_dtype", "float32"),
                expected_normalization=params["normalization"],
                expected_v2=(
                    params["v2"].request(paths, snr_base, snr_range, round_idx)
                    if params.get("v2") is not None
                    else None
                ),
            )
            if existing is not None:
                logger.info(f"RoundDataProducer: reusing validated round {round_idx} data")
                result_queue.put(("done", round_idx, existing))
                continue

            try:
                logger.info(
                    f"RoundDataProducer: generating round {round_idx} data "
                    f"(SNR {snr_base}-{snr_base + snr_range})"
                )
                generation_start = time.time()
                manifest = generate_fn(
                    paths,
                    round_idx,
                    snr_base,
                    snr_range,
                    pool,
                    request_params,
                    lambda segment, _r=round_idx: result_queue.put(("stats", _r, segment)),
                    lambda chunk, n_chunks, _r=round_idx: result_queue.put(
                        ("progress", _r, chunk, n_chunks)
                    ),
                )
                logger.info(f"RoundDataProducer: round {round_idx} data complete")
                # Timing before done: queue FIFO means the drainer records the stage span
                # before await_round() unblocks on the done message
                result_queue.put(("timing", round_idx, generation_start, time.time()))
                result_queue.put(("done", round_idx, manifest))
            except Exception:
                result_queue.put(("error", round_idx, traceback.format_exc()))
    finally:
        if pool is not None:
            # The handler above does not depend on this teardown either.
            _tear_down_pool(pool, pool_files)
        pool_files.close()


class RoundDataProducer:
    """
    Main-process handle for the background round-data generation process.

    Lifecycle: start() spawns the producer process (registered with ResourceManager for
    terminate -> join -> kill cleanup) plus a drainer thread that consumes the result queue —
    writing streamed injection stats to the DB from the main process (the DB writer queue is
    a thread queue.Queue, not process-safe) while the GPUs train. request_generation() is
    fire-and-forget; await_round() blocks until that round's done/error message arrives.
    """

    def __init__(
        self,
        *,
        base_dir: str,
        n_samples: int,
        shm_name: str | None,
        background_shape: tuple,
        background_dtype: str,
        n_processes: int,
        width_bin: int,
        num_observations: int,
        time_bins: int,
        chunk_size: int,
        task_size: int,
        freq_resolution: float,
        time_resolution: float,
        db,
        tag: str,
        seed: int | None = None,
        array_dtype: str = "float32",
        normalization: str,
        v2=None,
    ):
        self._params = {
            "base_dir": base_dir,
            "n_samples": n_samples,
            "shm_name": shm_name,
            "background_shape": tuple(background_shape),
            "background_dtype": str(background_dtype),
            "n_processes": n_processes,
            "width_bin": width_bin,
            "num_observations": num_observations,
            "time_bins": time_bins,
            "chunk_size": chunk_size,
            "task_size": task_size,
            "freq_resolution": freq_resolution,
            "time_resolution": time_resolution,
            # Pipeline root seed (config.reproducibility.seed) — crosses the spawn boundary with the
            # rest of the params so producer-generated rounds derive the same per-round
            # streams as in-process generation. None = OS entropy
            "seed": seed,
            # On-disk dtype for the cadence arrays (config.training.round_array_dtype)
            "array_dtype": str(array_dtype),
            "normalization": normalization,
            "v2": v2,
        }
        self._db = db
        self._tag = tag
        # Queues come from the spawn context so they can cross the spawn pickling boundary
        # (mixing contexts raises "A SemLock created in a fork context is being shared with a
        # process in a spawn context" — which also rules out handing the child the Logger
        # singleton's fork-context queue directly; see the relay in start())
        with block_shutdown_retry_for_children():
            self._request_queue: multiprocessing.Queue = _MP_CONTEXT.Queue()
            self._result_queue: multiprocessing.Queue = _MP_CONTEXT.Queue()
            self._producer_log_queue: multiprocessing.Queue = _MP_CONTEXT.Queue()
        self._log_relay: QueueListener | None = None
        self._process: multiprocessing.Process | None = None
        self._identity: tuple[str, int] | None = None
        self._drainer: threading.Thread | None = None
        self._drainer_done = False
        self._results: dict[int, tuple[str, object]] = {}
        # Per-request stage-name overrides for the drainer's timing handler (main-side
        # only, never crosses the queue): non-round requests like the RF dataset record
        # their span under the right stage subtree instead of a nonexistent round_XX
        self._stage_names: dict[int, str] = {}
        self._condition = threading.Condition()
        self._pidfile = os.path.join(base_dir, _PRODUCER_PIDFILE)

    def start(self) -> None:
        """Spawn the producer process and the main-side result drainer thread."""
        # A spawned child has no inherited Logger singleton, and the singleton's fork-context
        # queue can't cross the spawn boundary — so the producer tree logs into its own
        # spawn-context queue, and this main-side QueueListener relays each record into the
        # main process's root handlers (i.e. into the normal file/console/Slack pipeline).
        self._log_relay = QueueListener(
            self._producer_log_queue,
            *logging.getLogger().handlers,
            respect_handler_level=False,
        )
        self._log_relay.start()

        self._process = _MP_CONTEXT.Process(
            target=_producer_main,
            args=(
                self._request_queue,
                self._result_queue,
                self._params,
                None,
                self._producer_log_queue,
                # This process's real PID, not the child's getppid(): if the parent dies
                # before the child captures its ppid, the child would capture the reaper's
                # PID and its parent-death watch could never fire.
                os.getpid(),
            ),
            name="RoundDataProducer",
        )

        # The spawned child re-imports the aetherscan module chain, which includes TF; blank
        # out GPU visibility for the child's entire process tree so nothing in the producer
        # can ever initialize CUDA (generation is pure CPU).
        # NOTE: another thread reading os.environ during this brief window would see the
        # blanked value — intentionally acceptable ONLY because the parent's TF read the var
        # once at its own GPU init (long before this point) and nothing else in the pipeline
        # spawns GPU-visible subprocesses concurrently with training startup.
        original_cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        try:
            with block_shutdown_retry_for_children():
                self._process.start()
        finally:
            if original_cuda_visible is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = original_cuda_visible

        # Record the producer for post-mortem discovery: the orphan left by an ungraceful
        # main-process death has a bare spawn_main argv that utils/kill_pipeline.sh's pattern
        # can't attribute to Aetherscan, so the kill script reads the pidfile instead, and the
        # next run's reap_stale_producer the record. Both are removed on graceful shutdown.
        with contextlib.suppress(OSError):
            os.makedirs(self._params["base_dir"], exist_ok=True)
        # Each on its own: a record that cannot be written must not cost the pidfile.
        # Who the producer is, for shutdown(): a PID with its start time names one process.
        try:
            self._identity = process_identity(self._process.pid)
        except (OSError, psutil.Error, ValueError, IndexError):
            self._identity = None
        try:
            _write_producer_record(self._params["base_dir"], self._process.pid)
        except OSError as e:
            logger.warning(f"Failed to write the producer record next to {self._pidfile}: {e}")
        try:
            with open(self._pidfile, "w") as f:
                f.write(str(self._process.pid))
        except OSError as e:
            logger.warning(f"Failed to write producer pidfile {self._pidfile}: {e}")

        manager = get_manager()
        if manager is not None:
            manager.register_process(self._process, name="RoundDataProducer")

        self._drainer = threading.Thread(
            target=self._drain_results, name="RoundDataDrainer", daemon=True
        )
        self._drainer.start()
        logger.info(f"RoundDataProducer process started (PID {self._process.pid})")

    def request_generation(
        self,
        round_idx: int,
        snr_base: float,
        snr_range: float,
        *,
        dir_name: str | None = None,
        n_samples: int | None = None,
        stage_name: str | None = None,
    ) -> None:
        """Queue one generation request (non-blocking). Plain requests generate 1-based
        round `round_idx`; `dir_name`/`n_samples` override the output dir and sample count
        (the RF dataset — `round_idx` then carries the request's seed-identity round_num,
        see _producer_main). `stage_name` renames the timing span the drainer records to
        "{stage_name}.data_generation" (absolute; default round_stage_name(round_idx))."""
        if stage_name is not None:
            self._stage_names[round_idx] = stage_name
        target = f"'{dir_name}' dataset" if dir_name is not None else f"round {round_idx} data"
        logger.info(f"Requesting background generation of {target}")
        overrides: dict = {}
        if dir_name is not None:
            overrides["dir_name"] = dir_name
        if n_samples is not None:
            overrides["n_samples"] = n_samples
        if overrides:
            self._request_queue.put(("generate", round_idx, snr_base, snr_range, overrides))
        else:
            # Plain round requests keep the historical 4-tuple shape
            self._request_queue.put(("generate", round_idx, snr_base, snr_range))

    def await_round(self, round_idx: int) -> dict:
        """
        Block until round `round_idx`'s done/error message arrives; return the manifest on
        success, raise RuntimeError (carrying the producer traceback) on generation failure
        or if the producer died without answering.
        """
        # This wait's own handle: shutdown() clears self._process, and the wait must still
        # be able to see that the producer is gone.
        process = self._process
        dead_since = None
        while True:
            with self._condition:
                if round_idx in self._results:
                    kind, payload = self._results[round_idx]
                    break
                if self._drainer_done:
                    raise RuntimeError(
                        f"RoundDataProducer exited before producing round {round_idx} data"
                    )
                # The drainer notices a dead producer when its queue is empty. A producer
                # that died in the middle of writing a message leaves part of a frame
                # instead, and the drainer in a read that never completes (#537): give it
                # time for what was written whole, then stop waiting. Only here, after the
                # look at the results above, so that a result that has just arrived wins.
                if process is not None and not process.is_alive():
                    dead_since = dead_since or time.monotonic()
                    if time.monotonic() - dead_since > _DEAD_PRODUCER_GRACE_S:
                        raise RuntimeError(
                            f"RoundDataProducer died before producing round {round_idx} data"
                        )
                # NOTE: the drainer's notify_all() wakes this immediately on done/error; the
                # 1 s timeout is not a polling latency, just a liveness re-check so a drainer
                # that died without notifying can't strand this wait forever
                self._condition.wait(timeout=1.0)

        if kind == "db_error":
            raise payload
        if kind == "error":
            raise RuntimeError(f"Round {round_idx} data generation failed in producer:\n{payload}")
        return payload

    def shutdown(self, timeout: float = 10.0) -> None:
        """Request a graceful producer exit, escalating to terminate and then kill (through
        the manager's ManagedProcess when there is one) if the producer doesn't wind down in
        time (e.g. mid-generation). Without a manager each of the three steps waits up to
        `timeout`."""
        if self._process is None:
            return

        with contextlib.suppress(Exception):
            self._request_queue.put(("shutdown",))
        self._process.join(timeout)
        # Whether it ended by itself: if not, the signal that ends it below is this method's.
        reacted = not self._process.is_alive()

        manager = get_manager()
        if manager is not None:
            # No-op join if already exited; terminate -> join -> kill escalation otherwise.
            manager.close_process(self._process)
        elif self._process.is_alive():
            # The same escalation as the manager's. A producer that does not act on SIGTERM
            # (stopped, or stuck) cannot end its workers, and one that is stopped itself
            # cannot run its watch: they go first, while the producer still identifies them.
            self._process.terminate()
            self._process.join(timeout)
            if self._process.is_alive():
                if self._kill_children():
                    self._process.kill()
                    self._process.join(timeout)
                else:
                    # Killing it now would orphan whatever it still holds, and its files
                    # would go: it stays, with its files, for the next start or the kill
                    # script.
                    logger.error(
                        "RoundDataProducer does not react and its children could not be "
                        "inspected; it is left running"
                    )

        if self._drainer is not None:
            self._drainer.join(timeout=timeout)
        if self._log_relay is not None:
            if not stop_listener_within(self._log_relay, timeout):
                logger.warning("RoundDataProducer's log relay did not stop; it is abandoned")
            self._log_relay = None
        survived = self._process.is_alive()
        exitcode = None if survived else self._process.exitcode
        self._process = None
        if survived:
            # It is still there: the kill had no effect, or it was not killed. The pidfile and
            # the record stay, so that the next start (of this process or another) still
            # knows of it.
            logger.error("RoundDataProducer did not stop; its pidfile and record are kept")
            return
        # Graceful shutdown: the pidfile and the record only exist to mark an orphan candidate.
        for path in (self._pidfile, os.path.join(self._params["base_dir"], _PRODUCER_RECORD)):
            with contextlib.suppress(OSError):
                os.remove(path)
        if exitcode not in (0, None) and (reacted or exitcode > 0):
            # The producer cannot say so itself: nothing on its way out may touch the log
            # queue. 1 is what its own teardown deadline leaves behind (#524). A signal
            # that this method sent itself, in an escalation, is no news; one that it did
            # not send is.
            logger.warning(
                f"RoundDataProducer ended with exit status {exitcode} (1: it failed or "
                f"abandoned its own pool teardown; negative: ended by that signal)"
            )
        logger.info("RoundDataProducer shut down")

    def _kill_children(self) -> bool:
        """Kill the descendants of the producer that start() recorded, and of no other process:
        the handle is tied to the PID and its start time (see _exact_process), so a PID that
        has changed hands by now yields nothing. True if the sweep was carried out: the
        producer was identified, its descendants were listed, and each was killed or already
        gone."""
        if self._identity is None:
            return False
        try:
            producer = _exact_process(self._process.pid, self._identity[1])
            if producer is None:
                return False
            for child in _children(producer, self._identity[1]):
                with contextlib.suppress(psutil.NoSuchProcess):
                    child.kill()
        except (psutil.Error, OSError, ValueError, IndexError):
            return False
        return True

    def _handle_message(self, message: tuple) -> None:
        """Dispatch one producer message (runs on the drainer thread)."""
        kind = message[0]
        if kind == "stats":
            # Deferred import: keep round_data importable without the setigen stack.
            from aetherscan.data_generation import write_segment_stats  # noqa: PLC0415
            from aetherscan.db.db import DatabaseWriteError  # noqa: PLC0415

            _, round_idx, segment = message
            try:
                write_segment_stats(self._db, self._tag, segment)
            except DatabaseWriteError as error:
                with self._condition:
                    self._results[round_idx] = ("db_error", error)
                    self._condition.notify_all()
        elif kind == "progress":
            _, round_idx, chunk, n_chunks = message
            logger.info(f"Round {round_idx} data generation: chunk {chunk}/{n_chunks} complete")
        elif kind == "timing":
            # The producer's generation wall-clock span, recorded from this (main) process
            # because the DB writer queue is thread-only
            _, round_idx, start_ts, end_ts = message
            stage = self._stage_names.get(round_idx) or round_stage_name(round_idx)
            record_stage(
                f"{stage}.data_generation",
                start_ts,
                end_ts,
                tag=self._tag,
                metadata={"source": "producer"},
            )
        elif kind in ("done", "error"):
            _, round_idx, payload = message
            with self._condition:
                if self._results.get(round_idx, (None, None))[0] != "db_error":
                    self._results[round_idx] = (kind, payload)
                self._condition.notify_all()
        else:
            logger.warning(f"RoundDataDrainer ignoring unknown message: {kind!r}")

    def _drain_results(self) -> None:
        """Drainer thread body: consume producer messages until shutdown-ack or producer death,
        then sweep any messages still buffered in the queue. A failure handling one message
        (e.g. a DB hiccup on a stats write) must not kill the drainer — done/error messages
        for in-flight rounds still need to unblock await_round()."""

        def _handle_safely(message: tuple) -> None:
            try:
                self._handle_message(message)
            except Exception as e:
                logger.error(f"RoundDataDrainer failed to handle {message[0]!r} message: {e}")

        while True:
            try:
                message = self._result_queue.get(timeout=1.0)
            except queue.Empty:
                if self._process is None or not self._process.is_alive():
                    break
                continue
            if message[0] == "shutdown_ack":
                break
            _handle_safely(message)

        # Final sweep: the producer may have exited with messages still in the pipe.
        while True:
            try:
                message = self._result_queue.get_nowait()
            except queue.Empty:
                break
            if message[0] != "shutdown_ack":
                _handle_safely(message)

        with self._condition:
            self._drainer_done = True
            self._condition.notify_all()
