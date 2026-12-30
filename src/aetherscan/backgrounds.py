"""Compile raw training background stamps with cadence-level provenance."""

from __future__ import annotations

import csv
import fcntl
import hashlib
import json
import logging
import math
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
from bisect import bisect_right
from collections import Counter, defaultdict, deque
from collections.abc import Iterable, Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager, suppress
from multiprocessing.connection import Connection
from pathlib import Path
from tempfile import TemporaryFile
from threading import current_thread, main_thread
from time import monotonic
from typing import TYPE_CHECKING

import numpy as np

from aetherscan.config import get_config, init_config
from aetherscan.pfb import ensure_pfb_response, equalize_passband

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)

TOOL_VERSION = 4
_CADENCE_OBSERVATIONS = 6
_PLATE_CHECKS = (
    "finite",
    "non_negative",
    "no_zero_observation",
    "noise_std",
    "start_times",
    "tsamp",
    "foff",
)
DEFAULT_FRACTIONS = {
    "train": 0.70,
    "validation": 0.15,
    "test": 0.15,
}
_ON = slice(0, None, 2)  # ABACAD
_FIELDS = [
    "plate_id",
    "source_id",
    "partition_group",
    "partition_stratum",
    "target",
    "session",
    "band",
    "cadence_id",
    "catalog_frequency",
    "h5_paths",
    "coarse_channel",
    "start_fine_channel",
    "centre_frequency_mhz",
    "foff_hz",
    "tsamp_s",
    "observation_start_mjd",
    "rows_available",
    "category",
    "hit_window_start",
    "hit_observation",
    "k2_windows",
    "max_k2_on",
    "max_k2_all",
    "noise_std",
    "covers_dc",
    "near_edge",
]
_READ_FAILURES = {"read_timeout", "read_error", "reader_crashed"}
_CATALOG_FIELDS = ("target", "session", "band", "cadence_id", "catalog_frequency")
_CATALOG_COLUMNS = {"Target", "Session", "Band", "Cadence ID", "Frequency"}


def _digest(*values) -> str:
    return hashlib.sha256(json.dumps(values, separators=(",", ":")).encode()).hexdigest()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def assign_partitions(
    metadata: pd.DataFrame | Iterable[Mapping[str, str]],
    fractions: Mapping[str, float] | None = None,
    salt: int | str = 0,
) -> tuple[dict[str, str], dict]:
    """Assign metadata's partition groups and summarize realised group, cadence and plate counts."""
    fractions = DEFAULT_FRACTIONS if fractions is None else fractions
    if (
        not fractions
        or any(not math.isfinite(value) or value < 0 for value in fractions.values())
        or not math.isclose(math.fsum(fractions.values()), 1.0, abs_tol=1e-12, rel_tol=0)
    ):
        raise ValueError("Partition fractions must be finite, nonnegative, and sum to 1")
    names = sorted(name for name, fraction in fractions.items() if fraction)
    donor = max(names, key=fractions.__getitem__)
    cuts = [math.fsum(fractions[name] for name in names[:i]) for i in range(1, len(names))]
    if hasattr(metadata, "columns"):
        rows = zip(
            metadata["partition_group"],
            metadata["partition_stratum"],
            metadata["source_id"],
            strict=True,
        )
    else:
        rows = (
            (row["partition_group"], row["partition_stratum"], row["source_id"]) for row in metadata
        )
    plates = Counter(rows)
    cadence_counts = defaultdict(Counter)
    for group, stratum, _ in plates:
        cadence_counts[group][stratum] += 1

    hashes = {group: int(_digest(salt, group), 16) for group in cadence_counts}
    assignments = {
        group: names[bisect_right(cuts, (value >> 203) / 2**53)] for group, value in hashes.items()
    }
    strata = defaultdict(list)
    for group, per_stratum in cadence_counts.items():
        home = min(per_stratum, key=lambda stratum: (-per_stratum[stratum], stratum))
        strata[home].append(group)
    repairs = []
    for stratum, groups in sorted(strata.items()):
        if len(groups) < len(names):
            continue
        counts = Counter(assignments[group] for group in groups)
        for name in names:
            if counts[name]:
                continue
            # With at least as many groups as partitions, an empty partition means another
            # holds two or more, so the source never gives up its last group.
            source = max(names, key=lambda partition: (counts[partition], partition == donor))
            group = min((g for g in groups if assignments[g] == source), key=hashes.get)
            assignments[group] = name
            counts[source] -= 1
            counts[name] += 1
            repairs.append({"group": group, "stratum": stratum, "partition": name})

    overall = {name: Counter() for name in fractions}
    per_stratum = defaultdict(lambda: {name: Counter() for name in fractions})
    for stratum, groups in strata.items():
        for group in groups:
            name = assignments[group]
            overall[name]["groups"] += 1
            per_stratum[stratum][name]["groups"] += 1
    for (group, stratum, _), count in plates.items():
        name = assignments[group]
        for totals in (overall, per_stratum[stratum]):
            totals[name].update(cadences=1, plates=count)

    def summary(totals):
        units = ("groups", "cadences", "plates")
        sizes = {unit: sum(count[unit] for count in totals.values()) for unit in units}
        return {
            name: {
                **{unit: count[unit] for unit in units},
                **{
                    f"{unit}_fraction": count[unit] / sizes[unit] if sizes[unit] else 0
                    for unit in units
                },
            }
            for name, count in totals.items()
        }

    by_stratum = {stratum: summary(totals) for stratum, totals in sorted(per_stratum.items())}
    for stratum, totals in by_stratum.items():
        for name, count in totals.items():
            realised, target = count["plates_fraction"], fractions[name]
            if realised < target / 2 or realised > 2 * target:
                logger.warning(
                    f"{stratum}: {name} plate fraction {realised:.1%} (target {target:.1%})"
                )
    return assignments, {"overall": summary(overall), "strata": by_stratum, "repairs": repairs}


def _h5_reader(fd: int) -> None:
    """Serve one isolated HDF5 read at a time on a private local pipe."""
    import h5py  # noqa: PLC0415
    import hdf5plugin  # noqa: F401, PLC0415  # Register the bitshuffle codec.

    # An abandoned read may finish after the compiler has closed its end of the pipe.
    with Connection(fd) as conn, suppress(OSError):
        conn.send(None)
        while True:
            try:
                path, selection = conn.recv()
            except EOFError:
                return
            try:
                with h5py.File(path, "r") as hf:
                    data = hf.get("data")
                    if not isinstance(data, h5py.Dataset):
                        reply = ("invalid_observation", f"{path} has no 'data' dataset")
                    elif data.ndim != 3 or data.shape[1] == 0:
                        reply = (
                            "invalid_observation",
                            f"{path}: data has shape {data.shape}; expected "
                            "(time, polarization, frequency) with at least one polarization",
                        )
                    elif selection is None:
                        reply = (None, (path, dict(data.attrs), data.shape))
                    else:
                        time_bins, lo, hi = selection
                        reply = (None, data[:time_bins, 0, lo:hi])
            except OSError as exc:
                reply = ("read_error", str(exc))
            except (ValueError, IndexError, TypeError) as exc:
                reply = ("invalid_observation", f"{path}: {exc}")
            conn.send(reply)
            del reply


class _ReadError(Exception):
    def __init__(self, reason: str, detail: str, path: str | None = None):
        super().__init__(detail)
        self.reason = reason
        self.path = path


@contextmanager
def _reader_process(timeout, skip_error):
    # A subprocess can be abandoned even while the filesystem is stalled in HDF5.
    parent, child = socket.socketpair()
    with parent, child, Connection(parent.detach()) as conn:
        fd = child.fileno()
        command = (
            "import sys; sys.path.insert(0, sys.argv[1]); "
            "from aetherscan.backgrounds import _h5_reader; _h5_reader(int(sys.argv[2]))"
        )
        try:
            proc = subprocess.Popen(
                [sys.executable, "-c", command, str(Path(__file__).resolve().parents[1]), str(fd)],
                pass_fds=(fd,),
                start_new_session=True,
            )
        except OSError as exc:
            raise _ReadError("reader_crashed", str(exc)) from exc
        child.close()
        try:
            if not conn.poll(60):
                raise _ReadError("reader_crashed", "HDF5 reader did not start")
            conn.recv()  # Imports are outside the per-read deadline.

            def read(path, selection):
                conn.send((path, selection))
                if not conn.poll(timeout):
                    raise _ReadError("read_timeout", f"HDF5 read timed out for slice {selection}")
                reason, payload = conn.recv()
                if reason == "read_error":
                    raise _ReadError(reason, payload)
                if reason is not None:
                    raise skip_error(reason, payload)
                return payload

            yield read
        finally:
            conn.close()
            # The kernel may delay termination even after SIGKILL.
            with suppress(subprocess.TimeoutExpired):
                proc.kill()
                proc.wait(timeout=0.2)


@contextmanager
def _observation_reader(args, skip_error):
    with ExitStack() as stack:
        reader = None

        def read(path, selection=None):
            nonlocal reader
            for attempt in range(args["read_retries"] + 1):
                try:
                    if reader is None:
                        reader = stack.enter_context(
                            _reader_process(args["read_timeout_s"], skip_error)
                        )
                    return reader(path, selection)
                except _ReadError as exc:
                    reason, detail = exc.reason, str(exc)
                except (EOFError, OSError) as exc:
                    reason, detail = (
                        "reader_crashed",
                        str(exc) or "reader closed before sending a reply",
                    )
                stack.close()
                reader = None
                if attempt == args["read_retries"]:
                    raise _ReadError(reason, detail, path)
                logger.warning(
                    f"HDF5 read attempt {attempt + 1}/{args['read_retries'] + 1} for {path} "
                    f"failed ({reason}): {detail}; restarting the reader"
                )

        yield read


def _seeded_rng(seed: int, *key) -> np.random.Generator:
    return np.random.default_rng(int(_digest(seed, *key), 16))


def _hit_starts(k2, base, nchans, stamp_width, step, limit, threshold, random_starts, rng):
    windows = np.flatnonzero(k2 > threshold)
    starts = base + windows * step - stamp_width // 2
    valid = (starts >= 0) & (starts + stamp_width <= nchans)
    windows, starts = windows[valid], starts[valid]
    if limit == 0 or not windows.size:
        return []
    scores = np.log(k2[windows])
    cuts = np.linspace(scores.min(), scores.max(), limit + 1)[1:-1]
    strata = np.searchsorted(cuts, scores)
    buckets = [
        list(rng.permutation(np.flatnonzero(strata == i)))
        for i in rng.permutation(np.unique(strata))
    ]
    selected = []
    while buckets and len(selected) < limit:
        for bucket in buckets:
            while bucket:
                index = bucket.pop()
                start = int(starts[index])
                if start not in random_starts and all(
                    abs(start - other) >= stamp_width for other, _ in selected
                ):
                    selected.append((start, int(windows[index])))
                    break
            if len(selected) == limit:
                break
        buckets = [bucket for bucket in buckets if bucket]
    return sorted(selected)


def _read_stamp(read, paths, raw, start, stop, base, time_bins):
    end = base + raw[0].shape[1]
    lo, hi = max(base, start), min(end, stop)
    stamp = np.empty((len(paths), time_bins, stop - start), dtype=np.float32)
    for i, (path, channel) in enumerate(zip(paths, raw, strict=True)):
        stamp[i, :, lo - start : hi - start] = channel[:, lo - base : hi - base]
        if start < lo:
            stamp[i, :, : lo - start] = read(path, (time_bins, start, lo))
        if hi < stop:
            stamp[i, :, hi - start :] = read(path, (time_bins, hi, stop))
    return stamp


def _finite_or_none(value):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def _plate_noise(stamp: np.ndarray) -> tuple[str | None, list[float]]:
    """Return why a plate is unusable (None when it is usable) and its noise per observation."""
    from aetherscan.signal_model import robust_noise_std  # noqa: PLC0415

    noise = []
    for observation in stamp:
        if not np.isfinite(observation).all():
            return "finite", []
        if observation.min() < 0:
            return "non_negative", []
        if observation.max() == 0:
            return "no_zero_observation", []
        std = robust_noise_std(observation)
        if not math.isfinite(std) or std <= 0:
            return "noise_std", []
        noise.append(std)
    return None, noise


def _observation_starts(observations):
    from aetherscan.preprocessing import CadenceSkipError  # noqa: PLC0415

    starts = []
    previous_path, previous_end = "", -math.inf
    for path, header, shape in observations:
        start = _finite_or_none(header.get("tstart"))
        if start is None:
            raise CadenceSkipError(
                "invalid_observation", f"{path}: tstart is missing or not finite"
            )
        tsamp = _finite_or_none(header.get("tsamp"))
        if tsamp is None or tsamp <= 0:
            raise CadenceSkipError(
                "invalid_observation", f"{path}: tsamp must be finite and positive"
            )
        if starts and start <= starts[-1]:
            raise CadenceSkipError(
                "invalid_observation",
                f"{path}: tstart is not strictly increasing after {previous_path} "
                f"(start MJD {start}, previous end MJD {previous_end})",
            )
        # NOTE: comparing with the predecessor alone is complete. Starts strictly increase and
        # every start is at or after its predecessor's end, so by induction every start is at
        # or after every earlier end.
        if start < previous_end:
            raise CadenceSkipError(
                "invalid_observation",
                f"{path}: observation overlaps {previous_path}: "
                f"start MJD {start} is before end MJD {previous_end}",
            )
        starts.append(start)
        previous_path = path
        previous_end = start + shape[0] * tsamp / 86400
    return starts


def _channel_stamps(read, paths, coarse, geometry, response, settings, args, rng):
    # Import only when compiling. The preprocessing module also houses runtime services.
    from aetherscan import preprocessing as prep  # noqa: PLC0415

    width = geometry.coarse_channel_width
    stamp_width = settings["stamp_width"]
    time_bins, window, step = (settings[key] for key in ("time_bins", "window", "step"))
    base = coarse * width
    raw = []
    statistics = []
    for path in paths:
        channel = read(path, (time_bins, base, base + width))
        raw.append(channel)
        corrected = channel.copy()
        prep._remove_dc_spike(corrected, width, 1)
        if response is None:
            flattened = prep._spline_flatten_bandpass(corrected, settings["spline_order"])
        else:
            flattened = equalize_passband(corrected, response)
        statistics.append(prep._sliding_normality_k2(flattened, window, step))
        del corrected, flattened

    k2 = np.asarray(statistics)
    k2[~np.isfinite(k2)] = -np.inf
    on_max = k2[_ON].max(axis=0)
    all_max = k2.max(axis=0)
    half = stamp_width // 2
    centers = rng.choice(width, min(width, args["random_per_channel"]), replace=False) + base
    random_starts = {
        int(center) - half
        for center in centers
        if center - half >= 0 and center - half + stamp_width <= geometry.nchans
    }
    hits = _hit_starts(
        on_max,
        base,
        geometry.nchans,
        stamp_width,
        step,
        args["hits_per_channel"],
        args["hit_threshold"],
        random_starts,
        rng,
    )
    samples = [(start, None) for start in sorted(random_starts)] + hits
    for start, hit in samples:
        stop = start + stamp_width
        lo = max(0, (start - base + step - 1) // step)
        hi = max(lo, min(len(on_max), (stop - base - window) // step + 1))
        stamp = _read_stamp(read, paths, raw, start, stop, base, time_bins)
        # Include DC bins of any full coarse channel that the stamp overlaps.
        dc_bins = (
            i * width + width // 2
            for i in range(start // width, min(geometry.n_coarse_channels, (stop - 1) // width + 1))
        )
        yield (
            stamp,
            {
                "coarse_channel": coarse,
                "start_fine_channel": start,
                "centre_frequency_mhz": geometry.fch1 + (start + half) * geometry.foff,
                "category": "random" if hit is None else "hit",
                "hit_window_start": None if hit is None else base + hit * step,
                "hit_observation": None if hit is None else 2 * int(k2[_ON, hit].argmax()),
                "k2_windows": hi - lo,
                "max_k2_on": _finite_or_none(on_max[lo:hi].max(initial=-np.inf)),
                "max_k2_all": _finite_or_none(all_max[lo:hi].max(initial=-np.inf)),
                "covers_dc": any(start <= dc < stop or start <= dc - 1 < stop for dc in dc_bins),
                "near_edge": min(start - base, base + width - stop) <= 0.05 * width,
            },
        )


def _normalized_target(name):
    if name is None:
        return ""
    if isinstance(name, bytes):
        name = name.decode("utf-8", errors="replace")
    return re.sub(r"[\s_-]+", "", str(name)).casefold()


def _absolute_h5(path, input_base):
    return os.path.normpath(os.path.join(input_base, path))


def _compile_cadence(paths, metadata, args, settings, scratch):
    from aetherscan.preprocessing import (  # noqa: PLC0415
        CadenceSkipError,
        log_cadence_geometry,
        resolve_cadence_geometry,
    )

    source_id = metadata["source_id"]
    stem = f"backgrounds_{source_id}"
    csv_path = scratch / f"{stem}.csv"
    npy_path = scratch / f"{stem}.npy"
    counts = {"random": 0, "hit": 0}
    rejected_plates = Counter()
    time_bins, stamp_width = settings["time_bins"], settings["stamp_width"]
    matched = set()
    excluded_targets = set(args["excluded_targets"])
    try:
        with (
            TemporaryFile(dir=scratch) as raw,
            _observation_reader(args, CadenceSkipError) as read,
        ):
            observations = []
            for path in paths:
                observation = read(path)
                observations.append(observation)
                if excluded_targets:
                    name = _normalized_target(observation[1].get("source_name"))
                    if name in excluded_targets:
                        matched.add(name)
            if matched:
                raise CadenceSkipError(
                    "excluded_target", f"header source_name matches {sorted(matched)}"
                )
            starts = _observation_starts(observations)
            try:
                geometry = resolve_cadence_geometry(
                    observations,
                    time_bins=time_bins,
                    bandwidth_mhz=settings["bandwidth_mhz"],
                    width_override=settings["width_override"],
                )
            except CadenceSkipError:
                raise
            except (ValueError, TypeError, OverflowError) as exc:
                raise CadenceSkipError("preprocessing_error", str(exc)) from exc
            foff_hz = geometry.foff * 1e6
            if not math.isfinite(foff_hz):
                raise CadenceSkipError(
                    "invalid_observation", f"{paths[0]}: foff is not finite in Hz"
                )
            log_cadence_geometry(f"Background {metadata['source_id']}", geometry, paths, time_bins)
            provenance = {
                **metadata,
                "h5_paths": json.dumps(paths),
                "foff_hz": foff_hz,
                "tsamp_s": geometry.tsamp,
                "observation_start_mjd": json.dumps(starts),
                "rows_available": json.dumps(geometry.rows_available),
            }
            rng = _seeded_rng(args["seed"], source_id)
            channels = rng.choice(
                geometry.n_coarse_channels,
                min(args["channels_per_cadence"], geometry.n_coarse_channels),
                replace=False,
            )
            response = None
            if settings["bandpass_method"] == "pfb" and geometry.n_coarse_channels >= 2:
                _, response = ensure_pfb_response(
                    args["pfb_cache_dir"],
                    geometry.coarse_channel_width,
                    geometry.n_coarse_channels,
                    settings["pfb_taps"],
                    verify=False,
                )
            with csv_path.open("w", newline="", encoding="utf-8") as table:
                writer = csv.DictWriter(table, _FIELDS, lineterminator="\n")
                writer.writeheader()
                for coarse in sorted(map(int, channels)):
                    for stamp, row in _channel_stamps(
                        read, paths, coarse, geometry, response, settings, args, rng
                    ):
                        reason, noise = _plate_noise(stamp)
                        if reason is not None:
                            rejected_plates[reason] += 1
                            continue
                        stamp.tofile(raw)
                        counts[row["category"]] += 1
                        writer.writerow(
                            {
                                **provenance,
                                **row,
                                "noise_std": json.dumps(noise),
                                "plate_id": _digest(source_id, row["start_fine_channel"]),
                            }
                        )
            if not sum(counts.values()):
                raise CadenceSkipError(
                    "no_stamps", f"no usable stamps; rejected_plates={dict(rejected_plates)}"
                )
            with npy_path.open("wb") as stream:
                np.lib.format.write_array_header_2_0(
                    stream,
                    {
                        "descr": np.dtype(np.float32).str,
                        "fortran_order": False,
                        "shape": (
                            sum(counts.values()),
                            _CADENCE_OBSERVATIONS,
                            time_bins,
                            stamp_width,
                        ),
                    },
                )
                raw.seek(0)
                shutil.copyfileobj(raw, stream)
    except (CadenceSkipError, _ReadError) as exc:
        csv_path.unlink(missing_ok=True)
        npy_path.unlink(missing_ok=True)
        skip = {"reason": exc.reason, "detail": str(exc)}
        if rejected_plates:
            skip["rejected_plates"] = dict(rejected_plates)
        if isinstance(exc, _ReadError):
            skip["path"] = exc.path
        return None, skip, matched
    return (
        {
            **metadata,
            "counts": counts,
            "rejected_plates": dict(rejected_plates),
            "npy": npy_path.name,
            "csv": csv_path.name,
            "sha256": {path.name: _sha256(path) for path in (npy_path, csv_path)},
        },
        None,
        matched,
    )


def _git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _fsync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_manifest(path, manifest):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    _fsync_dir(path.parent)


def _catalog_attrs(catalog, settings, input_base, args):
    partition_by, stratify_by = args["partition_by"], args["stratify_by"]
    excluded_targets, excluded_groups = set(args["excluded_targets"]), set(args["excluded_groups"])
    target_matches, group_matches = set(), set()
    columns = settings["group_by_cols"]
    path_col = settings["h5_path_col"]
    by_cadence = defaultdict(set)
    by_path = defaultdict(dict)
    resolved_paths = {}
    with catalog.open(newline="") as stream:
        reader = csv.DictReader(stream)
        missing = {*_CATALOG_COLUMNS, *columns, path_col, partition_by, stratify_by} - set(
            reader.fieldnames or ()
        )
        if missing:
            raise ValueError(f"Catalog {catalog} is missing columns: {', '.join(sorted(missing))}")
        if missing_key := _CATALOG_COLUMNS - set(columns):
            raise ValueError(
                f"Catalog {catalog} needs these columns in cadence_group_by_cols: "
                f"{', '.join(sorted(missing_key))}"
            )
        for row in reader:
            if excluded_targets:
                target = _normalized_target(row["Target"])
                if target in excluded_targets:
                    target_matches.add(target)
            partition_group = (row[partition_by] or "").strip()
            if partition_group.casefold() in excluded_groups:
                group_matches.add(partition_group.casefold())
            path = row[path_col]
            if not path or not path.strip():
                continue
            key = tuple(row[col] for col in columns)
            stratum = (row[stratify_by] or "").strip()
            if not partition_group or not stratum:
                raise ValueError(f"Empty {partition_by} or {stratify_by} for catalog path {path}")
            by_cadence[key].add((partition_group, stratum))
            absolute = _absolute_h5(path, input_base)
            if absolute not in resolved_paths:
                resolved_paths[absolute] = os.path.realpath(absolute)
            by_path[resolved_paths[absolute]].setdefault(partition_group, path)
    conflicts = []
    for path, groups in sorted(by_path.items()):
        if len(groups) > 1:
            catalog_paths = ", ".join(
                f"{alias} for {group}" for group, alias in sorted(groups.items())
            )
            conflicts.append(f"{path} (via {catalog_paths})")
    if conflicts:
        raise ValueError(
            f"Paths belong to multiple {partition_by} partition groups:\n" + "\n".join(conflicts)
        )
    for key, pairs in by_cadence.items():
        if len(pairs) != 1:
            raise ValueError(f"Cadence {key} has multiple {partition_by} or {stratify_by} values")
    return (
        {key: next(iter(pairs)) for key, pairs in by_cadence.items()},
        target_matches,
        group_matches,
    )


def _round_robin(entries, seed, band):
    groups = defaultdict(list)
    for paths, metadata in entries:
        groups[metadata["partition_group"]].append((paths, metadata))
    queues = deque(
        deque(sorted(groups[name], key=lambda item: _digest(seed, band, item[1]["source_id"])))
        for name in sorted(groups, key=lambda name: _digest(seed, band, name))
    )
    while queues:
        group = queues.popleft()
        yield group.popleft()
        if group:
            queues.append(group)


def _plan_catalog(catalog, settings, args, input_base):
    from aetherscan.preprocessing import group_observations_from_csv  # noqa: PLC0415

    columns = settings["group_by_cols"]
    attrs, target_matches, group_matches = _catalog_attrs(catalog, settings, input_base, args)
    # Keep node-stream splitting off so the compiler samples the same training cadences.
    # Whether it should take per-node streams too is an open question (#616).
    valid, flagged = group_observations_from_csv(
        str(catalog), columns, settings["h5_path_col"], expected_obs=_CADENCE_OBSERVATIONS
    )
    excluded_targets, excluded_groups = set(args["excluded_targets"]), set(args["excluded_groups"])
    excluded_sources = {}
    entries = []
    for group in [*valid, *flagged]:
        key = dict(zip(columns, group.key, strict=True))
        paths = [_absolute_h5(path, input_base) for path in group.h5_paths]
        partition_group, stratum = attrs[group.key]
        metadata = {
            "source_id": _digest(paths),
            "partition_group": partition_group,
            "partition_stratum": stratum,
            "target": key["Target"],
            "session": key["Session"],
            "band": key["Band"],
            "cadence_id": key["Cadence ID"],
            "catalog_frequency": key["Frequency"],
        }
        entries.append((paths, metadata, group.is_valid))
        target, group_name = _normalized_target(key["Target"]), partition_group.casefold()
        if target in excluded_targets:
            excluded_sources[metadata["source_id"]] = (
                "excluded_target",
                f"catalog target {key['Target']} matches",
            )
        if group_name in excluded_groups:
            excluded_sources.setdefault(
                metadata["source_id"],
                ("excluded_group", f"partition group {partition_group} matches"),
            )

    candidates = defaultdict(list)
    skipped, seen = [], set()
    for paths, metadata, valid in entries:
        source = metadata["source_id"]
        duplicate = source in seen
        seen.add(source)
        if duplicate:
            reason = ("duplicate_source", "ordered observation paths already occur in catalog")
        elif source in excluded_sources:
            reason = excluded_sources[source]
        elif not valid:
            reason = (
                "observation_count",
                f"expected {_CADENCE_OBSERVATIONS} observations, found {len(paths)}",
            )
        else:
            candidates[metadata["band"]].append((paths, metadata))
            continue
        skipped.append({**metadata, "reason": reason[0], "detail": reason[1]})
    plan = {
        band: list(_round_robin(entries, args["seed"], band))
        for band, entries in sorted(candidates.items())
    }
    return plan, skipped, target_matches, group_matches


def _check_shard(out_dir, shard):
    for name, digest in shard["sha256"].items():
        try:
            if _sha256(out_dir / name) == digest:
                continue
            detail = "SHA-256 mismatch"
        except OSError as exc:
            detail = str(exc)
        logger.warning(f"Recompiling shard {shard['source_id']}: {name}: {detail}")
        return False
    return True


def _publish_shard(shard, scratch, out_dir):
    for name in shard["sha256"]:
        with (scratch / name).open("r+b") as stream:
            os.fsync(stream.fileno())
    _fsync_dir(scratch)
    for name in shard["sha256"]:
        (scratch / name).replace(out_dir / name)
    _fsync_dir(out_dir)


def _count_shard(manifest, shard):
    totals = manifest["counts"].setdefault(shard["band"], {"random": 0, "hit": 0})
    for category, count in shard["counts"].items():
        totals[category] += count
    _count_rejections(manifest, shard)


def _count_rejections(manifest, outcome):
    totals = manifest["rejected_plates"]
    for reason, count in outcome.get("rejected_plates", {}).items():
        totals[reason] = totals.get(reason, 0) + count


def _record_skips(manifest, skips):
    manifest["skipped"].extend(skips)
    for skip in skips:
        _count_rejections(manifest, skip)


def _report_exclusions(manifest, args):
    matched_targets = set(manifest["matched_targets"])
    matched_groups = set(manifest.get("matched_groups", []))
    manifest["unmatched_exclusions"] = {
        "targets": sorted(
            name
            for name in args["target_entries"]
            if _normalized_target(name) not in matched_targets
        ),
        "groups": sorted(
            name for name in args["group_entries"] if name.casefold() not in matched_groups
        ),
    }
    manifest["exclusion_match_scope"] = {
        "targets": "catalog targets and headers of cadences examined for sampling",
        "groups": "catalog partition groups",
    }
    count = manifest["cadences_examined"]
    examined = f"{count} {'cadence' if count == 1 else 'cadences'}"
    for name in manifest["unmatched_exclusions"]["targets"]:
        logger.warning(
            f"Unmatched target exclusion {name!r}: matched no catalog target and no header "
            f"among the {examined} examined for sampling"
        )
    for name in manifest["unmatched_exclusions"]["groups"]:
        logger.warning(
            f"Unmatched group exclusion {name!r}: matched no catalog partition group "
            f"({examined} examined for sampling)"
        )


def _await(futures: list[Future]) -> None:
    """Block until the futures finish, returning to the interpreter five times a second.

    Python runs a signal handler only when the main thread executes bytecode, and a thread
    parked in an untimed wait is not woken by a signal that the kernel delivers to another
    thread of the process. Without the timeout a deferred stop, and the second signal that
    ends it at once, could both wait for the cadence in flight.
    """
    while not all(future.done() for future in futures):
        wait(futures, timeout=0.2)


@contextmanager
def _checkpoint_interrupts():
    """Defer process signals until progress is safe to checkpoint."""
    interrupted_by = None

    def request_stop(signum, _frame):
        nonlocal interrupted_by
        if interrupted_by is not None:
            signal.signal(signum, signal.SIG_DFL)
            os.kill(os.getpid(), signum)
        interrupted_by = signum

    def check():
        if interrupted_by == signal.SIGINT:
            raise KeyboardInterrupt
        if interrupted_by is not None:
            raise SystemExit(128 + interrupted_by)

    with ExitStack() as stack:
        if current_thread() is main_thread():
            for signum in (signal.SIGINT, signal.SIGTERM):
                previous = signal.signal(signum, request_stop)
                stack.callback(
                    signal.signal, signum, signal.SIG_DFL if previous is None else previous
                )
        yield check


def _run_compile(catalog, out_dir, args, settings):
    manifest_path = out_dir / "manifest.json"
    content_args = (
        "cadences_per_band",
        "channels_per_cadence",
        "random_per_channel",
        "hits_per_channel",
        "hit_threshold",
        "seed",
        "partition_by",
        "stratify_by",
        "excluded_targets",
        "excluded_groups",
    )
    identity = {
        "tool_version": TOOL_VERSION,
        "plate_checks": {"version": 1, "checks": list(_PLATE_CHECKS)},
        "arguments": {key: args[key] for key in content_args},
        "settings": settings,
        "catalog_sha256": _sha256(catalog),
    }
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("tool_version", 0) < TOOL_VERSION or "plate_checks" not in manifest:
            raise ValueError(
                f"{out_dir} was written by an earlier compiler. A new output directory is needed."
            )
        if any(manifest.get(key) != value for key, value in identity.items()):
            raise ValueError(
                "Cannot resume with different content arguments, settings, catalog or version"
            )
        shards = [s for s in manifest["shards"] if _check_shard(out_dir, s)]
        damaged = len(manifest["shards"]) - len(shards)
        if damaged:
            manifest["cadences_examined"] -= damaged
            manifest.update(shards=shards, counts={}, rejected_plates={}, complete=False)
            for skip in manifest["skipped"]:
                _count_rejections(manifest, skip)
            for shard in shards:
                _count_shard(manifest, shard)
    else:
        manifest = {
            **identity,
            "complete": False,
            "counts": {},
            "rejected_plates": {},
            "skipped": [],
            "shards": [],
            "runs": [],
            "input_base": args["working_directory"],
            "matched_targets": [],
            "cadences_examined": 0,
        }
    manifest["runs"].append({**args, "git_commit": _git_commit()})
    if manifest["complete"]:
        _catalog_attrs(catalog, settings, manifest["input_base"], args)
        _report_exclusions(manifest, args)
        _write_manifest(manifest_path, manifest)
        return manifest

    plan, static_skips, target_matches, group_matches = _plan_catalog(
        catalog, settings, args, manifest["input_base"]
    )
    target_matches.update(manifest["matched_targets"])
    manifest["matched_targets"] = sorted(target_matches)
    manifest["matched_groups"] = sorted(group_matches)
    done = {
        tuple(item[field] for field in _CATALOG_FIELDS)
        for item in [*manifest["shards"], *manifest["skipped"]]
    }
    manifest["skipped"].extend(
        skip for skip in static_skips if tuple(skip[field] for field in _CATALOG_FIELDS) not in done
    )
    _write_manifest(manifest_path, manifest)

    scratch = out_dir / ".staging"
    scratch.mkdir(exist_ok=True)
    read_failures = []
    futures: list[Future] = []
    next_checkpoint = monotonic() + args["manifest_interval_s"]
    with (
        _checkpoint_interrupts() as check_interrupt,
        ThreadPoolExecutor(max_workers=args["workers"]) as executor,
    ):
        try:
            for band, entries in plan.items():
                remaining = args["cadences_per_band"] - sum(
                    s["band"] == band for s in manifest["shards"]
                )
                if remaining <= 0:
                    continue
                pending = [
                    (rank, paths, metadata)
                    for rank, (paths, metadata) in enumerate(entries)
                    if tuple(metadata[field] for field in _CATALOG_FIELDS) not in done
                ]
                cursor = 0
                while remaining and cursor < len(pending):
                    check_interrupt()
                    batch = pending[cursor : cursor + min(remaining, args["workers"])]
                    cursor += len(batch)
                    futures = [
                        executor.submit(_compile_cadence, paths, metadata, args, settings, scratch)
                        for _, paths, metadata in batch
                    ]
                    for (rank, _, metadata), future in zip(batch, futures, strict=True):
                        _await([future])
                        shard, skip, matches = future.result()
                        target_matches.update(matches)
                        manifest["matched_targets"] = sorted(target_matches)
                        if skip is not None and skip["reason"] in _READ_FAILURES:
                            read_failures.append({**metadata, **skip})
                            if len(read_failures) >= args["max_consecutive_read_failures"]:
                                raise ValueError(
                                    f"Stopped after {len(read_failures)} consecutive cadence read failures. "
                                    f"Last failure: {skip['path']}: {skip['detail']}. Resume to retry this streak."
                                )
                            check_interrupt()
                            continue
                        if skip is None:
                            _publish_shard(shard, scratch, out_dir)
                        manifest["cadences_examined"] += 1 + len(read_failures)
                        _record_skips(manifest, read_failures)
                        read_failures.clear()
                        if skip is not None:
                            _record_skips(manifest, [{**metadata, **skip}])
                        else:
                            manifest["shards"].append({**shard, "sampling_order": rank})
                            manifest["shards"].sort(key=lambda s: (s["band"], s["sampling_order"]))
                            _count_shard(manifest, shard)
                            remaining -= 1
                        if monotonic() >= next_checkpoint:
                            _write_manifest(manifest_path, manifest)
                            next_checkpoint = monotonic() + args["manifest_interval_s"]
                        check_interrupt()
            check_interrupt()
            manifest["cadences_examined"] += len(read_failures)
            _record_skips(manifest, read_failures)
            _report_exclusions(manifest, args)
            manifest["complete"] = True
        finally:
            _write_manifest(manifest_path, manifest)
            # The executor joins its threads on exit; wait for them here, where a signal
            # handler can still run.
            _await(futures)
    shutil.rmtree(scratch)
    return manifest


def compile_backgrounds(
    catalog: str | Path,
    out_dir: str | Path,
    *,
    cadences_per_band: int,
    channels_per_cadence: int,
    random_per_channel: int,
    hits_per_channel: int,
    hit_threshold: float = 512,
    exclude_targets: Iterable[str] = (),
    exclude_targets_file: str | Path | None = None,
    exclude_groups: Iterable[str] = (),
    partition_by: str = "Session",
    stratify_by: str = "Band",
    pfb_cache_dir: str | Path | None = None,
    seed: int = 0,
    workers: int = min(8, os.cpu_count() or 1),
    read_timeout_s: float = 60,
    read_retries: int = 2,
    max_consecutive_read_failures: int = 10,
    manifest_interval_s: float = 30,
) -> dict:
    """Sample a catalog and atomically register each finished cadence shard."""
    if min(cadences_per_band, channels_per_cadence, workers) < 1:
        raise ValueError("Cadences per band, channels per cadence and workers must be positive")
    if (
        min(random_per_channel, hits_per_channel, seed) < 0
        or random_per_channel + hits_per_channel == 0
    ):
        raise ValueError(
            "Counts and seed must be nonnegative with some random or hit stamps requested"
        )
    if read_retries < 0 or max_consecutive_read_failures < 1:
        raise ValueError(
            "Read retries must be nonnegative and the read failure limit must be positive"
        )
    if not math.isfinite(read_timeout_s) or read_timeout_s <= 0:
        raise ValueError("Read timeout must be finite and positive")
    if not math.isfinite(manifest_interval_s) or manifest_interval_s < 0:
        raise ValueError("Manifest interval must be finite and nonnegative")
    if not math.isfinite(hit_threshold) or hit_threshold < 0:
        raise ValueError("Hit threshold must be finite and nonnegative")

    config = get_config() or init_config()
    inference = config.inference
    if inference.cadence_expected_obs != _CADENCE_OBSERVATIONS:
        raise ValueError(
            f"The training shard format requires exactly {_CADENCE_OBSERVATIONS} observations "
            f"per cadence. inference.cadence_expected_obs is {inference.cadence_expected_obs}."
        )

    catalog, out_dir = Path(catalog).resolve(), Path(out_dir).resolve()
    names = list(exclude_targets)
    exclusion_path = Path(exclude_targets_file).resolve() if exclude_targets_file else None
    file_names = exclusion_path.read_text(encoding="utf-8").splitlines() if exclusion_path else []
    target_entries = {name.strip() for name in [*names, *file_names] if _normalized_target(name)}
    group_entries = {name.strip() for name in exclude_groups if name.strip()}
    args = {
        "catalog": str(catalog),
        "working_directory": str(Path.cwd()),
        "out_dir": str(out_dir),
        "cadences_per_band": cadences_per_band,
        "channels_per_cadence": channels_per_cadence,
        "random_per_channel": random_per_channel,
        "hits_per_channel": hits_per_channel,
        "hit_threshold": hit_threshold,
        "seed": seed,
        "workers": workers,
        "manifest_interval_s": manifest_interval_s,
        "read_timeout_s": read_timeout_s,
        "read_retries": read_retries,
        "max_consecutive_read_failures": max_consecutive_read_failures,
        "partition_by": partition_by,
        "stratify_by": stratify_by,
        "exclude_targets": names,
        "exclude_targets_file": str(exclusion_path) if exclusion_path else None,
        "target_entries": sorted(target_entries),
        "group_entries": sorted(group_entries),
        "excluded_targets": sorted({_normalized_target(name) for name in target_entries}),
        "excluded_groups": sorted({name.casefold() for name in group_entries}),
    }
    cache_dir = (
        Path(config.data_path) / "cache" / "pfb" if pfb_cache_dir is None else Path(pfb_cache_dir)
    )
    args["pfb_cache_dir"] = str(cache_dir.resolve())
    if inference.bandpass_method not in {"pfb", "spline"}:
        raise ValueError(f"Unknown bandpass method {inference.bandpass_method!r}")
    settings = {
        "group_by_cols": list(inference.cadence_group_by_cols),
        "h5_path_col": inference.cadence_h5_path_col,
        "time_bins": config.data.time_bins,
        "stamp_width": inference.stamp_width,
        "bandwidth_mhz": inference.coarse_channel_bandwidth_mhz,
        "width_override": inference.coarse_channel_width,
        "window": inference.detection_window_size,
        "step": inference.detection_step_size,
        "bandpass_method": inference.bandpass_method,
        "pfb_taps": inference.pfb_taps_per_channel,
        "spline_order": inference.spline_order,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / ".compile.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"Another compiler is writing to {out_dir}") from exc
        return _run_compile(catalog, out_dir, args, settings)


class ShardArrays:
    """The arrays of a completed compile in manifest order, each opened when it is used.

    Indexing or iterating memory-maps that shard read-only. Nothing is kept open here: a
    live map holds a file descriptor, a compile of a full catalog has more shards than a
    process may have files open (1,024 by default), and no reader needs them together.

    Every index is a fresh map (``shards[i] is shards[i]`` is false), so hold on to the one
    in use; for repeated random access keep a few open, as the generation workers do
    (``_PlateReader`` in ``data_generation_v2``). Each open THROUGH THIS OBJECT checks that
    the shard still has the number of rows it had when the compile was loaded, because rows
    are matched to the metadata table by position: a shard that was replaced by one of
    another length is refused instead of misread. Readers that open shards by path, the
    workers among them, have no such check; a compile is expected not to change while it
    is in use.

    Supports ``len()``, integer and slice indexing, and iteration. Membership and search
    are not defined for arrays.
    """

    def __init__(self, paths: Iterable[str | Path], rows: Iterable[int]) -> None:
        # Absolute, so that a result loaded from a relative directory survives a chdir.
        self._paths = tuple(Path(path).absolute() for path in paths)
        self._rows = tuple(int(count) for count in rows)
        if len(self._paths) != len(self._rows):
            raise ValueError("ShardArrays needs one row count per shard")

    def __len__(self) -> int:
        return len(self._paths)

    def __getitem__(self, index: int | slice) -> np.memmap | ShardArrays:
        if isinstance(index, slice):
            return ShardArrays(self._paths[index], self._rows[index])
        path, rows = self._paths[index], self._rows[index]
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        found = len(array)
        if found != rows:
            # Released before raising: a kept traceback would otherwise keep the map open.
            del array
            raise ValueError(
                f"Background shard {path.name} has a row count of {found} where the loaded "
                f"compile had {rows}: the directory changed while it was in use"
            )
        return array

    def __iter__(self) -> Iterator[np.memmap]:
        for index in range(len(self)):
            yield self[index]

    def __contains__(self, item: object) -> bool:
        raise TypeError("ShardArrays holds arrays: membership is not defined; compare shard paths")


def load_background_shards(out_dir: str | Path) -> tuple[ShardArrays, pd.DataFrame]:
    """Return a completed compile's arrays, opened on demand, and its concatenated CSV rows."""
    import pandas as pd  # noqa: PLC0415

    out_dir = Path(out_dir)
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    version = manifest.get("tool_version")
    if version != TOOL_VERSION:
        raise ValueError(
            f"Background directory {out_dir} has tool version {version!r}. "
            f"This loader requires tool version {TOOL_VERSION}."
        )
    if manifest.get("complete") is not True:
        count = len(manifest.get("shards", []))
        raise ValueError(
            f"Background compilation in {out_dir} is incomplete with {count} recorded "
            f"{'shard' if count == 1 else 'shards'}. "
            "Run the compiler again with the same arguments to resume."
        )
    paths, counts, tables = [], [], []
    dtype = dict.fromkeys(
        ("plate_id", "source_id", "partition_group", "partition_stratum", *_CATALOG_FIELDS),
        str,
    )
    dtype.update(hit_window_start="Int64", hit_observation="Int64")
    for shard in manifest["shards"]:
        path = out_dir / shard["npy"]
        # Opened for its length and released at once (#552): one descriptor at a time.
        rows = len(np.load(path, mmap_mode="r", allow_pickle=False))
        table = pd.read_csv(
            out_dir / shard["csv"],
            dtype=dtype,
            keep_default_na=False,
            na_values={
                "tsamp_s": [""],
                "hit_window_start": [""],
                "hit_observation": [""],
                "max_k2_on": [""],
                "max_k2_all": [""],
            },
        )
        if rows != len(table):
            raise ValueError(f"Data and metadata row counts differ for {shard['npy']}")
        paths.append(path)
        counts.append(rows)
        tables.append(table)
    metadata = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=_FIELDS)
    return ShardArrays(paths, counts), metadata
