"""Compile raw training background stamps with cadence-level provenance."""

from __future__ import annotations

import csv
import fcntl
import hashlib
import json
import logging
import math
import os
import shutil
import socket
import subprocess
import sys
import threading
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from multiprocessing.connection import Connection
from pathlib import Path
from tempfile import TemporaryFile
from typing import TYPE_CHECKING

import numpy as np

from aetherscan.config import get_config, init_config
from aetherscan.pfb import equalize_passband, gen_coarse_channel_response

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)

TOOL_VERSION = 1
DEFAULT_FRACTIONS = {
    "train": 0.70,
    "validation": 0.10,
    "selection": 0.05,
    "calibration": 0.05,
    "test": 0.10,
}
_ON = slice(0, None, 2)  # ABACAD
_FIELDS = [
    "plate_id",
    "source_id",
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
    "max_k2_on",
    "max_k2_all",
    "noise_std",
    "covers_dc",
    "near_edge",
]
_PFB_LOCK = threading.Lock()


def _digest(*values) -> str:
    return hashlib.sha256(json.dumps(values, separators=(",", ":")).encode()).hexdigest()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def assign_partitions(
    source_ids: Iterable[str], fractions: Mapping[str, float] | None = None, seed: int = 0
) -> dict[str, str]:
    """Assign each distinct source using a stable hash and cumulative fractions."""
    fractions = DEFAULT_FRACTIONS if fractions is None else fractions
    if (
        not fractions
        or any(not math.isfinite(value) or value < 0 for value in fractions.values())
        or not math.isclose(math.fsum(fractions.values()), 1.0, abs_tol=1e-12, rel_tol=0)
    ):
        raise ValueError("Partition fractions must be finite, nonnegative, and sum to 1")
    names = sorted(name for name, fraction in fractions.items() if fraction)
    cuts = [math.fsum(fractions[name] for name in names[:i]) for i in range(1, len(names))]
    return {
        source: names[bisect_right(cuts, (int(_digest(seed, source)[:14], 16) >> 3) / 2**53)]
        for source in set(source_ids)
    }


def _h5_reader(fd: int) -> None:
    """Serve one isolated HDF5 read at a time on a private local pipe."""
    import h5py  # noqa: PLC0415
    import hdf5plugin  # noqa: F401, PLC0415  # Register the bitshuffle codec.

    with Connection(fd) as conn:
        conn.send(None)
        while True:
            try:
                path, selection = conn.recv()
            except EOFError:
                return
            try:
                with h5py.File(path, "r") as hf:
                    if "data" not in hf or not isinstance(hf["data"], h5py.Dataset):
                        conn.send(("invalid_observation", f"{path} has no 'data' dataset"))
                        continue
                    data = hf["data"]
                    if selection is None:
                        result = (path, dict(data.attrs), data.shape)
                    else:
                        time_bins, lo, hi = selection
                        result = data[:time_bins, 0, lo:hi]
            except (OSError, ValueError) as exc:
                conn.send(("preprocessing_error", f"{path}: {exc}"))
            else:
                conn.send((None, result))


@contextmanager
def _observation_reader(timeout: float, skip_error: type[ValueError]):
    # A signal in the Python caller cannot reliably interrupt an HDF5 syscall. A separate
    # subprocess lets the caller abandon that read even while the filesystem is stalled.
    parent, child = socket.socketpair()
    with parent, child:
        conn = Connection(parent.detach())
        fd = child.fileno()
        command = (
            "import sys; sys.path.insert(0, sys.argv[1]); "
            "from aetherscan.backgrounds import _h5_reader; _h5_reader(int(sys.argv[2]))"
        )
        with conn:
            proc = subprocess.Popen(
                [sys.executable, "-c", command, str(Path(__file__).resolve().parents[1]), str(fd)],
                pass_fds=(fd,),
                start_new_session=True,
            )
            child.close()
            try:
                if not conn.poll(60):
                    raise RuntimeError("HDF5 reader did not start")
                conn.recv()  # Imports are outside the per-read timeout.

                def read(path, selection=None):
                    conn.send((path, selection))
                    if not conn.poll(timeout):
                        raise skip_error(
                            "read_timeout", f"HDF5 read timed out: {path}, {selection}"
                        )
                    reason, payload = conn.recv()
                    if reason is not None:
                        raise skip_error(reason, payload)
                    return payload

                yield read
            except EOFError as exc:
                raise RuntimeError("HDF5 reader exited unexpectedly") from exc
            finally:
                conn.close()
                # A kernel-blocked child may take time to exit even after SIGKILL.
                with suppress(subprocess.TimeoutExpired):
                    if proc.poll() is None:
                        proc.kill()
                    proc.wait(timeout=0.2)


def _seeded_rng(seed: int, *key) -> np.random.Generator:
    return np.random.default_rng(int(_digest(seed, *key), 16))


def _hit_starts(k2, width, stamp_width, window, step, limit, threshold, random_starts, rng):
    windows = np.flatnonzero(k2 > threshold)
    if limit == 0 or not windows.size:
        return []
    starts = np.clip(windows * step + window // 2 - stamp_width // 2, 0, width - stamp_width)
    scores = np.log(k2[windows])
    cuts = np.linspace(scores.min(), scores.max(), limit + 1)[1:-1]
    strata = np.searchsorted(cuts, scores)
    # Visit each populated log stratum once before filling the remaining slots.
    buckets = [list(rng.permutation(starts[strata == i])) for i in np.unique(strata)]
    selected = []
    while buckets and len(selected) < limit:
        for bucket in buckets:
            while bucket:
                start = int(bucket.pop())
                if start not in random_starts and all(
                    abs(start - other) >= stamp_width for other in selected
                ):
                    selected.append(start)
                    break
            if len(selected) == limit:
                break
        buckets = [bucket for bucket in buckets if bucket]
    return sorted(selected)


def _finite_or_none(value):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def _channel_stamps(read, paths, coarse, geometry, settings, args, rng):
    # Import only when compiling. The preprocessing module also houses runtime services.
    from aetherscan import preprocessing as prep  # noqa: PLC0415
    from aetherscan.signal_model import robust_noise_std  # noqa: PLC0415

    width = geometry.coarse_channel_width
    stamp_width = settings["stamp_width"]
    time_bins, window, step = (settings[key] for key in ("time_bins", "window", "step"))
    base = coarse * width
    raw = []
    statistics = []
    response = None
    if settings["bandpass_method"] == "pfb" and geometry.n_coarse_channels >= 2:
        # Share the production generator/cache across workers. Its full-band FFT runs
        # only once at a time and uses no observation data.
        with _PFB_LOCK:
            response = gen_coarse_channel_response(
                width, geometry.n_coarse_channels, settings["pfb_taps"]
            )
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
    random_starts = set(
        rng.choice(width - stamp_width + 1, args["random_per_channel"], replace=False)
    )
    hits = _hit_starts(
        on_max,
        width,
        stamp_width,
        window,
        step,
        args["hits_per_channel"],
        args["hit_threshold"],
        random_starts,
        rng,
    )
    for category, starts in (("random", sorted(random_starts)), ("hit", hits)):
        for start in map(int, starts):
            stop = start + stamp_width
            lo = (start + step - 1) // step
            hi = (stop - window) // step + 1
            stamp = np.asarray([channel[:, start:stop] for channel in raw], dtype=np.float32)
            yield (
                stamp,
                {
                    "coarse_channel": coarse,
                    "start_fine_channel": base + start,
                    "centre_frequency_mhz": geometry.fch1
                    + (base + start + stamp_width // 2) * geometry.foff,
                    "category": category,
                    "max_k2_on": _finite_or_none(on_max[lo:hi].max(initial=-np.inf)),
                    "max_k2_all": _finite_or_none(all_max[lo:hi].max(initial=-np.inf)),
                    "noise_std": json.dumps(
                        [_finite_or_none(robust_noise_std(obs)) for obs in stamp]
                    ),
                    "covers_dc": start <= width // 2 < stop or start <= width // 2 - 1 < stop,
                    "near_edge": min(start, width - stop) <= 0.05 * width,
                },
            )


def _cadence_metadata(group, columns):
    key = dict(zip(columns, group.key, strict=True))
    return {
        "source_id": _digest(group.h5_paths),
        "target": key["Target"],
        "session": key["Session"],
        "band": key["Band"],
        "cadence_id": key["Cadence ID"],
        "catalog_frequency": key["Frequency"],
    }


def _compile_cadence(group, metadata, args, settings, scratch):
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
    time_bins, stamp_width = settings["time_bins"], settings["stamp_width"]
    try:
        with (
            TemporaryFile(dir=scratch) as raw,
            _observation_reader(args["read_timeout_s"], CadenceSkipError) as read,
        ):
            observations = [read(path) for path in group.h5_paths]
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
            width = geometry.coarse_channel_width
            if width < stamp_width or width - stamp_width + 1 < args["random_per_channel"]:
                raise CadenceSkipError(
                    "insufficient_channel_width",
                    f"{width} fine channels cannot supply {args['random_per_channel']} "
                    f"distinct {stamp_width}-bin random stamps",
                )
            log_cadence_geometry(f"Background {group.key}", geometry, group.h5_paths, time_bins)
            provenance = {
                **metadata,
                "h5_paths": json.dumps(group.h5_paths),
                "foff_hz": geometry.foff * 1e6,
                "tsamp_s": geometry.tsamp,
                "observation_start_mjd": json.dumps(
                    [
                        _finite_or_none(header.get("tstart", math.nan))
                        for _, header, _ in observations
                    ]
                ),
                "rows_available": json.dumps(geometry.rows_available),
            }
            rng = _seeded_rng(args["seed"], source_id)
            channels = rng.choice(
                geometry.n_coarse_channels,
                min(args["channels_per_cadence"], geometry.n_coarse_channels),
                replace=False,
            )
            with csv_path.open("w", newline="", encoding="utf-8") as table:
                writer = csv.DictWriter(table, _FIELDS, lineterminator="\n")
                writer.writeheader()
                for coarse in sorted(map(int, channels)):
                    for stamp, row in _channel_stamps(
                        read, group.h5_paths, coarse, geometry, settings, args, rng
                    ):
                        stamp.tofile(raw)
                        counts[row["category"]] += 1
                        writer.writerow(
                            {
                                **provenance,
                                **row,
                                "plate_id": _digest(source_id, row["start_fine_channel"]),
                            }
                        )
            with npy_path.open("wb") as stream:
                np.lib.format.write_array_header_2_0(
                    stream,
                    {
                        "descr": np.dtype(np.float32).str,
                        "fortran_order": False,
                        "shape": (sum(counts.values()), 6, time_bins, stamp_width),
                    },
                )
                raw.seek(0)
                shutil.copyfileobj(raw, stream)
    except CadenceSkipError as exc:
        csv_path.unlink(missing_ok=True)
        npy_path.unlink(missing_ok=True)
        return None, {"reason": exc.reason, "detail": str(exc)}
    return {
        **metadata,
        "counts": counts,
        "npy": npy_path.name,
        "csv": csv_path.name,
        "sha256": {path.name: _sha256(path) for path in (npy_path, csv_path)},
    }, None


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


def _write_manifest(path, manifest):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _run_compile(catalog, out_dir, args, settings):
    from aetherscan.preprocessing import group_observations_from_csv  # noqa: PLC0415

    manifest_path = out_dir / "manifest.json"
    identity = {
        "tool_version": TOOL_VERSION,
        "git_commit": _git_commit(),
        "arguments": args,
        "settings": settings,
        "catalog_sha256": _sha256(catalog),
    }
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if any(manifest[key] != value for key, value in identity.items()):
            raise ValueError("Cannot resume with different arguments, settings, catalog or version")
        for shard in manifest["shards"]:
            if any(not (out_dir / name).is_file() for name in shard["sha256"]):
                raise ValueError(
                    f"Cannot resume with missing shard artifacts: {shard['source_id']}"
                )
        if manifest["complete"]:
            return manifest
    else:
        manifest = {**identity, "complete": False, "counts": {}, "skipped": [], "shards": []}
        _write_manifest(manifest_path, manifest)

    columns = settings["group_by_cols"]
    valid, flagged = group_observations_from_csv(
        str(catalog), columns, settings["h5_path_col"], expected_obs=6
    )
    excluded = {name.casefold() for name in args["excluded_names"]}
    done = {
        (
            item["target"],
            item["session"],
            item["band"],
            item["cadence_id"],
            item["catalog_frequency"],
        )
        for item in [*manifest["shards"], *manifest["skipped"]]
    }
    candidates = defaultdict(list)
    seen_sources = set()
    for group in [*valid, *flagged]:
        metadata = _cadence_metadata(group, columns)
        reason = None
        if metadata["target"].strip().casefold() in excluded:
            reason = ("excluded_target", "target is on the exclusion list")
        elif not group.is_valid:
            reason = (
                "observation_count",
                f"expected six observations, found {len(group.h5_paths)}",
            )
        elif metadata["source_id"] in seen_sources:
            reason = ("duplicate_source", "ordered observation path list already occurs in catalog")
        else:
            seen_sources.add(metadata["source_id"])
        if group.key in done:
            continue
        if reason is None:
            candidates[metadata["band"]].append((group, metadata))
        else:
            manifest["skipped"].append({**metadata, "reason": reason[0], "detail": reason[1]})
    _write_manifest(manifest_path, manifest)

    scratch = out_dir / ".staging"
    scratch.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=args["workers"]) as executor:
        for band, entries in sorted(candidates.items()):
            entries.sort(key=lambda item: _digest(args["seed"], band, item[1]["source_id"]))
            remaining = args["cadences_per_band"] - sum(
                s["band"] == band for s in manifest["shards"]
            )
            cursor = 0
            while remaining and cursor < len(entries):
                batch = entries[cursor : cursor + min(remaining, args["workers"])]
                cursor += len(batch)
                futures = [
                    executor.submit(_compile_cadence, group, metadata, args, settings, scratch)
                    for group, metadata in batch
                ]
                for (_, metadata), future in zip(batch, futures, strict=True):
                    shard, skip = future.result()
                    if skip is not None:
                        manifest["skipped"].append({**metadata, **skip})
                    else:
                        for name in shard["sha256"]:
                            (scratch / name).replace(out_dir / name)
                        manifest["shards"].append(shard)
                        totals = manifest["counts"].setdefault(band, {"random": 0, "hit": 0})
                        for category, count in shard["counts"].items():
                            totals[category] += count
                        remaining -= 1
                    _write_manifest(manifest_path, manifest)
    scratch.rmdir()
    manifest["complete"] = True
    _write_manifest(manifest_path, manifest)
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
    seed: int = 0,
    workers: int = min(8, os.cpu_count() or 1),
    read_timeout_s: float = 60,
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
    if not math.isfinite(read_timeout_s) or read_timeout_s <= 0:
        raise ValueError("Read timeout must be finite and positive")
    if not math.isfinite(hit_threshold) or hit_threshold < 0:
        raise ValueError("Hit threshold must be finite and nonnegative")

    catalog, out_dir = Path(catalog).resolve(), Path(out_dir).resolve()
    names = list(exclude_targets)
    exclusion_path = Path(exclude_targets_file).resolve() if exclude_targets_file else None
    file_names = exclusion_path.read_text(encoding="utf-8").splitlines() if exclusion_path else []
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
        "read_timeout_s": read_timeout_s,
        "exclude_targets": names,
        "exclude_targets_file": str(exclusion_path) if exclusion_path else None,
        "excluded_names": sorted({name.strip() for name in names + file_names if name.strip()}),
    }
    config = get_config() or init_config()
    inf = config.inference
    if inf.bandpass_method not in {"pfb", "spline"}:
        raise ValueError(f"Unknown bandpass method {inf.bandpass_method!r}")
    settings = {
        "group_by_cols": list(inf.cadence_group_by_cols),
        "h5_path_col": inf.cadence_h5_path_col,
        "time_bins": config.data.time_bins,
        "stamp_width": inf.stamp_width,
        "bandwidth_mhz": inf.coarse_channel_bandwidth_mhz,
        "width_override": inf.coarse_channel_width,
        "window": inf.detection_window_size,
        "step": inf.detection_step_size,
        "bandpass_method": inf.bandpass_method,
        "pfb_taps": inf.pfb_taps_per_channel,
        "spline_order": inf.spline_order,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / ".compile.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"Another compiler is writing to {out_dir}") from exc
        return _run_compile(catalog, out_dir, args, settings)


def load_background_shards(out_dir: str | Path) -> tuple[list[np.memmap], pd.DataFrame]:
    """Open committed arrays read-only and concatenate their CSV rows in manifest order."""
    import pandas as pd  # noqa: PLC0415

    out_dir = Path(out_dir)
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    arrays, tables = [], []
    dtype = dict.fromkeys(
        ("plate_id", "source_id", "target", "session", "band", "cadence_id", "catalog_frequency"),
        str,
    )
    for shard in manifest["shards"]:
        array = np.load(out_dir / shard["npy"], mmap_mode="r", allow_pickle=False)
        table = pd.read_csv(
            out_dir / shard["csv"],
            dtype=dtype,
            keep_default_na=False,
            na_values={
                "tsamp_s": [""],
                "max_k2_on": [""],
                "max_k2_all": [""],
            },
        )
        if len(array) != len(table):
            raise ValueError(f"Data and metadata row counts differ for {shard['npy']}")
        arrays.append(array)
        tables.append(table)
    return arrays, pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=_FIELDS)
