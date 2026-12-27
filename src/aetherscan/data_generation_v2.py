"""Session-partitioned training rounds with physical injections and row provenance."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
import os
import pickle
import shutil
import signal as process_signal
import tempfile
import time
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path

import numpy as np

from aetherscan.backgrounds import DEFAULT_FRACTIONS, assign_partitions, load_background_shards
from aetherscan.data_generation import (
    _compute_intensity_stats,
    build_chunk_segments,
    write_segment_stats,
)
from aetherscan.logger import init_worker_logging
from aetherscan.normalization import TRANSFORMS, normalize
from aetherscan.round_data import (
    RoundDataPaths,
    build_manifest,
    v2_sidecar_hashes,
    validate_done_manifest,
    write_done_manifest,
)
from aetherscan.seeding import STREAM_DATA_GEN, derive_rng
from aetherscan.signal_model import (
    InjectionSpec,
    SignalPlacementError,
    StampGeometry,
    add_signal,
    draw_signal,
    line_power_for_snr,
    tracks_coincide,
)

logger = logging.getLogger(__name__)
TRAIN, VALIDATION, TEST = range(3)
PARTITIONS = ("train", "validation", "test")
_REQUIRED_COLUMNS = frozenset(
    (
        "plate_id",
        "partition_group",
        "partition_stratum",
        "source_id",
        "session",
        "category",
        "band",
        "foff_hz",
        "tsamp_s",
        "observation_start_mjd",
        "noise_std",
    )
)
_ARRAY_NAMES = ("main", "true", "false")
_FAMILIES = {
    "false_no_signal": (),
    "false_with_rfi": ("rfi",),
    "true_only_eti": ("eti",),
    "true_eti_rfi": ("eti", "rfi"),
}
_CLUSTERING_RFI = {"rfi_probabilities": (1.0, 0.0, 0.0), "rfi_amplitude_range": (1.0, 1.0)}
_STARTUP_EXAMPLE = (
    "python -m aetherscan.main train --generator v2 --background-dir <dir> "
    "--normalization observation_robust_log --save-tag train"
)
_SIGNAL_DTYPE = np.dtype(
    [
        ("kind", "S12"),
        ("f0_hz", "<f8"),
        ("drift_hz_s", "<f8"),
        ("fwhm_hz", "<f8"),
        ("line_snr", "<f8"),
        ("matched_snr", "<f8"),
        ("panel_amplitude", "<f8", (6,)),
        ("line_power", "<f8"),
    ]
)
INJECTION_DTYPE = np.dtype(
    [
        ("plate_id", "S64"),
        ("partition", "u1"),
        ("category", "S6"),
        ("band", "S16"),
        ("noise_ref", "<f8"),
        ("n_signals", "u1"),
        ("signals", _SIGNAL_DTYPE, (2,)),
    ]
)


@dataclass(frozen=True)
class Plate:
    shard: int
    row: int
    index: int
    plate_id: str
    category: str
    band: bytes
    geometry: StampGeometry
    noise_ref: float


@dataclass(frozen=True)
class BackgroundPool:
    paths: tuple[str, ...]
    indices: dict[tuple[int, str], list[Plate]]
    rejected: dict[str, list[str]]
    identity: dict

    @cached_property
    def rejected_plates_sha256(self) -> str:
        rejected = {reason: sorted(ids) for reason, ids in self.rejected.items()}
        canonical = json.dumps(rejected, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("ascii")).hexdigest()


def _numbers(value) -> np.ndarray:
    try:
        return np.asarray(json.loads(value), dtype=np.float64)
    except (TypeError, ValueError):
        return np.empty(0)


def _metadata_number(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def open_background_pool(
    directory: str | None, downsample: int, native_width: int
) -> BackgroundPool:
    """Validate metadata and unchecked pixels, then retain metadata and shard paths."""
    if not directory:
        raise ValueError(f"v2 requires --background-dir. Example: {_STARTUP_EXAMPLE}")
    root = Path(directory).expanduser().resolve()
    try:
        manifest_path = root / "manifest.json"
        payload = manifest_path.read_bytes()
        manifest = json.loads(payload)
        arrays, metadata = load_background_shards(root)
        for shard in manifest["shards"]:
            with (root / shard["csv"]).open(newline="", encoding="utf-8") as stream:
                columns = next(csv.reader(stream), ())
            if missing := _REQUIRED_COLUMNS.difference(columns):
                raise ValueError(
                    f"{shard['csv']} is missing metadata columns: {', '.join(sorted(missing))}"
                )
        if missing := _REQUIRED_COLUMNS.difference(metadata.columns):
            raise ValueError(f"Missing metadata columns: {', '.join(sorted(missing))}")
        assignments, summary = assign_partitions(metadata)
        plate_checks_version = manifest.get("plate_checks", {}).get("version", 0)
        if not isinstance(plate_checks_version, int) or isinstance(plate_checks_version, bool):
            raise ValueError("plate_checks.version must be an integer")
        check_pixels = plate_checks_version < 1
        identity = {
            "catalog_sha256": manifest["catalog_sha256"],
            "shards": [shard["sha256"] for shard in manifest["shards"]],
        }
        if payload != manifest_path.read_bytes():
            raise ValueError("the compiler manifest changed while opening the background directory")
    except (OSError, ValueError, KeyError, AttributeError, TypeError) as exc:
        raise ValueError(
            f"Unreadable --background-dir {root}: {exc}. Example: {_STARTUP_EXAMPLE}"
        ) from exc
    if downsample < 1 or native_width % downsample or native_width // downsample != 512:
        raise ValueError(
            f"v2 native width {native_width} with downsample_factor {downsample} "
            "must divide exactly to the model input width of 512"
        )
    if check_pixels:
        pixel_check_duration = 0.0
    else:
        logger.info(
            f"Trusting compiler plate checks version {plate_checks_version}; skipping pixel scan"
        )
    logger.info(f"Background session partitions: {summary}")
    indices = defaultdict(list)
    rejected = defaultdict(list)
    rejected_by_partition = defaultdict(Counter)
    sessions = {}
    index = 0
    for shard, array in enumerate(arrays):
        if array.dtype != np.float32 or array.shape[1:] != (6, 16, native_width):
            raise ValueError(
                f"Expected a float32 (n, 6, 16, {native_width}) shard, got {array.shape} {array.dtype}"
            )
        rows = metadata.iloc[index : index + len(array)]
        for row, info in enumerate(rows.itertuples(index=False)):
            if not isinstance(info.session, str) or not isinstance(info.band, str):
                column = "session" if not isinstance(info.session, str) else "band"
                raise ValueError(f"Invalid metadata column {column} for plate {info.plate_id}")
            band = info.band.encode("utf-8")
            if len(band) > 16:
                raise ValueError(f"Metadata band exceeds 16 UTF-8 bytes for plate {info.plate_id}")
            plate_id = info.plate_id
            id_width = INJECTION_DTYPE["plate_id"].itemsize
            if not isinstance(plate_id, str) or not plate_id.isascii() or len(plate_id) > id_width:
                raise ValueError(
                    f"Metadata plate_id {plate_id!r} must fit in {id_width} ASCII bytes"
                )
            partition = PARTITIONS.index(assignments[info.partition_group])
            first_partition = sessions.setdefault(info.session.strip(), partition)
            if first_partition != partition:
                raise ValueError(
                    f"Session {info.session!r} spans partitions. Compile with --partition-by Session"
                )
            starts = _numbers(info.observation_start_mjd)
            noise = _numbers(info.noise_std)
            tsamp = _metadata_number(info.tsamp_s)
            foff = _metadata_number(info.foff_hz)
            reasons = []
            if check_pixels:
                started = time.monotonic()
                pixels = array[row]
                if not np.isfinite(pixels).all():
                    reasons.append("nonfinite_pixels")
                if np.any(pixels < 0):
                    reasons.append("negative_pixels")
                if not pixels.any(axis=(1, 2)).all():
                    reasons.append("zero_observation")
                pixel_check_duration += time.monotonic() - started
            if not math.isfinite(tsamp) or tsamp <= 0:
                reasons.append("invalid_tsamp")
            if not math.isfinite(foff) or foff == 0:
                reasons.append("invalid_foff")
            if noise.shape != (6,) or not np.isfinite(noise).all() or np.any(noise <= 0):
                reasons.append("invalid_noise_std")
            if starts.shape != (6,) or not np.isfinite(starts).all():
                reasons.append("invalid_start")
            else:
                starts = (starts - starts[0]) * 86400
                if np.any(np.diff(starts) <= 0):
                    reasons.append("nonincreasing_starts")
                elif tsamp > 0 and np.any(starts[1:] < starts[:-1] + 16 * tsamp):
                    reasons.append("overlapping_observations")
            if reasons:
                for reason in reasons:
                    rejected[reason].append(info.plate_id)
                rejected_by_partition[partition].update(reasons)
                continue
            if info.category not in ("random", "hit"):
                raise ValueError(f"Invalid metadata category for plate {info.plate_id}")
            geometry = StampGeometry(6, 16, native_width, foff, tsamp, tuple(starts))
            indices[partition, info.category].append(
                Plate(
                    shard,
                    row,
                    index + row,
                    info.plate_id,
                    info.category,
                    band,
                    geometry,
                    float(np.median(noise)),
                )
            )
        index += len(array)
    if check_pixels:
        logger.info(f"Background pixel checks took {pixel_check_duration:.3f} seconds")
    counts = {reason: len(ids) for reason, ids in sorted(rejected.items())}
    logger.info(f"Background plate exclusions by reason: {counts}")
    for partition, name in enumerate(PARTITIONS):
        if all((partition, category) not in indices for category in ("hit", "random")):
            raise ValueError(
                f"No usable background plates for {name}. "
                f"Exclusions in {name}: {dict(rejected_by_partition[partition])}. Overall: {counts}"
            )
    return BackgroundPool(
        tuple(str(root / shard["npy"]) for shard in manifest["shards"]),
        dict(indices),
        dict(sorted(rejected.items())),
        identity,
    )


def partition_rows(n_samples: int, period: int, train_fraction: float, rf: bool) -> np.ndarray:
    """Apply periodic cumulative cuts rounded to the nearest integer, ties to even."""
    fractions = (
        tuple(DEFAULT_FRACTIONS[name] for name in PARTITIONS)
        if rf
        else (train_fraction, 1 - train_fraction)
    )
    bounds = [
        0,
        *(round(period * math.fsum(fractions[:i])) for i in range(1, len(fractions))),
        period,
    ]
    if any(end <= start for start, end in zip(bounds[:-1], bounds[1:], strict=True)):
        raise ValueError(f"partition_period {period} assigns no rows to a partition: {fractions}")
    positions = np.arange(n_samples) % period
    partition = np.searchsorted(bounds[1:-1], positions, side="right").astype(np.uint8)
    if len(np.unique(partition)) != len(fractions):
        raise ValueError(f"{n_samples} rows cannot represent every partition for period {period}")
    return partition


@dataclass(frozen=True)
class GenerationV2:
    background: BackgroundPool
    spec: InjectionSpec
    downsample: int
    normalization: str
    train_fraction: float
    period: int
    hit_fraction: float
    chunk_size: int
    task_size: int
    workers: int
    array_dtype: str
    seed: int | None

    @classmethod
    def from_config(cls, config) -> GenerationV2:
        data, train = config.data, config.training
        if data.normalization not in TRANSFORMS:
            raise ValueError(
                f"v2 requires an explicit shared --normalization ({', '.join(TRANSFORMS)}). "
                f"Example: {_STARTUP_EXAMPLE}"
            )
        spec = (
            InjectionSpec.from_dict(train.injection_spec)
            if train.injection_spec is not None
            else InjectionSpec()
        )
        if spec.snr_definition == "matched" and spec.matched_downsample != data.downsample_factor:
            raise ValueError(
                f"v2 matched_downsample {spec.matched_downsample} must equal "
                f"data.downsample_factor {data.downsample_factor}"
            )
        final = spec.snr_min if train.v2_snr_min_final is None else train.v2_snr_min_final
        initial = train.v2_snr_min_initial
        if not 0 < final <= initial < spec.snr_max:
            raise ValueError(
                "v2 requires 0 < v2_snr_min_final <= v2_snr_min_initial < snr_max "
                f"(final={final}, initial={initial}, snr_max={spec.snr_max})"
            )
        if not 0 <= train.hit_fraction <= 1:
            raise ValueError("v2 hit_fraction must be in [0, 1]")
        if (data.num_observations, data.time_bins) != (6, 16):
            raise ValueError("v2 requires six 16-row observations")
        if train.round_array_dtype not in ("float16", "float32"):
            raise ValueError("v2 round_array_dtype must be float16 or float32")
        if train.data_gen_task_size < 1 or train.signal_injection_chunk_size < 4:
            raise ValueError("v2 task and chunk sizes must be positive")
        period = train.partition_period
        chunk_size = train.signal_injection_chunk_size
        if period <= 0:
            raise ValueError(f"partition_period {period} must be positive")
        alignment = 4 * period
        if chunk_size % alignment:
            raise ValueError(
                f"signal_injection_chunk_size {chunk_size} must have a quarter divisible by "
                f"partition_period {period}. Use a multiple of {alignment}, such as {alignment}."
            )
        for name, rf in (("num_samples_beta_vae", False), ("num_samples_rf", True)):
            size = getattr(train, name)
            remainder = size % chunk_size
            # alignment divides chunk_size (checked above), so this is the same test as
            # size % alignment; the remainder is kept because the message reports it.
            if remainder % alignment:
                nearby = max(alignment, (size + alignment // 2) // alignment * alignment)
                raise ValueError(
                    f"{name} {size} leaves a trailing chunk of {remainder}; its quarter must be "
                    f"divisible by partition_period {period}. Try {name} {nearby}."
                )
            partition_rows(size, period, train.train_val_split, rf)
        background = open_background_pool(
            data.background_dir, data.downsample_factor, data.width_bin
        )
        return cls(
            background,
            spec,
            data.downsample_factor,
            data.normalization,
            train.train_val_split,
            train.partition_period,
            train.hit_fraction,
            train.signal_injection_chunk_size,
            train.data_gen_task_size,
            config.manager.n_processes,
            train.round_array_dtype,
            config.reproducibility.seed,
        )

    def request(self, paths: RoundDataPaths, base: float, span: float, round_num: int) -> dict:
        """Content-affecting inputs for safe round reuse, encoded as JSON values."""
        rf = paths.round_idx == 0
        request = {
            "generator_version": 2,
            "injection_spec": self.spec.to_dict(),
            "clustering_override": None if rf else _CLUSTERING_RFI,
            "background": self.background.identity,
            "rejection_counts": {key: len(ids) for key, ids in self.background.rejected.items()},
            "rejected_plates_sha256": self.background.rejected_plates_sha256,
            "partition_period": self.period,
            "partition_fractions": DEFAULT_FRACTIONS
            if rf
            else {"train": self.train_fraction, "validation": 1 - self.train_fraction},
            "hit_fraction": self.hit_fraction,
            "snr": [float(base), float(base + span)],
            "snr_base": float(base),
            "snr_range": float(span),
            "downsample_factor": self.downsample,
            "seed": self.seed,
            "seed_round": round_num,
            "chunk_size": self.chunk_size,
        }
        if self.seed is not None:
            request["round_seed"] = int(
                derive_rng(self.seed, STREAM_DATA_GEN, round_num).bit_generator.random_raw()
            )
        return json.loads(json.dumps(request))

    def validate(self, paths, n_samples, base, span, round_num):
        return validate_done_manifest(
            paths,
            n_samples,
            self.array_dtype,
            expected_normalization=self.normalization,
            expected_v2=self.request(paths, base, span, round_num),
        )


class _PlateReader:
    def __init__(self, background: BackgroundPool):
        self.indices = background.indices
        self.paths = background.paths
        self._shards: dict[int, np.memmap] = {}

    def open_shard(self, index: int) -> np.memmap:
        shard = self._shards.pop(index, None)
        if shard is None:
            shard = np.load(self.paths[index], mmap_mode="r", allow_pickle=False)
            if len(self._shards) >= 8:
                del self._shards[next(iter(self._shards))]
        self._shards[index] = shard
        return shard


_reader = None


@contextmanager
def spooled_background_pool(background: BackgroundPool):
    """Yield the path of a temporary file holding the pool, for a worker pool's initializer.

    A spawn-started pool pipes each worker its initializer arguments, and once they exceed
    the pipe buffer (64 KiB on Linux) that write blocks until the worker has finished
    importing the main module. The pool object is far larger, so passing it directly starts
    the workers one at a time: 32 workers took 5.5 minutes where the legacy generator's pool
    takes 11 seconds. The file is removed on exit; a process killed before that leaves it in
    the system temporary directory.
    """
    descriptor, path = tempfile.mkstemp(prefix="aetherscan_background_pool_", suffix=".pkl")
    try:
        with os.fdopen(descriptor, "wb") as stream:
            pickle.dump(background, stream, protocol=pickle.HIGHEST_PROTOCOL)
        yield path
    finally:
        with suppress(FileNotFoundError):
            os.unlink(path)


def init_v2_worker(background_path: str, log_queue=None) -> None:
    """Load the pool that `spooled_background_pool` wrote."""
    global _reader
    process_signal.signal(process_signal.SIGINT, process_signal.SIG_IGN)
    process_signal.signal(process_signal.SIGTERM, process_signal.SIG_DFL)
    init_worker_logging(log_queue)
    with open(background_path, "rb") as stream:
        _reader = _PlateReader(pickle.load(stream))


def _average(stamp: np.ndarray, factor: int) -> np.ndarray:
    return stamp.reshape(*stamp.shape[:-1], -1, factor).mean(axis=-1)


def _sample(reader, rng, partition, hit_fraction, spec, families, counts):
    for _ in range(1000):
        category = "hit" if rng.random() < hit_fraction else "random"
        choices = reader.indices.get((partition, category))
        if not choices:
            counts["category_fallbacks"] += 1
            choices = reader.indices[partition, "hit" if category == "random" else "random"]
        plate = choices[rng.integers(len(choices))]
        try:
            for _ in range(spec.max_drift_attempts):
                signals = tuple(
                    draw_signal(rng, spec, plate.geometry, family) for family in families
                )
                if len(signals) < 2 or not tracks_coincide(*signals, plate.geometry, 0.0, 0.0):
                    return plate, signals
                counts["coincident_pairs"] += 1
        except SignalPlacementError:
            counts["placement_redraws"] += 1
        else:
            counts["pairing_redraws"] += 1
    raise SignalPlacementError(
        "v2 could not place a sample in 1000 background draws; check the injection spec"
    )


def _task_worker(task):
    return _generate_task(task, _reader)


def _generate_task(task, reader):
    (
        paths,
        array,
        label,
        start,
        partitions,
        root_seed,
        spec,
        downsample,
        normalization,
        hit_fraction,
        collect_stats,
    ) = task
    outputs = np.load(paths.array_paths[array], mmap_mode="r+")
    params = np.load(paths.lognorm_paths[array], mmap_mode="r+")
    records = np.load(paths.injection_paths[array], mmap_mode="r+")
    clock = time.monotonic()
    counts = Counter()
    stats_list = []
    for row, partition in enumerate(partitions, start):
        rng = derive_rng(root_seed, STREAM_DATA_GEN, _ARRAY_NAMES.index(array), row)
        plate, signals = _sample(
            reader, rng, int(partition), hit_fraction, spec, _FAMILIES[label], counts
        )
        native = reader.open_shard(plate.shard)[plate.row]
        record = records[row]
        record["plate_id"] = plate.plate_id
        record["partition"] = partition
        record["category"] = plate.category
        record["band"] = plate.band
        record["noise_ref"] = plate.noise_ref
        record["n_signals"] = len(signals)
        stamp = native.copy() if signals else native
        signal_info = {}
        for idx, signal in enumerate(signals):
            power = line_power_for_snr(signal.snr, plate.noise_ref, plate.geometry.n_rows)
            add_signal(stamp, signal, plate.geometry, power)
            record["signals"][idx] = (
                signal.kind,
                signal.f0_hz,
                signal.drift_hz_s,
                signal.fwhm_hz,
                signal.snr,
                signal.matched_snr,
                signal.panel_amplitude,
                power,
            )
            if collect_stats:
                family = "eti" if signal.kind == "eti" else "rfi"
                signal_info.update(
                    {
                        f"{family}_snr": signal.matched_snr,
                        f"{family}_drift_rate": signal.drift_hz_s,
                        f"{family}_signal_width": signal.fwhm_hz,
                        f"{family}_starting_bin": signal.f0_hz / plate.geometry.df_hz / downsample,
                    }
                )
        clean_average = _average(native, downsample) if collect_stats or not signals else None
        averaged = _average(stamp, downsample) if signals else clean_average
        normalized, pairs = normalize(normalization, averaged)
        outputs[row] = normalized
        params[row] = pairs
        if collect_stats:
            before = _compute_intensity_stats(clean_average)
            stats_list.append(
                {
                    "background_index": plate.index,
                    "intensity_stats": {
                        "A": before,
                        "B": _compute_intensity_stats(averaged) if signals else before,
                        "C": _compute_intensity_stats(normalized),
                    },
                    "signal_info": signal_info,
                }
            )
    return counts, time.monotonic() - clock, stats_list


def generate_round_v2(
    settings,
    paths,
    n_samples,
    base,
    span,
    round_num,
    *,
    pool=None,
    stats_cb=None,
    progress_cb=None,
):
    """Generate deterministic v2 rows in disjoint slices and publish the manifest last."""
    if n_samples % 4 or settings.chunk_size % 4:
        raise ValueError("v2 sample count and chunk size must be divisible by four")
    if not math.isclose(base + span, settings.spec.snr_max, rel_tol=1e-15):
        raise ValueError("The v2 round S/N range must end at the injection spec's snr_max")
    partitions = partition_rows(
        n_samples, settings.period, settings.train_fraction, paths.round_idx == 0
    )
    request = settings.request(paths, base, span, round_num)
    # In line mode changing this factor only affects S/N reporting, so draw_signal itself
    # applies the same reduction at model resolution even for a native-line S/N draw.
    spec = replace(settings.spec, snr_min=base, matched_downsample=settings.downsample)
    clustering = replace(spec, **_CLUSTERING_RFI) if paths.round_idx else spec
    reader = _PlateReader(settings.background) if pool is None else None
    root_seed = request.get("round_seed")
    if root_seed is None:
        root_seed = int(
            derive_rng(settings.seed, STREAM_DATA_GEN, round_num).bit_generator.random_raw()
        )
    shutil.rmtree(paths.round_dir, ignore_errors=True)
    Path(paths.round_dir).mkdir(parents=True)
    np.save(paths.partition_path, partitions)
    labels = np.empty(n_samples, dtype="U20")
    for files, dtype, shape in (
        (paths.array_paths, settings.array_dtype, (n_samples, 6, 16, 512)),
        (paths.lognorm_paths, np.float32, (n_samples, 6, 2)),
        (paths.injection_paths, INJECTION_DTYPE, (n_samples,)),
    ):
        for path in files.values():
            np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)
    counts = Counter(
        dict.fromkeys(
            ("category_fallbacks", "placement_redraws", "pairing_redraws", "coincident_pairs"), 0
        )
    )
    label_paths = (
        *paths.array_paths.values(),
        *paths.lognorm_paths.values(),
        *paths.injection_paths.values(),
    )
    n_chunks = math.ceil(n_samples / settings.chunk_size)
    for chunk_number, start in enumerate(range(0, n_samples, settings.chunk_size), 1):
        size = min(n_samples - start, settings.chunk_size)
        timestamp = time.time()
        for segment in build_chunk_segments(start, size):
            array, label = segment.array_name, segment.signal_type
            stop = segment.start_idx + segment.count
            if array == "main":
                labels[segment.start_idx : stop] = label
            tasks = (
                (
                    paths,
                    array,
                    label,
                    row,
                    partitions[row : min(row + settings.task_size, stop)],
                    root_seed,
                    spec if array == "main" else clustering,
                    settings.downsample,
                    settings.normalization,
                    settings.hit_fraction,
                    stats_cb is not None,
                )
                for row in range(segment.start_idx, stop, settings.task_size)
            )
            results = (
                pool.imap(_task_worker, tasks)
                if pool is not None
                else (_generate_task(task, reader) for task in tasks)
            )
            stats_list, duration = [], 0.0
            for task_counts, elapsed, stats in results:
                counts.update(task_counts)
                duration += elapsed
                stats_list.extend(stats)
            if stats_cb is not None:
                stats_cb(
                    {
                        "round_number": round_num,
                        "chunk_number": chunk_number,
                        "signal_class": array,
                        "signal_type": label,
                        "snr_range_floor": base,
                        "snr_range_ceil": base + span,
                        "num_samples": segment.count,
                        "inject_duration": duration,
                        "timestamp": timestamp,
                        "stats_list": stats_list,
                    }
                )
        if progress_cb is not None:
            progress_cb(chunk_number, n_chunks)
    np.save(paths.labels_path, labels)
    for path in label_paths:
        np.load(path, mmap_mode="r+").flush()
    manifest = build_manifest(
        paths,
        n_samples,
        base,
        span,
        0.0,
        n_chunks,
        settings.array_dtype,
        normalization=settings.normalization,
    )
    del manifest["created_at"], manifest["wall_time_s"]
    manifest.update(
        request,
        generator="v2",
        round_seed=root_seed,
        rejected_plates=settings.background.rejected,
        generation_counts=dict(counts),
        sidecar_hashes=v2_sidecar_hashes(paths),
    )
    write_done_manifest(paths, manifest)
    logger.info(f"v2 round generation counts: {dict(counts)}")
    return manifest


class DataGeneratorV2:
    """Training-side interface for v2 data generation and DB statistics."""

    def __init__(self, settings, db, tag):
        self.settings = settings
        self.db = db
        self.tag = tag

    def generate_round(self, paths, n_samples, snr_base, snr_range, round_num):
        from aetherscan.manager import get_manager  # noqa: PLC0415

        manager = get_manager()
        if manager is None:
            raise ValueError("get_manager() returned None")

        pool = None
        with ExitStack() as stack:
            if self.settings.workers > 1:
                # Exit order: the pool closes before its file is removed.
                spool = stack.enter_context(spooled_background_pool(self.settings.background))
                pool = manager.create_pool(
                    self.settings.workers,
                    name="data-generation-v2",
                    initializer=init_v2_worker,
                    initargs=(spool,),
                )
                stack.callback(manager.close_pool, pool)
            return generate_round_v2(
                self.settings,
                paths,
                n_samples,
                snr_base,
                snr_range,
                round_num,
                pool=pool,
                stats_cb=lambda segment: write_segment_stats(self.db, self.tag, segment),
            )

    def reset_managed_pool(self):
        """The synchronous generator closes its pool at the end of each call."""

    close = reset_managed_pool
