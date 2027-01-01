"""Read tile blocks into a bounded set of shared buffers owned by the main process."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from multiprocessing import TimeoutError
from multiprocessing.shared_memory import SharedMemory
from time import perf_counter
from typing import TYPE_CHECKING, Any

import h5py
import numpy as np

from aetherscan import tile_grid
from aetherscan.manager import get_manager
from aetherscan.manager.manager import raise_if_shutdown_requested
from aetherscan.preprocessing import _init_plain_worker

if TYPE_CHECKING:
    from multiprocessing.pool import ApplyResult
    from multiprocessing.process import BaseProcess

    from aetherscan.config import Config

TILE_BLOCKS_IN_FLIGHT = 2
TILE_NORMALIZE_TASK_TILES = 256
_POLL_SECONDS = 0.1


@dataclass(frozen=True)
class _TileSettings:
    stamp_width: int
    time_bins: int
    num_observations: int
    downsample_factor: int
    store_downsampled: bool
    width_bin: int
    normalization: str


_TILE_SETTINGS: _TileSettings
_TILE_MAPPINGS: tuple[SharedMemory, ...]
_TILE_RAW: tuple[np.ndarray, ...]
_TILE_NORMALIZED: tuple[np.ndarray, ...]


def _init_tile_worker(
    names: tuple[str, ...],
    raw_shape: tuple[int, ...],
    normalized_shape: tuple[int, ...],
    settings: _TileSettings,
) -> None:
    _init_plain_worker()
    global _TILE_SETTINGS, _TILE_MAPPINGS, _TILE_RAW, _TILE_NORMALIZED
    _TILE_SETTINGS = settings
    _TILE_MAPPINGS = tuple(SharedMemory(name=name) for name in names)
    _TILE_RAW = tuple(
        np.ndarray(raw_shape, np.float32, buffer=shm.buf) for shm in _TILE_MAPPINGS[::2]
    )
    _TILE_NORMALIZED = tuple(
        np.ndarray(normalized_shape, np.float32, buffer=shm.buf) for shm in _TILE_MAPPINGS[1::2]
    )


def _read_tile_file(
    slot: int,
    observation: int,
    path: str,
    starts: np.ndarray,
    open_kwargs: dict,
    expected_dtype: str,
) -> float:
    start_time = perf_counter()
    settings = _TILE_SETTINGS
    start = int(starts[0])
    end = int(starts[-1]) + settings.stamp_width
    with h5py.File(path, "r", **open_kwargs) as handle:
        span = handle["data"][: settings.time_bins, 0, start:end]
    factor = settings.downsample_factor if settings.store_downsampled else 1
    tile_grid._write_file_tiles(
        _TILE_RAW[slot][: len(starts), observation],
        span,
        starts,
        settings.stamp_width,
        factor,
        path,
        np.dtype(expected_dtype),
    )
    return perf_counter() - start_time


def _normalize_tile_range(slot: int, lo: int, hi: int) -> tuple[int, np.ndarray, float]:
    start = perf_counter()
    settings = _TILE_SETTINGS
    normalized, valid = tile_grid.normalize_tiles(
        _TILE_RAW[slot][lo:hi],
        normalization=settings.normalization,
        store_downsampled=settings.store_downsampled,
        downsample_factor=settings.downsample_factor,
        width_bin=settings.width_bin,
    )
    _TILE_NORMALIZED[slot][lo:hi][valid] = normalized
    return lo, valid, perf_counter() - start


class TileWorkerLostError(RuntimeError):
    """A tile pool worker exited: a block may never be finished, so the pool is given up."""


@dataclass
class _Block:
    slot: int
    size: int
    tasks: list[ApplyResult] = field(default_factory=list)


class TileBlockReader:
    """Main-process pool and shared slots. A block's views expire at release."""

    n_slots = TILE_BLOCKS_IN_FLIGHT

    def __init__(self, config: Config, block_tiles: int):
        self._lost: str | None = None
        self.block_tiles = block_tiles
        self._manager = get_manager()
        if self._manager is None:
            raise ValueError("get_manager() returned None")
        self._pool = None
        self._workers: list[BaseProcess] = []
        self._buffers: list[SharedMemory] = []
        self._raw: list[np.ndarray] = []
        self._normalized: list[np.ndarray] = []
        self._blocks: dict[int, _Block] = {}
        self._retired: dict[int, _Block] = {}
        settings = _TileSettings(
            config.inference.stamp_width,
            config.data.time_bins,
            config.data.num_observations,
            config.data.downsample_factor,
            config.inference.store_downsampled_stamps,
            config.data.width_bin,
            config.data.normalization,
        )
        stored_width = settings.stamp_width
        if settings.store_downsampled:
            stored_width //= settings.downsample_factor
        shape = (block_tiles, settings.num_observations, settings.time_bins)
        raw_shape = (*shape, stored_width)
        normalized_shape = (*shape, settings.width_bin // settings.downsample_factor)
        try:
            for slot in range(self.n_slots):
                for kind, shape, views in (
                    ("raw", raw_shape, self._raw),
                    ("normalized", normalized_shape, self._normalized),
                ):
                    shm = self._manager.create_shared_memory(
                        math.prod(shape) * np.dtype(np.float32).itemsize,
                        name=f"tile_{kind}_{slot}",
                    )
                    self._buffers.append(shm)
                    views.append(np.ndarray(shape, np.float32, buffer=shm.buf))
            self._pool = self._manager.create_pool(
                n_processes=config.manager.n_processes,
                name="TileBlockReader",
                initializer=_init_tile_worker,
                initargs=(
                    tuple(shm.name for shm in self._buffers),
                    raw_shape,
                    normalized_shape,
                    settings,
                ),
            )
            self._workers = self._pool_workers()
            if len(self._workers) != config.manager.n_processes:
                raise TileWorkerLostError("Tile pool lost a worker while starting")
        except BaseException:
            self.close()
            raise

    def _pool_workers(self) -> list[BaseProcess]:
        # Pool keeps and replaces its workers in _pool, which ManagedPool also reads.
        # Take a list snapshot in one step because the pool's own thread edits it.
        return list(self._pool._pool)

    def _wait(self, task: ApplyResult) -> Any:
        while True:
            raise_if_shutdown_requested()
            if self._lost:
                raise TileWorkerLostError(self._lost)
            try:
                return task.get(timeout=_POLL_SECONDS)
            except TimeoutError as e:
                raise_if_shutdown_requested(e)
                # A worker can itself raise TimeoutError. Re-raise it once the result is ready.
                if task.ready():
                    return task.get()
                # The pool replaces a worker that exited, but a task it was running never
                # completes, and which task that was cannot be known. Abort the pass so
                # another pass can start a fresh pool.
                current = {id(worker) for worker in self._pool_workers()}
                gone = [worker.pid for worker in self._workers if id(worker) not in current]
                if gone:
                    pids = ", ".join(str(pid) for pid in sorted(gone))
                    self._lost = (
                        f"Tile worker PIDs {pids} exited; a block may have been left unfinished"
                    )
                    raise TileWorkerLostError(self._lost) from None

    def submit(
        self,
        h5_paths: list[str],
        dtypes: Mapping[str, np.dtype],
        open_kwargs: Mapping[str, dict],
        starts: np.ndarray,
    ) -> _Block:
        if self._lost:
            raise TileWorkerLostError(self._lost)
        if len(starts) > self.block_tiles:
            raise ValueError(
                f"Block of {len(starts)} tiles exceeds the {self.block_tiles}-tile buffers"
            )
        slot = next(
            (i for i in range(self.n_slots) if i not in self._blocks and i not in self._retired),
            None,
        )
        if slot is None:
            raise RuntimeError("No free tile block slot")
        block = self._blocks[slot] = _Block(slot, len(starts))
        for observation, path in enumerate(h5_paths):
            block.tasks.append(
                self._pool.apply_async(
                    _read_tile_file,
                    (slot, observation, path, starts, open_kwargs[path], dtypes[path].str),
                )
            )
        return block

    def result(self, handle: _Block) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
        start = perf_counter()
        reads = [self._wait(task) for task in handle.tasks]
        wait_seconds = perf_counter() - start
        read_seconds = sum(reads)
        handle.tasks.clear()
        for lo in range(0, handle.size, TILE_NORMALIZE_TASK_TILES):
            hi = min(lo + TILE_NORMALIZE_TASK_TILES, handle.size)
            handle.tasks.append(
                self._pool.apply_async(_normalize_tile_range, (handle.slot, lo, hi))
            )
        start = perf_counter()
        normalized = [self._wait(task) for task in handle.tasks]
        wait_seconds += perf_counter() - start
        valid = np.empty(handle.size, dtype=bool)
        normalize_seconds = 0.0
        for lo, mask, seconds in normalized:
            valid[lo : lo + len(mask)] = mask
            normalize_seconds += seconds
        return (
            self._raw[handle.slot][: handle.size],
            self._normalized[handle.slot][: handle.size],
            valid,
            {
                "read_tiles": read_seconds,
                "normalize_tiles": normalize_seconds,
                "wait_tiles": wait_seconds,
            },
        )

    def release(self, handle: _Block) -> None:
        del self._blocks[handle.slot]
        # A failed result can leave sibling tasks writing. Keep the slot reserved until drain.
        if any(not task.ready() for task in handle.tasks):
            self._retired[handle.slot] = handle

    def drain(self) -> None:
        if self._lost:
            return
        for blocks in (self._retired, self._blocks):
            for block in blocks.values():
                for task in block.tasks:
                    try:
                        self._wait(task)
                    except TileWorkerLostError:
                        raise
                    except Exception as e:
                        raise_if_shutdown_requested(e)
            blocks.clear()

    def close(self) -> None:
        if self._pool is not None:
            self._manager.close_pool(self._pool)
            self._pool = None
        # The baseline holds the worker process objects: let them go with the pool.
        self._workers = []
        self._blocks.clear()
        self._retired.clear()
        self._raw.clear()
        self._normalized.clear()
        while self._buffers:
            self._manager.close_shared_memory(self._buffers[-1])
            self._buffers.pop()
