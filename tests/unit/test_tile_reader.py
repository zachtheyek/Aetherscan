"""Exercise the tile workers against the sequential reader and normalization reference."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from itertools import count
from multiprocessing import TimeoutError
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import h5py
import numpy as np
import pytest
from test_tile_grid import STAMP_WIDTH, make_mixed_tile_cadence

from aetherscan import tile_grid, tile_reader
from aetherscan.config import LEGACY_NORMALIZATION, Config, get_config
from aetherscan.manager import init_manager
from aetherscan.manager.manager import ShutdownRequested
from aetherscan.normalization import TRANSFORMS
from aetherscan.preprocessing import _chunk_cache_kwargs


class InlineResult:
    def __init__(self, fn, args):
        self.value = self.error = None
        try:
            self.value = fn(*args)
        except Exception as e:
            self.error = e

    def ready(self):
        return True

    def get(self, timeout=None):
        if self.error is not None:
            raise self.error
        return self.value


def install_inline_tile_pool(monkeypatch, manager):
    """Run the real initializer and task functions with bytearray-backed buffers."""
    buffers = {}
    events = []
    pool = SimpleNamespace(
        apply_async=Mock(side_effect=InlineResult),
        _pool=[SimpleNamespace(pid=11), SimpleNamespace(pid=12)],
    )

    def create_shared_memory(size, name):
        events.append("allocate")
        buffers[name] = SimpleNamespace(name=name, buf=bytearray(size))
        return buffers[name]

    def create_pool(n_processes, name, initializer, initargs):
        assert n_processes == 2
        events.append("start pool")
        initializer(*initargs)
        return pool

    def close_pool(closed):
        assert closed is pool
        events.append("close pool")

    def close_shared_memory(shm):
        events.append("free")
        assert buffers.pop(shm.name) is shm

    monkeypatch.setattr(tile_reader, "_init_plain_worker", Mock())
    monkeypatch.setattr(tile_reader, "SharedMemory", Mock(side_effect=lambda name: buffers[name]))
    for name in ("_TILE_SETTINGS", "_TILE_MAPPINGS", "_TILE_RAW", "_TILE_NORMALIZED"):
        monkeypatch.setattr(tile_reader, name, None, raising=False)
    monkeypatch.setattr(manager, "create_shared_memory", Mock(side_effect=create_shared_memory))
    monkeypatch.setattr(manager, "create_pool", Mock(side_effect=create_pool))
    monkeypatch.setattr(manager, "close_pool", Mock(side_effect=close_pool))
    monkeypatch.setattr(manager, "close_shared_memory", Mock(side_effect=close_shared_memory))
    return SimpleNamespace(pool=pool, buffers=buffers, events=events)


@pytest.fixture
def cadence(tmp_path):
    config = get_config()
    config.manager.n_processes = 2
    config.inference.stamp_width = config.data.width_bin = STAMP_WIDTH
    config.data.downsample_factor = 8
    return make_mixed_tile_cadence(tmp_path, config)


@pytest.fixture
def inline_reader(cadence, monkeypatch):
    manager = init_manager()
    fake = install_inline_tile_pool(monkeypatch, manager)
    readers = []

    def make_reader(block_tiles):
        reader = tile_reader.TileBlockReader(cadence.config, block_tiles)
        readers.append(reader)
        return reader

    yield make_reader, fake
    for reader in readers:
        reader.close()


def _submit(reader, cadence, starts, *, dtypes=None, kwargs=None):
    return reader.submit(
        cadence.h5_paths,
        cadence.data_dtypes if dtypes is None else dtypes,
        {path: {} for path in cadence.h5_paths} if kwargs is None else kwargs,
        np.array(starts, dtype=np.int64),
    )


def _assert_block_matches_reference(reader, cadence, block, starts, expected_valid):
    raw, normalized, valid, timings = reader.result(block)
    reference_raw = tile_grid.read_tile_block(cadence, np.array(starts, dtype=np.int64))
    reference_norm, reference_valid = tile_grid.normalize_tile_block(reference_raw, cadence.config)
    np.testing.assert_array_equal(raw.view(np.uint32), reference_raw.view(np.uint32))
    np.testing.assert_array_equal(valid, reference_valid)
    np.testing.assert_array_equal(valid, expected_valid)
    np.testing.assert_array_equal(normalized[valid].view(np.uint32), reference_norm.view(np.uint32))
    assert set(timings) == {"read_tiles", "normalize_tiles", "wait_tiles"}
    assert all(seconds >= 0 for seconds in timings.values())


def _assert_reference(reader, cadence, starts, expected_valid):
    block = _submit(reader, cadence, starts)
    _assert_block_matches_reference(reader, cadence, block, starts, expected_valid)
    reader.release(block)


@pytest.mark.parametrize("stored", [True, False], ids=["downsampled", "native"])
@pytest.mark.parametrize("mode", [LEGACY_NORMALIZATION, *TRANSFORMS])
def test_tile_reader_matches_reference(cadence, inline_reader, monkeypatch, stored, mode):
    config = cadence.config
    config.inference.store_downsampled_stamps = stored
    config.data.normalization = mode
    # Exercise a range boundary and reassembly without allocating a 257-tile block.
    monkeypatch.setattr(tile_reader, "TILE_NORMALIZE_TASK_TILES", 2)
    make_reader, fake = inline_reader
    with monkeypatch.context() as worker:
        worker.setattr(Config, "_instance", None)
        reader = make_reader(3)
        _assert_reference(reader, cadence, [0, 2048, 4096], [True, True, True])
    assert [
        args
        for fn, args in (c.args for c in fake.pool.apply_async.call_args_list)
        if fn is tile_reader._normalize_tile_range
    ] == [(0, 0, 2), (0, 2, 3)]
    _assert_reference(reader, cadence, [8192, 10240], [True, True])
    _assert_reference(reader, cadence, [8192], [True])

    for fault in ("negative", "nonfinite", "zero"):
        if fault == "zero":
            for path in cadence.h5_paths:
                with h5py.File(path, "r+") as handle:
                    handle["data"][:, 0, STAMP_WIDTH : 2 * STAMP_WIDTH] = 0
        else:
            with h5py.File(cadence.h5_paths[0], "r+") as handle:
                width = config.data.downsample_factor
                handle["data"][0, 0, STAMP_WIDTH : STAMP_WIDTH + width] = (
                    -1 if fault == "negative" else np.inf
                )
        _assert_reference(reader, cadence, [0, STAMP_WIDTH, 2 * STAMP_WIDTH], [True, False, True])
        # An invalid tile BEFORE a valid one in the same normalisation task: every tile
        # keeps its own row of the buffer (the valid ones are not moved up).
        _assert_reference(reader, cadence, [STAMP_WIDTH, 2 * STAMP_WIDTH], [False, True])


def test_opens_each_file_once_with_the_parent_keywords(cadence, inline_reader, monkeypatch):
    make_reader, _ = inline_reader
    reader = make_reader(2)
    # Use a chunked observation large enough to override the default chunk cache.
    path = cadence.h5_paths[0]
    with h5py.File(path, "r+") as handle:
        data = handle["data"][:]
        del handle["data"]
        handle.create_dataset("data", data=data, chunks=(1, 1, data.shape[-1]))
    kwargs = {
        path: _chunk_cache_kwargs(path, cadence.config.data.time_bins) for path in cadence.h5_paths
    }
    assert kwargs[path]["rdcc_nbytes"] > 1024**2
    opened = Mock(wraps=h5py.File)
    monkeypatch.setattr(tile_reader.h5py, "File", opened)
    block = _submit(reader, cadence, [0, 2048], kwargs=kwargs)
    reader.result(block)
    assert opened.call_args_list == [call(path, "r", **kwargs[path]) for path in cadence.h5_paths]
    reader.release(block)


def test_submit_rejects_an_overlong_block_before_queuing(cadence, inline_reader):
    make_reader, fake = inline_reader
    reader = make_reader(2)

    with pytest.raises(ValueError, match="Block of 3 tiles exceeds the 2-tile buffers"):
        _submit(reader, cadence, [0, 2048, 4096])

    fake.pool.apply_async.assert_not_called()
    _assert_reference(reader, cadence, [0, 2048], [True, True])


@pytest.mark.parametrize("fault", ["short", "dtype"])
def test_worker_read_errors_name_the_file(cadence, inline_reader, fault):
    make_reader, _ = inline_reader
    reader = make_reader(1)
    dtypes = dict(cadence.data_dtypes)
    dtypes[cadence.h5_paths[0]] = np.dtype("float64")
    block = _submit(
        reader,
        cadence,
        [cadence.axis.nchans - 8] if fault == "short" else [0],
        dtypes=dtypes if fault == "dtype" else None,
    )
    with pytest.raises(ValueError, match=f"{cadence.h5_paths[0]}.*{fault}"):
        reader.result(block)
    reader.release(block)
    reader.drain()


def test_release_and_drain_after_a_failed_block(cadence, inline_reader):
    make_reader, fake = inline_reader
    reader = make_reader(1)
    bad_dtypes = dict(cadence.data_dtypes)
    bad_dtypes[cadence.h5_paths[0]] = np.dtype("float64")
    failed = _submit(reader, cadence, [0], dtypes=bad_dtypes)
    abandoned = _submit(reader, cadence, [2048])
    with pytest.raises(RuntimeError, match="No free tile block slot"):
        _submit(reader, cadence, [4096])
    with pytest.raises(ValueError, match="dtype"):
        reader.result(failed)
    reader.release(failed)
    replacement = _submit(reader, cadence, [4096])
    assert replacement.slot == failed.slot
    pending = Mock()
    pending.get.return_value = 0.0
    abandoned.tasks[0] = pending
    reader.drain()
    pending.get.assert_called_once()
    _assert_reference(reader, cadence, [4096], [True])
    reader.close()
    reader.close()
    assert fake.events == ["allocate"] * 4 + ["start pool", "close pool"] + ["free"] * 4
    assert not fake.buffers


def test_a_failed_block_keeps_its_slot_until_its_siblings_have_finished(cadence, inline_reader):
    make_reader, _ = inline_reader
    reader = make_reader(1)
    block = _submit(reader, cadence, [0])
    # The first read failed while a sibling read of the same block is still running: it may
    # still write into the slot's buffer.
    failed = SimpleNamespace(ready=lambda: True, get=Mock(side_effect=ValueError("bad read")))
    running = Mock()
    running.ready.return_value = False
    running.get.return_value = 0.0
    block.tasks[:2] = [failed, running]
    with pytest.raises(ValueError, match="bad read"):
        reader.result(block)
    reader.release(block)
    other = _submit(reader, cadence, [2048])
    assert other.slot != block.slot
    with pytest.raises(RuntimeError, match="No free tile block slot"):
        _submit(reader, cadence, [4096])
    reader.release(other)
    reader.drain()
    running.get.assert_called()
    # After the drain both slots are free again and a block read into either is correct.
    first = _submit(reader, cadence, [4096])
    second = _submit(reader, cadence, [6144])
    assert {first.slot, second.slot} == {0, 1}
    for handle, start in ((first, 4096), (second, 6144)):
        raw, _, valid, _ = reader.result(handle)
        reference = tile_grid.read_tile_block(cadence, np.array([start], dtype=np.int64))
        np.testing.assert_array_equal(raw.view(np.uint32), reference.view(np.uint32))
        assert valid.all()
        reader.release(handle)


def test_result_notices_shutdown_during_poll(cadence, inline_reader, monkeypatch):
    make_reader, fake = inline_reader
    reader = make_reader(1)
    block = _submit(reader, cadence, [0])
    fake.pool.apply_async.reset_mock()
    manager = reader._manager

    def timeout(*, timeout):
        assert 0 < timeout <= 0.1
        monkeypatch.setattr(manager, "_signal_exit_status", 143)
        raise TimeoutError

    pending = SimpleNamespace(ready=lambda: False, get=timeout)
    block.tasks[0] = pending
    with pytest.raises(ShutdownRequested):
        reader.result(block)
    fake.pool.apply_async.assert_not_called()


@pytest.mark.parametrize("replacement_pid", [11, 13], ids=["same_pid", "different_pid"])
def test_result_raises_when_a_worker_has_exited(cadence, inline_reader, replacement_pid):
    make_reader, fake = inline_reader
    reader = make_reader(1)
    block = _submit(reader, cadence, [0])
    other = _submit(reader, cadence, [2048])
    polls = 0

    def timeout(*, timeout):
        nonlocal polls
        assert timeout > 0
        polls += 1
        if polls == 3:
            fake.pool._pool[0] = SimpleNamespace(pid=replacement_pid)
        assert polls <= 50, "The reader kept waiting after its worker exited"
        raise TimeoutError

    block.tasks[0] = SimpleNamespace(ready=lambda: False, get=timeout)
    with pytest.raises(tile_reader.TileWorkerLostError, match=r"\b11\b") as lost:
        reader.result(block)
    assert polls == 3
    # The other block's reads all finished, and it is refused all the same: nothing of a
    # pool that lost a worker is handed out, and no new task is queued on it.
    queued = fake.pool.apply_async.call_count
    with pytest.raises(tile_reader.TileWorkerLostError) as refused:
        reader.result(other)
    assert str(refused.value) == str(lost.value)
    assert fake.pool.apply_async.call_count == queued
    reader.release(other)
    with pytest.raises(tile_reader.TileWorkerLostError) as refused:
        _submit(reader, cadence, [4096])
    assert str(refused.value) == str(lost.value)
    reader.release(block)
    reader.drain()
    assert polls == 3
    assert reader._retired[block.slot] is block
    reader.close()
    assert fake.events == ["allocate"] * 4 + ["start pool", "close pool"] + ["free"] * 4
    assert not fake.buffers


@pytest.mark.parametrize("reorder", [False, True])
def test_result_waits_when_the_same_workers_are_present(cadence, inline_reader, reorder):
    make_reader, fake = inline_reader
    reader = make_reader(1)
    block = _submit(reader, cadence, [0])
    if reorder:
        fake.pool._pool.reverse()
    get = Mock(side_effect=[TimeoutError, block.tasks[0].get()])
    block.tasks[0] = SimpleNamespace(ready=lambda: False, get=get)

    _, _, valid, _ = reader.result(block)

    assert valid.all()
    assert get.call_count == 2
    reader.release(block)


@pytest.mark.parametrize("worker_count", [0, 1])
def test_incomplete_worker_snapshot_closes_the_pool_and_buffers(
    cadence, inline_reader, worker_count
):
    make_reader, fake = inline_reader
    del fake.pool._pool[worker_count:]

    with pytest.raises(tile_reader.TileWorkerLostError, match="lost a worker while starting"):
        make_reader(1)

    assert fake.events == ["allocate"] * 4 + ["start pool", "close pool"] + ["free"] * 4
    assert not fake.buffers


def test_close_lets_go_of_the_worker_objects(cadence, inline_reader):
    make_reader, fake = inline_reader
    reader = make_reader(1)
    assert reader._workers == fake.pool._pool
    reader.close()
    assert reader._workers == []


def test_drain_reports_a_worker_that_exited(cadence, inline_reader):
    make_reader, fake = inline_reader
    reader = make_reader(1)
    block = _submit(reader, cadence, [0])

    pending = Mock(side_effect=[TimeoutError, AssertionError("worker loss should abort the drain")])

    def lose_worker(*, timeout):
        fake.pool._pool[1] = SimpleNamespace(pid=13)
        return pending(timeout=timeout)

    block.tasks[:2] = [
        SimpleNamespace(ready=lambda: True, get=Mock(side_effect=ValueError("bad read"))),
        SimpleNamespace(ready=lambda: False, get=lose_worker),
    ]
    with pytest.raises(ValueError, match="bad read"):
        reader.result(block)
    reader.release(block)
    with pytest.raises(tile_reader.TileWorkerLostError, match=r"\b12\b"):
        reader.drain()
    pending.assert_called_once()


@pytest.mark.parametrize(("fails_at", "allocated"), [("shared_memory", 2), ("pool", 4)])
def test_a_failed_start_frees_what_was_created(cadence, monkeypatch, fails_at, allocated):
    manager = init_manager()
    fake = install_inline_tile_pool(monkeypatch, manager)
    error = RuntimeError(f"cannot create {fails_at}")
    if fails_at == "pool":
        manager.create_pool.side_effect = error
    else:
        allocate = manager.create_shared_memory.side_effect

        def fail_third(size, name):
            if len(fake.buffers) == 2:
                raise error
            return allocate(size, name)

        manager.create_shared_memory.side_effect = fail_third

    with pytest.raises(RuntimeError) as failure:
        tile_reader.TileBlockReader(cadence.config, block_tiles=2)
    assert failure.value is error
    assert fake.events == ["allocate"] * allocated + ["free"] * allocated
    assert not fake.buffers
    assert not manager._pools
    manager.close_pool.assert_not_called()


def test_result_reports_worker_seconds_and_main_thread_wait(cadence, inline_reader, monkeypatch):
    make_reader, fake = inline_reader
    clock = count(0.0, 1.0)
    monkeypatch.setattr(tile_reader, "perf_counter", lambda: next(clock))
    monkeypatch.setattr(tile_reader, "TILE_NORMALIZE_TASK_TILES", 1)
    reader = make_reader(2)
    block = _submit(reader, cadence, [0, 2048])
    assert [task.get() for task in block.tasks] == [1.0] * len(cadence.h5_paths)
    _, _, _, timings = reader.result(block)
    normalize_count = sum(
        task.args[0] is tile_reader._normalize_tile_range
        for task in fake.pool.apply_async.call_args_list
    )
    assert normalize_count == 2
    assert timings == {
        "read_tiles": 6.0,
        "normalize_tiles": float(normalize_count),
        "wait_tiles": 2.0,
    }
    reader.release(block)


def test_real_pool_reads_a_block(cadence):
    manager = init_manager()
    reader = tile_reader.TileBlockReader(cadence.config, block_tiles=2)
    names = [shm.name for shm in reader._buffers]
    try:
        _assert_reference(reader, cadence, [0, 2048], [True, True])
    finally:
        reader.close()
    assert not manager._pools
    assert not manager._shared_memories
    for name in names:
        with pytest.raises(FileNotFoundError):
            SharedMemory(name=name)


def _gated_tile_read(args: tuple, started: Path, resume: Path) -> float:
    """Hold one real read in flight while the other slot is read by the test process."""
    started.touch()
    deadline = time.monotonic() + 60
    while not resume.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError("The test did not release the gated tile read")
        time.sleep(0.01)
    return tile_reader._read_tile_file(*args)


def test_real_pool_reads_two_blocks_and_reuses_the_released_slot(cadence, tmp_path, monkeypatch):
    starts = [[0, 2048], [4096, 6144], [8192, 10240]]
    # Only tile 0 covers this pixel. The seeded cadence has distinct data in every tile.
    with h5py.File(cadence.h5_paths[0], "r+") as handle:
        handle["data"][0, 0, 0] = np.nan
    started, resume = tmp_path / "tile_read_started", tmp_path / "tile_read_resume"

    manager = init_manager()
    monkeypatch.setattr(manager, "_signal_exit_status", manager._signal_exit_status)
    guard = threading.Timer(60, setattr, (manager, "_signal_exit_status", 143))
    reader = tile_reader.TileBlockReader(cadence.config, block_tiles=2)
    names = [shm.name for shm in reader._buffers]
    guard.start()
    try:
        first = _submit(reader, cadence, starts[0])
        apply_async = reader._pool.apply_async

        def gate_first_read(fn, args):
            if args[1] == 0:
                return apply_async(_gated_tile_read, (args, started, resume))
            return apply_async(fn, args)

        with monkeypatch.context() as gate:
            gate.setattr(reader._pool, "apply_async", gate_first_read)
            second = _submit(reader, cadence, starts[1])
        assert first.slot != second.slot
        deadline = time.monotonic() + 30
        while not started.exists():
            assert time.monotonic() < deadline, "The worker never started the gated read"
            time.sleep(0.01)

        _assert_block_matches_reference(reader, cadence, first, starts[0], [False, True])
        assert not second.tasks[0].ready()
        reader.release(first)
        resume.touch()
        third = _submit(reader, cadence, starts[2])
        assert third.slot == first.slot

        _assert_block_matches_reference(reader, cadence, second, starts[1], [True, True])
        reader.release(second)
        # Releasing the second block must leave the third one's slot reserved.
        assert reader._blocks == {third.slot: third}
        _assert_block_matches_reference(reader, cadence, third, starts[2], [True, True])
        reader.release(third)
    finally:
        resume.touch()
        guard.cancel()
        guard.join()
        reader.close()
    assert not manager._pools
    assert not manager._shared_memories
    for name in names:
        with pytest.raises(FileNotFoundError):
            SharedMemory(name=name)


def _announce_and_block(started: str, fifo: str) -> None:
    """Pool task: say which process runs it, then never return.

    At module level so that a spawned worker can import it by name.
    """
    with open(f"{started}.tmp", "w") as handle:
        handle.write(str(os.getpid()))
    os.replace(f"{started}.tmp", started)
    os.open(fifo, os.O_RDONLY)  # Nothing ever opens the pipe for writing: this blocks.


def test_real_pool_reports_a_killed_worker(cadence, tmp_path, monkeypatch):
    fifo = str(tmp_path / "never_written")
    os.mkfifo(fifo)
    started = tmp_path / "started"
    manager = init_manager()
    # One worker, killed while it is inside a task. (A worker killed while it waits for a
    # task, or while it sends a result, dies holding one of the pool's queue locks, and
    # closing the pool then waits out the manager's terminate and join timeouts.)
    cadence.config.manager.n_processes = 1
    # If the detection ever regresses, end the wait as a stop request would, not by hanging.
    monkeypatch.setattr(manager, "_signal_exit_status", manager._signal_exit_status)
    guard = threading.Timer(60, setattr, (manager, "_signal_exit_status", 143))
    reader = tile_reader.TileBlockReader(cadence.config, block_tiles=2)
    guard.start()
    try:
        names = [shm.name for shm in reader._buffers]
        block = _submit(reader, cadence, [0, 2048])
        # One more task for the block, waited for first: it reports its process and blocks.
        blocked = reader._pool.apply_async(_announce_and_block, (str(started), fifo))
        block.tasks.insert(0, blocked)
        deadline = time.monotonic() + 30
        while not started.exists():
            assert time.monotonic() < deadline, "The worker never started the blocking task"
            time.sleep(0.02)
        worker = int(started.read_text())
        assert [process.pid for process in reader._workers] == [worker]
        os.kill(worker, signal.SIGKILL)

        with pytest.raises(tile_reader.TileWorkerLostError, match=rf"\b{worker}\b"):
            reader.result(block)
        assert not blocked.ready()
        with pytest.raises(tile_reader.TileWorkerLostError):
            _submit(reader, cadence, [4096])
        reader.release(block)
        reader.drain()
        closing = time.monotonic()
        reader.close()
        # The worker held neither queue lock when it died, so the pool closes at once.
        assert time.monotonic() - closing < cadence.config.manager.pool_terminate_timeout
    finally:
        guard.cancel()
        guard.join()
        reader.close()
    assert not manager._pools
    assert not manager._shared_memories
    for name in names:
        with pytest.raises(FileNotFoundError):
            SharedMemory(name=name)


def test_tile_reader_import_without_tensorflow():
    process = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.modules['tensorflow'] = None; import aetherscan.tile_reader",
        ],
        env={**os.environ, "PYTHONPATH": "src"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert process.returncode == 0, process.stderr
