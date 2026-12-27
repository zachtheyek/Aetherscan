"""Unit tests for aetherscan.round_data (paths, manifests, startup dir cleanup, producer
protocol) and the batched memmap generation in aetherscan.data_generation."""

from __future__ import annotations

import contextlib
import os
import queue
import random
import subprocess
import sys
import threading
import time
from multiprocessing.shared_memory import SharedMemory
from types import SimpleNamespace

import numpy as np
import psutil
import pytest

from aetherscan.config import LEGACY_NORMALIZATION
from aetherscan.data_generation import (
    build_chunk_segments,
    build_segment_tasks,
    generate_round_to_memmap,
)
from aetherscan.round_data import (
    RoundDataPaths,
    RoundDataProducer,
    _default_generate,
    _is_recorded_producer,
    _producer_main,
    build_manifest,
    load_round_arrays,
    prepare_round_data_dir,
    reap_stale_producer,
    validate_done_manifest,
    write_done_manifest,
)
from aetherscan.seeding import STREAM_DATA_GEN, derive_rng

# Keep injection fast: small frequency axis, real-ish resolutions (mirrors
# tests/unit/test_data_generation.py).
_WIDTH_BIN = 128
_FREQ_RES = 2.7939677238464355  # Hz
_TIME_RES = 18.25361108  # seconds

_SIGNAL_TYPES = ["false_no_signal", "false_with_rfi", "true_only_eti", "true_eti_rfi"]


@pytest.fixture(autouse=True)
def _seed_rngs():
    random.seed(11)
    np.random.seed(11)


def _write_small_round(
    paths: RoundDataPaths, n_samples=8, width_bin=16, snr_base=10.0, dtype=np.float32
):
    """Write a tiny but structurally-complete round dataset + validated manifest."""
    os.makedirs(paths.round_dir, exist_ok=True)
    rng = np.random.default_rng(paths.round_idx + 1)
    shape = (n_samples, 6, 4, width_bin)
    for path in paths.array_paths.values():
        arr = np.lib.format.open_memmap(path, mode="w+", dtype=np.dtype(dtype), shape=shape)
        arr[:] = rng.random(shape, dtype=np.float32)
        del arr
    lognorm_shape = (n_samples, 6, 2)
    for path in paths.lognorm_paths.values():
        arr = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=lognorm_shape)
        arr[:] = rng.random(lognorm_shape, dtype=np.float32)
        del arr
    labels = np.array(
        [_SIGNAL_TYPES[i % 4] for i in range(n_samples)],
        dtype="U20",
    )
    np.save(paths.labels_path, labels)
    manifest = build_manifest(
        paths,
        n_samples=n_samples,
        snr_base=snr_base,
        snr_range=40.0,
        wall_time_s=1.0,
        chunk_count=1,
        array_dtype=str(np.dtype(dtype)),
        normalization=LEGACY_NORMALIZATION,
    )
    write_done_manifest(paths, manifest)
    return manifest


class TestRoundDataPaths:
    def test_for_round_naming(self, tmp_path):
        paths = RoundDataPaths.for_round(str(tmp_path), 3)
        assert paths.round_dir == str(tmp_path / "round_03")
        assert paths.round_idx == 3
        assert paths.done_path.endswith("round_03.done")

    def test_array_and_label_paths(self, tmp_path):
        paths = RoundDataPaths.for_round(str(tmp_path), 12)
        assert set(paths.array_paths.keys()) == {"main", "true", "false"}
        for name, path in paths.array_paths.items():
            assert path == os.path.join(paths.round_dir, f"{name}.npy")
        assert set(paths.lognorm_paths.keys()) == {"main", "true", "false"}
        for name, path in paths.lognorm_paths.items():
            assert path == os.path.join(paths.round_dir, f"{name}_lognorm.npy")
        assert paths.labels_path == os.path.join(paths.round_dir, "labels.npy")


class TestManifest:
    def test_roundtrip_validates(self, tmp_path):
        paths = RoundDataPaths.for_round(str(tmp_path), 1)
        written = _write_small_round(paths)
        manifest = validate_done_manifest(
            paths, expected_n_samples=8, expected_normalization=LEGACY_NORMALIZATION
        )
        assert manifest is not None
        assert manifest["n_samples"] == written["n_samples"] == 8
        assert manifest["round_idx"] == 1
        assert set(manifest["checksums"].keys()) == {
            "main",
            "true",
            "false",
            "main_lognorm",
            "true_lognorm",
            "false_lognorm",
            "labels",
        }

    def test_missing_done_file_invalid(self, tmp_path):
        paths = RoundDataPaths.for_round(str(tmp_path), 1)
        _write_small_round(paths)
        os.remove(paths.done_path)
        assert validate_done_manifest(paths, expected_normalization=LEGACY_NORMALIZATION) is None

    def test_array_dtype_gate(self, tmp_path):
        # A float32 round validates against a float32 expectation but must not be silently
        # reused when the config now wants float16 (and vice versa) — mid-run input-numerics
        # switches are a resume hazard, not a reuse opportunity.
        paths = RoundDataPaths.for_round(str(tmp_path), 1)
        _write_small_round(paths)
        assert (
            validate_done_manifest(
                paths, expected_array_dtype="float32", expected_normalization=LEGACY_NORMALIZATION
            )
            is not None
        )
        assert (
            validate_done_manifest(
                paths, expected_array_dtype="float16", expected_normalization=LEGACY_NORMALIZATION
            )
            is None
        )

    def test_float16_round_validates_and_gates(self, tmp_path):
        paths = RoundDataPaths.for_round(str(tmp_path), 1)
        _write_small_round(paths, dtype=np.float16)
        manifest = validate_done_manifest(
            paths, expected_array_dtype="float16", expected_normalization=LEGACY_NORMALIZATION
        )
        assert manifest is not None
        assert manifest["array_dtype"] == "float16"
        assert manifest["dtypes"]["main"] == "float16"
        # Sidecars stay float32 regardless of the cadence-array dtype
        assert manifest["dtypes"]["main_lognorm"] == "float32"
        assert (
            validate_done_manifest(
                paths, expected_array_dtype="float32", expected_normalization=LEGACY_NORMALIZATION
            )
            is None
        )

    def test_legacy_manifest_without_dtype_keys_validates_as_float32(self, tmp_path):
        # Manifests written before the dtype keys existed are all float32 rounds: they must
        # keep validating under a float32 expectation and be rejected under float16.
        paths = RoundDataPaths.for_round(str(tmp_path), 1)
        manifest = _write_small_round(paths)
        manifest.pop("dtypes")
        manifest.pop("array_dtype")
        write_done_manifest(paths, manifest)
        assert (
            validate_done_manifest(
                paths, expected_array_dtype="float32", expected_normalization=LEGACY_NORMALIZATION
            )
            is not None
        )
        assert (
            validate_done_manifest(
                paths, expected_array_dtype="float16", expected_normalization=LEGACY_NORMALIZATION
            )
            is None
        )

    def test_expected_n_samples_mismatch_invalid(self, tmp_path):
        paths = RoundDataPaths.for_round(str(tmp_path), 1)
        _write_small_round(paths, n_samples=8)
        assert (
            validate_done_manifest(
                paths, expected_n_samples=16, expected_normalization=LEGACY_NORMALIZATION
            )
            is None
        )

    def test_round_idx_mismatch_invalid(self, tmp_path):
        # A manifest written for round 1 dropped into a round-2 dir must not validate.
        paths_1 = RoundDataPaths.for_round(str(tmp_path), 1)
        manifest = _write_small_round(paths_1)
        paths_2 = RoundDataPaths.for_round(str(tmp_path), 2)
        _write_small_round(paths_2)
        write_done_manifest(paths_2, manifest)
        assert validate_done_manifest(paths_2, expected_normalization=LEGACY_NORMALIZATION) is None

    def test_missing_array_invalid(self, tmp_path):
        paths = RoundDataPaths.for_round(str(tmp_path), 1)
        _write_small_round(paths)
        os.remove(paths.true_path)
        assert validate_done_manifest(paths, expected_normalization=LEGACY_NORMALIZATION) is None

    def test_missing_lognorm_sibling_invalid(self, tmp_path):
        # A round dir predating the lognorm-sibling feature fails validation & regenerates.
        paths = RoundDataPaths.for_round(str(tmp_path), 1)
        _write_small_round(paths)
        os.remove(paths.lognorm_paths["main"])
        assert validate_done_manifest(paths, expected_normalization=LEGACY_NORMALIZATION) is None

    def test_shape_mismatch_invalid(self, tmp_path):
        paths = RoundDataPaths.for_round(str(tmp_path), 1)
        _write_small_round(paths)
        np.save(paths.main_path, np.zeros((2, 2), dtype=np.float32))
        assert validate_done_manifest(paths, expected_normalization=LEGACY_NORMALIZATION) is None

    def test_corrupted_values_invalid(self, tmp_path):
        paths = RoundDataPaths.for_round(str(tmp_path), 1)
        _write_small_round(paths)
        # Same shape, different content: the sampled-value checksum must catch it.
        arr = np.load(paths.false_path, mmap_mode="r+")
        arr[:] = arr[:] + 7.0
        arr.flush()
        del arr
        assert validate_done_manifest(paths, expected_normalization=LEGACY_NORMALIZATION) is None

    def test_corrupted_manifest_json_invalid(self, tmp_path):
        paths = RoundDataPaths.for_round(str(tmp_path), 1)
        _write_small_round(paths)
        with open(paths.done_path, "w") as f:
            f.write("{not json")
        assert validate_done_manifest(paths, expected_normalization=LEGACY_NORMALIZATION) is None

    def test_load_round_arrays_returns_memmaps(self, tmp_path):
        paths = RoundDataPaths.for_round(str(tmp_path), 1)
        _write_small_round(paths, n_samples=8, width_bin=16)
        data = load_round_arrays(paths)
        assert set(data.keys()) == {"concatenated", "true", "false", "labels", "lognorm"}
        for key in ("concatenated", "true", "false"):
            assert isinstance(data[key], np.memmap)
            assert data[key].shape == (8, 6, 4, 16)
            assert data[key].dtype == np.float32
        assert data["labels"].shape == (8,)
        assert not isinstance(data["labels"], np.memmap)
        # The main array's log-norm params are tiny and loaded eagerly
        assert data["lognorm"].shape == (8, 6, 2)
        assert not isinstance(data["lognorm"], np.memmap)


class TestPrepareRoundDataDir:
    def test_creates_missing_base_dir(self, tmp_path):
        base = tmp_path / "round_data" / "test_v1"
        prepare_round_data_dir(
            str(base), start_round=1, expected_normalization=LEGACY_NORMALIZATION
        )
        assert base.is_dir()

    def test_resume_semantics(self, tmp_path):
        base = str(tmp_path)
        # round 1: valid manifest (< start_round -> kept)
        _write_small_round(RoundDataPaths.for_round(base, 1))
        # round 2: no .done (< start_round -> deleted)
        paths_2 = RoundDataPaths.for_round(base, 2)
        _write_small_round(paths_2)
        os.remove(paths_2.done_path)
        # round 3: valid manifest but >= start_round -> deleted (regenerated by this run)
        _write_small_round(RoundDataPaths.for_round(base, 3))
        # non-round entry (stale RF dataset) -> deleted
        os.makedirs(os.path.join(base, "rf"))
        # loose file -> untouched
        with open(os.path.join(base, "stray.txt"), "w") as f:
            f.write("x")

        prepare_round_data_dir(base, start_round=3, expected_normalization=LEGACY_NORMALIZATION)

        assert os.path.isdir(os.path.join(base, "round_01"))
        assert not os.path.exists(os.path.join(base, "round_02"))
        assert not os.path.exists(os.path.join(base, "round_03"))
        assert not os.path.exists(os.path.join(base, "rf"))
        assert os.path.isfile(os.path.join(base, "stray.txt"))

    def test_fresh_run_deletes_everything(self, tmp_path):
        base = str(tmp_path)
        _write_small_round(RoundDataPaths.for_round(base, 1))
        _write_small_round(RoundDataPaths.for_round(base, 2))
        prepare_round_data_dir(base, start_round=1, expected_normalization=LEGACY_NORMALIZATION)
        assert not os.path.exists(os.path.join(base, "round_01"))
        assert not os.path.exists(os.path.join(base, "round_02"))


def _segment_coverage(segments, array_name):
    """Row indices covered by `array_name`'s segments (with multiplicity)."""
    covered = []
    for segment in segments:
        if segment.array_name == array_name:
            covered.extend(range(segment.start_idx, segment.start_idx + segment.count))
    return covered


class TestChunkSegmentsAndTasks:
    def test_segments_cover_each_array_exactly_once(self):
        segments = build_chunk_segments(chunk_start=8, chunk_size=8)
        assert len(segments) == 8
        for array_name in ("main", "false", "true"):
            covered = _segment_coverage(segments, array_name)
            assert sorted(covered) == list(range(8, 16))  # exactly once, no gaps/overlaps

    def test_main_segment_order_matches_labels(self):
        segments = build_chunk_segments(chunk_start=0, chunk_size=8)
        main_types = [s.signal_type for s in segments if s.array_name == "main"]
        assert main_types == _SIGNAL_TYPES

    def test_chunk_size_not_divisible_by_4_raises(self):
        with pytest.raises(ValueError, match="divisible by 4"):
            build_chunk_segments(chunk_start=0, chunk_size=6)

    def test_task_partitioning_covers_every_row_exactly_once(self):
        segments = build_chunk_segments(chunk_start=0, chunk_size=40)
        seed_rng = np.random.default_rng(0)
        for segment in segments:
            tasks = build_segment_tasks(
                segment,
                "arr.npy",
                3,
                10.0,
                40.0,
                _WIDTH_BIN,
                _FREQ_RES,
                _TIME_RES,
                seed_rng,
                normalization=LEGACY_NORMALIZATION,
            )
            covered = []
            for _, start_idx, count, *_rest in tasks:
                covered.extend(range(start_idx, start_idx + count))
            assert sorted(covered) == list(
                range(segment.start_idx, segment.start_idx + segment.count)
            )
            # Every task respects the max size and carries the segment's generation params
            assert all(task[2] <= 3 for task in tasks)
            assert all(task[3] == segment.create_fn_name for task in tasks)

    def test_task_size_below_one_raises(self):
        segment = build_chunk_segments(0, 4)[0]
        with pytest.raises(ValueError, match="task_size"):
            build_segment_tasks(
                segment,
                "arr.npy",
                0,
                10.0,
                40.0,
                _WIDTH_BIN,
                _FREQ_RES,
                _TIME_RES,
                np.random.default_rng(0),
                normalization=LEGACY_NORMALIZATION,
            )

    def test_task_seeds_stable_for_root_seed_and_round(self):
        """Seed-derivation stability: the same (root seed, round) always yields the same
        per-task seed sequence (the invariant reproducible generation rests on), and a
        different round yields a different one."""
        segment = build_chunk_segments(0, 8)[0]

        def _task_seeds(round_idx):
            tasks = build_segment_tasks(
                segment,
                "arr.npy",
                2,
                10.0,
                40.0,
                _WIDTH_BIN,
                _FREQ_RES,
                _TIME_RES,
                derive_rng(42, STREAM_DATA_GEN, round_idx),
                normalization=LEGACY_NORMALIZATION,
            )
            return [task[11] for task in tasks]  # per-task seed slot

        assert _task_seeds(1) == _task_seeds(1)
        assert _task_seeds(1) != _task_seeds(2)


class TestGenerateRoundToMemmap:
    @pytest.fixture
    def plate(self, make_background_npy):
        path = make_background_npy("plate.npy", n_cadences=4, width_bin=_WIDTH_BIN)
        return np.load(path)

    def test_sequential_generation_end_to_end(self, tmp_path, plate):
        paths = RoundDataPaths.for_round(str(tmp_path), 1)
        stats_segments = []
        progress = []

        manifest = generate_round_to_memmap(
            paths,
            n_samples=8,
            snr_base=10.0,
            snr_range=5.0,
            width_bin=_WIDTH_BIN,
            num_observations=6,
            time_bins=16,
            chunk_size=4,
            task_size=3,
            freq_resolution=_FREQ_RES,
            time_resolution=_TIME_RES,
            pool=None,
            backgrounds=plate,
            normalization=LEGACY_NORMALIZATION,
            round_num=1,
            stats_cb=stats_segments.append,
            progress_cb=lambda chunk, n_chunks: progress.append((chunk, n_chunks)),
        )

        # Arrays on disk with the right shape/dtype, every row populated & log-normalized
        data = load_round_arrays(paths)
        for key in ("concatenated", "true", "false"):
            arr = data[key]
            assert arr.shape == (8, 6, 16, _WIDTH_BIN)
            assert arr.dtype == np.float32
            row_maxes = arr.max(axis=(1, 2, 3))
            assert np.all(row_maxes > 0)  # no row was left unwritten
            assert float(arr.max()) <= 1.0
            assert float(arr.min()) >= 0.0

        # Labels mirror the contiguous per-chunk layout (chunk_size=4 -> quarter=1)
        assert list(data["labels"]) == _SIGNAL_TYPES + _SIGNAL_TYPES

        # Per-observation log-norm params were recorded for every array & every row
        # (range_log > 0 for chi-squared-noise inputs). This asserts the PLUMBING — params
        # populated, right shape, and a finite inversion — not an exact roundtrip: the raw
        # pre-normalization data isn't retained at generate time, so the exact
        # exp(x*range+min) == data check lives at unit level (test_create_false_not_injected).
        for name, lognorm_path in paths.lognorm_paths.items():
            params = np.load(lognorm_path)
            assert params.shape == (8, 6, 2)
            assert np.all(params[..., 1] > 0), f"{name} lognorm range_log not populated"
        main_params = np.load(paths.lognorm_paths["main"])
        recovered = np.exp(data["concatenated"][0, 0] * main_params[0, 0, 1] + main_params[0, 0, 0])
        assert np.all(np.isfinite(recovered))  # finite inversion (exp of a finite value is > 0)

        # Manifest validates and matches the generation request
        assert (
            validate_done_manifest(
                paths, expected_n_samples=8, expected_normalization=LEGACY_NORMALIZATION
            )
            is not None
        )
        assert manifest["chunk_count"] == 2
        assert manifest["snr_base"] == 10.0

        # Stats: 8 class-segments per chunk x 2 chunks; per-segment sample counts add up
        assert len(stats_segments) == 16
        for segment in stats_segments:
            assert segment["num_samples"] == len(segment["stats_list"])
            assert segment["round_number"] == 1
            assert segment["snr_range_ceil"] == 15.0
        main_total = sum(s["num_samples"] for s in stats_segments if s["signal_class"] == "main")
        false_total = sum(s["num_samples"] for s in stats_segments if s["signal_class"] == "false")
        true_total = sum(s["num_samples"] for s in stats_segments if s["signal_class"] == "true")
        assert main_total == false_total == true_total == 8

        # Signal-info keys match the signal type
        by_type = {(s["signal_class"], s["signal_type"]): s for s in stats_segments}
        assert by_type[("main", "false_no_signal")]["stats_list"][0]["signal_info"] == {}
        double_keys = set(by_type[("true", "true_eti_rfi")]["stats_list"][0]["signal_info"])
        assert any(k.startswith("eti_") for k in double_keys)
        assert any(k.startswith("rfi_") for k in double_keys)

        assert progress == [(1, 2), (2, 2)]

    def test_same_seed_regenerates_byte_identical_data(self, tmp_path, plate):
        """The same-seed-twice test docs/TESTING.md calls for: with a root seed, two
        generations of the same round are byte-identical regardless of ambient global RNG
        state (the per-task reseed in _run_memmap_task must fully determine the output)."""
        common = {
            "n_samples": 8,
            "snr_base": 10.0,
            "snr_range": 5.0,
            "width_bin": _WIDTH_BIN,
            "num_observations": 6,
            "time_bins": 16,
            "chunk_size": 4,
            "task_size": 3,
            "freq_resolution": _FREQ_RES,
            "time_resolution": _TIME_RES,
            "backgrounds": plate,
            "normalization": LEGACY_NORMALIZATION,
            "round_num": 1,
        }
        paths_a = RoundDataPaths.for_round(str(tmp_path / "a"), 1)
        paths_b = RoundDataPaths.for_round(str(tmp_path / "b"), 1)
        paths_c = RoundDataPaths.for_round(str(tmp_path / "c"), 1)

        generate_round_to_memmap(paths_a, seed=123, **common)
        # Perturb the legacy global RNGs between runs — per-task reseeding must make the
        # second run independent of ambient state
        random.seed(999)
        np.random.seed(999)
        generate_round_to_memmap(paths_b, seed=123, **common)
        generate_round_to_memmap(paths_c, seed=124, **common)

        data_a = load_round_arrays(paths_a)
        data_b = load_round_arrays(paths_b)
        data_c = load_round_arrays(paths_c)
        for key in ("concatenated", "true", "false"):
            np.testing.assert_array_equal(np.asarray(data_a[key]), np.asarray(data_b[key]))
        np.testing.assert_array_equal(data_a["labels"], data_b["labels"])
        np.testing.assert_array_equal(data_a["lognorm"], data_b["lognorm"])
        # A different root seed must produce different data
        assert not np.array_equal(
            np.asarray(data_a["concatenated"]), np.asarray(data_c["concatenated"])
        )

    def test_regeneration_clears_stale_dir(self, tmp_path, plate):
        paths = RoundDataPaths.for_round(str(tmp_path), 1)
        os.makedirs(paths.round_dir)
        stale = os.path.join(paths.round_dir, "leftover.npy")
        with open(stale, "w") as f:
            f.write("stale")
        generate_round_to_memmap(
            paths,
            n_samples=4,
            snr_base=10.0,
            snr_range=5.0,
            width_bin=_WIDTH_BIN,
            num_observations=6,
            time_bins=16,
            chunk_size=4,
            task_size=2,
            freq_resolution=_FREQ_RES,
            time_resolution=_TIME_RES,
            backgrounds=plate,
            normalization=LEGACY_NORMALIZATION,
        )
        assert not os.path.exists(stale)
        assert (
            validate_done_manifest(
                paths, expected_n_samples=4, expected_normalization=LEGACY_NORMALIZATION
            )
            is not None
        )

    def test_invalid_inputs_raise(self, tmp_path, plate):
        paths = RoundDataPaths.for_round(str(tmp_path), 1)
        common = {
            "width_bin": _WIDTH_BIN,
            "num_observations": 6,
            "time_bins": 16,
            "task_size": 2,
            "freq_resolution": _FREQ_RES,
            "time_resolution": _TIME_RES,
            "backgrounds": plate,
            "normalization": LEGACY_NORMALIZATION,
        }
        with pytest.raises(ValueError, match="n_samples"):
            generate_round_to_memmap(paths, 6, 10.0, 5.0, chunk_size=4, **common)
        with pytest.raises(ValueError, match="chunk_size"):
            generate_round_to_memmap(paths, 8, 10.0, 5.0, chunk_size=6, **common)
        with pytest.raises(ValueError, match="backgrounds"):
            generate_round_to_memmap(
                paths,
                8,
                10.0,
                5.0,
                chunk_size=4,
                **{**common, "backgrounds": None},
            )


def _stub_generate_ok(paths, round_idx, snr_base, snr_range, pool, params, stats_cb, progress_cb):
    """Producer-protocol stub: emits one stats + one progress message, returns a manifest."""
    stats_cb({"signal_class": "main", "stats_list": []})
    progress_cb(1, 1)
    return {"round_idx": round_idx, "n_samples": params["n_samples"], "stub": True}


def _stub_generate_boom(paths, round_idx, snr_base, snr_range, pool, params, stats_cb, progress_cb):
    raise RuntimeError("stub generation exploded")


class TestProducerProtocol:
    """Drive _producer_main in a thread with plain queues and a stub generate_fn — validates
    the message protocol without child processes or the setigen generation stack."""

    def _run(self, tmp_path, generate_fn, requests):
        request_queue: queue.Queue = queue.Queue()
        result_queue: queue.Queue = queue.Queue()
        params = {"base_dir": str(tmp_path), "n_samples": 8, "normalization": LEGACY_NORMALIZATION}
        for request in requests:
            request_queue.put(request)
        request_queue.put(("shutdown",))
        thread = threading.Thread(
            target=_producer_main,
            args=(request_queue, result_queue, params),
            kwargs={"generate_fn": generate_fn},
            daemon=True,
        )
        thread.start()
        thread.join(timeout=30)
        assert not thread.is_alive()
        messages = []
        while True:
            try:
                messages.append(result_queue.get_nowait())
            except queue.Empty:
                break
        return messages

    def test_generate_emits_stats_progress_timing_done(self, tmp_path):
        messages = self._run(tmp_path, _stub_generate_ok, [("generate", 1, 10, 40)])
        kinds = [m[0] for m in messages]
        # Timing precedes done (queue FIFO: the drainer records the stage span before
        # await_round unblocks)
        assert kinds == ["stats", "progress", "timing", "done", "shutdown_ack"]
        timing = messages[2]
        assert timing[1] == 1
        assert timing[2] <= timing[3]  # start_ts <= end_ts
        done = messages[3]
        assert done[1] == 1
        assert done[2]["stub"] is True

    def test_error_is_reported_and_producer_keeps_serving(self, tmp_path):
        messages = self._run(
            tmp_path,
            _stub_generate_boom,
            [("generate", 1, 10, 40), ("generate", 2, 10, 40)],
        )
        kinds = [m[0] for m in messages]
        assert kinds == ["error", "error", "shutdown_ack"]
        assert messages[0][1] == 1
        assert "stub generation exploded" in messages[0][2]
        assert messages[1][1] == 2

    def test_existing_valid_round_short_circuits(self, tmp_path):
        # A validated on-disk round must be reused: done comes back without generate_fn firing.
        _write_small_round(RoundDataPaths.for_round(str(tmp_path), 1), n_samples=8)
        messages = self._run(tmp_path, _stub_generate_boom, [("generate", 1, 10, 40)])
        kinds = [m[0] for m in messages]
        assert kinds == ["done", "shutdown_ack"]
        assert messages[0][2]["n_samples"] == 8

    def test_unknown_message_ignored(self, tmp_path):
        messages = self._run(tmp_path, _stub_generate_ok, [("bogus",)])
        assert [m[0] for m in messages] == ["shutdown_ack"]

    def test_rf_request_carries_dir_and_n_samples_overrides(self, tmp_path):
        """The RF request's overrides dict: output dir + n_samples reach the producer, and
        the request round_idx (the seed sentinel) reaches generate_fn unchanged."""
        calls = []

        def _recording_stub(
            paths, round_idx, snr_base, snr_range, pool, params, stats_cb, progress_cb
        ):
            calls.append((paths, round_idx, snr_base, snr_range, params))
            return {"round_idx": round_idx, "n_samples": params["n_samples"]}

        messages = self._run(
            tmp_path,
            _recording_stub,
            [("generate", 21, 10.0, 40.0, {"dir_name": "rf", "n_samples": 4})],
        )
        assert [m[0] for m in messages] == ["timing", "done", "shutdown_ack"]
        # Result (and timing) messages are keyed by the REQUEST round_idx — what
        # train_random_forest awaits
        assert messages[0][1] == 21
        assert messages[1][1] == 21

        ((paths, round_idx, snr_base, snr_range, params),) = calls
        # Dir override: {base_dir}/rf with paths round_idx 0 — the exact layout
        # train_random_forest's rf_paths validates (round_00.done, manifest round_idx 0)
        assert paths.round_dir == os.path.join(str(tmp_path), "rf")
        assert paths.round_idx == 0
        # Seed identity: generate_fn's round_idx (the round_num per-task seeds derive
        # from) is the request's sentinel, NOT the paths index
        assert round_idx == 21
        # Per-request n_samples override lands in the params generate_fn reads
        assert params["n_samples"] == 4
        assert (snr_base, snr_range) == (10.0, 40.0)

    def test_rf_request_short_circuits_on_validated_rf_dir(self, tmp_path):
        # Reuse must validate against the request's overridden n_samples, not the
        # producer-wide beta-VAE default (params carries n_samples=8, the request 4)
        _write_small_round(RoundDataPaths(os.path.join(str(tmp_path), "rf"), 0), n_samples=4)
        messages = self._run(
            tmp_path,
            _stub_generate_boom,
            [("generate", 21, 10, 40, {"dir_name": "rf", "n_samples": 4})],
        )
        assert [m[0] for m in messages] == ["done", "shutdown_ack"]
        assert messages[0][1] == 21
        assert messages[0][2]["n_samples"] == 4


class TestProducerRfByteIdentity:
    """The RF pre-generation correctness contract: the producer path (the REAL
    _default_generate parameter mapping through _producer_main) and train_random_forest's
    in-process fallback must produce byte-identical arrays and matching manifest
    checksums, because both call generate_round_to_memmap with the same params and derive
    per-task seeds from (root seed, STREAM_DATA_GEN, num_training_rounds+1). If this
    breaks, producer pre-generation silently changes the RF training data relative to the
    documented in-process semantics."""

    @pytest.mark.parametrize("normalization", ["legacy_split", "observation_robust_log"])
    def test_producer_rf_request_matches_in_process_generation(
        self, tmp_path, monkeypatch, make_background_npy, normalization
    ):
        plate = np.load(make_background_npy("plate.npy", n_cadences=4, width_bin=_WIDTH_BIN))
        sentinel = 4  # num_training_rounds=3 + 1; any value shared by both sides works
        common = {
            "n_samples": 8,
            "snr_base": 10.0,
            "snr_range": 5.0,
            "width_bin": _WIDTH_BIN,
            "num_observations": 6,
            "time_bins": 16,
            "chunk_size": 4,
            "task_size": 3,
            "freq_resolution": _FREQ_RES,
            "time_resolution": _TIME_RES,
            "normalization": normalization,
        }

        # In-process reference: exactly the fallback's call shape (rf/ dir, paths
        # round_idx 0, sentinel round_num, root seed)
        inproc_paths = RoundDataPaths(os.path.join(str(tmp_path), "inproc", "rf"), 0)
        inproc_stats = []
        inproc_manifest = generate_round_to_memmap(
            inproc_paths,
            backgrounds=plate,
            round_num=sentinel,
            seed=123,
            stats_cb=inproc_stats.append,
            **common,
        )

        # Producer path: the real _default_generate through the thread-driven request
        # loop. The thread producer has no pool, so generate_round_to_memmap is patched
        # to inject `backgrounds` (sequential execution) — the parameter MAPPING under
        # test is _default_generate's, which the wrapper passes through untouched.
        real_generate = generate_round_to_memmap

        def _sequential(*args, **kwargs):
            kwargs.setdefault("backgrounds", plate)
            return real_generate(*args, **kwargs)

        monkeypatch.setattr("aetherscan.data_generation.generate_round_to_memmap", _sequential)

        producer_base = os.path.join(str(tmp_path), "producer")
        params = {
            "base_dir": producer_base,
            "n_samples": 12,  # the beta-VAE per-round count — the request override must win
            "seed": 123,
            **{k: v for k, v in common.items() if k not in ("n_samples", "snr_base", "snr_range")},
        }
        request_queue: queue.Queue = queue.Queue()
        result_queue: queue.Queue = queue.Queue()
        request_queue.put(("generate", sentinel, 10.0, 5.0, {"dir_name": "rf", "n_samples": 8}))
        request_queue.put(("shutdown",))
        thread = threading.Thread(
            target=_producer_main,
            args=(request_queue, result_queue, params),
            kwargs={"generate_fn": _default_generate},
            daemon=True,
        )
        thread.start()
        thread.join(timeout=120)
        assert not thread.is_alive()
        messages = []
        while True:
            try:
                messages.append(result_queue.get_nowait())
            except queue.Empty:
                break

        done = [m for m in messages if m[0] == "done"]
        assert len(done) == 1 and done[0][1] == sentinel
        producer_manifest = done[0][2]

        # Arrays byte-identical across the two paths
        producer_paths = RoundDataPaths(os.path.join(producer_base, "rf"), 0)
        inproc = load_round_arrays(inproc_paths)
        produced = load_round_arrays(producer_paths)
        for key in ("concatenated", "true", "false"):
            np.testing.assert_array_equal(np.asarray(inproc[key]), np.asarray(produced[key]))
        np.testing.assert_array_equal(inproc["labels"], produced["labels"])
        np.testing.assert_array_equal(inproc["lognorm"], produced["lognorm"])

        # Manifests match on everything content-derived (wall_time_s/created_at may differ)
        for key in (
            "round_idx",
            "n_samples",
            "shapes",
            "dtypes",
            "array_dtype",
            "normalization",
            "snr_base",
            "snr_range",
            "checksums",
            "chunk_count",
        ):
            assert producer_manifest[key] == inproc_manifest[key], key

        # Streamed stats carry the SAME sentinel round_number as the in-process rows —
        # write_segment_stats takes round_number from the segment dict, so injection_stats
        # rows land identically whichever side generated the RF set
        stats = [m for m in messages if m[0] == "stats"]
        assert stats
        assert all(m[2]["round_number"] == sentinel for m in stats)
        assert all(s["round_number"] == sentinel for s in inproc_stats)


class TestProducerParentDeathWatch:
    """The request loop's ppid watch: an ungraceful parent death (kill -9 / OOM) never sends
    "shutdown", so the producer must notice the reparenting itself and exit (issue #141)."""

    def _start(self, tmp_path, request_queue, result_queue, parent_pid):
        thread = threading.Thread(
            target=_producer_main,
            args=(
                request_queue,
                result_queue,
                {"base_dir": str(tmp_path), "n_samples": 8, "normalization": LEGACY_NORMALIZATION},
            ),
            kwargs={
                "generate_fn": _stub_generate_ok,
                "parent_pid": parent_pid,
                "poll_interval": 0.05,
            },
            daemon=True,
        )
        thread.start()
        return thread

    def test_producer_exits_when_parent_is_gone(self, tmp_path):
        result_queue: queue.Queue = queue.Queue()
        # No message ever arrives and the captured parent PID never matches the real ppid —
        # exactly the reparented-orphan state after a parent SIGKILL.
        thread = self._start(tmp_path, queue.Queue(), result_queue, parent_pid=-1)
        thread.join(timeout=10)
        assert not thread.is_alive()
        # Parent death is not a graceful shutdown: no shutdown_ack is emitted.
        assert result_queue.empty()

    def test_producer_keeps_serving_across_empty_polls_while_parent_lives(self, tmp_path):
        request_queue: queue.Queue = queue.Queue()
        result_queue: queue.Queue = queue.Queue()
        # Matches what _producer_main would capture itself — the parent is "alive".
        thread = self._start(tmp_path, request_queue, result_queue, parent_pid=os.getppid())
        time.sleep(0.3)  # several empty polls — none may trigger an exit
        request_queue.put(("generate", 1, 10, 40))
        request_queue.put(("shutdown",))
        thread.join(timeout=10)
        assert not thread.is_alive()
        kinds = []
        while True:
            try:
                kinds.append(result_queue.get_nowait()[0])
            except queue.Empty:
                break
        assert kinds == ["stats", "progress", "timing", "done", "shutdown_ack"]


class _FakeSpawnedProcess:
    """Stand-in for _MP_CONTEXT.Process in pidfile tests — records nothing, spawns nothing."""

    def __init__(self, *args, **kwargs):
        self.pid = 31337

    def start(self):
        pass

    def join(self, timeout=None):
        pass

    def is_alive(self):
        return False


class TestProducerPidfile:
    def test_pidfile_written_on_start_and_removed_on_shutdown(self, tmp_path, monkeypatch):
        producer = RoundDataProducer(
            base_dir=str(tmp_path),
            n_samples=8,
            shm_name="unused",
            background_shape=(1, 6, 4, 16),
            background_dtype="float32",
            n_processes=1,
            width_bin=16,
            num_observations=6,
            time_bins=4,
            chunk_size=4,
            task_size=2,
            freq_resolution=_FREQ_RES,
            time_resolution=_TIME_RES,
            db=_FakeDB(),
            tag="test_v1",
            normalization=LEGACY_NORMALIZATION,
        )
        # Swap the spawn context for a no-op process AFTER construction (the queues in
        # __init__ must stay real) and keep the manager out of the way.
        monkeypatch.setattr(
            "aetherscan.round_data._MP_CONTEXT", SimpleNamespace(Process=_FakeSpawnedProcess)
        )
        monkeypatch.setattr("aetherscan.round_data.get_manager", lambda: None)

        producer.start()
        pidfile = tmp_path / "producer.pid"
        assert pidfile.read_text() == "31337"

        producer.shutdown(timeout=2.0)
        assert not pidfile.exists()


class _FakeReapChild:
    def __init__(self, pid=555, survives=False):
        self.pid = pid
        self._survives = survives
        self.killed = False

    def kill(self):
        self.killed = True

    def is_running(self):
        return self._survives or not self.killed

    def status(self):
        return "sleeping"


_SPAWN_CHILD = [
    "python",
    "-s",
    "-c",
    "from multiprocessing.spawn import spawn_main; spawn_main(tracker_fd=4, pipe_handle=6)",
    "--multiprocessing-fork",
]


class _FakeReapParent:
    """Stands in for the producer's parent; by default init, which is no Python process."""

    def __init__(self, pid=1, name="systemd", status="sleeping"):
        self.pid = pid
        self._name = name
        self._status = status

    def status(self):
        if isinstance(self._status, Exception):
            raise self._status
        return self._status

    def name(self):
        return self._name


class _FakeReapProc:
    def __init__(
        self,
        pid,
        create_time,
        children=(),
        late_children=(),
        cmdline=_SPAWN_CHILD,
        uid=None,
        status="sleeping",
        parent=None,
        terminate=None,
        survives=False,
    ):
        self.pid = pid
        self._create_time = create_time
        self._children = list(children)
        self._late_children = list(late_children)
        self._cmdline = cmdline
        self._uid = os.getuid() if uid is None else uid
        self._status = status
        self._parent = _FakeReapParent() if parent is None else parent
        self._terminate = terminate
        self._survives = survives
        self.terminated = False
        self.killed = False

    def create_time(self):
        return self._create_time

    def cmdline(self):
        if isinstance(self._cmdline, Exception):
            raise self._cmdline
        return list(self._cmdline)

    def uids(self):
        if isinstance(self._uid, Exception):
            raise self._uid
        return SimpleNamespace(real=self._uid, effective=self._uid, saved=self._uid)

    def status(self):
        if isinstance(self._status, Exception):
            raise self._status
        return self._status

    def parent(self):
        if isinstance(self._parent, Exception):
            raise self._parent
        return None if self._parent == "none" else self._parent

    def children(self, recursive=False):
        # The second look, after the grace period, also sees workers started during it.
        found = list(self._children)
        if self.terminated:
            found += self._late_children
        return found

    def terminate(self):
        if self._terminate is not None:
            raise self._terminate
        self.terminated = True

    def wait(self, timeout=None):
        pass

    def kill(self):
        self.killed = True

    def is_running(self):
        return self._survives or not self.killed


class TestReapStaleProducer:
    """The restart-race guard run before anything of a tag is touched and again by
    prepare_round_data_dir before any rmtree (psutil mocked — no real signals are sent)."""

    def _write_pidfile(self, base_dir, pid=424242):
        path = os.path.join(base_dir, "producer.pid")
        with open(path, "w") as f:
            f.write(str(pid))
        return path

    def _patch_psutil(self, monkeypatch, process_cls):
        monkeypatch.setattr(
            "aetherscan.round_data.psutil",
            SimpleNamespace(
                Process=process_cls,
                NoSuchProcess=psutil.NoSuchProcess,
                TimeoutExpired=psutil.TimeoutExpired,
                AccessDenied=psutil.AccessDenied,
                STATUS_ZOMBIE=psutil.STATUS_ZOMBIE,
            ),
        )

    def test_missing_pidfile_is_a_noop(self, tmp_path):
        reap_stale_producer(str(tmp_path))  # must not raise
        reap_stale_producer(str(tmp_path / "no-such-directory"))

    def test_dead_recorded_pid_removes_pidfile(self, tmp_path, monkeypatch):
        path = self._write_pidfile(str(tmp_path))

        def _no_such_process(pid):
            raise psutil.NoSuchProcess(pid)

        self._patch_psutil(monkeypatch, _no_such_process)
        reap_stale_producer(str(tmp_path))
        assert not os.path.exists(path)

    def test_live_recorded_producer_tree_is_reaped(self, tmp_path, monkeypatch):
        path = self._write_pidfile(str(tmp_path))
        children = [_FakeReapChild(), _FakeReapChild()]
        # Created before the pidfile was written -> genuinely the recorded producer.
        proc = _FakeReapProc(424242, os.path.getmtime(path) - 60.0, children=children)
        self._patch_psutil(monkeypatch, lambda pid: proc)
        reap_stale_producer(str(tmp_path), term_timeout=0.1)
        assert proc.terminated and proc.killed
        assert all(child.killed for child in children)
        assert not os.path.exists(path)

    def test_recycled_pid_is_left_alone(self, tmp_path, monkeypatch):
        path = self._write_pidfile(str(tmp_path))
        # Created well after the pidfile was written -> a PID recycled by an unrelated process.
        proc = _FakeReapProc(424242, os.path.getmtime(path) + 600.0)
        self._patch_psutil(monkeypatch, lambda pid: proc)
        reap_stale_producer(str(tmp_path))
        assert not proc.terminated and not proc.killed
        assert not os.path.exists(path)  # the stale pidfile is still cleared

    @pytest.mark.parametrize(
        ("written", "started", "reaped"),
        [
            (1000.0, 1030.0, True),
            (1000.0, 1060.0, True),
            (1000.0, 1061.0, False),
            # Whole seconds, as the kill script compares them: 160 <= 100 + 60.
            (100.1, 160.9, True),
            (100.9, 161.0, False),
        ],
    )
    def test_the_allowance_for_the_file_servers_clock_is_a_minute(
        self, tmp_path, monkeypatch, written, started, reaped
    ):
        # #523: the pidfile's time is the file system's clock, the start time the node's. Skew
        # must not turn a live orphan into "not the recorded process": its round directories
        # would then be deleted under it. The figure is the kill script's (PIDFILE_CLOCK_SLACK).
        path = self._write_pidfile(str(tmp_path))
        os.utime(path, (written, written))
        children = [_FakeReapChild()]
        proc = _FakeReapProc(424242, started, children=children)
        self._patch_psutil(monkeypatch, lambda pid: proc)
        reap_stale_producer(str(tmp_path), term_timeout=0.1)
        assert (proc.terminated, proc.killed) == (reaped, reaped)
        assert [child.killed for child in children] == [reaped]
        assert not os.path.exists(path)

    @pytest.mark.parametrize(
        "other",
        [
            {"uid": os.getuid() + 1},
            {"status": psutil.STATUS_ZOMBIE},
            # psutil can also report a zombie by raising (a NoSuchProcess subclass)
            {"status": psutil.ZombieProcess(424242)},
        ],
        ids=["uid", "zombie", "zombie-raised"],
    )
    def test_another_users_process_or_a_zombie_is_ruled_out(self, tmp_path, monkeypatch, other):
        path = self._write_pidfile(str(tmp_path))
        proc = _FakeReapProc(424242, os.path.getmtime(path) - 60.0, **other)
        self._patch_psutil(monkeypatch, lambda pid: proc)
        reap_stale_producer(str(tmp_path))
        assert not proc.terminated and not proc.killed
        assert not os.path.exists(path)  # ruled out: the pidfile is stale

    @pytest.mark.parametrize(
        "broken",
        [
            {"uid": psutil.AccessDenied(424242)},
            {"cmdline": psutil.AccessDenied(424242)},
            {"parent": psutil.AccessDenied(424242)},
            {"parent": _FakeReapParent(pid=4242, name="python", status=psutil.AccessDenied(4242))},
            {"terminate": psutil.AccessDenied(424242)},
        ],
        ids=["owner", "command-line", "parent", "parent-state", "signal"],
    )
    def test_an_inspection_or_a_reap_that_fails_refuses_and_keeps_the_pidfile(
        self, tmp_path, monkeypatch, broken
    ):
        # Neither confirmed gone nor ruled out: the producer may still be there. An error is
        # never read as an answer (a parent that cannot be inspected is not thereby "no live
        # main"); nothing may be cleared, and the pidfile is what lets the kill script find it.
        path = self._write_pidfile(str(tmp_path))
        proc = _FakeReapProc(424242, os.path.getmtime(path) - 60.0, **broken)
        self._patch_psutil(monkeypatch, lambda pid: proc)
        with pytest.raises(RuntimeError, match="Could not establish whether the producer"):
            reap_stale_producer(str(tmp_path), term_timeout=0.1)
        assert not proc.killed
        assert os.path.exists(path)

    def test_a_pidfile_whose_time_cannot_be_read_refuses(self, tmp_path, monkeypatch):
        # The file system that holds the directory fails the stat (ESTALE, EIO): the process
        # is alive and ours, and nothing says it is not the producer.
        path = self._write_pidfile(str(tmp_path))
        proc = _FakeReapProc(424242, 0.0)
        self._patch_psutil(monkeypatch, lambda pid: proc)

        def _stale(_path):
            raise OSError(116, "Stale file handle")

        monkeypatch.setattr("aetherscan.round_data.os.path.getmtime", _stale)
        with pytest.raises(RuntimeError, match="Could not establish whether the producer"):
            reap_stale_producer(str(tmp_path))
        assert not proc.terminated and not proc.killed
        assert os.path.exists(path)

    def test_a_pidfile_that_cannot_be_read_refuses(self, tmp_path, monkeypatch):
        # A read error says nothing about the producer it names.
        path = self._write_pidfile(str(tmp_path))
        looked_up = []
        self._patch_psutil(monkeypatch, looked_up.append)
        real_open = open

        def _io_error(file, *args, **kwargs):
            if str(file) == path:
                raise OSError(5, "Input/output error")
            return real_open(file, *args, **kwargs)

        monkeypatch.setattr("builtins.open", _io_error)
        with pytest.raises(RuntimeError, match="Could not read"):
            reap_stale_producer(str(tmp_path))
        assert looked_up == []
        assert os.path.exists(path)

    @pytest.mark.parametrize(
        "content", ["", "not-a-pid", "-1", "0", "12 34", "2147483648", "99999999999"]
    )
    def test_a_pidfile_that_names_no_process_is_removed(self, tmp_path, monkeypatch, content):
        # What the kill script calls stale: not a positive 32-bit PID. No process is looked up.
        path = self._write_pidfile(str(tmp_path), pid=content)
        looked_up = []
        self._patch_psutil(monkeypatch, looked_up.append)
        reap_stale_producer(str(tmp_path))
        assert looked_up == []
        assert not os.path.exists(path)

    @pytest.mark.parametrize("name", ["python3.12", "python", "Python", "/usr/bin/python3"])
    def test_a_live_runs_producer_is_not_reaped_and_refuses(self, tmp_path, monkeypatch, name):
        # The producer's parent is a live Python process that is not this one: the run that
        # owns this tag is still alive (the kill script's test for "not an orphan"). Stopping
        # its producer and clearing its directories is what a second start must not do.
        path = self._write_pidfile(str(tmp_path))
        children = [_FakeReapChild()]
        parent = _FakeReapParent(pid=os.getpid() + 1, name=name)
        proc = _FakeReapProc(
            424242, os.path.getmtime(path) - 60.0, children=children, parent=parent
        )
        self._patch_psutil(monkeypatch, lambda pid: proc)
        with pytest.raises(RuntimeError, match="appears to be in use") as refused:
            reap_stale_producer(str(tmp_path))
        assert f"PID {parent.pid}" in str(refused.value)
        assert f"--tag {tmp_path.name} --round-data-root {tmp_path.parent}" in str(refused.value)
        assert not proc.terminated and not proc.killed
        assert not children[0].killed
        assert os.path.exists(path)

    @pytest.mark.parametrize(
        "parent",
        [
            "none",
            _FakeReapParent(name="sinit"),
            _FakeReapParent(pid=4242, name="tmux: server"),
            # A Python parent that is a zombie, or that went during the check, is no live
            # main: the producer is an orphan.
            _FakeReapParent(pid=4242, name="python", status=psutil.STATUS_ZOMBIE),
            _FakeReapParent(pid=4242, name="python", status=psutil.NoSuchProcess(4242)),
            # A producer left by an earlier attempt of this very process is ours to stop.
            _FakeReapParent(pid=os.getpid(), name="python3.12"),
        ],
        ids=["no-parent", "sinit", "tmux", "zombie", "went", "this-process"],
    )
    def test_an_orphan_or_our_own_leftover_is_reaped(self, tmp_path, monkeypatch, parent):
        path = self._write_pidfile(str(tmp_path))
        children = [_FakeReapChild()]
        proc = _FakeReapProc(
            424242, os.path.getmtime(path) - 60.0, children=children, parent=parent
        )
        self._patch_psutil(monkeypatch, lambda pid: proc)
        reap_stale_producer(str(tmp_path), term_timeout=0.1)
        assert proc.terminated and proc.killed
        assert children[0].killed
        assert not os.path.exists(path)

    def test_a_producer_that_goes_before_the_signal_still_has_its_workers_stopped(
        self, tmp_path, monkeypatch
    ):
        # The workers were found while the producer was alive; if it exits before the
        # SIGTERM, they have been handed to init and nothing else will find them.
        path = self._write_pidfile(str(tmp_path))
        children = [_FakeReapChild(), _FakeReapChild()]
        proc = _FakeReapProc(
            424242,
            os.path.getmtime(path) - 60.0,
            children=children,
            terminate=psutil.NoSuchProcess(424242),
        )
        self._patch_psutil(monkeypatch, lambda pid: proc)
        reap_stale_producer(str(tmp_path), term_timeout=0.1)
        assert all(child.killed for child in children)
        assert not os.path.exists(path)

    def test_workers_started_during_the_grace_period_are_stopped_too(self, tmp_path, monkeypatch):
        path = self._write_pidfile(str(tmp_path))
        early, late = _FakeReapChild(pid=1), _FakeReapChild(pid=2)
        proc = _FakeReapProc(
            424242, os.path.getmtime(path) - 60.0, children=[early], late_children=[late]
        )
        self._patch_psutil(monkeypatch, lambda pid: proc)
        reap_stale_producer(str(tmp_path), term_timeout=0.1)
        assert early.killed and late.killed and proc.killed
        assert not os.path.exists(path)

    @pytest.mark.parametrize("survivor", ["producer", "worker"])
    def test_a_tree_that_outlives_the_kill_refuses(self, tmp_path, monkeypatch, survivor):
        # A signal sent is not a process gone (a writer blocked in the file system can stay
        # with the kill pending). Until the tree is seen to have stopped, nothing is cleared.
        path = self._write_pidfile(str(tmp_path))
        child = _FakeReapChild(pid=31337, survives=survivor == "worker")
        proc = _FakeReapProc(
            424242,
            os.path.getmtime(path) - 60.0,
            children=[child],
            survives=survivor == "producer",
        )
        self._patch_psutil(monkeypatch, lambda pid: proc)
        with pytest.raises(RuntimeError, match="still running") as refused:
            reap_stale_producer(str(tmp_path), term_timeout=0.1)
        assert str({"producer": 424242, "worker": 31337}[survivor]) in str(refused.value)
        assert proc.killed and child.killed
        assert os.path.exists(path)

    def test_a_killed_process_that_is_a_zombie_counts_as_stopped(self, tmp_path, monkeypatch):
        # Nobody has collected it yet, but it writes nothing.
        path = self._write_pidfile(str(tmp_path))
        proc = _FakeReapProc(424242, os.path.getmtime(path) - 60.0, survives=True)
        real_kill = proc.kill

        def _kill_leaves_a_zombie():
            real_kill()
            proc._status = psutil.STATUS_ZOMBIE

        proc.kill = _kill_leaves_a_zombie
        self._patch_psutil(monkeypatch, lambda pid: proc)
        reap_stale_producer(str(tmp_path), term_timeout=0.1)
        assert not os.path.exists(path)

    @pytest.mark.parametrize(
        "cmdline",
        [
            ["sleep", "600"],
            ["python", "-m", "aetherscan.main", "train"],
            ["python", "-c", "spawn_main()"],
            ["python", "--multiprocessing-fork"],
        ],
    )
    def test_a_process_that_is_no_spawn_child_is_left_alone(self, tmp_path, monkeypatch, cmdline):
        # The wider allowance is safe because the producer is also recognised by what it is.
        path = self._write_pidfile(str(tmp_path))
        proc = _FakeReapProc(424242, os.path.getmtime(path) - 60.0, cmdline=cmdline)
        self._patch_psutil(monkeypatch, lambda pid: proc)
        reap_stale_producer(str(tmp_path))
        assert not proc.terminated and not proc.killed
        assert not os.path.exists(path)

    @pytest.mark.parametrize("refusal", ["live-run", "undecided", "survivor"])
    def test_nothing_is_deleted_when_the_recorded_producer_cannot_be_reaped(
        self, tmp_path, monkeypatch, refusal
    ):
        # The round directories of a producer that belongs to a live run, that could not be
        # ruled out, or that did not stop stay exactly as they are: the refusal comes before
        # any rmtree.
        base = str(tmp_path)
        _write_small_round(RoundDataPaths.for_round(base, 1))
        os.makedirs(os.path.join(base, "rf"))
        pidfile = self._write_pidfile(base)
        created = os.path.getmtime(pidfile) - 60.0
        proc = {
            "live-run": lambda: _FakeReapProc(
                424242, created, parent=_FakeReapParent(pid=os.getpid() + 1, name="python3.12")
            ),
            "undecided": lambda: _FakeReapProc(
                424242, created, cmdline=psutil.AccessDenied(424242)
            ),
            "survivor": lambda: _FakeReapProc(424242, created, survives=True),
        }[refusal]()
        self._patch_psutil(monkeypatch, lambda pid: proc)
        before = sorted(os.listdir(os.path.join(base, "round_01")))

        with pytest.raises(RuntimeError):
            prepare_round_data_dir(base, start_round=1, expected_normalization=LEGACY_NORMALIZATION)

        assert sorted(os.listdir(os.path.join(base, "round_01"))) == before
        assert os.path.isdir(os.path.join(base, "rf"))
        assert os.path.exists(pidfile)


_REAL_OWNER = """
import multiprocessing
import os
import sys
import time

if __name__ == "__main__":
    child = multiprocessing.get_context("spawn").Process(target=time.sleep, args=(600,))
    child.start()
    with open(sys.argv[1] + ".tmp", "w") as f:
        f.write(str(child.pid))
    os.replace(sys.argv[1] + ".tmp", sys.argv[1])
    time.sleep(600)
"""


def _running(proc):
    try:
        return proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


class TestReapStaleProducerWithRealProcesses:
    """The same guard against real processes and the real psutil: a Python process that
    starts a spawn child, as a run starts its producer. Every signal goes to a process the
    test started and has just seen running."""

    @pytest.fixture
    def run(self, tmp_path):
        """(owner, producer, tag directory): a live Python owner and its spawn child, with
        the child recorded in the tag directory's pidfile."""
        report = tmp_path / "child.pid"
        owner = subprocess.Popen([sys.executable, "-c", _REAL_OWNER, str(report)])
        producer = None
        try:
            deadline = time.monotonic() + 60
            while not report.exists():
                assert owner.poll() is None, "the stand-in owner exited before it reported"
                assert time.monotonic() < deadline, "the stand-in owner never reported"
                time.sleep(0.05)
            producer = psutil.Process(int(report.read_text()))
            tag_dir = tmp_path / "tag"
            tag_dir.mkdir()
            (tag_dir / "producer.pid").write_text(str(producer.pid))
            assert _is_recorded_producer(producer, str(tag_dir / "producer.pid"))
            yield owner, producer, tag_dir
        finally:
            if producer is not None:
                with contextlib.suppress(psutil.Error):
                    producer.kill()
            owner.kill()
            owner.wait()

    def test_a_live_owner_refuses(self, run):
        owner, producer, tag_dir = run
        with pytest.raises(RuntimeError, match="appears to be in use") as refused:
            reap_stale_producer(str(tag_dir))
        assert f"PID {owner.pid}" in str(refused.value)
        assert _running(producer)  # nothing was signalled
        assert (tag_dir / "producer.pid").exists()

    def test_an_orphan_is_reaped(self, run):
        owner, producer, tag_dir = run
        # The owner dies ungracefully; init or a subreaper takes the producer over.
        owner.kill()
        owner.wait()
        deadline = time.monotonic() + 10
        while producer.ppid() == owner.pid and time.monotonic() < deadline:
            time.sleep(0.05)
        parent = producer.parent()
        if (
            parent is not None
            and parent.pid != os.getpid()
            and os.path.basename(parent.name()).lower().startswith("python")
        ):
            pytest.skip("orphans are handed to another Python process here")

        assert _running(producer)  # it is the reap below that ends it
        reap_stale_producer(str(tag_dir))
        assert not _running(producer)
        assert not (tag_dir / "producer.pid").exists()


class _FakeProcess:
    """Stand-in for the producer multiprocessing.Process on the main-side handle."""

    def __init__(self):
        self.alive = True
        self.pid = 4242

    def is_alive(self):
        return self.alive


class _FakeDB:
    def __init__(self):
        self.writes = []

    def write_injection_stat(self, **kwargs):
        self.writes.append(kwargs)

    def write_injection_stats_bulk(self, stats, tag=None):
        for row in stats:
            self.writes.append({**row, "tag": tag})


def _minimal_sample_info():
    stage = dict.fromkeys(
        [
            "global_mean",
            "global_median",
            "global_std",
            "global_mad",
            "global_skew",
            "global_kurtosis",
        ],
        0.5,
    )
    return {
        "background_index": 0,
        "intensity_stats": {"A": dict(stage), "B": dict(stage), "C": dict(stage)},
        "signal_info": {},
        "slope_was_clamped": False,
    }


def _minimal_segment():
    return {
        "round_number": 1,
        "chunk_number": 1,
        "signal_class": "main",
        "signal_type": "false_no_signal",
        "snr_range_floor": 10,
        "snr_range_ceil": 50,
        "num_samples": 1,
        "inject_duration": 0.1,
        "timestamp": time.time(),
        "stats_list": [_minimal_sample_info()],
    }


class TestRoundDataProducerDrainer:
    """Exercise the main-side drainer thread + await_round against a fake process, feeding
    the result queue directly (no child process involved)."""

    @pytest.fixture
    def producer(self, tmp_path):
        producer = RoundDataProducer(
            base_dir=str(tmp_path),
            n_samples=8,
            shm_name="unused",
            background_shape=(1, 6, 4, 16),
            background_dtype="float32",
            n_processes=1,
            width_bin=16,
            num_observations=6,
            time_bins=4,
            chunk_size=4,
            task_size=2,
            freq_resolution=_FREQ_RES,
            time_resolution=_TIME_RES,
            db=_FakeDB(),
            tag="test_v1",
            normalization=LEGACY_NORMALIZATION,
        )
        producer._process = _FakeProcess()
        producer._drainer = threading.Thread(target=producer._drain_results, daemon=True)
        producer._drainer.start()
        yield producer
        producer._process.alive = False
        producer._drainer.join(timeout=10)

    def test_done_unblocks_await_round(self, producer):
        producer._result_queue.put(("done", 1, {"n_samples": 8}))
        assert producer.await_round(1) == {"n_samples": 8}

    def test_error_raises_with_producer_traceback(self, producer):
        producer._result_queue.put(("error", 2, "Traceback: boom"))
        with pytest.raises(RuntimeError, match="boom"):
            producer.await_round(2)

    def test_stats_are_written_to_db_from_main_process(self, producer):
        producer._result_queue.put(("stats", 1, _minimal_segment()))
        producer._result_queue.put(("done", 1, {"n_samples": 8}))
        producer.await_round(1)
        # 18 per-sample intensity rows (6 stats x 3 stages) + 0 signal rows + 4 metadata rows
        deadline = time.time() + 10
        while len(producer._db.writes) < 22 and time.time() < deadline:
            time.sleep(0.05)
        assert len(producer._db.writes) == 22
        metadata_names = {w["stat_name"] for w in producer._db.writes if w["sample_index"] is None}
        assert metadata_names == {
            "snr_range_floor",
            "snr_range_ceil",
            "num_samples",
            "inject_duration",
        }
        assert all(w["tag"] == "test_v1" for w in producer._db.writes)

    def test_bulk_db_failure_surfaces_even_after_done_message(self, producer, monkeypatch):
        from aetherscan.db.db import DatabaseWriteError  # noqa: PLC0415

        def failed_bulk(rows, tag):
            raise DatabaseWriteError("write retry limit exceeded")

        monkeypatch.setattr(producer._db, "write_injection_stats_bulk", failed_bulk)
        producer._result_queue.put(("stats", 1, _minimal_segment()))
        producer._result_queue.put(("done", 1, {"n_samples": 8}))
        producer._result_queue.put(("done", 2, {"n_samples": 8}))
        assert producer.await_round(2) == {"n_samples": 8}
        with pytest.raises(DatabaseWriteError, match="write retry limit exceeded"):
            producer.await_round(1)

    def test_timing_message_records_stage_span(self, producer, monkeypatch):
        recorded = []

        def fake_record_stage(*args, **kwargs):
            # FIFO guard: the span must be recorded BEFORE the done message resolves the
            # round — a reversed (done-before-timing) drain order would trip this.
            assert 3 not in producer._results
            recorded.append((args, kwargs))

        monkeypatch.setattr("aetherscan.round_data.record_stage", fake_record_stage)
        producer._result_queue.put(("timing", 3, 100.0, 160.0))
        producer._result_queue.put(("done", 3, {"n_samples": 8}))
        producer.await_round(3)  # FIFO: the timing message was handled before done
        assert recorded == [
            (
                ("train.round_03.data_generation", 100.0, 160.0),
                {"tag": "test_v1", "metadata": {"source": "producer"}},
            )
        ]

    def test_producer_death_unblocks_await_round(self, producer):
        producer._process.alive = False
        with pytest.raises(RuntimeError, match="exited before producing"):
            producer.await_round(5)

    def test_request_message_shapes_stay_backward_compatible(self, producer):
        # Plain round requests keep the historical 4-tuple; only override-carrying
        # requests (the RF dataset) grow the optional trailing dict
        producer.request_generation(2, 10, 40)
        producer.request_generation(21, 10, 40, dir_name="rf", n_samples=4)
        assert producer._request_queue.get(timeout=5) == ("generate", 2, 10, 40)
        assert producer._request_queue.get(timeout=5) == (
            "generate",
            21,
            10,
            40,
            {"dir_name": "rf", "n_samples": 4},
        )

    def test_rf_timing_uses_stage_name_override(self, producer, monkeypatch):
        # The RF request's stage_name is registered main-side (naming never crosses the
        # process boundary) so its span lands under train.rf, not a nonexistent round_21
        recorded = []
        monkeypatch.setattr(
            "aetherscan.round_data.record_stage",
            lambda *args, **kwargs: recorded.append((args, kwargs)),
        )
        producer.request_generation(21, 10, 40, dir_name="rf", n_samples=4, stage_name="train.rf")
        producer._result_queue.put(("timing", 21, 100.0, 160.0))
        producer._result_queue.put(("done", 21, {"n_samples": 4}))
        producer.await_round(21)
        assert recorded == [
            (
                ("train.rf.data_generation", 100.0, 160.0),
                {"tag": "test_v1", "metadata": {"source": "producer"}},
            )
        ]


@pytest.mark.slow
class TestRoundDataProducerSpawnEndToEnd:
    """Real spawn-started producer process + real (tiny) generation against real shared
    memory — exercises the spawn pickling boundary, the child's import chain, its pool
    creation, and the stats/done/shutdown protocol for real. Both cluster-smoke failures
    this PR hit (a fork-inherited deadlocked lock; a fork-context SemLock crossing the
    spawn boundary) were only reachable through a real child process.

    COVERAGE LIMIT: this validates that spawn WORKS, not the rationale for choosing it. The
    original fork deadlock needs a thread-laden TF/NCCL parent, which pytest does not have —
    so a revert to a fork start method would still PASS here (verified: the e2e body passes
    with _MP_CONTEXT patched to fork in an idle parent). The only guard against re-introducing
    the fork deadlock is a cluster smoke; gate any change to _MP_CONTEXT / the start method on
    one. The SemLock/log-relay regression, by contrast, IS caught here (it raises at start)."""

    def test_spawned_producer_generates_round(self, tmp_path):
        rng = np.random.default_rng(11)
        plate = rng.chisquare(df=4, size=(4, 6, 16, _WIDTH_BIN)).astype(np.float32)

        shm = SharedMemory(create=True, size=plate.nbytes)
        producer = None
        try:
            shared = np.ndarray(plate.shape, dtype=plate.dtype, buffer=shm.buf)
            shared[:] = plate

            db = _FakeDB()
            producer = RoundDataProducer(
                base_dir=str(tmp_path),
                n_samples=8,
                shm_name=shm.name,
                background_shape=plate.shape,
                background_dtype=str(plate.dtype),
                n_processes=2,
                width_bin=_WIDTH_BIN,
                num_observations=6,
                time_bins=16,
                chunk_size=4,
                task_size=3,
                freq_resolution=_FREQ_RES,
                time_resolution=_TIME_RES,
                db=db,
                tag="test_v1",
                normalization=LEGACY_NORMALIZATION,
            )
            producer.start()
            producer.request_generation(1, 10, 5)
            manifest = producer.await_round(1)
            assert manifest["n_samples"] == 8

            paths = RoundDataPaths.for_round(str(tmp_path), 1)
            assert (
                validate_done_manifest(
                    paths, expected_n_samples=8, expected_normalization=LEGACY_NORMALIZATION
                )
                is not None
            )

            # Streamed stats land in the main-process drainer (DB writes stay in main)
            deadline = time.time() + 30
            while not db.writes and time.time() < deadline:
                time.sleep(0.2)
            assert db.writes

            # A second request for the already-generated round short-circuits via the manifest
            producer.request_generation(1, 10, 5)
            assert producer.await_round(1)["n_samples"] == 8
        finally:
            if producer is not None:
                producer.shutdown()
            shm.close()
            shm.unlink()


def test_normalization_manifest_gates_reuse(tmp_path):
    paths = RoundDataPaths.for_round(str(tmp_path), 1)
    manifest = _write_small_round(paths)
    assert manifest["normalization"] == {"name": "legacy_split", "version": 1}
    assert validate_done_manifest(paths, expected_normalization="legacy_split") is not None
    assert validate_done_manifest(paths, expected_normalization="cadence_minmax_log") is None

    manifest.pop("normalization")
    write_done_manifest(paths, manifest)
    assert validate_done_manifest(paths, expected_normalization="legacy_split") is not None
    assert validate_done_manifest(paths, expected_normalization="cadence_minmax_log") is None

    manifest["normalization"] = {"name": "cadence_minmax_log", "version": 1}
    write_done_manifest(paths, manifest)
    assert validate_done_manifest(paths, expected_normalization="cadence_minmax_log") is not None
    assert validate_done_manifest(paths, expected_normalization="legacy_split") is None
    manifest["normalization"]["version"] = 99
    write_done_manifest(paths, manifest)
    assert validate_done_manifest(paths, expected_normalization="cadence_minmax_log") is None
