"""Unit tests for aetherscan.round_data (paths, manifests, startup dir cleanup, producer
protocol) and the batched memmap generation in aetherscan.data_generation."""

from __future__ import annotations

import contextlib
import json
import os
import queue
import random
import signal
import subprocess
import sys
import threading
import time
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import psutil
import pytest

from aetherscan.config import LEGACY_NORMALIZATION, get_config
from aetherscan.data_generation import (
    DataGenerator,
    build_chunk_segments,
    build_segment_tasks,
    generate_round_to_memmap,
)
from aetherscan.owned_tmp import process_identity
from aetherscan.round_data import (
    RoundDataPaths,
    RoundDataProducer,
    _default_generate,
    _producer_main,
    _write_producer_record,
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


@pytest.mark.parametrize("normalization", ["legacy_split", "observation_robust_log"])
def test_producer_vae_round_matches_in_process_generation(
    tmp_path, monkeypatch, make_background_npy, normalization
):
    from aetherscan.train import TrainingPipeline  # noqa: PLC0415

    width_bin = 16
    plate = np.load(make_background_npy("plate.npy", n_cadences=2, width_bin=width_bin))
    config = get_config()
    config.data.width_bin = width_bin * config.data.downsample_factor
    config.data.normalization = normalization
    config.manager.n_processes = 1
    config.reproducibility.seed = 123
    config.training.num_training_rounds = 1
    config.training.num_samples_beta_vae = 8
    config.training.signal_injection_chunk_size = 4
    config.training.data_gen_task_size = 1
    config.training.round_array_dtype = "float16"
    # DataGenerator enforces this shape match at construction.
    assert plate.shape[1:3] == (config.data.num_observations, config.data.time_bins)
    monkeypatch.setattr("aetherscan.data_generation.get_db", _FakeDB)
    monkeypatch.setattr("aetherscan.data_generation.get_manager", object)
    generator = DataGenerator(plate)
    pipeline = TrainingPipeline.__new__(TrainingPipeline)
    pipeline.config = config
    pipeline.data_generator = generator
    pipeline.db = generator.db
    pipeline._round_data_base_dir = str(tmp_path / "producer")

    inproc_stats = []
    monkeypatch.setattr(
        "aetherscan.data_generation.write_segment_stats",
        lambda _db, _tag, segment: inproc_stats.append(segment),
    )
    snr_base, snr_range = pipeline._calculate_curriculum_snr(0)
    inproc_paths = RoundDataPaths.for_round(str(tmp_path / "inproc"), 1)
    generator.generate_round(
        inproc_paths, config.training.num_samples_beta_vae, snr_base, snr_range, 1
    )

    # Use the real default generator in the request loop, with the plates supplied
    # directly because the test thread has no shared-memory worker pool.
    def _sequential(*args, **kwargs):
        kwargs.setdefault("backgrounds", plate)
        return generate_round_to_memmap(*args, **kwargs)

    monkeypatch.setattr("aetherscan.data_generation.generate_round_to_memmap", _sequential)
    with monkeypatch.context() as patch:
        patch.setattr(generator, "shm", SimpleNamespace(name="unused"))
        patch.setattr(generator, "n_processes", 2)
        # Spawn-context queues can start Python's resource tracker even without start().
        # The constructor takes its queues from the module's context and nothing else.
        patch.setattr("aetherscan.round_data._MP_CONTEXT", SimpleNamespace(Queue=queue.Queue))
        producer = RoundDataProducer(**pipeline._round_producer_kwargs(None))
    producer.request_generation(1, snr_base, snr_range)
    producer._request_queue.put(("shutdown",))
    thread = threading.Thread(
        target=_producer_main,
        args=(producer._request_queue, producer._result_queue, producer._params),
        kwargs={"generate_fn": _default_generate},
        daemon=True,
    )
    thread.start()
    thread.join(timeout=120)
    assert not thread.is_alive()
    messages = []
    while not producer._result_queue.empty():
        messages.append(producer._result_queue.get_nowait())
    assert [message[:2] for message in messages if message[0] == "done"] == [("done", 1)], messages

    producer_paths = RoundDataPaths.for_round(pipeline._round_data_base_dir, 1)
    _assert_round_data_equal(inproc_paths, producer_paths)

    producer_stats = [message[2] for message in messages if message[0] == "stats"]
    assert inproc_stats and all(segment["round_number"] == 1 for segment in inproc_stats)
    # Timestamps and elapsed times are specific to each generation attempt.
    for segment in (*producer_stats, *inproc_stats):
        del segment["timestamp"], segment["inject_duration"]
    np.testing.assert_equal(producer_stats, inproc_stats)


def _assert_round_data_equal(inproc_paths: RoundDataPaths, producer_paths: RoundDataPaths):
    inproc_files = sorted(Path(inproc_paths.round_dir).glob("*.npy"))
    producer_files = sorted(Path(producer_paths.round_dir).glob("*.npy"))
    assert inproc_files, inproc_paths.round_dir
    assert [path.name for path in producer_files] == [path.name for path in inproc_files]
    for expected, produced in zip(inproc_files, producer_files, strict=True):
        assert expected.read_bytes() == produced.read_bytes(), produced.name

    inproc_manifest = json.loads(Path(inproc_paths.done_path).read_text())
    producer_manifest = json.loads(Path(producer_paths.done_path).read_text())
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

    alive = False
    exitcode = 0

    def is_alive(self):
        return self.alive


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

        identities = {31337: ("node-ns1-b0000000", 7000), os.getpid(): ("node-ns1-b0000000", 6000)}
        monkeypatch.setattr("aetherscan.round_data.process_identity", identities.get)

        producer.start()
        pidfile = tmp_path / "producer.pid"
        assert pidfile.read_text() == "31337"
        with open(tmp_path / "producer.json") as f:
            assert json.load(f) == {
                "scope": "node-ns1-b0000000",
                "pid": 31337,
                "start": 7000,
                "main_pid": os.getpid(),
                "main_start": 6000,
            }

        producer.shutdown(timeout=2.0)
        assert not pidfile.exists()
        assert not (tmp_path / "producer.json").exists()

    @pytest.mark.parametrize(
        ("escalated", "exitcode", "reported"),
        [
            (False, 0, False),
            (False, 1, True),  # it abandoned its own teardown, or failed
            (False, -15, True),  # a signal that shutdown() did not send
            (True, -15, False),  # shutdown()'s own SIGTERM: routine, no news
            (True, -9, False),  # and its own SIGKILL
            (True, 1, True),  # its deadline came first, in the middle of the escalation
        ],
    )
    def test_shutdown_reports_a_producer_that_did_not_end_cleanly(
        self, tmp_path, monkeypatch, caplog, escalated, exitcode, reported
    ):
        """A producer that abandons its own pool teardown leaves with status 1 and can say
        nothing on the way (#524): its exit status is the only trace, and the main process
        logs it. A signal that shutdown() sent itself is not reported: escalation is a
        routine way to end a producer that is in the middle of a generation."""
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

        class _Ended(_FakeSpawnedProcess):
            alive = escalated  # still there after the first wait: shutdown() ends it

            def terminate(self):
                self.alive = False

        _Ended.exitcode = exitcode
        monkeypatch.setattr("aetherscan.round_data._MP_CONTEXT", SimpleNamespace(Process=_Ended))
        monkeypatch.setattr("aetherscan.round_data.get_manager", lambda: None)
        identities = {31337: ("node-ns1-b0000000", 7000), os.getpid(): ("node-ns1-b0000000", 6000)}
        monkeypatch.setattr("aetherscan.round_data.process_identity", identities.get)
        producer.start()
        with caplog.at_level("WARNING", logger="aetherscan.round_data"):
            producer.shutdown(timeout=2.0)
        assert (f"exit status {exitcode}" in caplog.text) is reported
        assert _producer_files(tmp_path) == []  # it has ended: its files go either way

    @pytest.mark.parametrize("swept", [True, False])
    def test_a_producer_that_does_not_stop_keeps_its_files(
        self, tmp_path, monkeypatch, caplog, swept
    ):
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

        signals = []

        class _Unkillable(_FakeSpawnedProcess):
            alive = True

            def terminate(self):
                signals.append("terminate")

            def kill(self):
                signals.append("kill")

        monkeypatch.setattr(
            "aetherscan.round_data._MP_CONTEXT", SimpleNamespace(Process=_Unkillable)
        )
        monkeypatch.setattr("aetherscan.round_data.get_manager", lambda: None)

        def _sweep(self):
            signals.append("children")
            return swept

        monkeypatch.setattr(RoundDataProducer, "_kill_children", _sweep)
        identities = {31337: ("node-ns1-b0000000", 7000), os.getpid(): ("node-ns1-b0000000", 6000)}
        monkeypatch.setattr("aetherscan.round_data.process_identity", identities.get)
        producer.start()
        with caplog.at_level("ERROR", logger="aetherscan.round_data"):
            producer.shutdown(timeout=0.1)
        # Without a manager the escalation is shutdown()'s own: the producer's children go
        # while it still identifies them, then the producer. If they could not be inspected
        # the producer is not killed: that would orphan them and take its files with it.
        assert signals == ["terminate", "children"] + ["kill"] * swept
        assert ("could not be inspected" in caplog.text) is not swept
        # The next start still has to know of it.
        assert _producer_files(tmp_path) == ["producer.json", "producer.pid"]
        assert "did not stop" in caplog.text

    def test_a_record_that_cannot_be_written_does_not_cost_the_pidfile(
        self, tmp_path, monkeypatch, caplog
    ):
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
        monkeypatch.setattr(
            "aetherscan.round_data._MP_CONTEXT", SimpleNamespace(Process=_FakeSpawnedProcess)
        )
        monkeypatch.setattr("aetherscan.round_data.get_manager", lambda: None)

        def _no_space(record, base_dir):
            raise OSError(28, "No space left on device")

        monkeypatch.setattr("aetherscan.round_data._save_producer_record", _no_space)
        identities = {31337: ("node-ns1-b0000000", 7000), os.getpid(): ("node-ns1-b0000000", 6000)}
        monkeypatch.setattr("aetherscan.round_data.process_identity", identities.get)
        with caplog.at_level("WARNING", logger="aetherscan.round_data"):
            producer.start()
        try:
            assert (tmp_path / "producer.pid").read_text() == "31337"
            assert not (tmp_path / "producer.json").exists()
            assert "Failed to write the producer record" in caplog.text
        finally:
            producer.shutdown(timeout=2.0)


_SPAWN_CHILD = [
    "python",
    "-s",
    "-c",
    "from multiprocessing.spawn import spawn_main; spawn_main(tracker_fd=4, pipe_handle=6)",
    "--multiprocessing-fork",
]
_SCOPE = "node-ns1-b0000000"


class _FakeReapProc:
    """One entry of _FakeProcessTable: what the guard asks of psutil, and what it did to it.
    Like a psutil handle, it stands for one process: once another process holds its PID, the
    calls that psutil guards against PID reuse raise, and the unguarded ones read whatever
    holds the PID now."""

    def __init__(self, table, pid, start, **spec):
        self._table = table
        self.pid = pid
        self.start = start
        self._ppid = spec.get("ppid", 1)
        self._status = spec.get("status", "sleeping")
        self._children = list(spec.get("children", ()))
        self._late_children = list(spec.get("late_children", ()))
        self._survives = spec.get("survives", False)
        self._zombie_when_killed = spec.get("zombie_when_killed", False)
        self._dies_after_checks = spec.get("dies_after_checks", 0)
        self._scan_replaced_by = spec.get("scan_replaced_by")
        self._on_terminate = spec.get("on_terminate")
        self._exits_on_term = spec.get("exits_on_term", False)
        self._exits_after_scan = spec.get("exits_after_scan", False)
        self._terminate = spec.get("terminate")
        self._kill = spec.get("kill")
        self._cmdline = spec.get("cmdline", _SPAWN_CHILD)
        self._uid = spec.get("uid", os.getuid())
        self._create_time = spec.get("create_time", 0.0)
        self.terminated = False
        self.killed = False

    def _raise_or_return(self, value):
        if isinstance(value, Exception):
            raise value
        return value

    def _holder(self):
        holder = self._table.live.get(self.pid)
        if holder is None:
            raise psutil.NoSuchProcess(self.pid)
        return holder

    def _guard(self):
        if self._table.live.get(self.pid) is not self:
            raise psutil.NoSuchProcess(self.pid)

    def is_running(self):
        return self._table.live.get(self.pid) is self

    def status(self):
        return self._raise_or_return(self._holder()._status)

    def ppid(self):
        self._guard()
        return self._raise_or_return(self._ppid)

    def uids(self):
        uid = self._raise_or_return(self._uid)
        return SimpleNamespace(real=uid, effective=uid, saved=uid)

    def create_time(self):
        return self._create_time

    def cmdline(self):
        return list(self._raise_or_return(self._cmdline))

    def children(self, recursive=False):
        self._guard()
        if self._scan_replaced_by is not None:
            # psutil has checked this handle; while it scans the process table for children,
            # the process exits and another one, with a child of its own, takes the PID.
            other = self._table.live[self.pid] = self._scan_replaced_by
            return list(other._children)
        # The second look, after the grace period, also sees workers started during it.
        found = list(self._children)
        if self.terminated:
            found += self._late_children
        found = [child for child in found if child.is_running()]
        if self._exits_after_scan:
            del self._table.live[self.pid]
        return found

    def terminate(self):
        self._guard()
        if self._terminate is not None:
            raise self._terminate
        self.terminated = True
        self._table.signals.append(("TERM", self.pid))
        if self._on_terminate is not None:
            self._on_terminate()
        if self._exits_on_term:
            del self._table.live[self.pid]

    def wait(self, timeout=None):
        pass

    def kill(self):
        self._guard()
        if self._kill is not None:
            raise self._kill
        if self._table.before_kill is not None:
            self._table.before_kill(self.pid)
        self.killed = True
        self._table.kills.append(self.pid)
        self._table.signals.append(("KILL", self.pid))
        if self._zombie_when_killed:
            self._status = psutil.STATUS_ZOMBIE
        elif self._dies_after_checks:
            self._table.dying[self.pid] = self._dies_after_checks
        elif not self._survives:
            del self._table.live[self.pid]


class _FakeProcessTable:
    """Stands in for the process table: psutil and the identity helpers read from it."""

    def __init__(self, monkeypatch, scope=_SCOPE):
        self.live = {}
        self.kills = []
        self.signals = []
        self.lookups = []
        self.replace_after_check = {}
        self.replace_after_identity = {}
        self.dying = {}
        self.before_kill = None
        monkeypatch.setattr(
            "aetherscan.round_data.psutil",
            SimpleNamespace(
                Process=self._process,
                Error=psutil.Error,
                NoSuchProcess=psutil.NoSuchProcess,
                TimeoutExpired=psutil.TimeoutExpired,
                AccessDenied=psutil.AccessDenied,
                STATUS_ZOMBIE=psutil.STATUS_ZOMBIE,
                STATUS_DEAD=psutil.STATUS_DEAD,
            ),
        )
        monkeypatch.setattr("aetherscan.round_data.owner_scope", lambda: scope)
        monkeypatch.setattr("aetherscan.round_data.process_identity", self._identity)
        monkeypatch.setattr("aetherscan.round_data.process_is_live", self._is_live)
        # This table is the one the guard reads, so it is "ours": the real answer compares the
        # kernel's record with os.getpid(), which a test here replaces.
        monkeypatch.setattr("aetherscan.round_data.process_table_is_ours", lambda: True)

    def add(self, pid, start, **spec):
        proc = self.live[pid] = _FakeReapProc(self, pid, start, **spec)
        return proc

    def _process(self, pid):
        self.lookups.append(pid)
        if pid not in self.live:
            raise psutil.NoSuchProcess(pid)
        return self.live[pid]

    def _identity(self, pid):
        self.lookups.append(pid)
        if pid in self.replace_after_identity:
            # The process exited before this look; another one holds its PID by now.
            self.live[pid] = self.replace_after_identity.pop(pid)
        return (_SCOPE, self.live[pid].start) if pid in self.live else None

    def _is_live(self, pid, start):
        self.lookups.append(pid)
        if pid in self.dying:
            # A killed process that is still there for a few looks.
            self.dying[pid] -= 1
            if self.dying[pid] == 0:
                del self.dying[pid], self.live[pid]
        proc = self.live.get(pid)
        if proc is not None and isinstance(proc.start, Exception):
            raise proc.start
        answer = proc is not None and proc.start == start
        if answer and pid in self.replace_after_check:
            # The process exits and another takes its PID right after this look.
            self.live[pid] = self.replace_after_check.pop(pid)
        return answer


_PRODUCER, _MAIN = 424242, 515151


def _write_record(base_dir, scope=_SCOPE, pid=_PRODUCER, start=7000, main_start=6000, **extra):
    record = {
        "scope": scope,
        "pid": pid,
        "start": start,
        "main_pid": _MAIN,
        "main_start": main_start,
        **extra,
    }
    path = os.path.join(str(base_dir), "producer.json")
    with open(path, "w") as f:
        json.dump(record, f)
    with open(os.path.join(str(base_dir), "producer.pid"), "w") as f:
        f.write(str(pid))
    return path


def _producer_files(base_dir):
    return sorted(name for name in os.listdir(str(base_dir)) if name.startswith("producer."))


class TestReapRecordedProducer:
    """The restart-race guard with a producer record: every process is identified by its PID
    and start time, so nothing is signalled on a PID alone (the process table is a stand-in —
    no real signals are sent)."""

    def test_no_files_is_a_noop(self, tmp_path):
        reap_stale_producer(str(tmp_path))  # must not raise
        reap_stale_producer(str(tmp_path / "no-such-directory"))

    def test_a_producer_that_is_gone_leaves_nothing_to_do(self, tmp_path, monkeypatch):
        table = _FakeProcessTable(monkeypatch)
        _write_record(tmp_path)
        reap_stale_producer(str(tmp_path))
        assert table.kills == []
        assert _producer_files(tmp_path) == []

    @pytest.mark.parametrize("ppid", [1, _MAIN])
    def test_a_process_that_only_took_the_pid_is_never_signalled(self, tmp_path, monkeypatch, ppid):
        # #523's hard case: the producer is gone and another process holds its PID. Whatever
        # it is (here: a spawn child like the producer, orphaned or not, started in the same
        # second), its start time is not the recorded one, so it is not the producer.
        table = _FakeProcessTable(monkeypatch)
        _write_record(tmp_path, start=7000)
        other = table.add(_PRODUCER, 7001, ppid=ppid, children=[table.add(31337, 7002)])
        table.add(_MAIN, 6000)
        reap_stale_producer(str(tmp_path))
        assert not other.terminated and table.kills == []
        assert _producer_files(tmp_path) == []

    @pytest.mark.parametrize(
        "main",
        [None, {"start": 6000, "ppid": 1}, {"start": 6001}],
        ids=["main-gone", "handed-to-init", "main-pid-reused"],
    )
    def test_an_orphan_is_reaped(self, tmp_path, monkeypatch, main):
        # No main, a main that is no longer its parent, or another process on the main's PID:
        # the main that started this producer is gone.
        table = _FakeProcessTable(monkeypatch)
        _write_record(tmp_path)
        workers = [table.add(1001, 7100), table.add(1002, 7101)]
        ppid = 1
        if main is not None:
            ppid = main.pop("ppid", _MAIN)
            table.add(_MAIN, **main)
        producer = table.add(_PRODUCER, 7000, ppid=ppid, children=workers)
        reap_stale_producer(str(tmp_path), term_timeout=0.1)
        assert producer.terminated
        assert sorted(table.kills) == [1001, 1002, _PRODUCER]
        assert _producer_files(tmp_path) == []

    def test_the_producer_of_a_live_run_is_not_signalled_and_refuses(self, tmp_path, monkeypatch):
        # Its parent is the very main that started it: the run that owns this tag is alive.
        table = _FakeProcessTable(monkeypatch)
        _write_record(tmp_path)
        table.add(_MAIN, 6000)
        producer = table.add(_PRODUCER, 7000, ppid=_MAIN, children=[table.add(1001, 7100)])
        with pytest.raises(RuntimeError, match="is in use") as refused:
            reap_stale_producer(str(tmp_path))
        assert f"(PID {_MAIN})" in str(refused.value)
        assert f"--tag {tmp_path.name} --round-data-root {tmp_path.parent}" in str(refused.value)
        assert not producer.terminated and table.kills == []
        assert _producer_files(tmp_path) == ["producer.json", "producer.pid"]

    def test_a_producer_left_by_this_very_process_is_reaped(self, tmp_path, monkeypatch):
        # An earlier attempt of this process started it and did not get to shut it down.
        table = _FakeProcessTable(monkeypatch)
        monkeypatch.setattr("aetherscan.round_data.os.getpid", lambda: _MAIN)
        _write_record(tmp_path)
        table.add(_MAIN, 6000)
        producer = table.add(_PRODUCER, 7000, ppid=_MAIN)
        reap_stale_producer(str(tmp_path), term_timeout=0.1)
        assert producer.terminated and table.kills == [_PRODUCER]
        assert _producer_files(tmp_path) == []

    @pytest.mark.parametrize(
        "status", [psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD], ids=["zombie", "dead"]
    )
    def test_an_exited_producer_counts_as_stopped(self, tmp_path, monkeypatch, status):
        # A process that has exited can be reported as a zombie or as "dead" before it
        # disappears (#649). Neither is running, and neither is sent a signal.
        table = _FakeProcessTable(monkeypatch)
        _write_record(tmp_path)
        table.add(_PRODUCER, 7000, status=status)
        reap_stale_producer(str(tmp_path))
        assert table.signals == []
        assert _producer_files(tmp_path) == []

    def test_a_record_from_another_host_container_or_boot_is_dropped(self, tmp_path, monkeypatch):
        # Its PIDs name nothing here; a process that happens to hold one is not looked at.
        table = _FakeProcessTable(monkeypatch)
        _write_record(tmp_path, scope="node-ns2-b0000000")
        table.add(_PRODUCER, 7000)
        reap_stale_producer(str(tmp_path))
        assert table.lookups == [] and table.kills == []
        assert _producer_files(tmp_path) == []

    def test_workers_found_before_and_after_the_grace_period_are_stopped(
        self, tmp_path, monkeypatch
    ):
        table = _FakeProcessTable(monkeypatch)
        _write_record(tmp_path)
        early, late = table.add(1001, 7100), table.add(1002, 7900)
        table.add(_PRODUCER, 7000, children=[early], late_children=[late])
        reap_stale_producer(str(tmp_path), term_timeout=0.1)
        # The producer first: a pool that is still running replaces a worker that is killed.
        assert table.kills == [_PRODUCER, 1001, 1002]
        assert _producer_files(tmp_path) == []

    def test_a_producer_that_goes_before_the_signal_still_has_its_workers_stopped(
        self, tmp_path, monkeypatch
    ):
        # The workers were found while the producer was alive; if it exits before the
        # SIGTERM, they have been handed to init and nothing else will find them.
        table = _FakeProcessTable(monkeypatch)
        _write_record(tmp_path)
        workers = [table.add(1001, 7100), table.add(1002, 7101)]
        table.add(_PRODUCER, 7000, children=workers, terminate=psutil.NoSuchProcess(_PRODUCER))
        reap_stale_producer(str(tmp_path), term_timeout=0.1)
        assert {1001, 1002} <= set(table.kills)
        assert _producer_files(tmp_path) == []

    def test_a_worker_that_outlives_the_kill_refuses_until_it_is_gone(self, tmp_path, monkeypatch):
        # A signal sent is not a process gone (a writer blocked in the file system can stay
        # with the kill pending). The refusal must hold on the next attempt too, when the
        # producer itself is gone and only the record still knows of the worker.
        table = _FakeProcessTable(monkeypatch)
        path = _write_record(tmp_path)
        table.add(_PRODUCER, 7000, children=[table.add(1001, 7100, survives=True)])

        with pytest.raises(RuntimeError, match="still running") as refused:
            reap_stale_producer(str(tmp_path), term_timeout=0.1)
        assert "(1001)" in str(refused.value)
        assert _PRODUCER not in table.live
        with open(path) as f:
            assert json.load(f)["stopping"] == [[1001, 7100]]

        with pytest.raises(RuntimeError, match="still running"):
            reap_stale_producer(str(tmp_path), term_timeout=0.1)
        assert table.kills == [_PRODUCER, 1001, 1001]  # signalled again
        assert _producer_files(tmp_path) == ["producer.json", "producer.pid"]

        del table.live[1001]
        reap_stale_producer(str(tmp_path), term_timeout=0.1)
        assert _producer_files(tmp_path) == []

    def test_what_is_to_be_stopped_is_recorded_before_the_first_signal(self, tmp_path, monkeypatch):
        table = _FakeProcessTable(monkeypatch)
        path = _write_record(tmp_path)
        producer = table.add(_PRODUCER, 7000, children=[table.add(1001, 7100)])
        seen = []
        real_terminate = producer.terminate

        def _terminate():
            with open(path) as f:
                seen.append((json.load(f)["stopping"], list(table.signals)))
            real_terminate()

        producer.terminate = _terminate
        reap_stale_producer(str(tmp_path), term_timeout=0.1)
        assert seen == [([[_PRODUCER, 7000], [1001, 7100]], [])]

    def test_a_process_that_cannot_be_killed_does_not_spare_the_others(
        self, tmp_path, monkeypatch, caplog
    ):
        # One worker cannot be signalled this time. The others are still killed, the attempt
        # is not read as a success, and the next attempt still knows of the one left although
        # the producer is gone by then.
        table = _FakeProcessTable(monkeypatch)
        _write_record(tmp_path)
        stubborn = table.add(1001, 7100, kill=psutil.AccessDenied(1001))
        table.add(_PRODUCER, 7000, children=[stubborn, table.add(1002, 7101)])
        with (
            caplog.at_level("WARNING", logger="aetherscan.round_data"),
            pytest.raises(RuntimeError, match="Could not establish whether the producer"),
        ):
            reap_stale_producer(str(tmp_path), term_timeout=0.1)
        assert table.kills == [_PRODUCER, 1002]
        assert list(table.live) == [1001]
        assert "Could not stop PID 1001" in caplog.text  # each failure is in the log

        stubborn._kill = None
        reap_stale_producer(str(tmp_path), term_timeout=0.1)
        assert table.kills == [_PRODUCER, 1002, 1001]
        assert _producer_files(tmp_path) == []

    def test_nothing_is_killed_that_is_not_already_in_the_record(self, tmp_path, monkeypatch):
        # The rule that makes a cut-short attempt safe to repeat: at every kill, the record on
        # disk already names the process, workers found at the second look included.
        table = _FakeProcessTable(monkeypatch)
        path = _write_record(tmp_path)
        table.add(
            _PRODUCER,
            7000,
            children=[table.add(1001, 7100)],
            late_children=[table.add(1002, 7900)],
        )
        on_disk = []

        def _before_kill(pid):
            with open(path) as f:
                on_disk.append(([pid, table.live[pid].start], json.load(f)["stopping"]))

        table.before_kill = _before_kill
        reap_stale_producer(str(tmp_path), term_timeout=0.1)
        assert [identity for identity, _ in on_disk] == [
            [_PRODUCER, 7000],
            [1001, 7100],
            [1002, 7900],
        ]
        assert all(identity in recorded for identity, recorded in on_disk)

    def test_a_second_look_that_fails_ends_the_attempt_without_a_kill(self, tmp_path, monkeypatch):
        # After the SIGTERM the tree is not known in full. Killing the producer now would
        # orphan workers that nothing has seen: it has been asked to stop, and is left, with
        # its record, for the next attempt.
        table = _FakeProcessTable(monkeypatch)
        _write_record(tmp_path)
        producer = table.add(
            _PRODUCER,
            7000,
            children=[table.add(1001, 7100)],
            late_children=[table.add(1002, 7900)],
        )
        looks = []
        real_children = producer.children

        def _children(recursive=False):
            looks.append(len(looks))
            if len(looks) == 2:
                raise psutil.AccessDenied(_PRODUCER)
            return real_children(recursive)

        producer.children = _children
        with pytest.raises(RuntimeError, match="Could not establish whether the producer"):
            reap_stale_producer(str(tmp_path), term_timeout=0.1)
        assert table.signals == [("TERM", _PRODUCER)]
        assert _producer_files(tmp_path)[:1] == ["producer.json"]

        producer.children = real_children
        reap_stale_producer(str(tmp_path), term_timeout=0.1)
        assert table.live == {}
        assert _producer_files(tmp_path) == []

    def test_workers_found_but_not_written_down_are_killed_all_the_same(
        self, tmp_path, monkeypatch
    ):
        # The second look found a worker and the record of it cannot be written. The tree is
        # known in full: leaving it would let that worker outlive a producer that has been
        # told to stop. Everything is killed, and the failure is reported.
        table = _FakeProcessTable(monkeypatch)
        _write_record(tmp_path)
        table.add(
            _PRODUCER,
            7000,
            children=[table.add(1001, 7100)],
            late_children=[table.add(1002, 7900)],
        )
        saves = []
        real_replace = os.replace

        def _replace(src, dst):
            saves.append(dst)
            if len(saves) == 2:
                raise OSError(5, "Input/output error")
            real_replace(src, dst)

        monkeypatch.setattr("aetherscan.round_data.os.replace", _replace)
        with pytest.raises(RuntimeError, match="Could not establish whether the producer"):
            reap_stale_producer(str(tmp_path), term_timeout=0.1)
        assert table.kills == [_PRODUCER, 1001, 1002] and table.live == {}
        assert _producer_files(tmp_path) == ["producer.json", "producer.pid"]  # no temporary

        monkeypatch.setattr("aetherscan.round_data.os.replace", real_replace)
        reap_stale_producer(str(tmp_path), term_timeout=0.1)
        assert _producer_files(tmp_path) == []

    def test_workers_listed_just_before_the_producer_exits_are_still_stopped(
        self, tmp_path, monkeypatch
    ):
        # The producer exits right after its workers were listed. Its PID is nobody's, so the
        # list is its own, and the workers on it are the ones still writing.
        table = _FakeProcessTable(monkeypatch)
        _write_record(tmp_path)
        workers = [table.add(1001, 7100), table.add(1002, 7101)]
        table.add(_PRODUCER, 7000, children=workers, exits_after_scan=True)
        reap_stale_producer(str(tmp_path), term_timeout=0.1)
        assert table.kills == [1001, 1002]
        assert _producer_files(tmp_path) == []

    def test_nothing_is_signalled_when_the_record_cannot_be_updated(self, tmp_path, monkeypatch):
        table = _FakeProcessTable(monkeypatch)
        _write_record(tmp_path)
        table.add(_PRODUCER, 7000, children=[table.add(1001, 7100)])

        def _no_space(src, dst):
            raise OSError(28, "No space left on device")

        monkeypatch.setattr("aetherscan.round_data.os.replace", _no_space)
        with pytest.raises(RuntimeError, match="Could not establish whether the producer"):
            reap_stale_producer(str(tmp_path), term_timeout=0.1)
        assert table.signals == []
        assert (tmp_path / "producer.pid").exists()

    def test_a_producer_that_goes_during_the_check_does_not_clear_what_it_left_running(
        self, tmp_path, monkeypatch
    ):
        # An earlier attempt set out to stop a worker; now the producer disappears while it
        # is being looked at. That says nothing about the worker.
        table = _FakeProcessTable(monkeypatch)
        _write_record(tmp_path, stopping=[[_PRODUCER, 7000], [1001, 7100]])
        table.add(1001, 7100, survives=True)
        table.add(_PRODUCER, 7000, ppid=psutil.NoSuchProcess(_PRODUCER), survives=True)
        with pytest.raises(RuntimeError, match="still running"):
            reap_stale_producer(str(tmp_path), term_timeout=0.1)
        assert _producer_files(tmp_path) == ["producer.json", "producer.pid"]

    def test_a_process_that_takes_the_pid_during_the_check_is_never_signalled(
        self, tmp_path, monkeypatch
    ):
        # The recorded producer is seen running, exits, and another process (with a worker
        # of its own) holds the PID before anything is done with it.
        table = _FakeProcessTable(monkeypatch)
        _write_record(tmp_path)
        table.add(_PRODUCER, 7000)
        replacement = _FakeReapProc(table, _PRODUCER, 7500, children=[table.add(1001, 7501)])
        table.replace_after_check[_PRODUCER] = replacement
        reap_stale_producer(str(tmp_path), term_timeout=0.1)
        assert table.live[_PRODUCER] is replacement
        assert table.signals == []
        assert _producer_files(tmp_path) == []

    def test_a_worker_whose_pid_is_taken_during_the_snapshot_is_not_recorded(
        self, tmp_path, monkeypatch
    ):
        # A worker exits between the list of children and the reading of its start time, and
        # another process holds its PID by then. Its start time must not be written down as
        # the worker's: the kill would go to that other process.
        table = _FakeProcessTable(monkeypatch)
        path = _write_record(tmp_path)
        table.add(_PRODUCER, 7000, children=[table.add(1001, 7100)])
        other = _FakeReapProc(table, 1001, 7600)
        table.replace_after_identity[1001] = other
        reap_stale_producer(str(tmp_path), term_timeout=0.1)
        assert table.live[1001] is other and not other.killed
        assert table.kills == [_PRODUCER]
        assert not os.path.exists(path)

    @pytest.mark.parametrize("when", ["early", "early-and-the-producer-exits", "late"])
    def test_a_pid_found_now_is_that_process_now_whatever_was_recorded(
        self, tmp_path, monkeypatch, when
    ):
        # An earlier attempt recorded a worker that has gone since, and the producer, still
        # running, has a new worker on the same PID. It is the new one that must be stopped,
        # also when the producer exits on the SIGTERM and there is no second look.
        table = _FakeProcessTable(monkeypatch)
        _write_record(tmp_path, stopping=[[_PRODUCER, 7000], [1001, 7100]])
        worker = table.add(1001, 7700)
        table.add(
            _PRODUCER,
            7000,
            exits_on_term=when == "early-and-the-producer-exits",
            **{"late_children" if when == "late" else "children": [worker]},
        )
        reap_stale_producer(str(tmp_path), term_timeout=0.1)
        assert worker.killed and table.live == {}
        assert _producer_files(tmp_path) == []

    def test_a_recorded_pid_that_changes_hands_during_the_check_is_not_signalled(
        self, tmp_path, monkeypatch
    ):
        # A worker recorded by an earlier attempt is seen running, exits, and another process
        # holds its PID before the kill. The handle was taken first, so the kill does not go
        # to that other process.
        table = _FakeProcessTable(monkeypatch)
        _write_record(tmp_path, stopping=[[1001, 7100]])
        table.add(1001, 7100)
        taker = _FakeReapProc(table, 1001, 7600)
        table.replace_after_check[1001] = taker
        reap_stale_producer(str(tmp_path), term_timeout=0.1)
        assert table.signals == [] and table.live[1001] is taker
        assert _producer_files(tmp_path) == []

    def test_a_recorded_process_whose_pid_is_held_by_another_is_not_signalled(
        self, tmp_path, monkeypatch
    ):
        # An earlier attempt set out to stop a worker; it has gone since, and its PID is in
        # other hands.
        table = _FakeProcessTable(monkeypatch)
        _write_record(tmp_path, stopping=[[_PRODUCER, 7000], [1001, 7100]])
        other = table.add(1001, 7600)
        reap_stale_producer(str(tmp_path), term_timeout=0.1)
        assert table.signals == [] and table.live[1001] is other
        assert _producer_files(tmp_path) == []

    def test_children_listed_while_the_pid_changes_hands_are_not_the_producers(
        self, tmp_path, monkeypatch
    ):
        # psutil checks the handle and then scans the process table. If the producer exits
        # and another process takes its PID during the scan, the scan returns that process's
        # children. Nothing of it may be recorded or signalled.
        table = _FakeProcessTable(monkeypatch)
        path = _write_record(tmp_path)
        unrelated = table.add(2002, 7600)
        other = _FakeReapProc(table, _PRODUCER, 7500, children=[unrelated])
        table.add(_PRODUCER, 7000, scan_replaced_by=other)
        reap_stale_producer(str(tmp_path), term_timeout=0.1)
        assert table.signals == []
        assert table.live[_PRODUCER] is other and table.live[2002] is unrelated
        assert not os.path.exists(path)

    def test_the_second_look_goes_by_identity_not_by_pid(self, tmp_path, monkeypatch):
        # During the grace period a worker exits and the producer starts another on its PID.
        table = _FakeProcessTable(monkeypatch)
        _write_record(tmp_path)
        newer = _FakeReapProc(table, 1001, 7800)

        def _respawn():
            table.live[1001] = newer

        table.add(
            _PRODUCER,
            7000,
            children=[table.add(1001, 7100)],
            late_children=[newer],
            on_terminate=_respawn,
        )
        reap_stale_producer(str(tmp_path), term_timeout=0.1)
        assert newer.killed and table.live == {}
        assert _producer_files(tmp_path) == []

    @pytest.mark.parametrize("pidfile", ["", "777"], ids=["empty", "an-older-dead-pid"])
    def test_a_record_decides_for_its_process_whatever_the_pidfile_holds(
        self, tmp_path, monkeypatch, pidfile
    ):
        # The record is written first. A pidfile that was never written, was cut short, or
        # was not replaced says nothing against it.
        table = _FakeProcessTable(monkeypatch)
        _write_record(tmp_path)
        (tmp_path / "producer.pid").write_text(pidfile)
        producer = table.add(_PRODUCER, 7000)
        reap_stale_producer(str(tmp_path), term_timeout=0.1)
        assert producer.terminated and table.kills == [_PRODUCER]
        assert _producer_files(tmp_path) == []

    def test_a_pidfile_left_standing_keeps_its_record(self, tmp_path, monkeypatch):
        # On its own a pidfile names a PID and nothing else.
        _FakeProcessTable(monkeypatch)
        _write_record(tmp_path)
        real_remove = os.remove

        def _remove(path):
            if os.path.basename(str(path)) == "producer.pid":
                raise OSError(5, "Input/output error")
            real_remove(path)

        monkeypatch.setattr("aetherscan.round_data.os.remove", _remove)
        reap_stale_producer(str(tmp_path))
        assert _producer_files(tmp_path) == ["producer.json", "producer.pid"]
        monkeypatch.setattr("aetherscan.round_data.os.remove", real_remove)
        reap_stale_producer(str(tmp_path))
        assert _producer_files(tmp_path) == []

    @pytest.mark.parametrize("named", ["live", "gone"])
    def test_a_pidfile_that_names_another_process_is_not_this_records(
        self, tmp_path, monkeypatch, named
    ):
        # The kill script removes a pidfile and leaves the record; a version without the
        # record then starts a producer and writes its own pidfile. The record says nothing
        # about that process: each file is judged by its own rule, the record first, and the
        # pidfile's rule signals nothing.
        table = _FakeProcessTable(monkeypatch)
        _write_record(tmp_path)
        (tmp_path / "producer.pid").write_text("777")
        os.utime(tmp_path / "producer.pid", (1000.0, 1000.0))
        orphan = table.add(_PRODUCER, 7000)
        if named == "live":
            other = table.add(777, 0, create_time=999.0)
            with pytest.raises(RuntimeError, match="PID 777, .* may be a producer of this tag"):
                reap_stale_producer(str(tmp_path), term_timeout=0.1)
            assert not other.terminated and not other.killed
            assert (tmp_path / "producer.pid").exists()
        else:
            reap_stale_producer(str(tmp_path), term_timeout=0.1)
            assert _producer_files(tmp_path) == []
        assert orphan.killed and table.kills == [_PRODUCER]

    def test_a_killed_process_is_given_time_to_go(self, tmp_path, monkeypatch):
        # The kill is delivered asynchronously: the tree is looked at again and again, within
        # the timeout, until it has gone.
        table = _FakeProcessTable(monkeypatch)
        _write_record(tmp_path)
        worker = table.add(1001, 7100, dies_after_checks=3)
        table.add(_PRODUCER, 7000, dies_after_checks=5, children=[worker])
        reap_stale_producer(str(tmp_path), term_timeout=30.0)
        assert table.live == {}
        assert _producer_files(tmp_path) == []

    def test_a_producer_that_outlives_the_kill_refuses(self, tmp_path, monkeypatch):
        table = _FakeProcessTable(monkeypatch)
        _write_record(tmp_path)
        table.add(_PRODUCER, 7000, survives=True)
        with pytest.raises(RuntimeError, match="still running"):
            reap_stale_producer(str(tmp_path), term_timeout=0.1)
        assert table.kills == [_PRODUCER]
        assert _producer_files(tmp_path) == ["producer.json", "producer.pid"]

    def test_a_killed_process_that_is_a_zombie_counts_as_stopped(self, tmp_path, monkeypatch):
        # Nobody has collected it yet, but it writes nothing.
        table = _FakeProcessTable(monkeypatch)
        _write_record(tmp_path)
        table.add(_PRODUCER, 7000, zombie_when_killed=True)
        reap_stale_producer(str(tmp_path), term_timeout=0.1)
        assert _producer_files(tmp_path) == []

    @pytest.mark.parametrize(
        "broken",
        [
            {_PRODUCER: {"start": PermissionError(13, "Permission denied")}},
            {_PRODUCER: {"status": psutil.AccessDenied(_PRODUCER)}},
            {_PRODUCER: {"ppid": psutil.AccessDenied(_PRODUCER)}},
            {_MAIN: {"start": PermissionError(13, "Permission denied")}},
            {_PRODUCER: {"terminate": psutil.AccessDenied(_PRODUCER)}},
        ],
        ids=["producer", "producer-state", "producer-parent", "main", "signal"],
    )
    def test_an_inspection_or_a_reap_that_fails_refuses(self, tmp_path, monkeypatch, broken):
        # Neither confirmed gone nor ruled out. An error is never read as an answer: nothing
        # is cleared, and both files stay.
        table = _FakeProcessTable(monkeypatch)
        _write_record(tmp_path)
        main = {"start": 6000, "ppid": 1, **broken.get(_MAIN, {})}
        producer = {"start": 7000, "ppid": _MAIN, **broken.get(_PRODUCER, {})}
        # With the main readable, an orphan (the "signal" case) has a main that is gone.
        if "terminate" not in producer:
            table.add(_MAIN, main.pop("start"), **main)
        table.add(_PRODUCER, producer.pop("start"), **producer)
        with pytest.raises(RuntimeError, match="Could not establish whether the producer"):
            reap_stale_producer(str(tmp_path), term_timeout=0.1)
        assert table.kills == []
        assert _producer_files(tmp_path) == ["producer.json", "producer.pid"]

    @pytest.mark.parametrize("unreadable", ["producer.json", "producer.pid"])
    def test_a_file_that_cannot_be_read_refuses(self, tmp_path, monkeypatch, unreadable):
        # A read error says nothing about the producer the file names.
        table = _FakeProcessTable(monkeypatch)
        _write_record(tmp_path)
        if unreadable == "producer.pid":
            os.remove(tmp_path / "producer.json")
        real_open = open

        def _io_error(file, *args, **kwargs):
            if os.path.basename(str(file)) == unreadable:
                raise OSError(5, "Input/output error")
            return real_open(file, *args, **kwargs)

        monkeypatch.setattr("builtins.open", _io_error)
        with pytest.raises(RuntimeError, match="Could not read the producer's files"):
            reap_stale_producer(str(tmp_path))
        assert table.lookups == []
        assert (tmp_path / "producer.pid").exists()

    @pytest.mark.parametrize(
        "content",
        [
            b"",
            b"{not json",
            b"\xff\xfe",
            b"[1, 2]",
            b'{"scope": 3, "pid": 424242, "start": 7000, "main_pid": 515151, "main_start": 6000}',
            b'{"scope": "node-ns1-b0000000", "pid": 424242, "start": 7000, "main_pid": 515151}',
            b'{"scope": "node-ns1-b0000000", "pid": 424242, "start": 7000, "main_pid": 515151,'
            b' "main_start": -1}',
            b'{"scope": "node-ns1-b0000000", "pid": 424242, "start": 7000, "main_pid": 515151,'
            b' "main_start": true}',
            b'{"scope": "node-ns1-b0000000", "pid": 424242, "start": 7000, "main_pid": 515151,'
            b' "main_start": 6000, "stopping": [[1]]}',
            b'{"scope": "node-ns1-b0000000", "pid": 424242, "start": 7000, "main_pid": 515151,'
            b' "main_start": 6000, "stopping": "12"}',
            b"[" * 100_000,
            b'{"scope": "node-ns1-b0000000", "pid": 0, "start": 7000, "main_pid": 515151,'
            b' "main_start": 6000}',
            b'{"scope": "node-ns1-b0000000", "pid": 424242, "start": 7000, "main_pid": 0,'
            b' "main_start": 6000}',
            b'{"scope": "node-ns1-b0000000", "pid": 424242, "start": 7000, "main_pid": 515151,'
            b' "main_start": 6000, "stopping": [[0, 7000]]}',
            b'{"scope": "node-ns1-b0000000", "pid": 424242, "start": 7000, "main_pid": 515151,'
            b' "main_start": 6000, "stopping": [[424242, -1]]}',
        ],
        ids=[
            "empty",
            "not-json",
            "not-text",
            "a-list",
            "scope-no-string",
            "field-missing",
            "negative",
            "boolean",
            "stopping-no-pair",
            "stopping-no-list",
            "nested-too-deep",
            "pid-zero",
            "main-pid-zero",
            "stopping-pid-zero",
            "stopping-start-negative",
        ],
    )
    def test_a_file_that_is_no_record_leaves_the_pidfile_to_decide(
        self, tmp_path, monkeypatch, content
    ):
        # Each of these would, taken for a record, have the orphan below reaped, dropped as
        # another scope's, or fail the check with another error. None is a record: the bare
        # pidfile decides, and by its rule the process could be the producer.
        table = _FakeProcessTable(monkeypatch)
        (tmp_path / "producer.json").write_bytes(content)
        (tmp_path / "producer.pid").write_text(str(_PRODUCER))
        os.utime(tmp_path / "producer.pid", (1000.0, 1000.0))
        table.add(_PRODUCER, 7000, create_time=999.0)
        with pytest.raises(RuntimeError, match="may be a producer of this tag"):
            reap_stale_producer(str(tmp_path))
        assert table.kills == []
        assert (tmp_path / "producer.pid").exists()

    def test_a_temporary_left_by_an_interrupted_save_is_removed_with_the_record(
        self, tmp_path, monkeypatch
    ):
        _FakeProcessTable(monkeypatch)
        _write_record(tmp_path)
        (tmp_path / "producer.json.tmp").write_text("{")
        reap_stale_producer(str(tmp_path))
        assert _producer_files(tmp_path) == []

    def test_a_file_that_is_no_record_and_has_no_pidfile_is_removed_unread(
        self, tmp_path, monkeypatch
    ):
        # Nothing names a process: no process is looked at.
        table = _FakeProcessTable(monkeypatch)
        (tmp_path / "producer.json").write_text(
            json.dumps(
                {"scope": _SCOPE, "pid": 0, "start": 7000, "main_pid": _MAIN, "main_start": 6000}
            )
        )
        reap_stale_producer(str(tmp_path))
        assert table.lookups == []
        assert _producer_files(tmp_path) == []


class TestReapBarePidfile:
    """The guard with a pidfile and no record (written by a version before the record, or when
    the record could not be written). A PID alone identifies nothing, so no process is ever
    signalled on it: either it could not be the producer and the pidfile is stale, or the
    start is refused."""

    def _write_pidfile(self, base_dir, content=_PRODUCER, mtime=1000.0):
        path = os.path.join(str(base_dir), "producer.pid")
        with open(path, "wb") as f:
            f.write(content if isinstance(content, bytes) else str(content).encode())
        os.utime(path, (mtime, mtime))
        return path

    def test_a_dead_pid_removes_the_pidfile(self, tmp_path, monkeypatch):
        table = _FakeProcessTable(monkeypatch)
        self._write_pidfile(tmp_path)
        reap_stale_producer(str(tmp_path))
        assert table.kills == []
        assert _producer_files(tmp_path) == []

    @pytest.mark.parametrize(
        "content",
        [b"", b"not-a-pid", b"-1", b"0", b"12 34", b"2147483648", b"99999999999", b"\xff"],
    )
    def test_a_pidfile_that_names_no_process_is_removed(self, tmp_path, monkeypatch, content):
        # What the kill script calls stale: not a positive 32-bit PID. No process is looked up.
        table = _FakeProcessTable(monkeypatch)
        self._write_pidfile(tmp_path, content)
        reap_stale_producer(str(tmp_path))
        assert table.lookups == []
        assert _producer_files(tmp_path) == []

    @pytest.mark.parametrize(
        ("ppid", "cmdline"),
        [(1, _SPAWN_CHILD), (_MAIN, _SPAWN_CHILD), (1, [])],
        ids=["orphan", "under-a-main", "no-command-line"],
    )
    def test_a_process_that_could_be_the_producer_refuses_and_is_not_signalled(
        self, tmp_path, monkeypatch, ppid, cmdline
    ):
        # A command line that cannot be seen rules nothing out.
        table = _FakeProcessTable(monkeypatch)
        self._write_pidfile(tmp_path, mtime=1000.0)
        worker = table.add(1001, 0)
        candidate = table.add(
            _PRODUCER, 0, ppid=ppid, create_time=999.0, children=[worker], cmdline=cmdline
        )
        with pytest.raises(RuntimeError, match="may be a producer of this tag") as refused:
            reap_stale_producer(str(tmp_path))
        assert f"--tag {tmp_path.name} --round-data-root {tmp_path.parent}" in str(refused.value)
        assert not candidate.terminated and table.signals == []
        assert _producer_files(tmp_path) == ["producer.pid"]

    @pytest.mark.parametrize(
        ("written", "started", "could_be"),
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
        self, tmp_path, monkeypatch, written, started, could_be
    ):
        # The pidfile's time is the file system's clock, the start time the node's. Skew must
        # not turn a live producer into "not the recorded process": its round directories
        # would then be deleted under it. The figure is the kill script's (PIDFILE_CLOCK_SLACK).
        table = _FakeProcessTable(monkeypatch)
        self._write_pidfile(tmp_path, mtime=written)
        table.add(_PRODUCER, 0, create_time=started)
        if could_be:
            with pytest.raises(RuntimeError, match="may be a producer of this tag"):
                reap_stale_producer(str(tmp_path))
        else:
            reap_stale_producer(str(tmp_path))
        assert table.kills == []
        assert _producer_files(tmp_path) == (["producer.pid"] if could_be else [])

    @pytest.mark.parametrize(
        "other",
        [
            {"uid": os.getuid() + 1},
            {"status": psutil.STATUS_ZOMBIE},
            # exited and reported as dead, which is not the zombie state (#649)
            {"status": psutil.STATUS_DEAD},
            # psutil can also report a zombie by raising (a NoSuchProcess subclass)
            {"status": psutil.ZombieProcess(_PRODUCER)},
            {"cmdline": ["sleep", "600"]},
            {"cmdline": ["python", "-m", "aetherscan.main", "train"]},
            {"cmdline": ["python", "-c", "spawn_main()"]},
            {"cmdline": ["python", "--multiprocessing-fork"]},
        ],
        ids=["uid", "zombie", "dead", "zombie-raised", "sleep", "main", "no-flag", "no-call"],
    )
    def test_a_process_that_could_not_be_the_producer_makes_the_pidfile_stale(
        self, tmp_path, monkeypatch, other
    ):
        table = _FakeProcessTable(monkeypatch)
        self._write_pidfile(tmp_path, mtime=1000.0)
        table.add(_PRODUCER, 0, create_time=999.0, **other)
        reap_stale_producer(str(tmp_path))
        assert table.kills == []
        assert _producer_files(tmp_path) == []

    @pytest.mark.parametrize(
        "broken",
        [{"uid": psutil.AccessDenied(_PRODUCER)}, {"cmdline": psutil.AccessDenied(_PRODUCER)}],
        ids=["owner", "command-line"],
    )
    def test_an_inspection_that_fails_refuses(self, tmp_path, monkeypatch, broken):
        table = _FakeProcessTable(monkeypatch)
        self._write_pidfile(tmp_path, mtime=1000.0)
        table.add(_PRODUCER, 0, create_time=999.0, **broken)
        with pytest.raises(RuntimeError, match="Could not establish whether the producer"):
            reap_stale_producer(str(tmp_path))
        assert table.kills == []
        assert _producer_files(tmp_path) == ["producer.pid"]

    def test_a_pidfile_whose_time_cannot_be_read_refuses(self, tmp_path, monkeypatch):
        # The file system that holds the directory fails the stat (ESTALE, EIO).
        table = _FakeProcessTable(monkeypatch)
        self._write_pidfile(tmp_path)
        table.add(_PRODUCER, 0)

        def _stale(_fd):
            raise OSError(116, "Stale file handle")

        monkeypatch.setattr("aetherscan.round_data.os.fstat", _stale)
        with pytest.raises(RuntimeError, match="Could not read the producer's files"):
            reap_stale_producer(str(tmp_path))
        assert table.lookups == [] and table.kills == []
        assert _producer_files(tmp_path) == ["producer.pid"]

    def test_the_pidfile_is_read_once(self, tmp_path, monkeypatch):
        # Its content and its time come from one open. The kill script, which the refusal
        # points to, removes the pidfile of an orphan it stops: a second look at the file
        # would then refuse a start over a file that is no longer there.
        table = _FakeProcessTable(monkeypatch)
        path = self._write_pidfile(tmp_path, mtime=1000.0)
        table.add(_PRODUCER, 0, create_time=999.0)
        real_uids = table.live[_PRODUCER].uids

        def _uids():
            os.remove(path)  # gone while the process is being looked at
            return real_uids()

        table.live[_PRODUCER].uids = _uids
        with pytest.raises(RuntimeError, match="may be a producer of this tag"):
            reap_stale_producer(str(tmp_path))


@pytest.mark.parametrize("with_record", [False, True])
def test_no_producer_file_is_judged_by_a_process_table_that_is_not_ours(
    tmp_path, monkeypatch, with_record
):
    """In a container that shows an outer namespace's /proc, the PIDs in a producer's files
    would be looked up among another namespace's processes: a PID that is missing there, or
    a stranger that cannot be the producer, would clear the way under a producer that is
    alive. The start is refused and nothing is touched, for a bare pidfile (what a producer
    started in such a place leaves) and for a record alike."""
    (tmp_path / "producer.pid").write_text("31337")
    if with_record:
        _write_record(tmp_path, pid=31337)
    monkeypatch.setattr("aetherscan.round_data.process_table_is_ours", lambda: False)
    lookups = []
    monkeypatch.setattr("aetherscan.round_data.psutil.Process", lookups.append)
    files = _producer_files(tmp_path)
    # The refusal says what can be done from outside; "check the processes" cannot be here.
    with pytest.raises(RuntimeError, match="cannot be matched.*Make sure from the host"):
        reap_stale_producer(str(tmp_path))
    assert lookups == []  # refused before any PID was looked up
    assert _producer_files(tmp_path) == files

    # No producer file at all: nothing to judge, and the table is not even asked.
    empty = tmp_path / "empty"
    empty.mkdir()
    reap_stale_producer(str(empty))


class TestGuardBeforeClearing:
    @pytest.mark.parametrize("refusal", ["live-run", "undecided", "survivor", "bare-pidfile"])
    def test_nothing_is_deleted_when_the_guard_refuses(self, tmp_path, monkeypatch, refusal):
        # The round directories of a producer that belongs to a live run, that could not be
        # ruled out, or that did not stop stay exactly as they are: the refusal comes before
        # any rmtree.
        base = str(tmp_path)
        _write_small_round(RoundDataPaths.for_round(base, 1))
        os.makedirs(os.path.join(base, "rf"))
        table = _FakeProcessTable(monkeypatch)
        _write_record(tmp_path)
        if refusal == "live-run":
            table.add(_MAIN, 6000)
            table.add(_PRODUCER, 7000, ppid=_MAIN)
        elif refusal == "undecided":
            table.add(_PRODUCER, 7000, status=psutil.AccessDenied(_PRODUCER))
        elif refusal == "survivor":
            table.add(_PRODUCER, 7000, survives=True)
        else:
            os.remove(tmp_path / "producer.json")
            table.add(_PRODUCER, 0, create_time=0.0)
        before = sorted(os.listdir(os.path.join(base, "round_01")))

        with pytest.raises(RuntimeError):
            prepare_round_data_dir(base, start_round=1, expected_normalization=LEGACY_NORMALIZATION)

        assert sorted(os.listdir(os.path.join(base, "round_01"))) == before
        assert os.path.isdir(os.path.join(base, "rf"))
        assert (tmp_path / "producer.pid").exists()


class TestProducerRecord:
    def test_the_record_names_the_producer_and_this_process(self, tmp_path, monkeypatch):
        (tmp_path / "producer.json").write_text("left by an earlier producer")
        table = _FakeProcessTable(monkeypatch)
        table.add(_PRODUCER, 7000)
        table.add(os.getpid(), 6000)
        _write_producer_record(str(tmp_path), _PRODUCER)
        with open(tmp_path / "producer.json") as f:
            assert json.load(f) == {
                "scope": _SCOPE,
                "pid": _PRODUCER,
                "start": 7000,
                "main_pid": os.getpid(),
                "main_start": 6000,
            }
        assert _producer_files(tmp_path) == ["producer.json"]  # no temporary left

    @pytest.mark.parametrize("unreadable", ["dead", "denied"])
    def test_a_process_table_that_cannot_be_read_leaves_no_record(
        self, tmp_path, monkeypatch, unreadable
    ):
        # The producer still starts. An earlier producer's record must not survive next to
        # its pidfile: it would be taken for this one's.
        (tmp_path / "producer.json").write_text("left by an earlier producer")
        table = _FakeProcessTable(monkeypatch)
        if unreadable == "denied":
            table.add(_PRODUCER, PermissionError(13, "Permission denied"))
            monkeypatch.setattr(
                "aetherscan.round_data.process_identity",
                lambda pid: (_ for _ in ()).throw(PermissionError(13, "Permission denied")),
            )
        _write_producer_record(str(tmp_path), _PRODUCER)
        assert _producer_files(tmp_path) == []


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
    # Keep in step with round_data._EXITED_STATUSES (#649).
    try:
        return proc.is_running() and proc.status() not in (
            psutil.STATUS_ZOMBIE,
            psutil.STATUS_DEAD,
        )
    except psutil.NoSuchProcess:
        return False


def _gone_process(*_):
    raise psutil.NoSuchProcess(1)


@pytest.mark.parametrize(
    ("proc", "running"),
    [
        (SimpleNamespace(is_running=lambda: True, status=lambda: psutil.STATUS_SLEEPING), True),
        (SimpleNamespace(is_running=lambda: True, status=lambda: psutil.STATUS_ZOMBIE), False),
        (SimpleNamespace(is_running=lambda: True, status=lambda: psutil.STATUS_DEAD), False),
        (SimpleNamespace(is_running=lambda: False, status=lambda: psutil.STATUS_SLEEPING), False),
        (SimpleNamespace(is_running=_gone_process, status=lambda: psutil.STATUS_SLEEPING), False),
        (SimpleNamespace(is_running=lambda: True, status=_gone_process), False),
    ],
    ids=["sleeping", "zombie", "dead", "not-running", "gone-at-first-look", "gone-at-status"],
)
def test_running_counts_an_exited_process_as_gone(proc, running):
    assert _running(proc) is running


class TestReapStaleProducerWithRealProcesses:
    """The same guard against real processes, the real psutil and the real process table: a
    Python process that starts a spawn child, as a run starts its producer. Every signal goes
    to a process the test started and has just seen running."""

    @pytest.fixture
    def run(self, tmp_path):
        """(owner, producer, tag directory): a live Python owner and its spawn child, with
        the files a producer's start leaves in the tag directory."""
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
            scope, start = process_identity(producer.pid)
            record = {
                "scope": scope,
                "pid": producer.pid,
                "start": start,
                "main_pid": owner.pid,
                "main_start": process_identity(owner.pid)[1],
            }
            (tag_dir / "producer.json").write_text(json.dumps(record))
            (tag_dir / "producer.pid").write_text(str(producer.pid))
            yield owner, producer, tag_dir
        finally:
            if producer is not None:
                with contextlib.suppress(psutil.Error):
                    producer.kill()
            owner.kill()
            owner.wait()

    def _orphan(self, owner, producer):
        """The owner dies ungracefully; init or a subreaper takes the producer over."""
        owner.kill()
        owner.wait()
        deadline = time.monotonic() + 10
        while producer.ppid() == owner.pid and time.monotonic() < deadline:
            time.sleep(0.05)
        assert producer.ppid() != owner.pid
        assert _running(producer)

    def test_shutdown_kills_only_the_children_of_the_process_it_started(self, run, monkeypatch):
        """shutdown()'s sweep before a kill goes by the PID with its start time: a PID in
        other hands yields nothing, the recorded process's children are killed. Each time
        the sweep says whether it was carried out."""
        owner, child, _ = run
        scope, start = process_identity(owner.pid)
        stand_in = SimpleNamespace(_process=SimpleNamespace(pid=owner.pid))
        stand_in._identity = (scope, start + 1)  # another process held this PID
        assert RoundDataProducer._kill_children(stand_in) is False
        # A kill takes a moment to show: look for a second, not once.
        assert not _gone([child], 1), "the children of a PID in other hands were killed"
        stand_in._identity = None  # the identity could not be read at start
        assert RoundDataProducer._kill_children(stand_in) is False
        assert not _gone([child], 1)
        stand_in._identity = (scope, start)
        # A process table that numbers processes differently from this process: the right
        # numbers would be a stranger's there, so nothing is signalled.
        with monkeypatch.context() as patched:
            patched.setattr("aetherscan.owned_tmp.process_table_is_ours", lambda: False)
            assert RoundDataProducer._kill_children(stand_in) is False
        assert not _gone([child], 1)
        assert RoundDataProducer._kill_children(stand_in) is True
        assert _gone([child], 10)

    def test_a_live_owner_refuses(self, run):
        owner, producer, tag_dir = run
        with pytest.raises(RuntimeError, match="is in use") as refused:
            reap_stale_producer(str(tag_dir))
        assert f"(PID {owner.pid})" in str(refused.value)
        assert _running(producer)  # nothing was signalled
        assert _producer_files(tag_dir) == ["producer.json", "producer.pid"]

    def test_an_orphan_is_reaped(self, run):
        owner, producer, tag_dir = run
        self._orphan(owner, producer)
        reap_stale_producer(str(tag_dir))
        assert not _running(producer)
        assert _producer_files(tag_dir) == []

    def test_a_process_that_only_holds_the_pid_is_not_signalled(self, run):
        # The record's start time is not this process's: as if the producer had gone and
        # this orphaned spawn child had taken its PID.
        owner, producer, tag_dir = run
        record = json.loads((tag_dir / "producer.json").read_text())
        record["start"] += 100_000
        (tag_dir / "producer.json").write_text(json.dumps(record))
        self._orphan(owner, producer)
        reap_stale_producer(str(tag_dir))
        assert _running(producer)
        assert _producer_files(tag_dir) == []

    def test_a_bare_pidfile_refuses_and_signals_nothing(self, run):
        owner, producer, tag_dir = run
        (tag_dir / "producer.json").unlink()
        self._orphan(owner, producer)
        with pytest.raises(RuntimeError, match="may be a producer of this tag"):
            reap_stale_producer(str(tag_dir))
        assert _running(producer)
        assert _producer_files(tag_dir) == ["producer.pid"]

    def test_a_producer_this_process_started_is_recorded_and_reaped(self, tmp_path):
        # The writer's own record, read back by the guard: this process is the main.
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
        try:
            handle = psutil.Process(child.pid)
            _write_producer_record(str(tmp_path), child.pid)
            (tmp_path / "producer.pid").write_text(str(child.pid))
            record = json.loads((tmp_path / "producer.json").read_text())
            assert (record["pid"], record["main_pid"]) == (child.pid, os.getpid())
            assert _running(handle)
            reap_stale_producer(str(tmp_path))
            # Not by its exit status: the guard's own wait has already collected that.
            assert not _running(handle)
            assert _producer_files(tmp_path) == []
        finally:
            child.kill()
            child.wait()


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

    def test_a_dead_producer_cannot_strand_the_wait(self, tmp_path, monkeypatch):
        """#537: a producer that died in the middle of writing a message leaves the drainer in
        a read that never completes, so it never reports that it is done. The wait looks at
        the producer itself."""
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
        producer._process.alive = False  # and no drainer runs: as if it were stuck in a read
        monkeypatch.setattr("aetherscan.round_data._DEAD_PRODUCER_GRACE_S", 0.5)
        outcome = []

        def _wait():
            try:
                producer.await_round(3)
            except RuntimeError as error:
                outcome.append(str(error))

        # The first wait on the condition tells the test that the waiter holds its handle.
        waiting, real_wait = threading.Event(), producer._condition.wait

        def _first_wait(timeout=None):
            waiting.set()
            return real_wait(timeout)

        monkeypatch.setattr(producer._condition, "wait", _first_wait)
        waiter = threading.Thread(target=_wait, daemon=True)
        waiter.start()
        assert waiting.wait(10)
        producer._process = None  # what shutdown() does; the wait keeps its own handle
        waiter.join(15)
        assert not waiter.is_alive(), "await_round() kept waiting for a dead producer"
        assert outcome == ["RoundDataProducer died before producing round 3 data"]

    def test_a_result_that_arrives_at_the_deadline_wins(self, tmp_path, monkeypatch):
        """The wait looks at the results before it looks at the clock."""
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
        producer._process.alive = False
        # A clock that only the test moves, so that no scheduler delay decides the outcome.
        clock, waits = [100.0], []
        monkeypatch.setattr(
            "aetherscan.round_data.time", SimpleNamespace(monotonic=lambda: clock[0])
        )

        def _wait(timeout=None):
            waits.append(timeout)
            if len(waits) == 2:
                # The drainer delivers the round while the grace runs out.
                producer._results[3] = ("done", {"n_samples": 8})
                clock[0] += 1000.0

        monkeypatch.setattr(producer._condition, "wait", _wait)
        assert producer.await_round(3) == {"n_samples": 8}
        assert len(waits) == 2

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
        snr_base, snr_range = 10, 5
        generation_kwargs = {
            "n_samples": 8,
            "width_bin": _WIDTH_BIN,
            "num_observations": 6,
            "time_bins": 16,
            "chunk_size": 4,
            "task_size": 3,
            "freq_resolution": _FREQ_RES,
            "time_resolution": _TIME_RES,
            "normalization": LEGACY_NORMALIZATION,
            "seed": 123,
        }
        inproc_paths = RoundDataPaths.for_round(str(tmp_path / "inproc"), 1)
        generate_round_to_memmap(
            inproc_paths,
            snr_base=snr_base,
            snr_range=snr_range,
            round_num=1,
            pool=None,
            backgrounds=plate,
            **generation_kwargs,
        )

        shm = SharedMemory(create=True, size=plate.nbytes)
        producer = None
        try:
            shared = np.ndarray(plate.shape, dtype=plate.dtype, buffer=shm.buf)
            shared[:] = plate

            db = _FakeDB()
            producer = RoundDataProducer(
                base_dir=str(tmp_path),
                shm_name=shm.name,
                background_shape=plate.shape,
                background_dtype=str(plate.dtype),
                n_processes=2,
                db=db,
                tag="test_v1",
                **generation_kwargs,
            )
            producer.start()
            producer.request_generation(1, snr_base, snr_range)
            manifest = producer.await_round(1)
            assert manifest["n_samples"] == 8

            paths = RoundDataPaths.for_round(str(tmp_path), 1)
            assert (
                validate_done_manifest(
                    paths, expected_n_samples=8, expected_normalization=LEGACY_NORMALIZATION
                )
                is not None
            )
            _assert_round_data_equal(inproc_paths, paths)

            # Streamed stats land in the main-process drainer (DB writes stay in main)
            deadline = time.time() + 30
            while not db.writes and time.time() < deadline:
                time.sleep(0.2)
            assert db.writes

            # A second request for the already-generated round short-circuits via the manifest
            producer.request_generation(1, snr_base, snr_range)
            assert producer.await_round(1)["n_samples"] == 8
        finally:
            if producer is not None:
                producer.shutdown()
            shm.close()
            shm.unlink()


def _gone(procs, timeout):
    """True once none of the psutil handles is a live process (one that has exited is not)."""
    deadline = time.time() + timeout
    while True:
        if not any(_running(proc) for proc in procs):
            return True
        if time.time() >= deadline:
            return False
        time.sleep(0.1)


_POOL_HELPER = """
import contextlib
import multiprocessing
import os
import signal
import sys
import time

from aetherscan import round_data
from aetherscan.round_data import _MP_CONTEXT, _init_producer_worker


def hold(lock, ready_dir):
    global LOCK, READY
    LOCK, READY = lock, ready_dir


def wait_for_the_lock(_):
    open(os.path.join(READY, f"worker_{os.getpid()}"), "w").close()
    LOCK.acquire()


def ignore_sigterm(ready_dir):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    open(os.path.join(ready_dir, f"worker_{os.getpid()}"), "w").close()


class NeverCloses:
    def __init__(self, pool):
        self.workers = {worker.pid for worker in pool._pool}

    def left(self):
        return [w for w in multiprocessing.active_children() if w.pid in self.workers]

    def mark(self):
        # How many of the pool's workers are left when the spool is touched: a killed one
        # takes a moment to be reaped, so this waits that moment before it counts. A pool
        # that is still running starts replacements, which are not counted.
        patience = time.monotonic() + 0.8
        while self.left() and time.monotonic() < patience:
            time.sleep(0.02)
        with open(os.path.join(sys.argv[2], "spool"), "w") as marker:
            marker.write(str(len(self.left())))

    def close(self):
        self.mark()
        time.sleep(600)


class SlowToClose(NeverCloses):
    def close(self):
        self.mark()
        time.sleep(0.3)


def refuse(*_):
    raise RuntimeError("terminate() failed")


if __name__ == "__main__":
    mode, ready = sys.argv[1], sys.argv[2]
    # Every pool here gives its workers the watch, as the producer's does: whatever a test
    # does to this process, no worker that can still run outlives it.
    reader, writer = _MP_CONTEXT.Pipe(duplex=False)
    if mode == "owner":
        # Workers asleep on a lock that this process holds; then this process is killed.
        lock = _MP_CONTEXT.Lock()
        lock.acquire()
        pool = _MP_CONTEXT.Pool(
            2, initializer=_init_producer_worker, initargs=(reader, hold, lock, ready)
        )
        pool.map_async(wait_for_the_lock, range(2), chunksize=1)
        time.sleep(600)
    pool = _MP_CONTEXT.Pool(
        2, initializer=_init_producer_worker, initargs=(reader, ignore_sigterm, ready)
    )
    while not os.path.exists(os.path.join(ready, "go")):
        time.sleep(0.05)
    if mode == "deadline":
        # The whole path: the pool's teardown waits for workers that the test has stopped,
        # the deadline comes, kills them, and leaves although the spool's removal never
        # returns.
        round_data._POOL_TEARDOWN_GRACE_S = 1.0
        round_data._tear_down_pool(pool, NeverCloses(pool))
        time.sleep(600)
    if mode == "raises":
        # A teardown that raises from inside the pool's own finalizer, before any worker was
        # signalled: no worker may be left for the interpreter's exit to join.
        pool._change_notifier.put = refuse
        round_data._tear_down_pool(pool, contextlib.ExitStack())
    if mode == "sigterm":
        # The producer's handler, with a pool that is still running, as during a generation.
        files = SlowToClose(pool)
        signal.signal(signal.SIGTERM, lambda signum, frame: round_data._die_on_sigterm(files))
        open(os.path.join(ready, "armed"), "w").close()
        time.sleep(600)
"""


def _wait_until(condition, timeout):
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.1)
    return True


class TestProducerAndWorkersStopTogether:
    """#524: real processes, a real pool, and workers that do not react.

    What happened on the cluster (2 of 1,500 shutdowns, with stacks): a worker's SIGTERM
    was recorded and never acted on (its Python-level handler could not run while the
    main thread slept on the task queue's lock), Pool.terminate() joined that worker
    without a timeout, shutdown()'s SIGTERM then killed the producer, and the worker
    stayed for good, asleep on a lock that a dead process held. The race cannot be forced
    in a test. Two stand-ins: workers asleep on a lock that their parent holds (the state
    the orphan was in), and a worker that is STOPPED (it acts on no signal but SIGKILL,
    and cannot run its own watch).
    """

    @contextlib.contextmanager
    def _helper(self, tmp_path, mode):
        """Run _POOL_HELPER in `mode`; yields (process, children by handle, marker directory).
        Every child that was ever seen is killed on the way out, whatever the test found."""
        script = tmp_path / "pool_helper.py"
        script.write_text(_POOL_HELPER)
        ready = tmp_path / "ready"
        ready.mkdir()
        environment = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
        owner = subprocess.Popen(
            [sys.executable, str(script), mode, str(ready)],
            env=environment,
            stdout=subprocess.PIPE,
            text=True,
        )
        # One handle, taken at once: psutil ties it to this process, so that a later scan
        # cannot list the children of whatever holds the PID after the helper is gone.
        handle = psutil.Process(owner.pid)
        children = []

        def look():
            with contextlib.suppress(psutil.Error):
                for child in handle.children(recursive=True):
                    if child not in children:
                        children.append(child)

        try:
            yield owner, children, ready, look
        finally:
            look()
            for proc in children:
                with contextlib.suppress(psutil.Error):
                    proc.kill()
            if owner.poll() is None:
                owner.kill()
            owner.wait()
            owner.stdout.close()

    @staticmethod
    def _marked(ready):
        return {int(path.name.split("_")[1]) for path in ready.glob("worker_*")}

    def test_workers_asleep_on_their_parents_lock_die_with_it(self, tmp_path):
        """The orphan's own state, made on purpose: both workers sleep in a semaphore wait
        on a lock that their parent holds, and the parent is killed. Nothing signals them
        and the lock is never released; only their watch on the parent ends them."""
        with self._helper(tmp_path, "owner") as (owner, children, ready, look):

            def both_wait():
                look()
                assert owner.poll() is None, "the pool's owner ended early"
                return len(self._marked(ready)) == 2

            assert _wait_until(both_wait, 120), "the workers did not reach the lock"
            workers = [child for child in children if child.pid in self._marked(ready)]
            assert len(workers) == 2
            time.sleep(0.5)  # from the marker file into the semaphore wait
            owner.kill()
            owner.wait()
            assert _gone(workers, 15), "a worker asleep on its dead parent's lock stayed"

    def test_the_deadline_ends_the_workers_before_it_touches_the_spool(self, tmp_path):
        """Stopped workers and a spool whose removal never returns: the pool's teardown waits,
        the deadline kills the workers and then ends the process."""
        with self._helper(tmp_path, "deadline") as (owner, children, ready, look):

            def started():
                look()
                return len(self._marked(ready)) == 2

            assert _wait_until(started, 120)
            workers = [child for child in children if child.pid in self._marked(ready)]
            assert len(workers) == 2
            for worker in workers:
                worker.suspend()  # neither the pool's sentinel nor its SIGTERM ends them now
            (ready / "go").touch()
            assert _wait_until(lambda: owner.poll() is not None, 30), "the deadline did not exit"
            assert owner.returncode == 1
            assert _gone(workers, 10)
            # The workers were dead by the time the spool was touched.
            assert (ready / "spool").read_text() == "0"

    def test_sigterm_ends_the_workers_before_it_touches_the_spool(self, tmp_path):
        """The handler sends the workers SIGKILL (these ignore SIGTERM) before it does the one
        thing in it that can wait, the removal of the spool, and then dies by the signal:
        whatever the file system under the spool does, no worker is left."""
        with self._helper(tmp_path, "sigterm") as (owner, children, ready, look):

            def started():
                look()
                return len(self._marked(ready)) == 2

            assert _wait_until(started, 120)
            workers = [child for child in children if child.pid in self._marked(ready)]
            assert len(workers) == 2
            (ready / "go").touch()
            assert _wait_until((ready / "armed").exists, 30)
            owner.send_signal(signal.SIGTERM)

            def ended():
                look()
                return owner.poll() is not None

            assert _wait_until(ended, 15), "the handler did not return"
            assert owner.returncode == -signal.SIGTERM
            # The pool's workers had been killed when the spool was touched: with nothing
            # else acting on them, they were gone within the moment the helper allows for a
            # killed process to be reaped.
            assert (ready / "spool").read_text() == "0"
            assert _gone(children, 20)

    def test_a_teardown_that_raises_leaves_no_worker(self, tmp_path):
        """Pool.terminate() raises, so nothing has signalled the workers, and these ignore
        SIGTERM: left alone, the interpreter's exit would join them for good. The producer
        leaves as at the deadline instead."""
        with self._helper(tmp_path, "raises") as (owner, children, ready, look):

            def started():
                look()
                return len(self._marked(ready)) == 2

            assert _wait_until(started, 120)
            workers = [child for child in children if child.pid in self._marked(ready)]
            assert len(workers) == 2
            (ready / "go").touch()
            assert _wait_until(lambda: owner.poll() is not None, 30), "the helper did not exit"
            assert owner.returncode == 1  # the same way out as at the deadline
            assert _gone(workers, 10)

    @contextlib.contextmanager
    def _producer(self, tmp_path):
        rng = np.random.default_rng(11)
        plate = rng.chisquare(df=4, size=(4, 6, 16, _WIDTH_BIN)).astype(np.float32)
        shm = SharedMemory(create=True, size=plate.nbytes)
        producer = None
        tree = []
        try:
            np.ndarray(plate.shape, dtype=plate.dtype, buffer=shm.buf)[:] = plate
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
                db=_FakeDB(),
                tag="test_v1",
                normalization=LEGACY_NORMALIZATION,
            )
            producer.start()
            process = psutil.Process(producer._process.pid)
            tree.append(process)
            producer.request_generation(1, 10, 5)

            # Bounded, and with the handles already kept for the cleanup below: the round
            # is done, and both workers have finished starting and wait for work. Only the
            # children that are still there are workers: while it starts, the producer can
            # fork a process that is gone a moment later (an import that runs a command),
            # and on a slow machine a look catches it, before its exec, under the producer's
            # own command line.
            commands = {}

            def running():
                return [child for child in tree[1:] if _running(child)]

            def ready():
                for child in process.children():
                    if child not in tree:
                        tree.append(child)
                        with contextlib.suppress(psutil.Error):
                            commands[child.pid] = " ".join(child.cmdline())[:160]
                idle = [w for w in running() if w.cpu_percent(0.2) < 5]
                return 1 in producer._results and len(running()) == 2 and len(idle) == 2

            assert _wait_until(ready, 180), (
                f"not ready: results {dict(producer._results)}, processes {tree}, "
                f"their commands when first seen {commands}"
            )
            assert producer._results[1][0] == "done", producer._results[1]
            workers = running()
            assert len(workers) == 2, (tree, commands)
            yield producer, process, workers
        finally:
            # Whatever the test left: by handle, and SIGKILL because a stopped process acts
            # on nothing else.
            for proc in tree:
                with contextlib.suppress(psutil.Error):
                    proc.kill()
            if producer is not None:
                producer.shutdown(timeout=2)
            shm.close()
            shm.unlink()

    def test_sigterm_ends_the_producer_and_a_worker_that_does_not_react(self, tmp_path):
        """The producer's handler ends its workers itself; it does not wait for them."""
        with self._producer(tmp_path) as (_, process, workers):
            workers[0].suspend()
            process.terminate()
            assert _gone([process], 10), "the producer waited for a worker that does not react"
            assert _gone(workers, 10)

    def test_shutdown_leaves_no_worker_when_one_does_not_react(self, tmp_path):
        """The case found on the cluster: the producer is in its own pool teardown, waiting
        for the worker, when shutdown() escalates to SIGTERM."""
        with self._producer(tmp_path) as (producer, process, workers):
            workers[0].suspend()
            producer.shutdown(timeout=2)
            assert _gone([process], 10)
            assert _gone(workers, 10), "a worker outlived its producer"

    def test_the_teardown_has_its_own_deadline(self, tmp_path):
        """Nobody escalates here (a main that died could not): the producer is asked to stop,
        its pool's teardown waits for the stopped worker, and after its grace the producer
        ends the workers and itself."""
        with self._producer(tmp_path) as (producer, process, workers):
            workers[0].suspend()
            producer._request_queue.put(("shutdown",))
            assert _gone([process], 20), "the producer waited in its pool's teardown"
            assert _gone(workers, 10)

    def test_shutdown_ends_a_producer_and_a_worker_that_cannot_act(self, tmp_path):
        """Without a ResourceManager, shutdown() used to stop at SIGTERM. A stopped producer
        runs no handler and a stopped worker no watch: the worker goes first, while the
        producer still identifies it, then the producer."""
        with self._producer(tmp_path) as (producer, process, workers):
            workers[0].suspend()
            process.suspend()
            producer.shutdown(timeout=1)
            assert _gone([process], 10)
            assert _gone(workers, 10)

    def test_shutdown_does_not_kill_a_producer_whose_children_it_cannot_inspect(
        self, tmp_path, caplog
    ):
        """Killing it would orphan a worker that cannot end itself, and remove the files by
        which the next start or the kill script would find the tree."""
        with self._producer(tmp_path) as (producer, process, workers):
            producer._identity = None  # as when the process table could not be read at start
            workers[0].suspend()
            process.suspend()
            with caplog.at_level("ERROR", logger="aetherscan.round_data"):
                producer.shutdown(timeout=1)
            assert "could not be inspected" in caplog.text
            assert _running(process)
            assert all(_running(worker) for worker in workers)
            assert _producer_files(tmp_path) == ["producer.json", "producer.pid"]

    def test_shutdown_does_not_wait_for_a_log_relay_that_cannot_stop(
        self, tmp_path, monkeypatch, caplog
    ):
        """A process killed while it held the log queue's write lock leaves the relay's stop()
        waiting for good; the producer's files must still be dealt with."""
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
        monkeypatch.setattr(
            "aetherscan.round_data._MP_CONTEXT", SimpleNamespace(Process=_FakeSpawnedProcess)
        )
        monkeypatch.setattr("aetherscan.round_data.get_manager", lambda: None)
        identities = {31337: ("node-ns1-b0000000", 7000), os.getpid(): ("node-ns1-b0000000", 6000)}
        monkeypatch.setattr("aetherscan.round_data.process_identity", identities.get)
        producer.start()
        real_relay, never = producer._log_relay, threading.Event()
        stuck = threading.Thread(target=never.wait, args=(60,), daemon=True)
        stuck.start()
        # A listener whose thread never sees its sentinel; its own stop() would wait for it.
        producer._log_relay = SimpleNamespace(
            queue=None, _thread=stuck, enqueue_sentinel=lambda: None, stop=stuck.join
        )
        try:
            finished = threading.Event()

            def _shutdown():
                producer.shutdown(timeout=0.3)
                finished.set()

            with caplog.at_level("WARNING", logger="aetherscan.round_data"):
                threading.Thread(target=_shutdown, daemon=True).start()
                assert finished.wait(10), "shutdown() waited for the log relay"
            assert "log relay did not stop" in caplog.text
            assert _producer_files(tmp_path) == []
        finally:
            never.set()
            real_relay.stop()


_LISTENER_AT_EXIT = """
import logging
import sys
from logging.handlers import QueueListener
from types import SimpleNamespace

from aetherscan.logger import logger as logger_module
from aetherscan.round_data import _MP_CONTEXT

if __name__ == "__main__":
    queue = _MP_CONTEXT.Queue()
    listener = QueueListener(queue, logging.NullHandler())
    listener.start()
    queue._wlock.acquire()  # what a process killed in the middle of a write leaves behind
    if sys.argv[1] == "relay":
        print("stopped:", logger_module.stop_listener_within(listener, 0.5), flush=True)
    else:
        # The main logger's own stop(), on the attributes it uses.
        logger_module._LISTENER_STOP_TIMEOUT_S = 0.5
        main_logger = SimpleNamespace(slack_handler=None, log_listener=listener, log_queue=queue)
        logger_module.Logger.stop(main_logger)
        print("stopped: returned", flush=True)
"""


@pytest.mark.parametrize(
    ("who", "said"), [("relay", "stopped: False"), ("main_logger", "stopped: returned")]
)
def test_a_log_queue_that_a_killed_writer_left_locked_does_not_hold_the_exit(tmp_path, who, said):
    """The real queue and a real interpreter exit, for the producer's relay and for the main
    logger (#538): the listener's stop is abandoned after its timeout, and the exit does not
    join this process's feeder thread, which waits on the same lock as the sentinel."""
    script = tmp_path / "listener_at_exit.py"
    script.write_text(_LISTENER_AT_EXIT)
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    process = subprocess.Popen(
        [sys.executable, str(script), who], env=environment, stdout=subprocess.PIPE, text=True
    )
    try:
        output, _ = process.communicate(timeout=60)
    except subprocess.TimeoutExpired:
        process.kill()
        process.communicate()
        pytest.fail("the interpreter did not exit: it waited on a queue that cannot be written")
    assert output.strip() == said
    assert process.returncode == 0


def test_the_producers_workers_take_sigterm_with_the_default_action(monkeypatch):
    """Every worker of the producer's pool starts in _init_producer_worker. It sets the
    default action itself, before the pool's own initializer runs: whatever starts the
    workers, none can run the producer's handler, which removes the spool its siblings load."""
    from aetherscan.round_data import _init_producer_worker  # noqa: PLC0415

    # The watch would end THIS process when its pipe closes: give it nothing to wait for.
    monkeypatch.setattr("aetherscan.round_data._exit_when_producer_dies", lambda alive: None)
    seen = []
    previous = signal.signal(signal.SIGTERM, lambda *_: None)
    try:
        _init_producer_worker(None, lambda: seen.append(signal.getsignal(signal.SIGTERM)))
        assert seen == [signal.SIG_DFL]
    finally:
        signal.signal(signal.SIGTERM, previous)


def test_stopping_a_listener_starts_no_thread(monkeypatch):
    """The bounded stop may run while the interpreter is shutting down, when a thread can no
    longer be started (CPython 3.12): it is the listener's own stop with a timeout on the
    join, not a stop on a helper thread."""
    import logging  # noqa: PLC0415
    import queue as thread_queue  # noqa: PLC0415
    from logging.handlers import QueueListener  # noqa: PLC0415

    from aetherscan.logger.logger import stop_listener_within  # noqa: PLC0415
    from aetherscan.round_data import _MP_CONTEXT  # noqa: PLC0415

    listener = QueueListener(thread_queue.Queue(), logging.NullHandler())
    listener.start()

    def _refuse(self):
        raise RuntimeError("can't create new thread at interpreter shutdown")

    # A queue of the kind the producer's relay has, to which this process has never written:
    # the sentinel would be its first write, and the queue starts a feeder thread for it.
    fresh = _MP_CONTEXT.Queue()
    relay = QueueListener(fresh, logging.NullHandler())
    relay.start()

    with monkeypatch.context() as no_threads:
        no_threads.setattr(threading.Thread, "start", _refuse)
        assert stop_listener_within(listener, 10) is True
        assert listener._thread is None
        assert stop_listener_within(listener, 10) is True  # a second call is a no-op
        # The sentinel cannot be sent: the answer is False, not an exception that would
        # take shutdown()'s bookkeeping with it.
        assert stop_listener_within(relay, 0.2) is False

    # Threads can be started again: the same relay stops in the ordinary way.
    fresh._thread = None  # 3.10 leaves the thread it could not start; 3.12 clears it itself
    assert stop_listener_within(relay, 10) is True
    fresh.close()
    fresh.cancel_join_thread()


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
