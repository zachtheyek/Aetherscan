# NOTE: come back to this later

"""Unit tests for aetherscan.preprocessing: hit deduplication, CSV cadence grouping,
content-addressed cadence filenames, JSON coercion, DC-spike removal, spline bandpass fitting,
the vectorized normality test (equivalence-gated against scipy.stats.normaltest), the fused
energy-detection worker, downsample-at-extraction, provenance derivation, and the
legacy-vs-downsampled load_inference_data paths."""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import h5py
import numpy as np
import pytest
from scipy import stats
from skimage.transform import downscale_local_mean

from aetherscan import backgrounds, preprocessing, receiver_bands
from aetherscan.config import LEGACY_NORMALIZATION, get_config
from aetherscan.db import get_machine_name
from aetherscan.display_tag import display_tag
from aetherscan.normalization import log_norm
from aetherscan.owned_tmp import build_tmp_path, parse_tmp_owner
from aetherscan.pfb import edge_mid_power_ratio, equalize_passband, gen_coarse_channel_response
from aetherscan.preprocessing import (
    ED_STAT_HIST_EDGES,
    CadenceGroup,
    CadenceResult,
    CadenceSkipError,
    DataPreprocessor,
    InvalidInferenceDataError,
    NoInferenceDataError,
    PendingCadence,
    _chunk_cache_kwargs,
    _decimate_for_plot,
    _energy_detect_channel_worker,
    _extract_stamps_worker,
    _fit_channel_bandpass,
    _format_array_size,
    _log_norm_chunk_vectorized,
    _lognorm_worker,
    _pfb_flatten_bandpass,
    _remove_dc_spike,
    _sliding_normality_k2,
    _spline_flatten_bandpass,
    derive_cadence_provenance,
    detection_window_count,
    group_observations_from_csv,
)
from aetherscan.receiver_bands import is_skipped
from aetherscan.run_state import inference_config_fingerprint, preprocessing_config_fingerprint

_TESTS_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIXTURES_DIR = os.path.join(_TESTS_ROOT, "fixtures")


def _scipy_window_loop(
    channel: np.ndarray, window_size: int, step_size: int
) -> tuple[list[int], list[float]]:
    """The historical per-window normaltest loop (indices + statistics), used as the oracle."""
    indices, statistics = [], []
    for i in range(0, channel.shape[1] - window_size, step_size):
        s, _ = stats.normaltest(channel[:, i : i + window_size].flatten())
        indices.append(i)
        statistics.append(float(s))
    return indices, statistics


@pytest.fixture
def group_cols():
    """The real grouping columns from InferenceConfig — read from the config rather than
    duplicated, so these tests track the defaults the pipeline actually uses."""
    return list(get_config().inference.cadence_group_by_cols)


@pytest.fixture
def h5_col():
    return get_config().inference.cadence_h5_path_col


class TestDeduplicateHits:
    def test_empty_input(self):
        assert DataPreprocessor._deduplicate_hits([], stamp_width=512) == []

    def test_far_apart_hits_survive(self):
        hits = [(0, 5.0, 0.01), (300, 4.0, 0.01)]
        assert DataPreprocessor._deduplicate_hits(hits, stamp_width=512) == hits

    def test_nearby_hits_merge_keeping_higher_statistic(self):
        hits = [(0, 5.0, 0.01), (100, 9.0, 0.02)]
        assert DataPreprocessor._deduplicate_hits(hits, stamp_width=512) == [(100, 9.0, 0.02)]

    def test_merge_is_greedy_left_to_right(self):
        # 0 and 100 merge (keep 100 @ 9.0); 300 is then within 256 of 100 but weaker,
        # so it merges away too — one survivor.
        hits = [(0, 5.0, 0.01), (100, 9.0, 0.02), (300, 2.0, 0.03)]
        assert DataPreprocessor._deduplicate_hits(hits, stamp_width=512) == [(100, 9.0, 0.02)]

    def test_input_order_does_not_matter(self):
        hits = [(300, 2.0, 0.03), (0, 5.0, 0.01), (100, 9.0, 0.02)]
        assert DataPreprocessor._deduplicate_hits(hits, stamp_width=512) == [(100, 9.0, 0.02)]

    def test_boundary_distance_exactly_half_width_kept(self):
        # Merge condition is strict (<): a gap of exactly stamp_width // 2 keeps both.
        hits = [(0, 5.0, 0.01), (256, 4.0, 0.02)]
        assert DataPreprocessor._deduplicate_hits(hits, stamp_width=512) == hits


class TestGroupObservationsFromCsv:
    def test_valid_and_flagged_groups(self, make_inference_csv, group_cols, h5_col):
        key_a = {
            "Target": "HIP110750",
            "Session": "AGBT21B_999_31",
            "Band": "L",
            "Cadence ID": "0",
            "Frequency": "1400",
        }
        key_b = {**key_a, "Cadence ID": "1"}
        csv_path = make_inference_csv(
            "two_groups.csv",
            groups=[
                (key_a, [f"/data/a_{i}.h5" for i in range(6)]),
                (key_b, [f"/data/b_{i}.h5" for i in range(3)]),  # short cadence -> flagged
            ],
        )
        valid, flagged = group_observations_from_csv(
            str(csv_path), group_cols, h5_col, expected_obs=6
        )
        assert len(valid) == 1
        assert len(flagged) == 1
        assert valid[0].is_valid is True
        assert valid[0].key == tuple(key_a[c] for c in group_cols)
        # Row order within the group is preserved.
        assert valid[0].h5_paths == [f"/data/a_{i}.h5" for i in range(6)]
        assert flagged[0].is_valid is False
        assert len(flagged[0].h5_paths) == 3

    def test_missing_column_raises_keyerror(self, make_inference_csv, group_cols, h5_col):
        csv_path = make_inference_csv("ok.csv")
        with pytest.raises(KeyError, match="missing required column"):
            group_observations_from_csv(
                str(csv_path), [*group_cols, "Nonexistent"], h5_col, expected_obs=6
            )

    def test_missing_file_raises(self, group_cols, h5_col):
        with pytest.raises(FileNotFoundError):
            group_observations_from_csv("/nope.csv", group_cols, h5_col)

    def test_expected_obs_parameter(self, make_inference_csv, group_cols, h5_col):
        key = {
            "Target": "T",
            "Session": "S",
            "Band": "L",
            "Cadence ID": "0",
            "Frequency": "1",
        }
        csv_path = make_inference_csv("three.csv", groups=[(key, ["/a.h5", "/b.h5", "/c.h5"])])
        valid, flagged = group_observations_from_csv(
            str(csv_path), group_cols, h5_col, expected_obs=3
        )
        assert len(valid) == 1
        assert flagged == []

    def test_empty_catalog_returns_no_groups(self, make_inference_csv, group_cols, h5_col):
        # A header-only catalog is not a hard error at this layer: grouping degrades to two
        # empty lists (the loud "no work" failure is raised later, in the inference command).
        key = {
            "Target": "T",
            "Session": "S",
            "Band": "L",
            "Cadence ID": "0",
            "Frequency": "1",
        }
        csv_path = make_inference_csv("header_only.csv", groups=[(key, [])])
        valid, flagged = group_observations_from_csv(
            str(csv_path), group_cols, h5_col, expected_obs=6
        )
        assert valid == []
        assert flagged == []

    def test_headerless_catalog_raises_keyerror(self, tmp_path, group_cols, h5_col):
        # A catalog with no parseable header (e.g. an empty/truncated file) has none of the
        # required columns, so grouping fails loudly rather than silently yielding nothing.
        empty = tmp_path / "headerless.csv"
        empty.write_text("")
        with pytest.raises(KeyError, match="missing required column"):
            group_observations_from_csv(str(empty), group_cols, h5_col)

    def test_missing_path_row_skipped_with_warning(self, tmp_path, group_cols, h5_col, caplog):
        """A row whose h5-path cell is missing (ragged row -> csv.DictReader None) or blank is
        skipped with a warning and never grouped under a None/empty path, while the rest of the
        catalog is grouped normally (skip-and-continue)."""
        import csv as _csv  # noqa: PLC0415

        header = [*group_cols, h5_col]
        good_vals = [f"good_{i}" for i in range(len(group_cols))]
        bad_vals = [f"bad_{i}" for i in range(len(group_cols))]

        csv_path = tmp_path / "with_missing_path.csv"
        with open(csv_path, "w", newline="") as f:
            writer = _csv.writer(f)
            writer.writerow(header)
            for i in range(6):  # a complete, valid cadence
                writer.writerow([*good_vals, f"/data/good_{i}.h5"])
            writer.writerow([*bad_vals, ""])  # blank h5-path cell
            writer.writerow(bad_vals)  # ragged row: no h5-path field -> DictReader None

        with caplog.at_level(logging.WARNING, logger="aetherscan.preprocessing"):
            valid, flagged = group_observations_from_csv(
                str(csv_path), group_cols, h5_col, expected_obs=6
            )

        # The valid cadence survives intact; the bad key never entered the grouping at all.
        assert len(valid) == 1
        assert valid[0].key == tuple(good_vals)
        assert valid[0].h5_paths == [f"/data/good_{i}.h5" for i in range(6)]
        assert tuple(bad_vals) not in {g.key for g in (*valid, *flagged)}
        # Both malformed rows were warned about.
        missing_warnings = [
            r
            for r in caplog.records
            if r.levelno == logging.WARNING and "missing/empty" in r.getMessage()
        ]
        assert len(missing_warnings) == 2


@pytest.fixture(
    params=[
        "node_major",
        "interleaved",
        "three_nodes",
        "incomplete",
        "spliced",
        "no_id",
        "blank_id",
        "odd",
    ]
)
def node_group_case(request, make_inference_csv):
    shape = request.param
    nodes = ["blc46", "blc26", "blc100"] if shape == "three_nodes" else ["blc46", "blc26"]
    if shape == "incomplete":
        nodes = ["blc26", "blc30"]
    scans = [10, 2, 11, 3, 12, 4]
    streams = {
        node: [f"/data/{node}_guppi_58795_1234_T_{scan:04}.h5" for scan in scans] for node in nodes
    }
    paths = [path for stream in streams.values() for path in stream]
    id_column = " cAdEnCe iD " if shape == "three_nodes" else "Cadence ID"
    key = {
        "Target": "T",
        "Session": "S",
        "Band": "C",
        id_column: " 44740 " if shape == "node_major" else "44740",
        "Frequency": "5063",
    }
    if shape == "interleaved":
        paths = [path for scan in zip(*streams.values(), strict=True) for path in scan]
    elif shape == "incomplete":
        key.update({"Target": "NGC636", "Session": "AGBT21A_996_52", id_column: "360109"})
        paths[-1] = "/data/guppi_58795_1234_HIP_0004.h5"
    elif shape == "spliced":
        paths = [f"/data/blc46/spliced_{Path(path).name}" for path in paths[:6]] * 2
    elif shape == "no_id":
        del key[id_column]
    elif shape == "blank_id":
        key[id_column] = "  "
    elif shape == "odd":
        paths.pop()

    csv_path = make_inference_csv("nodes.csv", groups=[(key, paths)])
    return shape, str(csv_path), key, paths, streams


class TestGroupNodeStreams:
    def test_group_splits_only_complete_node_streams(self, node_group_case, h5_col, caplog):
        shape, csv_path, key, paths, streams = node_group_case
        with caplog.at_level(logging.INFO, logger=preprocessing.__name__):
            valid, flagged = group_observations_from_csv(
                csv_path, list(key), h5_col, split_node_streams=True
            )

        if shape in {"node_major", "interleaved", "three_nodes"}:
            assert flagged == []
            assert valid == [
                preprocessing.CadenceGroup(
                    ("T", "S", "C", f"44740-{node}", "5063"), stream, csv_path, 6, True
                )
                for node, stream in streams.items()
            ]
            assert f"split 1 group(s) into {len(streams)} node stream(s)" in caplog.text
            return

        assert valid == []
        assert flagged == [
            preprocessing.CadenceGroup(tuple(key.values()), paths, csv_path, 6, False)
        ]
        warnings = [
            message for _, level, message in caplog.record_tuples if level == logging.WARNING
        ]
        ordinary_warning = (
            f"Found 1 cadence group(s) in {csv_path} with obs count != 6; flagged and skipped. "
            f"First 1: {[(tuple(key.values()), len(paths))]}"
        )
        if shape == "incomplete":
            assert any(
                all(
                    reason in message
                    for reason in (
                        "blc26: 6 rows",
                        "blc30: 5 rows",
                        "1 file without a node prefix",
                    )
                )
                for message in warnings
            )
        elif shape == "no_id":
            assert any(
                "the grouping columns have no Cadence ID column" in message for message in warnings
            )
        elif shape == "blank_id":
            assert any("the Cadence ID value is blank" in message for message in warnings)
        elif shape == "odd":
            assert any("(blc46: 6 rows, blc26: 5 rows)" in message for message in warnings)
        else:
            assert warnings == [ordinary_warning]
        assert "split 0 group(s) into 0 node stream(s)" in caplog.text

    def test_group_preserves_default_results_and_messages(self, node_group_case, h5_col, caplog):
        _, csv_path, key, paths, _ = node_group_case
        with caplog.at_level(logging.INFO, logger=preprocessing.__name__):
            groups = group_observations_from_csv(csv_path, list(key), h5_col)
            messages = caplog.messages
            caplog.clear()
            explicit_off = group_observations_from_csv(
                csv_path, list(key), h5_col, split_node_streams=False
            )

        assert (
            groups
            == explicit_off
            == (
                [],
                [preprocessing.CadenceGroup(tuple(key.values()), paths, csv_path, 6, False)],
            )
        )
        assert (
            messages
            == caplog.messages
            == [
                f"Found 1 cadence group(s) in {csv_path} with obs count != 6; flagged and skipped. "
                f"First 1: {[(tuple(key.values()), len(paths))]}",
                f"Grouped {csv_path}: 0 valid cadence(s), 1 flagged (expected_obs=6)",
            ]
        )

    @pytest.mark.parametrize("node_group_case", ["node_major"], indirect=True)
    def test_group_stream_key_supplies_qualified_provenance(self, node_group_case, h5_col):
        _, csv_path, key, _, _ = node_group_case
        groups, _ = group_observations_from_csv(
            csv_path, list(key), h5_col, split_node_streams=True
        )
        assert [
            derive_cadence_provenance(group.key, list(key), {})["cadence_id"] for group in groups
        ] == ["44740-blc46", "44740-blc26"]

    def test_group_warning_counts_files_without_a_node_prefix(
        self, make_inference_csv, group_cols, h5_col, caplog
    ):
        key = dict(zip(group_cols, ("T", "S", "C", "44740", "5063"), strict=True))
        paths = [f"/data/blc46_guppi_{scan}.h5" for scan in range(6)]
        paths += [f"/data/spliced_guppi_{scan}.h5" for scan in range(6)]
        csv_path = str(make_inference_csv("mixed.csv", groups=[(key, paths)]))

        valid, flagged = group_observations_from_csv(
            csv_path, group_cols, h5_col, split_node_streams=True
        )

        assert valid == [] and len(flagged) == 1
        assert (
            "Could not split node streams (blc46: 6 rows, 6 files without a node prefix)"
            in caplog.text
        )

    @pytest.mark.parametrize("counts", [(7, 5), (12,), (6, 7), (6, 1)])
    def test_group_warns_on_wrong_prefixed_node_counts(
        self, make_inference_csv, group_cols, h5_col, caplog, counts
    ):
        key = dict(zip(group_cols, ("T", "S", "C", "44740", "5063"), strict=True))
        paths = [
            f"/data/blc{node}_guppi_{scan}.h5"
            for node, count in enumerate(counts)
            for scan in range(count)
        ]
        csv_path = str(make_inference_csv("nodes.csv", groups=[(key, paths)]))

        valid, flagged = group_observations_from_csv(
            csv_path, group_cols, h5_col, split_node_streams=True
        )

        assert valid == []
        assert flagged == [
            preprocessing.CadenceGroup(tuple(key.values()), paths, csv_path, 6, False)
        ]
        expected_counts = ", ".join(
            f"blc{node}: {count} row{'' if count == 1 else 's'}"
            for node, count in enumerate(counts)
        )
        assert f"Could not split node streams ({expected_counts})" in caplog.text

    @pytest.mark.parametrize("node_group_case", ["node_major"], indirect=True)
    def test_group_keeps_single_complete_node_key(
        self, node_group_case, make_inference_csv, h5_col
    ):
        _, _, key, _, streams = node_group_case
        paths = streams["blc46"]
        csv_path = str(make_inference_csv("single.csv", groups=[(key, paths)]))

        valid, flagged = group_observations_from_csv(
            csv_path, list(key), h5_col, split_node_streams=True
        )

        assert flagged == []
        assert valid == [preprocessing.CadenceGroup(tuple(key.values()), paths, csv_path, 6, True)]

    @pytest.mark.parametrize("node_group_case", ["node_major"], indirect=True)
    @pytest.mark.parametrize("existing_id", ["44740-blc26", " 44740-blc46 "], ids=["raw", "padded"])
    def test_group_rejects_entire_split_when_later_catalog_key_collides(
        self, node_group_case, make_inference_csv, h5_col, caplog, existing_id
    ):
        _, _, key, paths, _ = node_group_case
        existing_key = {**key, "Cadence ID": existing_id}
        existing_paths = [f"/data/already_qualified_{scan}.h5" for scan in range(6)]
        csv_path = str(
            make_inference_csv(
                "collision.csv", groups=[(key, paths), (existing_key, existing_paths)]
            )
        )

        valid, flagged = group_observations_from_csv(
            csv_path, list(key), h5_col, split_node_streams=True
        )

        existing = tuple(existing_key.values())
        assert valid == [preprocessing.CadenceGroup(existing, existing_paths, csv_path, 6, True)]
        assert flagged == [
            preprocessing.CadenceGroup(tuple(key.values()), paths, csv_path, 6, False)
        ]
        qualified = tuple({**existing_key, "Cadence ID": existing_id.strip()}.values())
        assert f"qualified key {qualified} is already used by another cadence of this catalog" in (
            caplog.text
        )

    @pytest.mark.parametrize("node_group_case", ["node_major"], indirect=True)
    def test_group_keeps_first_split_when_stream_keys_are_already_issued(
        self, node_group_case, make_inference_csv, h5_col, caplog
    ):
        _, _, key, paths, streams = node_group_case
        first = {**key, "Cadence ID": "44740"}
        second = {**key, "Cadence ID": " 44740"}
        second_paths = [f"/other{path}" for path in paths]
        csv_path = str(
            make_inference_csv("collision.csv", groups=[(first, paths), (second, second_paths)])
        )

        valid, flagged = group_observations_from_csv(
            csv_path, list(key), h5_col, split_node_streams=True
        )

        assert valid == [
            preprocessing.CadenceGroup(
                ("T", "S", "C", f"44740-{node}", "5063"), stream, csv_path, 6, True
            )
            for node, stream in streams.items()
        ]
        assert flagged == [
            preprocessing.CadenceGroup(tuple(second.values()), second_paths, csv_path, 6, False)
        ]
        qualified = ("T", "S", "C", "44740-blc46", "5063")
        assert f"qualified key {qualified} is already used by another cadence of this catalog" in (
            caplog.text
        )

    @pytest.mark.parametrize("node_group_case", ["node_major"], indirect=True)
    def test_group_plans_one_unit_per_node(self, initialized_runtime, node_group_case):
        _, csv_path, _, _, streams = node_group_case
        get_config().data.inference_files = [Path(csv_path).name]

        units = DataPreprocessor().plan_cadences()

        assert [unit.index for unit in units] == [1, 2]
        assert [unit.group.key for unit in units] == [
            ("T", "S", "C", "44740-blc46", "5063"),
            ("T", "S", "C", "44740-blc26", "5063"),
        ]
        assert [unit.group.h5_paths for unit in units] == list(streams.values())

    def test_only_inference_enables_group_splitting(self, initialized_runtime, monkeypatch):
        config = get_config()
        config.data.inference_files = ["nodes.csv"]
        catalog = config.get_inference_file_path("nodes.csv")
        columns = config.inference.cadence_group_by_cols
        path_column = config.inference.cadence_h5_path_col
        grouping = Mock(return_value=([], []))
        monkeypatch.setattr(preprocessing, "group_observations_from_csv", grouping)
        monkeypatch.setattr(backgrounds, "_catalog_attrs", lambda *args: ({}, set(), set()))

        backgrounds._plan_catalog(
            Path(catalog),
            {"group_by_cols": columns, "h5_path_col": path_column},
            {"excluded_targets": (), "excluded_groups": ()},
            config.data_path,
        )
        grouping.assert_called_once_with(catalog, columns, path_column, expected_obs=6)
        grouping.reset_mock()

        DataPreprocessor().plan_cadences()

        grouping.assert_called_once_with(
            csv_path=catalog,
            group_by_cols=columns,
            h5_path_col=path_column,
            expected_obs=config.inference.cadence_expected_obs,
            split_node_streams=True,
        )


class TestCadenceNpyFilename:
    """#412: stamp filenames are content-addressed — 12 sha256 hex chars over the ORDERED h5
    path list. No trace of the source catalog's name or the group key survives in the name."""

    def test_deterministic_hex_name(self):
        paths = [f"/data/obs_{i}.h5" for i in range(6)]
        name = DataPreprocessor._cadence_npy_filename(paths)
        assert re.fullmatch(r"[0-9a-f]{12}\.npy", name)
        assert name == DataPreprocessor._cadence_npy_filename(list(paths))

    def test_order_sensitive(self):
        # ABACAD order is scientifically meaningful: the same files listed in a different
        # order are a different cadence and must resolve to a different cache entry.
        paths = [f"/data/obs_{i}.h5" for i in range(6)]
        assert DataPreprocessor._cadence_npy_filename(paths) != (
            DataPreprocessor._cadence_npy_filename(list(reversed(paths)))
        )

    def test_different_files_differ(self):
        a = DataPreprocessor._cadence_npy_filename([f"/data/a_{i}.h5" for i in range(6)])
        b = DataPreprocessor._cadence_npy_filename([f"/data/b_{i}.h5" for i in range(6)])
        assert a != b

    def test_no_concatenation_ambiguity(self):
        # The list is JSON-encoded before hashing, so ["ab","c"] and ["a","bc"] can't collide
        assert DataPreprocessor._cadence_npy_filename(["ab", "c"]) != (
            DataPreprocessor._cadence_npy_filename(["a", "bc"])
        )

    def test_golden_digest_is_a_cross_version_contract(self):
        # The exact digest is persisted on-disk state: every future release must compute
        # sha256(json.dumps(list(h5_paths)))[:12] byte-for-byte (json.dumps's default ", "
        # separator included), or every existing cache entry is silently orphaned. If this
        # test fails, you are breaking cache compatibility — that needs to be a deliberate,
        # documented decision, not a refactor side effect.
        paths = [f"/data/obs_{i}.h5" for i in range(6)]
        assert DataPreprocessor._cadence_npy_filename(paths) == "a182acea8ce3.npy"

    @pytest.mark.parametrize(
        ("paths", "filename", "seed"),
        [
            (["/data/a.h5", "/data/b.h5"], "dcf6ce3ec609.npy", 242952580285961),
            (["/data/b.h5", "/data/a.h5"], "f8db8d79ea1e.npy", 273621855103518),
        ],
    )
    def test_identity_preserves_stamp_filename_and_seed(self, paths, filename, seed):
        from aetherscan.seeding import cadence_content_key  # noqa: PLC0415

        assert DataPreprocessor._cadence_npy_filename(paths) == filename
        assert cadence_content_key(paths) == seed
        identity = DataPreprocessor.cadence_identity(paths)
        assert re.fullmatch(r"[0-9a-f]{64}", identity)
        assert f"{identity[:12]}.npy" == filename

    def test_identity_depends_only_on_ordered_paths(self, make_inference_csv, group_cols, h5_col):
        key = dict(zip(group_cols, ("T", "S", "L", "57899_3577", "1400"), strict=True))
        paths = [f"/data/node1_{i}.h5" for i in range(6)]
        node2 = {**key, "Cadence ID": "57899_3578"}
        path_a = make_inference_csv(
            "a.csv", [(key, paths), (node2, [p.replace("node1", "node2") for p in paths])]
        )
        path_b = make_inference_csv("b.csv", [(key, paths)])
        path_c = make_inference_csv("c.csv", [({**key, "Frequency": "1450"}, paths)])
        path_d = make_inference_csv("d.csv", [(key, paths[::-1])])

        (original, other_node), _ = group_observations_from_csv(str(path_a), group_cols, h5_col)
        (same_label,), _ = group_observations_from_csv(str(path_b), group_cols, h5_col)
        (other_frequency,), _ = group_observations_from_csv(str(path_c), group_cols, h5_col)
        (other_columns,), _ = group_observations_from_csv(str(path_b), group_cols[:-1], h5_col)
        (reversed_order,), _ = group_observations_from_csv(str(path_d), group_cols, h5_col)

        identity = DataPreprocessor.cadence_identity(original.h5_paths)
        assert same_label.csv_path != original.csv_path
        assert same_label.key == original.key
        assert other_frequency.key != original.key
        assert other_columns.key != original.key
        for group in (same_label, other_frequency, other_columns):
            assert DataPreprocessor.cadence_identity(group.h5_paths) == identity
        for group in (other_node, reversed_order):
            assert DataPreprocessor.cadence_identity(group.h5_paths) != identity


class TestToJsonSafe:
    def test_bytes_decode(self):
        assert DataPreprocessor._to_json_safe(b"HIP110750") == "HIP110750"

    def test_numpy_scalars(self):
        assert DataPreprocessor._to_json_safe(np.float32(1.5)) == 1.5
        assert DataPreprocessor._to_json_safe(np.int64(7)) == 7
        assert DataPreprocessor._to_json_safe(np.bool_(True)) is True

    def test_ndarray_to_list(self):
        result = DataPreprocessor._to_json_safe(np.arange(3, dtype=np.int32))
        assert result == [0, 1, 2]
        assert all(isinstance(v, int) for v in result)

    def test_nested_structures_and_keys(self):
        obj = {
            1: {"vals": np.array([1.0, 2.0], dtype=np.float64)},
            "meta": (b"x", np.int16(2)),
        }
        result = DataPreprocessor._to_json_safe(obj)
        assert result == {"1": {"vals": [1.0, 2.0]}, "meta": ["x", 2]}

    def test_plain_values_pass_through(self):
        assert DataPreprocessor._to_json_safe("s") == "s"
        assert DataPreprocessor._to_json_safe(3.5) == 3.5
        assert DataPreprocessor._to_json_safe(None) is None


class TestRemoveDcSpike:
    def test_spike_replaced_by_neighbor_interpolation(self):
        rng = np.random.default_rng(9)
        coarse_width, n_coarse = 32, 3
        block = rng.chisquare(df=4, size=(4, n_coarse * coarse_width))
        original = block.copy()

        _remove_dc_spike(block, coarse_width, n_coarse)

        half = coarse_width // 2
        for i in range(n_coarse):
            dc = i * coarse_width + half
            np.testing.assert_allclose(
                block[:, dc], (original[:, dc + 1] + original[:, dc - 3]) / 2
            )
            np.testing.assert_allclose(
                block[:, dc - 1], (original[:, dc + 2] + original[:, dc - 2]) / 2
            )
            # Everything else in the channel is untouched.
            untouched = [
                j for j in range(i * coarse_width, (i + 1) * coarse_width) if j not in (dc, dc - 1)
            ]
            np.testing.assert_array_equal(block[:, untouched], original[:, untouched])

    def test_visible_spike_is_flattened(self):
        coarse_width = 64
        block = np.ones((4, coarse_width))
        dc = coarse_width // 2
        block[:, dc] = 100.0
        block[:, dc - 1] = 100.0
        _remove_dc_spike(block, coarse_width, 1)
        np.testing.assert_allclose(block, np.ones((4, coarse_width)))


class TestDeriveCadenceProvenance:
    GROUP_COLS = ["Target", "Session", "Band", "Cadence ID", "Frequency"]

    def _metadata(self, **overrides):
        metadata = {
            "h5_paths": [f"/data/obs_{i}.h5" for i in range(6)],
            "header": {"tstart": 58306.36766203704, "fch1": 2251.46, "foff": -2.79e-06},
            "stamp_frequencies_mhz": [2250.0, 2249.5, 2249.0],
        }
        metadata.update(overrides)
        return metadata

    def test_full_mapping(self):
        key = ("DDO210", "AGBT18A_999_103", "L", "24777", "2251")
        prov = derive_cadence_provenance(key, self.GROUP_COLS, self._metadata())
        assert prov["target"] == "DDO210"
        assert prov["session"] == "AGBT18A_999_103"
        assert prov["band"] == "L"
        assert prov["cadence_id"] == "24777"
        assert prov["timestamp_observed"] == pytest.approx(58306.36766203704)
        assert prov["h5_path"] == "/data/obs_0.h5"
        assert prov["stamp_frequencies_mhz"] == [2250.0, 2249.5, 2249.0]

    def test_column_matching_is_case_insensitive(self):
        cols = ["target", "SESSION", " Band ", "cadence id", "frequency"]
        key = ("T1", "S1", "X", "3", "1400")
        prov = derive_cadence_provenance(key, cols, self._metadata())
        assert prov["target"] == "T1"
        assert prov["session"] == "S1"
        assert prov["band"] == "X"
        assert prov["cadence_id"] == "3"

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("57899_3577", "57899_3577"),  # The base silently returned integer 578993577.
            ("52305_blc03", "52305_blc03"),  # The base returned None with a warning.
            (" 24777 ", "24777"),
            ("", None),
            ("  ", None),
        ],
    )
    def test_catalog_cadence_id_is_stripped_text_without_warnings(self, caplog, raw, expected):
        key = ("T", "S", "L", raw, "1400")
        with caplog.at_level(logging.WARNING, logger=preprocessing.__name__):
            prov = derive_cadence_provenance(key, self.GROUP_COLS, self._metadata())
        assert prov["cadence_id"] == expected
        assert not [record for record in caplog.records if record.levelno >= logging.WARNING]

    def test_missing_metadata_degrades_to_sparse(self):
        key = ("T", "S", "L", "1", "1400")
        prov = derive_cadence_provenance(key, self.GROUP_COLS, {})
        assert prov["target"] == "T"
        assert prov["timestamp_observed"] is None
        assert prov["h5_path"] is None
        assert prov["stamp_frequencies_mhz"] is None

    def test_unknown_columns_yield_none_fields(self, caplog):
        with caplog.at_level(logging.WARNING, logger=preprocessing.__name__):
            prov = derive_cadence_provenance(("a", "b"), ["ColX", "ColY"], self._metadata())
        assert prov["target"] is None
        assert prov["session"] is None
        assert prov["band"] is None
        assert prov["cadence_id"] is None
        assert not [record for record in caplog.records if record.levelno >= logging.WARNING]


class TestLogNormChunkVectorized:
    """#298 I5: the vectorized chunk log-norm must reproduce _lognorm_worker bit-for-bit —
    same validity decisions, same float32 arithmetic, same zero-range guard."""

    def _chunk(self, dtype=np.float32):
        rng = np.random.default_rng(31)
        chunk = rng.chisquare(df=4, size=(8, 6, 4, 16)).astype(dtype)
        chunk[1, 0, 0, 0] = np.nan  # invalid: NaN
        chunk[3, 2, 1, 5] = np.inf  # invalid: Inf
        chunk[5] = 0.0  # invalid: non-positive max
        chunk[6] = 2.5  # valid but constant: zero range after the log shift
        # Invalid (#400): a negative finite value with positive max passed the old filter
        # and its log would NaN-poison the normalized row — now rejected like NaN/Inf
        chunk[7, 1, 2, 3] = -1.0
        return chunk

    def _worker_reference(self, chunk, monkeypatch):
        import aetherscan.preprocessing as preprocessing_module  # noqa: PLC0415

        monkeypatch.setattr(preprocessing_module, "_GLOBAL_CHUNK_DATA", chunk)
        rows, valid = [], []
        for i in range(len(chunk)):
            result = _lognorm_worker((i, LEGACY_NORMALIZATION))
            valid.append(result is not None)
            if result is not None:
                rows.append(result)
        return np.array(rows, dtype=np.float32), np.array(valid)

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_matches_lognorm_worker_bitwise(self, dtype, monkeypatch):
        chunk = self._chunk(dtype)
        expected_rows, expected_valid = self._worker_reference(chunk, monkeypatch)

        normalized, valid = _log_norm_chunk_vectorized(chunk, LEGACY_NORMALIZATION)

        np.testing.assert_array_equal(valid, expected_valid)
        np.testing.assert_array_equal(normalized, expected_rows)
        assert normalized.dtype == np.float32

    def test_all_invalid_chunk_returns_empty(self):
        chunk = np.zeros((3, 6, 4, 16), dtype=np.float32)
        normalized, valid = _log_norm_chunk_vectorized(chunk, LEGACY_NORMALIZATION)
        assert len(normalized) == 0
        assert not valid.any()

    def test_mode_is_required_on_both_paths(self):
        with pytest.raises(TypeError, match="normalization"):
            _log_norm_chunk_vectorized(self._chunk())
        with pytest.raises(ValueError, match="not enough values to unpack"):
            _lognorm_worker((0,))


class TestChunkCacheKwargs:
    def test_chunked_compressed_dataset_gets_sized_cache(self, make_h5_observation):
        # 16 chunks of (1, 1, 256) float32 = 1 KiB each -> stripe far below the 1 MiB
        # default, so force visibility by checking the sizing arithmetic directly
        path = make_h5_observation("chunked.h5", n_chans=2048, chunks=(1, 1, 256))
        kwargs = _chunk_cache_kwargs(str(path), time_bins=16)
        # Tiny chunks: default cache already covers the stripe -> no override
        assert kwargs == {}

    def test_large_chunks_get_cache_override(self, make_h5_observation):
        # One full-width chunk per time row (256 KiB each x 16 rows = 4 MiB stripe):
        # exceeds the 1 MiB default, so the cache must be sized up
        path = make_h5_observation("bigchunks.h5", n_chans=65536, chunks=(1, 1, 65536))
        kwargs = _chunk_cache_kwargs(str(path), time_bins=16)
        stripe = 16 * 65536 * 4
        assert kwargs["rdcc_nbytes"] >= stripe
        assert kwargs["rdcc_nbytes"] <= 512 * 1024**2
        assert kwargs["rdcc_w0"] == 0.0
        assert kwargs["rdcc_nslots"] > 0

    def test_contiguous_dataset_returns_defaults(self, make_h5_observation):
        path = make_h5_observation("contig.h5", n_chans=2048)
        assert _chunk_cache_kwargs(str(path), time_bins=16) == {}

    def test_missing_file_returns_defaults(self, tmp_path):
        assert _chunk_cache_kwargs(str(tmp_path / "nope.h5"), time_bins=16) == {}


class TestExtractStampsWorkerDownsample:
    def _run_worker(
        self, tmp_path, make_h5_observation, downsample_factor, stamp_starts=None, **h5_kwargs
    ):
        import h5py  # noqa: PLC0415

        time_bins, stamp_width = 16, 64
        stored_width = stamp_width // downsample_factor
        stamp_starts = stamp_starts if stamp_starts is not None else [0, 512, 1000]
        h5_path = make_h5_observation("obs.h5", n_chans=2048, **h5_kwargs)
        npy_path = str(tmp_path / f"stamps_x{downsample_factor}.npy")

        out = np.lib.format.open_memmap(
            npy_path,
            mode="w+",
            dtype=np.float32,
            shape=(len(stamp_starts), 6, time_bins, stored_width),
        )
        out.flush()
        del out

        # open_kwargs is computed once per obs file by the parent and shipped in the task
        # args (#301) — mirror that here
        _extract_stamps_worker(
            (
                npy_path,
                1,
                str(h5_path),
                stamp_starts,
                0,
                time_bins,
                stamp_width,
                downsample_factor,
                _chunk_cache_kwargs(str(h5_path), time_bins),
            )
        )

        written = np.load(npy_path)
        with h5py.File(h5_path, "r") as hf:
            raw = [hf["data"][:time_bins, 0, s : s + stamp_width] for s in stamp_starts]
        return written, raw

    def test_downsampled_stamps_match_downscale_local_mean(self, tmp_path, make_h5_observation):
        factor = 8
        written, raw = self._run_worker(tmp_path, make_h5_observation, factor)
        for i, stamp in enumerate(raw):
            expected = downscale_local_mean(stamp, (1, factor)).astype(np.float32)
            np.testing.assert_array_equal(written[i, 1], expected)
        # Untouched obs slots stay zero
        assert np.all(written[:, 0] == 0)

    def test_factor_one_stores_raw_stamps(self, tmp_path, make_h5_observation):
        written, raw = self._run_worker(tmp_path, make_h5_observation, 1)
        for i, stamp in enumerate(raw):
            np.testing.assert_array_equal(written[i, 1], stamp)

    def test_chunked_compressed_input_is_byte_identical(self, tmp_path, make_h5_observation):
        # The chunk-cache sizing is pure cache tuning: a chunked+compressed input (gzip
        # stands in for bitshuffle) must produce byte-identical stamps to the raw reads
        written, raw = self._run_worker(
            tmp_path, make_h5_observation, 8, chunks=(1, 1, 256), compression="gzip"
        )
        for i, stamp in enumerate(raw):
            expected = downscale_local_mean(stamp, (1, 8)).astype(np.float32)
            np.testing.assert_array_equal(written[i, 1], expected)

    def test_overlapping_windows_coalesce_byte_identical(self, tmp_path, make_h5_observation):
        """#301 fetches overlapping/abutting windows (the overlap_search triplet shape:
        gaps of stamp_width // 2) as one wide read sliced per stamp — the written stamps
        must be byte-identical to independent per-stamp reads, for both raw and
        downsampled storage."""
        overlapping = [0, 32, 64, 512, 544, 1000]  # two triplet-shaped chains + a loner
        for factor in (1, 8):
            written, raw = self._run_worker(
                tmp_path, make_h5_observation, factor, stamp_starts=overlapping
            )
            for i, stamp in enumerate(raw):
                expected = (
                    stamp
                    if factor == 1
                    else downscale_local_mean(stamp, (1, factor)).astype(np.float32)
                )
                np.testing.assert_array_equal(written[i, 1], expected)

    def test_coalesce_grouping_rules(self):
        from aetherscan.preprocessing import (  # noqa: PLC0415
            _COALESCE_MAX_BINS,
            _coalesce_stamp_groups,
        )

        # Empty input hardening (review note on #305): no [[0]] seed group
        assert _coalesce_stamp_groups([], 64) == []
        # Overlap/abut chains group; disjoint windows stay singletons
        assert _coalesce_stamp_groups([0, 32, 64, 512], 64) == [[0, 1, 2], [3]]
        # Abutting exactly (next start == previous end) still groups
        assert _coalesce_stamp_groups([0, 64, 128], 64) == [[0, 1, 2]]
        # A gap of one bin splits
        assert _coalesce_stamp_groups([0, 65], 64) == [[0], [1]]
        # The span cap breaks an otherwise-endless chain
        starts = list(range(0, _COALESCE_MAX_BINS + 4096, 32))
        groups = _coalesce_stamp_groups(starts, 64)
        assert len(groups) > 1
        for group in groups:
            assert starts[group[-1]] + 64 - starts[group[0]] <= _COALESCE_MAX_BINS


@pytest.fixture
def initialized_runtime():
    """DataPreprocessor needs live db + manager singletons; conftest tears them down.
    Returns the Database so tests can flush/query the run manifest."""
    from aetherscan.db import init_db  # noqa: PLC0415
    from aetherscan.manager import init_manager  # noqa: PLC0415

    init_manager()
    return init_db()


def _fail_extraction_in_pool(task):
    _, owner_pid, _ = parse_tmp_owner(task[0])
    assert os.getpid() != owner_pid
    raise RuntimeError("stamp extraction task failed in pool")


class TestProcessCadenceEndToEnd:
    """Sequential (no pool) end-to-end run of _process_cadence on synthetic .h5 observations
    with an injected non-Gaussian feature: exercises fused detection, both bandpass
    flatteners (spline on flat data, PFB on PFB-shaped data), dedup, overlap stamps,
    downsample-at-extraction, metadata, the debug overlay plot, and the resume path."""

    def _make_cadence(self, tmp_path, n_chans=2048, inject_at=768, pfb_shaped=False):
        import h5py  # noqa: PLC0415

        rng = np.random.default_rng(23)
        h5_paths = []
        for obs in range(6):
            # Gaussian background (k2 stays far below threshold) with a strong, narrow
            # non-Gaussian spur injected into the ON files only
            data = rng.normal(1000.0, 10.0, size=(16, 1, n_chans)).astype(np.float32)
            if obs in (0, 2, 4):
                data[:, 0, inject_at : inject_at + 4] *= 50.0
            if pfb_shaped:
                # Imprint the instrument passband the PFB flattener expects to divide out
                # (a flat recording would look like a static-response mismatch instead)
                response = gen_coarse_channel_response(512, n_chans // 512, 12)
                data *= np.tile(response, n_chans // 512).astype(np.float32)
            path = tmp_path / f"cad_obs_{obs}.h5"
            with h5py.File(path, "w") as hf:
                dset = hf.create_dataset("data", data=data)
                dset.attrs["fch1"] = 2251.46
                dset.attrs["foff"] = -2.7939677238464355e-06
                dset.attrs["nchans"] = n_chans
                dset.attrs["tstart"] = 58306.3676
            h5_paths.append(str(path))
        return h5_paths

    def _configure(self, bandpass_method="spline"):
        config = get_config()
        # In production main() resolves save_tag to {command}_{datetime} before any stage runs
        # (the dataclass default is None); mirror that here so tag-scoped output paths (e.g. the
        # bandpass debug overlay under plots/inference/{save_tag}/) resolve to a real directory.
        config.checkpoint.save_tag = "inf_20260101_120000"
        config.manager.n_processes = 1  # sequential: no pools/shm in unit tests
        config.data.time_bins = 16
        config.data.width_bin = 256
        config.data.downsample_factor = 8
        config.inference.coarse_channel_width = 512
        config.inference.bandpass_method = bandpass_method
        config.inference.spline_order = 4
        config.inference.detection_window_size = 64
        config.inference.detection_step_size = 32
        config.inference.stat_threshold = 500.0
        config.inference.stamp_width = 256
        config.inference.overlap_search = True
        config.inference.overlap_fraction = 0.5
        return config

    @pytest.fixture
    def extraction(self, tmp_path, initialized_runtime):
        self._configure()
        group = preprocessing.CadenceGroup(
            key=("T1", "S1", "L", "7", "2251"),
            h5_paths=self._make_cadence(tmp_path),
            csv_path="unused.csv",
            expected_obs=6,
            is_valid=True,
        )
        cache = tmp_path / "out"
        cache.mkdir()
        return DataPreprocessor(), group, cache / "cadence.npy"

    @pytest.mark.parametrize("error", [KeyboardInterrupt, RuntimeError])
    def test_extraction_cleans_tmp_on_failure(self, extraction, monkeypatch, error):
        preprocessor, group, npy_path = extraction

        def fail_extraction(task):
            assert os.path.getsize(task[0]) > 0
            raise error("interrupted extraction")

        with monkeypatch.context() as patch:
            patch.setattr(preprocessing, "_extract_stamps_worker", fail_extraction)
            with pytest.raises(error, match="interrupted extraction"):
                preprocessor._process_cadence(group, str(npy_path))
        assert not list(npy_path.parent.iterdir())

        result = preprocessor._process_cadence(group, str(npy_path))
        assert result is not None
        assert np.load(npy_path).shape[0] == result.n_hits > 0
        assert not list(npy_path.parent.glob("*.tmp*"))

    def test_pool_task_failure_cleans_tmp(self, extraction, monkeypatch):
        preprocessor, group, npy_path = extraction
        monkeypatch.setattr(preprocessor.config.manager, "n_processes", 2)
        monkeypatch.setattr(preprocessing, "_extract_stamps_worker", _fail_extraction_in_pool)
        preprocessor.start_energy_detection_pool()
        try:
            with pytest.raises(RuntimeError, match="stamp extraction task failed in pool"):
                preprocessor._process_cadence(group, str(npy_path))
            assert not list(npy_path.parent.iterdir())
        finally:
            preprocessor.stop_energy_detection_pool()

    @pytest.mark.parametrize("stage", ["write", "replace"])
    def test_metadata_cleans_tmp_on_failure(self, extraction, monkeypatch, stage):
        preprocessor, group, npy_path = extraction
        replace = os.replace

        def fail_write(obj, file, **kwargs):
            file.write("partial")
            raise OSError("metadata write failed")

        def fail_replace(source, target):
            if target.endswith(".json"):
                assert os.path.getsize(source) > 0
                raise OSError("metadata replace failed")
            replace(source, target)

        if stage == "write":
            monkeypatch.setattr(json, "dump", fail_write)
        else:
            monkeypatch.setattr(os, "replace", fail_replace)

        with pytest.raises(OSError, match=f"metadata {stage} failed"):
            preprocessor._process_cadence(group, str(npy_path))

        assert list(npy_path.parent.iterdir()) == [npy_path]

    @pytest.mark.parametrize(("bandpass_method", "pfb_shaped"), [("spline", False), ("pfb", True)])
    def test_process_and_resume(self, tmp_path, initialized_runtime, bandpass_method, pfb_shaped):
        from aetherscan.preprocessing import CadenceGroup  # noqa: PLC0415

        config = self._configure(bandpass_method)
        h5_paths = self._make_cadence(tmp_path, pfb_shaped=pfb_shaped)
        group = CadenceGroup(
            key=("T1", "S1", "L", "7", "2251"),
            h5_paths=h5_paths,
            csv_path="unused.csv",
            expected_obs=6,
            is_valid=True,
        )
        npy_path = str(tmp_path / "out" / "cadence.npy")
        os.makedirs(os.path.dirname(npy_path), exist_ok=True)

        # The cadence sweep applies the age fallback to old-format writer names.
        expired = (time.time() - 25 * 3600,) * 2
        legacy_tmp = os.path.splitext(npy_path)[0] + ".tmp.npy"
        with open(legacy_tmp, "wb") as f:
            f.write(b"a fixed-name file the sweep no longer targets")
        os.utime(legacy_tmp, expired)
        stale_unique_tmp = os.path.splitext(npy_path)[0] + f".12345.{'ab' * 16}.tmp.npy"
        with open(stale_unique_tmp, "wb") as f:
            f.write(b"junk from a SIGKILLed run")
        os.utime(stale_unique_tmp, expired)
        fresh_tmp = os.path.splitext(npy_path)[0] + f".67890.{'cd' * 16}.tmp.npy"
        with open(fresh_tmp, "wb") as f:
            f.write(b"a live concurrent run's in-progress write")

        preprocessor = DataPreprocessor()
        unit = PendingCadence(group, npy_path)
        result = preprocessor.process_pending_cadence(unit)

        assert result is not None and unit.skip_reason is None
        assert os.path.exists(legacy_tmp)  # untouched: the legacy sweep entry is gone
        os.remove(legacy_tmp)
        assert not os.path.exists(stale_unique_tmp)
        assert os.path.exists(fresh_tmp)
        os.remove(fresh_tmp)
        assert result is not None
        assert result.npy_path == npy_path
        stamps = np.load(npy_path)
        stored_width = config.inference.stamp_width // config.data.downsample_factor
        assert stamps.ndim == 4
        assert stamps.shape[1:] == (6, 16, stored_width)
        assert stamps.shape[0] == result.n_hits
        assert np.all(np.isfinite(stamps))
        # Every observation slot was filled (positive noise -> strictly positive means)
        assert np.all(stamps > 0)

        with open(result.metadata_path) as f:
            metadata = json.load(f)
        assert metadata["stored_width"] == stored_width
        assert metadata["downsample_factor_applied"] == config.data.downsample_factor
        assert metadata["stamp_width"] == config.inference.stamp_width
        assert len(metadata["stamp_frequencies_mhz"]) == result.n_hits
        assert len(metadata["stamp_starts"]) == result.n_hits

        # #412: per-file (size, mtime) recorded at extraction, aligned with h5_paths — the
        # resume guard's evidence that the h5 files haven't been re-staged since extraction
        assert len(metadata["h5_file_stats"]) == len(metadata["h5_paths"]) == 6
        for h5_path, recorded in zip(metadata["h5_paths"], metadata["h5_file_stats"], strict=True):
            stat = os.stat(h5_path)
            assert recorded["size"] == stat.st_size
            assert recorded["mtime"] == stat.st_mtime

        # Viz-suite provenance: per-ON-file all-window statistic histograms on the shared
        # bins, the pre-binned hit-frequency histograms (#301 — the raw per-hit list is no
        # longer stored), the post-dedup merged list, and the bandpass envelopes
        ed_hist = metadata["ed_stat_hist"]
        assert ed_hist["bin_edges"] == pytest.approx(list(ED_STAT_HIST_EDGES))
        assert len(ed_hist["counts_per_on_file"]) == 3  # one histogram per ON file
        assert all(sum(counts) > 0 for counts in ed_hist["counts_per_on_file"])
        assert metadata["n_raw_hits"] >= metadata["n_merged_hits"] > 0
        assert "raw_hit_frequencies_mhz" not in metadata
        hit_hist = metadata["hit_spectrum_hist"]
        assert sum(hit_hist["raw_counts"]) == metadata["n_raw_hits"]
        assert sum(hit_hist["merged_counts"]) == metadata["n_merged_hits"]
        assert hit_hist["freq_lo"] <= hit_hist["raw_freq_min"] <= hit_hist["raw_freq_max"]
        assert len(metadata["merged_hit_frequencies_mhz"]) == metadata["n_merged_hits"]
        # Envelopes: one entry per sampled channel, three decimated lines each, exact
        # per the commuting-mean argument (raw/H for pfb, raw - fit for spline)
        envelopes = metadata["bandpass_envelopes"]
        assert envelopes and all(
            set(entry) >= {"channel", "overlay_label", "raw", "flat", "overlay"}
            for entry in envelopes
        )

        # Preprocessing completion is recorded in the inference_cadences run manifest
        db = initialized_runtime
        assert db.flush(timeout=10) is True
        manifest = db.query_inference_cadences(tag=config.checkpoint.save_tag, npy_path=npy_path)
        assert [r["status"] for r in manifest] == ["preprocessed"]
        assert manifest[0]["n_stamps"] == result.n_hits
        assert manifest[0]["csv_path"] == "unused.csv"
        assert json.loads(manifest[0]["cadence_key"]) == ["T1", "S1", "L", "7", "2251"]
        assert manifest[0]["cadence_identity"] == DataPreprocessor.cadence_identity(h5_paths)
        assert manifest[0]["duration_s"] > 0

        # Fresh extraction is flagged prunable (#302)
        assert result.freshly_extracted is True

        # Resume path: a second call must skip reprocessing and report the same hit count,
        # without duplicating the manifest row. Because THIS preprocessor extracted the
        # .npy, its resume is still prunable (#305 disk-leak fix: a failed-then-retried
        # cadence of the same run must not escape pruning forever).
        resumed = preprocessor.process_pending_cadence(PendingCadence(group, npy_path))
        assert resumed is not None
        assert resumed.n_hits == result.n_hits
        assert resumed.npy_path == npy_path
        assert resumed.freshly_extracted is True

        # A DIFFERENT preprocessor (a genuinely handed cache — separate process/operator)
        # resuming the same .npy must NOT be prunable: its extracted-set is empty.
        handed = DataPreprocessor().process_pending_cadence(PendingCadence(group, npy_path))
        assert handed is not None
        assert handed.freshly_extracted is False
        assert db.flush(timeout=10) is True
        manifest = db.query_inference_cadences(tag=config.checkpoint.save_tag, npy_path=npy_path)
        assert len(manifest) == 1

    def test_skipped_cadence_records_identity(self, extraction, monkeypatch):
        preprocessor, group, npy_path = extraction

        def refuse(*args, **kwargs):
            raise preprocessing.CadenceSkipError("no_hits", "no hits")

        unit = PendingCadence(group, str(npy_path))
        with monkeypatch.context() as patch:
            patch.setattr(preprocessor, "_process_cadence", refuse)
            assert preprocessor.process_pending_cadence(unit) is None
        assert unit.skip_reason == "no_hits"
        assert preprocessor.db.flush(timeout=10)
        [row] = preprocessor.db.query_inference_cadences(npy_path=str(npy_path))
        assert row["status"] == "skipped_no_hits"
        assert row["cadence_identity"] == DataPreprocessor.cadence_identity(group.h5_paths)
        # A later call that succeeds on the same unit clears the earlier reason.
        assert preprocessor.process_pending_cadence(unit) is not None
        assert unit.skip_reason is None
        # So does a call that only finds the stamp file written by the call before it.
        unit.skip_reason = "no_hits"
        assert preprocessor.process_pending_cadence(unit) is not None
        assert unit.skip_reason is None

    def test_full_width_stamps_when_disabled(self, tmp_path, initialized_runtime):
        from aetherscan.preprocessing import CadenceGroup  # noqa: PLC0415

        config = self._configure()
        config.inference.store_downsampled_stamps = False
        h5_paths = self._make_cadence(tmp_path)
        group = CadenceGroup(
            key=("T2", "S1", "L", "8", "2251"),
            h5_paths=h5_paths,
            csv_path="unused.csv",
            expected_obs=6,
            is_valid=True,
        )
        npy_path = str(tmp_path / "out" / "cadence_full.npy")
        os.makedirs(os.path.dirname(npy_path), exist_ok=True)

        result = DataPreprocessor().process_pending_cadence(PendingCadence(group, npy_path))

        assert result is not None
        stamps = np.load(npy_path)
        assert stamps.shape[1:] == (6, 16, config.inference.stamp_width)
        with open(result.metadata_path) as f:
            metadata = json.load(f)
        assert metadata["stored_width"] == config.inference.stamp_width
        assert metadata["downsample_factor_applied"] == 1

    def test_stats_mismatch_actually_reextracts(self, tmp_path, initialized_runtime, caplog):
        """The re-extract half of #412's warn+re-extract: a cached .npy whose sidecar
        (size, mtime) no longer matches the h5 on disk must fall through the resume guard
        into a real re-extraction (fresh .npy + fresh sidecar), not be skipped."""
        from aetherscan.preprocessing import CadenceGroup  # noqa: PLC0415

        self._configure("spline")
        h5_paths = self._make_cadence(tmp_path)
        group = CadenceGroup(
            key=("T4", "S1", "L", "10", "2251"),
            h5_paths=h5_paths,
            csv_path="unused.csv",
            expected_obs=6,
            is_valid=True,
        )
        npy_path = str(tmp_path / "out" / "cadence_restage.npy")
        os.makedirs(os.path.dirname(npy_path), exist_ok=True)

        first = DataPreprocessor().process_pending_cadence(PendingCadence(group, npy_path))
        assert first is not None and first.freshly_extracted is True
        with open(first.metadata_path) as f:
            first_stats = json.load(f)["h5_file_stats"]

        # Simulate a re-stage at the same path: bump one h5's mtime
        stat = os.stat(h5_paths[2])
        os.utime(h5_paths[2], (stat.st_atime, stat.st_mtime + 60.0))

        # A DIFFERENT preprocessor (fresh process/operator) must re-extract, not resume
        with caplog.at_level("WARNING", logger="aetherscan.preprocessing"):
            second = DataPreprocessor().process_pending_cadence(PendingCadence(group, npy_path))
        assert any("changed on disk" in r.message for r in caplog.records)
        assert second is not None and second.freshly_extracted is True
        assert second.n_hits == first.n_hits  # same bytes -> same stamps
        with open(second.metadata_path) as f:
            second_stats = json.load(f)["h5_file_stats"]
        # The rewritten sidecar records the NEW mtime, so a third run resumes cleanly
        assert second_stats != first_stats
        third = DataPreprocessor().process_pending_cadence(PendingCadence(group, npy_path))
        assert third is not None and third.freshly_extracted is False

    @pytest.mark.parametrize("missing_attr", ["foff", "fch1"])
    def test_missing_header_attr_raises_valueerror(
        self, tmp_path, initialized_runtime, missing_attr
    ):
        """A cadence whose primary ON-source .h5 lacks a required header attr (fch1/foff)
        fails loudly because both values are required to derive stamp frequencies."""
        import h5py  # noqa: PLC0415

        from aetherscan.preprocessing import CadenceGroup  # noqa: PLC0415

        self._configure()
        h5_paths = self._make_cadence(tmp_path)
        # Tamper the primary ON-source file (position 0 in ABACAD), whose header is read.
        with h5py.File(h5_paths[0], "r+") as hf:
            del hf["data"].attrs[missing_attr]
        group = CadenceGroup(
            key=("T3", "S1", "L", "9", "2251"),
            h5_paths=h5_paths,
            csv_path="unused.csv",
            expected_obs=6,
            is_valid=True,
        )
        npy_path = str(tmp_path / "out" / f"cad_no_{missing_attr}.npy")
        os.makedirs(os.path.dirname(npy_path), exist_ok=True)

        with pytest.raises(ValueError, match=missing_attr):
            DataPreprocessor()._process_cadence(group, npy_path)

    @staticmethod
    def _rewrite_rank(h5_path, shape):
        """Replace one observation file's 'data' with an array of the given (wrong) shape,
        keeping the original header attrs so only the rank is invalid."""
        import h5py  # noqa: PLC0415

        with h5py.File(h5_path, "r+") as hf:
            attrs = dict(hf["data"].attrs)
            del hf["data"]
            dset = hf.create_dataset("data", data=np.ones(shape, dtype=np.float32))
            for k, v in attrs.items():
                dset.attrs[k] = v

    @pytest.mark.parametrize("bad_shape", [(16, 2048), (16, 1, 2048, 1)])
    def test_wrong_rank_data_raises_valueerror(self, tmp_path, initialized_runtime, bad_shape):
        """A primary ON-source .h5 whose 'data' dataset is not rank-3 is rejected up front with a
        clear ValueError (file path + expected-vs-actual rank), instead of a cryptic IndexError
        deep inside an energy-detection worker."""
        from aetherscan.preprocessing import CadenceGroup  # noqa: PLC0415

        self._configure()
        h5_paths = self._make_cadence(tmp_path)
        self._rewrite_rank(h5_paths[0], bad_shape)
        group = CadenceGroup(
            key=("T4", "S1", "L", "10", "2251"),
            h5_paths=h5_paths,
            csv_path="unused.csv",
            expected_obs=6,
            is_valid=True,
        )
        npy_path = str(tmp_path / "out" / "cad_bad_rank.npy")
        os.makedirs(os.path.dirname(npy_path), exist_ok=True)

        with pytest.raises(ValueError, match=r"expected rank 3"):
            DataPreprocessor()._process_cadence(group, npy_path)

    def test_wrong_rank_in_non_primary_file_rejected_up_front(self, tmp_path, initialized_runtime):
        """The rank check covers all 6 observation files, not just the primary: a wrong-rank
        OFF file (index 3) is rejected with the same up-front ValueError naming the file."""
        from aetherscan.preprocessing import CadenceGroup  # noqa: PLC0415

        self._configure()
        h5_paths = self._make_cadence(tmp_path)
        self._rewrite_rank(h5_paths[3], (16, 2048))
        group = CadenceGroup(
            key=("T7", "S1", "L", "13", "2251"),
            h5_paths=h5_paths,
            csv_path="unused.csv",
            expected_obs=6,
            is_valid=True,
        )
        npy_path = str(tmp_path / "out" / "cad_bad_rank_off.npy")
        os.makedirs(os.path.dirname(npy_path), exist_ok=True)

        with pytest.raises(ValueError, match=r"expected rank 3") as exc_info:
            DataPreprocessor()._process_cadence(group, npy_path)
        assert h5_paths[3] in str(exc_info.value)

    @pytest.mark.parametrize("short_obs_idx", [1, 2])
    def test_short_time_bins_in_any_file_skips_whole_cadence(
        self, tmp_path, initialized_runtime, caplog, short_obs_idx
    ):
        """One observation file with fewer than time_bins rows — an OFF file (index 1) or a
        non-primary ON file (index 2) — skips the whole cadence up front with a warning
        naming the file, instead of failing mid-extraction with a broadcast ValueError (and,
        for a short ON file, silently degrading the k2 statistic first). The cadence is
        dropped whole because the (n, 6, time_bins, width) stamp tensor and the downstream
        num_observations=6 contract have no representation for a 5-observation cadence."""
        import h5py  # noqa: PLC0415

        from aetherscan.preprocessing import CadenceGroup  # noqa: PLC0415

        config = self._configure()
        h5_paths = self._make_cadence(tmp_path)
        short_path = h5_paths[short_obs_idx]
        with h5py.File(short_path, "r+") as hf:
            attrs = dict(hf["data"].attrs)
            short_data = hf["data"][: config.data.time_bins - 4]
            del hf["data"]
            dset = hf.create_dataset("data", data=short_data)
            for k, v in attrs.items():
                dset.attrs[k] = v
        group = CadenceGroup(
            key=("T6", "S1", "L", "12", "2251"),
            h5_paths=h5_paths,
            csv_path="unused.csv",
            expected_obs=6,
            is_valid=True,
        )
        npy_path = str(tmp_path / "out" / "cad_short.npy")
        os.makedirs(os.path.dirname(npy_path), exist_ok=True)

        with caplog.at_level(logging.WARNING, logger="aetherscan.preprocessing"):
            result = DataPreprocessor().process_pending_cadence(PendingCadence(group, npy_path))

        assert result is None
        assert not os.path.exists(npy_path)
        # The skip happens before extraction, so no partial .tmp.npy is ever created
        assert not os.path.exists(os.path.splitext(npy_path)[0] + ".tmp.npy")
        warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        assert any(short_path in m and "time bins" in m for m in warnings)

    @pytest.mark.parametrize("channel_deficit", [64, 1])
    def test_narrow_frequency_width_in_any_file_skips_whole_cadence(
        self, tmp_path, initialized_runtime, caplog, channel_deficit
    ):
        """An observation file with FEWER channels than the [0:n_chans] read window would
        truncate into a short stamp — a broadcast ValueError deep in a pool worker — so the
        up-front geometry check turns it into a clean skip-and-warn naming the file."""
        import h5py  # noqa: PLC0415

        from aetherscan.preprocessing import CadenceGroup  # noqa: PLC0415

        self._configure()
        h5_paths = self._make_cadence(tmp_path)
        off_path = h5_paths[1]
        with h5py.File(off_path, "r+") as hf:
            attrs = dict(hf["data"].attrs)
            t, p, w = hf["data"].shape
            del hf["data"]
            dset = hf.create_dataset(
                "data", data=np.ones((t, p, w - channel_deficit), dtype=np.float32)
            )
            for k, v in attrs.items():
                dset.attrs[k] = v
        group = CadenceGroup(
            key=("T8", "S1", "L", "14", "2251"),
            h5_paths=h5_paths,
            csv_path="unused.csv",
            expected_obs=6,
            is_valid=True,
        )
        npy_path = str(tmp_path / "out" / "cad_narrow_width.npy")
        os.makedirs(os.path.dirname(npy_path), exist_ok=True)

        with caplog.at_level(logging.WARNING, logger="aetherscan.preprocessing"):
            result = DataPreprocessor().process_pending_cadence(PendingCadence(group, npy_path))

        assert result is None
        assert not os.path.exists(npy_path)
        assert not os.path.exists(os.path.splitext(npy_path)[0] + ".tmp.npy")
        warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        assert any(off_path in m and "read window" in m for m in warnings)

    def test_wider_off_file_is_not_rejected(self, tmp_path, initialized_runtime, caplog):
        """A file WIDER than the n_chans read window reads cleanly ([0:n_chans]) and processed
        on master, so the width guard deliberately leaves it alone — the check is `< n_chans`,
        not strict equality. Only genuinely narrow files (the crash case) are skipped."""
        import h5py  # noqa: PLC0415

        from aetherscan.preprocessing import CadenceGroup  # noqa: PLC0415

        self._configure()
        h5_paths = self._make_cadence(tmp_path)
        off_path = h5_paths[1]
        with h5py.File(off_path, "r+") as hf:
            attrs = dict(hf["data"].attrs)  # nchans stays 2048 -> read window unchanged
            data = hf["data"][:]
            del hf["data"]
            pad = np.random.default_rng(7).normal(
                1000.0, 10.0, size=(data.shape[0], data.shape[1], 64)
            )
            wider = np.concatenate([data, pad.astype(np.float32)], axis=-1)
            dset = hf.create_dataset("data", data=wider)
            for k, v in attrs.items():
                dset.attrs[k] = v
        group = CadenceGroup(
            key=("T9", "S1", "L", "15", "2251"),
            h5_paths=h5_paths,
            csv_path="unused.csv",
            expected_obs=6,
            is_valid=True,
        )
        npy_path = str(tmp_path / "out" / "cad_wider.npy")
        os.makedirs(os.path.dirname(npy_path), exist_ok=True)

        with caplog.at_level(logging.WARNING, logger="aetherscan.preprocessing"):
            DataPreprocessor().process_pending_cadence(PendingCadence(group, npy_path))

        warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        assert not any("read window" in m for m in warnings)  # width guard did NOT fire
        assert os.path.exists(npy_path)  # processed through to writing stamps, like master

    def test_wrong_rank_data_is_skipped_not_fatal(self, tmp_path, initialized_runtime):
        """process_pending_cadence swallows the rank ValueError into a logged skip (returns
        None, no .npy written), so one malformed cadence can't abort a large-catalog run."""
        from aetherscan.preprocessing import CadenceGroup  # noqa: PLC0415

        self._configure()
        h5_paths = self._make_cadence(tmp_path)
        self._rewrite_rank(h5_paths[0], (16, 2048))
        group = CadenceGroup(
            key=("T5", "S1", "L", "11", "2251"),
            h5_paths=h5_paths,
            csv_path="unused.csv",
            expected_obs=6,
            is_valid=True,
        )
        npy_path = str(tmp_path / "out" / "cad_bad_rank_skip.npy")
        os.makedirs(os.path.dirname(npy_path), exist_ok=True)

        result = DataPreprocessor().process_pending_cadence(PendingCadence(group, npy_path))
        assert result is None
        assert not os.path.exists(npy_path)

    def test_bandpass_debug_plot_saved(self, tmp_path, initialized_runtime):
        from aetherscan.preprocessing import CadenceGroup  # noqa: PLC0415

        config = self._configure("pfb")
        config.inference.bandpass_debug_plot = True
        h5_paths = self._make_cadence(tmp_path, pfb_shaped=True)
        group = CadenceGroup(
            key=("T3", "S1", "L", "9", "2251"),
            h5_paths=h5_paths,
            csv_path="unused.csv",
            expected_obs=6,
            is_valid=True,
        )
        npy_path = str(tmp_path / "out" / "cadence_dbg.npy")
        os.makedirs(os.path.dirname(npy_path), exist_ok=True)

        result = DataPreprocessor().process_pending_cadence(PendingCadence(group, npy_path))

        assert result is not None
        # The debug overlay is display-tagged ({command}_{machine}_{datetime}), matching the
        # inference-viz plot dir; save_tag ("inf_20260101_120000") is a real run tag, so the
        # machine token is inserted. Named after the plotted primary ON file (#412 — the
        # stamp .npy basename is an opaque content hash, so it no longer names the PNG).
        display_tag_value = display_tag(config.checkpoint.save_tag, get_machine_name())
        primary_stem = os.path.splitext(os.path.basename(group.h5_paths[0]))[0]
        plot_path = os.path.join(
            config.output_path,
            "plots",
            "inference",
            display_tag_value,
            f"bandpass_overlay_{primary_stem}_{display_tag_value}.png",
        )
        assert os.path.exists(plot_path)
        assert os.path.getsize(plot_path) > 0


class TestBandpassFlattenerSelection:
    """_get_bandpass_flattener must route on config.inference.bandpass_method (pfb default),
    materialize the parent-computed response as a sidecar .npy carried by path in the PFB
    partial (workers must never generate the response themselves — at GBT scale that is an
    ~n_chans-point FFT per worker, concurrently), fall back to spline when the fold is
    impossible, and reject unknown methods."""

    def test_default_is_pfb(self, initialized_runtime):
        config = get_config()
        assert config.inference.bandpass_method == "pfb"
        flattener = DataPreprocessor()._get_bandpass_flattener(4, 512)
        assert flattener.func is _pfb_flatten_bandpass
        response_path = flattener.keywords["response_path"]
        # The sidecar file lives in the unified cache root under data_path (#412) and holds
        # exactly the response
        # the parent computed for (width, coarse count, taps)
        assert response_path.startswith(os.path.join(config.data_path, "cache", "pfb"))
        expected = gen_coarse_channel_response(512, 4, config.inference.pfb_taps_per_channel)
        np.testing.assert_array_equal(np.load(response_path), expected)

    @pytest.mark.parametrize("stage", ["write", "replace"])
    def test_pfb_response_cleans_tmp_on_failure(self, initialized_runtime, monkeypatch, stage):
        preprocessor = DataPreprocessor()

        def fail_write(file, response):
            file.write(b"partial")
            raise OSError("PFB response write failed")

        def fail_replace(source, target):
            assert os.path.getsize(source) > 0
            raise OSError("PFB response replace failed")

        if stage == "write":
            monkeypatch.setattr(np, "save", fail_write)
        else:
            monkeypatch.setattr(os, "replace", fail_replace)

        with pytest.raises(OSError, match=f"PFB response {stage} failed"):
            preprocessor._ensure_pfb_response_file(512, 4, 12)

        assert not list((Path(get_config().data_path) / "cache" / "pfb").iterdir())

    def test_response_file_keyed_by_resolved_width(self, initialized_runtime):
        preprocessor = DataPreprocessor()
        first = preprocessor._get_bandpass_flattener(4, 512)
        mtime = os.path.getmtime(first.keywords["response_path"])
        second = preprocessor._get_bandpass_flattener(4, 512)
        assert second.keywords["response_path"] == first.keywords["response_path"]
        assert os.path.getmtime(second.keywords["response_path"]) == mtime  # not rewritten
        other = preprocessor._get_bandpass_flattener(4, 768)
        assert other.keywords["response_path"] != first.keywords["response_path"]
        assert np.load(other.keywords["response_path"]).shape == (768,)

    def test_corrupt_response_file_is_rewritten(self, initialized_runtime):
        config = get_config()
        preprocessor = DataPreprocessor()
        response_path = preprocessor._get_bandpass_flattener(4, 512).keywords["response_path"]
        with open(response_path, "wb") as f:
            f.write(b"garbage")
        response_path_2 = preprocessor._get_bandpass_flattener(4, 512).keywords["response_path"]
        assert response_path_2 == response_path
        expected = gen_coarse_channel_response(512, 4, config.inference.pfb_taps_per_channel)
        np.testing.assert_array_equal(np.load(response_path), expected)

    def test_spline_selected_via_config(self, initialized_runtime):
        config = get_config()
        config.inference.bandpass_method = "spline"
        flattener = DataPreprocessor()._get_bandpass_flattener(4, 512)
        assert flattener.func is _spline_flatten_bandpass
        assert flattener.keywords == {"spl_order": config.inference.spline_order}

    def test_pfb_single_coarse_channel_falls_back_to_spline(self, initialized_runtime):
        config = get_config()
        config.inference.bandpass_method = "pfb"
        flattener = DataPreprocessor()._get_bandpass_flattener(1, 512)
        assert flattener.func is _spline_flatten_bandpass

    def test_unknown_method_raises(self, initialized_runtime):
        config = get_config()
        config.inference.bandpass_method = "median"
        with pytest.raises(ValueError, match="bandpass_method"):
            DataPreprocessor()._get_bandpass_flattener(4, 512)

    def test_pfb_flattener_is_picklable(self, initialized_runtime):
        # The flattener ships to pool workers inside task tuples
        import pickle  # noqa: PLC0415

        flattener = DataPreprocessor()._get_bandpass_flattener(4, 512)
        restored = pickle.loads(pickle.dumps(flattener))
        channel = np.full((4, 512), 2.0)
        np.testing.assert_array_equal(restored(channel), flattener(channel))

    def test_pfb_flatten_divides_out_response(self, initialized_runtime):
        config = get_config()
        config.inference.pfb_taps_per_channel = 12
        flattener = DataPreprocessor()._get_bandpass_flattener(4, 512)
        response = gen_coarse_channel_response(512, 4, 12)
        shaped = np.ones((16, 1)) * response
        np.testing.assert_allclose(flattener(shaped), 1.0, rtol=1e-12)


class TestPfbResidualFlatnessWarning:
    """_warn_on_pfb_response_mismatch flattens sampled channels with the active response H and
    warns once per file when the median flattened edge/mid power ratio deviates from 1.0 by
    more than _PFB_RESIDUAL_FLATNESS_TOL."""

    def _make_obs(self, tmp_path, taps: int | None, n_chans=1024, width=512):
        # taps=None -> flat noise (no PFB shaping); taps=k -> noise x H(k taps)
        import h5py  # noqa: PLC0415

        rng = np.random.default_rng(51)
        data = rng.normal(1000.0, 5.0, size=(16, 1, n_chans)).astype(np.float32)
        if taps is not None:
            response = gen_coarse_channel_response(width, n_chans // width, taps)
            data *= np.tile(response, n_chans // width).astype(np.float32)
        path = tmp_path / f"obs_taps_{taps}.h5"
        with h5py.File(path, "w") as hf:
            hf.create_dataset("data", data=data)
        return str(path)

    def _configure(self):
        config = get_config()
        config.data.time_bins = 16
        config.inference.pfb_taps_per_channel = 12
        return config

    @staticmethod
    def _flatness_warnings(caplog):
        return [r for r in caplog.records if "flattened edge/mid power ratio" in r.message]

    def test_true_taps_recording_does_not_warn(self, tmp_path, initialized_runtime, caplog):
        # noise x H(true taps): dividing by the active H flattens it, ratio ~1.0
        self._configure()
        h5_path = self._make_obs(tmp_path, taps=12)
        with caplog.at_level("WARNING", logger="aetherscan.preprocessing"):
            DataPreprocessor()._warn_on_pfb_response_mismatch(h5_path, 2, 512)
        assert self._flatness_warnings(caplog) == []

    def test_wrong_taps_recording_warns(self, tmp_path, initialized_runtime, caplog):
        # noise x H(4 taps) flattened by H(12 taps): the residual keeps a strong scallop
        self._configure()
        h5_path = self._make_obs(tmp_path, taps=4)
        with caplog.at_level("WARNING", logger="aetherscan.preprocessing"):
            DataPreprocessor()._warn_on_pfb_response_mismatch(h5_path, 2, 512)
        assert len(self._flatness_warnings(caplog)) == 1  # once per file, not per channel

    def test_flat_recording_warns(self, tmp_path, initialized_runtime, caplog):
        # Unshaped noise: dividing by H imprints the inverse scallop, ratio far from 1.0
        self._configure()
        h5_path = self._make_obs(tmp_path, taps=None)
        with caplog.at_level("WARNING", logger="aetherscan.preprocessing"):
            DataPreprocessor()._warn_on_pfb_response_mismatch(h5_path, 2, 512)
        assert len(self._flatness_warnings(caplog)) == 1

    def test_band_slice_reader_matches_full_read(self, tmp_path, initialized_runtime):
        # The banded float32 reader must agree with the despiked full-channel float64
        # reference (read, despike, time-integrate, divide by H, edge/mid ratio)
        self._configure()
        h5_path = self._make_obs(tmp_path, taps=12)
        response = gen_coarse_channel_response(512, 2, 12)
        preprocessor = DataPreprocessor()
        for ch in (0, 1):
            channel = preprocessor._read_despiked_channel(h5_path, ch, 512)
            reference = edge_mid_power_ratio(equalize_passband(channel, response).mean(axis=0))
            banded = preprocessor._flattened_edge_mid_ratio(h5_path, ch, response)
            assert banded == pytest.approx(reference, rel=1e-4)

    def test_flatness_statistic_separates_true_from_wrong_taps(self):
        # The underlying statistic the check relies on (sanity of the ~0.10 tolerance)
        h_true = gen_coarse_channel_response(512, 2, 12)
        h_wrong = gen_coarse_channel_response(512, 2, 4)
        assert abs(edge_mid_power_ratio(h_true / h_true) - 1.0) < 0.10
        assert abs(edge_mid_power_ratio(h_wrong / h_true) - 1.0) > 0.10


class TestDecimateForPlot:
    """_decimate_for_plot reduces long spectrum lines to a per-bin min/max envelope so the
    bandpass debug/viz figures don't render ~1M-point matplotlib lines at GBT scale."""

    def test_short_input_passes_through(self):
        y = np.arange(100, dtype=np.float64)
        x, out = _decimate_for_plot(y, max_points=64)
        np.testing.assert_array_equal(x, np.arange(100))
        np.testing.assert_array_equal(out, y)

    def test_long_input_respects_point_budget(self):
        rng = np.random.default_rng(11)
        y = rng.normal(size=100_000)
        x, out = _decimate_for_plot(y, max_points=1024)
        assert out.shape[0] <= 2 * 1024
        assert x.shape == out.shape

    def test_envelope_preserves_narrowband_spike(self):
        # The property a plain stride lacks: a single-bin spike (RFI/hit) must survive.
        y = np.zeros(100_000)
        y[54_321] = 7.0
        x, out = _decimate_for_plot(y, max_points=1024)
        assert out.max() == 7.0
        assert 54_321 in x

    def test_indices_are_sorted_and_in_range(self):
        rng = np.random.default_rng(12)
        y = rng.normal(size=99_991)  # prime length: exercises the padded tail bin
        x, out = _decimate_for_plot(y, max_points=1024)
        assert np.all(np.diff(x) >= 0)
        assert x.min() >= 0 and x.max() <= y.shape[0] - 1

    def test_constant_bins_are_deduped(self):
        # A constant line makes every bin's argmin == argmax; the indices must be deduped to
        # strictly increasing (one point per bin), not emit each index twice.
        y = np.full(100_000, 3.14)
        x, out = _decimate_for_plot(y, max_points=1024)
        assert np.all(np.diff(x) > 0)  # strictly increasing → no duplicate points
        assert x.shape[0] <= 1024
        np.testing.assert_array_equal(out, y[x])


class TestPlanCadencesOutputDir:
    """plan_cadences resolves the .npy output dir to the content-addressed stamp cache
    {data_path}/cache/stamps/ed_<fingerprint12>/ (#298 I3 + #412 — catalog-name-free, shared
    across CSVs and runs with the same ED config), with an explicit --preprocess-output-dir
    pinning one directory instead."""

    def test_default_is_content_addressed_not_catalog_or_tag_scoped(
        self, initialized_runtime, make_inference_csv
    ):
        config = get_config()
        make_inference_csv("subset.csv")
        config.data.inference_files = ["subset.csv"]
        config.checkpoint.save_tag = "test_v1"

        units = DataPreprocessor().plan_cadences()

        assert len(units) == 1
        fingerprint = preprocessing_config_fingerprint(config.to_dict())
        expected_dir = os.path.join(config.data_path, "cache", "stamps", f"ed_{fingerprint[:12]}")
        assert os.path.dirname(units[0].npy_path) == expected_dir
        assert os.path.isdir(expected_dir)
        # Neither the save tag nor the catalog's name may leak into the cache key
        assert "test_v1" not in units[0].npy_path
        assert "subset" not in os.path.relpath(units[0].npy_path, config.data_path)
        assert os.path.basename(units[0].npy_path) == (
            DataPreprocessor._cadence_npy_filename(units[0].group.h5_paths)
        )

    def test_renamed_catalog_resolves_to_same_entries(
        self, initialized_runtime, make_inference_csv
    ):
        # The point of #412: the same files under a renamed/copied catalog must hit the
        # same cache entries instead of re-preprocessing from scratch.
        config = get_config()
        make_inference_csv("subset.csv")
        make_inference_csv("renamed_copy.csv")

        config.data.inference_files = ["subset.csv"]
        first = DataPreprocessor().plan_cadences()
        config.data.inference_files = ["renamed_copy.csv"]
        second = DataPreprocessor().plan_cadences()

        assert [u.npy_path for u in first] == [u.npy_path for u in second]

    def test_scoring_change_reuses_directory(self, initialized_runtime, make_inference_csv):
        # The point of #298 I3: a new threshold / model must land in the SAME stamp dir
        config = get_config()
        make_inference_csv("subset.csv")
        config.data.inference_files = ["subset.csv"]

        config.checkpoint.save_tag = "test_v1"
        first = DataPreprocessor().plan_cadences()
        config.checkpoint.save_tag = "test_v2"
        config.inference.classification_threshold = 0.5
        config.inference.encoder_path = "/some/other/encoder.keras"
        second = DataPreprocessor().plan_cadences()

        assert os.path.dirname(first[0].npy_path) == os.path.dirname(second[0].npy_path)

    def test_ed_change_gets_clean_directory(self, initialized_runtime, make_inference_csv):
        config = get_config()
        make_inference_csv("subset.csv")
        config.data.inference_files = ["subset.csv"]

        first = DataPreprocessor().plan_cadences()
        # Plant a stale stamp at exactly the path resume keys on
        with open(first[0].npy_path, "wb") as f:
            f.write(b"stale")
        config.inference.stat_threshold = 4096.0  # an ED-affecting change
        second = DataPreprocessor().plan_cadences()

        assert os.path.dirname(first[0].npy_path) != os.path.dirname(second[0].npy_path)
        # The new config's unit must not see the old stamp — process_pending_cadence would
        # otherwise resume-skip the cadence off stamps produced under a different ED config.
        assert not os.path.exists(second[0].npy_path)

    def test_duplicate_cadences_plan_once(self, initialized_runtime, make_inference_csv):
        # Pre-#412 the stem-keyed layout had to reject duplicate CSV basenames (they would
        # have collided into one directory and cross-resumed). Content addressing removes
        # the collision by construction, and identical cadences (same ordered h5 files)
        # across a run's CSVs dedupe to one planned unit — scoring the same cadence twice
        # under one tag is pure waste, and two units sharing an npy_path would let pruning
        # race the duplicate's prefetch.
        config = get_config()
        make_inference_csv("run_a/subset.csv")
        default_h5 = [f"/data/obs_{i}.h5" for i in range(6)]
        make_inference_csv(
            "run_b/subset.csv",
            groups=[
                # Same ordered h5 list under a DIFFERENT group key (a fixed Target typo):
                # same cadence content -> deduped, first occurrence's key survives
                (
                    {
                        "Target": "HIP_RENAMED",
                        "Session": "AGBT21B_999_31",
                        "Band": "L",
                        "Cadence ID": "0",
                        "Frequency": "1400",
                    },
                    default_h5,
                ),
                # A genuinely distinct cadence must survive the dedupe
                (
                    {
                        "Target": "HIP99999",
                        "Session": "AGBT21B_999_32",
                        "Band": "L",
                        "Cadence ID": "1",
                        "Frequency": "1400",
                    },
                    [f"/data/other_{i}.h5" for i in range(6)],
                ),
            ],
        )
        config.data.inference_files = ["run_a/subset.csv", "run_b/subset.csv"]

        units = DataPreprocessor().plan_cadences()

        assert len(units) == 2
        # First occurrence wins: run_a's key survives, the renamed duplicate's doesn't
        assert units[0].group.key[0] == "HIP110750"
        assert units[1].group.key[0] == "HIP99999"
        # unit.index stays contiguous across the skip (stage-timer span names ride on it)
        assert [u.index for u in units] == [1, 2]

    @pytest.mark.parametrize(
        ("bands", "skip", "refused"),
        [
            (("L", "S"), True, True),
            (("S", "L"), True, True),
            (("L", " l "), True, False),
            (("L", "S"), False, False),
        ],
    )
    @pytest.mark.parametrize("proposal", ["energy_detection", "tile_grid"])
    def test_duplicate_receiver_bands(
        self, initialized_runtime, make_inference_csv, bands, skip, refused, proposal
    ):
        config = get_config()
        config.inference.proposal = proposal
        config.inference.skip_receiver_regions = skip
        config.checkpoint.save_tag = "test_v1"
        config.data.inference_files = ["first.csv", "second.csv"]
        paths = [f"/data/obs_{i}.h5" for i in range(6)]
        for filename, band in zip(config.data.inference_files, bands, strict=True):
            fields = ["A", "session", band, "1", "1400"]
            key = dict(zip(config.inference.cadence_group_by_cols, fields, strict=True))
            make_inference_csv(filename, groups=[(key, paths)])

        preprocessor = DataPreprocessor()
        if refused:
            with pytest.raises(ValueError, match="conflicting receiver bands") as error:
                preprocessor.plan_cadences()
            message = str(error.value)
            assert repr(("A", "session", bands[1], "1", "1400")) in message
            record = (
                receiver_bands.region_record(bands[1]) if proposal == "energy_detection" else None
            )
            assert preprocessor._cadence_npy_filename(paths, record) in message
            for band, filename in zip(bands, config.data.inference_files, strict=True):
                assert f"{band!r} in {config.get_inference_file_path(filename)}" in message
        else:
            [unit] = preprocessor.plan_cadences()
            assert unit.group.key[2] == bands[0]
            assert unit.group.csv_path == config.get_inference_file_path("first.csv")

    @pytest.mark.parametrize(
        ("proposal", "skip"),
        [("energy_detection", True), ("energy_detection", False), ("tile_grid", True)],
    )
    def test_receiver_stamp_cache_key(
        self, initialized_runtime, make_inference_csv, monkeypatch, proposal, skip
    ):
        config = get_config()
        config.checkpoint.save_tag = "test_v1"
        config.inference.proposal = proposal
        config.inference.skip_receiver_regions = skip
        paths = [f"/data/obs_{i}.h5" for i in range(6)]
        identity = hashlib.sha256(json.dumps(paths).encode()).hexdigest()

        def plan(band):
            config.data.inference_files = ["receiver.csv"]
            fields = ["A", "session", band, "1", "1400"]
            key = dict(zip(config.inference.cadence_group_by_cols, fields, strict=True))
            make_inference_csv("receiver.csv", groups=[(key, paths)])
            [unit] = DataPreprocessor().plan_cadences()
            return Path(unit.npy_path)

        def expected(band):
            record = receiver_bands.region_record(band)
            key = json.dumps([identity, record], sort_keys=True)
            return f"{hashlib.sha256(key.encode()).hexdigest()[:12]}.npy"

        first = plan("L")
        assert plan(" l ") == first
        other = plan("S")
        if skip and proposal == "energy_detection":
            assert first.name == expected("L")
            assert other.name == expected("S")
        monkeypatch.setitem(
            receiver_bands.RECEIVER_BANDS,
            "L",
            {**receiver_bands.RECEIVER_BANDS["L"], "notches_mhz": ((1200.0, 1339.0),)},
        )
        revised = plan("L")
        assert DataPreprocessor.cadence_identity(paths) == identity
        assert first.parent == other.parent
        if not skip:
            # Off: neither the label nor the table plays a part.
            assert first == other == revised
            assert first.name == f"{identity[:12]}.npy"
            return
        # On: the table is part of both fingerprints, so a revised table is a changed run
        # and its stamps (or tiles) go to another directory.
        assert revised.parent != first.parent
        if proposal == "energy_detection":
            assert revised.name == expected("L")
            assert len({first.name, other.name, revised.name}) == 3
        else:
            assert first.name == other.name == revised.name == f"{identity[:12]}.npy"

    def test_same_csv_duplicate_cadences_plan_once(self, initialized_runtime, make_inference_csv):
        # The common real-catalog shape (#417 review note 2): ONE catalog listing the same
        # six files at two hit frequencies makes two groups with identical ordered h5
        # lists — the default cadence_group_by_cols include Frequency, which energy
        # detection never reads (hits are re-derived over the whole band), so the rows'
        # stamps and scores are identical by construction: one planned unit.
        config = get_config()
        h5_paths = [f"/data/obs_{i}.h5" for i in range(6)]
        base_key = {
            "Target": "HIP110750",
            "Session": "AGBT21B_999_31",
            "Band": "L",
            "Cadence ID": "0",
        }
        make_inference_csv(
            "subset.csv",
            groups=[
                ({**base_key, "Frequency": "1400"}, h5_paths),
                ({**base_key, "Frequency": "1670"}, h5_paths),
            ],
        )
        config.data.inference_files = ["subset.csv"]

        units = DataPreprocessor().plan_cadences()

        assert len(units) == 1
        assert units[0].group.key[-1] == "1400"  # first occurrence wins

    def test_true_digest_collision_raises(
        self, initialized_runtime, make_inference_csv, monkeypatch
    ):
        # Two DIFFERENT cadences forced onto one 12-hex name (un-constructable for real
        # sha256, so simulated): the planner must refuse rather than silently drop one —
        # missing science data is far worse than a cache miss.
        config = get_config()
        make_inference_csv("a.csv")
        make_inference_csv(
            "b.csv",
            groups=[
                (
                    {
                        "Target": "HIP99999",
                        "Session": "AGBT21B_999_32",
                        "Band": "L",
                        "Cadence ID": "1",
                        "Frequency": "1400",
                    },
                    [f"/data/other_{i}.h5" for i in range(6)],
                )
            ],
        )
        config.data.inference_files = ["a.csv", "b.csv"]
        monkeypatch.setattr(
            DataPreprocessor, "_cadence_npy_filename", staticmethod(lambda *_: "cafe.npy")
        )

        with pytest.raises(ValueError, match="collision"):
            DataPreprocessor().plan_cadences()

    def test_explicit_override_shared_across_csvs(
        self, initialized_runtime, make_inference_csv, tmp_path
    ):
        config = get_config()
        make_inference_csv("a.csv")
        # Distinct h5 files so the two CSVs stay two distinct cadences (identical
        # cadences would dedupe to one planned unit, #412)
        make_inference_csv(
            "b.csv",
            groups=[
                (
                    {
                        "Target": "HIP99999",
                        "Session": "AGBT21B_999_32",
                        "Band": "L",
                        "Cadence ID": "1",
                        "Frequency": "1400",
                    },
                    [f"/data/other_{i}.h5" for i in range(6)],
                )
            ],
        )
        config.data.inference_files = ["a.csv", "b.csv"]
        override = str(tmp_path / "shared_preproc")
        config.inference.preprocess_output_dir = override

        units = DataPreprocessor().plan_cadences()

        assert len(units) == 2
        assert {os.path.dirname(u.npy_path) for u in units} == {override}


class TestResumeProvenanceGuard:
    """#298 I3 + #412: an existing stamp .npy is only reused when its metadata sidecar's
    h5_paths and recorded ED fingerprint match AND its recorded per-file (size, mtime) still
    match the h5 files on disk. Missing or unreadable sidecars trigger re-extraction.
    Readable legacy sidecars can omit fields."""

    def _group_and_paths(self, tmp_path, h5_paths=None):
        from aetherscan.preprocessing import CadenceGroup  # noqa: PLC0415

        group = CadenceGroup(
            key=("T", "S", "L", "1", "1400"),
            h5_paths=h5_paths or [f"/data/obs_{i}.h5" for i in range(6)],
            csv_path="catalog.csv",
            expected_obs=6,
            is_valid=True,
        )
        npy_path = str(tmp_path / "cadence.npy")
        metadata_path = DataPreprocessor.cadence_metadata_path(npy_path)
        return group, npy_path, metadata_path

    def _write_metadata(self, metadata_path, **fields):
        with open(metadata_path, "w") as f:
            json.dump({"stamp_starts": [0], **fields}, f)

    def test_matching_metadata_reuses(self, tmp_path, initialized_runtime):
        preprocessor = DataPreprocessor()
        group, npy_path, metadata_path = self._group_and_paths(tmp_path)
        self._write_metadata(
            metadata_path,
            h5_paths=group.h5_paths,
            ed_config_fingerprint=preprocessing_config_fingerprint(get_config().to_dict()),
        )
        assert preprocessor._resume_provenance_ok(group, npy_path, metadata_path, 1)

    def test_run_sweeps_next_to_completed_cadence_once(
        self, tmp_path, initialized_runtime, make_inference_csv, caplog, monkeypatch
    ):
        config = get_config()
        group, _, _ = self._group_with_real_files(tmp_path)
        keys = dict(zip(config.inference.cadence_group_by_cols, group.key, strict=True))
        make_inference_csv("catalog.csv", groups=[(keys, group.h5_paths)])
        config.data.inference_files = ["catalog.csv"]
        [unit] = DataPreprocessor().plan_cadences()
        np.save(unit.npy_path, np.ones((1, 6, 16, 8), dtype=np.float32))
        self._write_metadata(
            DataPreprocessor.cadence_metadata_path(unit.npy_path),
            h5_paths=group.h5_paths,
            h5_file_stats=self._stats_for(group.h5_paths),
        )

        # The sweep is to judge owners here: the process table is taken to be ours, wherever
        # the tests run (under a /proc that is not, no owner is written or looked up, #539).
        monkeypatch.setattr("aetherscan.owned_tmp.process_table_is_ours", lambda: True)
        live = Path(build_tmp_path(unit.npy_path, suffix=".npy"))
        host, _, _ = parse_tmp_owner(str(live))
        live.touch()
        os.utime(live, (time.time() - 2 * 86400,) * 2)
        with subprocess.Popen([sys.executable, "-c", "pass"]) as child:
            assert child.wait(timeout=5) == 0
        dead = Path(unit.npy_path).with_suffix(f".{host}.{child.pid}.1.{'ef' * 16}.tmp.npy")
        dead.write_bytes(b"orphan")

        preprocessor = DataPreprocessor()
        [unit] = preprocessor.plan_cadences()
        assert not dead.exists()
        assert live.exists()
        result = preprocessor.process_pending_cadence(unit)
        assert result is not None and not result.freshly_extracted
        messages = [r.message for r in caplog.records if r.name == "aetherscan.owned_tmp"]
        assert messages == [
            f"Removed abandoned temporary {dead} (6 bytes): its owner process is gone"
        ]

        caplog.clear()
        DataPreprocessor().plan_cadences()
        assert not [r for r in caplog.records if r.name == "aetherscan.owned_tmp"]
        dead.touch()
        preprocessor.plan_cadences()
        assert dead.exists()

    def test_h5_path_mismatch_reprocesses(self, tmp_path, initialized_runtime):
        preprocessor = DataPreprocessor()
        group, npy_path, metadata_path = self._group_and_paths(tmp_path)
        self._write_metadata(metadata_path, h5_paths=[f"/other/obs_{i}.h5" for i in range(6)])
        assert not preprocessor._resume_provenance_ok(group, npy_path, metadata_path, 1)

    def test_fingerprint_mismatch_reprocesses(self, tmp_path, initialized_runtime):
        preprocessor = DataPreprocessor()
        group, npy_path, metadata_path = self._group_and_paths(tmp_path)
        self._write_metadata(
            metadata_path, h5_paths=group.h5_paths, ed_config_fingerprint="deadbeef"
        )
        assert not preprocessor._resume_provenance_ok(group, npy_path, metadata_path, 1)

    @pytest.mark.parametrize("sidecar", [None, "{", "[]", "{}", '{"stamp_starts": [0, 2]}'])
    def test_unreadable_metadata_reprocesses_with_warning(
        self, tmp_path, initialized_runtime, caplog, monkeypatch, sidecar
    ):
        preprocessor = DataPreprocessor()
        group, npy_path, metadata_path = self._group_with_real_files(tmp_path)
        np.save(npy_path, np.ones((1, 6, 16, 8), dtype=np.float32))
        if sidecar is not None:
            with open(metadata_path, "w") as f:
                f.write(sidecar)
        extractions = []

        def extract(requested_group, path, *, h5_file_stats):
            extractions.append(path)
            self._write_metadata(
                metadata_path, h5_paths=requested_group.h5_paths, h5_file_stats=h5_file_stats
            )
            return CadenceResult(
                path, requested_group.h5_paths, requested_group.key, 1, metadata_path
            )

        monkeypatch.setattr(preprocessor, "_process_cadence", extract)
        with caplog.at_level("WARNING", logger="aetherscan.preprocessing"):
            unit = PendingCadence(group, npy_path)
            assert preprocessor.process_pending_cadence(unit) is not None
            assert preprocessor.process_pending_cadence(unit) is not None
        assert extractions == [npy_path]
        assert metadata_path in caplog.text
        assert "reprocessing instead of reusing" in caplog.text

    def test_legacy_metadata_without_fingerprint_reuses(self, tmp_path, initialized_runtime):
        preprocessor = DataPreprocessor()
        group, npy_path, metadata_path = self._group_and_paths(tmp_path)
        self._write_metadata(metadata_path, h5_paths=group.h5_paths)
        assert preprocessor._resume_provenance_ok(group, npy_path, metadata_path, 1)

    def _group_with_real_files(self, tmp_path):
        """Like _group_and_paths but with real (stat-able) h5 stand-ins, for the #412
        (size, mtime) guard tests."""
        h5_paths = []
        for i in range(6):
            path = tmp_path / f"obs_{i}.h5"
            path.write_bytes(b"x" * (100 + i))
            h5_paths.append(str(path))
        return self._group_and_paths(tmp_path, h5_paths=h5_paths)

    @staticmethod
    def _stats_for(h5_paths):
        return [{"size": os.stat(p).st_size, "mtime": os.stat(p).st_mtime} for p in h5_paths]

    def test_matching_file_stats_reuse(self, tmp_path, initialized_runtime):
        preprocessor = DataPreprocessor()
        group, npy_path, metadata_path = self._group_with_real_files(tmp_path)
        self._write_metadata(
            metadata_path,
            h5_paths=group.h5_paths,
            ed_config_fingerprint=preprocessing_config_fingerprint(get_config().to_dict()),
            h5_file_stats=self._stats_for(group.h5_paths),
        )
        assert preprocessor._resume_provenance_ok(group, npy_path, metadata_path, 1)

    def test_size_change_reprocesses_with_warning(self, tmp_path, initialized_runtime, caplog):
        preprocessor = DataPreprocessor()
        group, npy_path, metadata_path = self._group_with_real_files(tmp_path)
        self._write_metadata(
            metadata_path, h5_paths=group.h5_paths, h5_file_stats=self._stats_for(group.h5_paths)
        )
        # Grow one file, then restore its original mtime — ONLY the size arm can fire
        # (a re-stage with preserved timestamps, e.g. rsync -t / cp -p, must still miss)
        original = os.stat(group.h5_paths[2])
        with open(group.h5_paths[2], "ab") as f:
            f.write(b"extra")
        os.utime(group.h5_paths[2], (original.st_atime, original.st_mtime))
        with caplog.at_level("WARNING", logger="aetherscan.preprocessing"):
            assert not preprocessor._resume_provenance_ok(group, npy_path, metadata_path, 1)
        assert any("changed on disk" in r.message for r in caplog.records)

    def test_mtime_change_reprocesses(self, tmp_path, initialized_runtime):
        preprocessor = DataPreprocessor()
        group, npy_path, metadata_path = self._group_with_real_files(tmp_path)
        self._write_metadata(
            metadata_path, h5_paths=group.h5_paths, h5_file_stats=self._stats_for(group.h5_paths)
        )
        # Same size, shifted mtime — a byte-identical re-stage still invalidates (the guard
        # cannot cheaply prove content identity, so it errs toward re-extraction)
        stat = os.stat(group.h5_paths[4])
        os.utime(group.h5_paths[4], (stat.st_atime, stat.st_mtime + 60.0))
        assert not preprocessor._resume_provenance_ok(group, npy_path, metadata_path, 1)

    def test_unreachable_h5_reuses_with_warning(self, tmp_path, initialized_runtime, caplog):
        # Cannot-verify is not verified-stale: with the raws unreachable (archived, or a
        # container run without the raw-data bind) the cached stamps are exactly what a
        # warm re-score needs — the guard warns and reuses rather than invalidating.
        preprocessor = DataPreprocessor()
        group, npy_path, metadata_path = self._group_with_real_files(tmp_path)
        self._write_metadata(
            metadata_path, h5_paths=group.h5_paths, h5_file_stats=self._stats_for(group.h5_paths)
        )
        os.remove(group.h5_paths[0])
        os.remove(group.h5_paths[1])
        with caplog.at_level("WARNING", logger="aetherscan.preprocessing"):
            assert preprocessor._resume_provenance_ok(group, npy_path, metadata_path, 1)
        # ONE aggregated warning per cadence (not one per file): unreachable raws are the
        # steady state of a no-raw-bind re-score, and WARNING-level records reach Slack.
        stat_warnings = [r for r in caplog.records if "could not be stat'd" in r.message]
        assert len(stat_warnings) == 1
        assert "2/6" in stat_warnings[0].message

    def test_unreachable_h5_does_not_mask_a_real_mismatch(self, tmp_path, initialized_runtime):
        # One file un-stat-able (skipped) while another genuinely changed: still a miss.
        preprocessor = DataPreprocessor()
        group, npy_path, metadata_path = self._group_with_real_files(tmp_path)
        self._write_metadata(
            metadata_path, h5_paths=group.h5_paths, h5_file_stats=self._stats_for(group.h5_paths)
        )
        os.remove(group.h5_paths[0])
        stat = os.stat(group.h5_paths[3])
        os.utime(group.h5_paths[3], (stat.st_atime, stat.st_mtime + 60.0))
        assert not preprocessor._resume_provenance_ok(group, npy_path, metadata_path, 1)

    def test_malformed_stats_length_reprocesses(self, tmp_path, initialized_runtime, caplog):
        preprocessor = DataPreprocessor()
        group, npy_path, metadata_path = self._group_with_real_files(tmp_path)
        self._write_metadata(
            metadata_path,
            h5_paths=group.h5_paths,
            h5_file_stats=self._stats_for(group.h5_paths)[:3],  # truncated: 3 entries, 6 files
        )
        with caplog.at_level("WARNING", logger="aetherscan.preprocessing"):
            assert not preprocessor._resume_provenance_ok(group, npy_path, metadata_path, 1)
        assert any("malformed" in r.message for r in caplog.records)

    @pytest.mark.parametrize("bad_stats", [5, [[100, 1.5]] * 6, ["x"] * 6])
    def test_malformed_stats_types_reprocess_contained(
        self, tmp_path, initialized_runtime, caplog, bad_stats
    ):
        # Type-level malformation (non-list value, non-dict entries) must degrade to a
        # warn + re-extract, never raise out of the guard — the resume call site sits
        # outside process_pending_cadence's per-cadence containment.
        preprocessor = DataPreprocessor()
        group, npy_path, metadata_path = self._group_with_real_files(tmp_path)
        self._write_metadata(metadata_path, h5_paths=group.h5_paths, h5_file_stats=bad_stats)
        with caplog.at_level("WARNING", logger="aetherscan.preprocessing"):
            assert not preprocessor._resume_provenance_ok(group, npy_path, metadata_path, 1)
        assert any("malformed" in r.message for r in caplog.records)

    def test_legacy_sidecar_without_file_stats_reuses(self, tmp_path, initialized_runtime):
        # A pre-#412 sidecar has no h5_file_stats — the guard skips that check (its h5
        # paths need not even exist on disk to reuse, matching historical behavior).
        preprocessor = DataPreprocessor()
        group, npy_path, metadata_path = self._group_and_paths(tmp_path)
        self._write_metadata(
            metadata_path,
            h5_paths=group.h5_paths,
            ed_config_fingerprint=preprocessing_config_fingerprint(get_config().to_dict()),
        )
        assert preprocessor._resume_provenance_ok(group, npy_path, metadata_path, 1)


class TestLoadInferenceDataPaths:
    """load_inference_data must branch on the stored width: already-downsampled cadence .npy
    files get log-norm only; legacy full-width files keep downsample + log-norm."""

    def _configure(self):
        config = get_config()
        config.manager.n_processes = 1
        config.data.width_bin = 512
        config.data.downsample_factor = 8
        return config

    def test_downsampled_path_lognorm_only(self, tmp_path, initialized_runtime):
        config = self._configure()
        final_width = config.data.width_bin // config.data.downsample_factor
        rng = np.random.default_rng(31)
        arr = rng.chisquare(df=4, size=(3, 6, 16, final_width)).astype(np.float32)
        path = tmp_path / "downsampled.npy"
        np.save(path, arr)

        loaded = DataPreprocessor().load_inference_data(str(path)).data

        assert loaded.shape == (3, 6, 16, final_width)
        for i in range(3):
            np.testing.assert_allclose(loaded[i], log_norm(arr[i]), rtol=1e-6)
        assert loaded.min() >= 0.0 and loaded.max() <= 1.0

    def test_legacy_full_width_path_downsamples_then_lognorms(self, tmp_path, initialized_runtime):
        config = self._configure()
        width_bin = config.data.width_bin
        factor = config.data.downsample_factor
        final_width = width_bin // factor
        rng = np.random.default_rng(37)
        arr = rng.chisquare(df=4, size=(2, 6, 16, width_bin)).astype(np.float32)
        path = tmp_path / "legacy.npy"
        np.save(path, arr)

        loaded = DataPreprocessor().load_inference_data(str(path)).data

        assert loaded.shape == (2, 6, 16, final_width)
        for i in range(2):
            downsampled = np.stack(
                [
                    downscale_local_mean(arr[i, obs], (1, factor)).astype(np.float32)
                    for obs in range(6)
                ]
            )
            np.testing.assert_allclose(loaded[i], log_norm(downsampled), rtol=1e-6)

    def test_normalization_spot_check_reports_permanent_failure(
        self, tmp_path, initialized_runtime, monkeypatch, caplog
    ):
        self._configure()
        path = tmp_path / "bad_normalization.npy"
        stamps = np.ones((1, 6, 16, 64), dtype=np.float32)
        np.save(path, stamps)
        normalized = np.full_like(stamps, 1.25)
        normalized[0, 0, 0, 0] = 1.5
        monkeypatch.setattr(
            preprocessing,
            "_log_norm_chunk_vectorized",
            lambda chunk, normalization: (normalized, np.array([True])),
        )

        with pytest.raises(InvalidInferenceDataError) as exc:
            DataPreprocessor().load_inference_data(str(path), parallel=False)

        assert str(path) in str(exc.value)
        assert "normalization check" in str(exc.value)
        assert "min 1.25" in str(exc.value) and "max 1.5" in str(exc.value)
        assert not [record for record in caplog.records if record.levelno >= logging.WARNING]

    def test_unrecognized_width_is_rejected(self, tmp_path, initialized_runtime, caplog):
        self._configure()
        path = tmp_path / "weird.npy"
        np.save(path, np.ones((2, 6, 16, 100), dtype=np.float32))

        with pytest.raises(InvalidInferenceDataError) as exc:
            DataPreprocessor().load_inference_data(str(path))

        assert str(path) in str(exc.value)
        assert "stored width 100" in str(exc.value)
        assert "512" in str(exc.value) and "64" in str(exc.value)
        # The cause travels in the exception; the loader must not also log it as a problem.
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]

    @pytest.mark.parametrize("cause", ["missing", "unreadable", "empty"])
    def test_load_failure_names_file_and_cause(
        self, tmp_path, initialized_runtime, monkeypatch, caplog, cause
    ):
        self._configure()
        path = tmp_path / "stamps.npy"
        expected = {
            "missing": "file not found",
            "unreadable": "simulated read error",
            "empty": "no rows to score",
        }
        if cause == "unreadable":
            path.touch()

            def fail_load(*args, **kwargs):
                raise OSError(expected[cause])

            monkeypatch.setattr(np, "load", fail_load)
        elif cause == "empty":
            np.save(path, np.ones((0, 6, 16, 64), dtype=np.float32))

        error_type = InvalidInferenceDataError if cause == "empty" else NoInferenceDataError
        with pytest.raises(error_type) as exc:
            DataPreprocessor().load_inference_data(str(path))

        assert type(exc.value) is error_type
        assert str(path) in str(exc.value) and expected[cause] in str(exc.value)
        if cause == "unreadable":
            assert str(exc.value.__cause__) == expected[cause]
        # The cause travels in the exception; the loader must not also log it as a problem.
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]

    def test_non_float_dtype_coerced_with_warning(self, tmp_path, initialized_runtime, caplog):
        """A non-float cadence plate still loads (values preserved through log-norm) but the
        previously-silent float32 coercion is surfaced as a warning naming the file and dtype."""
        config = self._configure()
        final_width = config.data.width_bin // config.data.downsample_factor
        rng = np.random.default_rng(61)
        arr = rng.integers(1, 500, size=(2, 6, 16, final_width)).astype(np.int32)
        path = tmp_path / "int_counts.npy"
        np.save(path, arr)

        with caplog.at_level(logging.WARNING, logger="aetherscan.preprocessing"):
            loaded = DataPreprocessor().load_inference_data(str(path)).data

        assert loaded.shape == (2, 6, 16, final_width)
        for i in range(2):
            np.testing.assert_allclose(loaded[i], log_norm(arr[i].astype(np.float32)), rtol=1e-6)
        coercion_warnings = [
            r
            for r in caplog.records
            if r.levelno == logging.WARNING and "non-float dtype" in r.getMessage()
        ]
        assert len(coercion_warnings) == 1
        assert "int32" in coercion_warnings[0].getMessage()

    def test_wrong_ndim_is_rejected(self, tmp_path, initialized_runtime, caplog):
        config = self._configure()
        final_width = config.data.width_bin // config.data.downsample_factor
        bad_path = tmp_path / "wrong_ndim.npy"
        np.save(bad_path, np.ones((6, 16, final_width), dtype=np.float32))

        with pytest.raises(InvalidInferenceDataError) as exc:
            DataPreprocessor().load_inference_data(str(bad_path))

        assert str(bad_path) in str(exc.value)
        assert "ndim 3" in str(exc.value) and "(6, 16, 64)" in str(exc.value)
        assert "expected 4" in str(exc.value)
        # The cause travels in the exception; the loader must not also log it as a problem.
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]

    def test_parallel_false_uses_no_pool_or_shared_memory(
        self, tmp_path, initialized_runtime, monkeypatch
    ):
        """parallel=False (the streaming per-cadence path in main._infer_cadence) must route
        through the sequential in-process branch even when n_processes > 1 — no chunk pool,
        no shared memory — so the loader can't double-subscribe the CPU against the
        persistent energy-detection pool. The output is pinned to the same log-norm oracle
        the parallel-path tests above use, so both paths provably agree."""
        config = self._configure()
        config.manager.n_processes = 4  # would fork a chunk pool on the parallel path
        final_width = config.data.width_bin // config.data.downsample_factor
        rng = np.random.default_rng(71)
        arr = rng.chisquare(df=4, size=(3, 6, 16, final_width)).astype(np.float32)
        path = tmp_path / "streaming_cadence.npy"
        np.save(path, arr)

        preprocessor = DataPreprocessor()

        def _fail(*args, **kwargs):
            raise AssertionError("no pool/shared memory may be created when parallel=False")

        monkeypatch.setattr(preprocessor.manager, "create_pool", _fail)
        monkeypatch.setattr(preprocessor.manager, "create_shared_memory", _fail)

        loaded = preprocessor.load_inference_data(str(path), parallel=False).data

        assert loaded.shape == (3, 6, 16, final_width)
        for i in range(3):
            np.testing.assert_allclose(loaded[i], log_norm(arr[i]), rtol=1e-6)

    def test_requires_explicit_file(self, tmp_path, initialized_runtime):
        config = self._configure()
        final_width = config.data.width_bin // config.data.downsample_factor
        path = tmp_path / "configured.npy"
        np.save(path, np.ones((1, 6, 16, final_width), dtype=np.float32))
        config.data.test_files = [str(path)]

        with pytest.raises(TypeError, match="filepath"):
            DataPreprocessor().load_inference_data()


class TestFitChannelBandpass:
    def test_smooth_bandpass_recovered(self):
        channel_width, spl_order = 1024, 16
        x = np.arange(channel_width)
        bandpass = 100.0 + 10.0 * np.sin(2 * np.pi * x / channel_width)
        fit = _fit_channel_bandpass(bandpass, channel_width, spl_order)
        assert fit.shape == bandpass.shape
        # A smooth curve must be recovered nearly exactly by the spline.
        assert np.max(np.abs(fit - bandpass)) < 0.1

    def test_subtracting_fit_flattens_channel(self):
        rng = np.random.default_rng(2)
        channel_width, spl_order = 1024, 16
        x = np.arange(channel_width)
        bandpass = 100.0 + 20.0 * np.cos(2 * np.pi * x / channel_width)
        noisy = bandpass + rng.normal(0, 0.5, size=channel_width)
        residual = noisy - _fit_channel_bandpass(noisy, channel_width, spl_order)
        # Residuals lose the 20-unit bandpass structure and keep only ~noise-scale variance.
        assert np.abs(residual.mean()) < 0.5
        assert residual.std() < 1.0


class TestSlidingNormalityK2:
    """The §8.1 correctness gates: the vectorized k2 must match scipy.stats.normaltest
    per window to rtol=1e-9 across distributions, scales, and window/step geometries."""

    WINDOW_STEP_COMBOS = [
        (256, 128),  # default config: step divides window (fast path)
        (256, 256),  # window == step
        (96, 64),  # step does not divide window -> gcd (32) general path
        (100, 30),  # gcd 10 general path, ragged tail blocks
    ]

    @pytest.mark.parametrize(
        "name,dist",
        [
            ("normal", lambda rng, shape: rng.normal(0.0, 1.0, shape)),
            ("normal_offset", lambda rng, shape: rng.normal(5.0, 0.01, shape)),
            ("normal_tiny_scale", lambda rng, shape: rng.normal(0.0, 1e-3, shape)),
            ("laplace_large_scale", lambda rng, shape: rng.laplace(0.0, 1e3, shape)),
            ("uniform", lambda rng, shape: rng.uniform(-1.0, 1.0, shape)),
            ("chisquare_skewed", lambda rng, shape: rng.chisquare(4, shape)),
        ],
    )
    @pytest.mark.parametrize("window_size,step_size", WINDOW_STEP_COMBOS)
    def test_matches_scipy_normaltest_per_window(self, name, dist, window_size, step_size):
        rng = np.random.default_rng(11)
        channel = dist(rng, (16, 4096))

        k2 = _sliding_normality_k2(channel, window_size, step_size)
        indices, expected = _scipy_window_loop(channel, window_size, step_size)

        assert len(k2) == len(indices)
        np.testing.assert_allclose(k2, expected, rtol=1e-9)

    @pytest.mark.parametrize(
        "width,window_size,step_size",
        [
            (1234, 100, 30),  # gcd 10; 1234 % 10 == 4 -> ragged short trailing block
            (1000, 96, 36),  # gcd 12; 1000 % 12 == 4 -> ragged short trailing block
        ],
    )
    def test_non_power_of_2_width_short_block_matches_scipy(self, width, window_size, step_size):
        # Guards the reduceat trailing-block truncation: when block does not divide the coarse
        # channel width, the final block spans a short ragged tail. No in-range window may
        # consume it, so k2 must still match scipy exactly. Assert the geometry actually
        # triggers the short block so a future refactor can't quietly make this test vacuous.
        block = step_size if window_size % step_size == 0 else math.gcd(window_size, step_size)
        assert width % block != 0  # this geometry must exercise the short-block path
        rng = np.random.default_rng(17)
        channel = rng.normal(0.0, 1.0, (16, width))

        k2 = _sliding_normality_k2(channel, window_size, step_size)
        indices, expected = _scipy_window_loop(channel, window_size, step_size)

        assert len(k2) == len(indices)
        np.testing.assert_allclose(k2, expected, rtol=1e-9)

    def test_float32_input_matches_scipy_on_float64_view(self):
        # The h5 data is float32, but the pipeline always tests the bandpass-subtracted
        # residuals, which are float64 (float32 channel - float64 spline fit). The oracle
        # therefore consumes the float64 view of the same values — scipy fed raw float32
        # would itself compute in float32 and diverge from its own float64 result.
        rng = np.random.default_rng(3)
        channel = rng.normal(0, 1, (16, 2048)).astype(np.float32)
        k2 = _sliding_normality_k2(channel, 256, 128)
        _, expected = _scipy_window_loop(channel.astype(np.float64), 256, 128)
        np.testing.assert_allclose(k2, expected, rtol=1e-9)

    def test_window_indices_match_historical_loop(self):
        # n_windows = len(range(0, width - window, step)): the window starting exactly at
        # width - window is excluded, like the historical loop.
        rng = np.random.default_rng(5)
        channel = rng.normal(0, 1, (16, 1024))
        k2 = _sliding_normality_k2(channel, 256, 128)
        assert len(k2) == len(range(0, 1024 - 256, 128))

    def test_zero_variance_window_yields_nan_not_hit(self):
        channel = np.ones((16, 1024))
        k2 = _sliding_normality_k2(channel, 256, 128)
        assert np.all(np.isnan(k2))
        # NaN never exceeds any threshold -> no spurious hits on degenerate data
        assert not np.any(k2 > 0.0)

    def test_too_few_samples_raises(self):
        with pytest.raises(ValueError, match=">= 8 samples"):
            _sliding_normality_k2(np.zeros((1, 16)), 4, 2)

    def test_empty_when_window_exceeds_width(self):
        assert _sliding_normality_k2(np.zeros((16, 128)), 256, 128).size == 0


@pytest.mark.parametrize(
    ("width", "window_size", "step_size", "count"),
    [
        # Starts 0, 128, ..., 640. A window at 768 would end exactly at the channel's last
        # bin, and the historical loop does not make it.
        (1024, 256, 128, 6),
        # One more bin and the window at 768 exists.
        (1025, 256, 128, 7),
        # A window as wide as the channel, or wider: none.
        (512, 512, 128, 0),
        (128, 256, 128, 0),
    ],
)
def test_detection_window_count(width, window_size, step_size, count):
    assert detection_window_count(width, window_size, step_size) == count
    assert _sliding_normality_k2(np.ones((16, width)), window_size, step_size).size == count


class TestSlidingNormalityK2AffineInvariance:
    """k2 is a function of the standardized 3rd/4th moments, so it is invariant under any affine
    remap x -> a*x + b (a != 0): the skew Z enters squared (sign-flip safe) and the kurtosis Z
    is even. This location/scale invariance is what PR-07's spline-vs-PFB detection-equivalence
    argument relies on, so pin it to the same rtol=1e-9 as the scipy-equivalence gates above."""

    WINDOW, STEP = 256, 128

    def _channel(self, seed=101):
        # Skewed and heavy-tailed enough that k2 is large and finite in every window.
        return np.random.default_rng(seed).chisquare(4, (16, 4096))

    @pytest.mark.parametrize("shift", [2.5, -100.0, 1e4])
    def test_additive_shift_leaves_k2_unchanged(self, shift):
        channel = self._channel()
        base = _sliding_normality_k2(channel, self.WINDOW, self.STEP)
        shifted = _sliding_normality_k2(channel + shift, self.WINDOW, self.STEP)
        np.testing.assert_allclose(shifted, base, rtol=1e-9)

    @pytest.mark.parametrize("scale", [2.0, 0.5, 1e3])
    def test_positive_scale_leaves_k2_unchanged(self, scale):
        channel = self._channel()
        base = _sliding_normality_k2(channel, self.WINDOW, self.STEP)
        scaled = _sliding_normality_k2(scale * channel, self.WINDOW, self.STEP)
        np.testing.assert_allclose(scaled, base, rtol=1e-9)

    @pytest.mark.parametrize("scale", [-1.0, -4.0])
    def test_negative_scale_leaves_k2_unchanged(self, scale):
        # A sign flip negates the skew statistic Z1, but k2 = Z1**2 + Z2**2 squares it and the
        # kurtosis Z2 is untouched, so k2 is invariant for a < 0 as well as a > 0.
        channel = self._channel()
        base = _sliding_normality_k2(channel, self.WINDOW, self.STEP)
        flipped = _sliding_normality_k2(scale * channel, self.WINDOW, self.STEP)
        np.testing.assert_allclose(flipped, base, rtol=1e-9)

    def test_full_affine_matches_scipy_on_transformed_data(self):
        # Cross-check against scipy on the *transformed* samples, so the invariance is a real
        # property of the statistic and not a tautology of reusing the same input array.
        channel = self._channel()
        a, b = 2.5, -7.0
        transformed = a * channel + b
        k2 = _sliding_normality_k2(transformed, self.WINDOW, self.STEP)
        _, expected = _scipy_window_loop(transformed, self.WINDOW, self.STEP)
        np.testing.assert_allclose(k2, expected, rtol=1e-9)
        base = _sliding_normality_k2(channel, self.WINDOW, self.STEP)
        np.testing.assert_allclose(k2, base, rtol=1e-9)

    def test_hit_set_identical_under_affine(self):
        # Half-Gaussian (low k2) + half strongly-skewed (high k2) so a mid threshold yields a
        # proper, non-trivial hit set; the surviving windows must be identical after an affine
        # remap with either sign of scale.
        rng = np.random.default_rng(7)
        gaussian = rng.normal(0.0, 1.0, (16, 2048))
        skewed = rng.chisquare(2, (16, 2048))
        channel = np.hstack([gaussian, skewed])
        threshold = 50.0

        base = _sliding_normality_k2(channel, self.WINDOW, self.STEP)
        base_hits = set(np.nonzero(base > threshold)[0].tolist())
        assert 0 < len(base_hits) < int(np.sum(np.isfinite(base)))

        for a, b in ((3.0, 10.0), (-2.0, -5.0)):
            k2 = _sliding_normality_k2(a * channel + b, self.WINDOW, self.STEP)
            assert set(np.nonzero(k2 > threshold)[0].tolist()) == base_hits


@pytest.mark.slow
class TestRealSliceEquivalence:
    """Hit-set identity on recorded real data (a 16384-bin slice of one coarse channel of a
    Breakthrough Listen GBT .h5, centered on the channel's DC spike; the region is
    RFI-contaminated so it produces real hits)."""

    def test_identical_hits_on_real_slice(self):
        fixture = np.load(os.path.join(FIXTURES_DIR, "ed_real_slice.npz"))
        data = fixture["data"]
        assert data.shape == (16, 16384)

        width = data.shape[1]
        window_size, step_size, stat_threshold = 256, 128, 2048.0

        # Reproduce the per-channel pipeline: DC-spike removal (the slice is centered on the
        # spike, so treating it as one coarse channel puts the spike at width // 2, exactly
        # where _remove_dc_spike expects it) -> spline bandpass flatten -> threshold.
        channel = data.copy()
        _remove_dc_spike(channel, width, 1)
        residuals = _spline_flatten_bandpass(channel, spl_order=16)

        k2 = _sliding_normality_k2(residuals, window_size, step_size)
        vec_hits = {int(j) * step_size: float(k2[j]) for j in np.nonzero(k2 > stat_threshold)[0]}

        indices, statistics = _scipy_window_loop(residuals, window_size, step_size)
        scipy_hits = {i: s for i, s in zip(indices, statistics, strict=True) if s > stat_threshold}

        # The fixture region was chosen to contain real hits — an empty set would make this
        # test vacuous.
        assert len(scipy_hits) > 0
        assert set(vec_hits) == set(scipy_hits)
        np.testing.assert_allclose(
            [vec_hits[i] for i in sorted(vec_hits)],
            [scipy_hits[i] for i in sorted(scipy_hits)],
            rtol=1e-9,
        )


class TestEnergyDetectChannelWorker:
    @pytest.mark.parametrize(("window_size", "step_size"), [(8, 8), (8, 4), (8, 3)])
    def test_masks_whole_windows_at_any_step(self, make_h5_observation, window_size, step_size):
        width, channel = 64, 1
        start = channel * width
        path = make_h5_observation(n_chans=width * 2)
        intervals = ((58, 75), (83, 95), (108, 140))
        expected = [
            first
            for first in range(start, start + width - window_size, step_size)
            if not any(low <= first and first + window_size - 1 <= high for low, high in intervals)
        ]
        hits, stat_hist, _ = _energy_detect_channel_worker(
            (
                str(path),
                channel,
                width,
                16,
                np.asarray,
                window_size,
                step_size,
                -1,
                False,
                intervals,
            )
        )
        assert [first for first, _, _ in hits] == expected
        assert stat_hist.sum() == len(expected)

    def test_fused_worker_matches_composed_pipeline(self, make_h5_observation):
        """The fused read -> DC spike -> bandpass -> threshold worker must reproduce the
        explicitly composed per-stage pipeline on the same coarse channel."""
        import h5py  # noqa: PLC0415

        n_chans, coarse_width = 2048, 512
        channel_index = 2
        window_size, step_size = 64, 32
        stat_threshold = 20.0  # low threshold so chi-square noise produces hits
        spl_order = 4

        h5_path = make_h5_observation("obs.h5", n_chans=n_chans)
        bandpass_flatten = functools.partial(_spline_flatten_bandpass, spl_order=spl_order)

        hits, stat_hist, integrated = _energy_detect_channel_worker(
            (
                str(h5_path),
                channel_index,
                coarse_width,
                16,
                bandpass_flatten,
                window_size,
                step_size,
                stat_threshold,
                True,  # want_spectrum (#301): the despiked integrated spectrum rides along
                (),
            )
        )

        # Compose the same chain by hand
        with h5py.File(h5_path, "r") as hf:
            channel = hf["data"][
                :16, 0, channel_index * coarse_width : (channel_index + 1) * coarse_width
            ]
        _remove_dc_spike(channel, coarse_width, 1)
        residuals = bandpass_flatten(channel)
        indices, statistics = _scipy_window_loop(residuals, window_size, step_size)
        expected = {
            channel_index * coarse_width + i: s
            for i, s in zip(indices, statistics, strict=True)
            if s > stat_threshold
        }

        assert len(hits) > 0  # chi-square noise vs a low threshold must produce hits
        assert {idx for idx, _, _ in hits} == set(expected)
        for idx, stat_val, pval in hits:
            np.testing.assert_allclose(stat_val, expected[idx], rtol=1e-9)
            np.testing.assert_allclose(pval, stats.chi2.sf(stat_val, 2), rtol=1e-9)

        # want_spectrum: the integrated spectrum is the despiked channel's float64 time
        # mean — the exact quantity the persisted bandpass envelopes are built from (#301)
        np.testing.assert_array_equal(integrated, channel.astype(np.float64).mean(axis=0))

        # The summary histogram covers every finite window statistic, not just hits, on the
        # fixed shared bins — one count per window
        assert stat_hist.shape == (len(ED_STAT_HIST_EDGES) - 1,)
        assert stat_hist.sum() == len(statistics)
        # Hits land in the bins above the threshold
        hit_bin_counts = stat_hist[np.searchsorted(ED_STAT_HIST_EDGES, stat_threshold) - 1 :]
        assert hit_bin_counts.sum() >= len(hits)

    def test_absolute_indices_offset_by_channel_start(self, make_h5_observation):
        h5_path = make_h5_observation("obs.h5", n_chans=2048)
        coarse_width = 512
        bandpass_flatten = functools.partial(_spline_flatten_bandpass, spl_order=4)
        for channel_index in (0, 3):
            hits, _, integrated = _energy_detect_channel_worker(
                (
                    str(h5_path),
                    channel_index,
                    coarse_width,
                    16,
                    bandpass_flatten,
                    64,
                    32,
                    0.0,
                    False,
                    (),
                )
            )
            assert integrated is None  # want_spectrum=False returns no spectrum
            starts = [idx for idx, _, _ in hits]
            assert len(starts) > 0  # threshold 0.0 must produce hits; else all(...) is vacuous
            assert all(
                channel_index * coarse_width <= s < (channel_index + 1) * coarse_width
                for s in starts
            )

    def test_no_hits_still_returns_histogram(self, make_h5_observation):
        """An impossibly high threshold yields no hits but the all-window statistic
        histogram must still be populated (it feeds the viz suite regardless of hits)."""
        h5_path = make_h5_observation("obs.h5", n_chans=2048)
        bandpass_flatten = functools.partial(_spline_flatten_bandpass, spl_order=4)
        hits, stat_hist, _ = _energy_detect_channel_worker(
            (str(h5_path), 0, 512, 16, bandpass_flatten, 64, 32, 1e12, False, ())
        )
        assert hits == []
        assert stat_hist.sum() > 0


@pytest.fixture
def receiver_cascade(tmp_path, initialized_runtime, monkeypatch):
    config = get_config()
    config.checkpoint.save_tag = "test_v1"
    settings = config.inference
    settings.cadence_group_by_cols = ["Target", "Band"]
    settings.coarse_channel_width = 32
    settings.detection_window_size = settings.detection_step_size = 8
    settings.stamp_width = 16
    settings.stat_threshold = 70
    settings.overlap_search = True
    settings.overlap_fraction = 0.5
    settings.store_downsampled_stamps = False
    settings.bandpass_method = "pfb"
    config.manager.n_processes = 1

    # A flat response isolates the notch rule from the instrument's response model.
    response_path = tmp_path / "response.npy"
    np.save(response_path, np.ones(32))
    monkeypatch.setattr(preprocessing, "gen_coarse_channel_response", lambda *_: np.ones(32))
    monkeypatch.setattr(
        DataPreprocessor, "_ensure_pfb_response_file", lambda *_: str(response_path)
    )
    paths = []
    rng = np.random.default_rng(7)
    for obs in range(6):
        data = rng.normal(10, 0.1, (16, 1, 192)).astype(np.float32)
        if obs in (0, 2):
            # Equal signals in the wholly notched and the straddling windows of channel 2.
            data[0, 0, {0: 67, 2: 85}[obs]] += 100
        path = tmp_path / f"obs{obs}.h5"
        with h5py.File(path, "w") as handle:
            dataset = handle.create_dataset("data", data=data)
            dataset.attrs.update(fch1=1173.0, foff=2.0, nchans=192, nfpc=32)
        paths.append(str(path))

    def make_unit(band, target="A"):
        group = CadenceGroup((target, band), paths, "catalog.csv", 6, True)
        return PendingCadence(group, str(tmp_path / f"{target}.npy"))

    return config, make_unit


@pytest.mark.parametrize(("skipping", "pool"), [(False, False), (True, False), (True, True)])
def test_cascade_receiver_search(receiver_cascade, monkeypatch, caplog, skipping, pool):
    config, make_unit = receiver_cascade
    config.inference.skip_receiver_regions = skipping
    unit = make_unit("L")
    preprocessor = DataPreprocessor()
    tasks, reads, pfb_checks = [], [], []
    getitem = h5py.Dataset.__getitem__

    def read(dataset, key):
        reads.append((dataset.file.filename, key[-1].start, key[-1].stop))
        return getitem(dataset, key)

    def detect(task):
        tasks.append(task)
        return _energy_detect_channel_worker(task)

    def async_ratios(worker, tasks):
        pfb_checks.extend(task[1] for task in tasks)
        return Mock(get=lambda: list(map(worker, tasks)))

    monkeypatch.setattr(h5py.Dataset, "__getitem__", read)
    if pool:
        preprocessor._ed_pool = Mock(imap=map, imap_unordered=map, map_async=async_ratios)
    else:
        ratio = preprocessor._flattened_edge_mid_ratio

        def record_ratio(path, ch, response, open_kwargs):
            pfb_checks.append(ch)
            return ratio(path, ch, response, open_kwargs)

        monkeypatch.setattr(preprocessor, "_flattened_edge_mid_ratio", record_ratio)
    monkeypatch.setattr(preprocessing, "_energy_detect_channel_worker", detect)
    with caplog.at_level(logging.INFO, logger=preprocessing.__name__):
        result = preprocessor._process_cadence(unit.group, unit.npy_path)

    sidecar = json.loads(Path(result.metadata_path).read_text())
    channels = [0, 2, 3, 4, 5] if skipping else list(range(6))
    on_paths = unit.group.h5_paths[::2]
    assert [(task[0], task[1]) for task in tasks] == [
        (path, ch) for path in on_paths for ch in channels
    ]
    assert [(path, start // 32) for path, start, stop in reads if stop - start == 32] == [
        (path, ch) for path in on_paths for ch in channels
    ]
    assert pfb_checks == channels
    samples = [0, 3, 5] if skipping else [0, 2, 5]
    assert [(task[0], task[1]) for task in tasks if task[8]] == [
        (on_paths[0], ch) for ch in samples
    ]
    assert [entry["channel"] for entry in sidecar["bandpass_envelopes"]] == samples
    assert (
        np.asarray(sidecar["ed_stat_hist"]["counts_per_on_file"]).sum(axis=1).tolist()
        == [12 if skipping else 18] * 3
    )
    expected_starts = [72, 80] if skipping else [48, 56, 64, 64, 72, 80]
    assert sidecar["stamp_starts"] == expected_starts
    assert sidecar["n_raw_hits"] == (1 if skipping else 2)
    assert sidecar["merged_hit_frequencies_mhz"] == ([1333.0] if skipping else [1301.0, 1333.0])
    assert sum(sidecar["hit_spectrum_hist"]["raw_counts"]) == sidecar["n_raw_hits"]
    stamps = np.load(result.npy_path)
    for obs, path in enumerate(unit.group.h5_paths):
        with h5py.File(path) as handle:
            for row, start in enumerate(expected_starts):
                np.testing.assert_array_equal(
                    stamps[row, obs], handle["data"][:, 0, start : start + 16]
                )

    logs = [record.message for record in caplog.records if record.name == preprocessing.__name__]
    prefix = "Cadence ('A', 'L'): "
    if skipping:
        assert all(not is_skipped("L", 1173 + 2 * s, 1173 + 2 * (s + 15)) for s in expected_starts)
        assert sidecar["receiver_regions"] == {
            "band": "L",
            "known_band": True,
            "range_mhz": [1100, 1900],
            "notches_mhz": [[1200, 1340]],
            "n_coarse_channels": 6,
            "n_skipped_coarse_channels": 1,
        }
        assert logs.count(prefix + "skipped 1 of 6 coarse channels for receiver band 'L'") == 1
        assert sum("Coarse channel 5/5 of ON-source" in message for message in logs) == 3
    else:
        assert all(task[9] == () for task in tasks)
        assert list(sidecar) == [
            "key",
            "csv_path",
            "h5_paths",
            "h5_file_stats",
            "header",
            "geometry",
            "stamp_starts",
            "stamp_width",
            "stored_width",
            "downsample_factor_applied",
            "stamp_frequencies_mhz",
            "stamp_statistics",
            "stamp_pvalues",
            "overlap_search",
            "overlap_fraction",
            "ed_stat_hist",
            "n_raw_hits",
            "n_merged_hits",
            "hit_spectrum_hist",
            "merged_hit_frequencies_mhz",
            "bandpass_envelopes",
            "ed_config_fingerprint",
        ]
        assert logs == [
            prefix + "n_chans=192, coarse channels=6, coarse channel width=32, ON-source files=3",
            prefix + "running energy detection on 3 ON-source files x 6 coarse channels",
            *(
                f"  Coarse channel {ch}/6 of ON-source {obs}/3"
                for obs in (1, 2, 3)
                for ch in (1, 3, 4, 6)
            ),
            prefix + "2 raw hits across ON-source files",
            prefix + "2 hits after deduplication (stamp_width=16)",
            prefix + f"wrote 6 stamps -> {result.npy_path} (metadata: {result.metadata_path})",
        ]


def test_cascade_drops_a_flank_stamp_that_ends_at_a_notch_edge(receiver_cascade):
    """A hit in the first searchable window above the notch: its lower flank stamp lies
    wholly inside the notch, down to the notch's last channel, and is not placed."""
    config, make_unit = receiver_cascade
    config.inference.skip_receiver_regions = True
    unit = make_unit("L")
    for obs, path in enumerate(unit.group.h5_paths):
        with h5py.File(path, "r+") as handle:
            # Channel 95 is at 1340 MHz, the notch's closed upper edge. Channel 96 is searchable.
            handle["data"].attrs.update(fch1=1150.0)
            if obs == 4:
                handle["data"][0, 0, 99] += 100
    result = DataPreprocessor()._process_cadence(unit.group, unit.npy_path)
    sidecar = json.loads(Path(result.metadata_path).read_text())
    assert sidecar["receiver_regions"]["n_skipped_coarse_channels"] == 2
    assert sidecar["merged_hit_frequencies_mhz"] == [1342.0]
    # The flank at channels 80 to 95 is wholly inside the notch. 88 to 103 straddles its edge.
    assert sidecar["stamp_starts"] == [88, 96]


def test_cascade_debug_overlay_samples_kept_channels(receiver_cascade, monkeypatch):
    config, make_unit = receiver_cascade
    config.inference.skip_receiver_regions = True
    config.inference.bandpass_debug_plot = True
    unit = make_unit("L")
    preprocessor = DataPreprocessor()
    sampled = []
    read = preprocessor._read_despiked_channel

    def record(h5_path, channel_index, width):
        sampled.append(channel_index)
        return read(h5_path, channel_index, width)

    monkeypatch.setattr(preprocessor, "_read_despiked_channel", record)
    preprocessor._process_cadence(unit.group, unit.npy_path)
    # Coarse channel 1 lies wholly inside the notch, so the even sample skips over it.
    assert sampled == [0, 3, 5]


def test_cascade_no_searchable_channels(receiver_cascade, monkeypatch, caplog):
    config, make_unit = receiver_cascade
    config.inference.skip_receiver_regions = True
    config.inference.bandpass_debug_plot = True
    unit = make_unit("X")
    preprocessor = DataPreprocessor()

    def unexpected(*args, **kwargs):
        pytest.fail("No sample data or diagnostics should be read for this cadence")

    monkeypatch.setattr(h5py.Dataset, "__getitem__", unexpected)
    monkeypatch.setattr(preprocessor, "_plot_bandpass_overlay", unexpected)
    monkeypatch.setattr(preprocessor, "_start_pfb_response_check", unexpected)
    monkeypatch.setattr(preprocessing, "_energy_detect_channel_worker", unexpected)
    with pytest.raises(CadenceSkipError) as exc:
        preprocessor._process_cadence(unit.group, unit.npy_path)
    assert exc.value.reason == "no_searchable_channels"
    assert unit.skip_reason is None
    with caplog.at_level(logging.INFO, logger=preprocessing.__name__):
        assert preprocessor.process_pending_cadence(unit) is None
    assert unit.skip_reason == "no_searchable_channels"
    assert preprocessor.db.flush()
    [row] = preprocessor.db.query_inference_cadences(npy_path=unit.npy_path)
    assert row["status"] == "skipped_no_searchable_channels"
    [skip_log] = [r for r in caplog.records if "skipping (no_searchable_channels)" in r.message]
    assert skip_log.levelno == logging.INFO


def test_cascade_unknown_receiver_band(receiver_cascade, caplog):
    config, make_unit = receiver_cascade
    config.inference.skip_receiver_regions = True
    preprocessor = DataPreprocessor()
    for i, (band, label) in enumerate([(" k ", "K"), ("K", "K"), (None, ""), (" ", "")]):
        unit = make_unit(band, target=f"A{i}")
        result = preprocessor._process_cadence(unit.group, unit.npy_path)
        sidecar = json.loads(Path(result.metadata_path).read_text())
        assert sidecar["stamp_starts"] == [48, 56, 64, 64, 72, 80]
        assert sidecar["receiver_regions"] == {
            "band": label,
            "known_band": False,
            "range_mhz": None,
            "notches_mhz": [],
            "n_coarse_channels": 6,
            "n_skipped_coarse_channels": 0,
        }
    assert [r.message for r in caplog.records if r.levelno == logging.WARNING] == [
        "Unknown receiver band 'K'; no receiver regions skipped",
        "Unknown receiver band ''; no receiver regions skipped",
    ]


@pytest.mark.parametrize(
    ("new_band", "mutation", "reextract"),
    [
        ("S", None, True),
        ("L", None, False),
        (" l ", None, False),
        ("L", "missing", True),
        ("L", "notch", True),
    ],
)
def test_cascade_resume_checks_receiver_record(
    receiver_cascade, caplog, new_band, mutation, reextract
):
    config, make_unit = receiver_cascade
    config.inference.skip_receiver_regions = True
    unit = make_unit("L")
    # Both receiver ranges cover this fixture, so either label yields stamps.
    for path in unit.group.h5_paths:
        with h5py.File(path, "r+") as handle:
            handle["data"].attrs.update(fch1=1750.0, foff=0.5)
    result = DataPreprocessor()._process_cadence(unit.group, unit.npy_path)
    metadata_path = Path(result.metadata_path)
    sidecar = json.loads(metadata_path.read_text())
    if mutation == "missing":
        del sidecar["receiver_regions"]
    elif mutation == "notch":
        sidecar["receiver_regions"]["notches_mhz"][0][1] -= 1
    metadata_path.write_text(json.dumps(sidecar))

    resumed = DataPreprocessor().process_pending_cadence(make_unit(new_band))
    assert resumed is not None
    assert resumed.freshly_extracted is reextract
    after = json.loads(metadata_path.read_text())
    assert after["receiver_regions"]["band"] == new_band.strip().upper()
    assert ("reprocessing instead of reusing" in caplog.text) is reextract


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("n_coarse_channels", None),
        ("n_skipped_coarse_channels", None),
        ("n_coarse_channels", 6.0),
        ("n_skipped_coarse_channels", True),
        ("n_skipped_coarse_channels", -1),
        ("n_skipped_coarse_channels", 6),
    ],
)
def test_cascade_resume_reextracts_invalid_receiver_counts(receiver_cascade, caplog, field, value):
    config, make_unit = receiver_cascade
    config.inference.skip_receiver_regions = True
    unit = make_unit("L")
    result = DataPreprocessor()._process_cadence(unit.group, unit.npy_path)
    metadata_path = Path(result.metadata_path)
    sidecar = json.loads(metadata_path.read_text())
    record = sidecar["receiver_regions"]
    expected = record[field]
    if value is None:
        del record[field]
    else:
        record[field] = value
    metadata_path.write_text(json.dumps(sidecar))

    resumed = DataPreprocessor().process_pending_cadence(unit)
    assert resumed is not None and resumed.freshly_extracted
    restored = json.loads(metadata_path.read_text())["receiver_regions"][field]
    assert type(restored) is int and restored == expected
    assert "invalid coarse channel counts" in caplog.text


class TestFormatArraySize:
    """#398 review nit: the adaptive unit must leave no floored-to-zero zone at either end."""

    def test_small_arrays_stay_visible_in_mb(self):
        assert _format_array_size(196_608) == "0.2 MB"  # a single-stamp cadence
        assert _format_array_size(4_700_000) == "4.7 MB"

    def test_large_arrays_read_in_gb(self):
        assert _format_array_size(100_000_000) == "0.10 GB"  # boundary
        assert _format_array_size(64_830_000_000) == "64.83 GB"  # the budgeted monster


class TestValidityRejectionWarning:
    """#400 review nit: rejected rows must be counted in the log, not silently dropped."""

    @pytest.mark.parametrize("parallel, width", [(False, 8), (True, 8), (False, 64)])
    def test_load_preserves_original_rows_and_warns_on_rejections(
        self, initialized_runtime, tmp_path, caplog, monkeypatch, parallel, width
    ):
        config = get_config()
        config.data.downsample_factor = 8
        config.data.width_bin = 64
        config.data.inference_background_load_chunk_size = 2
        config.manager.n_processes = 2
        monkeypatch.setattr(type(config), "get_file_subset", lambda self, filename: (-4, None))

        rng = np.random.default_rng(3)
        stamps = rng.chisquare(df=4, size=(5, 6, 16, width)).astype(np.float32)
        stamps[2, 0, 0, 0] = np.nan  # rejected: NaN
        stamps[3, 2, 1, 3] = -1.0  # rejected: negative (#400)
        npy_path = str(tmp_path / "cad.npy")
        np.save(npy_path, stamps)

        preprocessor = DataPreprocessor()
        if parallel:
            # Exercise the pooled collection branch and its worker without POSIX SHM.
            shm = SimpleNamespace(name="test_chunk", buf=bytearray())

            def create_shared_memory(size, name):
                shm.buf = bytearray(size)
                return shm

            def create_pool(n_processes, name, initializer, initargs):
                _, shape, dtype = initargs
                monkeypatch.setattr(
                    preprocessing, "_GLOBAL_CHUNK_DATA", np.ndarray(shape, dtype, buffer=shm.buf)
                )
                return SimpleNamespace(map=lambda fn, args, chunksize: list(map(fn, args)))

            monkeypatch.setattr(preprocessor.manager, "create_shared_memory", create_shared_memory)
            monkeypatch.setattr(preprocessor.manager, "create_pool", create_pool)
            monkeypatch.setattr(preprocessor.manager, "close_shared_memory", lambda _: None)
            monkeypatch.setattr(preprocessor.manager, "close_pool", lambda _: None)

        with caplog.at_level(logging.WARNING, logger="aetherscan.preprocessing"):
            loaded = preprocessor.load_inference_data(npy_path, parallel=parallel)
        assert loaded.data.shape[0] == 2
        assert loaded.n_file_rows == 5
        assert loaded.n_rejected == 2
        np.testing.assert_array_equal(loaded.snippet_indices, [1, 4])
        [warning] = [r.message for r in caplog.records if "Load-time validity filter" in r.message]
        assert "rejected 2 of 4 loaded row(s)" in warning
        assert "(file rows 1–4)" in warning
        assert "original rows [2, 3]" in warning

    @pytest.mark.parametrize("stored_width", [8, 64], ids=["vectorized", "legacy-sequential"])
    def test_all_rejected_rows_keep_count_and_bound_warning(
        self, initialized_runtime, tmp_path, caplog, stored_width
    ):
        # Width 8 is already downsampled (the vectorized branch); width 64 is a full-width
        # legacy file, whose empty block comes from the other branch's shape expression.
        config = get_config()
        config.data.downsample_factor = 8
        config.data.width_bin = 64
        npy_path = tmp_path / "all_invalid.npy"
        np.save(npy_path, np.zeros((12, 6, 16, stored_width), dtype=np.float32))

        loaded = DataPreprocessor().load_inference_data(str(npy_path), parallel=False)

        assert loaded.data.shape == (0, 6, 16, 8)
        assert loaded.snippet_indices.size == 0
        assert loaded.n_rejected == 12
        [warning] = [r.message for r in caplog.records if "Load-time validity filter" in r.message]
        assert "rejected 12 of 12 loaded row(s)" in warning
        assert "(file rows 0–11)" in warning
        assert "original rows [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] (first 10 shown)" in warning


def test_init_worker_leaves_sigterm_to_the_kernel():
    """As for the training-data workers (#524): the default action, set explicitly, because a
    Python-level handler can be lost by a thread about to sleep on the task queue's lock."""
    import contextlib  # noqa: PLC0415
    import signal  # noqa: PLC0415
    from multiprocessing.shared_memory import SharedMemory  # noqa: PLC0415

    chunk = np.zeros((6, 4, 8), dtype=np.float32)
    shm = SharedMemory(create=True, size=chunk.nbytes)
    before = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    signal.signal(signal.SIGTERM, lambda signum, frame: None)  # what a fork inherits
    try:
        preprocessing._init_worker(shm.name, chunk.shape, chunk.dtype)
        assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL
        assert signal.getsignal(signal.SIGINT) is signal.SIG_IGN
    finally:
        for sig, handler in before.items():
            # getsignal() gives None for a handler that was not set from Python.
            signal.signal(sig, handler if handler is not None else signal.SIG_DFL)
        with contextlib.suppress(Exception):
            preprocessing._GLOBAL_SHM.close()
        shm.close()
        shm.unlink()
        # No later test may index a view over the unlinked block.
        preprocessing._GLOBAL_CHUNK_DATA = None
        preprocessing._GLOBAL_SHM = None


@pytest.mark.parametrize("k2", [np.array([]), np.array([3, 4, np.nan, 4, 0], dtype=np.float32)])
def test_hits_from_k2_matches_old_inline_rule(k2):
    start, step_size, stat_threshold = 100, 16, 3
    hit_windows = np.nonzero(k2 > stat_threshold)[0]
    expected = []
    if hit_windows.size:
        pvalues = stats.chi2.sf(k2[hit_windows], 2)
        expected = [
            (start + int(j) * step_size, float(k2[j]), float(p))
            for j, p in zip(hit_windows, pvalues, strict=True)
        ]
    actual = preprocessing.hits_from_k2(k2, start, step_size, stat_threshold)
    assert actual == expected
    assert [tuple(map(type, hit)) for hit in actual] == [(int, float, float)] * len(expected)


@pytest.mark.parametrize("overlap_search,overlap_fraction", [(False, 0.5), (True, 0.5), (True, 0)])
@pytest.mark.parametrize("stamp_width", [8, 9])
@pytest.mark.parametrize(
    "merged_hits",
    [[], [(0, 5.0, 0.1), (4, 5.0, 0.2), (16, 6.0, 0.3), (28, 5.0, 0.4), (31, 9.0, 0.5)]],
)
def test_stamp_starts_from_hits_matches_old_inline_placement(
    merged_hits, stamp_width, overlap_search, overlap_fraction
):
    n_chans = 32
    stamp_centers = []
    offsets = [0]
    if overlap_search:
        offset_mag = int(overlap_fraction * stamp_width)
        offsets = [-offset_mag, 0, offset_mag]
    half = stamp_width // 2
    for hit in merged_hits:
        abs_idx, stat, pval = hit
        for offset in offsets:
            center = abs_idx + offset
            start = center - half
            end = center + half
            if start < 0 or end > n_chans:
                continue
            stamp_centers.append((start, stat, pval))
    stamp_centers.sort(key=lambda s: s[0])

    actual = preprocessing.stamp_starts_from_hits(
        merged_hits, stamp_width, overlap_search, overlap_fraction, n_chans
    )
    assert actual == stamp_centers
    assert [tuple(map(type, row)) for row in actual] == [(int, float, float)] * len(stamp_centers)


@pytest.mark.parametrize("explicit", [False, True])
def test_tile_cache_is_scoped_by_tag_and_inference_fingerprint(
    tmp_path, initialized_runtime, make_inference_csv, monkeypatch, explicit
):
    config = get_config()
    config.data.inference_files = ["subset.csv"]
    make_inference_csv()
    config.inference.proposal = "tile_grid"
    config.checkpoint.save_tag = "inf_20270101_120000"
    monkeypatch.setattr(preprocessing, "get_machine_name", lambda: "test-host")
    base = Path(config.data_path) / "cache" / "tiles"
    if explicit:
        base = tmp_path / "explicit"
        config.inference.preprocess_output_dir = str(base)
    preprocessor = DataPreprocessor()
    [unit] = preprocessor.plan_cadences()
    tile_path = Path(unit.npy_path)
    fingerprint = inference_config_fingerprint(config.to_dict())
    assert tile_path.parent == base / "inf_test-host_20270101_120000" / f"run_{fingerprint[:12]}"
    assert tile_path.name == preprocessor._cadence_npy_filename(unit.group.h5_paths)
    assert (tile_path.parent / ".tile_grid").read_bytes() == b""
    assert preprocessor.plan_cadences() == [unit]
    config.inference.classification_threshold = 0.7
    [new_unit] = preprocessor.plan_cadences()
    assert new_unit.npy_path != unit.npy_path

    tile_path.write_bytes(b"cascade stamp")
    config.inference.classification_threshold = 0.99
    with pytest.raises(ValueError, match="holds stamp files of an energy-detection run") as exc:
        preprocessor.plan_cadences()
    assert str(tile_path) in str(exc.value)
    assert set(tile_path.parent.iterdir()) == {tile_path, tile_path.parent / ".tile_grid"}
    assert tile_path.read_bytes() == b"cascade stamp"


@pytest.mark.parametrize(
    "existing", ["pruned-stamp-cache", "dangling-marker", "empty-directory", "file"]
)
def test_tile_cache_checks_directory_ownership(
    tmp_path, initialized_runtime, make_inference_csv, existing
):
    config = get_config()
    config.data.inference_files = ["subset.csv"]
    make_inference_csv()
    config.inference.proposal = "tile_grid"
    config.inference.preprocess_output_dir = str(tmp_path / "tiles")
    config.checkpoint.save_tag = "test_v1"
    fingerprint = inference_config_fingerprint(config.to_dict())
    directory = tmp_path / "tiles" / "test_v1" / f"run_{fingerprint[:12]}"
    paths = [f"/data/obs_{i}.h5" for i in range(6)]
    stamp_path = directory / DataPreprocessor._cadence_npy_filename(paths)
    marker = directory / ".tile_grid"

    if existing == "file":
        directory.parent.mkdir(parents=True)
        directory.write_bytes(b"occupied")
    else:
        directory.mkdir(parents=True)

    preprocessor = DataPreprocessor()
    if existing == "empty-directory":
        [unit] = preprocessor.plan_cadences()
        assert Path(unit.npy_path) == stamp_path
        assert marker.read_bytes() == b""
        return

    if existing in ("pruned-stamp-cache", "dangling-marker"):
        sidecar = stamp_path.with_suffix(".json")
        pixels = stamp_path.with_suffix(".candidates.npz")
        sidecar.write_bytes(b'{"source":"energy_detection"}')
        pixels.write_bytes(b"energy-detection candidate pixels")
    if existing == "dangling-marker":
        # Only a file is a marker.
        marker.symlink_to(directory / "absent")

    with pytest.raises(ValueError, match="holds files that are not a tile-grid run's"):
        preprocessor.plan_cadences()

    assert not marker.exists()
    if existing == "file":
        assert directory.read_bytes() == b"occupied"
    else:
        assert set(directory.iterdir()) - {marker} == {sidecar, pixels}
        assert sidecar.read_bytes() == b'{"source":"energy_detection"}'
        assert pixels.read_bytes() == b"energy-detection candidate pixels"


def test_tile_cache_refuses_a_directory_it_cannot_list(
    tmp_path, initialized_runtime, make_inference_csv, monkeypatch
):
    config = get_config()
    config.data.inference_files = ["subset.csv"]
    make_inference_csv()
    config.inference.proposal = "tile_grid"
    config.inference.preprocess_output_dir = str(tmp_path / "tiles")
    config.checkpoint.save_tag = "test_v1"
    fingerprint = inference_config_fingerprint(config.to_dict())
    directory = tmp_path / "tiles" / "test_v1" / f"run_{fingerprint[:12]}"
    directory.mkdir(parents=True)
    listdir = os.listdir

    def refuse(path):
        if Path(path) == directory:
            raise PermissionError(13, "Permission denied", str(path))
        return listdir(path)

    monkeypatch.setattr(os, "listdir", refuse)
    # A refusal, not an OSError that the retry loop would meet again on every attempt.
    with pytest.raises(ValueError, match="cannot be checked"):
        DataPreprocessor().plan_cadences()
    assert listdir(directory) == []


def test_tile_cache_with_no_units_does_not_create_directory(
    initialized_runtime, make_inference_csv
):
    config = get_config()
    catalog = make_inference_csv()
    catalog.write_text(catalog.read_text().splitlines()[0] + "\n")
    config.data.inference_files = ["subset.csv"]
    config.inference.proposal = "tile_grid"
    config.checkpoint.save_tag = "test_v1"
    assert DataPreprocessor().plan_cadences() == []
    assert not (Path(config.data_path) / "cache" / "tiles").exists()


@pytest.mark.parametrize("tag", [None, "", ".", "..", "../test", "one/two", "white space"])
def test_tile_cache_refuses_unsafe_tags(initialized_runtime, make_inference_csv, tag):
    config = get_config()
    config.data.inference_files = ["subset.csv"]
    make_inference_csv()
    config.inference.proposal = "tile_grid"
    config.checkpoint.save_tag = tag
    with pytest.raises(ValueError, match="safe save tag"):
        DataPreprocessor().plan_cadences()
    assert not (Path(config.data_path) / "cache" / "tiles").exists()


def test_stamp_cache_refuses_a_tile_directory(initialized_runtime, make_inference_csv, monkeypatch):
    config = get_config()
    config.data.inference_files = ["subset.csv"]
    make_inference_csv()
    config.checkpoint.save_tag = "test_v1"
    config.inference.proposal = "tile_grid"
    preprocessor = DataPreprocessor()
    [unit] = preprocessor.plan_cadences()
    directory = Path(unit.npy_path).parent
    marker = directory / ".tile_grid"
    assert marker.read_bytes() == b""

    config.inference.proposal = "energy_detection"
    config.inference.preprocess_output_dir = str(directory)
    sweep = Mock()
    monkeypatch.setattr(preprocessor, "_sweep_cache_dir_once", sweep)
    with pytest.raises(ValueError, match="holds a tile-grid run's files"):
        preprocessor.plan_cadences()
    sweep.assert_not_called()
    assert list(directory.iterdir()) == [marker]

    config.inference.preprocess_output_dir = None
    [cascade_unit] = preprocessor.plan_cadences()
    assert not (Path(cascade_unit.npy_path).parent / ".tile_grid").exists()


@pytest.mark.parametrize("case", ["grid", "short_band", "short_band_skip", "grid_mismatch"])
def test_plan_tile_cadence_sidecar_and_refusals(
    initialized_runtime, make_inference_csv, make_h5_observation, case
):
    db = initialized_runtime
    config = get_config()
    config.checkpoint.save_tag = "test_v1"
    config.data.inference_files = ["subset.csv"]
    config.inference.proposal = "tile_grid"
    config.inference.coarse_channel_width = 2048
    # A band too narrow for one tile is refused for that reason, whatever is skipped.
    config.inference.skip_receiver_regions = case == "short_band_skip"
    nchans = 2048 if case.startswith("short_band") else 8192
    paths = [str(make_h5_observation(f"obs{i}.h5", n_chans=nchans)) for i in range(6)]
    if case == "grid_mismatch":
        with h5py.File(paths[-1], "r+") as handle:
            handle["data"].attrs["fch1"] += 0.1
    keys = dict(
        zip(config.inference.cadence_group_by_cols, ["A", "S", "L", "1", "1400"], strict=True)
    )
    make_inference_csv(groups=[(keys, paths)])
    preprocessor = DataPreprocessor()
    [unit] = preprocessor.plan_cadences()
    result = preprocessor.process_pending_cadence(unit)
    assert not Path(unit.npy_path).exists()
    assert db.flush()
    [row] = db.query_inference_cadences(tag="test_v1")
    if case != "grid":
        assert result is None
        expected = "no_in_bounds_stamps" if case.startswith("short_band") else "grid_mismatch"
        assert row["status"] == f"skipped_{expected}"
        assert not Path(preprocessor.cadence_metadata_path(unit.npy_path)).exists()
        return
    assert result.n_hits == row["n_stamps"] == 3
    assert row["status"] == "preprocessed"
    assert not result.freshly_extracted
    metadata = json.loads(Path(result.metadata_path).read_text())
    assert set(metadata) == {
        "key",
        "csv_path",
        "h5_paths",
        "h5_file_stats",
        "h5_file_identities",
        "header",
        "geometry",
        "stamp_starts",
        "stamp_width",
        "stored_width",
        "downsample_factor_applied",
        "stamp_frequencies_mhz",
        "overlap_search",
        "overlap_fraction",
        "proposal",
        "tile_stride",
        "n_tiles",
        "inference_config_fingerprint",
    }
    assert metadata["h5_file_identities"] == [
        [stat.st_ino, stat.st_size, stat.st_mtime_ns] for stat in map(os.stat, paths)
    ]
    geometry = metadata["geometry"]
    assert set(geometry) == {
        "coarse_channel_width",
        "n_coarse_channels",
        "nchans",
        "fch1",
        "foff",
        "tsamp",
        "rows_available",
        "fch1_offsets_mhz",
    }
    assert metadata["proposal"] == "tile_grid"
    assert metadata["tile_stride"] == 2048
    assert metadata["stored_width"] == 512
    assert metadata["downsample_factor_applied"] == 8
    assert metadata["n_tiles"] == 3
    assert metadata["inference_config_fingerprint"] == inference_config_fingerprint(
        config.to_dict()
    )
    assert metadata["stamp_starts"] == [0, 2048, 4096]
    assert metadata["stamp_frequencies_mhz"] == [
        geometry["fch1"] + geometry["foff"] * (start + 2048) for start in [0, 2048, 4096]
    ]


@pytest.fixture
def receiver_region_planner(initialized_runtime, monkeypatch, tmp_path):
    config = get_config()
    config.checkpoint.save_tag = "test_v1"
    config.inference.proposal = "tile_grid"
    config.inference.coarse_channel_width = 4096
    config.inference.cadence_group_by_cols = ["Target", "bAnD"]
    preprocessor = DataPreprocessor()
    paths = [f"obs{i}.h5" for i in range(6)]
    header = {"fch1": 1020.0, "foff": 32 / 4096, "nchans": 32 * 4096}
    file_stats = [{"size": 1, "mtime_ns": 2} for _ in paths]
    identities = [[inode, 1, 2] for inode in range(1, len(paths) + 1)]
    monkeypatch.setattr(preprocessing, "_observation_file_stats", lambda paths: file_stats)
    monkeypatch.setattr(preprocessing, "observation_file_identities", lambda paths: identities)
    monkeypatch.setattr(
        preprocessing,
        "read_observation_geometry",
        lambda path: (path, header, (16, 1, header["nchans"])),
    )

    def unit(target, band, index=1):
        group = CadenceGroup((target, band), paths, "catalog.csv", len(paths), True)
        return PendingCadence(group, str(tmp_path / f"{target}.npy"), index)

    return initialized_runtime, config, preprocessor, header, file_stats, identities, unit


@pytest.mark.parametrize("direction", [1, -1])
def test_plan_tile_receiver_regions(receiver_region_planner, direction, caplog):
    _, config, preprocessor, header, file_stats, identities, make_unit = receiver_region_planner
    width, stride = 4096, 2048
    if direction < 0:
        header["fch1"] += (header["nchans"] - 1) * header["foff"]
        header["foff"] *= -1
    unit = make_unit("A", " l ")
    full = preprocessor._plan_tile_cadence(
        unit.group, unit.npy_path, h5_file_stats=file_stats, h5_file_identities=identities
    )
    before = json.loads(Path(full.metadata_path).read_text())
    assert "receiver_regions" not in before
    assert before["h5_file_identities"] == identities
    full_starts = np.arange(0, header["nchans"] - width + 1, stride)
    frequencies = header["fch1"] + header["foff"] * np.arange(header["nchans"])
    low = np.minimum(frequencies[full_starts], frequencies[full_starts + width - 1])
    high = np.maximum(frequencies[full_starts], frequencies[full_starts + width - 1])
    for edge in (1100, 1200, 1340, 1900):
        assert np.any((low < edge) & (high > edge))
    kept = full_starts[~((high < 1100) | (low > 1900) | ((low >= 1200) & (high <= 1340)))]
    assert 0 < len(kept) < len(full_starts)
    assert before["stamp_starts"] == full_starts.tolist()

    config.inference.skip_receiver_regions = True
    with caplog.at_level(logging.INFO, logger=preprocessing.__name__):
        result = preprocessor._plan_tile_cadence(
            unit.group, unit.npy_path, h5_file_stats=file_stats, h5_file_identities=identities
        )
    after = json.loads(Path(result.metadata_path).read_text())
    assert result.n_hits == len(kept)
    skipped = len(full_starts) - len(kept)
    assert after == {
        **before,
        "stamp_starts": kept.tolist(),
        "stamp_frequencies_mhz": frequencies[kept + width // 2].tolist(),
        "n_tiles": len(kept),
        "inference_config_fingerprint": inference_config_fingerprint(config.to_dict()),
        "receiver_regions": {
            "band": "L",
            "known_band": True,
            "range_mhz": [1100, 1900],
            "notches_mhz": [[1200, 1340]],
            "n_grid_tiles": len(full_starts),
            "n_skipped_tiles": skipped,
        },
    }
    message = f"skipped {skipped} of {len(full_starts)} grid tiles for receiver band 'L'"
    assert sum(message in record.message for record in caplog.records) == 1


def test_plan_tile_unknown_receiver_band_logged_once(receiver_region_planner, caplog):
    _, config, preprocessor, header, file_stats, identities, make_unit = receiver_region_planner
    config.inference.skip_receiver_regions = True
    header.update(fch1=1220.0, nchans=4096)
    with caplog.at_level(logging.INFO, logger=preprocessing.__name__):
        for target, band, label in [
            ("A", " k ", "K"),
            ("B", "K", "K"),
            ("C", " ", ""),
            ("D", "", ""),
        ]:
            unit = make_unit(target, band)
            result = preprocessor._plan_tile_cadence(
                unit.group, unit.npy_path, h5_file_stats=file_stats, h5_file_identities=identities
            )
            sidecar = json.loads(Path(result.metadata_path).read_text())
            assert sidecar["stamp_starts"] == [0]
            assert sidecar["receiver_regions"] == {
                "band": label,
                "known_band": False,
                "range_mhz": None,
                "notches_mhz": [],
                "n_grid_tiles": 1,
                "n_skipped_tiles": 0,
            }
    # One warning for each normalised label, however many cadences carry it.
    for label in ("K", ""):
        [unknown] = [r for r in caplog.records if f"Unknown receiver band {label!r}" in r.message]
        assert unknown.levelno == logging.WARNING
    messages = [r.message for r in caplog.records if r.levelno == logging.INFO]
    assert sum("skipped 0 of 1 grid tiles" in message for message in messages) == 4


def test_plan_tile_refuses_no_searchable_tiles(receiver_region_planner, caplog):
    db, config, preprocessor, header, file_stats, identities, make_unit = receiver_region_planner
    config.inference.skip_receiver_regions = True
    header.update(fch1=1220.0, nchans=4096)
    unit = make_unit("A", "L")
    with pytest.raises(CadenceSkipError) as error:
        preprocessor._plan_tile_cadence(
            unit.group, unit.npy_path, h5_file_stats=file_stats, h5_file_identities=identities
        )
    assert error.value.reason == "no_searchable_tiles"
    with caplog.at_level(logging.INFO, logger=preprocessing.__name__):
        assert preprocessor.process_pending_cadence(unit) is None
    assert unit.skip_reason == "no_searchable_tiles"
    [record] = [r for r in caplog.records if "skipping (no_searchable_tiles)" in r.message]
    assert record.levelno == logging.INFO
    assert db.flush()
    [row] = db.query_inference_cadences(tag="test_v1")
    assert row["status"] == "skipped_no_searchable_tiles"
    assert not Path(preprocessor.cadence_metadata_path(unit.npy_path)).exists()
