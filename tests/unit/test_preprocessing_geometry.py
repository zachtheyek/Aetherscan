"""Cadence geometry and preprocessing skip provenance."""

from __future__ import annotations

import hashlib
import json
import logging
import os

import h5py
import numpy as np
import pytest

from aetherscan.cli import apply_args_to_config, apply_saved_config, setup_argument_parser
from aetherscan.config import get_config
from aetherscan.db import get_db, init_db
from aetherscan.manager import init_manager
from aetherscan.preprocessing import (
    CadenceGroup,
    DataPreprocessor,
    PendingCadence,
    log_cadence_geometry,
)
from aetherscan.run_state import (
    _CADENCE_GRID_POLICY_VERSION,
    inference_config_fingerprint,
    preprocessing_config_fingerprint,
)

_BANDWIDTH_MHZ = 2.9296875


def _headers(width=1048576, **attrs):
    header = {
        "nchans": 64 * width,
        "fch1": 2251.46,
        "foff": -_BANDWIDTH_MHZ / width,
        "tsamp": 18.253611008 if width == 1048576 else 17.9862,
        **attrs,
    }
    return [(f"obs{i}.h5", header.copy(), (16, 1, header["nchans"])) for i in range(6)]


def _resolve(observations, override=None, bandwidth_mhz=_BANDWIDTH_MHZ):
    from aetherscan.preprocessing import resolve_cadence_geometry  # noqa: PLC0415

    return resolve_cadence_geometry(
        observations, time_bins=16, bandwidth_mhz=bandwidth_mhz, width_override=override
    )


def test_empty_cadence_is_invalid():
    with pytest.raises(ValueError, match="no observations") as failure:
        _resolve([])
    assert failure.value.reason == "invalid_observation"


def test_truncated_dataset_is_invalid_even_when_headers_agree():
    observations = _headers()
    path, header, _ = observations[4]
    observations[4] = path, header, (16, 1, header["nchans"] - 1)
    with pytest.raises(ValueError, match=r"obs4\.h5.*read window") as failure:
        _resolve(observations)
    assert failure.value.reason == "invalid_observation"


@pytest.mark.parametrize("override", [None, 1048576])
def test_partial_coarse_channel_is_refused(override):
    with pytest.raises(ValueError, match="nchans") as failure:
        _resolve(_headers(nchans=67108865, nfpc=1048576), override)
    assert failure.value.reason == "unresolved_channelisation"


@pytest.mark.parametrize("override", [None, 257])
def test_odd_coarse_channel_width_is_refused(override):
    with pytest.raises(ValueError, match="even.*obs0") as failure:
        _resolve(_headers(nchans=257 * 64, nfpc=257), override)
    assert failure.value.reason == "unresolved_channelisation"


@pytest.mark.parametrize("width", [1048576, 1033216])
def test_resolves_archive_channelisation(width):
    observations = _headers(width)
    geometry = _resolve(observations)
    assert geometry.coarse_channel_width == width
    assert geometry.n_coarse_channels == 64
    assert geometry.tsamp == observations[0][1]["tsamp"]
    assert geometry.rows_available == (16,) * 6


def test_nfpc_has_priority_when_it_divides_nchans():
    assert _resolve(_headers(nfpc=524288)).coarse_channel_width == 524288
    assert _resolve(_headers(nfpc=500000)).coarse_channel_width == 1048576


def test_valid_nfpc_disagreement_warns(caplog):
    observations = _headers(nfpc=524288)
    geometry = _resolve(observations)
    log_cadence_geometry("Test cadence", geometry, [row[0] for row in observations], 16)
    assert geometry.coarse_channel_width == 524288
    for path, _, _ in observations:
        assert any(
            path in record.message
            and "nfpc" in record.message
            and "524288" in record.message
            and "1048576" in record.message
            for record in caplog.records
            if record.levelno == logging.WARNING
        )


@pytest.mark.parametrize(
    ("offset", "accepted"), [(0, True), (0.5, True), (0.500001, False), (1, False)]
)
def test_grid_offset_boundary(offset, accepted):
    observations = _headers()
    observations[1][1]["fch1"] += offset * abs(observations[0][1]["foff"])
    if not accepted:
        with pytest.raises(ValueError, match=r"obs0\.h5.*obs1\.h5") as failure:
            _resolve(observations)
        assert failure.value.reason == "grid_mismatch"
        return
    geometry = _resolve(observations)
    assert geometry.fch1 == observations[0][1]["fch1"]
    assert geometry.fch1_offsets_mhz[1] == pytest.approx(offset * abs(geometry.foff), abs=1e-12)


@pytest.mark.parametrize("direction", [1, -1])
def test_grid_checks_last_channel_after_foff_drift(direction):
    observations = _headers(nchans=536870912)
    reference, shifted = observations[0][1], observations[1][1]
    fine_channel = abs(reference["foff"])
    shifted["fch1"] += 0.5 * fine_channel
    shifted["foff"] += direction * fine_channel * 9e-10
    if direction < 0:
        assert _resolve(observations).nchans == 536870912
        return
    with pytest.raises(ValueError, match=r"obs0\.h5.*obs1\.h5") as failure:
        _resolve(observations)
    assert failure.value.reason == "grid_mismatch"


@pytest.mark.parametrize(
    ("attr", "value"), [("nchans", 2097152), ("fch1", 2300.0), ("foff", 2.7939677238464355e-6)]
)
def test_rejects_grid_mismatch(attr, value):
    observations = _headers()
    observations[4][1][attr] = value
    with pytest.raises(ValueError, match=r"obs0\.h5.*obs4\.h5") as failure:
        _resolve(observations)
    assert failure.value.reason == "grid_mismatch"


def test_rejects_unresolvable_channelisation_with_header_details():
    observations = _headers(foff=-0.073)
    observations[1][1]["nfpc"] = 3
    with pytest.raises(ValueError, match="obs0.h5") as failure:
        _resolve(observations)
    assert failure.value.reason == "unresolved_channelisation"
    message = str(failure.value)
    for path, header, _ in observations:
        details = f"{path} (nchans={header['nchans']}, foff=-0.073 MHz"
        if "nfpc" in header:
            details += ", nfpc=3"
        assert f"{details})" in message
    assert "2.9296875 MHz" in message
    assert "--coarse-channel-width N" in message


def test_saved_integer_width_is_ignored(tmp_path, caplog):
    config = get_config()
    assert config.inference.coarse_channel_width is None
    snapshot = tmp_path / "config.json"
    snapshot.write_text(json.dumps({"inference": {"coarse_channel_width": 1048576}}))
    with caplog.at_level(logging.INFO, logger="aetherscan.cli"):
        apply_saved_config(str(snapshot))
    assert "inference.coarse_channel_width: saved=1048576 ignored" in caplog.text
    assert config.inference.coarse_channel_width is None
    geometry = _resolve(_headers(1033216), config.inference.coarse_channel_width)
    assert geometry.coarse_channel_width == 1033216
    assert geometry.width_disagreements == ()


def test_saved_backend_bandwidth_is_ignored(tmp_path, caplog):
    config = get_config()
    snapshot = tmp_path / "config.json"
    snapshot.write_text(json.dumps({"inference": {"coarse_channel_bandwidth_mhz": 1.46484375}}))
    with caplog.at_level(logging.INFO, logger="aetherscan.cli"):
        apply_saved_config(str(snapshot))
    assert "inference.coarse_channel_bandwidth_mhz: saved=1.46484375 ignored" in caplog.text
    assert config.inference.coarse_channel_bandwidth_mhz == _BANDWIDTH_MHZ
    geometry = _resolve(
        _headers(1033216), bandwidth_mhz=config.inference.coarse_channel_bandwidth_mhz
    )
    assert geometry.coarse_channel_width == 1033216


def test_bandwidth_participates_in_the_stamp_fingerprint():
    current = get_config().to_dict()
    before = preprocessing_config_fingerprint(current)
    current["inference"].pop("coarse_channel_bandwidth_mhz")
    assert preprocessing_config_fingerprint(current) != before


@pytest.mark.parametrize("old_version", range(1, _CADENCE_GRID_POLICY_VERSION))
def test_grid_policy_version_invalidates_previous_stamps_and_manifest(old_version):
    config = {"inference": {"coarse_channel_width": None}, "data": {"time_bins": 16}}
    old_payload = {"cadence_grid_policy_version": old_version, **config}
    previous = hashlib.sha256(json.dumps(old_payload, sort_keys=True).encode()).hexdigest()
    assert preprocessing_config_fingerprint(config) != previous
    assert inference_config_fingerprint(config) != previous


@pytest.fixture
def cadence(tmp_path):
    config = get_config()
    config.checkpoint.save_tag = "inf_geometry"
    config.inference.bandpass_method = "spline"
    config.inference.spline_order = 4
    config.inference.detection_window_size = 32
    config.inference.detection_step_size = 16
    config.inference.stat_threshold = 100
    config.inference.stamp_width = 64
    config.inference.overlap_search = False
    config.data.downsample_factor = 1
    config.manager.n_processes = 1
    init_manager()
    init_db()

    def make(rows=16, *, nfpc=128, tone=True):
        paths = []
        rng = np.random.default_rng(23)
        for i in range(6):
            path = tmp_path / f"obs{i}.h5"
            # Positive noise plus a narrow line in each ON observation. Later rows are
            # conspicuously different so the 32-row case can prove they were never used.
            data = rng.normal(1000, 10, size=(16, 1, 256)).astype("float32")
            if tone and i in (0, 2, 4):
                data[:, 0, 78:82] *= 50
            if rows > 16:
                data = np.concatenate((data, np.full_like(data, 1e7)), axis=0)
            with h5py.File(path, "w") as hf:
                dset = hf.create_dataset("data", data=data[:rows])
                dset.attrs.update({"fch1": 2251.46, "foff": -0.073, "nchans": 256})
                if nfpc is not None:
                    dset.attrs["nfpc"] = nfpc
            paths.append(str(path))
        return PendingCadence(
            CadenceGroup(("test",), paths, "catalog.csv", 6, True),
            str(tmp_path / "stamps.npy"),
        )

    return make


@pytest.mark.parametrize("rows", [16, 32])
def test_time_rows_and_sidecar(cadence, rows, caplog):
    unit = cadence(rows)
    with caplog.at_level(logging.INFO, logger="aetherscan.preprocessing"):
        result = DataPreprocessor().process_pending_cadence(unit)
    assert result is not None
    with open(result.metadata_path) as f:
        metadata = json.load(f)
    assert metadata["geometry"]["coarse_channel_width"] == 128
    assert metadata["geometry"]["n_coarse_channels"] == 2
    assert metadata["geometry"]["rows_available"] == [rows] * 6
    stamps = np.load(result.npy_path)
    assert stamps.shape[2] == 16
    assert np.max(stamps) < 1e7
    assert sum("using the first 16 time rows" in r.message for r in caplog.records) == (rows == 32)
    assert "coarse channel width=128" in caplog.text


def test_override_warns_once_for_cadence(cadence, caplog):
    unit = cadence()
    args = setup_argument_parser().parse_args(["inference", "--coarse-channel-width", "256"])
    apply_args_to_config(args)
    result = DataPreprocessor().process_pending_cadence(unit)
    assert result is not None
    messages = [r.message for r in caplog.records if "--coarse-channel-width" in r.message]
    assert len(messages) == 1
    assert "override" in messages[0] and "128" in messages[0] and "256" in messages[0]


@pytest.mark.parametrize(
    "reason",
    [
        "short_observation",
        "unresolved_channelisation",
        "grid_mismatch",
        "invalid_observation",
        "no_hits",
        "no_in_bounds_stamps",
        "preprocessing_error",
    ],
)
def test_manifest_records_skip_reason(cadence, reason, caplog):
    unit = cadence(
        15 if reason == "short_observation" else 16,
        nfpc=None if reason == "unresolved_channelisation" else 128,
        tone=reason != "no_hits",
    )
    if reason in {"grid_mismatch", "invalid_observation"}:
        with h5py.File(unit.group.h5_paths[3], "r+") as hf:
            if reason == "grid_mismatch":
                hf["data"].attrs["fch1"] = 2400
            else:
                del hf["data"].attrs["foff"]
    if reason == "no_in_bounds_stamps":
        get_config().inference.stamp_width = 512
    if reason == "preprocessing_error":
        unit.group.h5_paths[3] += ".missing"

    assert DataPreprocessor().process_pending_cadence(unit) is None
    assert get_db().flush()
    records = get_db().query_inference_cadences(npy_path=unit.npy_path)
    assert [row["status"] for row in records] == [f"skipped_{reason}"]
    assert records[0]["config_fingerprint"] == inference_config_fingerprint(get_config().to_dict())
    [span] = get_db().query_pipeline_stages(stage="inference.preprocess_cadence_000")
    span_metadata = json.loads(span["metadata"])
    assert span_metadata["reason"] == reason
    if reason == "preprocessing_error":
        assert span_metadata["status"] == "failed"
        assert span_metadata["error"].startswith("FileNotFoundError:")
        [error] = [record for record in caplog.records if record.levelno == logging.ERROR]
        assert error.exc_info is not None and error.exc_info[2] is not None
        assert records[0]["confidence_summary"] is None
    else:
        assert span_metadata["status"] == "skipped"
        assert "error" not in span_metadata
        provenance = json.loads(records[0]["confidence_summary"])
        assert provenance["h5_paths"] == unit.group.h5_paths
        assert provenance["h5_file_stats"] == [
            {"size": stat.st_size, "mtime": stat.st_mtime}
            for stat in map(os.stat, unit.group.h5_paths)
        ]


def test_refusal_records_stats_from_before_first_header_read(cadence, monkeypatch):
    from aetherscan import preprocessing  # noqa: PLC0415

    unit = cadence(rows=15)
    changed_path = unit.group.h5_paths[-1]
    before = os.stat(changed_path)
    read_geometry = preprocessing.read_observation_geometry

    def restage_before_first_read(path):
        if path == unit.group.h5_paths[0]:
            os.utime(changed_path, (before.st_atime, before.st_mtime + 10))
        return read_geometry(path)

    monkeypatch.setattr(preprocessing, "read_observation_geometry", restage_before_first_read)
    assert DataPreprocessor().process_pending_cadence(unit) is None
    assert get_db().flush()
    [row] = get_db().query_inference_cadences(npy_path=unit.npy_path)
    assert row["status"] == "skipped_short_observation"
    stats = json.loads(row["confidence_summary"])["h5_file_stats"]
    assert stats[-1] == {"size": before.st_size, "mtime": before.st_mtime}


@pytest.mark.parametrize("override", [None, 16])
def test_rejects_width_smaller_than_detection_window(cadence, caplog, override):
    unit = cadence(nfpc=16 if override is None else 128)
    get_config().inference.coarse_channel_width = override

    assert DataPreprocessor().process_pending_cadence(unit) is None
    assert get_db().flush()
    [row] = get_db().query_inference_cadences(npy_path=unit.npy_path)
    assert row["status"] == "skipped_unresolved_channelisation"
    assert "width 16 is smaller than the detection window (32 fine channels)" in caplog.text


def test_geometry_skip_supersedes_previous_candidates_at_same_path(cadence):
    unit = cadence(rows=15)
    db = get_db()
    tag = get_config().checkpoint.save_tag
    db.write_inference_cadence(
        npy_path=unit.npy_path, tag=tag, status="inferred", config_fingerprint="old"
    )
    db.write_inference_result(unit.npy_path, 0, 1, 0.99, tag=tag)
    db.write_inference_result(unit.npy_path, 0, 1, 0.98, tag="other_run")
    assert db.flush()
    assert len(db.query_inference_result(tag=tag, npy_path=unit.npy_path)) == 1

    assert DataPreprocessor().process_pending_cadence(unit) is None
    assert db.flush()

    assert db.query_inference_result(tag=tag, npy_path=unit.npy_path) == []
    [old_result] = db.query_inference_result(
        tag=tag, npy_path=unit.npy_path, include_superseded=True
    )
    assert old_result["superseded"] == 1
    assert len(db.query_inference_result(tag="other_run", npy_path=unit.npy_path)) == 1
    [status] = db.query_inference_cadences(tag=tag, npy_path=unit.npy_path)
    assert status["status"] == "skipped_short_observation"


def test_detection_despikes_centers_at_resolved_width(cadence, monkeypatch):
    from aetherscan import preprocessing  # noqa: PLC0415

    unit = cadence(tone=False)
    for path in unit.group.h5_paths:
        with h5py.File(path, "r+") as hf:
            hf["data"][:] = 10.0
            for center in (64, 192):
                hf["data"][:, 0, center - 1 : center + 1] = 1e6

    seen = []

    def capture(channel, spl_order):
        seen.append(channel.copy())
        return channel

    monkeypatch.setattr(preprocessing, "_spline_flatten_bandpass", capture)
    assert DataPreprocessor().process_pending_cadence(unit) is None
    assert len(seen) == 6
    np.testing.assert_array_equal(seen, np.full((6, 16, 128), 10.0))
