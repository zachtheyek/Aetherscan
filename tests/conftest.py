"""
Shared pytest fixtures for the Aetherscan test suite.

Provides three things:
1. An autouse fixture that isolates every (non-integration) test: AETHERSCAN_{DATA,MODEL,OUTPUT}_PATH
   point at tmp_path, all singletons are reset via their _reset() hooks, and a fresh Config is
   initialized. Teardown stops any started background threads/pools and resets everything again.
2. Synthetic data factories: tiny .npy background plates, tiny .h5 observation files, and tiny
   inference CSVs — sized for speed, shaped like the real thing.
3. A headless matplotlib backend for CI (set before any aetherscan module imports pyplot).
"""

# TODO: integration tests that verify clean shutdown under adverse conditions
#       (SIGTERM/SIGINT mid-run, resource cleanup) — carried over from the old tests/placeholder
# TODO: build tests that tagged releases deploy properly to various environments
#       (PyPI, HuggingFace, etc.) once release engineering lands — carried over from placeholder

from __future__ import annotations

import contextlib
import csv
import logging
import os
import signal
import sys

import numpy as np
import pytest

# Force a non-interactive backend before any test imports matplotlib.pyplot
# (train.py imports it at module level; CI runners have no display).
os.environ.setdefault("MPLBACKEND", "Agg")
# Quiet TF's C++ INFO/WARNING chatter in test output.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
# Legacy Keras (#323): set before ANY test module imports tensorflow — not just the ones that
# happen to import aetherscan first. A TF-first module collected early would otherwise pin the
# whole session to Keras 3 and hide a missing tf_keras. aetherscan/__init__.py still carries this
# at runtime; conftest makes the test session order-proof (and covers subprocesses that inherit it).
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")


def _reset_all_singletons():
    """Reset every singleton class via its _reset() teardown hook.

    Imports are deferred so integration runs (which skip the isolation fixture entirely)
    never pull TensorFlow into the pytest parent process.
    """
    from aetherscan import owned_tmp, tag_guards  # noqa: PLC0415
    from aetherscan.config import Config  # noqa: PLC0415
    from aetherscan.db.db import Database  # noqa: PLC0415
    from aetherscan.logger.logger import Logger  # noqa: PLC0415
    from aetherscan.manager.manager import ResourceManager  # noqa: PLC0415
    from aetherscan.monitor.monitor import ResourceMonitor  # noqa: PLC0415

    for cls in (Config, Database, Logger, ResourceManager, ResourceMonitor):
        cls._reset()
    owned_tmp._reset()
    tag_guards._reset()


def _teardown_singletons():
    """Stop background resources still held by singletons, then reset them all.

    Mirrors ResourceManager.cleanup_all()'s ordering (pools -> shared memory -> monitor ->
    db -> logger) without its logging side effects, so a test that leaked a resource can't
    poison the next test.
    """
    from aetherscan.db.db import Database  # noqa: PLC0415
    from aetherscan.logger.logger import Logger  # noqa: PLC0415
    from aetherscan.manager.manager import ResourceManager  # noqa: PLC0415
    from aetherscan.monitor.monitor import ResourceMonitor  # noqa: PLC0415

    manager = ResourceManager._instance
    if manager is not None:
        for managed_process in list(manager._processes):
            with contextlib.suppress(Exception):
                managed_process.close(timeout=5.0)
        for managed_pool in list(manager._pools):
            with contextlib.suppress(Exception):
                managed_pool.close(timeout=5.0)
        for managed_plot in list(manager._plot_pools):
            with contextlib.suppress(Exception):
                managed_plot.stop()
        for managed_shm in list(manager._shared_memories):
            with contextlib.suppress(Exception):
                managed_shm.close()
        # Each ResourceManager construction registers an atexit callback; unregister it so
        # per-test instances don't accumulate stale cleanup hooks over the session.
        import atexit  # noqa: PLC0415

        atexit.unregister(manager.cleanup_all)

    monitor = ResourceMonitor._instance
    if monitor is not None:
        with contextlib.suppress(Exception):
            monitor.stop()

    db = Database._instance
    if db is not None:
        with contextlib.suppress(Exception):
            db.stop()

    logger_instance = Logger._instance
    if logger_instance is not None:
        with contextlib.suppress(Exception):
            logger_instance.stop()

    _reset_all_singletons()


# The named loggers whose levels the pipeline's logger sets when it starts (Logger._start in
# src/aetherscan/logger/logger.py). The snapshot creates them, so that they exist at their
# default level before the first test that starts a real logger: the level the pipeline then
# sets is test-made state like any other and is put back. Any other logger that first appears
# during a test (a library imported late) keeps the level it was given, so that a default a
# library sets at import is not undone. tests/unit/test_isolation.py checks this list against
# the `setLevel` calls it reads from the package's source.
_PIPELINE_SET_LOGGERS = ("tensorflow", "py.warnings")


def _snapshot_logger_levels() -> dict[str, int]:
    """The level of every named logger that exists now (the pipeline-set ones are created)."""
    for name in _PIPELINE_SET_LOGGERS:
        logging.getLogger(name)
    # A copy: another thread may register a logger while this one reads the registry.
    return {
        name: logger.level
        for name, logger in logging.Logger.manager.loggerDict.copy().items()
        if isinstance(logger, logging.Logger)
    }


def _restore_logger_levels(levels: dict[str, int]) -> None:
    """Set every logger in the snapshot back to its recorded level."""
    for name, level in levels.items():
        logger = logging.Logger.manager.loggerDict.get(name)
        if isinstance(logger, logging.Logger) and logger.level != level:
            logger.setLevel(level)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item, nextitem):
    """Put the named loggers' levels back after each test (#595).

    Around the whole protocol, not inside a fixture: it then also covers a fixture that fails
    during setup, and it runs after every fixture's own teardown (caplog restores levels of
    its own, in whatever order the fixtures were requested). pytest's `log_level`
    (pyproject.toml) does the same for the root logger.

    A consequence: a level that a module- or session-scoped fixture sets on a logger that
    already exists is undone after the first test that uses the fixture. A fixture that sets
    a logger's level must be function-scoped.
    """
    levels = _snapshot_logger_levels()
    try:
        return (yield)
    finally:
        _restore_logger_levels(levels)


@pytest.fixture(autouse=True)
def aetherscan_isolated_env(request, tmp_path, monkeypatch):
    """Autouse: fresh singletons + tmp-path-scoped env for every test.

    Integration tests are exempt (marker `integration`): they exercise the real pipeline as a
    subprocess and must inherit the real AETHERSCAN_* environment, and their pytest parent
    process should never import TensorFlow.
    """
    if request.node.get_closest_marker("integration"):
        yield
        return

    data_path = tmp_path / "data"
    model_path = tmp_path / "models"
    output_path = tmp_path / "outputs"
    for sub in ("training", "testing", "inference"):
        (data_path / sub).mkdir(parents=True, exist_ok=True)
    model_path.mkdir(exist_ok=True)
    output_path.mkdir(exist_ok=True)

    monkeypatch.setenv("AETHERSCAN_DATA_PATH", str(data_path))
    monkeypatch.setenv("AETHERSCAN_MODEL_PATH", str(model_path))
    monkeypatch.setenv("AETHERSCAN_OUTPUT_PATH", str(output_path))
    # Keep unit tests from ever talking to Slack, whatever the host env holds.
    monkeypatch.delenv("SLACK_BOT_TOKEN", raising=False)
    monkeypatch.delenv("SLACK_CHANNEL", raising=False)

    # ResourceManager installs shutdown handlers; keep per-test instances from leaving
    # stale bound methods behind.
    original_handlers = {
        signum: signal.getsignal(signum)
        for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGUSR2)
    }
    original_stdout, original_stderr = sys.stdout, sys.stderr

    from aetherscan.config import init_config  # noqa: PLC0415

    _reset_all_singletons()
    init_config()

    yield

    _teardown_singletons()
    for signum, handler in original_handlers.items():
        signal.signal(signum, handler)
    sys.stdout, sys.stderr = original_stdout, original_stderr


# NOTE: come back to this later
@pytest.fixture
def make_background_npy(tmp_path):
    """Factory for tiny .npy background plates shaped like real training backgrounds.

    Returns a callable(filename, n_cadences=8, width_bin=512) -> Path that writes a positive
    float32 array of shape (n_cadences, 6, 16, width_bin) under the tmp data/training dir.
    """

    def _make(filename="backgrounds.npy", n_cadences=8, width_bin=512):
        rng = np.random.default_rng(11)
        # Chi-squared-ish positive noise, loosely resembling detected power spectra.
        plate = rng.chisquare(df=4, size=(n_cadences, 6, 16, width_bin)).astype(np.float32)
        path = tmp_path / "data" / "training" / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, plate)
        return path

    return _make


# NOTE: come back to this later
@pytest.fixture
def make_h5_observation(tmp_path):
    """Factory for tiny .h5 observation files matching the filterbank-style layout.

    Returns a callable(filename, n_chans=2048, time_bins=16, chunks=None, compression=None)
    -> Path that writes an .h5 with a 'data' dataset of shape (time_bins, 1, n_chans) plus
    fch1/foff/nchans attrs. chunks/compression pass through to create_dataset so tests can
    exercise chunked reads and codecs such as gzip or hdf5plugin.Bitshuffle().
    """
    import h5py  # noqa: PLC0415

    def _make(filename="obs.h5", n_chans=2048, time_bins=16, chunks=None, compression=None):
        rng = np.random.default_rng(7)
        data = rng.chisquare(df=4, size=(time_bins, 1, n_chans)).astype(np.float32)
        path = tmp_path / filename
        with h5py.File(path, "w") as hf:
            dset = hf.create_dataset("data", data=data, chunks=chunks, compression=compression)
            dset.attrs["fch1"] = 8421.386717353016
            dset.attrs["foff"] = -2.7939677238464355e-06
            dset.attrs["nchans"] = n_chans
        return path

    return _make


# NOTE: come back to this later
@pytest.fixture
def make_inference_csv(tmp_path):
    """Factory for tiny inference CSVs in the cadence-grouping layout.

    Returns a callable(filename, groups) -> Path. `groups` is a list of (key_dict, h5_paths)
    pairs; each h5 path becomes one row carrying the group's key columns. The h5-path column
    name is read from InferenceConfig.cadence_h5_path_col on the initialized singleton, and
    the default group keys mirror InferenceConfig.cadence_group_by_cols.
    """
    from aetherscan.config import get_config  # noqa: PLC0415

    def _make(filename="subset.csv", groups=None):
        if groups is None:
            groups = [
                (
                    {
                        "Target": "HIP110750",
                        "Session": "AGBT21B_999_31",
                        "Band": "L",
                        "Cadence ID": "0",
                        "Frequency": "1400",
                    },
                    [f"/data/obs_{i}.h5" for i in range(6)],
                )
            ]
        h5_col = get_config().inference.cadence_h5_path_col
        fieldnames = list(groups[0][0].keys()) + [h5_col]
        path = tmp_path / "data" / "inference" / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for key_dict, h5_paths in groups:
                for h5 in h5_paths:
                    writer.writerow({**key_dict, h5_col: h5})
        return path

    return _make
