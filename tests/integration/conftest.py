"""Shared fixtures for the cluster integration smokes.

The training, inference, and model behavior tests share cluster path and bundle handling.
Training and inference use the same subprocess launcher against the real cluster environment.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from socket import gethostname

import pytest

from aetherscan.display_tag import display_tag

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_SUBPROCESS_TIMEOUT_SECONDS = 7200
_SMOKE_ENCODER = re.compile(r"vae_encoder_(test_[A-Za-z0-9._-]+_(\d{8}_\d{6}))\.keras")
_INTEGRATION_DIR = Path(__file__).resolve().parent
_TRAIN_SMOKE_FILE = (_INTEGRATION_DIR / "test_train_smoke.py").resolve()
_SMOKE_ORDER = {
    _TRAIN_SMOKE_FILE: 0,
    (_INTEGRATION_DIR / "test_inference_smoke.py").resolve(): 1,
    (_INTEGRATION_DIR / "test_model_behavior.py").resolve(): 2,
    (_INTEGRATION_DIR / "test_seeding_determinism.py").resolve(): 3,
}
_TRAIN_SMOKE_TAG = pytest.StashKey[str | None]()  # None records a failed training smoke.
_DEFAULT_MODEL_PATH = "/datax/scratch/zachy/models/aetherscan"
_DEFAULT_OUTPUT_PATH = "/datax/scratch/zachy/outputs/aetherscan"


@pytest.hookimpl(wrapper=True)
def pytest_make_collect_report(collector):
    report = yield
    if (
        isinstance(collector, pytest.Module)
        and collector.path.resolve() == _TRAIN_SMOKE_FILE
        and report.passed
        and not report.result
        and not collector.config.getoption("keyword")
    ):
        raise pytest.UsageError(f"training smoke module collected no tests: {collector.path}")
    return report


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_collection_modifyitems(config, items):
    """Order the selected smokes after pytest applies its selection filters."""
    yield
    ordered_slots = []
    for index, item in enumerate(items):
        path = item.path.resolve()
        if path in _SMOKE_ORDER:
            ordered_slots.append((index, _SMOKE_ORDER[path], item))
        elif (config.rootpath / item.nodeid.split("::", 1)[0]).resolve() == _TRAIN_SMOKE_FILE:
            raise pytest.UsageError(f"could not order selected training smoke item: {item.nodeid}")

    ordered_items = sorted(ordered_slots, key=lambda slot: slot[1])
    for (index, _, _), (_, _, item) in zip(ordered_slots, ordered_items, strict=True):
        items[index] = item


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item):
    report = yield
    if report.failed and item.path.resolve() == _TRAIN_SMOKE_FILE:
        item.config.stash[_TRAIN_SMOKE_TAG] = None
    return report


def _read_config_snapshot(path: Path) -> dict | None:
    try:
        if not path.is_file():
            return None
        snapshot = json.loads(path.read_text())
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    return snapshot if isinstance(snapshot, dict) else None


@pytest.fixture
def saved_run_display_tag():
    """Read this subprocess's resolved tag from its saved config and verify the filename."""

    def _read(stdout: str, output_path: str, command: str, prefix: str) -> str:
        match = re.search(rf"{command} configuration saved to (.+)$", stdout, re.MULTILINE)
        assert match, f"{command} config snapshot path missing from run output"
        config_path = Path(match.group(1))
        snapshot = _read_config_snapshot(config_path)
        assert snapshot is not None, f"missing or unreadable config snapshot: {config_path}"
        tag = snapshot["checkpoint"]["save_tag"]
        # get_machine_name() uses this hostname too, but importing the DB pulls in TensorFlow.
        artifact_tag = display_tag(tag, gethostname())
        assert tag.startswith(f"{prefix}_") and artifact_tag != tag, f"invalid run tag: {tag!r}"
        assert config_path == Path(output_path) / f"config_{artifact_tag}.json"
        return artifact_tag

    return _read


# NOTE: come back to this later
@pytest.fixture
def cluster_paths():
    """(data_path, model_path, output_path) from AETHERSCAN_* env, falling back to the same
    cluster defaults utils/run_container.sh uses."""
    return (
        os.environ.get("AETHERSCAN_DATA_PATH", "/datax/scratch/zachy/data/aetherscan"),
        os.environ.get("AETHERSCAN_MODEL_PATH", _DEFAULT_MODEL_PATH),
        os.environ.get("AETHERSCAN_OUTPUT_PATH", _DEFAULT_OUTPUT_PATH),
    )


@pytest.fixture
def require_gpu():
    if shutil.which("nvidia-smi") is None:
        pytest.skip("requires a GPU host (nvidia-smi not found)")


@pytest.fixture
def report_smoke(request):
    terminal = request.config.pluginmanager.get_plugin("terminalreporter")

    def _report(message: str) -> None:
        if terminal is not None:
            terminal.write_line(f"\n{message}")

    return _report


def _smoke_bundle(tag: str, model_path: Path, config: Path) -> tuple[Path, Path, list[str]]:
    encoder = model_path / f"vae_encoder_{tag}.keras"
    forest = model_path / f"random_forest_{tag}.joblib"
    missing = [str(path) for path in (encoder, forest) if not path.is_file()]
    snapshot = _read_config_snapshot(config)
    if snapshot is None:
        missing.append(str(config))
    elif snapshot.get("rf", {}).get("calibration_active"):
        calibrator = model_path / f"rf_calibrator_{tag}.joblib"
        if not calibrator.is_file():
            missing.append(str(calibrator))
    return encoder, forest, missing


@pytest.fixture
def record_smoke_model(request, cluster_paths, report_smoke):
    """Validate and publish the bundle from this session's training smoke."""
    request.getfixturevalue("require_gpu")
    _, model_path, output_path = map(Path, cluster_paths)

    def _record(tag: str) -> None:
        _, _, missing = _smoke_bundle(tag, model_path, output_path / f"config_{tag}.json")
        assert not missing, (
            f"incomplete training-smoke bundle {tag!r}: missing or unreadable {', '.join(missing)}"
        )
        request.config.stash[_TRAIN_SMOKE_TAG] = tag
        report_smoke(f"Training smoke passed. Model tag: {tag}")

    return _record


@pytest.fixture
def smoke_model(request, cluster_paths, report_smoke):
    """Use this session's model, an override, or a complete bundle found on disk."""
    stash = request.config.stash
    session_tag = stash.get(_TRAIN_SMOKE_TAG, None)
    if _TRAIN_SMOKE_TAG in stash and session_tag is None:
        pytest.skip("this session's training smoke failed")
    request.getfixturevalue("require_gpu")

    _, model_path, output_path = map(Path, cluster_paths)
    override = os.environ.get("AETHERSCAN_SMOKE_MODEL_TAG") or None
    if session_tag is not None:
        reason = "trained by this pytest session"
        if override is not None:
            reason += f"; shadows AETHERSCAN_SMOKE_MODEL_TAG={override!r}"
        choices = [(session_tag, reason)]
    elif override is not None:
        choices = [(override, "requested by AETHERSCAN_SMOKE_MODEL_TAG")]
    else:
        host = gethostname()
        candidates = sorted(
            (
                (match[1] == display_tag(f"test_{match[2]}", host), match[2], match[1])
                for path in model_path.glob("vae_encoder_test_*.keras")
                if (match := _SMOKE_ENCODER.fullmatch(path.name))
            ),
            reverse=True,
        )
        choices = [
            (
                tag,
                "newest complete bundle on this machine"
                if local
                else "newest complete bundle from another machine",
            )
            for local, _, tag in candidates
        ]

    for tag, reason in choices:
        config_name = f"config_{tag}.json"
        config = output_path / config_name
        if session_tag is None and (model_path / config_name).is_file():
            config = model_path / config_name

        encoder, forest, missing = _smoke_bundle(tag, model_path, config)
        if not missing:
            report_smoke(f"Using model bundle {tag} ({reason})")
            return tag, encoder, forest, config
        if session_tag is not None or override is not None:
            pytest.fail(
                f"incomplete bundle {tag!r} ({reason}): missing or unreadable {', '.join(missing)}"
            )

    command_env = ""
    if model_path != Path(_DEFAULT_MODEL_PATH):
        command_env += f"AETHERSCAN_MODEL_PATH={shlex.quote(str(model_path))} "
    if output_path != Path(_DEFAULT_OUTPUT_PATH):
        command_env += f"AETHERSCAN_OUTPUT_PATH={shlex.quote(str(output_path))} "
    pytest.skip(
        f"no complete training-smoke bundle in {model_path}; on blpc3 run "
        f"{command_env}./utils/run_container.sh python -m pytest "
        "tests/integration/test_train_smoke.py -m 'gpu or cluster' -q"
    )


# NOTE: come back to this later
@pytest.fixture
def run_pipeline():
    """Launcher for `python -m aetherscan.main <args...>` from the repo root, with <repo>/src
    prepended to PYTHONPATH so the subprocess can `import aetherscan` both inside the NGC
    container and in a bare env. Returns the CompletedProcess (check=False — callers assert
    on returncode so failures surface the log tail, not a bare CalledProcessError)."""

    def _run(args: list[str]) -> subprocess.CompletedProcess:
        env = dict(os.environ)
        src = os.path.join(_REPO_ROOT, "src")
        env["PYTHONPATH"] = src + os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else src
        return subprocess.run(
            [sys.executable, "-m", "aetherscan.main", *args],
            cwd=_REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=_SUBPROCESS_TIMEOUT_SECONDS,
            check=False,
        )

    return _run
