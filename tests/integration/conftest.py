"""Shared fixtures for the cluster integration smokes.

Both smoke tests launch `python -m aetherscan.main ...` as a subprocess against the real
cluster environment; the repo root, the AETHERSCAN_* path resolution (env var or the cluster
defaults baked into utils/run_container.sh), and the PYTHONPATH-injected subprocess launcher
live here so the two tests can't drift apart.
"""

from __future__ import annotations

import json
import os
import re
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


def pytest_collection_modifyitems(items):
    """Run training before its consumers when all are selected by directory."""
    train_file = Path(__file__).with_name("test_train_smoke.py")
    for index, item in enumerate(items):
        if item.path == train_file:
            for consumer_index, consumer in enumerate(items[:index]):
                if consumer.path.parent == item.path.parent and consumer.path.name in (
                    "test_inference_smoke.py",
                    "test_model_behavior.py",
                ):
                    items.insert(consumer_index, items.pop(index))
                    break
            break


@pytest.fixture
def saved_run_display_tag():
    """Read this subprocess's resolved tag from its saved config and verify the filename."""

    def _read(stdout: str, output_path: str, command: str, prefix: str) -> str:
        match = re.search(rf"{command} configuration saved to (.+)$", stdout, re.MULTILINE)
        assert match, f"{command} config snapshot path missing from run output"
        config_path = Path(match.group(1))
        assert config_path.is_file(), f"missing config snapshot: {config_path}"
        tag = json.loads(config_path.read_text())["checkpoint"]["save_tag"]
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
        os.environ.get("AETHERSCAN_MODEL_PATH", "/datax/scratch/zachy/models/aetherscan"),
        os.environ.get("AETHERSCAN_OUTPUT_PATH", "/datax/scratch/zachy/outputs/aetherscan"),
    )


@pytest.fixture
def require_gpu():
    if shutil.which("nvidia-smi") is None:
        pytest.skip("requires a GPU host (nvidia-smi not found)")


@pytest.fixture
def smoke_model(cluster_paths, require_gpu):
    """Select the explicitly requested model or the newest complete test run."""
    _, model_path, output_path = map(Path, cluster_paths)
    override = os.environ.get("AETHERSCAN_SMOKE_MODEL_TAG")
    if override is None:
        candidates = sorted(
            (match[2], match[1])
            for path in model_path.glob("vae_encoder_test_*.keras")
            if (match := _SMOKE_ENCODER.fullmatch(path.name))
        )
        tags = [tag for _, tag in reversed(candidates)]
    else:
        tags = [override]

    for tag in tags:
        encoder = model_path / f"vae_encoder_{tag}.keras"
        forest = model_path / f"random_forest_{tag}.joblib"
        config = model_path / f"config_{tag}.json"
        if not config.is_file():
            config = output_path / config.name

        missing = [str(path) for path in (encoder, forest, config) if not path.is_file()]
        if not missing:
            return tag, encoder, forest, config
        if override is not None:
            pytest.fail(
                f"incomplete AETHERSCAN_SMOKE_MODEL_TAG={tag!r}: missing {', '.join(missing)}"
            )

    pytest.skip(
        f"no complete training-smoke bundle in {model_path}; on blpc3 run "
        "./utils/run_container.sh python -m pytest "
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
