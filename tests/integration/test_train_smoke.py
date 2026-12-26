# NOTE: come back to this later

"""End-to-end training smoke test (cluster-only).

Runs the known-good blpc3 5-GPU smoke config from the repo runbook as a subprocess of
`python -m aetherscan.main train` and asserts the run exits cleanly with all final model
artifacts on disk. Batch/sample sizes here divide cleanly for exactly 5 replicas — this test
is sized for blpc3 (5x RTX PRO 6000). Run inside the NGC container:

    ./utils/run_container.sh python -m pytest tests/integration/test_train_smoke.py -s -q
"""

from __future__ import annotations

import os
from socket import gethostname

import pytest

from aetherscan.display_tag import display_tag
from aetherscan.run_state import run_state_path

pytestmark = [pytest.mark.integration, pytest.mark.gpu, pytest.mark.cluster]

# The known-good blpc3 smoke config: repo defaults are only divisible for 4 or 6 replicas, so
# the batch/sample geometry is overridden to divide for 5. Mirrored (as the subject under
# test) by _SMOKE_FLAGS_5_REPLICAS in tests/unit/test_cli_validation.py — keep in sync.
_SMOKE_FLAGS = [
    "--max-retries",
    "1",
    "--num-training-rounds",
    "2",
    "--epochs-per-round",
    "2",
    "--per-replica-batch-size",
    "4",
    "--per-replica-val-batch-size",
    "4",
    "--effective-batch-size",
    "20",
    "--num-samples-beta-vae",
    "200",
    "--num-samples-rf",
    "200",
    "--latent-viz-num-cadences-per-type",
    "5",
]


@pytest.mark.usefixtures("require_gpu")
def test_train_smoke(cluster_paths, run_pipeline, saved_run_display_tag):
    data_path, model_path, output_path = cluster_paths
    if not os.path.isdir(os.path.join(data_path, "training")):
        pytest.skip(f"training data not found under {data_path}")

    proc = run_pipeline(["train", "--save-tag", "test", *_SMOKE_FLAGS])

    tail = "\n".join(proc.stdout.splitlines()[-40:])
    assert proc.returncode == 0, f"train smoke run failed; last output:\n{tail}"
    assert "Training completed successfully!" in proc.stdout
    tag = saved_run_display_tag(proc.stdout, output_path, "Training", "test")

    # The snapshot supplies the tag above. Check the final models and the run-state manifest.
    for artifact in (
        f"vae_encoder_{tag}.keras",
        f"vae_decoder_{tag}.keras",
        f"random_forest_{tag}.joblib",
    ):
        assert os.path.isfile(os.path.join(model_path, artifact)), f"missing {artifact}"
    manifest = run_state_path(output_path, tag)
    assert os.path.isfile(manifest), f"missing run-state manifest: {manifest}"

    # End-of-run benchmark report: pins the #203 _post_benchmark_report hook's real
    # db.flush -> render path end-to-end (output_path/plots/benchmark_report_{tag}.png).
    assert os.path.isfile(os.path.join(output_path, "plots", f"benchmark_report_{tag}.png"))

    # Per-round checkpoints for both rounds.
    checkpoints = os.path.join(model_path, "checkpoints")
    for round_tag in ("round_01", "round_02"):
        artifact = f"vae_encoder_{display_tag(round_tag, gethostname())}.keras"
        assert os.path.isfile(os.path.join(checkpoints, artifact)), f"missing {artifact}"

    print(f"Training smoke passed. Model tag: {tag}")  # noqa: T201
