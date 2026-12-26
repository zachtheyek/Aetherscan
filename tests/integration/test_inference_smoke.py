# NOTE: come back to this later

"""End-to-end CSV-inference smoke test (cluster-only, blpc3).

Runs subset CSV inference against a persisted smoke model as a subprocess of
`python -m aetherscan.main inference` and asserts a clean exit plus a config snapshot. The
subset CSV's raw .h5 files live under /datag (blpc3 only). Bind it explicitly:

    AETHERSCAN_EXTRA_BINDS=/datag ./utils/run_container.sh python -m pytest \
        tests/integration/test_inference_smoke.py -q

or rely on the resume path: preprocessing skips any cadence whose stamp .npy already exists.
Since #412 the default stamp cache is content-addressed ({data_path}/cache/stamps/
ed_<fingerprint12>/<sha12-of-ordered-h5-paths>.npy), shared across catalogs and runs with
the same ED config — so a fresh-tagged run resumes automatically off any prior
same-config run's stamps, whatever CSV produced them.
"""

from __future__ import annotations

import glob
import os

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.gpu, pytest.mark.cluster]

_CSV_NAME = "subset_test.csv"  # 2 complete 6-observation cadences


def test_inference_smoke(
    cluster_paths, run_pipeline, saved_run_display_tag, smoke_model, report_smoke
):
    data_path, _, output_path = cluster_paths
    model_tag, encoder, rf, saved_config = smoke_model
    csv_path = os.path.join(data_path, "inference", _CSV_NAME)
    if not os.path.exists(csv_path):
        pytest.skip(f"required cluster artifact missing: {csv_path}")

    # Raw .h5 reads need /datag; already-cached stamps make it optional — the
    # content-addressed default cache (#412) resumes same-ED-config stamps on its own,
    # regardless of which catalog produced them. Without /datag or any cached stamps
    # there is nothing to run against. (Coarse check: an ED-config mismatch between the
    # cached stamps and this run would still fail on the missing /datag — acceptable for
    # a cluster smoke.)
    if not os.path.exists("/datag") and not glob.glob(
        os.path.join(data_path, "cache", "stamps", "ed_*", "*.npy")
    ):
        pytest.skip("/datag not mounted and no cached stamps to resume from")

    proc = run_pipeline(
        [
            "inference",
            "--encoder-path",
            str(encoder),
            "--rf-path",
            str(rf),
            "--config-path",
            str(saved_config),
            "--inference-files",
            _CSV_NAME,
            "--save-tag",
            "inf",
            "--max-retries",
            "1",
        ]
    )

    tail = "\n".join(proc.stdout.splitlines()[-40:])
    assert proc.returncode == 0, f"inference smoke run failed; last output:\n{tail}"
    assert "Inference completed successfully!" in proc.stdout
    tag = saved_run_display_tag(proc.stdout, output_path, "Inference", "inf")

    # End-of-run benchmark report: pins the #203 _post_benchmark_report hook's real
    # db.flush -> render path end-to-end (output_path/plots/benchmark_report_{tag}.png).
    assert os.path.isfile(os.path.join(output_path, "plots", f"benchmark_report_{tag}.png"))
    report_smoke(f"Inference smoke passed. Model tag: {model_tag}. Run tag: {tag}")
