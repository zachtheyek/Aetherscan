# NOTE: come back to this later

"""SNR→confidence monotonicity behavioral gate (cluster-only; issue #139 Gate 2).

The core scientific expectation for the trained VAE+RF: higher injected-signal SNR ⇒ higher
P(true). Aggregate metrics (ROC-AUC on a mixed-SNR val set) can miss a model that ignores
signal strength, so this test generates synthetic cadences at a few controlled SNRs with the
same injection code the training pipeline uses (`data_generation.create_true_single` with
`snr_range=0` pins the drawn SNR to `snr_base`), scores them in-process with the persisted
VAE encoder + Random Forest, and asserts the mean P(true) is non-decreasing in SNR within a
tolerance. The gate scores without the probability calibrator. Inference applies it when the
saved config marks it active.

Unlike the two end-to-end smokes this does not subprocess `aetherscan.main` — it drives the
generation and scoring seams directly (no config singleton, no DB). All TF/aetherscan imports
are deferred into the test body so collecting this module never pulls TensorFlow into the
pytest parent process.

Runs only on the cluster inside the NGC container:

    ./utils/run_container.sh python -m pytest tests/integration/test_model_behavior.py -q
"""

from __future__ import annotations

import json
import os
import random

import numpy as np
import pytest

pytestmark = [pytest.mark.integration, pytest.mark.gpu, pytest.mark.cluster]

_BACKGROUND_FILE = "real_filtered_LARGE_HIP110750.npy"  # first default train file
# Keep SNR levels fixed so every model is scored at the same signal strengths.
# TODO: These SNR levels reflect the pre-#372 training defaults (SNR 10–50). Retune the
# levels for the current 1–100 curriculum and revisit the tolerance and cadence count together.
# Tighten the tolerance when gating a production model.
_SNRS = (10.0, 20.0, 35.0, 50.0)
_CADENCES_PER_SNR = 32
# Allowed decrease in mean P(true) between consecutive SNR levels for a finite cadence sample.
_TOLERANCE = 0.05
_SEED = 139


def test_snr_confidence_monotonicity(cluster_paths, smoke_model, report_smoke):
    data_path, _, _ = cluster_paths
    tag, encoder_path, rf_path, config_path = smoke_model
    background_path = os.path.join(data_path, "training", _BACKGROUND_FILE)
    if not os.path.exists(background_path):
        pytest.skip(f"required cluster artifact missing: {background_path}")

    import joblib  # noqa: PLC0415
    import tensorflow as tf  # noqa: PLC0415

    from aetherscan.config import LEGACY_NORMALIZATION  # noqa: PLC0415
    from aetherscan.data_generation import create_true_single  # noqa: PLC0415
    from aetherscan.latent_variants import build_variant_features  # noqa: PLC0415
    from aetherscan.models import prepare_latent_features  # noqa: PLC0415

    # Seed synthetic cadence generation and the encoder's unused Sampling output.
    random.seed(_SEED)
    np.random.seed(_SEED)
    tf.random.set_seed(_SEED)

    # Load the persisted models the same way inference does (encoder inside strategy scope).
    strategy = tf.distribute.get_strategy()
    with strategy.scope():
        encoder = tf.keras.models.load_model(str(encoder_path))
    rf = joblib.load(rf_path)
    saved_config = json.loads(config_path.read_text())
    data_config = saved_config["data"]
    rf_config = saved_config.get("rf", {})
    variant = rf_config.get("latent_variant", "z")
    active_dims = rf_config.get("active_dims")

    # Background plates on disk are RAW width (4096); training downsamples them to the
    # model width BEFORE injection (load_train_data -> _downsample_worker), so this gate
    # must do the same — feeding raw-width cadences to the encoder is a shape error, and
    # injecting at raw width would exercise a geometry the model never saw (#298 fix:
    # this previously assumed an already-downsampled plate). The factor is derived from
    # the persisted encoder's own input width so the gate follows the model, not config.
    from skimage.transform import downscale_local_mean  # noqa: PLC0415

    plate = np.load(background_path, mmap_mode="r")
    _, num_observations, time_bins, width_bin = plate.shape
    model_width = int(encoder.input_shape[2])
    if width_bin % model_width != 0:
        pytest.skip(
            f"background width {width_bin} is not an integer multiple of the encoder "
            f"input width {model_width}; cannot downsample the plate for this gate"
        )
    factor = width_bin // model_width
    if factor > 1:
        # Downsample once up front (mirrors _downsample_worker's per-cadence
        # downscale_local_mean); the plate is a few GB raw, ~1/8 after this.
        plate = downscale_local_mean(np.asarray(plate), (1, 1, 1, factor)).astype(np.float32)
        width_bin = model_width

    mean_proba_true = []
    for snr in _SNRS:
        # snr_range=0.0 pins the per-cadence drawn SNR exactly to `snr` (the draw is
        # random.random() * snr_range + snr_base).
        cadences = np.stack(
            [
                create_true_single(
                    plate,
                    snr_base=snr,
                    snr_range=0.0,
                    width_bin=width_bin,
                    freq_resolution=data_config["freq_resolution"],
                    time_resolution=data_config["time_resolution"],
                    normalization=data_config.get("normalization", LEGACY_NORMALIZATION),
                )[0]
                for _ in range(_CADENCES_PER_SNR)
            ]
        ).astype(np.float32)

        # Mirror inference's deterministic screen: use z_mean for every latent variant.
        snippets = cadences.reshape(-1, time_bins, width_bin, 1)
        z_mean, z_log_var, _ = encoder(snippets, training=False)
        features = build_variant_features(
            variant,
            prepare_latent_features(z_mean.numpy(), num_observations, dtype=np.float32),
            prepare_latent_features(z_log_var.numpy(), num_observations, dtype=np.float32),
            num_observations,
            int(z_mean.shape[-1]),
            active_dims,
        )
        proba_true = rf.predict_proba(features)[:, 1]
        mean_proba_true.append(float(proba_true.mean()))

    curve = ", ".join(
        f"SNR {snr:g} -> {mean:.4f}" for snr, mean in zip(_SNRS, mean_proba_true, strict=True)
    )
    for i in range(1, len(_SNRS)):
        assert mean_proba_true[i] >= mean_proba_true[i - 1] - _TOLERANCE, (
            f"mean P(true) decreased with SNR beyond tolerance {_TOLERANCE}: "
            f"SNR {_SNRS[i - 1]:g} -> {mean_proba_true[i - 1]:.4f} vs "
            f"SNR {_SNRS[i]:g} -> {mean_proba_true[i]:.4f} (full curve: {curve})"
        )
    report_smoke(f"Model behavior passed. Model tag: {tag}. {curve}")
