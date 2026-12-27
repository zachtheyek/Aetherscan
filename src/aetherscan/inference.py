"""
Inference orchestration for Aetherscan Pipeline
Implements distributed encoding of preprocessed cadence snippets and Random Forest candidate
classification. Supports distributed datasets, per-replica latent generation, and writing
predictions / latent vectors to the database for downstream analysis.
"""

from __future__ import annotations

import gc
import heapq
import itertools
import logging
import os
import time

import joblib
import numpy as np
import tensorflow as tf

from aetherscan.benchmark import stage_timer
from aetherscan.config import get_config
from aetherscan.db import get_db, get_machine_name
from aetherscan.display_tag import display_tag
from aetherscan.latent_variants import (
    apply_probability_calibrator,
    build_variant_features,
    sample_z_flat,
    variant_feature_count,
)
from aetherscan.models import RandomForestModel, prepare_latent_features
from aetherscan.seeding import (
    STREAM_INFERENCE_MC,
    STREAM_REFERENCE_CLOUD,
    derive_rng,
    seed_tensorflow,
)

logger = logging.getLogger(__name__)

# Quantile levels stored in each cadence's confidence summary (inference_cadences manifest)
_CONFIDENCE_QUANTILES = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)


class NonRetryableInferenceError(RuntimeError):
    """End a run without retrying when there are no inputs to attempt.

    The pass records permanent failures of individual inputs, continues scoring other
    inputs, and skips the failed inputs if a transient error triggers another pass in
    this invocation.
    """


class PermanentCadenceInferenceError(RuntimeError):
    """An on-disk input failure that is deterministic within the current invocation."""


class InferencePassError(RuntimeError):
    """Report unresolved input failures alongside the totals scored so far."""

    def __init__(
        self,
        permanent_failures: dict[str, str],
        transient_failures: dict[str, str],
        *,
        totals: dict[str, int] | None = None,
    ):
        self.has_transient_failures = bool(transient_failures)
        self.totals = totals
        lines = [
            f"Inference stage failed for {len(permanent_failures) + len(transient_failures)} cadence(s)."
        ]
        for label, failures in (
            ("Permanent", permanent_failures),
            ("Transient", transient_failures),
        ):
            if failures:
                reasons = ", ".join(
                    f"{path}: {reason}" for path, reason in sorted(failures.items())
                )
                lines.append(f"{label} failures: {reasons}")
        super().__init__("\n".join(lines))


def validate_stamp_frequency_count(
    stamp_frequencies_mhz: list[float] | None, n_file_rows: int, npy_path: str
) -> None:
    """Validate sidecar frequencies against the stamp file's original row count."""
    if stamp_frequencies_mhz is not None and len(stamp_frequencies_mhz) != n_file_rows:
        raise PermanentCadenceInferenceError(
            f"stamp_frequencies_mhz has {len(stamp_frequencies_mhz)} entries but "
            f"stamp file {npy_path} has {n_file_rows} rows"
        )


def summarize_confidences(proba_true: np.ndarray, threshold: float) -> dict:
    """
    Aggregate a cadence's P(true) vector into the JSON-serializable confidence summary
    stored on its inference_cadences manifest row.

    Returns {n, threshold, n_above_threshold, mean, min, max, quantiles} where quantiles maps
    'p01'/'p05'/.../'p99' to the corresponding quantile of proba_true. Keeping the summary in
    the manifest means run-level artifacts don't depend on the positives-only
    inference_results table. Raises ValueError on an empty vector (a cadence with zero
    snippets never reaches inference).
    """
    proba_true = np.asarray(proba_true, dtype=np.float64)
    if proba_true.size == 0:
        raise ValueError("summarize_confidences requires at least one confidence value")

    quantiles = np.quantile(proba_true, _CONFIDENCE_QUANTILES)
    return {
        "n": int(proba_true.size),
        "threshold": float(threshold),
        "n_above_threshold": int((proba_true > threshold).sum()),
        "mean": float(proba_true.mean()),
        "min": float(proba_true.min()),
        "max": float(proba_true.max()),
        "quantiles": {
            f"p{int(q * 100):02d}": float(v)
            for q, v in zip(_CONFIDENCE_QUANTILES, quantiles, strict=True)
        },
    }


# Final-partial-step bucket floor for _distributed_encode (#298 I2+I4): per-replica batch
# sizes are powers of two in [_MIN_ENCODE_BUCKET, inference.per_replica_batch_size], so the
# number of distinct traced shapes (and cuDNN autotune events) stays bounded across any
# catalog while tiny cadences never launch degenerate single-digit-row kernels.
_MIN_ENCODE_BUCKET = 16


def _batched_mc_scores(
    rf_model: RandomForestModel,
    calibrator: dict | None,
    variant: str,
    mean_flat: np.ndarray,
    logvar_flat: np.ndarray,
    num_observations: int,
    latent_dim: int,
    active_dims: list[int] | None,
    mc_draws: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Score `mc_draws` reparameterized draws with ONE stacked predict_proba call, returning
    scores of shape (mc_draws, n_rows) — row-for-row what the old per-draw loop produced
    (#298 I8). Correctness rests on three invariants: the draws are generated SEQUENTIALLY
    from `rng` first, so the #279 stream consumption order is byte-identical to the loop;
    sklearn's predict_proba consumes no numpy RNG and scores rows independently, so batch
    composition cannot change any row's probability; and the calibrator is elementwise
    (isotonic interpolation / per-row logistic). What changes is only the fixed per-call
    overhead — check_array + a 1000-tree joblib dispatch — paid once instead of mc_draws
    times (dispatch dominates at typical survivor counts). Bit-identity is pinned by a
    unit test at n_jobs=1 (threaded tree accumulation order is sklearn's own run-to-run
    nondeterminism, present in the old loop too).
    """
    draw_features = [
        build_variant_features(
            variant,
            sample_z_flat(mean_flat, logvar_flat, rng),
            logvar_flat,
            num_observations,
            latent_dim,
            active_dims,
        )
        for _ in range(mc_draws)
    ]
    stacked_features = np.vstack(draw_features)
    # Release the per-draw list before the forest runs: holding it across predict_proba
    # doubled the MC transient (mc_draws x n_rows x n_features, twice) for no reason —
    # the stacked copy is the only thing the predict needs (#301)
    del draw_features
    stacked_scores = apply_probability_calibrator(
        calibrator, rf_model.model.predict_proba(stacked_features)[:, 1]
    )
    return stacked_scores.reshape(mc_draws, -1)


class ReferenceCloudReservoir:
    """
    Order-independent bottom-k reservoir over the pass-1 rejects' posterior parameters
    (#282; reworked by #401): every offered row carries a caller-derived uniform random
    KEY — a pure function of (root seed, cadence catalog index, row position), see
    run_inference — and the reservoir keeps the `capacity` rows with the SMALLEST keys.
    Bottom-k of iid uniform keys is a uniform k-subset (the same distribution the old
    sequential algorithm R produced), but membership is now a pure function of the
    survey's content, independent of the order cadences complete in — the property
    completion-order consumption (#401) requires, and strictly stronger than the old
    scheme, whose sample was depth-invariant only because consumption was forced into
    catalog order. The sample stays deliberately survey-representative, NOT
    near-threshold (that would bias the cloud toward the boundary and make every
    candidate look ordinary); the MC scoring cost at finalize is fixed
    (capacity x mc_draws) regardless of survey size.

    Steady-state offer() cost is ~O(n) per batch for the key prefilter plus O(log k) per
    accepted row (expected accepts decay as capacity/seen). arrays() returns rows sorted
    by key, so the persisted cloud is byte-identical across arrival orders too. An exact
    float64 key collision (~n^2 / 2^53) is the one residual order sensitivity — it could
    swap that single row pair's membership, never the distribution.
    """

    def __init__(self, capacity: int):
        self.capacity = int(capacity)
        self.seen = 0
        # One offer() call per cadence-with-rejects: persisted as n_contributing_cadences
        # so downstream OOD consumers can detect a survey-unrepresentative cloud (a
        # failed-then-retried pass rebuilds the reservoir from only the final attempt)
        self.cadences_offered = 0
        # Max-heap via negated keys; the monotonic counter breaks exact key ties without
        # ever comparing the payload arrays
        self._heap: list[tuple[float, int, np.ndarray, np.ndarray, float]] = []
        self._tiebreak = itertools.count()

    def offer(
        self,
        keys: np.ndarray,
        mean_flat: np.ndarray,
        log_var_flat: np.ndarray,
        screening_probas: np.ndarray,
    ) -> None:
        if self.capacity <= 0:
            return
        keys = np.asarray(keys, dtype=np.float64)
        n_rows = len(mean_flat)
        self.seen += n_rows
        self.cadences_offered += 1

        # Vectorized prefilter: only rows that beat the current k-th smallest key can
        # enter. Ascending-key processing lets the loop stop at the first non-qualifier.
        if len(self._heap) >= self.capacity:
            candidate_idx = np.nonzero(keys < -self._heap[0][0])[0]
        else:
            candidate_idx = np.arange(n_rows)
        candidate_idx = candidate_idx[np.argsort(keys[candidate_idx], kind="stable")]

        for i in candidate_idx:
            row = int(i)
            item = (
                -float(keys[row]),
                next(self._tiebreak),
                np.array(mean_flat[row]),
                np.array(log_var_flat[row]),
                float(screening_probas[row]),
            )
            if len(self._heap) < self.capacity:
                heapq.heappush(self._heap, item)
            elif float(keys[row]) < -self._heap[0][0]:
                heapq.heapreplace(self._heap, item)
            else:
                break  # keys ascend from here on — nothing later can qualify

    def arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self._heap:
            empty = np.empty((0, 0), dtype=np.float32)
            return empty, empty, np.empty(0, dtype=np.float32)
        ordered = sorted(self._heap, key=lambda item: -item[0])
        return (
            np.stack([item[2] for item in ordered]),
            np.stack([item[3] for item in ordered]),
            np.asarray([item[4] for item in ordered], dtype=np.float32),
        )


def _derive_encode_model(encoder):
    """Encode-only view of the VAE encoder (#301): inference consumes z_mean/z_log_var and
    discards the sampled z, but the Sampling layer's tf.random draw is a STATEFUL op that
    graph pruning must retain — it executed per step per replica for nothing. Slicing the
    functional encoder's first two outputs excludes the sampling branch from the traced
    graph (the z_mean/z_log_var tensors are the same graph nodes, so outputs are unchanged).

    Must be called inside strategy.scope() (its Model wraps the encoder's mirrored
    variables). Returns the full encoder unchanged as a graceful fallback when the submodel
    can't be built.

    Shape contract the traced encode step relies on: the encoder is
    keras.Model(inputs, [z_mean, z_log_var, z]) (vae.py — 3 heads). The guard checks the
    SOURCE encoder's head COUNT (not the derived model's, which is always <= 2 by
    construction, #305 pass-2 note): a future encoder that adds or drops a head falls back
    loudly instead of the [:2] slice silently taking the wrong two tensors. A head REORDER
    at the same count is still vae.py's construction contract (unguardable by shape alone).
    """
    import tensorflow as tf  # noqa: PLC0415  (module already imports it; local keeps the helper self-contained)

    try:
        if len(encoder.outputs) != 3:
            raise ValueError(
                f"encoder has {len(encoder.outputs)} outputs, expected 3 "
                f"(z_mean, z_log_var, z); refusing to build a potentially mis-sliced "
                f"encode submodel"
            )
        return tf.keras.Model(encoder.inputs, encoder.outputs[:2])
    except Exception as e:
        logger.warning(
            f"Encode-only submodel derivation failed ({e}); using the full encoder "
            f"(the discarded sampling op will run per step)"
        )
        return encoder


class InferencePipeline:
    """Inference pipeline"""

    def __init__(self, strategy: tf.distribute.Strategy = None):
        """
        Initialize the inference pipeline with an optional tf.distribute strategy (defaults to
        the current strategy, i.e. no-op for single-device).
        """
        self.config = get_config()
        if self.config is None:
            raise ValueError("get_config() returned None")

        self.db = get_db()
        if self.db is None:
            raise ValueError("get_db() returned None")
        self.start_time = time.time()

        # Reproducibility (#279): inference used to be entirely unseeded — the encoder's
        # Sampling layer drew fresh entropy every run, so the same encoder + RF + stamps
        # could yield a different candidate set on every run. Seed TF's global RNG from the
        # shared root seed (sub-key 1 = the inference stream; training uses 0) and honor
        # tf_deterministic_ops on this path too. run_inference re-seeds per cadence.
        applied_tf_seed = seed_tensorflow(
            self.config.reproducibility.seed,
            self.config.reproducibility.tf_deterministic_ops,
            1,
        )
        if applied_tf_seed is not None:
            logger.info(
                f"Seeded TF global RNG from root seed {self.config.reproducibility.seed} "
                f"(derived inference stream seed {applied_tf_seed})"
            )

        # Set distributed strategy
        self.strategy = strategy or tf.distribute.get_strategy()
        self.num_replicas = self.strategy.num_replicas_in_sync

        # Initialize models
        self.init_models(
            encoder_path=self.config.inference.encoder_path, rf_path=self.config.inference.rf_path
        )

        self.latent_dim = self.config.beta_vae.latent_dim
        self.num_observations = self.config.data.num_observations

        self.per_replica_inf_batch_size = self.config.inference.per_replica_batch_size
        self.threshold = self.config.inference.classification_threshold
        self.screening_threshold = self.config.inference.screening_threshold
        self.mc_draws = self.config.inference.mc_draws

        # Reference cloud (#282): a seeded uniform reservoir over the pass-1 REJECTS across
        # the whole run — MC-scored once at finalize so the candidate uncertainty plot
        # compares candidates against the survey, not against other candidates. Selection
        # keys are derived per cadence at offer time (#401), so no reservoir-level rng.
        self._reference_reservoir = ReferenceCloudReservoir(
            capacity=self.config.inference.reference_cloud_size
        )

        # Lazily-built tf.function for the distributed encode step, cached so repeated
        # run_inference calls (one per cadence in the streaming loop) reuse one trace
        # instead of accumulating a new concrete function per cadence
        self._encode_step = None

    # NOTE: HuggingFace Hub model loading is handled upstream: when no local artifact paths
    # are given, hf_hub.resolve_inference_artifacts() (called from main()) downloads the
    # revision-pinned artifacts and routes their cache paths into config.inference, so the
    # paths received here are always local files
    def init_models(self, encoder_path: str, rf_path: str):
        """Load the VAE encoder (inside strategy.scope) and the Random Forest classifier from disk."""
        if not os.path.exists(encoder_path):
            raise FileNotFoundError(f"Encoder not found at {encoder_path}")
        if not os.path.exists(rf_path):
            raise FileNotFoundError(f"Random Forest not found at {rf_path}")

        try:
            # Load encoder within strategy scope
            # NOTE: per-layer dtype policies are baked into the saved .keras file, so an
            # encoder trained with beta_vae.mixed_precision infers in bf16 automatically
            # (z_mean/z_log_var/Sampling stay fp32 islands) — no global policy call here.
            logger.info(f"Loading encoder from {encoder_path} within strategy scope")
            with self.strategy.scope():
                self.encoder = tf.keras.models.load_model(encoder_path)
                # Encode-only view (#301): inference consumes z_mean/z_log_var and
                # discards the sampled z, but the Sampling layer's tf.random draw is a
                # STATEFUL op that graph pruning must retain — it executed per step per
                # replica for nothing. Slicing the functional model's first two outputs
                # excludes the sampling branch from the traced graph entirely; z_mean /
                # z_log_var tensors are the same graph nodes, so outputs are unchanged.
                self._encode_model = _derive_encode_model(self.encoder)
            logger.info("Encoder loaded successfully")
        except Exception as e:
            logger.error(f"Error loading encoder: {e}")
            raise  # Re-raise to propagate error

        try:
            # Load Random Forest
            logger.info(f"Loading Random Forest from {rf_path}")
            self.rf_model = RandomForestModel()
            self.rf_model.load(rf_path)
            logger.info("Random Forest loaded successfully")

        except Exception as e:
            logger.error(f"Error loading Random Forest: {e}")
            raise  # Re-raise to propagate error

        self._check_rf_feature_layout()

        # Probability calibrator (#282): the saved training config records whether one is
        # active; applying it identically at inference is mandatory (an unapplied calibrator
        # is a silent train/serve mismatch), so a missing artifact is a hard error
        self.calibrator = None
        if self.config.rf.calibration_active:
            calibrator_path = os.path.join(
                os.path.dirname(rf_path),
                os.path.basename(rf_path).replace("random_forest", "rf_calibrator"),
            )
            if not os.path.exists(calibrator_path):
                raise FileNotFoundError(
                    f"config records an active probability calibrator "
                    f"({self.config.rf.calibration_method}) but {calibrator_path} does not "
                    "exist — refusing to score uncalibrated (train/serve mismatch)"
                )
            self.calibrator = joblib.load(calibrator_path)
            logger.info(
                f"Loaded probability calibrator ({self.calibrator['method']}) from "
                f"{calibrator_path}"
            )
        logger.info(
            f"Inference feature layout: latent_variant='{self.config.rf.latent_variant}', "
            f"active_dims={self.config.rf.active_dims}"
        )

    def _check_rf_feature_layout(self) -> None:
        """#282/#318 hardening: fail loud when the loaded forest disagrees with the latent
        representation the config declares, via three checks of increasing specificity. Each
        no-ops when the signal it needs is absent, so together they get progressively stricter as
        the forest carries more self-description — never false-tripping on an older artifact.

        1. Feature COUNT — ``variant_feature_count(config.rf.latent_variant, …)`` vs the forest's
           ``n_features_in_``. Catches DIFFERENT-width mismatches (e.g. a z_mean=48 config against
           a z_mean_logvar=96 forest) at model-load time: a clearer, earlier failure than sklearn's
           own predict-time count check, and the only signal available for a forest that does not
           self-describe its variant. No-ops on a forest without ``n_features_in_``.

        2. Variant IDENTITY — the forest's ``aetherscan_latent_variant_`` stamp (written at train
           time, #318) vs ``config.rf.latent_variant``. This is the check the count test CANNOT
           make: several variants are the SAME width (z / z_mean / z_aug are all
           num_observations*latent_dim), so a config↔weights mix among them passes both the count
           check above AND sklearn's predict-time check, and inference would silently score the
           wrong representation. No-ops on a forest with no ``aetherscan_latent_variant_`` stamp
           (including the released v1.0.0 weights) — exactly as (1) no-ops without ``n_features_in_``.

        3. Active-dims IDENTITY — the forest's ``aetherscan_active_dims_`` stamp vs
           ``config.rf.active_dims``, checked ONLY for ``z_mean_logvar_active`` (the one variant
           whose feature COLUMNS are selected by active-dim index). Two equal-LENGTH active-dim
           sets (e.g. ``[0,1,2]`` vs ``[5,6,7]``) pass checks (1) and (2) yet score different
           log_var columns; this closes that residual hole. No-ops on any other variant and on a
           forest with no ``aetherscan_active_dims_`` stamp.

        The sanctioned HF path always ships the winner RF with its own config, so none of these
        fire there; they guard --config-path/--rf-path pairings from different runs, or a
        hand-edited config.
        """
        expected_features = variant_feature_count(
            self.config.rf.latent_variant,
            self.config.data.num_observations,
            self.config.beta_vae.latent_dim,
            self.config.rf.active_dims,
        )
        actual_features = getattr(self.rf_model.model, "n_features_in_", None)
        if actual_features is not None and actual_features != expected_features:
            raise ValueError(
                f"RF feature-count mismatch: the loaded forest expects {actual_features} "
                f"features, but the config declares latent_variant="
                f"'{self.config.rf.latent_variant}' (active_dims={self.config.rf.active_dims}) "
                f"→ {expected_features} features. The config and RF weights are from different "
                "runs, or the config was hand-edited — refusing to score the wrong "
                "latent representation."
            )

        declared_variant = self.config.rf.latent_variant
        recorded_variant = getattr(self.rf_model.model, "aetherscan_latent_variant_", None)
        if recorded_variant is not None and recorded_variant != declared_variant:
            raise ValueError(
                f"RF latent-variant mismatch: the loaded forest was trained on latent_variant="
                f"'{recorded_variant}', but the config declares '{declared_variant}'. These "
                "variants can share the same feature width (z / z_mean / z_aug are all "
                "num_observations*latent_dim), so the feature-count check above cannot catch this "
                "— refusing to score the wrong latent representation. The config and RF weights "
                "are from different runs, or the config was hand-edited."
            )

        # z_mean_logvar_active selects its log_var COLUMNS by active-dim index via
        # _active_logvar_columns, which SORTS — so the columns are a function of the active-dim SET,
        # not its order. Two equal-length sets share a feature count and pass checks 1-2 yet score
        # different columns; compare as sets (sorted) so a reordered-but-equivalent config doesn't
        # false-trip.
        recorded_active_dims = getattr(self.rf_model.model, "aetherscan_active_dims_", None)
        if (
            recorded_active_dims is not None
            and declared_variant == "z_mean_logvar_active"
            and sorted(recorded_active_dims) != sorted(self.config.rf.active_dims or [])
        ):
            raise ValueError(
                f"RF active-dims mismatch for latent_variant='z_mean_logvar_active': the loaded "
                f"forest was trained on active_dims={list(recorded_active_dims)}, but the config "
                f"declares {list(self.config.rf.active_dims or [])}. This variant selects log_var columns "
                "by active-dim index, so two equal-length sets pass the feature-count check yet "
                "score different columns — refusing to score the wrong latent representation."
            )

    def run_inference(
        self,
        data: np.ndarray,
        npy_path: str,
        target: str | None = None,
        session: str | None = None,
        cadence_id: int | None = None,
        band: str | None = None,
        frequency_mhz: float | None = None,
        stamp_frequencies_mhz: list[float] | None = None,
        timestamp_observed: float | None = None,
        h5_path: str | None = None,
        seed_key: int | None = None,
        *,
        snippet_indices: np.ndarray | None = None,
        n_file_rows: int | None = None,
        write_buffer: list[tuple[str, tuple]] | None = None,
    ) -> dict:
        """
        Run inference on preprocessed cadence snippets (shape (n, 6, 16, 512)) sourced from
        npy_path, and return {n_cadence_snippets, n_processed, n_candidates, proba_true,
        predictions, snippet_indices, latents}. proba_true is the per-snippet P(true) vector,
        predictions the thresholded 0/1 array, and latents the per-observation array of shape
        (n * num_observations, latent_dim) — callers use them for the per-cadence manifest
        summary and the visualization suite, then drop them (they are per-cadence transients,
        never accumulated catalog-wide).

        Encodes each snippet through the VAE encoder under the distribution strategy, then runs
        the Random Forest classifier on the latents and writes positive predictions to the
        database or stages them in write_buffer for the cadence transaction (along with the
        latent vector and observational provenance: target, session,
        cadence_id, band, frequency, timestamp_observed, h5_path — typically derived by
        preprocessing.derive_cadence_provenance from the cadence's metadata JSON).
        snippet_indices maps scoring positions to original .npy rows, and n_file_rows is the
        full stamp file's row count. Both default to the identity mapping for unfiltered data.
        stamp_frequencies_mhz, when given, is indexed by original row and takes precedence
        over the scalar frequency_mhz.

        Safe to call repeatedly on one pipeline instance (the per-cadence streaming loop does):
        models stay loaded, and per-call dataset state is released in the finally block. The
        session is cleared by main._run_streaming_csv_inference or
        main._run_legacy_test_files_inference when the pass ends.
        """
        # Sanity check
        if not self.encoder or not self.rf_model:
            raise RuntimeError("Encoder and/or Random Forest not initialized")

        # Reproducibility (#279): re-seed TF per cadence when the caller provides a stable
        # key (the streaming loop passes the catalog cadence index), so a cadence's sampled
        # latents depend only on (root seed, cadence) — reproducible even when the catalog
        # is subset or a run resumes partway
        if seed_key is not None:
            seed_tensorflow(self.config.reproducibility.seed, False, 1, seed_key)

        try:
            n_samples = data.shape[0]
            # Sanity check: verify there's at least one sample to run inference on
            if n_samples == 0:
                raise PermanentCadenceInferenceError(
                    f"Not enough samples (0) to run inference for {npy_path}"
                )
            logger.info(f"Running inference on {n_samples} cadence snippets from {npy_path}")

            if snippet_indices is None:
                snippet_indices = np.arange(n_samples)
            if snippet_indices.shape != (n_samples,):
                raise PermanentCadenceInferenceError(
                    f"Expected one original stamp index per loaded snippet in {npy_path}"
                )
            if n_file_rows is None:
                n_file_rows = n_samples
            if snippet_indices.min() < 0 or snippet_indices.max() >= n_file_rows:
                raise PermanentCadenceInferenceError(
                    f"Original stamp indices must be in [0, {n_file_rows}) for {npy_path}"
                )
            if np.unique(snippet_indices).size != n_samples:
                raise PermanentCadenceInferenceError(
                    f"Duplicate original stamp indices for {npy_path}"
                )
            validate_stamp_frequency_count(stamp_frequencies_mhz, n_file_rows, npy_path)

            # Encode directly from numpy slices (#298 I2+I4): no per-cadence tf.data
            # dataset build / distribute / iter() churn, no full-array pad copy — see
            # _distributed_encode for the bucketed batch geometry and padding semantics.
            # Only the real snippets' latent rows come back (padding never leaves encode).
            with stage_timer("encode"):
                z_mean, z_log_var = self._distributed_encode(data)

            # NOTE: no gc.collect() here — `data` is still referenced by the caller
            # (main._infer_cadence holds cadence_data until after run_inference returns),
            # so a full collection frees nothing material and each one costs ~0.3 s with
            # TF's object graph loaded while holding the GIL against the prefetch thread
            # (#298 I7). The finally-block collect below is the one per-call collection
            # point.
            del data

            # Two-pass cascade (#282). Pass 1 scores EVERY snippet deterministically
            # (features per the saved config's winning variant, z_mean in the lead slot)
            # against the permissive screening threshold; pass 2 re-scores the survivors
            # with mc_draws seeded reparameterized draws and REPLACES their score with the
            # MC mean, which carries the science threshold. Not two ANDed criteria — pass 1
            # only exists to say "definitely not a candidate" cheaply.
            logger.info("Running Random Forest classification (two-pass cascade)")
            with stage_timer("rf"):
                variant = self.config.rf.latent_variant
                active_dims = self.config.rf.active_dims
                latent_dim = self.latent_dim
                num_observations = self.num_observations
                # float32 here (not the training default float64): inference never runs the
                # Active-Units .var() gate (active_dims comes from the saved config), and every
                # downstream consumer — build_variant_features, sample_z_flat, the reference
                # reservoir, predict_proba — casts to float32 anyway, so this is byte-identical
                # while skipping two full-matrix float64 widenings per cadence on the RF stage
                # that runs on the main thread while the GPUs are idle.
                mean_flat = prepare_latent_features(z_mean, num_observations, dtype=np.float32)
                logvar_flat = prepare_latent_features(z_log_var, num_observations, dtype=np.float32)

                pass1_features = build_variant_features(
                    variant, mean_flat, logvar_flat, num_observations, latent_dim, active_dims
                )
                screening_probas = apply_probability_calibrator(
                    self.calibrator, self.rf_model.model.predict_proba(pass1_features)[:, 1]
                ).astype(np.float32)
                survivors = screening_probas > self.screening_threshold

                # Pass 2: seeded MC over the survivors. Draws are keyed on (root seed,
                # cadence seed_key), so a cadence's MC statistics are independent of the
                # rest of the catalog. Spread is computed on the SAME (calibrated when
                # active) scale as the plotted probabilities — documented choice.
                mc_mean = np.full(n_samples, np.nan, dtype=np.float32)
                mc_std = np.full(n_samples, np.nan, dtype=np.float32)
                survivor_idx = np.nonzero(survivors)[0]
                if len(survivor_idx):
                    # None gets the BARE stream key, a real cadence index its own sub-key.
                    # NOTE: SeedSequence treats a trailing 0 entropy word as an identity,
                    # so the keyless (root, id) stream IS catalog cadence 0's
                    # (root, id, 0) — benign here because the keyless legacy path and the
                    # streaming path never feed one run's results, but do not rely on
                    # these streams being distinct (the reservoir keys below avoid the
                    # same trap explicitly)
                    mc_key = (
                        (STREAM_INFERENCE_MC,)
                        if seed_key is None
                        else (STREAM_INFERENCE_MC, seed_key)
                    )
                    mc_rng = derive_rng(self.config.reproducibility.seed, *mc_key)
                    # NOTE: Draws follow scoring positions after validity filtering.
                    # The original stamp rows are used for provenance. #449 re-keys by content.
                    draw_scores = _batched_mc_scores(
                        self.rf_model,
                        self.calibrator,
                        variant,
                        mean_flat[survivor_idx],
                        logvar_flat[survivor_idx],
                        num_observations,
                        latent_dim,
                        active_dims,
                        self.mc_draws,
                        mc_rng,
                    )
                    mc_mean[survivor_idx] = draw_scores.mean(axis=0)
                    mc_std[survivor_idx] = draw_scores.std(axis=0)
                    del draw_scores

                # Final score: MC mean for survivors, the pass-1 score otherwise; the
                # science threshold applies to the final score. Confidence of a NEGATIVE is
                # 1 - final score on the DEPLOYED (calibrated when active) scale — a
                # deliberate semantic choice: the old probas[:, 0] equalled 1 - p only on
                # the raw scale, and a calibrator fit on the positive marginal does not
                # commute with the complement (1 - cal(p1) != cal(p0) in general). All
                # persisted/reported probabilities live on one scale this way.
                proba_true = np.where(survivors, np.nan_to_num(mc_mean), screening_probas)
                predictions = (proba_true > self.threshold).astype(int)
                confidence_scores = np.where(predictions, proba_true, 1.0 - proba_true)

                # Reference cloud: feed the pass-1 rejects to the bottom-k reservoir.
                # Selection keys (#401) are a pure function of (root seed, cadence
                # seed_key, snippet position) — every snippet owns a key whatever order
                # cadences complete in, so reservoir membership is arrival-order-free.
                # Sub-key layout: cadences use (STREAM_REFERENCE_CLOUD, 2, seed_key);
                # the keyless legacy path uses (STREAM_REFERENCE_CLOUD, 3), NOT
                # (STREAM_REFERENCE_CLOUD, 2) — SeedSequence treats a trailing 0 entropy
                # word as an identity, so (S, 2) would be the SAME stream as catalog
                # cadence 0's (S, 2, 0) and a caller mixing both derivations in one
                # pipeline would offer duplicate keys (which the strict-< bottom-k can
                # never both admit). (S, 3) collides with nothing: no cadence stream has
                # 3 in that slot. Both stay disjoint from the finalize-time MC stream
                # (STREAM_REFERENCE_CLOUD, 1).
                # NOTE: Reservoir keys follow scoring positions after validity filtering.
                # The original stamp rows are used for provenance. #449 re-keys by content.
                reject_idx = np.nonzero(~survivors)[0]
                if len(reject_idx):
                    key_stream = (
                        (STREAM_REFERENCE_CLOUD, 3)
                        if seed_key is None
                        else (STREAM_REFERENCE_CLOUD, 2, seed_key)
                    )
                    snippet_keys = derive_rng(self.config.reproducibility.seed, *key_stream).random(
                        n_samples
                    )
                    self._reference_reservoir.offer(
                        snippet_keys[reject_idx],
                        mean_flat[reject_idx],
                        logvar_flat[reject_idx],
                        screening_probas[reject_idx],
                    )

                # The per-observation z_mean rows are the latents consumers see (candidate
                # provenance vectors + the viz collector) — deterministic, reproducible
                latents = z_mean

            # Write results to database
            with stage_timer("db_write"):
                n_candidates = self._write_inference_results(
                    npy_path=npy_path,
                    snippet_indices=snippet_indices,
                    predictions=predictions,
                    confidence_scores=confidence_scores,
                    latents=latents,
                    screening_probas=screening_probas,
                    mc_mean=mc_mean,
                    mc_std=mc_std,
                    target=target,
                    session=session,
                    cadence_id=cadence_id,
                    band=band,
                    frequency_mhz=frequency_mhz,
                    stamp_frequencies_mhz=stamp_frequencies_mhz,
                    timestamp_observed=timestamp_observed,
                    h5_path=h5_path,
                    write_buffer=write_buffer,
                )

        except Exception as e:
            logger.error(f"Error in run_inference(): {e}")
            raise  # Re-raise to propagate error

        finally:
            # One full collection per call (#298 I7 kept exactly this one) — clears any
            # cyclic debris from the encode/cascade path. tf.keras.backend.clear_session()
            # is intentionally NOT called here: the streaming loop reuses this pipeline's
            # loaded models across cadences; the caller clears the session once when the
            # whole run is done.
            gc.collect()

        return {
            "n_cadence_snippets": n_samples,
            "n_processed": n_samples,
            "n_candidates": n_candidates,
            "proba_true": proba_true,
            "predictions": predictions,
            "snippet_indices": snippet_indices,
            "latents": latents,
            "screening_probas": screening_probas,
            "mc_mean": mc_mean,
            "mc_std": mc_std,
        }

    @staticmethod
    def _encode_bucket(remaining: int, num_replicas: int, max_bucket: int) -> int:
        """
        Per-replica batch size for a final partial encode step: the smallest power of two
        (floor _MIN_ENCODE_BUCKET, cap max_bucket) covering ceil(remaining / num_replicas).

        Bucketing bounds two costs at once: padding waste (always under one bucketed global
        batch per cadence — the old pad-to-full-global policy encoded a 100-stamp cadence
        as 10,240 rows) and the number of distinct traced shapes / cuDNN autotune events
        (at most len({16, 32, ..., max_bucket}) per run, however heterogeneous the catalog).
        """
        need = -(-remaining // num_replicas)  # ceil div
        bucket = _MIN_ENCODE_BUCKET
        while bucket < need and bucket < max_bucket:
            bucket *= 2
        return min(bucket, max_bucket)

    def _distributed_encode(self, data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Encode `data` (n_samples, num_obs, time_bins, width) into pre-allocated
        (n_samples * num_observations, latent_dim) arrays of z_mean and z_log_var — the
        DETERMINISTIC posterior parameters (#282: pass 1 scores on z_mean-based features;
        pass-2 MC draws are reparameterized in numpy from these, seeded per cadence, so no
        stochastic z ever crosses the GPU boundary).

        Feeds the replicas directly from numpy slices via
        experimental_distribute_values_from_function (#298 I2 option (b)): no tf.data
        dataset, no per-cadence distribute/iter() rebuild (measured ~9.1 s per iter() on a
        5-GPU distributed dataset), no per-element generator crossings, and no full-array
        pad copy. Full steps run at per_replica_batch_size; the final partial step drops to
        a bucketed size (_encode_bucket) with its tail padded by cycling rows from the
        cadence start — padded outputs never leave this function (only real rows are
        written to the output arrays). Batch-shape changes can flip cuDNN algorithm
        selection, so kept-row latents may differ from the tf.data path in low bits —
        same science, gated on candidate-set + mc_mean/mc_std equality in the on-cluster
        A/B (#298). Per-replica results are gathered via experimental_local_results +
        np.concatenate (cheaper than an NCCL gather for the small latent payload).
        """
        n_samples = len(data)
        num_replicas = self.num_replicas
        max_bucket = self.per_replica_inf_batch_size

        # Pre-allocate output arrays
        # Use np.empty() instead of np.zeros() so problematic latent values don't fail silently
        z_mean_out = np.empty((n_samples * self.num_observations, self.latent_dim), np.float32)
        z_log_var_out = np.empty_like(z_mean_out)

        if self._encode_step is None:
            # Cache dimensions for tf.function
            time_bins = self.config.data.time_bins
            width_bin = self.config.data.width_bin // self.config.data.downsample_factor
            # The encode-only submodel when init_models derived one (#301: skips the
            # discarded sampling draw); a bare stub/full encoder still works — the first
            # two outputs are z_mean/z_log_var either way
            encode_model = getattr(self, "_encode_model", None) or self.encoder

            @tf.function
            def encode_step(batch_data):
                def encode_fn(data):
                    """Per-replica encoding step"""
                    # Reshape for encoder: (batch, 6, 16, 512) -> (batch * 6, 16, 512, 1)
                    reshaped = tf.reshape(data, [-1, time_bins, width_bin, 1])
                    outputs = encode_model(reshaped, training=False)
                    return outputs[0], outputs[1]  # z_mean, z_log_var

                # Run encoding on all replicas
                return self.strategy.run(encode_fn, args=(batch_data,))

            self._encode_step = encode_step

        encode_step = self._encode_step

        def _harvest(entry) -> None:
            # Extract results from each replica and concatenate (cheaper than an NCCL
            # gather for the small latent payload). The .numpy() calls block until the
            # step's kernels finish — which, in the pipelined loop below, overlaps the
            # NEXT step's device work instead of serializing against it.
            per_replica_mean, per_replica_log_var, out_rows, write_idx = entry
            batch_mean = np.concatenate(
                [r.numpy() for r in self.strategy.experimental_local_results(per_replica_mean)],
                axis=0,
            )
            batch_log_var = np.concatenate(
                [r.numpy() for r in self.strategy.experimental_local_results(per_replica_log_var)],
                axis=0,
            )
            # Only the real rows land in the outputs (obs-major: out_rows snippet rows)
            z_mean_out[write_idx : write_idx + out_rows] = batch_mean[:out_rows]
            z_log_var_out[write_idx : write_idx + out_rows] = batch_log_var[:out_rows]

        # One-step-deep software pipeline (#301): dispatch step k+1 (h2d + kernels are
        # enqueued asynchronously by eager TF) BEFORE harvesting step k, so the host-side
        # d2h + numpy writes of step k run while step k+1 computes on the GPUs. The old
        # loop harvested immediately, fully serializing convert -> compute -> sync per
        # step (~2% of benched encode throughput). Numerics are untouched: same tensors,
        # same step geometry, same write order — only the harvest timing moves.
        pending = None
        n_steps = 0
        out_idx = 0
        start = 0
        while start < n_samples:
            remaining = n_samples - start
            if remaining >= max_bucket * num_replicas:
                bucket = max_bucket
            else:
                bucket = self._encode_bucket(remaining, num_replicas, max_bucket)
            global_rows = bucket * num_replicas

            if remaining >= global_rows:
                step_slice = data[start : start + global_rows]
                real_rows = global_rows
            else:
                # Pad the final step with duplicate rows cycled from the cadence start
                # (deterministic, same semantics as the retired dataset padding); their
                # encoded outputs are sliced off in _harvest and never leave this method
                pad_indices = np.arange(global_rows - remaining) % n_samples
                step_slice = np.concatenate([data[start:], data[pad_indices]], axis=0)
                real_rows = remaining

            def value_fn(ctx, step_slice=step_slice, bucket=bucket):
                replica = ctx.replica_id_in_sync_group
                return tf.convert_to_tensor(step_slice[replica * bucket : (replica + 1) * bucket])

            per_replica_batch = self.strategy.experimental_distribute_values_from_function(value_fn)
            per_replica_mean, per_replica_log_var = encode_step(per_replica_batch)

            if pending is not None:
                _harvest(pending)

            out_rows = real_rows * self.num_observations
            pending = (per_replica_mean, per_replica_log_var, out_rows, out_idx)

            out_idx += out_rows
            start += real_rows
            n_steps += 1
            if n_steps % 10 == 0 or start >= n_samples:
                logger.info(f"Encoded {start}/{n_samples} snippets ({n_steps} steps)")

            # Refcount-managed numpy arrays and eager tensors: freed on del/rebind. The
            # full gc.collect() that used to run here EVERY STEP (~0.3 s each with TF
            # loaded, GIL held) reclaimed nothing cyclic (#298 I7). At most one extra
            # step of outputs stays live (the pipeline depth).
            del per_replica_mean, per_replica_log_var

        if pending is not None:
            _harvest(pending)

        return z_mean_out, z_log_var_out

    def _write_inference_results(
        self,
        npy_path: str,
        predictions: np.ndarray,
        confidence_scores: np.ndarray,
        latents: np.ndarray,
        screening_probas: np.ndarray | None = None,
        mc_mean: np.ndarray | None = None,
        mc_std: np.ndarray | None = None,
        target: str | None = None,
        session: str | None = None,
        cadence_id: int | None = None,
        band: str | None = None,
        frequency_mhz: float | None = None,
        stamp_frequencies_mhz: list[float] | None = None,
        timestamp_observed: float | None = None,
        h5_path: str | None = None,
        *,
        snippet_indices: np.ndarray,
        write_buffer: list[tuple[str, tuple]] | None = None,
    ) -> int:
        """Write inference results to database.

        Predictions, confidences and latents keep scoring order. snippet_indices maps that order
        to row indices in npy_path and stamp_frequencies_mhz. If per-stamp frequencies are absent,
        frequency_mhz is used instead. Latent rows are per observation, so snippet idx spans
        latents[idx * num_observations : (idx + 1) * num_observations], flattened to one
        (num_observations * latent_dim,) provenance vector.
        """
        if self.db is None:
            raise RuntimeError("No database instance detected - cannot store inference results")

        tag = self.config.checkpoint.save_tag

        def _optional_float(values, index):
            if values is None:
                return None
            value = float(values[index])
            return None if np.isnan(value) else value

        # NOTE: should we just store everything? benchmark storage requirements
        # Only store candidates above threshold (to reduce db size). Iterate the positives
        # directly (rider on #298 I8) — identical rows in identical order, without a Python
        # loop over every negative snippet of a 1e4-1e5-stamp cadence.
        positive_indices = np.nonzero(np.asarray(predictions) == 1)[0]
        n_candidates = len(positive_indices)
        for raw_idx in positive_indices:
            idx = int(raw_idx)
            snippet_index = int(snippet_indices[idx])
            confidence = float(confidence_scores[idx])
            prediction = int(predictions[idx])

            snippet_frequency_mhz = frequency_mhz
            if stamp_frequencies_mhz is not None:
                snippet_frequency_mhz = float(stamp_frequencies_mhz[snippet_index])

            # One latent row per observation -> flatten the snippet's num_observations
            # rows into a single (num_observations * latent_dim,) vector
            latent_rows = latents[idx * self.num_observations : (idx + 1) * self.num_observations]

            self.db.write_inference_result(
                npy_path=npy_path,
                snippet_index=snippet_index,
                prediction=prediction,
                confidence=confidence,
                latent_vector=latent_rows.reshape(-1),
                target=target,
                session=session,
                cadence_id=cadence_id,
                band=band,
                frequency_mhz=snippet_frequency_mhz,
                timestamp_observed=timestamp_observed,
                h5_path=h5_path,
                tag=tag,
                screening_proba=_optional_float(screening_probas, idx),
                mc_mean=_optional_float(mc_mean, idx),
                mc_std=_optional_float(mc_std, idx),
                write_buffer=write_buffer,
            )

        if write_buffer is None:
            logger.info(f"Wrote {n_candidates} candidates to database")
        else:
            logger.info(f"Prepared {n_candidates} candidate rows for database commit")
        return n_candidates

    def finalize_reference_cloud(self) -> str | None:
        """
        MC-score the reject reservoir and persist the reference cloud (#282): the
        (screening_proba, mc_mean, mc_std) triples for a seeded uniform subsample of the
        survey's pass-1 rejects, written to
        {output_path}/inference_reference_cloud_{tag}.npz together with the subsample
        size, total rejects seen, root seed, and draw count — so the candidate uncertainty
        plot can be regenerated later without re-running inference. Call once, after the
        last run_inference of the run. Returns the npz path (None when the cloud is
        disabled or no rejects were seen).
        """
        mean_flat, logvar_flat, screening = self._reference_reservoir.arrays()
        if len(screening) == 0:
            logger.info("Reference cloud: no pass-1 rejects collected — nothing to persist")
            return None

        logger.info(
            f"MC-scoring the reference cloud: {len(screening)} reject rows "
            f"(uniform reservoir over {self._reference_reservoir.seen} rejects) x "
            f"{self.mc_draws} draws"
        )
        variant = self.config.rf.latent_variant
        active_dims = self.config.rf.active_dims
        cloud_rng = derive_rng(self.config.reproducibility.seed, STREAM_REFERENCE_CLOUD, 1)
        draw_scores = _batched_mc_scores(
            self.rf_model,
            self.calibrator,
            variant,
            mean_flat,
            logvar_flat,
            self.num_observations,
            self.latent_dim,
            active_dims,
            self.mc_draws,
            cloud_rng,
        )

        tag = self.config.checkpoint.save_tag
        cloud_path = os.path.join(
            self.config.output_path,
            f"inference_reference_cloud_{display_tag(tag, get_machine_name())}.npz",
        )
        os.makedirs(os.path.dirname(cloud_path), exist_ok=True)
        np.savez_compressed(
            cloud_path,
            screening_proba=screening,
            mc_mean=draw_scores.mean(axis=0).astype(np.float32),
            mc_std=draw_scores.std(axis=0).astype(np.float32),
            # Reservoir latents (#397): the reject rows' flattened z_mean features, making
            # the cloud a survey-representative latent sample for candidate OOD triage
            # (candidate_triage.survey_ood_scores). ~2 MB at the 10k default capacity.
            latent_mean=mean_flat.astype(np.float32),
            subsample_size=np.int64(len(screening)),
            rejects_seen=np.int64(self._reference_reservoir.seen),
            mc_draws=np.int64(self.mc_draws),
            root_seed=np.int64(
                -1 if self.config.reproducibility.seed is None else self.config.reproducibility.seed
            ),
            # Survey-representativeness signal (#401): how many cadences fed the
            # reservoir. A failed-then-retried pass rebuilds it from only the final
            # attempt's cadences — OOD consumers compare this against the run's
            # inferred-cadence count and annotate when the cloud is unrepresentative.
            n_contributing_cadences=np.int64(self._reference_reservoir.cadences_offered),
            # Explicit stream provenance so a reader can reproduce the cloud without
            # reverse-engineering the derivation: each cadence's selection keys come from
            # derive_rng(root, STREAM_REFERENCE_CLOUD, 2, cadence_index) (#401; the
            # keyless legacy path uses (root, STREAM_REFERENCE_CLOUD, 3)) and the
            # finalize-time MC scoring from derive_rng(root, STREAM_REFERENCE_CLOUD, 1)
            reservoir_key_stream=np.array([STREAM_REFERENCE_CLOUD, 2], dtype=np.int64),
            mc_stream_key=np.array([STREAM_REFERENCE_CLOUD, 1], dtype=np.int64),
        )
        logger.info(f"Reference cloud persisted to {cloud_path}")
        return cloud_path

    # NOTE: candidate plotting lives in aetherscan.inference_viz (plot_candidate /
    # plot_candidate_gallery), rendered at end of run from the inference_results rows +
    # stamp .npy files so it also covers cadences skipped by the stage-aware resume.
