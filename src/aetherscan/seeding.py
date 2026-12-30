"""
Root-seed stream derivation for reproducible pipeline runs (issues #49, #279).

A single root seed (config.reproducibility.seed, --seed on both subcommands) makes every
random stream in the pipeline deterministic. Rather than seeding numpy's global RNG once
(streams would collide and any consumer could perturb every other), each consumer derives its
own independent stream here via np.random.SeedSequence keyed on (root_seed, stream id,
...extras) — the same key always reproduces the same stream, and distinct keys are
statistically independent. Consumers that need a numpy Generator use derive_rng; APIs that
take an int random_state (sklearn, umap) use derive_seed; TensorFlow's global RNG (weight
init + the VAE Sampling layer) is seeded via seed_tensorflow, called by BOTH pipeline
constructors so training and inference cannot drift (#279 — inference used to be entirely
unseeded, making candidate sets unreproducible).

The Random Forest seed is likewise derived from the root (STREAM_RF); config.rf.seed remains
only as an explicit override for the deprecated --rf-seed flag.

Deliberately NOT seeded (do not "fix" these): uuid4 temp-file names (must stay real entropy),
round_data._array_checksum's content-keyed default_rng (keyed on the array, never the root,
or checksums stop being comparable), and data_generation's per-PID worker init seeding (always
overwritten by the per-task root-derived reseed before any draw).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random

import numpy as np

logger = logging.getLogger(__name__)

# Bump when the seeds or stream layout of persisted inference results change.
INFERENCE_SEED_VERSION = 1

# Stream ids: the leading component of every derived stream key. Each consumer of the root seed
# owns one id (extra key components — e.g. the round index — subdivide it further), so no two
# consumers can ever end up sharing a stream. Add a new id here for any new consumer.
STREAM_DATA_GEN = 0  # per-round worker-task seeds (data_generation.generate_round_to_memmap)
STREAM_DATASET = 1  # stratified split / trim / epoch shuffles (prepare_distributed_train_dataset)
STREAM_VIZ = 2  # latent-viz batch selection + padding (train.TrainingPipeline)
STREAM_PLOT = 3  # plot subsampling (train.TrainingPipeline plot helpers)
STREAM_RF = 4  # RandomForest estimator random_state + pre-fit shuffle (models/random_forest)
STREAM_UMAP = 5  # every umap.UMAP random_state + fit-pool subsampling (sub-keyed per site)
STREAM_KMEANS = 6  # SHAP-space KMeans random_state (train.plot_rf_shap_explanation_clustering)
STREAM_TF = 7  # tf.random.set_seed roots — sub-keyed 0=training (then per round), 1=inference
STREAM_INFERENCE_VIZ = 8  # inference_viz latent budget-fill subsample
STREAM_SHAP_SAMPLES = 9  # SHAP summary/interaction row subsampling (feeds cached artifacts)
STREAM_RF_PLOTS = 10  # RF plot subsamples (sub-keyed: 0=learning curve, 1=decision boundary)
STREAM_INFERENCE_MC = 11  # MC latent draws keyed by cadence and stamp
STREAM_REFERENCE_CLOUD = 12  # reservoir subsample of pass-1 rejects for the reference cloud
STREAM_KERAS_INIT = 13  # Python's global random, which tf_keras initializers seed from (see below)


def cadence_content_key(h5_paths: list[str]) -> int:
    """Use the same ordered-path digest as the stamp cache."""
    from aetherscan.preprocessing import DataPreprocessor  # noqa: PLC0415

    return int(DataPreprocessor.cadence_identity(h5_paths)[:12], 16)


def legacy_file_content_key(path: str) -> int:
    """Key a legacy stamp file on its basename and size, or hash an in-memory input's path."""
    identity = (
        [os.path.basename(path), os.path.getsize(path)] if os.path.isfile(path) else str(path)
    )
    payload = json.dumps(identity).encode()
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big")


def legacy_file_coverage_key(path: str) -> int:
    """Key coverage on the resolved file path and its content key."""
    resolved_path = os.path.realpath(path)
    content_key = legacy_file_content_key(resolved_path)
    payload = content_key.to_bytes(8, "big") + os.fsencode(resolved_path)
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big")


def stamp_mc_noise(
    root_seed: int | None, identities: np.ndarray, draws: int, features: int
) -> np.ndarray:
    """One contiguous block of standard-normal draws per (cadence key, stamp key)."""
    key_words = derive_rng(root_seed, STREAM_INFERENCE_MC).bit_generator.random_raw(2)
    key = int(key_words[0]) | (int(key_words[1]) << 64)
    noise = np.empty((len(identities), draws, features), dtype=np.float32)
    for (cadence, stamp), row in zip(identities, noise, strict=True):
        # Reserve a disjoint 128-bit Philox counter range for each stamp.
        counter = (int(cadence) << 192) | (int(stamp) << 128)
        rng = np.random.Generator(np.random.Philox(counter=counter, key=key))
        rng.standard_normal(dtype=np.float32, out=row)
    return noise


def reference_cloud_priorities(
    root_seed: int | None, cadence_key: int, stamp_keys: np.ndarray
) -> np.ndarray:
    """Uniform 64-bit priorities for the reference cloud's bottom-k sample."""
    key = derive_rng(root_seed, STREAM_REFERENCE_CLOUD, cadence_key).bytes(16)
    return np.fromiter(
        (
            int.from_bytes(
                hashlib.blake2b(int(stamp).to_bytes(8, "big"), key=key, digest_size=8).digest(),
                "big",
            )
            for stamp in stamp_keys
        ),
        dtype=np.uint64,
        count=len(stamp_keys),
    )


# One-shot flag so an unseeded run warns exactly once instead of per derived stream.
# Module-level, so the "once" is PER PROCESS: forkserver/spawn workers each carry their own
# copy and may repeat the warning in their own logs — intentional (each worker's log is
# self-contained), not a bug.
_UNSEEDED_WARNED = False


def _warn_if_unseeded(root_seed: int | None) -> None:
    global _UNSEEDED_WARNED
    if root_seed is None and not _UNSEEDED_WARNED:
        logger.warning(
            "reproducibility.seed is None: every derived random stream falls back to OS "
            "entropy, so this run is NOT reproducible. Set --seed (or leave the default) "
            "for reproducible artifacts."
        )
        _UNSEEDED_WARNED = True


def derive_rng(root_seed: int | None, *stream_key: int) -> np.random.Generator:
    """
    Build the numpy Generator for one consumer stream of the pipeline root seed.

    With root_seed None this returns a fresh OS-entropy Generator (the historical
    non-reproducible behavior), warning once per process. Otherwise the Generator is seeded
    from SeedSequence([root_seed, *stream_key]), so the same (root_seed, stream_key) always
    yields an identical stream and different keys yield independent ones. `stream_key` must
    start with one of the STREAM_* ids above.
    """
    _warn_if_unseeded(root_seed)
    if root_seed is None:
        return np.random.default_rng()
    return np.random.default_rng(np.random.SeedSequence([root_seed, *stream_key]))


def derive_seed(root_seed: int | None, *stream_key: int) -> int:
    """
    The int-valued sibling of derive_rng, for APIs that take an integer random_state
    (sklearn RandomForestClassifier/KMeans/shuffle, umap.UMAP, tf.random.set_seed).

    Deterministic given (root_seed, stream_key); with root_seed None it returns a fresh
    OS-entropy int (warning once) so call sites can keep passing a CONCRETE random_state —
    per #279's constraint, determinism knobs stay set at every site that sets one today,
    only the value's provenance changes. Returns a value in [0, 2**32).
    """
    _warn_if_unseeded(root_seed)
    if root_seed is None:
        return int(np.random.SeedSequence().generate_state(1)[0])
    return int(np.random.SeedSequence([root_seed, *stream_key]).generate_state(1)[0])


def seed_tensorflow(root_seed: int | None, deterministic_ops: bool, *stream_key: int) -> int | None:
    """
    Seed TensorFlow's global RNG from the root and (optionally) force deterministic op
    implementations. Called by BOTH TrainingPipeline and InferencePipeline constructors —
    and again at round/cadence boundaries with extended stream keys, so a resumed or
    partially-rerun pipeline reproduces an uninterrupted one (#279: a single __init__-time
    set_seed is not resume-safe, because skipping rounds shifts the stream position).

    ALSO seeds Python's global `random` module, which is NOT incidental: tf_keras's weight
    initializers (HeNormal/GlorotNormal in models/vae.py) build a
    `backend.RandomGenerator(seed=None, rng_type="stateless")`, whose `_create_seed()` falls
    back to `random.randint(1, int(1e9))` when no Keras seed generator is set. So
    `tf.random.set_seed()` alone does NOT pin weight initialization — measured on the NGC
    2.17 image: two same-`tf.random.set_seed` builds gave 100% different weights. Seeding
    Python's `random` closes that hole (verified: identical weights same seed, different
    weights different seed).

    Do NOT "simplify" this to `tf_keras.utils.set_random_seed()`, the canonical Keras API:
    it populates the thread-local `_SEED_GENERATOR`, after which `_create_seed()` calls
    `generator.randint(1, 1e9)` with a FLOAT bound, which Python 3.12's `random.randint`
    rejects — every subsequent initializer raises `TypeError: 'float' object cannot be
    interpreted as an integer`. That path is broken on this stack; this one is not.

    The VAE `Sampling` layer calls `tf.random.normal` directly and IS covered by
    `tf.random.set_seed` alone — only the initializers needed the extra seeding.

    Returns the seed applied, or None when root_seed is None (TF keeps its own entropy;
    warned once). TF is imported lazily so this module stays importable without the
    scientific stack.
    """
    import tensorflow as tf  # noqa: PLC0415

    _warn_if_unseeded(root_seed)
    applied: int | None = None
    if root_seed is not None:
        applied = derive_seed(root_seed, STREAM_TF, *stream_key)
        tf.random.set_seed(applied)
        # NOTE: random.seed() is PROCESS-WIDE, with two consequences worth knowing:
        # (1) it pins any transitive consumer of Python's `random` in the imported dependency
        #     tree, not just tf_keras — a feature for a reproducibility fix, but it means a
        #     library whose behavior varies with RNG state now behaves differently than it did
        #     before this call existed. Nothing in the current dep set is known to care.
        # (2) it is not thread-local. data_generation reseeds per task before every draw
        #     (data_generation.py:795), so today's single-threaded-per-task usage is safe; but
        #     if a CONCURRENT main-process consumer of `random` is ever added (a monitor
        #     thread, a plot renderer, a callback), the seed pins the aggregate stream while
        #     the per-thread interleaving stays nondeterministic.
        random.seed(derive_seed(root_seed, STREAM_KERAS_INIT, *stream_key))

    if deterministic_ops:
        # Deterministic kernels only pin op results; without a seed the draws still differ
        # run to run, so flag the (legal but pointless) combination loudly
        tf.config.experimental.enable_op_determinism()
        logger.info("Enabled deterministic TF op implementations (tf_deterministic_ops)")
        if root_seed is None:
            logger.warning(
                "tf_deterministic_ops is enabled but reproducibility.seed is None: "
                "deterministic kernels alone do not make runs reproducible"
            )
    return applied
