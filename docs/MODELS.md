# Models

This document specifies the two models: the **Beta-VAE** feature extractor
([`src/aetherscan/models/vae.py`](../src/aetherscan/models/vae.py)) — architecture, the
composite loss including the clustering terms, and the design rationale — and the
**Random Forest** cadence classifier
([`src/aetherscan/models/random_forest.py`](../src/aetherscan/models/random_forest.py)) —
feature layout and threshold/confidence semantics — plus the meaning of the persisted
evaluation/SHAP artifacts. How the models are *trained* is
[`TRAINING_PIPELINE.md`](TRAINING_PIPELINE.md)'s territory; how they are *served* is
[`INFERENCE_PIPELINE.md`](INFERENCE_PIPELINE.md)'s.

## Design overview

The division of labor:

- The **Beta-VAE encoder** turns each observation spectrogram `(16, 512, 1)` into an
  8-dimensional latent describing its morphology. It never sees cadence structure directly —
  it processes observations independently — but the *clustering loss* (below) shapes the
  latent space so that ON/OFF structure becomes linearly visible in it.
- The **Random Forest** sees a whole cadence as the concatenation of its six latents
  (48 base features, optionally extended with encoder-uncertainty features — the
  [latent-representation variants](#latent-representation-variants-282) below) and decides
  true (ETI-like: present in ONs, absent in OFFs) vs false (noise/RFI). Trees over a
  ~48-dim space are cheap, interpretable (SHAP), and robust at the extreme class-imbalance
  operating point inference runs at.

Hyperparameters live on `BetaVAEConfig` / `RandomForestConfig`
([`config.py`](../src/aetherscan/config.py)): `latent_dim` 8, `dense_layer_size` 512,
`kernel_size` (3, 3), `beta` 1.5, `alpha` 10.0; RF: 1000 trees, bootstrap, `max_features`
"sqrt", `random_state` derived from the pipeline root seed (`Config.resolved_rf_seed()`;
see [`TRAINING_PIPELINE.md`](TRAINING_PIPELINE.md#reproducibility)).

## Beta-VAE

### Encoder (`build_encoder`)

Input `(16, 512, 1)` — one observation, "grayscale". Nine Conv2D layers (four stride-2
downsampling, five stride-1 feature layers), then dense compression to the latent posterior:

| Enc layer | Filters | Stride | Input shape | Output shape |
| --- | --- | --- | --- | --- |
| 1 | 16 | 2 | (16, 512, 1) | (8, 256, 16) |
| 2 | 16 | 1 | (8, 256, 16) | (8, 256, 16) |
| 3 | 32 | 2 | (8, 256, 16) | (4, 128, 32) |
| 4 | 32 | 1 | (4, 128, 32) | (4, 128, 32) |
| 5 | 32 | 1 | (4, 128, 32) | (4, 128, 32) |
| 6 | 64 | 2 | (4, 128, 32) | (2, 64, 64) |
| 7 | 64 | 1 | (2, 64, 64) | (2, 64, 64) |
| 8 | 128 | 1 | (2, 64, 64) | (2, 64, 128) |
| 9 | 256 | 2 | (2, 64, 128) | (1, 32, 256) |

Then `Flatten` → `(8192,)` → `Dense(dense_layer_size=512)` → two parallel heads
`z_mean` and `z_log_var`, each `Dense(latent_dim=8)`, and a `Sampling` layer producing `z`.
Every layer uses the same initialization: HeNormal (GlorotNormal on the latent heads) with
zero biases. `z_log_var`'s bias initializes at **−3.0**, tightening the initial posterior
around the prior so early training isn't swamped by sampling noise.

### Sampling layer (reparameterization)

`Sampling` implements the reparameterization trick: sampling is non-differentiable, so the
randomness is isolated in `ε ~ N(0, I)` and the sample expressed as a deterministic function
of the learned parameters:

```
z = z_mean + exp(0.5 · z_log_var) · ε
```

Gradients flow through `z_mean`/`z_log_var` while `ε` carries no parameters. The layer is
registered with `keras.utils.register_keras_serializable(package="aetherscan")`, so saved
`.keras` encoders load anywhere without `custom_objects` (this is what makes cross-machine
checkpoint interop in [`GPU_RUNTIME_GUIDE.md`](GPU_RUNTIME_GUIDE.md) work).

### Decoder (`build_decoder`)

An exact mirror: `Dense(512)` → `Dense(8192)` → `Reshape(1, 32, 256)` → nine
`Conv2DTranspose` layers reversing the encoder table row-by-row (decoder layer *i* outputs
the *input* channel count of encoder layer *10−i*, with the same stride), ending in a
1-filter, stride-2 layer with **sigmoid** activation — the output is bounded to [0, 1] to
match the log-normalized input and license the BCE reconstruction loss. The symmetry is a
maintained invariant: any layer-structure change on one side must be mirrored on the other
(both docstrings say so, and the unit tests check output shapes).

The decoder is not needed at inference time; it ships as `vae_decoder_{tag}.keras` because
the latent-traversal diagnostic decodes perturbed latents
([`TRAINING_PIPELINE.md`](TRAINING_PIPELINE.md)).

### Composite loss (`BetaVAE.compute_total_loss`)

Each training batch is a triplet `(main, true, false)` of cadence batches
(shape `(B, 6, 16, 512)` each; see [`PREPROCESSING.md`](PREPROCESSING.md) for how the three
arrays are generated):

```
total = reconstruction(main) + β · KL(main) + α · (L_true(true) + L_false(false))
```

- **Regularization** *(evaluated and removed, #293)*: the conv/dense layers historically
  declared L1/L2 penalties (`activity_regularizer`, `kernel_regularizer`, `bias_regularizer`)
  that the custom training loop never added to the objective — dead code since inception, so
  every model this pipeline trained was effectively unregularized. A 12-run calibration sweep
  (#293 — control plus three penalty strengths × three seeds, the added penalty anchored to
  span ~0.3–1.6% of the *measured* objective) found no benefit at this architecture and these
  data scales: recall@0.01FPR, validation AUC, and active-latent-dim count were all
  statistically indistinguishable from the unregularized model (every arm's recall Δ fell
  inside the control's own 2σ). The declarations were removed (#324). Existing artifacts are
  unaffected: a saved `.keras` model rebuilds each layer from its own embedded per-layer
  config, not from `build_encoder`/`build_decoder`, so an encoder or decoder trained before
  #324 (including the released v1.0.0 weights) still reloads with the regularizer declarations
  attached. They remain inert — the penalties only ever surfaced through `model.losses`, which
  neither the training loop nor the inference path reads — and the trained weights are
  numerically identical to what they always were, since the objective never included the
  penalties in the first place.
- **Reconstruction**: `main` is reshaped to `(B·6, 16, 512, 1)`, encoded, decoded, and scored
  with binary cross-entropy summed over the spectrogram and averaged over the batch
  (`from_logits=False`; the decoder output is already sigmoid-bounded).
- **KL divergence** against the standard-normal prior, closed form per dimension, summed over
  the latent and averaged over the batch:
  `KL = −½ · Σ_d (1 + log σ_d² − μ_d² − σ_d²)`.
  `β = 1.5` is the Beta-VAE knob: β > 1 buys a more disentangled, better-regularized latent
  space at some reconstruction cost — which is exactly the trade we want, since the latents
  (not the reconstructions) are the product.
- **Clustering losses** — the SETI-specific part. Two primitives over per-observation latents
  (the `z` samples of a cadence's six observations, encoded with `training=True`):

  ```
  loss_same(a, b) = mean ‖a − b‖²          # minimized → pulls a and b together
  loss_diff(a, b) = mean 1 / (‖a − b‖² + 1e-8)   # minimized → pushes a and b apart
  ```

  With a cadence's latents labeled `a1, b, a2, c, a3, d` (ON, OFF, ON, OFF, ON, OFF):

  - **`L_true`** (`compute_clustering_loss_true`), applied to true-class cadences: the sum of
    `loss_same` over all ordered ON/ON pairs (a1a2, a1a3, a2a1, a2a3, a3a1, a3a2) and all
    ordered OFF/OFF pairs (bc, bd, cb, cd, db, dc), **plus** `loss_diff` over all nine ON×OFF
    cross pairs. Minimizing it forces ON latents into one cluster, OFF latents into another,
    and the two clusters apart — the latent-space encoding of "appears when pointed at the
    target, disappears when pointed away".
  - **`L_false`** (`compute_clustering_loss_false`), applied to false-class cadences: the same
    pair enumeration but with `loss_same` **everywhere** (the nine cross pairs included) — in
    a noise/RFI cadence, all six observations are morphologically the same thing, so all six
    latents should collapse to a single cluster.

  `α = 10.0` weights the pair; the true/false batches feed only these heads (their gradients
  don't flow through the reconstruction term). This is what makes the RF's job possible with
  1000 shallow trees: the class geometry is pre-built into the representation.

Loss components are logged per epoch to `training_stats` and plotted separately
(`beta_vae_loss_curves_{tag}.png`), so a failing term is directly attributable.

## Random Forest

### Feature layout

`prepare_latent_features()` reshapes `(n_cadences · 6, latent_dim)` per-observation latents
into `(n_cadences, 6 · latent_dim)` rows by concatenating each cadence's six latents
**in observation order** (row-major `.ravel()`):

```
feature index f  =  obs_idx · latent_dim + dim     # obs 0..5 (ABACAD), dim 0..7
[ ON-1_dim-0 .. ON-1_dim-7 | OFF-1_dim-0 .. OFF-1_dim-7 | ... | OFF-3_dim-0 .. OFF-3_dim-7 ]
      obs 0            obs 1                ...                      obs 5
```

The caller must keep rows `i·6 .. i·6+5` grouped as cadence *i* — both training
(`shuffle=False` datasets pin encode order to the index arrays) and inference (snippet-major
`.npy` order preserved through padding/truncation) uphold this contract. These are exactly the
SHAP feature labels (`latent_variants.variant_feature_names`): `{ON|OFF}-{pair}_dim-{d}`, with
even observations ON-source and `pair = obs_idx // 2 + 1` (so `ON-1`…`OFF-3`, dim `0..7`). The
uncertainty variants append their own prefixed extras (`logvar_…`, `total_kl`, `logvar_mean_…`).

### Latent-representation variants (#282)

The encoder emits **three** tensors per observation — `z_mean`, `z_log_var`, and the sampled
`z = z_mean + exp(z_log_var/2)·ε`. `z` is a *lossy, stochastic* collapse of the two posterior
parameters into one number per dimension: training on it gives the forest a dataset-level
noise regularization (each cadence lands somewhere in its posterior cloud — sampling as
augmentation) but discards the per-sample uncertainty, while training on `z_mean` (+
`z_log_var`-derived features) is noise-free and lets the forest reason *conditionally* on
each cadence's own uncertainty. The two carry complementary information — which is why the
choice is made empirically: `rf_train` sweeps the full catalogue in
[`latent_variants.py`](../src/aetherscan/latent_variants.py) on one shared dataset/split and
records the winner in the saved config (`rf.latent_variant`), which inference reads to
rebuild features identically (see [`TRAINING_PIPELINE.md`](TRAINING_PIPELINE.md) for the
selection protocol). Feature layout is always `[lead block | extras]`, obs-major within
blocks; feature counts below assume the defaults (6 obs × 8 dims = 48).

| Variant (`VARIANT_ORDER`, simple → complex) | Lead block | Extras | F |
| --- | --- | --- | --- |
| `z_mean` | per-obs posterior means | — | 48 |
| `z` | one stochastic sample (the legacy baseline) | — | 48 |
| `z_aug` | trained on `z_mean` + `rf.z_aug_draws` sampled draws as extra *rows*; evaluated on plain `z_mean` | — | 48 |
| `z_mean_total_kl` | `z_mean` | total KL per cadence | 49 |
| `z_mean_obs_logvar` | `z_mean` | per-observation mean `log_var` | 54 |
| `z_mean_dim_logvar` | `z_mean` | per-dim mean `log_var` over obs | 56 |
| `z_mean_logvar_active` | `z_mean` | `log_var` restricted to ACTIVE dims (Burda et al. active units, `rf.active_units_threshold`; recorded as `rf.active_dims`) | 48–96 |
| `z_mean_logvar` | `z_mean` | full per-dimension `log_var` | 96 |

The ordering is a tie-break contract: selection walks it simple → complex, so a variant only
loses to a *more* complex one that beats it beyond bootstrap noise. Variant names are
persisted in `config_{tag}.json` and artifact filenames — treat them as stable. The
latent-space *visualizations* always use the deterministic `z_mean` regardless of variant.
Each run also visualizes its own outcome: `latent_variant_selection_{tag}.png` charts all
swept variants' recall at the selection FPR, flags the winner, and shades the recall the
minimum-margin tie-break traded away for a simpler representation (see
[`TRAINING_PIPELINE.md`](TRAINING_PIPELINE.md#the-variant-selection-plot-latent_variant_selection_tagpng)).

### Classifier and thresholds

`RandomForestClassifier(n_estimators=1000, bootstrap=True, max_features="sqrt",
random_state=<derived from the root seed>, n_jobs=-1)`, fit on binary labels (`true_*`
subtypes = 1). No `max_depth`/`min_samples_leaf` override is set, so trees grow to purity
(sklearn defaults) — trees routinely deeper than 31 levels, which is what puts a forest past
GPUTreeShap's warp-lane depth cap and keeps SHAP on the CPU multiprocessing path (see the SHAP
performance section in [`TRAINING_PIPELINE.md`](TRAINING_PIPELINE.md)). `n_jobs` is a predict-time execution knob: `RandomForestModel.load()`
re-pins it from the **runtime** config (#301) — the pickled artifact otherwise carried the
training host's value wholesale. The inference pipeline and location probe parallelize
over 32 fixed groups of contiguous trees (one group per tree for smaller forests).
Each group sums its trees in estimator order, and the scorer adds the group totals
in group order. Row blocks bound temporary memory. For each stamp the scorer uses
the same summation order across worker counts and row block sizes. Prediction surfaces:

- `predict_proba` → `(n, 2)` columns `[P(false), P(true)]`. With 1000 bootstrap trees the
  probability resolution is fine enough for a 0.99 operating point to be meaningful.
- `predict(threshold=0.5)` / `predict_verbose(threshold=0.5)` — generic helpers; the
  pipeline applies `config.inference.classification_threshold` (default **0.99**) to
  the selected `inference.decision_score`. The default uses the calibrated deterministic
  forest probability from `z_mean`. Use `--decision-score mc_mean` for the legacy rule,
  which requires the stamp to pass the screen and then exceed the threshold on its MC mean.
  The comparison is strict in float32. Saved configs without the field use
  `deterministic`. See [the inference pipeline](INFERENCE_PIPELINE.md).
- **Confidence semantics**: candidate rows store the decision score in `confidence`.
  The cadence manifest records the rule and summarizes the decision probabilities,
  including the above-threshold count. MC mean and spread are reported when sampled.

### Probability calibration

A forest's probabilities are rank-informative but not necessarily *calibrated* — "P = 0.99"
need not mean 99 % empirical frequency, which matters when the operating point lives in the
top percentile. Training therefore measures the winner's ECE on a held-out calibration split
and, only when it exceeds `rf.max_ece`, fits a calibrator (isotonic on large splits, else
sigmoid/Platt) that is **kept only if** it improves ECE without worsening Brier on a further
held-out test split ([`TRAINING_PIPELINE.md`](TRAINING_PIPELINE.md)). Calibration is
**monotonic**: rank metrics (AUC, recall@FPR) are unchanged — only probability *values*
move. A kept calibrator (`rf_calibrator_{tag}.joblib`, recorded as
`rf.calibration_active`/`rf.calibration_method`) is applied identically to every probability
at inference — pass 1, the MC draws, and the reference cloud — because an unapplied
calibrator would be a silent train/serve mismatch. Model loading raises an error if the
artifact is missing, unreadable, unusable, or uses a method other than the recorded one.

Why 0.99: candidates are forwarded to human review, real positives are expected to be
vanishingly rare, and the synthetic training distribution is easier than the real sky — the
threshold buys precision and the confidence-distribution / calibration plots
([`TRAINING_PIPELINE.md`](TRAINING_PIPELINE.md), [`INFERENCE_PIPELINE.md`](INFERENCE_PIPELINE.md))
tell you what it costs in recall.

## Persisted model artifacts

| File | Producer | Contents / purpose |
| --- | --- | --- |
| `vae_encoder_{tag}.keras` | `save_models` | The inference feature extractor (outputs `z_mean, z_log_var, z`). |
| `vae_decoder_{tag}.keras` | `save_models` | Mirror decoder; needed only for latent traversal / reconstruction diagnostics. |
| `random_forest_{tag}.joblib` | `train_random_forest` / `save_models` | The fitted sklearn classifier (joblib of the `RandomForestClassifier`), published atomically by `RandomForestModel.save` — the *winning* variant of the #282 sweep, under the canonical name. Carries `aetherscan_latent_variant_` + `aetherscan_active_dims_` attributes stamping the representation it was trained on, so inference can verify the config's declared `rf.latent_variant` / `rf.active_dims` against the forest itself — the feature-count guard alone cannot separate the same-width variants (`z`/`z_mean`/`z_aug`) or two equal-length active-dim sets for `z_mean_logvar_active` (#318). Forests trained before #318 (incl. v1.0.0) lack the stamps; inference no-ops those identity checks for them. |
| `random_forest_{tag}_{variant}.joblib` (×8) | `train_random_forest` | Every variant's fitted forest from the sweep, kept for post-hoc comparison; only the winner is deployed. Since #318 each also carries the `aetherscan_latent_variant_` / `aetherscan_active_dims_` self-description stamps (they are the likeliest source of a same-dir, same-tag mispairing the inference guard exists to catch). |
| `rf_calibrator_{tag}.joblib` | `train_random_forest` | The kept probability calibrator (`{method, model}` dict with a known method and a fitted model that maps the probe input `0.5` to one finite probability in `[0, 1]`). Exists only when calibration was fit *and* survived the test-split gate. Required by inference when `rf.calibration_active`. Training relaunch also requires the file if the eval artifacts or the saved config used for recovery record active calibration. |
| `rf_eval_artifacts_{tag}.joblib` | `train_random_forest` | Dict of train/val features (winning variant), binary + subtype labels, raw + deployment-scored val probabilities and threshold-consistent predictions, the threshold and SNR range used, plus the sweep record (winner, active dims, per-variant metrics, calibration outcome, val partition). Commits the RF set with `forest_sha256` and `calibrator_sha256`, the digests of the published files (`calibrator_sha256` is `None` when inactive). Relaunches use this file to verify the set and restore the sweep outcome. RF plots reject a recorded forest digest that differs from the digest retained for the run. |
| `rf_shap_values_{tag}.joblib` | `_compute_or_load_shap_values` | Cached SHAP outputs: positive-class summary values (+ the val row indices they correspond to), pairwise interaction values, a log-loss decomposition (`model_output="log_loss"`) normalized across shap versions by `_select_positive_class_shap`, and — since #414 — an `input_fingerprint` (sha256 of the train + eval matrices + labels + the persisted RF artifact's bytes) verified on reuse, so a cache left by an older model/val split recomputes instead of being served. Computing these is minutes of work; every SHAP figure reuses the cache. |
| `rf_shap_clustering_{tag}.joblib` | `plot_rf_shap_explanation_clustering` | Cached `{embedding, cluster_labels, shap_fingerprint}` for the SHAP-space clustering figure: a seeded 2D UMAP embedding of the summary SHAP matrix (`n_summary × F`, the winning variant's feature width — 48 for the default variants, up to 96) plus a KMeans (`k=4`) label per row computed over that SHAP space (not the 2D embedding), plus a content hash of the exact SHAP matrix the fit consumed. Kept separate from the raw-latent `umap_*` reducers below (fit on latents, not SHAP), so re-rendering this plot reproduces the identical layout without a re-fit. Since #359 both this cache and `rf_shap_values_{tag}.joblib` self-validate on load (shape/config checks + the #414 input fingerprint on the SHAP cache; the content fingerprint here) and recompute/refit automatically when stale — no manual deletion needed after changing `shap_max_samples_summary`; pre-#359/pre-#414 caches without their fingerprint recompute/refit once, and the pair can no longer be coherently stale against a newer model (#414). |
| `umap_{obs,cadence}_nn{n}_md{m}_{tag}.joblib` | `plot_latent_space_gif` | Fitted UMAP reducers per (n_neighbors, min_dist): obs-level (8-dim inputs) and cadence-level (48-dim). Reused by the RF decision-boundary plot and by inference's latent-projection figure — which is why deleting them breaks those two figures but nothing else. |

SHAP-values caches record the validation indices for each pass, the budget, and per-pass
requested and held counts, elapsed seconds, and cut status. The SHAP figure titles show the
held count, whether the budget cut the pass, and whether a failed log-loss decomposition
left a zero-filled fallback. Each pass runs its first chunk per worker even after its deadline,
so a budget can reduce the sample count and the SHAP computation still completes. A cut pass
holds at least eight summary rows, one interaction row, or eight log-loss rows.

A usable cache matches the sample counts now requested. If it contains cut passes, a larger
budget (including 0 for unlimited time) recomputes the cache when an RF is loaded. Otherwise
the cache is reused and the log identifies any cut passes and their recorded budget. Delete
`rf_shap_values_{tag}.joblib` to force recomputation of pending plots with the same budget.
With one worker, SHAP runs in-process. In a pool, worker startup, forest loads, and explainer
construction count against the budget.

Both SHAP caches and the forest re-dump for SHAP workers are published atomically. An
unreadable values cache is recomputed when a trained RF is loaded. An unreadable clustering
cache is refit from the SHAP values.

Interpretation guidance for the SHAP/diagnostic figures lives with the plot catalog in
[`TRAINING_PIPELINE.md`](TRAINING_PIPELINE.md). The short version of what the SHAP artifacts
*mean*: summary values attribute each cadence's `P(true)` to individual `{ON|OFF}-{pair}_dim-{d}`
features (sign = direction, magnitude = influence); interaction values split attributions
into per-feature main effects (diagonal) and pure pairwise effects (off-diagonal — the
ON×OFF blocks are where cadence logic shows); the log-loss decomposition re-attributes *loss*
instead of probability, separating features the model uses well (loss-decreasing) from ones
it uses badly (loss-increasing).
