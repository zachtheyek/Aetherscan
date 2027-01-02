# Inference Pipeline

This document covers the `inference` command: the CSV catalog format and cadence grouping,
the per-cadence streaming architecture, model loading, classification-threshold semantics,
the per-cadence run manifest that makes retries seamless, and every artifact/figure an
inference run produces. Orchestration lives in
[`src/aetherscan/main.py`](../src/aetherscan/main.py)`:inference_command()` /
`_run_streaming_csv_inference()`, the GPU stage in
[`src/aetherscan/inference.py`](../src/aetherscan/inference.py), preprocessing in
[`src/aetherscan/preprocessing.py`](../src/aetherscan/preprocessing.py) (see
[`PREPROCESSING.md`](PREPROCESSING.md)), and the visualization suite in
[`src/aetherscan/inference_viz.py`](../src/aetherscan/inference_viz.py).

## TL;DR

```
inference_command() (main.py)
└── retry loop (inference.max_retries, inference.retry_delay)
    └── _run_streaming_csv_inference():
        units = plan_cadences()                     # CSV rows → cadence work units, no work yet
        skip units with a live 'inferred' manifest row for this tag
        start ED pool + first prefetch, then InferencePipeline(strategy)
                                                    # encoder + RF load once, hidden under
                                                    # the first cadence's energy detection
        for each pending cadence (prefetch depth = inference.prefetch_depth):
            [prefetch thread(s)] preprocess + load/normalise upcoming cadences
                                 (energy detection → stamp .npy → snippet array)
            [main thread]        encode cadence i on GPUs → RF → write
                                 inference_results (positives) + inference_cadences row
        render_inference_visualizations()           # with no unresolved transient failures
```

Peak memory is up to `inference.prefetch_depth` in-flight cadences (stamps + loaded
arrays) plus the one being inferred — **independent of catalog size**. Two input modes:

- `--inference-files <catalog.csv>` — the production path described here: raw `.h5`
  observations grouped into cadences, energy-detection preprocessing, streaming inference.
- `--test-files <file.npy> [<file.npy> ...]` — legacy path for already-preprocessed
  arrays. One pipeline scores each file separately and builds one reference cloud.

A configured catalog list (`--inference-files`) takes precedence over `--test-files`; when
both flags are given, start-up validation logs at WARNING that `--test-files` is ignored.
Startup validation checks file existence only for the active mode and rejects an empty
catalog list.

## Input: CSV catalogs and cadence grouping

Each entry in `config.data.inference_files` is a CSV (resolved via
`config.get_inference_file_path`, i.e. `{data_path}/inference/<name>`) whose rows describe
individual `.h5` observations. `preprocessing.group_observations_from_csv()` groups rows by
the joint value of `inference.cadence_group_by_cols` (default
`["Target", "Session", "Band", "Cadence ID", "Frequency"]`) and reads each row's file path
from `inference.cadence_h5_path_col` (default `".h5 path"`):

- Rows are assumed **already ordered** within each group (ABACAD order in the source CSV).
- Groups with exactly `inference.cadence_expected_obs` (6) rows become valid
  `CadenceGroup`s.
- In an unspliced multi-node cadence, each scan has a separate `.h5` file per backend
  node, with basenames starting with a token such as `blc46_`. Inference searches each
  node's stream as its own cadence when every row has a node prefix and every node has
  exactly the expected observation count. Streams follow the order in which nodes first
  appear, and observations keep their source row order within each stream. The group key
  stores the qualified identifier `{Cadence ID}-{node}`, for example `44740-blc46`,
  after stripping surrounding whitespace from the original identifier. Only a group that
  is split gets qualified identifiers: one node's six files under a key of their own are
  an ordinary cadence and keep the catalog's identifier.
- Other wrong-count groups are **flagged and skipped** with a warning, including
  incomplete streams, groups with missing node prefixes, duplicated spliced cadences,
  and oversized groups with a missing or blank `Cadence ID` or a qualified key that
  matches an existing catalog key after stripping its identifier or matches a stream key
  issued for an earlier group in the same catalog.
- A missing required CSV column raises `KeyError` (logged, and the CSV is skipped).

`DataPreprocessor.plan_cadences()` turns the valid groups into `PendingCadence` work units,
each paired with a deterministic, **content-addressed** output path (#298/#412):
`{output_dir}/<sha12>.npy` — normally the first 12 hex digits of the SHA-256 of the
ordered h5 path list (CSV row order: ABACAD order is scientifically meaningful, so the same
files listed in a different order are a different cadence and miss). With receiver-region
skipping enabled, the cascade filename instead hashes the ordered-path identity and the
receiver record (label, known-band flag, range, and notches). The output directory
default is **ED-fingerprint-scoped and shared by every catalog** —
`{data_path}/cache/stamps/ed_<fingerprint12>/`, where the fingerprint is
`run_state.preprocessing_config_fingerprint`: a fail-safe **denylist** hash of the inference
config minus its scoring/model/viz/retry/batching keys, plus the data-section geometry.
A cadence's stamp cache key encodes the ordered h5 paths, ED config, and, when skipping is
enabled, the normalized band label and its table entry. The catalog's name appears nowhere
in the key, so a threshold sweep, a
re-inference with new weights, or a renamed/subset/superset catalog over the same files
skips preprocessing entirely, while any ED-config change lands in a different directory by
construction (an unknown new config key over-invalidates rather than ever reusing wrong
stamps). The stamp file and its sidecar are published by separate atomic replacements.
Receiver-keyed filenames keep different selections from publishing to the same pair.
The resume guard also verifies the sidecar's `h5_paths`, recorded `ed_config_fingerprint`,
receiver record when enabled, and per-file `(size, mtime)` before reuse — the last
warns and re-extracts when an h5 was re-staged or repaired at the same path since
extraction (#412); size/mtime live only in the sidecar, never in the key, so a benign
re-stage re-extracts in place without churning keys. Only scores stay tag-scoped (in the
DB). Cadences whose ordered h5 list repeats across a run's `inference_files` — including
within **one** catalog, e.g. the same six files listed at two hit frequencies (the default
`cadence_group_by_cols` include `Frequency`, which energy detection never reads: hits are
re-derived over the whole band, so such rows' stamps and scores are identical by
construction) — are **planned once**, first occurrence wins: one manifest row, one
`group.key`, one candidate set. The same collapse extends **across runs under one
`--save-tag`**: resume keys on `npy_path`, so a cadence shared by catalog A on Monday and
catalog B on Tuesday resume-skips under B, and its only manifest row names A's key. A
truncated-digest collision between two genuinely
*different* cadences raises a `ValueError` naming the cadence rather than silently dropping
one. Cache keys compare the h5 **path strings byte-for-byte** (deliberately no
`normpath`/`realpath` — resolution would break the unreachable-raws re-score case), so a
symlink alias or a different mount prefix for the same files misses the cache; keep catalog
path spellings stable across regenerations. Pass `--preprocess-output-dir` explicitly to
pin a different directory (reuse is still guarded).

Every write into the cache goes to a temporary of its own, published with `os.replace`. A
writer removes its own temporary when a write fails on that thread. When a run ends through
its cleanup (a stop request, an error, or normal completion), the resource manager removes the
temporaries the process still has open, after stopping its pools. A kill or forced exit can
leave temporaries for the next sweep. The sweep runs once per preprocessor (one per run today)
over the stamp cache directory, including beside completed cadences, and over the PFB
response cache. It also runs for a cadence's own temporaries before writing its stamps.

- A file from a writer in the same machine, boot, PID namespace, and user account is
  reclaimed immediately if the process has gone or its PID has been reused.
- A file is kept when the writer can be identified as alive.
- A file whose writer cannot be judged from here is reclaimed after 24 hours. This includes
  other boots, machines, or PID namespaces, owners hidden from the lookup, and untagged
  legacy names. A process that reports an access error is treated as alive.
- Where it cannot be verified that `/proc` numbers processes as the pipeline does (a
  container with its own PID namespace that shows an outer `/proc`, a kernel older than 4.1,
  which cannot say, or a `/proc/self/status` that cannot be read), no owner can be looked
  up: temporaries are written without an owner there, and a sweep there judges every
  temporary by its age alone
  ([#539](https://github.com/zachtheyek/Aetherscan/issues/539)). A file that an older
  version wrote in such a place can still carry a stranger's start time, and an older
  version's owner-less name can read as an owner when the target's own name ends like a
  scope and a PID; a sweep with a matching `/proc` then reads either as abandoned.

The sweep matches `<target>.<scope>.<pid>.<start>.<hex>.tmp`, the owner-less
`<target>.unowned.<pid>.<hex>.tmp` and the legacy `<target>.<pid>.<hex>.tmp`, with
`.tmp.npy` for stamp arrays in every form and a 32-digit hex string. The scope includes the
host name, PID namespace, and the first eight hex digits of the boot ID where available. The
start token uses ticks since boot on Linux and centiseconds on systems without procfs.

A writer in its own PID namespace, as with Docker by default, cannot be judged from another
container, so its leftovers wait 24 hours. The Apptainer launch used here shares the host's
PID namespace.

> **Migrating from the pre-#412 layout.** The old trees —
> `{data_path}/inference/preprocessed/<csv_stem>_ed<hash12>/` and `{output_path}/cache/pfb/`
> — are orphaned by the re-keying (nothing reads or deletes them): delete them by hand after
> upgrading (both are regenerable; the PFB response can alternatively be `mv`'d to
> `{data_path}/cache/pfb/`). A large stamp cache can instead be **re-keyed without
> re-extraction**: every old sidecar records `h5_paths`, and the new name is exactly
> `sha256(json.dumps(h5_paths).encode()).hexdigest()[:12] + ".npy"` — rename each
> `.npy`/`.json` pair accordingly and move it under `{data_path}/cache/stamps/ed_<fp12>/`
> (the `<fp12>` is the same 12-hex fingerprint already sitting in the old directory's
> `<csv_stem>_ed<hash12>` name — no need to re-derive it).
> Stamps inside a pinned `--preprocess-output-dir` are orphaned in place the same way (the
> planner now looks for content-hashed names in that directory too). Leaving old stamp
> trees in place transiently doubles the stamp footprint on scratch while the new cache
> warms. And don't resume a `--save-tag` started pre-#412 across the upgrade: resume and
> supersede both key on `npy_path`, so such a run re-preprocesses and re-infers every
> cadence at the new paths while the old-layout rows under that tag stay live — start a
> fresh tag instead.

> **Migrating to file-derived cadence geometry (#458/#459).** The serialized inference
> config now includes the backend bandwidth and defaults to a file-derived coarse width.
> Inference ignores coarse widths and backend bandwidths stored with the model. Released
> weights therefore tile the affected 2016 files at 1 033 216 fine channels per coarse
> channel by default, with either Hub artifacts or `--config-path`. The half-bin tolerance
> applies at both ends of the band, and the tiling must have an even width and no trailing
> partial coarse channel. These checks change the stamp-cache and manifest fingerprints,
> including for runs with an explicit override. Old default cache directories are orphaned
> in place. Cadences are re-extracted under a new `ed_<fingerprint12>` directory. A pinned
> `--preprocess-output-dir` checks the new fingerprint against old sidecars and re-extracts
> in place. Use a fresh `--save-tag` after upgrading to keep rows keyed to the earlier
> stamp paths separate. At the same tag and stamp path, a preprocessing skip supersedes
> the prior manifest and candidate rows.

## Model loading

### Artifact resolution: local paths or the HuggingFace Hub

Inference needs three artifacts — the encoder, the Random Forest, and the training run's
`config.json` — plus an optional fourth, the probability calibrator
`rf_calibrator.joblib`, present only for runs whose training kept one (the downloaded
config's `rf.calibration_active` records which; a Hub download fetches it best-effort
alongside the RF). They come from local disk **or** the HuggingFace Hub, resolved *before*
validation by `hf_hub.resolve_inference_artifacts(args)` (called from `main()` immediately
after argument parsing). The trio is **all-or-none**
([`src/aetherscan/hf_hub.py`](../src/aetherscan/hf_hub.py)):

- **All three local paths given** (`--encoder-path` / `--rf-path` / `--config-path`) → used
  as-is; any `--hf-revision` is ignored (logged). The offline / cluster path.
- **None given** → the artifacts are downloaded from the Hub and their cache paths are written
  onto `args`, exactly as if passed on the CLI, so validation / `apply_saved_config` / model
  load run unchanged. The resolved revision is also written to `config.hf.revision` for
  provenance in the saved inference config.
- **A partial set (one or two paths)** → left untouched; `collect_validation_errors` reports
  the missing ones. Mixing local and Hub-sourced artifacts would silently pair mismatched
  models, so it is rejected rather than half-resolved.

When downloading, the **revision** is chosen by `resolve_hf_revision` in precedence order:

1. **`--hf-revision <tag>`** — an explicit revision (a training tag `train_20260101_120000`, a
   release tag `v1.0.0`, or a commit); returned as-is, existence checked by the download itself.
2. **`v{__version__}`** — the version-coupled default. When the package is an **installed
   release**, `version_default_revision()` returns `f"v{__version__}"`, so
   `pip install aetherscan==1.0.0` + bare inference pulls exactly the `v1.0.0` weights. The
   guard is strict — only a `vX.Y.Z` version matches (`_SEMVER_TAG_PATTERN`). Source-tree /
   container runs (`PYTHONPATH=src`, the NGC image) have no installed distribution, so
   `__version__` is the `"0.0.0.dev0"` fallback
   ([`__init__.py`](../src/aetherscan/__init__.py)); `.dev` / `rc` / `post` pre-releases also
   fail the match — all fall through to step 3. This is deliberately **not** existence-checked:
   an installed release whose weights tag is missing must fail loudly (the release blessing
   step was skipped), never silently pull some other version.
3. **Newest `vX.Y.Z` release tag at or below the local release ceiling** (#424;
   `select_default_revision` bounded by `release_ceiling()` — the ceiling comes from a real
   installed `__version__`, else the source checkout's `pyproject.toml`, with a `.dev`/`rc`
   version excluding its own base per PEP 440 and `.post`/local including it). Numeric
   comparison, so `v1.10.0 > v1.9.9`; training tags never name the default download — a
   no-artifact inference download requires a blessed release tag. When no tag qualifies under
   the ceiling, raises `RuntimeError` with guidance **naming the ceiling** — resolution never
   silently takes a newer tag.

Downloads go through `hf_hub_download` (revision-pinned, cached under `HF_HOME` /
`~/.cache/huggingface`; repeated runs hit the cache); the public repo needs no token. Under the
NGC container, `utils/run_container.sh` binds and forwards `HF_HOME` when set — it must be an
existing absolute directory (the wrapper fails fast otherwise); point it at scratch so the
downloaded weights persist and do not fill `$HOME`, see
[`GPU_RUNTIME_GUIDE.md`](GPU_RUNTIME_GUIDE.md). The repo
defaults to `config.hf.repo_id` (`zachtheyek/aetherscan`), overridable with `--hf-repo-id`.
[`RELEASE.md`](RELEASE.md) covers how this revision couples releases to weights.

### Loading the resolved artifacts

`InferencePipeline.__init__` → `init_models()` loads the two models from the (now populated)
paths:

- `--encoder-path` → `tf.keras.models.load_model` **inside `strategy.scope()`** (the hard
  rule: all TF model creation/loading happens in scope so variables are mirrored across
  replicas). The `Sampling` layer is registered serializable, so no `custom_objects` needed.
- `--rf-path` → `RandomForestModel.load()` (joblib). When the saved config records an active
  calibrator (`rf.calibration_active`), `rf_calibrator_{tag}.joblib` is loaded from the same
  directory. A missing, unreadable, or unusable calibrator, or one whose method differs from
  the recorded method, raises an error during model loading and prevents uncalibrated scoring.
  The command handles this like other model-load failures (catalogue runs load models after
  submitting the first cadences), with up to `inference.max_retries` attempts in total
  (three by default, the first included), `inference.retry_delay` apart, before exiting with
  status 1 if the error persists ([#630](https://github.com/zachtheyek/Aetherscan/issues/630)
  tracks making these refusals permanent at once). The saved
  `rf.latent_variant` / `rf.active_dims` drive how features are rebuilt from the encoder
  outputs (never hardcoded — see candidate scoring below), and `_check_rf_feature_layout()`
  cross-checks them against the loaded forest via **three complementary checks** (#282/#318),
  each no-opping when the forest lacks its signal (so they only get stricter as a forest
  self-describes). **(1) Feature count** — the config variant's expected feature count vs the
  forest's `n_features_in_`, catching a different-width mismatch (a `z_mean`=48 config against a
  `z_mean_logvar`=96 forest) at load time; no-ops on a forest with no `n_features_in_`.
  **(2) Variant identity** — the forest's `aetherscan_latent_variant_` stamp (written at train
  time) vs `rf.latent_variant`. This catches what the count check cannot: `z`, `z_mean`, and
  `z_aug` are all `num_observations × latent_dim` wide, so a config declaring one while the weights
  were fit on another passes the width test *and* sklearn's own check, and inference would
  otherwise silently score the **wrong representation**. **(3) Active-dims identity** — the forest's
  `aetherscan_active_dims_` stamp vs `rf.active_dims`, checked only for `z_mean_logvar_active`
  (whose `log_var` columns are active-dim-indexed), where two equal-length dim *sets* share a
  feature count yet select different columns (compared as sorted sets, so a reordered-but-equivalent
  `active_dims` doesn't false-trip). Forests trained before #318 (including the released v1.0.0
  weights) carry no stamps, so checks 2–3 no-op on them. The guard fires on mixed
  `--config-path`/`--rf-path` from different runs, a hand-edited config, or the likeliest slip —
  pointing `--rf-path` at a sibling `random_forest_{tag}_{variant}.joblib` sweep artifact in the
  same directory under the same tag (same run, same tag, wrong representation — the case checks 2–3
  exist for); never on the sanctioned HF path (which ships the winning forest with its own config).
- `--config-path` → the training run's `config_{tag}.json`, layered onto the singleton by
  `cli.apply_saved_config()` **before validation** so shape-critical fields
  (`width_bin`, `stamp_width`, `latent_dim`, `dense_layer_size`, ...) match what the encoder
  was trained with. Layering is **allowlist-only** (#303): exactly the
  model-contract / result-affecting fields layer — the whole `beta_vae` section, the RF's
  deployed-representation contract (`latent_variant` / `active_dims` / `calibration_active`
  / `calibration_method`), the data fields `downsample_factor`, `width_bin`,
  `num_observations`, `time_bins`, `normalization`, and `normalization_version`, and the
  fingerprinted inference settings (such as the decision rule, thresholds, `mc_draws`, and ED
  parameters) except `encoder_path` and `rf_path`, which are resolved for the current host,
  the per-file coarse-channel geometry settings, and the runtime encoder batch size.
  Everything else — paths, `gpu`, `manager`, `db`/`logger`/`monitor`, `hf`, `training`,
  `reproducibility`, and `checkpoint` (most damagingly `save_tag`: layering it would make an
  inference run masquerade under the training run's tag, corrupting DB provenance and
  output paths) — never layers, so a config saved on a bigger host can no longer import its
  pool sizing or batching; every ignored saved field whose value differs from the resolved
  one is logged as a startup diff line. Both inference fingerprints include the four data
  geometry fields. Inference always restores the normalisation mode and version, using
  `legacy_split` and version 1 for omitted keys. The scoring fingerprint includes those
  two fields only for non-legacy modes, so existing legacy runs retain their resume
  fingerprints. The preprocessing fingerprint covers raw power stamps, which can be
  reused across normalisation modes (see [`CONFIG_AND_CLI.md`](CONFIG_AND_CLI.md)).
  This run's resolved save_tag (the `{command}_{datetime}` tag set once in `main()`) stays
  authoritative.

`collect_validation_errors` enforces the trio all-or-none (a partial set is the error above);
every path that *is* set must exist on disk. The three artifacts should carry the same training
tag; nothing enforces it yet (`# TODO` in `inference_command`), so mismatched encoder/RF pairs
are on the operator.

### Tag-dedup guards

Immediately before command dispatch (post-validation, post-DB-init, pre-any-work),
`tag_guards.enforce_tag_guards(args)` hard-stops a run whose **explicitly-provided**
`--save-tag` collides with a previous run's state
([`src/aetherscan/tag_guards.py`](../src/aetherscan/tag_guards.py)) — the stale-artifact
confusion that used to force manual `test_vNN` incrementing. For inference the collision
markers (`find_inference_tag_collisions`) are:

- the saved `config_{tag}.json` — written only at the very end of a successful pass, so it
  marks a *completed* run and is always a collision; and
- on the **legacy `--test-files` path only** (no `inference_cadences` manifest rows),
  non-superseded `inference_results` rows for the tag.

Manifest rows are deliberately **not** a collision: they mark an in-progress streaming run that
the resume flow below consumes, so same-tag DB state there is expected. `--force-tag` overrides
this previous-run guard. (The same module also guards
training tags and, under `--hf-upload`, checks the Hub for the tag at startup rather than after
~30 h of training — measured on the 20-round pre-#372 default; a 50-round run is
proportionally longer.)

Starts with the same prefix in the same second can resolve to the same tag. Startup takes the
tag's advisory lock before opening the log, and a second writer is refused even with
`--force-tag`. The lock covers in-process retries. On a local file system, forked children can
keep it after the main process exits: the workers of pools created in the main process (the
energy-detection pool and, on the legacy `--test-files` path, `load_inference_data`'s chunk pool),
where the multiprocessing start method is `fork`, the Linux default. Spawned children and those
started by exec do not inherit it. On a file system without `flock` support, startup warns and a
second start can use the same tag.

## The streaming loop

`_run_streaming_csv_inference()` (main.py) is the production driver:

1. **Resume filter.** Require `db.flush()` to succeed so rows queued by an in-process retry
   are visible. With receiver-region skipping enabled, check the recorded receiver bands
   of inferred rows by cadence identity before comparing paths or fingerprints. A changed
   label requires a new `--save-tag` even when the path or fingerprint also changed, and so
   does an inferred row under the current fingerprint that has no readable band or cadence
   identity. A refusal or failure recorded for a planned cascade cadence under another
   stamp name in the same directory (its label, the receiver table or the setting has
   changed since) is marked superseded,
   because the cadence is planned again under its present path; a path that also holds an
   inferred row or another cadence's row is left as it is. Then
   every unit with a live `status='inferred'` row in `inference_cadences` for
   `(tag, npy_path)` is skipped outright — **but only if that row's stored
   `config_fingerprint` matches the current run's
   `run_state.inference_config_fingerprint(config)`** (#129). On a match, its stored aggregates
   (`n_stamps`, `n_candidates`, confidence summary) fold into the run totals and the viz
   collector; on a mismatch the cadence is re-inferred instead of reused, so a reused
   `--save-tag` with a changed inference config (threshold / model / geometry) never serves
   stale results. Before scheduling work, the run refuses a tag that has any live
   `inferred` row outside the planned stamp paths with a different fingerprint. This
   includes a subset rerun with changed scoring settings and a rerun whose new
   preprocessing settings move stamps to a different cache path. Use a new `--save-tag`
   or the original settings. The supersede step retires each old row when its cadence
   is rescored.
2. **Persistent worker pool first.** `preprocessor.start_energy_detection_pool()` starts the
   single pool that serves energy detection *and* stamp extraction for the whole run —
   started from the main thread before any background thread exists (forking after threads
   spin up risks children inheriting mid-operation locks).
3. **Models load once** (`InferencePipeline`), reused by every cadence — constructed AFTER
   the first prefetch is submitted (#298), so the 10–60 s encoder+RF+calibrator load hides
   under the first cadence's energy detection. The distributed encode step is a
   lazily-built, cached `tf.function` — repeated `run_inference` calls reuse a bounded set
   of traces (fixed per-replica batch shape) instead of retracing per cadence.
4. **Prefetch depth = `inference.prefetch_depth`** (default 4 — the #406 grid searches
   on the full 350-cadence /datag subset, cold stamp cache per run, identical science on
   every run: depth 4 beat depth 3 under BOTH the pre-#401 strict-order loop (11,427 s
   vs 12,561 s, −9.0%) and the post-#401 completion-order loop (9,755 s vs 10,227 s,
   −4.6%; depth 5 regressed to 10,420 s), with observed RAM peaks moving only
   207 → 215 GB). The post-#401 margin alone sits inside the ~10% run-to-run band
   documented for the micro-benchmarks ([`BENCHMARKING.md`](BENCHMARKING.md)), applied
   here as the working band for whole-run wall-clock — the default rests on the sign
   agreeing across both grids. Historical context: the
   #301 8-cadence A/B that set the old default 3 measured depth 2 → 3 at ~10–20%.
   The main loop keeps that many `_prefetch_cadence` futures in flight on daemon threads. Each
   preprocesses AND loads/normalises its cadence (`load_inference_data(path, parallel=False)`:
   the sequential vectorized branch, since the persistent energy-detection pool already
   owns the CPU) — consumed in **completion order** (#401): the main thread takes
   whichever future finishes first and submits a replacement immediately, so one
   straggler (a 30-minute RFI-dense preprocess, a 10-minute load of a monster stamp
   array) never head-of-line-blocks the other slots into idleness. (Under the old
   strict-catalog-order consumption, the depth-3 baseline run measured 12% of its wall —
   1,511 s — with ZERO preprocessing running while finished slots waited behind a
   straggler.) Per-cadence results are identical at any depth and any completion order:
   seeding and the reference-cloud reservoir use content-derived keys. Manifest and database
   insertion order and log interleaving can vary. Resume and queries key on `(tag, npy_path)`.
   Each unit of depth overlaps disk-bound energy detection with decompression-bound extraction and the serial per-cadence sections, at
   the cost of one in-flight cadence of RAM (up to ~65 GB for RFI-dense C-band
   cadences). Each in-flight `observation_robust_log` transform uses a reusable float32
   scratch buffer of up to 256 MiB (or one cadence if larger) plus small block-local
   reductions, independent of the chunk or file size. The input, normalised stamps,
   and returned parameter pairs still scale with the number of stamps loaded.
   A catalog-derived RAM preflight (#408) runs at startup: it estimates
   (depth + 1) in-flight cadences of the largest per-band worst-case footprint among the
   bands actually present in the pending catalog (C ~65 GB / L ~15 / S ~12 / X ~8,
   observed tails from the subset benchmark; unknown bands assume the C figure) and logs
   a WARNING with a suggested `--prefetch-depth` when that exceeds ~90% of host RAM —
   deliberately warn-only, never a clamp, so cross-host wall-clock comparisons stay
   comparable. The inference thread retries a transient prefetch load failure and records
   a permanent prefetch failure directly, using the per-cadence handling below.
5. **Per-cadence inference** (`main.py:_infer_cadence`):
   - provenance derived from the group key + metadata JSON
     (`preprocessing.derive_cadence_provenance`): target, session, band, stripped catalogue
     identifier (`catalog_cadence_id` in SQLite), header `tstart`, first `.h5` path, and
     the per-stamp center frequencies;
   - the prefetched snippet array is consumed directly (see step 4). The [model's
     normalisation](PREPROCESSING.md#normalisation) enters the scoring fingerprint for
     non-legacy modes. The stamp cache stores linear power and can be reused across modes;
   - `run_inference()` (below) stages candidate rows, and the streaming loop stages the
     `status='inferred'` manifest row with the aggregate stats;
   - the database writer supersedes the previous results and manifest and inserts the fresh
     rows in one durable transaction (#462). A failed transaction leaves no partial cadence
     and the pass reports a failure for retry.
6. **Stamp-cache pruning (#302; default flipped OFF by #399).** With
   `inference.prune_stamps` resolved ON (the `None` default is OFF — stamps are retained;
   `--prune-stamps` / `--no-prune-stamps` set it explicitly), each cadence's multi-GB
   stamp `.npy` is deleted after the writer acknowledges the cadence transaction and viz
   collection runs. A failed or timed-out acknowledgement keeps the stamps. **The default
   trade (#399):** keeping the cache costs ~1 GB/cadence
   average on disk (380 GB for the 350-cadence subset benchmark) and buys free re-scores —
   preprocessing is the measured bulk of inference wall time (25.8k stage-seconds of the
   subset run's 12.6k-second wall), and any rerun under the same ED config (new weights,
   threshold sweeps) skips it entirely via the content-addressed cache, so the default
   favors the common subset-scale iteration loop. Pruning exists for catalog scale:
   without it a full catalog writes ~30–90 TB of stamps and dies on disk after a few
   hundred cadences — **catalog runs must pass `--prune-stamps`** (the run start logs a
   loud reminder when pruning is off). The metadata `.json` always stays (provenance,
   viz, resume guard), resume rides the DB row, and only stamps **this run extracted** are
   ever pruned — tracked by an in-process set on the preprocessor, so a genuinely handed
   cache (extracted by another process/operator) is never deleted, while a cadence *this*
   run extracted then failed-and-retried IS pruned on success (a per-attempt
   `freshly_extracted` flag alone would leak it forever, #305). Before deletion each
   candidate's snippet (~196 KB) is snapshotted into an atomic `.candidates.npz` sidecar and
   the viz collector pools the global top-K stamp pixels (~2.4 MB, persisted across the
   in-process retry attempts), so candidate figures and the stamp gallery survive pruning;
   `'failed'` cadences keep their stamps until they succeed. Best-effort: any pruning
   failure keeps the stamps and the run continues. Both `prune_stamps` and
   `inference_viz_scope` sit in `run_state.py`'s fingerprint denylists, so fingerprints —
   and hence resume rows and cache directories — are unchanged. The trade: cross-run
   re-scoring under a new tag re-pays extraction for pruned cadences; same-run resume/retry
   is science-unaffected. **Limitations** (viz-only, graceful): a cross-*process* relaunch
   can't recover an earlier process's pruned pixels, so the stamp gallery may show blank
   columns for earlier-run cadences; and two runs sharing the default cache dir with pruning
   ON can race (one deletes/overwrites a `.npy` or `.candidates.npz` another is mid-read of —
   contained, self-heals via retry) — and since #412 that dir is shared by *every* catalog,
   so this now covers concurrent runs over differently-named catalogs that overlap in `.h5`
   files, not just reruns of one catalog. Run concurrently in one dir only with a per-run
   `--preprocess-output-dir` or with pruning left at its off default (a deliberate design
   choice — cross-process file locking was deferred as disproportionate for a self-healing,
   science-neutral race).
   > **Considered and rejected: per-cadence stamp caps (#402).** The runtime heavy tail
   > is driven entirely by a handful of RFI-dense cadences — per-cadence stamp counts in
   > the subset benchmark spanned 168 (median) to 329,749 (max: BOL520, C-band,
   > 8438 MHz), and every downstream cost (extraction, load, encode) is linear in stamps.
   > Capping stamps per cadence (top-K by detection statistic) would bound those tails,
   > and was **rejected**: a real signal co-located with dense RFI could rank below the
   > cap and be dropped before the RF ever scores it — sensitivity in RFI-dense cadences
   > is exactly what a survey search cannot silently trade away (primary reason).
   > Secondary: a cap enters the ED fingerprint, invalidating every existing stamp cache
   > on adoption. Recorded here so the option isn't re-litigated from scratch each time
   > the tail bites; the sanctioned tail mitigations are prefetch depth +
   > completion-order consumption (#401), which hide the stragglers instead of
   > truncating them.

7. **Failure containment.** The streaming driver records cadence input failures as
   `status='failed'` in the manifest with their reasons. The legacy path logs and records
   file failures in the run's error summary. Both paths continue scoring other
   inputs and report permanent and unresolved transient failures separately before
   exiting non-zero.

   | Cause | Class | Streaming path | Legacy path |
   | --- | --- | --- | --- |
   | Stamp file missing at load time or read fails | `NoInferenceDataError` | Transient. Retry on the inference thread in the same pass, then on a later pass if attempts remain. | Transient. Log at ERROR and retry the file if attempts remain. |
   | Wrong array rank, unsupported stored width, empty row selection, or failed normalization spot-check | `InvalidInferenceDataError` | Permanent. Record the reason and skip the cadence on later passes in this invocation. | Permanent. Log at ERROR and skip the file on later passes in this invocation. |
   | All rows rejected, or invalid stamp index count, bounds, or uniqueness | `PermanentCadenceInferenceError` | Permanent. Record the reason and skip the cadence on later passes in this invocation. | Permanent. Log at ERROR and skip the file on later passes in this invocation. |
   | Per-stamp frequency count differs from the stamp file row count | `PermanentCadenceInferenceError` in streaming | Permanent. Record the reason and skip the cadence on later passes in this invocation. | Warn and score the file. Legacy scoring uses the stamp pixels alone. |
   | Database writer failure or unknown commit outcome | `DatabaseWriteError` or `DatabaseCommitOutcomeUnknownError` | End the run without retrying or recording an input failure. | End the run without retrying or recording an input failure. |
   | Other operational failure during inference | Other exception | Transient. Retry on a later pass if attempts remain. | Transient. Log at ERROR and retry on a later pass if attempts remain. |
   | No inputs produced for inference | Run-level no-work error | An empty catalog or a catalog producing no stamp files raises `NonRetryableInferenceError`. | An empty input list ends the run without retrying. If every configured file failed permanently, the run reports zero scored rows and lists their reasons before exiting 1. |

8. **Finalization.** On a pass with no unresolved transient failures, the reference cloud
   is MC-scored and persisted (`finalize_reference_cloud()`, best-effort — see below).
   If nothing is pending and the snapshot contains reject rows, the pass loads the models
   once to finalize the cloud only if the cloud file is missing or older than the snapshot.
   On a laptop SSD, the reviewer measured about 4.6 MB and 25 ms per snapshot write at
   default capacity with 41,000 covered cadences.
   With `inference.inference_viz_enabled`, `render_inference_visualizations()` then draws
   the whole suite, with each figure individually exception-guarded. The `candidate_events` stage
   runs after `candidate_triage` and writes the event reports and figures using the active run
   configuration.

   The command saves its config snapshot, logs the scoring summary, and posts the run
   reports before returning a non-zero status for permanent failures or exhausted retries.

The retry loop wraps all of it: transient failures (I/O hiccups, GPU errors) retry up to
`inference.max_retries` with `inference.retry_delay` between passes. SIGINT and SIGTERM
unwind to main-thread cleanup and exit with status 130 and 143, respectively. The watchdog
separately bounds unwind and cleanup. Prefetch threads waiting on a terminated
energy-detection pool cannot hold up interpreter exit. See
[`RUNTIME_SERVICES.md`](RUNTIME_SERVICES.md#signal-handling).

State-based resume (stamp `.npy` for preprocessing, manifest rows and the reference-cloud
snapshot for inference) lets the in-process retry loop pick up where the last pass died.
A full relaunch mints a fresh datetime
tag, opens a fresh log, and starts clean on the scoring side. Its preprocessing reuses the
fingerprint-scoped stamp cache automatically (see the output-directory paragraph above).

## The tile-grid proposal (experimental)

By default, the tile-grid proposal scores every fully contained tile on a regular grid over a
cadence's recorded band. It lets the model consider signals without requiring them to trigger the
energy detector first. It reads the six observations in blocks and keeps the raw pixels
for candidates.

Run a catalog with `inference --inference-files catalog.csv --proposal tile_grid` and your
usual model and run options. A saved configuration that carries the setting restores it, and
the command line overrides it. After loading the saved configuration and before GPU setup,
validation checks the configuration: the model's five dimensions are positive integers (six
observations of sixteen time bins, a stamp as wide as the model's input, a downsample factor
that divides the stamp width and leaves 512 frequency bins),
`inference.cadence_expected_obs` equals the observation count, and the grid step is usable.
Other values of the wrong type in a hand-edited saved configuration are not all reported
as validation errors (#648). The files of a cadence are counted later, when the cadence is
planned. Validation also requires
`--inference-files` with `--proposal tile_grid`: the grid is read from a
catalogue's raw observations, and `--test-files` scores stamp files that already exist. Tiles
start at fine-channel index zero and advance by
`--overlap-fraction` times `--stamp-width`, truncated to an integer number of channels.
With overlap search off or a zero-channel offset, the step is the stamp width. When stamps
are stored downsampled (the default) the step must be a multiple of the downsample factor. A band
whose channel count is not a multiple of the step can leave fewer than one step of channels
uncovered after the last tile. All 5,587 cadence units of the production stamp cache have
a channel count divisible by 4,096.

`--skip-receiver-regions` uses the catalogue's band column to select the range and notches
from the shared [receiver table](CANDIDATE_EVENTS.md#receiver-range-and-notch-filter).
The band is read from the cadence group key, so validation refuses the setting unless
`--cadence-group-by-cols` has exactly one band column.
The planner does not check that label against the files' frequencies, so a wrong label can
skip real data without an error, and the sidecar's `receiver_regions` records the applied label.
When skipping is enabled, the command's closing summary reports each band's cadence count, how
many had no searchable tiles or coarse channels, and the minimum, median, and maximum skipped
share among scored cadences. It warns once for each band with no searchable frequency in any
cadence: check the catalogue's band column then. The report covers the cadences planned by the
command's latest attempt, and only if that attempt passed its resume checks. A cadence counts
as left out when that attempt itself refused it for lack of searchable frequency. Such a
refusal is never resumed from the manifest: the cadence is examined again by every attempt and
relaunch that reaches it, and the warning repeats when the new attempt reaches and refuses
every planned cadence of the band. The report takes refusals from the attempt, not from the
manifest, whose rows do not say which attempt or label they belong to. A score counts when the
manifest holds it under the current configuration and the planned label. After an attempt that
failed part-way, the cadences counted as left out are the ones that attempt reached. The report
is also made when every attempt failed, and before the exit after a permanent failure such as
"No cadence results produced by preprocessing". It is not made when the command ends before its
summary: after a database write failure, an interrupt, or a failure to save the configuration
file.
A tile spans the closed interval from its first channel's frequency to its last channel's
frequency, ordered low to high. The planner skips a tile entirely outside the receiver's
range or entirely inside one notch. Tiles that straddle an edge are kept. An unknown or
missing band label keeps the full grid and is logged as a warning once per label per run.
The planner logs the skipped and full grid counts for each grid it filters. The setting is
off by default and applies to both proposals. The cascade applies the same whole-extent
test to coarse channels, detection windows, and stamps. See
[receiver-region skipping in preprocessing](PREPROCESSING.md#receiver-region-skipping)
for the cascade's sidecar, manifest counts, and `skipped_no_searchable_channels` status.
The event list's report-time flags take an extent one channel further (their last channel is
exclusive), so at an edge the two rules can differ by that channel: a tile the planner keeps is
never flagged, and a tile it skips would have been flagged unless only that one channel reaches
past the edge. The injection-recovery tool applies the setting for both proposals
([INJECTION_RECOVERY.md](INJECTION_RECOVERY.md)). The location probe does not yet, and refuses
a config that has it on.

The default artifact directory is `{data_path}/cache/tiles/<tag>/run_<fingerprint>/`, where
`<tag>` is the run's display tag (the save tag with the machine's name in it, as in the
names of a run's other files) and `<fingerprint>` is the first 12 hex digits of the
inference fingerprint. Passing `--preprocess-output-dir X` puts the same
`<tag>/run_<fingerprint>/` subdirectory under `X`. A tile run requires a save tag that
consists of ASCII letters, digits, underscores, periods, or hyphens and is neither `.` nor
`..`. Candidate pixels are scoring results, so each run has its own files even when two runs
share a fingerprint. Each invocation of `inference` resolves its own tag (the prefix and the
start time), so a tile directory belongs to one invocation and its retry passes.

A cadence that passes planning has a JSON sidecar with the geometry and the starts and
center frequencies of its grid tiles, ordered by start channel. Indices are positions in this
list of kept tiles.
With skipping enabled, the `receiver_regions` record gives the normalized band label (`band`),
whether it is known (`known_band`), its `range_mhz` and `notches_mhz`, and the full grid and
skipped counts (`n_grid_tiles` and `n_skipped_tiles`). For an unknown band the range is null,
the notch list is empty, and zero tiles are skipped. A cadence with no searchable tiles
receives the manifest status `skipped_no_searchable_tiles`.
Cadences with candidates also have a `.candidates.npz` containing raw pixels indexed by tile
number. The `.npy` path is the database key and provides the stem for both sidecars.
A tile run writes no stamp file. It uses its directory only if the directory is new, empty, or carries the `.tile_grid`
marker that a tile run writes there once it has planned a cadence; it refuses a directory
that holds anything else, and a stamp file at a planned tile path. An energy-detection run
given a directory with the
marker refuses it before it writes anything. Each of these refusals ends the command without
a retry. The checks run when a run plans its cadences, so two runs started into each other's
directory at the same moment are not protected.

Before reading tiles, inference checks that the sidecar names the tile proposal and the
ordered observation files, matches the inference fingerprint, and records the expected
width, stride, and centre frequencies for the planner's resolved geometry, and one identity
per observation file.
With skipping off, the starts must equal the full grid and the sidecar must omit
`receiver_regions`. With skipping on, inference applies the receiver rule to the full grid
and checks that the starts equal the kept grid and that the receiver record matches the
cadence band, receiver boundaries, and counts. A mismatch fails the cadence permanently.

A tile with a non-finite or negative sample, or without a positive one, is not scored: it
fails the same validity rule as a stamp, and it is counted as rejected.

A `preprocessed` row counts all planned tiles in `n_stamps`. An `inferred` row counts
scored tiles in `n_stamps` and candidates in `n_candidates`. Its confidence summary reports
the planned `n_tiles` and the count of invalid tiles as `n_load_rejected`. When some tiles
fail the validity filter, the inferred row also lists `rejected_tile_ranges`, the maximal
runs of consecutive indices in the sidecar's kept tile list as inclusive `[first, last]`
pairs. If the sidecar has `receiver_regions`, the inferred row also includes the applied
normalized label (`receiver_band`) and the counts `n_grid_tiles` and `n_skipped_tiles`.
A failed tile cadence records the planned count and its failure reason.
Inference resumes a completed cadence under the same configuration. With receiver-region
skipping enabled, the applied band recorded on the inferred row must match the current
catalogue's normalized label. A changed label or an unreadable `receiver_band` requires
a new `--save-tag`.
If a completed tile cadence is missing from the reference-cloud snapshot,
inference records a known gap and skips rescoring it. A tag that already holds a completed
(`inferred`) cadence from another configuration, a changed inference setting or an
energy-detection run, trips the existing guard for a different inference configuration.
Use a new `--save-tag` for the changed run. The guard compares inference fingerprints, which
do not cover the forest settings that a model's saved configuration restores (#644).
(A tag that holds only failed or refused cadences from the other configuration is not
refused; its cadences are scored again.)

The block size fits whole encoder steps into a 1 GiB stored-tile budget, with at least one
step. Each encoder step holds the number of replicas times the per-replica inference batch
size. With the defaults and five GPUs, 5,120 stored-downsampled tiles take 1.01 GB.
Blocks never span a gap in the kept grid. A jump of more than one grid step starts a new block.

One persistent pool starts before cadence prefetch and model loading. It reads and normalizes
tiles into two slots in main-process-owned shared memory. Each slot has a raw float32 block at
the stored width and a normalized float32 block at the model width. Workers receive their
settings and buffer names explicitly and do not rely on a forked copy of the parent. Each
reading worker opens its observation file for the task with an HDF5 chunk cache sized from
the file's layout. The parent computes that cache size once per file per cadence. The main
process scores in grid order with up to two blocks in flight within that cadence. With one
process, reading and normalization run sequentially in the main process with local arrays.

The shared memory is two slots × (raw block + normalized block), or
`2 × block_tiles × observations × time_bins × (stored_width + model_width) × 4` bytes.
At the default downsampled width this is about 4.03 GB. At native width with five GPUs, 1,280
tiles require about 2.01 GB raw plus 0.25 GB normalized per slot, or 4.53 GB total. Each
reading worker also holds one file's span and, when tiles are stored at model width, an
averaged result one-eighth as large. At the default 2,048-channel stride, the span is 16 ×
10,487,808 native samples, about 0.67 GB for float32 or 1.34 GB for float64. Measured in the
release container (scikit-image 0.25.2), a read task peaks at 0.79 GB for a float32 file and
1.56 GB for a float64 file, its HDF5 chunk cache of 16 to 32 MiB included; the cache follows
the file's chunk layout and can be up to 512 MiB. At most twelve read tasks are in flight (two
blocks of six files), so up to `min(manager.n_processes, 12)` workers read at once: with twelve
or more processes, about 9.5 GB for float32 files or 19 GB for float64 files, plus the shared
memory. Tile mode skips the RAM preflight. A normalization task processes at most 256 tiles and
has its own validity and normalization scratch space. With one process there is no pool and no
shared memory, and the reading peak, block included, is 1.8 GB for float32 files and 2.5 GB for
float64 files.

Three things last for the whole cadence and are not in those figures. The per-tile scores and
latents: about 230 bytes per tile, 0.2 GB for the largest production unit (851,967 tiles),
and twice that for a moment when they are joined at the end. The candidates' raw pixels:
196,608 bytes each (1,572,864 at native width), held twice while the file is written, so
1% candidates on the largest unit is about 1.7 GB, and twice that at the peak. The list of
centre frequencies and the sidecar: about 28 MB and 25 MB for the largest unit.

A tile cadence writes one `pipeline_stages` row per stage. `read_tiles` is the sum of
file-read and tile-copy times. `normalize_tiles` is the sum of normalization task times.
`wait_tiles` measures the time the main process spends waiting for those results and is
zero with one process. The first two stages sum worker time when pooled, so their durations
can exceed elapsed cadence time. `encode`, `rf`, `reference_cloud_snapshot`, and `db_write`
also accumulate across the cadence. All seven rows include `blocks` and `accumulated`
in their metadata. The pooled `read_tiles` and `normalize_tiles` rows also carry
`worker_time`. If a timed cadence fails or is interrupted, these rows hold the sums
recorded up to that point, and the cadence's own stage row carries the failure. A pooled
block that fails during preparation adds no read, normalization or wait time to those
sums, even if some of its reads completed.

About its blocks, the log has one INFO line per cadence (its tiles, blocks and block size);
the per-block progress lines are at DEBUG.

When a cadence is planned, before any header is read, the planner records each observation
file's inode number, size and modification time in nanoseconds in the sidecar. After the
last block, inference takes them again. If a file differs, the cadence fails for this pass:
no candidate pixels and no result rows are published (the sidecar and the cadence's failed
manifest row remain), the error names the file and both sets of values, and the next pass
plans the cadence again from the files as they are then. The comparison sees a file replaced
by another one when the inode number, the size or the modification time differs, so also a
restored file that kept its size and modification time. It does not see a file rewritten in
place whose modification time is put back, and neither does the stamp cache's guard, which
compares size and modification time. Nor does it see a file that is replaced and put back
while the cadence is being scored: the two ends are compared. It relies on the file system
reporting the same three
values for an unchanged file; one that does not would fail unchanged cadences in the same
way.

Once the comparison has passed, inference completes the reference-cloud contribution and
saves its snapshot, then publishes candidate pixels and commits the candidate rows and
manifest together. A failure while preparing or scoring a block, a changed file, or a
snapshot that cannot be saved restores the reservoir to its state before this cadence,
including its coverage, and no candidate pixels or results are published for that attempt.
For an ordinary block failure the reader drains outstanding tasks. After a successful snapshot
save, the snapshot and any candidate file already published survive later errors: a retry
replays the scoring, and the reference cloud keeps the first attempt's rows. If the files
changed between those two attempts, these are the rows of the earlier files (#647; the same
holds for energy detection).

If a pool worker exits (killed for memory, or crashed inside an HDF5 filter), the pool replaces
it, but a task it was running never becomes ready, and which task that was cannot be known.
The reader requires a full set of worker process objects at startup. Whenever a wait for a
result times out, it compares the current workers with those original objects and ends the
pass on the first missing one, even if a replacement has the same PID. An exit after
startup is noticed only at such a wait. The cadence stays preprocessed, and
the invocation's next attempt starts a fresh pool. Closing the old pool is quick unless the
worker died holding one of the pool's queue locks (while it waited for a task, or while it sent
a result); then it takes up to twice `manager.pool_terminate_timeout` (10 s each by default). A
worker that dies on the same cadence at every attempt ends every attempt there
(`inference.max_retries`, 3 by default), and the cadence gets no `failed` row: leave such a
cadence out of the catalogue.

The main process queues a block's normalization when it asks for that block. Normalization
therefore does not overlap scoring of the previous block. The pool runs tasks in queue order,
so with six or fewer processes a block's normalization waits behind the next block's reads
when a next block was queued.

The figure suite leaves out the five figures that show energy detection's output (the
statistic's distribution, the hit spectrum, the bandpass flattening, the stamp gallery and
the preprocessing funnel) and says so in one INFO line. The run summary's "stamp storage" is
the size of the candidates' pixel files, which is all a tile run keeps.

The candidate event list joins neighbouring candidate tiles into one event, anchored at the
centre of its representative tile; see [`CANDIDATE_EVENTS.md`](CANDIDATE_EVENTS.md).

What this first version does not do yet (#451):

- The location probe still uses the cascade's placements.

## The GPU stage: `InferencePipeline.run_inference()`

For one cadence's snippet array `(n, 6, 16, 512)`:

1. `_distributed_encode()` (#298) feeds the replicas **directly from numpy slices** via
   `experimental_distribute_values_from_function` — no per-cadence `tf.data` dataset,
   distribution, or iterator rebuild. Every step uses `per_replica_batch_size` snippets
   per replica (default 256). Padding the last step to the same shape makes a stamp's
   latents independent of how many other stamps the cadence contains. The location probe
   uses the same shape to reproduce the pipeline bit for bit. The previous tail buckets
   already preserved catalog-order independence. A small cadence pays for one full
   encoder step. With 5 GPUs and 256 stamps per replica, a 10-stamp cadence uses
   1,270 padded slots. On blpc3 with released weights, after tracing in one process
   with ten 10-stamp files, the median encode time over 8 files was 0.13 s with the
   previous tail buckets (0.13–0.15 s) and 0.51 s with the fixed shape (0.50–0.55 s)
   under either decision rule. A 1,290-stamp cadence, with one full step and 10 tail
   stamps, took 0.59–1.09 s before and 0.85–0.86 s with the fixed shape. The small-tail
   cost is about 0.38 s per cadence, or roughly half an hour over the full survey’s
   4,841 cadences. Each replica gathers its own padded input on the host (48 MiB of
   stamp data per replica at this geometry), which avoids a 240 MiB host copy but not
   the time: the device transfer and the forward still cover the full padded step. The
   output contains only real rows in input order. The loop is a
   **one-step-deep software pipeline** (#301). Step k+1 is dispatched (eager TF enqueues
   its h2d + kernels asynchronously) *before* step k's
   results are harvested, so the host-side d2h + numpy writes overlap the next step's
   device work instead of serializing against it — same tensors, same step geometry, same
   write order; peak memory grows by one step of latent outputs.
2. Each snippet's 6 observations go through the encoder as independent `(16, 512, 1)`
   inputs and come back as the **deterministic posterior parameters** `z_mean` /
   `z_log_var` (#282 — no stochastic `z` ever crosses the GPU boundary; the MC draws below
   are reparameterized in NumPy from these, seeded per stamp). The step runs an
   **encode-only submodel** `init_models` slices from the loaded encoder's first two
   outputs (#301): the discarded `Sampling` draw is a stateful op graph pruning must
   retain, so it used to execute per step per replica for nothing — excluding the sampling
   branch from the traced graph leaves `z_mean` / `z_log_var` as the very same graph nodes
   (a non-functional encoder falls back to the full model). Per-replica results are
   gathered with `experimental_local_results` + `np.concatenate` (cheaper than an NCCL
   gather for the tiny latent payload).
3. **Deterministic score and optional uncertainty.** Inference rebuilds features for
   the saved RF representation and calibrates every probability when a calibrator is
   active. Pass 1 scores every snippet using `z_mean`. Stamps strictly above
   `screening_threshold` (default 0.5) receive `mc_draws` reparameterized samples
   (default 32). The forest scores fixed groups of contiguous trees in parallel with
   `rf.n_jobs`. Each group sums its trees in estimator order, then the scorer sums
   the groups in order and divides by the number of trees. Grouping is fixed across
   worker counts. Row blocks bound temporary memory. Screening, MC, the reference
   cloud, and the location probe all use the same scorer.
4. **Candidate verdict.** The default `inference.decision_score = "deterministic"`
   uses the pass-1 probability, including for stamps below the screen. Set
   `--mc-draws 0` to skip uncertainty sampling. The legacy `--decision-score mc_mean`
   requires a stamp to pass the screen and then uses its MC mean for the verdict.
   This rule requires at least one draw and a screening threshold no higher than the
   classification threshold. A candidate's score must be strictly greater than
   `classification_threshold` (default 0.99) in float32. The manifest uses the same
   comparison and records the selected rule. Saved training configs without
   `decision_score` use `deterministic`.
5. `_write_inference_results()` writes **positives only** to `inference_results` (a deliberate
   size trade — see [`DATABASE.md`](DATABASE.md)). The loader carries each kept snippet's
   original `.npy` row index through scoring. Persistence uses it as `snippet_index` and
   to look up the center frequency in the metadata. Figures use the same index to read
   the raw stamp or its pruned candidate sidecar and to label the frequency axis. A
   per-stamp frequency list with a length different from the full `.npy` permanently fails
   the cadence before scoring. Each result row also carries confidence,
   the flattened 48-dim latent vector (the deterministic `z_mean` rows), the schema-v5
   score columns (`screening_proba`, `mc_mean`, `mc_std`), and full provenance
   (target/session/band/cadence id/per-stamp frequency/observation
   timestamp/`h5` path/tag). Candidate `confidence` holds the decision score. Both MC
   columns are NULL when a candidate was not sampled. Aggregates for *all* snippets
   (count, threshold, above-threshold
   count, mean/min/max, quantiles p01–p99 via `summarize_confidences`) go into the cadence's
   manifest row, so run-level summaries never depend on the positives-only table.

### Interpreting the MC mean and spread

What the MC average *means* depends on the representation the RF was trained on (recorded in
`rf.latent_variant`): trained on sampled `z`, the MC mean is a true **posterior-predictive
expectation** (averaging the classifier over the encoder's posterior); trained on `z_mean`
(+ uncertainty aggregates), MC scoring is a **sensitivity/robustness probe** — how stable the
verdict is under the encoder's own uncertainty. Either way the (mean, spread) pair reads the
same:

| MC mean (p) | MC spread | Reading |
| --- | --- | --- |
| high | low | Strong candidate — confident and stable under posterior perturbation. |
| high | high | The dangerous false positive `p` alone cannot flag: the mean looks confident while individual draws swing wildly. Inspect these first. |
| ~0.5 | low | Irreducibly ambiguous — the model is *certain* it can't tell. |
| ~0.5 | high | Lowest confidence — ambiguous *and* unstable. |

Note that tree disagreement adds no independent signal here — for a forest of binary votes
the vote variance is `p(1 − p)`, a deterministic function of the probability itself; the MC
spread over latent draws is the informative axis.

### The reference cloud

A `(p, spread)` pair is only interpretable against where the *survey* sits, so pass 1 also
feeds a seeded uniform reservoir (`inference.reference_cloud_size`, default 10 000; `0`
disables) over the **rejects'** posterior parameters when MC draws are enabled — deliberately uniform, not
near-threshold, which would bias the cloud toward the boundary and make every candidate look
ordinary. Selection is a bottom-k over per-snippet random keys (#401 — content-derived, so
membership is independent of cadence completion order; see Reproducibility below). After
the last cadence, `finalize_reference_cloud()` MC-scores the reservoir once and persists
`{output_path}/inference_reference_cloud_{tag}.npz` (screening/mc_mean/mc_std arrays, the
reservoir rows' latent `z_mean` features (#397 — the survey-representative latent sample
`candidate_triage` scores OOD against), plus subsample size, rejects seen, root seed, and
draw count), so the candidate uncertainty figure and the OOD triage scores can be
regenerated without re-running inference. Finalization is best-effort, and a failure
degrades the plot.

Before submitting each cadence's results to the database, inference atomically saves the
reservoir to `{output_path}/inference_reference_cloud_state_{tag}.npz` (#493). A snapshot
write failure fails the cadence and is retryable. The snapshot covers cadences with zero
screen rejects too. Complete all parts of a split cadence before offering another cadence.
Only the final part records coverage and publishes a snapshot. After a crash before that
part completes, or after a failure between two parts, replay the split cadence from its
first part on a new pipeline: the reservoir of the old one stays open for that cadence and
refuses every other. The next pass restores the snapshot and keeps the original rows for
each covered cadence it scores again; such a cadence writes no new snapshot.
With a root seed and deterministic scoring, the final cloud arrays are independent of
cadence order and the number of resumes when cadences are offered whole or in back-to-back parts.
Unseeded runs still sample across every covered cadence after a resume, but their arrays can
differ because priority keys and final MC scores use fresh entropy.

If the snapshot is absent or refused for its content, completed cadences under the current
configuration are skipped and recorded as known gaps. Inference attempts to rename refused
snapshots with the `.refused` suffix. If the rename fails, the next snapshot write overwrites
the refused file. A read I/O error fails the pass, leaving the snapshot available for retry.
A completed cadence missing from an otherwise usable snapshot is queued for rescoring if
its stamp file exists. If the stamp file is gone, inference keeps the existing results and
records a known gap to avoid rerunning energy detection. The historical field name
`n_contributing_cadences` counts covered cadences, including those with zero screen rejects.
Consumers compare that count with the inferred-cadence count to annotate a partial cloud.
The snapshot remains available after finalization.

## Reproducibility

Inference re-seeds TensorFlow for each cadence using the root seed and the stamp-cache
digest of its ordered observation paths. Legacy `--test-files` inputs use a digest of
the file's basename and size. Monte-Carlo draws and reference-cloud priorities use
separate streams keyed by root seed, cadence digest, and each stamp's start fine-channel.
Legacy test files without start channels use their original row positions and emit a
warning. Catalog stamp files require a readable sidecar with one `stamp_starts` entry
per original row. The stamp cache re-extracts when this check fails. If scoring encounters
this defect after preprocessing, that cadence fails and the catalog continues. The
reference cloud uses the same MC draws for each stamp and orders selected rows by their
content-keyed priorities. The probe uses the same scorer and keys when given the same
observation paths and stamp center. When draws are enabled, the probe also reports
diagnostic MC statistics below the screen. These draws use the same stamp keys.
Use the same encoder batch shape, artifacts, and runtime settings for comparisons.

TensorFlow deterministic ops are on by default. The flags `--seed` and
`--no-tf-deterministic-ops` apply at runtime, and `--unseeded` opts out of seeded
reproducibility. The inference resume fingerprint includes the seed version, runtime
seed settings, decision rule, thresholds, encoder batch size, and the cadence grid policy. Changing the rule or
encoder batch size reuses the energy-detection cache.

The latent projection figure's non-candidate background sample depends on cadence
completion order.

## The run manifest: `inference_cadences`

One row per (cadence, stage transition), superseding predecessors
(see [`DATABASE.md`](DATABASE.md) for the schema):

| `status` | Written when | Meaning on retry |
| --- | --- | --- |
| `preprocessed` | Stamp `.npy` + metadata land on disk | Preprocessing is done; skip to inference (the `.npy`'s existence is the actual resume key). |
| `inferred` | Inference rows and their aggregates commit together after any enabled reference-cloud snapshot is saved | Cadence fully done. Skip and reuse aggregates if covered or recorded as a known gap, or if the cloud is disabled. |
| `failed` | Inference stage threw for this cadence | Transient failures are re-attempted. Permanent failures are skipped for the current invocation. |
| `skipped_<reason>` | Preprocessing refused the cadence, failed, or yielded no stamps | Input refusals resume when the tag, config fingerprint, and recorded files match. Other skips are retried. |

Each new manifest row with known observation paths carries `cadence_identity`, the full
SHA-256 digest of the ordered h5 path list. The catalogue's
`cadence_key` is a group label based on the selected columns and values. Inference resume
uses `(tag, npy_path)` after checking for receiver-band changes by cadence identity.

Input refusals use `grid_mismatch`, `unresolved_channelisation`, `short_observation`,
or `invalid_observation`. These four are final on resume only if the inference fingerprint
and all six files' paths, sizes, and modification times match the pre-read snapshot.
Preprocessing rechecks cadences whose files were replaced or repaired at the same paths,
or whose older manifest rows lack that snapshot. The resume summary counts reused refusals
separately from completed cadences. Deliberate skips record `status="skipped"` in the span
metadata. Unexpected exceptions record `status="failed"` and remain retryable as
`skipped_preprocessing_error` in the manifest. Other retryable reasons are `no_hits`,
`no_in_bounds_stamps`, `no_searchable_tiles`, and `no_searchable_channels`. See
[Cadence geometry and time rows](PREPROCESSING.md#cadence-geometry-and-time-rows).

The writer commits the `inferred` transition together with candidate rows and supersedes
older rows in that same transaction (`Database.commit_inference_cadence`).
A queue timeout withdraws a cadence request before it executes SQL, and the pass can
record a `failed` row. Once the writer starts, inference waits for the result through
statements and commit. If the outcome remains unknown past the hard deadline, inference
exits nonzero, keeps the stamps, and writes no `failed` row for that cadence. The next
run checks the live `inferred` row and reference-cloud coverage, then reuses the results
or reruns the cadence from the kept stamps.

The `inferred` row's confidence summary records `n_load_rejected`, the number of stamp
rows discarded by the load-time validity filter. Its confidence statistics cover the
rows that reached the scorer. If the filter rejects every stamp, the failure names the
number of rejected rows and the `failed` manifest row retains that count.

## Artifacts of an inference run

| Artifact | Where | Notes |
| --- | --- | --- |
| Stamp arrays + metadata | `{data_path}/cache/stamps/ed_<fingerprint12>/<sha12>.npy` + `.json` | Content-addressed (#298/#412): shared across runs and catalogs with the same ED config — though with pruning ON (#302; OFF by default since #399) each `.npy` is deleted once its cadence is scored, leaving the `.json`. The `.json` carries hit provenance: stamp starts/frequencies/statistics/p-values, ED statistic histograms, the pre-binned `hit_spectrum_hist` + merged hit list and stored `bandpass_envelopes` (#301 — the raw per-hit frequency list is no longer stored; see [`PREPROCESSING.md`](PREPROCESSING.md)), the `.h5` header, the resolved cadence `geometry` including per-file `rows_available`, and the `ed_config_fingerprint` + per-file `(size, mtime)` the resume guard checks (#412). |
| Candidate snippet sidecars | same directory, `*.candidates.npz` | Written by the pruning step (#302): each pruned cadence's candidate snippets (~196 KB each), atomically published; `load_display_cadence` falls back to it when the stamp `.npy` is gone, so candidate figures, event figures, and candidate galleries survive pruning. |
| Candidate rows | `inference_results` table | Positives only, with latents + provenance + the two-pass scores (`screening_proba`/`mc_mean`/`mc_std`, schema v5). |
| Run manifest | `inference_cadences` table | Per-cadence stages, aggregates, durations. |
| Reference cloud | `{output_path}/inference_reference_cloud_{tag}.npz` | MC scores AND latent `z_mean` rows (#397) for the seeded uniform reservoir of pass-1 rejects — the survey background of the candidate uncertainty figure and the reference for survey-OOD triage scores (regenerable without re-running inference). |
| Reference-cloud snapshot | `{output_path}/inference_reference_cloud_state_{tag}.npz` | Retained rejects with keys, latent parameters and screen scores, plus reject count, coverage, known gaps, and configuration identifiers. |
| Config snapshot | `{output_path}/config_{tag}.json` | The resolved (saved-config + CLI) view this run actually used. |
| Figures | `{output_path}/plots/inference/{tag}/` | The visualization suite below also uploads selected figures to the run's Slack thread. |
| Candidate event reports and figures | `{output_path}/plots/inference/{tag}/` and its `events/` subdirectory | Ranked event CSV and JSON, stamp membership CSV, and local PNGs for the first `max_candidate_plots` ranks. [Candidate events](CANDIDATE_EVENTS.md) |
| Resource plot | `{output_path}/plots/resource_utilization_{tag}.png` | Written by the monitor at shutdown. |
| PFB response cache | `{data_path}/cache/pfb/pfb_response_*.npy` | Content-addressed by channelization geometry; one file per `(width, coarse count, taps)`, shared across all `.h5` and all runs. Moved from `{output_path}` into the unified `{data_path}/cache/` root by #412. See [The PFB response cache](#the-pfb-response-cache). |

### The PFB response cache

`{data_path}/cache/pfb/pfb_response_w{W}_c{C}_t{T}.npy` caches the **static PFB coarse-channel
passband response** — the filter shape that `pfb.equalize_passband` divides each coarse channel by
during bandpass flattening. It is **not** a cache of preprocessed `.h5` output: it holds a single
~8 MB array, computed once per channelization *geometry* by an ~`n_chans`-point FFT
(`gen_coarse_channel_response`) and content-addressed by its parameters — `W` = fine channels per
coarse, `C` = coarse-channel count, `T` = `pfb_taps_per_channel`.

- **What hits the cache:** every `.h5` that shares the same `(W, C, T)` channelization — which, for a
  given telescope/receiver/product, is all of them. The first cadence of a run computes the response
  (the one-time FFT — ~7–12 s at GBT scale) and writes the sidecar; every later cadence *in that run*,
  and every *future run* on any `.h5` of the same geometry, reads the cached array instead of
  recomputing.
- **What misses:** an `.h5` with a *different* channelization (different fine-per-coarse, coarse count,
  or `--pfb-taps-per-channel`) is a distinct key and computes + caches its own response. Mixing
  geometries in one campaign simply yields one cached file per geometry — none of them ever collide.
- **What it does and doesn't speed up:** it removes the one-time response FFT from all but the first
  cadence of each geometry. It does **not** change the per-channel flattening cost — `equalize_passband`
  (a vectorized divide) still runs for every coarse channel of every file. So the win is "compute the
  response once, not once per file," not "preprocess each `.h5` once."
- **Tag-independent by design:** the cache key is the geometry, never `--save-tag`, so it is shared
  across runs and never invalidated by a new tag. Because it is content-addressed, a corrupt or
  mismatched sidecar is transparently rewritten — stale-run leftovers are impossible, and the cache is
  safe to delete at any time (it just rebuilds on next use).

## The visualization suite — what each figure shows

[`inference_viz.py`](../src/aetherscan/inference_viz.py) renders at end of run from three
sources: the bounded in-memory `InferenceVizCollector` (per-cadence aggregates + a
first-come budget-fill latent pool, memory O(#cadences), candidates always kept — plus, under
pruning, the bounded top-K stamp-pixel pool, #302), the durable per-cadence metadata JSONs,
and the DB tables — so figures also cover cadences that were skipped by the resume. The
sidecars are **stream-reduced** (#301): each JSON is parsed once, reduced to a bounded ~KB
`CadenceVizSummary` (hit counts, pre-binned histograms, stored bandpass envelopes,
per-cadence top-K stamp representatives), and dropped — the suite used to hold every
cadence's fully parsed JSON (up to ~19 MB each on RFI-dense cadences) for the whole render,
an OOM-class heap at catalog scale; legacy sidecars' raw hit lists are binned at load, so
RAM stays bounded for old catalogs too. `inference.inference_viz_scope`
(`--inference-viz-scope`, default `full`) controls coverage: `new` renders the
metadata-driven figures only for cadences inferred **this pass** — recommended for resumed
multi-pass catalog campaigns, where `full` re-pays the entire catalog's viz tail on every
pass; the DB-sourced candidate figures always cover the whole tag either way. Every figure
is wrapped in `_viz_safe` (log-and-swallow): a plot bug can never kill a science run — and
each figure records its own `pipeline_stages` sub-span, alongside `load_metadata` and
`upload_drain` spans (#301), so the suite's wall is attributable instead of one opaque
`inference.viz` span. Slack uploads go through a single-worker FIFO background
uploader (#298 — figure ordering and API rate unchanged; drained before teardown), and the
per-candidate and event figures render across a forkserver process pool in the TF-free
[`candidate_figures.py`](../src/aetherscan/candidate_figures.py) (empty preload — the
`shap_parallel`/`latent_gif` isolation pattern; per-figure failures degrade the suite
exactly like `_viz_safe`; its metadata-sidecar reads are memoized through a small
`lru_cache`, #301 — sidecars are immutable once published, and candidates cluster on few
cadences). Every real-MHz waterfall in the suite uses that module's shared
`draw_cadence_strip()` helper. The bottom panel of each column carries a
`Frequency (MHz)` title with the MHz value at the **left and right borders** as its only two
tick labels. Bin order is preserved rather than sorted, so a negative `foff` prints those
borders high → low; a stamp with no recoverable `fch1`/`foff` (legacy sidecar) falls back to a
`Frequency (bin)` title instead of a blank axis.

| File | Contents | What to look for |
| --- | --- | --- |
| `ed_stat_distributions_{tag}.png` | Log-log histogram of the D'Agostino–Pearson k² statistic over **all** windows (not just hits), per-ON-file overlay + total, threshold line. | The bulk should be a compact low-k² mass (noise ≈ χ², df=2) with a long RFI tail. The threshold should sit far into the tail: if the noise bulk crosses it, the stamp count explodes; if one ON file's curve is shifted, that file has a bandpass/level problem. |
| `ed_hit_spectrum_{tag}.png` | Hit density vs frequency (MHz), pre- vs post-deduplication — rendered by rebinning each cadence's fine pre-binned `hit_spectrum_hist` (≥ 40× finer than the figure's bins) onto one global axis (#301): visually identical to histogramming the raw hit lists, which the sidecars no longer store. | Instantly shows RFI comb structure (regular spikes) and band edges. Dedup should collapse combs dramatically; a band where post-dedup density is still high dominates your stamp budget. |
| `bandpass_flattening_{tag}.png` | Raw vs flattened integrated spectrum for a few sampled coarse channels, with the removed model (scaled PFB response H or spline fit) overlaid. Rendered from the sidecar's stored `bandpass_envelopes` when present (#301 — zero `.h5` reads at viz time); the live-read path uses stored geometry or resolves it from the observation headers for legacy sidecars. | The flattened spectrum should be level across the channel. Residual scalloping under PFB means the static response doesn't match the recording — check `--pfb-taps-per-channel` or fall back to `--bandpass-method spline` (the log's edge/mid-ratio warning fires on the same condition). |
| `stamp_gallery_{tag}.png` | Top-K stamps by detection statistic (`stamp_gallery_top_k`, default 12), each a 6-observation waterfall strip; overlap-offset copies collapsed first. Cadences pruned in this run (incl. across its in-process retries) render from the collector's pooled pixels (#302); cadences pruned by an earlier *process* (a relaunch-resume) degrade to blank columns. | The cadence layout scientists actually inspect: a real technosignature shows in ONs (rows 0/2/4) and vanishes in OFFs; the top of this gallery is virtually always bright RFI present in all six — that's expected. |
| `preproc_funnel_{tag}.png` | Per-cadence bar funnel: raw hits → merged hits → stamps (incl. overlap copies) → snippets inferred, plus storage per cadence. Past 120 cadences the strongest (by raw hits) keep individual bars and the rest aggregate into one summary bar (#301 — the unbounded figure exceeded Agg's 2¹⁶-px canvas limit past 242 cadences and was silently lost). | Where the volume goes. A weak merge step (raw ≈ merged) means hits are spread out rather than comb-like; snippets ≪ stamps indicates load-time validity rejections. |
| `confidence_distribution_{tag}.png` | P(true) histogram over all snippets inferred this pass (log-y), threshold line, per-cadence overlay when ≤ 10 cadences. | Mass should hug 0 with a thin bridge toward 1. Any mass just *below* threshold is worth manual inspection; a large mass above it usually means model/data mismatch (e.g. wrong config JSON) rather than a sky full of signals. |
| `candidate_frequency_map_{tag}.png` | A dot-histogram (#423): frequencies binned along x, each bin's candidates **stacked bottom-up as dots** so column height reads as candidates-per-bin (log-scale y past 10⁴ total candidates, or past a 400-deep single bin — the trigger that fires on coincidence-heavy runs), **colored by target** with legend labels (top-18 targets by candidate count, distinct hues first + one gray aggregate entry; band is deliberately absent from the legend — x-position implies it), report-excluded ranges (#395) shaded. | The load-bearing read is one TALL, MULTI-COLOR column (#394): the same frequency stacking high across many targets is the multi-target-coincidence signature of a terrestrial transmitter; a genuine technosignature is a short single-color stack. [The RFI-triage report](#the-candidate-rfi-triage-report-utilscandidate_rfi_reportpy) (#396) quantifies the same signal off-cluster. |
| `candidate_gallery_{tag}.png` + `candidate_{i}_{tag}.png` | Gallery of top candidates + up to `max_candidate_plots` (50) per-candidate figures: 6-panel waterfall, its frequency axis labeled with the MHz value at the left and right borders, annotated with confidence, frequency, target/session/band, and the latent bar chart; the gallery's column titles additionally carry the survey-OOD percentile (#397, when the reference cloud carries latents). Sourced from `inference_results`, so resumed cadences are included. Ordered by confidence desc, tie-broken by survey-OOD distance desc then MC spread asc (#397 — within a saturated P=1.000 tie, the candidate least like the survey background reviews first). Report-excluded candidates (#395) keep their saved figures but are dropped from the gallery and the Slack uploads. | The human veto stage. Check the ON/OFF pattern by eye, the frequency against known RFI allocations, and whether the latent vector resembles the true-class latents from training. |
| `candidate_triage_{tag}.csv` | One row per candidate in review order: confidence, MC mean/spread, survey-OOD distance/percentile (vs this run's reference cloud), training-OOD distance/percentile (vs the training run's true-class features from the cluster-local `rf_eval_artifacts` joblib; `z_mean` variant only, gracefully skipped otherwise), and the report-exclusion flag. Not uploaded — Slack surfaces stay image-only. | The triage sheet (#397). OOD scores RANK review order and never gate candidacy — a genuine technosignature is itself OOD with respect to synthetic training data. High survey-OOD = unlike the surveyed sky background; high training-OOD = unlike the synthetic signal manifold. |
| `candidate_events_{tag}.csv`, `candidate_events_{tag}.json`, `candidate_event_stamps_{tag}.csv` and `events/candidate_event_{event_id}_{tag}.png` | The `candidate_events` stage flushes the database and writes the ranked event list, flag evidence, stamp membership, and representative figures using the active run configuration. | Review events across adjacent stamps, including candidates retained in pruned sidecars. [Candidate events](CANDIDATE_EVENTS.md) |
| `candidate_uncertainty_{tag}.png` | Candidate decision score on the x axis with the selected rule's classification threshold. Color shows MC mean and height shows MC spread for sampled candidates. Candidates without MC statistics appear along the bottom. | The reference cloud shows pass-1 probabilities under `deterministic` and MC means under `mc_mean`, with MC spread on the y axis. |
| `inference_latent_projection_{tag}.png` | This run's cadence-level latents projected through the **training run's persisted UMAP** (`umap_cadence_nn*_md*_*.joblib`, located via the training config JSON's `model_path` + tag), over the training embedding as backdrop; candidates highlighted. Skips gracefully if the UMAP is absent. | "Where does real data live relative to the synthetic classes?" Real snippets clustering onto the training false-class region = healthy. Candidates far from *any* training class are the interesting anomalies; candidates inside the false-class cloud are threshold noise. |
| `inference_summary_{tag}.png` | Table-style run card: cadence/snippet/candidate counts (plus excluded vs reported-after-exclusion when `--report-exclude-frequency-range` is set, #395), per-stage durations and throughput from the manifest, per-target/band candidate counts. | The one-glance run report — read it before opening anything else. |

Outside the suite, a streaming-CSV run also closes by writing
`{output_path}/plots/perband_inference_perf_{tag}.png` — per-cadence energy-detection
wall-clock by observing band and against catalog frequency — right after the end-of-run
benchmark report, under the same `--no-benchmark-report` gate and with the same Slack upload.
It is skipped (never fatal) on the legacy `--test-files` path below, which has no catalog CSV
to join against. See [`BENCHMARKING.md`](BENCHMARKING.md#the-per-band-inference-plot-utilsperband_reportpy)
for the figure, the join, and its count guard.

## The candidate RFI-triage report (`utils/candidate_rfi_report.py`)

A standalone, **read-only** review tool over one run's live candidates (#396) — the
off-figure counterpart of `candidate_frequency_map_{tag}.png`. It opens the run DB with a
`mode=ro` SQLite URI, reads the tag's live `inference_results` rows (`prediction=1`,
superseded excluded), and uses only stdlib `sqlite3`/`csv`/`argparse` plus numpy — no
`aetherscan` imports — so it also runs off-cluster against a DB pulled with
`utils/fetch_run_outputs.sh --db`. It reports three RFI signals: **multi-target frequency
coincidence** (binned; `--coincidence-bin-mhz`, `--min-targets`), **known-allocation flags**
(GPS/GLONASS/Iridium bands), and **per-target concentration**. `--exclude-frequency-range
START_MHZ END_MHZ` (repeatable) applies the same report-time exclusion accounting as the
pipeline's `--report-exclude-frequency-range` (#395). It **flags only, never deletes** —
the DB is not writable through it by construction.

```bash
python utils/candidate_rfi_report.py --save-tag <tag>            # on-cluster, default DB
python utils/candidate_rfi_report.py --save-tag <tag> \
    --db-path outputs/data/db/aetherscan.db --csv flagged.csv    # off-cluster, fetched DB
```

The [candidate event report](CANDIDATE_EVENTS.md) groups overlapping or abutting
stamps within each cadence. It ranks events using cross-target recurrence,
allocation overlap, report exclusions, and the receiver's range and notch
filter, with links to the evidence stamps.

## The cascade location probe (`utils/probe_candidate_location.py`)

[`utils/probe_candidate_location.py`](../utils/probe_candidate_location.py) is the command line
for [`aetherscan.location_probe`](../src/aetherscan/location_probe.py), which traces a requested
frequency through one cadence's preprocessing and scoring cascade. See
[the probe's inputs and output fields](BENCHMARKING.md#the-cascade-location-probe-utilsprobe_candidate_locationpy).

## Legacy `--test-files` path

With no catalog list configured, startup validation checks the legacy test files.
`inference_command` then loads each configured test file
(a preprocessed `.npy` under `{data_path}/testing/`) and scores it with the same
`InferencePipeline`. Candidates retain their original row within that file. With several
files, each file's position in `--test-files` selects its seed stream and labels its
`inference.infer_file_{i:03d}` and `.load_lognorm` timings. A single file keeps the
legacy seed stream. File failures follow the classification above. After scoring files,
the pipeline checks a strict database flush before reporting the pass outcome. It then
finalizes one reference cloud from the pass-1 rejects across the scored files when a pass
has no transient failures and at least one file was scored.

## Configuration quick reference

Inference-specific fields live on `InferenceConfig`
([`config.py`](../src/aetherscan/config.py)); routing details in
[`CONFIG_AND_CLI.md`](CONFIG_AND_CLI.md):

| Group | Fields |
| --- | --- |
| Models | `encoder_path`, `rf_path`, `config_path` |
| Classification | `per_replica_batch_size`, `classification_threshold`, `decision_score`, `screening_threshold`, `mc_draws`, `reference_cloud_size` |
| Streaming | `prefetch_depth` |
| Cadence grouping | `cadence_group_by_cols`, `cadence_h5_path_col`, `cadence_expected_obs` |
| Energy detection | `coarse_channel_width`, `coarse_channel_bandwidth_mhz`, `coarse_channel_log_interval`, `bandpass_method`, `pfb_taps_per_channel`, `bandpass_debug_plot`, `spline_order`, `detection_window_size`, `detection_step_size`, `stat_threshold` |
| Stamps | `stamp_width`, `store_downsampled_stamps`, `overlap_search`, `overlap_fraction`, `preprocess_output_dir`, `prune_stamps` |
| Reporting | `report_exclude_frequency_ranges` (#395 — report-time only: filters tallies + Slack uploads, never detection/DB/figures) |
| Visualization | `inference_viz_enabled`, `inference_viz_scope`, `stamp_gallery_top_k`, `max_candidate_plots` |
| Fault tolerance | `max_retries`, `retry_delay` |
