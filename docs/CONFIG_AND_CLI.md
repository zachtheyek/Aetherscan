# Configuration and CLI Architecture

This document explains how Aetherscan's runtime configuration is structured, how CLI
flags map onto it, and how the `train` and `inference` subcommands stay isolated from
each other. Read this before adding a new flag or config field — the patterns below
exist precisely so that one mode's parameters can't silently contaminate the other.
For where config initialization sits in the overall startup sequence (and the singleton
pattern's rules), see [`ARCHITECTURE.md`](ARCHITECTURE.md); for what the individual
training/inference fields *do*, see [`TRAINING_PIPELINE.md`](TRAINING_PIPELINE.md) and
[`INFERENCE_PIPELINE.md`](INFERENCE_PIPELINE.md). The CLI is identical across every install
path (NGC container, conda env, and the off-cluster PyPI package); for choosing and setting one
up, see [`GPU_RUNTIME_GUIDE.md`](GPU_RUNTIME_GUIDE.md) and the README's
[Install From PyPI (pip)](../README.md#install-from-pypi-pip) section.

## TL;DR

| Layer                                                                                    | What it does                                                                                                                                                    |
| ---------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `src/aetherscan/config.py`                                                               | Defines the `Config` singleton and its sub-dataclasses (`TrainingConfig`, `InferenceConfig`, `GPUConfig`, ...). Holds **every** parameter with a default value. |
| `src/aetherscan/cli.py:setup_argument_parser()`                                          | Builds the top-level parser with `train` and `inference` subparsers. Delegates flag registration to the helpers below.                                          |
| `src/aetherscan/cli.py:_add_train_flags_to(parser)` / `:_add_inference_flags_to(parser)` | Register flags onto a given parser. Reused by the main pipeline and by `utils/find_optimal_configs.py`.                                                         |
| `src/aetherscan/cli.py:validate_args(args)`                                              | Cross-parameter and bounds validation. Returns structured `ValidationError`s; the wrapper raises `ValueError`.                                                  |
| `src/aetherscan/cli.py:apply_args_to_config(args)`                                       | Mutates the singleton in place with any non-None overrides on `args`. Three patterns (A/B/C) below.                                                             |
| `src/aetherscan/main.py:train_command()` / `:inference_command()`                        | Read their own slice of the singleton and run the main pipeline.                                                                                                |

Startup flow:

```
  ...
   │
   ▼
sys.argv
   │
   ▼
setup_argument_parser()            ── calls helpers for subcommand flag registration
   │
   ▼
parse_args()                       ── argparse picks the specified subparser; args.command set
   │
   ▼
apply_saved_config(config_path)    ── only runs on args.command == inference and args.config_path
   │                                  is not None:
   │                                  layers the saved JSON's allowlisted model-contract fields
   │                                  onto the singleton defaults (#303); every other saved field
   │                                  is ignored (logged when it differs from the resolved value)
   │
   ▼
validate_args(args)                ── raises ValueError on any failure (no mutation)
   │
   ▼
apply_args_to_config(args)         ── writes non-None args onto the Config singleton
   │                                  (CLI overrides saved config)
   │
   ▼
  ...
   │
   ▼
train_command() / inference_command()
```

Priority order, for the fields a saved config is allowed to layer:

```
runtime defaults  <  loaded config  <  CLI args
```

`apply_saved_config` is **allowlist-only** (#303): a saved training config layers exactly
the model-contract / result-affecting fields — the whole `beta_vae` section, the RF's
deployed-representation contract (`latent_variant` / `active_dims` / `calibration_active` /
`calibration_method` — not `n_jobs`, not seeds), the data geometry keys, and precisely the
inference fields the resume fingerprints hash minus artifact paths, runtime encoder batch
size, and the data's coarse-channel geometry settings. Other settings, including paths
(in nested or legacy flat form), `gpu`, `manager`, `db` / `logger` / `monitor`, `hf`,
`training`, `checkpoint`, and `reproducibility` — always comes from env + defaults + CLI,
and every ignored saved field whose value differs from the resolved one is logged as a
startup diff line, so nothing disappears silently. The old inverse design (apply everything
minus a skip-list) left every host-scoped field unsafe by default — the live footgun being
`manager.n_processes`: a config saved on a 96-core host silently 3×-oversubscribed a
32-core host's worker pool, with no CLI rescue before `--n-processes` existed. The
inference and data sub-allowlists are **derived from `run_state.py`'s fingerprint key
sets** and pinned by a drift test, so `cli.py` and `run_state.py` can never silently
disagree about which inference/data fields are result-affecting; the `rf` field allowlist
and the `beta_vae` section allowlist are literal (`rf` is in no fingerprint) and pinned by
their own equality test. One trap this design does **not** remove: a *new* field added to
`InferenceConfig` defaults **into** the allowlist (it is `fields(InferenceConfig)` minus the
exclude set) and — once mirrored into `to_dict` — into both fingerprints, so a new
host-tuning knob on `InferenceConfig` must be added to the run_state denylists explicitly,
exactly as `prune_stamps` / `inference_viz_scope` / `report_exclude_frequency_ranges`
(#395) were. Only a field added to a non-allowlisted section (`manager`, `gpu`, `db`, …)
is ignored by default.

## The configuration singleton

`Config` is a dataclass-of-dataclasses with double-checked-locking singleton semantics
(see `Config.__new__`, `_lock`, `_initialized`). Every parameter the pipeline reads at
runtime lives somewhere on this object, with a sensible default baked in.

The sub-dataclasses are grouped by **what subsystem owns the parameter**, not by which
subcommand uses it:

| Sub-dataclass        | Owns                                                                                                                               |
| -------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| `DBConfig`           | SQLite writer timeouts, buffer sizes                                                                                               |
| `ManagerConfig`      | Multiprocessing pool sizing and signal shutdown deadlines                                                                           |
| `MonitorConfig`      | Resource-monitor cadence and timeouts, stage-band plot annotation toggle, live-dashboard enable (`dashboard_enabled`), port (`dashboard_port`), and bind address (`dashboard_address`, default `127.0.0.1`) |
| `LoggerConfig`       | Console / file / Slack log routing                                                                                                 |
| `ReproducibilityConfig` | The pipeline root seed (`seed`, default 11 — every random stream in **both** modes derives from it; see `seeding.py`) and `tf_deterministic_ops` (default **on** since #298; opt out with `--no-tf-deterministic-ops`, unseed with `--unseeded`) |
| `BetaVAEConfig`      | Beta-VAE model hyperparameters, plus the A/B-gated `mixed_precision` (bf16) opt-in (default off)                                   |
| `RandomForestConfig` | RF classifier hyperparameters, the #282 latent-variant sweep/selection/calibration knobs, and the override-only `seed` (default `None` = derived from the root seed) |
| `GPUConfig`          | TF strategy: replica count, memory growth, NCCL packs, allocator toggles, GPU thread mode (`gpu_thread_mode` / `gpu_thread_count`) |
| `DataConfig`         | Data shape, file lists, chunk sizes                                                                                                |
| `TrainingConfig`     | Anything specific to the `train` command — sample counts, batch sizes, LR schedule, curriculum, round-data layout/dtype, latent-viz, retries |
| `InferenceConfig`    | Anything specific to the `inference` command — encoder/RF paths, classification threshold, energy-detection preprocessing, retries |
| `HFConfig`           | HuggingFace Hub integration — target repo id, opt-in post-training upload, inference revision pin                                  |
| `CheckpointConfig`   | Load/save tags, start round, tag-collision-guard override                                                                          |

`monitor.stop_monitor_timeout` (10 s) is the wait for sampling to stop during cleanup.
`monitor.final_plot_timeout` (60 s) is the separate budget for the final plot's database
queries, flush wait, rendering, and Slack upload. The monitor checks at startup that these two,
`monitor.get_gpu_timeout`, `monitor.monitor_interval` and `monitor.monitor_retry_delay` are
positive, finite numbers: a bad value there would not fail later, it would misbehave for the
whole run. All are recorded in the saved run config and can be set through the Python runtime
config.

For energy detection, `inference.coarse_channel_width` defaults to `None` and preprocessing
resolves the width from each cadence's observation files. Released weights therefore use
1 033 216 fine channels per coarse channel on the affected 2016 files by default, whether
the artifact config comes from the Hub or from `--config-path`. Saved model configs can
contain an integer width, which inference ignores. Use `--coarse-channel-width` for an
explicit override, or set the value in the runtime config when using the Python API. The
fallback calculation uses `inference.coarse_channel_bandwidth_mhz` (2.9296875 MHz by
default). This bandwidth describes the telescope backend that produced the data. Inference
ignores it in saved model configs. Pass a positive, finite `--coarse-channel-bandwidth-mhz`
for another backend to resolve the width while retaining per-file agreement checks. See
[Cadence geometry and time rows](PREPROCESSING.md#cadence-geometry-and-time-rows).

Two important consequences:

1. **Every config field always exists**, regardless of which subcommand the user is
   running. `config.inference.classification_threshold` has its dataclass default during a
   train run; `config.training.effective_batch_size` has its default during inference.
2. **Mode separation lives in the dotted namespace** (`config.training.X` vs
   `config.inference.X`). Code that consumes the config is expected to access only its
   own subsection. There is no runtime gating that prevents a developer from typing
   `config.inference.X` inside `train.py` — that's a code-review concern.

Not every config field has a matching CLI flag — most tuning knobs are config-only and
are changed by editing their default in `config.py`. One worth knowing:
`training.min_val_auc` (default `0.0` = disabled) is an opt-in quality floor on the
Random Forest's validation ROC-AUC. When set and unmet after the RF fit, training logs a
loud WARNING (which reaches the Slack summary) rather than failing the run, so a run
that "completes" but learned nothing is caught before its model is promoted.

Signal shutdown also uses config-only settings. `manager.signal_ack_timeout` defaults
to 30 seconds for the main thread to unwind to cleanup. `manager.signal_cleanup_timeout`
is a cleanup budget in seconds. Its default of `None` derives the budget from the tracked
pool and process count, the pool, database and monitor timeouts, and a 30-second margin.
See [`RUNTIME_SERVICES.md`](RUNTIME_SERVICES.md#signal-handling) for the calculation.

Four config-only fields from the 2026-07 training-performance pass follow the same
pattern (no CLI flags): `gpu.gpu_thread_mode` (default `"gpu_private"`; also
`"global"`/`"gpu_shared"`) and `gpu.gpu_thread_count` (default 2) set
`TF_GPU_THREAD_MODE`/`TF_GPU_THREAD_COUNT` in `setup_gpu_strategy` before the GPU
runtime initializes; `training.round_array_dtype` (default `"float16"` since
2026-07-29 — passed its val-metric A/B gate; `"float32"` restores the historical input
numerics byte-for-byte) and `beta_vae.mixed_precision` (default `False` — failed its
7-seed gate on a reproducible seed-13 pathology; do not enable without new evidence) are
**A/B-gated numerics levers** — the gates and verdicts are documented in
[`TRAINING_PIPELINE.md`](TRAINING_PIPELINE.md#performance-engineering-the-276-follow-up-july-2026). All four are emitted by `Config.to_dict()` and so are part
of the persisted config snapshot.

### Database write retry settings

The database's `db` section includes `write_retry_timeout` (120 seconds after the first
write failure) and `write_retry_max_rows` (2,000,000 pending rows). These config-only
settings bound transient write recovery together with `write_retry_delay` (1 second).
The config-only `request_hard_timeout_s` (3,600 seconds) caps the acknowledgement wait
from the time the writer starts a request. `flush_timeout` (10 seconds) bounds the queue wait.
See [Database write failures and retry limits](DATABASE.md#write-failures-and-retry-limits-462).

### Inference decision score

`inference.decision_score` accepts `deterministic` (default) and `mc_mean`. A saved
training config without the field uses `deterministic`. Startup warns about the change
from the MC verdicts used through v1.2.0 when the command omits `--decision-score`.
The flag overrides the saved value. With `deterministic`, the
`--screening-threshold` selects stamps for uncertainty sampling and `--mc-draws 0`
disables that sampling. When the screen exceeds the classification threshold, validation
warns that candidates at or below the screen are kept without MC spread. With `mc_mean`,
the screen also gates candidates and at least one draw is required. Both rules compare
their final score strictly against `--classification-threshold` in float32.

### Inference proposal

`inference --proposal` sets `inference.proposal` to `energy_detection` (the default)
or `tile_grid` (experimental). Saved configurations without this field use
`energy_detection`. Only the non-default value contributes to the inference and
preprocessing fingerprints. `tile_grid` needs `--inference-files` and is refused at
validation without it. For tile runs, `--preprocess-output-dir X` puts artifacts in
`X/<display tag>/run_<fingerprint12>/`, scoped to the run (its display tag, which holds
the machine's name) and to the inference fingerprint.
See [the tile-grid proposal](INFERENCE_PIPELINE.md#the-tile-grid-proposal-experimental)
for the grid, artifacts, and resume rules.

`inference --skip-receiver-regions` sets `inference.skip_receiver_regions` to `true`.
Use `--no-skip-receiver-regions` to set it to `false`. Omitting both flags keeps the saved
value, which defaults to `false` for configurations without the field. Only `true`
contributes to either fingerprint, together with the receiver table it applies, so a
revised table is a changed run and needs a new `--save-tag`. Both proposals accept the
setting. It skips whole tiles in the tile grid and whole coarse channels, detection
windows, and stamps in energy detection when they lie entirely outside the receiver range
or inside one notch.
The setting needs `--inference-files`: the receiver band comes from a catalogue, and
`--test-files` scores stamp files that already exist, so validation refuses the two together.
With the setting on, `--cadence-group-by-cols` must include exactly one band column: a name
that is `band` after stripping spaces and lower-casing, which is how the planner finds the
receiver band in the cadence group key. Like every grouping column, the name itself must
match the CSV header exactly. Without such a column nothing would be skipped.
The resolved setting must be a boolean, so either flag can override a malformed saved value.

## The CLI surface

`setup_argument_parser()` registers two subparsers (`train`, `inference`) via
`add_subparsers(dest="command")`. The chosen subcommand is stored on the parsed
namespace as `args.command`.

Both subparsers are populated by reusable helpers:

```python
def _add_train_arguments(subparsers):
    train_parser = subparsers.add_parser("train", help="Execute training pipeline")
    _add_train_flags_to(train_parser)

def _add_train_flags_to(parser):
    parser.add_argument("--data-path", type=str, default=None, help="...")
    # ... every train-mode flag, registered on `parser` ...


def _add_inference_arguments(subparsers):
    inf_parser = subparsers.add_parser("inference", help="Execute inference pipeline")
    _add_inference_flags_to(inf_parser)

def _add_inference_flags_to(parser):
    parser.add_argument("--data-path", type=str, default=None, help="...")
    # ... every inference-mode flag, registered on `parser` ...
```

The `_add_*_flags_to(parser)` indirection exists so utility scripts (e.g.
`utils/find_optimal_configs.py`) can expose the exact same flag surface against an
arbitrary parser — they import the helper and call it on their own parser without
re-declaring every argument. Both helpers additionally call
`_add_reproducibility_flags_to(parser)` and `_add_runtime_flags_to(parser)` first,
registering the shared `--seed` / `--tf-deterministic-ops` (#279) and `--n-processes`
(#303) flags through one function each so the train and inference surfaces cannot drift.

### Flag categories

Each flag falls into one of three categories based on where it appears and where it
routes in `apply_args_to_config`. **Pick the right pattern when adding a new flag.**

#### Pattern A — single-subparser flag

The flag is registered in only one of `_add_train_flags_to` or `_add_inference_flags_to`.
When the other subcommand runs, the attribute simply doesn't exist on `args`.

Application: bare `hasattr` + `None` check.

```python
# cli.py — train-only flag, applies to config.training
if hasattr(args, "num_samples_beta_vae") and args.num_samples_beta_vae is not None:
    config.training.num_samples_beta_vae = args.num_samples_beta_vae
```

Examples: most flags (`--num-samples-beta-vae`, `--curriculum-schedule`,
`--encoder-path`, `--screening-threshold`, `--mc-draws`, `--overlap-fraction`,
`--prune-stamps`, `--inference-viz-scope`, ...). The
`hasattr` check is what gives the
guarantee — argparse simply doesn't add inference-only attributes to a train namespace
(and vice versa), so `hasattr` is False for any other mode.

One Pattern A flag is a **deprecated alias**: `--rf-seed` (train-only) still routes to
`config.rf.seed` as an explicit override, but the RF seed normally derives from the shared
root `--seed` (#279) — using the alias logs a deprecation warning.

#### Pattern B — shared flag, identical destination

The flag is registered in _both_ subparsers (because either mode might want to override
it), and it routes to the _same_ config field.

Application: same `hasattr` + `None` check; no command guard needed.

```python
# cli.py — shared flag, single destination
if hasattr(args, "num_replicas") and args.num_replicas is not None:
    config.gpu.num_replicas = args.num_replicas
```

Current Pattern B flags:

- `--data-path`, `--model-path`, `--output-path` → `config.data_path` / `model_path` / `output_path`
- `--gpu-memory-limit-mb` → `config.gpu.per_gpu_memory_limit_mb`
- `--async-allocator` → `config.gpu.use_async_allocator`
- `--num-replicas` → `config.gpu.num_replicas`
- `--hf-repo-id` → `config.hf.repo_id`
- `--force-tag` → `config.checkpoint.force_tag`
- `--dashboard` / `--no-dashboard` (`BooleanOptionalAction`) → `config.monitor.dashboard_enabled`
- `--dashboard-port` → `config.monitor.dashboard_port`
- `--dashboard-address` → `config.monitor.dashboard_address` (IPv4 or IPv6 literals, or
  `localhost`). Other hostnames are deliberately rejected.
- `--benchmark-report` / `--no-benchmark-report` (`BooleanOptionalAction`) → `config.monitor.benchmark_report_enabled`
- `--seed` / `--unseeded` → `config.reproducibility.seed` (registered via `_add_reproducibility_flags_to`; `--unseeded` sets it to None, mutually exclusive with `--seed`)
- `--tf-deterministic-ops` (`BooleanOptionalAction`) → `config.reproducibility.tf_deterministic_ops` (same helper)
- `--n-processes` → `config.manager.n_processes` (registered via the shared `_add_runtime_flags_to` helper, #303; validated `>= 1` — the operator override for worker-pool sizing, which is never layered from a saved `--config-path`)
- `--normalization` → `config.data.normalization` (train only). Choices are `legacy_split`
  (default), `observation_minmax_log`, `cadence_minmax_log`, and `observation_robust_log`.
  Inference reads the mode and `data.normalization_version` from the model's saved config
  and rejects a version mismatch. Missing modes use `legacy_split` and missing versions
  mean version 1. See [Normalisation](PREPROCESSING.md#normalisation) for the formulas.
  The default explicitly records `"normalization": "legacy_split"` in saved configs and the
  same mode in round manifests, with byte-identical data arrays and sidecars.

> [!NOTE]
> `--save-tag` looks like a Pattern B flag — it's registered in **both** subparsers, so
> the drift check below counts it as shared — but it is the one shared flag **not** wired
> through `apply_args_to_config`. Instead of copying `args.save_tag` onto a config field,
> `main()` resolves it once via `resolve_save_tag` to `{prefix}_{YYYYMMDD_HHMMSS}` (the
> datetime stamped a single time, before `init_logger`, so the log file, config, and
> artifacts all share one timestamp). Its neighbor `--force-tag`, by contrast, **is** a
> genuine Pattern B `apply_args_to_config` block (→ `config.checkpoint.force_tag`).

For training, `--load-tag {full-tag}` adopts an existing run's tag. Before validation, the
run manifest supplies omitted `--generator`, `--background-dir`, `--normalization`, and
`--injection-spec`. The launch uses the current version of the normalization transform.
The manifest stores the resolved injection spec, so there is no need to pass its file again.
Explicit flags take precedence.

A full-tag relaunch compares the result-affecting configuration, including the v2 compiled
background identity. You can pass a new `--background-dir` for the same compiled backgrounds.
With a stored configuration, training allows changes to the twelve runtime-only settings
listed in the [training guide](TRAINING_PIPELINE.md#the-run-state-manifest) (five GPU settings,
`--round-data-dir`, `--keep-round-data`, `--overlap-data-generation`,
`--latent-viz-gif-duration-ms`, the two SHAP sample caps, and the SHAP dependence panel count).
The fingerprint excludes the SHAP time budget. Other mismatches refuse the relaunch and list the
differing settings. A hash-only manifest requires an exact hash match, and a matching relaunch
adds the configuration record to it. To keep both runs, drop the old `--load-tag` and use a new
`--save-tag`.

In training, `--restart-tag` requires a full `--load-tag` and starts over under that tag
when the configuration differs. A matching configuration resumes.
`--force-tag` overrides local tag collision guards and the Hub tag guard for uploads.
To resume a run stopped during the Hub upload, add `--load-tag {full-tag}` to the same
command and keep upload enabled. You can keep or omit `--save-tag`. If the tag already
exists on the Hub, also pass `--force-tag` to move it.
[The run-state manifest](TRAINING_PIPELINE.md#the-run-state-manifest).

#### Pattern C — shared flag, divergent destination

The flag is registered in _both_ subparsers but the _destination differs_ by mode. The
same `args.X` value would mean different things for train vs inference.

Application: `hasattr` + `None` + an explicit `args.command` discriminator. The flag
appears **twice** in `apply_args_to_config` — once gated on `command == "train"`, once
on `command == "inference"`.

```python
# train route
if (hasattr(args, "per_replica_batch_size")
    and args.per_replica_batch_size is not None
    and getattr(args, "command", None) == "train"):
    config.training.per_replica_batch_size = args.per_replica_batch_size

# inference route (further down the function)
if (hasattr(args, "per_replica_batch_size")
    and args.per_replica_batch_size is not None
    and getattr(args, "command", None) == "inference"):
    config.inference.per_replica_batch_size = args.per_replica_batch_size
```

Current Pattern C flags (each appears twice in `apply_args_to_config`):

- `--per-replica-batch-size` → `config.training.per_replica_batch_size` |
  `config.inference.per_replica_batch_size`
- `--max-retries` → `config.training.max_retries` | `config.inference.max_retries`
- `--retry-delay` → `config.training.retry_delay` | `config.inference.retry_delay`

If you find yourself wanting a Pattern C flag, double-check that the divergent
destinations are semantically distinct (e.g., training and inference have genuinely
different retry semantics). Otherwise consider promoting the field into a shared
sub-dataclass (Pattern B) instead.

## Cross-mode contamination — the four barriers

| #   | Barrier                                                             | What it prevents                                                                                                         |
| --- | ------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| 1   | argparse subparsers                                                 | Flags unique to the unchosen mode never appear as attributes on `args`                                                   |
| 2   | `hasattr(args, "X")` guards in `apply_args_to_config`               | Even if a future refactor changes which mode owns a flag, an absent attribute is a no-op rather than an `AttributeError` |
| 3   | `getattr(args, "command", None) == "train" \| "inference"`          | The three Pattern C flags route to the correct config section based on mode                                              |
| 4   | Dataclass namespacing (`config.training.X` vs `config.inference.X`) | Pipeline code physically can't read an inference value as a training one — they have different fully-qualified names     |

Each layer addresses a different failure mode. Together they make cross-mode
contamination essentially impossible without an explicit code mistake (e.g., a
developer accidentally writing `config.inference.X` instead of `config.training.X`).

## The validation layer

`validate_args` runs **before** `apply_args_to_config`. It reads `args` and merges with
config defaults via the `_resolve(args, arg_name, default)` helper, so checks see the
effective value the pipeline would use even when a flag is omitted.
Both `train` and `inference` reject non-finite float option values (`nan`, `inf`, and `-inf`),
including individual entries in options that take multiple values.

In `inference` mode, `apply_saved_config(args.config_path)` runs immediately
after `parse_args` and before `validate_args` — so by the time validation kicks in,
the singleton's defaults at runtime have already been overridden by the saved JSON's
allowlisted fields (#303 — see the layering rules above), allowing `_resolve` to return
the correct value.

Three things to know:

1. **`collect_validation_errors(args, num_replicas)`** returns a list of structured
   `ValidationError` objects (with `field`, `current`, `message`, `fix_kind`, ...). The
   `validate_args` wrapper turns the list into a single `ValueError`, and uses the
   shared `build_suggestion_set` function in `cli.py` to append a `Suggested fixes`
   block when fixes are available. Each round applies one step to a copy of the
   parsed arguments and rechecks every replica count. A step is a coordinated
   patch or the first simple fix in validation order that reaches an unseen state.
   The search stops when no step is available or after 64 rounds. The coordinated
   search itself is consulted for at most eight distinct bases; past that a round
   falls through to the simple proposals, and no note claims a search that did not
   run. A remaining
   error is unresolved if a proposer addresses it or if its field, fix kind, and
   CLI flag identify a new error. A complete set has no unresolved errors. A
   partial set with proposed flags lists up to three unresolved errors and counts
   any others. For a `train`
   command using the legacy generator with cross-replica batch or sample violations,
   the solver uses the same effective CLI and config values as the checks. For the legacy
   VAE and RF, both use `4 * int((num_samples // 4) * train_val_split)` training rows,
   with `num_samples` taken from the respective dataset, and assign the remainder to
   validation, mirroring `train._training_indices`, which cuts each of the four balanced
   labels separately. These counts determine the batch limits and VAE divisibility checks.
   The standalone [`utils/find_optimal_configs.py`](#diagnosing-config-issues-with-find_optimal_configspy) script calls the same function for ad-hoc
   "what config would work on N GPUs?" queries. The cross-parameter checks include, since
   #297, the requirement that the RF train split hold at least one effective batch
   (deliberately not divisibility: the runtime split trims to a multiple of the effective
   batch, and the defaults rely on the trim) — because below one full batch the split
   trims to zero and the run dies at `rf_train` *after* the beta-VAE rounds already
   trained. `_check_cross_constraints` enforces the same legacy floor for suggestions.

   Training requires positive effective values for `--num-training-rounds`,
   `--epochs-per-round`, `--num-samples-beta-vae`, `--num-samples-rf`,
   `--per-replica-batch-size`, `--per-replica-val-batch-size`, `--effective-batch-size`,
   `--signal-injection-chunk-size`, `--latent-viz-num-cadences-per-type`,
   `--latent-viz-umap-fit-max-samples`, `--vae-latent-dim`, both entries of
   `--vae-kernel-size`, `--vae-dense-layer-size`, `--rf-n-estimators`,
   `--num-observations`, `--time-bins`, `--width-bin`, and `--downsample-factor`, even
   when the replica count is unknown.
   The downsampled frame (`--width-bin // --downsample-factor`) must be at least 1 bin wide.
   Legacy background loading also requires positive `--num-target-backgrounds`,
   `--background-load-chunk-size`, and `--max-chunks-per-file`.
   `--latent-viz-step-interval` must be nonzero, and `--rf-n-jobs` must be `-1` or
   between 1 and the host CPU count. The two UMAP sweeps are held to what umap-learn
   accepts, since it would otherwise refuse them at the first latent plot, after a round
   has trained: every `--latent-viz-umap-n-neighbors` entry at least 2, every
   `--latent-viz-umap-min-dist` entry between 0 and 1. Inference needs neither: it only
   projects through the models that training fitted and saved. The starting, easy, and
   hard round
   checks are skipped until `--num-training-rounds` is valid. Cross-replica batch and
   sample checks are skipped until the sizes they use are positive.

   The fix suggested for a size below 1 is not always 1. For the sizes that other checks
   couple together (the batch sizes, the sample counts, the widths and the frame shape) a
   value of 1 can fail those checks on the next attempt, so the suggestion is the option's
   default. Whether the default passes depends on the sizes it is coupled to and on the
   replica count; when it does not, the next validation reports the coupling, and
   `utils/find_optimal_configs.py` proposes a coordinated fix. For
   `--vae-dense-layer-size` the suggestion is the downsampled frame width when that is at
   least 1, and the default otherwise.

   These bounds hold for every training run, including one that would not reach the code
   an option feeds (a run seeded past its last round skips the VAE stage and its latent
   plots): a value its consumer would refuse is refused here.
   The sole exception is `--gpu-memory-limit-mb`, which is passed to TensorFlow as given.
   Zero fails at the first GPU operation, at startup.

   `--latent-viz-umap-fit-max-samples` is no longer an exception
   ([#557](https://github.com/zachtheyek/Aetherscan/issues/557)): its bound of 1 is a real
   floor. The sampler takes at least one latent per stratum, so a cap below the number of
   strata present in a fit pool is exceeded, with a warning; and a fit pool below four
   latents, at the observation level or the cadence level, skips the latent GIFs with a
   warning instead of failing.

2. **`num_replicas` is resolved ahead of time** by `_resolve_num_replicas(args)`, in
   priority order: `args.num_replicas` if the user passed `--num-replicas`, else
   `config.gpu.num_replicas` if set on the singleton, else the count returned from
   `tf.config.list_physical_devices('GPU')` if TF reports at least one GPU. When
   the replica count comes from an explicit request (the flag or config), the
   function fails fast with a `ValueError` if the count is `< 1` (checked first,
   without importing TF) or — when TF can confirm the hardware — exceeds the
   host's GPU count, naming whichever knob initially supplied the count, so a bad
   value hard-stops before the cross-replica divisibility checks consume it as
   a divisor. If TF is unavailable or reports zero GPUs, `_resolve_num_replicas`
   returns `None` regardless of whether a replica count was requested — the upper
   bound can't be confirmed, so that check is deferred to `setup_gpu_strategy`.
   When the return value is `None`, `collect_validation_errors` logs a warning
   and skips the cross-replica divisibility checks — the runtime will fail later
   in `setup_gpu_strategy` if GPUs were required. This lets utility scripts (e.g.
   `find_optimal_configs.py` on a dev box without TF) still produce the
   non-cross-replica part of the report.

3. **The same mode-gating pattern applies during validation**:

   ```python
   if cmd == "train":
       # ... train-mode checks ...

   if cmd == "inference":
       # ... inference-mode checks ...
   ```

   For inference inputs, startup validation checks file existence only for the active
   mode. A configured catalog list (`--inference-files`) takes precedence over
   `--test-files`, and passing both flags logs at WARNING that `--test-files` is ignored.
   An empty catalog list is a validation error. With no catalog list configured, validation
   checks the legacy test arrays.

## Runtime dispatch (main.py)

After `validate_args` + `apply_args_to_config` succeed, `main()` branches on
`args.command`:

```python
if args.command == "train":
    train_command()       # reads config.training, config.beta_vae, config.checkpoint, ...
elif args.command == "inference":
    inference_command()   # reads config.inference, config.checkpoint, ...
```

Both functions also read shared sections (`config.gpu`, `config.data`, `config.db`,
`config.manager`, ...). The pattern is consistently dotted access — no `if mode ==
"train"` inside the pipeline body.

## Adding a new flag — checklist

When adding `--my-new-flag`:

1. **Add the config field**, with a default, on the appropriate sub-dataclass in
   `config.py`. Update `Config.to_dict` so the field appears in serialized configs.
2. **Register the flag** on the right helper(s) in `cli.py`:
   - Used only by training → `_add_train_flags_to` (Pattern A)
   - Used only by inference → `_add_inference_flags_to` (Pattern A)
   - Used by both, same destination → both helpers (Pattern B); if the two registrations
     must stay word-for-word identical, register once in a shared helper called by both —
     the `_add_reproducibility_flags_to` precedent
   - Used by both, different destinations → both helpers (Pattern C)
3. **Wire `apply_args_to_config`** using the correct pattern:
   - Pattern A or B: one `hasattr + None` block
   - Pattern C: two blocks, each gated on `args.command`
4. **Add validation** in `collect_validation_errors` if the new field has bounds,
   format, or cross-parameter constraints. Use `_resolve` so the check sees the merged
   args+default value. Emit a `ValidationError` with an appropriate `fix_kind` so
   `find_optimal_configs.py` can propose a fix.
5. **Read the field** in the pipeline via `config.<section>.my_new_field`.
6. **Check the help**: the flag and its description appear in `--help` (the
   [CLI Reference](../README.md#cli-reference) lists the commands that print it).

## Diagnosing config issues with `find_optimal_configs.py`

[`utils/find_optimal_configs.py`](../utils/find_optimal_configs.py) is a standalone
diagnostic that validates the singleton config (defaults plus CLI overrides) against
`collect_validation_errors` and calls the same `build_suggestion_set` function as
the inline validation message. The function rechecks every requested replica count
after each step. The utility labels individual hints as suggestions for that
violation alone. It labels the resulting flag set as partial when unresolved
errors remain and lists up to three of those errors. A complete set leaves only
preexisting errors with no proposal. Both surfaces show solver notes only for
replica violations that remain after the final step, even when there are no
proposed flags.

**When to reach for it**:

- `validate_args` rejected your config and the inline `Suggested fixes:` block isn't
  enough — `find_optimal_configs.py` prints the full violation list, the
  replica-coupled options of the proposed set as a table, and every proposed CLI flag.
- You're exploring ahead of time: "what would work on 4 _and_ 6 GPUs?" Pass
  `--num-gpus 4,6` and the cross-replica solver finds a six-tuple of batch/sample
  parameters that satisfies the constraints under both replica counts simultaneously.
- You're on a dev box without TensorFlow. The script never touches TF — cross-replica
  divisibility checks run against the `--num-gpus` list directly.

**Why it exists**: many cross-replica violations (e.g. `effective_batch_size` divisible
by `per_replica_batch_size * num_replicas`) can't be fixed by clamping one field — the
six interdependent batch/sample params have to move together. The solver enumerates the
two purely divisibility-bound fields (`effective_batch_size`, `per_replica_val_batch_size`)
exactly from the structure — divisors of the train split, and divisors of the gcd of the
val-side counts (val split, `num_samples_rf`, and `latent_viz_num_cadences_per_type * 4`)
— while the data sizes and per-replica batch are only searched over small neighborhoods
around the current values. `_check_cross_constraints` checks every candidate against the
legacy generator's marked replica rules and the multiple-of-4 rule on the two sample
counts. Each round tries the coordinated patch as a single step before considering
individual fixes. The utility's replica-coupled options table shows the final
values after all rounds. The shared function passes the effective
`latent_viz_num_cadences_per_type * 4` as `latent_total`, so the solver checks both its
validation-split limit and its divisibility. The solver returns the L1-nearest satisfying
combination within the search. Generator v2 uses row partitions, so the shared function
skips the coordinated search for that generator.

Examples (from the script's docstring):

```bash
# Check default config against a 4-GPU setup
python utils/find_optimal_configs.py --num-gpus 4 train

# An override that's invalid for 5 GPUs — the solver proposes the nearest valid combination
python utils/find_optimal_configs.py --num-gpus 5 train --effective-batch-size 3072

# Check inference defaults with an invalid --overlap-fraction
python utils/find_optimal_configs.py inference --overlap-fraction 1.5
```

## Auditing for drift

Two quick checks to verify no pattern violations have crept in:

```bash
# Every "command == ..." guard must come in matched train+inference pairs (= Pattern C flag).
grep -nE 'command", None\) == "(train|inference)"' src/aetherscan/cli.py

# Every shared flag (appearing in both helpers) is either Pattern B (single
# apply_args block) or Pattern C (two apply_args blocks with command guards).
awk '
/^def _add_train_flags_to/    {mode="TRAIN"; next}
/^def _add_inference_flags_to/{mode="INFER"; next}
/^def [a-zA-Z_]+/             {mode=""; next}
mode && /^ *"--/{
    match($0, /"--[a-z0-9-]+"/)
    if (RSTART) print substr($0, RSTART, RLENGTH)
}
' src/aetherscan/cli.py | sort | uniq -c | awk '$1 == 2 { print $2 }'
```

The second command lists every shared flag (those appearing in both subparsers); each
should match either a single Pattern B `apply_args` block or a pair of Pattern C blocks
with a `command` discriminator — with one deliberate exception, `--save-tag`, which is
registered in both subparsers but is resolved in `main()` via `resolve_save_tag` rather
than in `apply_args_to_config` (see the Pattern B note above). Note the awk only sees
flags registered lexically inside the two `_add_*_flags_to` bodies — `--seed` /
`--tf-deterministic-ops` / `--n-processes` live in the shared
`_add_reproducibility_flags_to` / `_add_runtime_flags_to` helpers (called by both) and
must be counted by hand. As of this writing the command yields 15 flags; with the three
helper-registered ones the shared surface is 18 — 14 Pattern B + 3 Pattern C + `--save-tag`
(the special case above).

### SHAP plot options

| Option | Training setting | Default and validation |
| --- | --- | --- |
| `--shap-time-budget-minutes` | `shap_time_budget_minutes` | 60 minutes shared across all three passes. Use 0 for no limit. The value must be finite and nonnegative. |
| `--shap-max-samples-summary` | `shap_max_samples_summary` | 5000 validation rows requested for each of summary and log-loss, capped by the validation set size. The value must be a positive integer. |
| `--shap-max-samples-interaction` | `shap_max_samples_interaction` | 1500 validation rows requested for interactions, capped by the validation set size. The value must be a positive integer. |

With one worker, the passes run in-process. With a worker pool, starting the workers, loading
their forests, and building their explainers count against the budget. Each pass runs its first
chunk per worker even after its deadline, so the budget allows SHAP computation to complete
with at least eight summary rows, one interaction row, or eight log-loss rows when cut.

Pending RF plots recompute a valid cut cache when the new budget allows more time and an RF is
loaded. A budget of 0 allows unlimited time. Otherwise the log identifies any reused cut passes
and their recorded budget. For the same budget, delete `rf_shap_values_{tag}.joblib` from the
model directory to force recomputation. The
[training guide](TRAINING_PIPELINE.md#shap-explainability-performance-cpu-multiprocessing-gpu-is-a-documented-alternative)
describes how the passes share time.

### Training generator selection

Training defaults to `--generator legacy`. For `--generator v2`, pass
`--background-dir` and explicitly select `observation_minmax_log`,
`cadence_minmax_log`, or `observation_robust_log` with `--normalization`.
`--injection-spec <json file>` accepts an object containing any fields to override in
the versioned spec. The saved config includes the resolved spec and the generator's
background directory, hit fraction, partition period and curriculum endpoints.
The generator settings affect the training fingerprint for v2 and have no inference
configuration role.

```bash
python -m aetherscan.main train --generator v2 --background-dir /path/to/shards \
    --normalization observation_robust_log --save-tag train
```
