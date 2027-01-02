# Architecture

This document is the system-level map of Aetherscan: what the pipeline computes, how the
modules fit together, the process/thread topology, and where every artifact lands on disk.
Per-surface deep dives live in the sibling documents indexed in [`docs/README.md`](README.md); this
one is the place to start when you need to orient yourself in the codebase.

## TL;DR

Aetherscan is a two-stage ML pipeline for SETI anomaly detection in radio spectrograms:

1. A **Beta-VAE** ([`src/aetherscan/models/vae.py`](../src/aetherscan/models/vae.py)) compresses
   each observation spectrogram into an 8-dimensional latent vector, trained with a composite
   loss whose clustering terms teach the latent space to separate ON/OFF-source structure
   (see [`MODELS.md`](MODELS.md)).
2. A **Random Forest** ([`src/aetherscan/models/random_forest.py`](../src/aetherscan/models/random_forest.py))
   classifies whole cadences: the 6 per-observation latents are concatenated into a 48-feature
   vector, and cadences whose P(true) clears `config.inference.classification_threshold`
   become candidates.

Training data are synthetic (setigen signal injection over real observed backgrounds,
[`src/aetherscan/data_generation.py`](../src/aetherscan/data_generation.py)); inference data are
real filterbank `.h5` observations reduced by an energy-detection preprocessing stage
([`src/aetherscan/preprocessing.py`](../src/aetherscan/preprocessing.py)). Both commands run
single-node multi-GPU via `tf.distribute.MirroredStrategy` with NCCL all-reduce (falling back
to `HierarchicalCopyAllReduce`), set up in `setup_gpu_strategy()`
([`src/aetherscan/main.py`](../src/aetherscan/main.py)).

`src/aetherscan/main.py` is the **sole entry point**: `python -m aetherscan.main
{train|inference}`.

## Data model: observations, cadences, stamps, snippets

| Term            | Shape (defaults)                                   | Meaning                                                                                                                                                                                                                                                                                                             |
| --------------- | -------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Observation** | `(16, 4096)` raw → `(16, 512)` model-ready         | One spectrogram: `time_bins` × frequency bins. The model input is downsampled ×8 along frequency (`data.width_bin // data.downsample_factor`) and log-normalized into [0, 1].                                                                                                                                       |
| **Cadence**     | `(6, 16, 512)`                                     | 6 observations of the same sky position in ABACAD order: positions 0/2/4 are ON-source ("A"), 1/3/5 are OFF-source ("B", "C", "D"). A technosignature should appear in the ONs and vanish in the OFFs; RFI persists in both, or appears in neither. This is the unit both models reason about.                      |
| **Stamp**       | `(6, 16, stamp_width // downsample_factor)` stored | Inference-side: a `stamp_width` (4096-bin) frequency window cut around one energy-detection hit, extracted from **all 6** observations. Stored downsampled by default (`inference.store_downsampled_stamps`).                                                                                                       |
| **Snippet**     | `(6, 16, 512)`                                     | A stamp after loading (log-normalized, model-ready) — one row of a per-cadence `.npy`. "Stamp" and "snippet" index the same objects; _stamp_ emphasizes the on-disk extraction, _snippet_ the model input. One inference cadence typically yields many snippets (one per deduplicated hit, ×3 with overlap search). |

Physical constants ride along in `DataConfig`: `freq_resolution` ≈ 2.79 Hz/bin,
`time_resolution` ≈ 18.25 s/bin (GBT high-frequency-resolution products).

## Module map

| Module                                                                                                                     | Role                                                                                                                                                                                                                                 |
| -------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| [`main.py`](../src/aetherscan/main.py)                                                                                     | Entry point. Initialization order, GPU strategy setup (NCCL warmup + fallback), `train_command()` / `inference_command()` retry loops, streaming per-cadence inference driver, final `manager.cleanup_all()`.                        |
| [`cli.py`](../src/aetherscan/cli.py)                                                                                       | Argparse for both subcommands, semantic + cross-replica validation (`collect_validation_errors`), fix proposer, `apply_saved_config()` / `apply_args_to_config()`. See [`CONFIG_AND_CLI.md`](CONFIG_AND_CLI.md).                     |
| [`config.py`](../src/aetherscan/config.py)                                                                                 | Dataclass-of-dataclasses `Config` singleton; every runtime parameter with a default; `to_dict()` serialization to `config_{tag}.json`.                                                                                               |
| [`train.py`](../src/aetherscan/train.py)                                                                                   | `TrainingPipeline`: curriculum rounds, distributed datasets, gradient accumulation, adaptive LR, checkpointing, the run-state stage machine, and all training diagnostics/plots. See [`TRAINING_PIPELINE.md`](TRAINING_PIPELINE.md). |
| [`round_data.py`](../src/aetherscan/round_data.py)                                                                         | Disk-backed (memmap) per-round datasets: `RoundDataPaths`, the atomic `.done` manifest protocol, and the `RoundDataProducer` background-generation process.                                                                          |
| [`run_state.py`](../src/aetherscan/run_state.py)                                                                           | Persisted `TrainingRunState` manifest (`run_state_{tag}.json`) that drives stage-aware training resume.                                                                                                                              |
| [`data_generation.py`](../src/aetherscan/data_generation.py)                                                               | setigen signal injection: `create_false` / `create_true_single` / `create_true_double`, batched memmap generation (`generate_round_to_memmap`), injection statistics. See [`PREPROCESSING.md`](PREPROCESSING.md).                    |
| [`data_generation_v2.py`](../src/aetherscan/data_generation_v2.py) | Session-partitioned native background pools, physical signal rendering, shared normalisation and per-row injection records. |
| [`signal_model.py`](../src/aetherscan/signal_model.py) | TensorFlow-free narrowband model, versioned injection distributions, and closed-form rendering on the native grid with real observation times. See [`PREPROCESSING.md`](PREPROCESSING.md#signal-model-v2). |
| [`track_vetting.py`](../src/aetherscan/track_vetting.py) | Standalone native-resolution track-family search, ON/OFF tests, limits, and review tiers. See [`CANDIDATE_VETTING.md`](CANDIDATE_VETTING.md). |
| [`seeding.py`](../src/aetherscan/seeding.py)                                                                               | Root-seed stream derivation (`derive_rng`/`derive_seed`/`seed_tensorflow` + per-consumer stream ids) making **both** pipelines reproducible from `config.reproducibility.seed` (default 11). See [`TRAINING_PIPELINE.md`](TRAINING_PIPELINE.md).               |
| [`normalization.py`](../src/aetherscan/normalization.py) | Versioned training and inference transforms with display inversion. See [Normalisation](PREPROCESSING.md#normalisation). |
| [`preprocessing.py`](../src/aetherscan/preprocessing.py)                                                                   | Training background loading; inference energy detection (fused per-coarse-channel workers, vectorized D'Agostino-Pearson test, spline/PFB bandpass flattening, stamp extraction). See [`PREPROCESSING.md`](PREPROCESSING.md).        |
| [`backgrounds.py`](../src/aetherscan/backgrounds.py) | Native-resolution background compilation, provenance shards, and session partitions. See [`TRAINING_DATA.md`](TRAINING_DATA.md). |
| [`owned_tmp.py`](../src/aetherscan/owned_tmp.py) | Owner-tagged cache temporaries, writer cleanup, and abandonment checks. |
| [`pfb.py`](../src/aetherscan/pfb.py)                                                                                       | Polyphase-filterbank static passband response (native NumPy port of the bliss reference) used by the default bandpass-flattening method.                                                                                             |
| [`inference.py`](../src/aetherscan/inference.py)                                                                           | `InferencePipeline`: distributed encoding of snippets, two-pass RF classification (deterministic screen → seeded MC scoring), the reference-cloud reservoir, positives-only result writes. See [`INFERENCE_PIPELINE.md`](INFERENCE_PIPELINE.md).                                                                        |
| [`location_probe.py`](../src/aetherscan/location_probe.py) | Stamp preparation and scoring at a requested cadence frequency in either proposal. [`utils/probe_candidate_location.py`](../utils/probe_candidate_location.py) is its command line. |
| [`tile_grid.py`](../src/aetherscan/tile_grid.py) | Regular-grid placement, block sizing and reads for tile inference, and production normalization. |
| [`tile_reader.py`](../src/aetherscan/tile_reader.py) | Tile worker tasks and bounded read-ahead into shared buffers. |
| [`receiver_bands.py`](../src/aetherscan/receiver_bands.py) | Shared receiver ranges and notches. |
| [`inference_viz.py`](../src/aetherscan/inference_viz.py)                                                                   | End-of-run inference visualization suite (ED distributions, galleries, candidate uncertainty, latent projection, summary card).                                                                                                                             |
| [`candidate_figures.py`](../src/aetherscan/candidate_figures.py) | TF-free candidate and event figures. Renders batches in a forkserver pool with empty preload and shares cadence-strip helpers with the inference visualization suite. |
| [`candidate_events.py`](../src/aetherscan/candidate_events.py) | Groups candidate stamps by cadence and native channels. Publishes the [event catalogue](CANDIDATE_EVENTS.md) for both inference and the standalone command. |
| [`candidate_triage.py`](../src/aetherscan/candidate_triage.py)                                                             | Report-time candidate triage (#404): frequency-exclusion partitioning for tallies/report surfaces and Mahalanobis OOD scores for review ordering. Strictly report-time — it never changes what a snippet scores, what lands in `inference_results`, or what is rendered — which is why `report_exclude_frequency_ranges` sits in `run_state.py`'s fingerprint denylist. See [`INFERENCE_PIPELINE.md`](INFERENCE_PIPELINE.md). |
| [`latent_variants.py`](../src/aetherscan/latent_variants.py)                                                               | TF-free latent-representation catalogue (#282): the 8-variant feature builders shared by training's RF sweep and inference's feature rebuild, selection metrics (recall@FPR, ECE, bootstrap minimum-margin winner), and the probability calibrator. See [`MODELS.md`](MODELS.md).                                     |
| [`latent_gif.py`](../src/aetherscan/latent_gif.py)                                                                         | TF-free process-parallel latent-GIF frame renderer (#278): forkserver pool with per-worker figure/artist reuse, byte-identical PNGs across worker counts. Called by `train.py`'s `plot_latent_space_gif`.                             |
| [`models/vae.py`](../src/aetherscan/models/vae.py), [`models/random_forest.py`](../src/aetherscan/models/random_forest.py) | Model definitions. See [`MODELS.md`](MODELS.md).                                                                                                                                                                                     |
| [`rf_metrics.py`](../src/aetherscan/rf_metrics.py)                                                                         | Pure (TF-free) helper `compute_rf_eval_metrics()` — sklearn.metrics-based scalar RF eval metrics that `train.py` persists to `training_stats` (`model_name='rf'`) for the dashboard's RF tab.                                        |
| [`shap_parallel.py`](../src/aetherscan/shap_parallel.py)                                                                   | TF-free process-pool wrapper (`parallel_shap`) chunking the RF SHAP passes across worker processes, each rebuilding a stock `TreeExplainer`. Called by `train.py`. See [`TRAINING_PIPELINE.md`](TRAINING_PIPELINE.md).               |
| [`db/db.py`](../src/aetherscan/db/db.py)                                                                                   | Thread-safe SQLite singleton with a single background writer thread, schema migrations, and supersede semantics. See [`DATABASE.md`](DATABASE.md).                                                                                   |
| [`benchmark.py`](../src/aetherscan/benchmark.py)                                                                           | Always-on stage timing (`stage_timer` / `record_stage`) written to the `pipeline_stages` table. See [`BENCHMARKING.md`](BENCHMARKING.md).                                                                                            |
| [`dashboard.py`](../src/aetherscan/dashboard.py)                                                                           | Standalone Streamlit live-monitoring dashboard read from the run's SQLite DB; ships in-package so any install method can auto-launch it.                                                                                             |
| [`dashboard_launcher.py`](../src/aetherscan/dashboard_launcher.py)                                                         | `launch_dashboard()` spawns the detached Streamlit subprocess and registers its group with the ResourceManager for cleanup.                                                                                                        |
| [`dashboard_cli.py`](../src/aetherscan/dashboard_cli.py)                                                                   | `aetherscan-dashboard` console script — re-execs `python -m streamlit run` on the packaged dashboard for manual DB inspection against a saved run.                                                                                    |
| [`hf_hub.py`](../src/aetherscan/hf_hub.py)                                                                                 | HuggingFace Hub artifact upload/download with version-coupled revision resolution. See [`RELEASE.md`](RELEASE.md).                                                                                                                   |
| [`tag_guards.py`](../src/aetherscan/tag_guards.py)                                                                         | Fail-early `--save-tag` dedup guards run before any expensive work.                                                                                                                                                                  |
| [`display_tag.py`](../src/aetherscan/display_tag.py)                                                                       | Derives the presentation-only `{command}_{machine}_{datetime}` display tag used for artifact filenames, plot titles and Slack messages (stdlib-only, import-cycle-safe); nothing that keys a DB row — `save_tag` included — changes. See [Tag conventions](#tag-conventions). |
| [`logger/`](../src/aetherscan/logger), [`manager/`](../src/aetherscan/manager), [`monitor/`](../src/aetherscan/monitor)    | Queue-based logging (+ Slack), resource lifecycle management (pools/SHM/processes/signals), 1 Hz resource monitoring. See [`RUNTIME_SERVICES.md`](RUNTIME_SERVICES.md).                                                              |

## Data flow

```mermaid
flowchart TB
    subgraph TRAIN["train"]
        BG[".npy background plates<br/>{data_path}/training/"] --> LOAD["DataPreprocessor.load_train_data()<br/>mmap + parallel downsample"]
        LOAD --> SHM["background plates in shared memory<br/>(DataGenerator)"]
        SHM --> PROD["RoundDataProducer (spawned process)<br/>setigen injection via worker pool"]
        PROD --> RD["round_data/{tag}/round_XX/<br/>{main,true,false,labels}.npy memmaps"]
        RD --> DS["prepare_distributed_train_dataset()<br/>zero-copy tf.gather tf.data over memmaps"]
        DS --> VAE["Beta-VAE rounds<br/>(MirroredStrategy, grad accumulation)"]
        VAE --> CKPT["checkpoints: vae_{encoder,decoder}_round_XX.keras"]
        VAE --> RF["train_random_forest()<br/>encode latents → fit RF"]
        RF --> ART["vae_encoder_{tag}.keras · random_forest_{tag}.joblib<br/>config_{tag}.json · rf_eval_artifacts_{tag}.joblib"]
        VAE -. "training_stats / injection_stats / latent_snapshots" .-> DB[("SQLite<br/>{output_path}/db/aetherscan.db")]
        DB --> PLOTS["training plots<br/>{output_path}/plots/"]
    end

    subgraph INF["inference"]
        CSV["CSV catalog(s)<br/>{data_path}/inference/"] --> GROUP["group_observations_from_csv()<br/>rows → 6-obs cadences<br/>(one per node for unspliced groups)"]
        H5[".h5 filterbank files"] --> ED
        GROUP --> ED["energy detection per cadence<br/>DC spike → bandpass flatten → k² threshold"]
        ED --> NPY["per-cadence stamp .npy + metadata .json<br/>cache/stamps/ed_&lt;fingerprint12&gt;/"]
        NPY --> ENC["InferencePipeline.run_inference()<br/>encoder → latents → RF P(true)"]
        ART -. "trained models" .-> ENC
        ENC -. "inference_results (positives) + inference_cadences manifest" .-> DB
        ENC --> VIZ["inference visualization suite<br/>plots/inference/{tag}/"]
    end
```

The train and inference halves share the models, the config/DB/logging infrastructure, and the
preprocessing conventions (downsample ×8 + log-norm) — a snippet at inference time is shaped
exactly like a training cadence.

## Process & thread topology

The main process owns TensorFlow and the GPUs. Worker pools and background threads
prepare data for it.

- **Main process threads**: the TF runtime (its own thread pool), the DB writer thread
  ([`DATABASE.md`](DATABASE.md)), the `QueueListener` logging thread
  ([`RUNTIME_SERVICES.md`](RUNTIME_SERVICES.md)), the 1 Hz resource-monitor thread, the
  round-data drainer thread (training), and the daemon preprocessing prefetch threads
  (streaming inference), with up to `inference.prefetch_depth` futures in flight (default 4),
  consumed in completion order (#401). See the streaming-loop section of
  [`INFERENCE_PIPELINE.md`](INFERENCE_PIPELINE.md).
- **Worker pools** (plain `multiprocessing.Pool`, fork-started on Linux): background
  downsampling (training load) and one persistent pool per streaming inference run for
  energy detection and stamp extraction or for tile reads and normalization. The producer
  owns its signal injection pool.
- **`RoundDataProducer`** (training only): a **spawn**-started process that owns its own
  injection worker pool and generates round _k+1_ while round _k_ trains. Spawn, not fork —
  the TF-laden parent holds locks a forked child could inherit mid-acquisition
  (see the `_MP_CONTEXT` note in [`round_data.py`](../src/aetherscan/round_data.py)).
- **Shared memory** carries the background plates (training), load-time chunks, and the
  streaming tile reader's raw and normalized blocks. Some large arrays use memmapped
  `.npy` files. Only the creator ever unlinks shared memory; the
  ResourceManager tracks and cleans up all of it.

The DB writer queue is a _thread_ queue — worker **processes** never write to the DB directly.
Stats generated in workers travel back over multiprocessing queues/IPC and are written by
main-process threads.

## Initialization order (`main.py:main()`)

The order is load-bearing — each step depends on the previous:

0. **Package import** — importing `aetherscan` runs [`src/aetherscan/__init__.py`](../src/aetherscan/__init__.py),
   which does `os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")` before any submodule TF import,
   so `from tensorflow import keras` resolves to `tf_keras` (#323). `setdefault`, so an explicit
   env value (or the container's export) wins.
1. `load_dotenv(find_dotenv())` — `.env` into `os.environ` before any module reads it
   (workers inherit the environment later).
2. `init_config()` — the `Config` singleton; everything else reads it.
3. `setup_argument_parser()` / `parse_args()` — hoisted ahead of `init_logger()` (arg parsing
   has no logger/manager dependency) so the run's effective `--save-tag` is resolved in time to
   name the per-tag log file `aetherscan_{tag}.log`, and `--output-path` in time to place it.
   A pure CLI-syntax error therefore exits
   before any singleton or thread is created.
4. `hold_tag()` acquires the per-tag lock under the effective output path (`--output-path` or
   the configured default). A held lock refuses startup before any manifest or log access,
   even with `--force-tag`. An in-place training relaunch then checks its manifest and restores
   omitted generator, background directory, normalization, and injection spec options before
   `init_logger(log_path=…, append=…)` starts queue-based logging.
5. `init_manager()` — the ResourceManager registers its `atexit` + `SIGINT`/`SIGTERM` handlers.
6. `register_logger()` — hands the logger to the manager so it is stopped **last** during
   cleanup (you can log during teardown of everything else).
7. Inference only: `resolve_inference_artifacts(args)` — downloads / locates the model artifact
   trio (encoder, RF, config JSON) via the HF resolution chain and writes the cached paths onto
   `args`, so `apply_saved_config` and `validate_args` see them as if passed on the CLI.
8. Inference only: `apply_saved_config(args.config_path)` — layers a saved training-run JSON
   under CLI flags _before_ validation, so `validate_args` checks the values inference will
   actually use. The saved `checkpoint` section is skipped (a training run's `save_tag` must
   not leak into an inference run).
9. `validate_args(args)` — semantic + cross-replica divisibility checks; no mutation.
10. `apply_args_to_config(args)` — CLI overrides land on the singleton.
11. `init_db()` — schema creation + migration, writer thread starts.
12. `init_monitor()` — 1 Hz sampling into `system_resources`.
13. `launch_dashboard()` — auto-launch the live monitoring dashboard (opt out with
    `--no-dashboard`); fully guarded, so a missing streamlit or a spawn failure only warns and
    never aborts the run.
14. Dispatch to `train_command()` / `inference_command()`; a `finally` block calls
    `manager.cleanup_all()` so non-daemon threads can't block exit.

Priority order for any parameter: `runtime defaults < loaded config < CLI args`
(see [`CONFIG_AND_CLI.md`](CONFIG_AND_CLI.md)).

## The singleton pattern

`Config`, `Database`, `Logger`, `ResourceManager`, and `ResourceMonitor` are all thread-safe
singletons (double-checked locking in `__new__`, `_initialized` guard in `__init__`, a
`_reset()` teardown hook used by the test suite). The rationale:

- **One authoritative instance per process.** Config values, the DB writer queue, the log
  queue, and the resource registry must be process-global — two `Database` instances would
  mean two writer threads racing on one SQLite file.
- **Import-order freedom.** Any module calls `get_config()` / `get_db()` / `get_manager()` / `get_logger()` / `get_monitor()`
  at _use_ time instead of threading instances through every constructor.
- **Deterministic teardown.** The manager holds references to the others and closes them in
  a strict order (processes → pools → shared memory → monitor → DB → logger).

Rules that follow (also in [`CLAUDE.md`](../CLAUDE.md)): always use the accessors, never
instantiate directly, and never mutate the config post-init from worker threads — reads are
unsynchronized by design, safe only because startup is the single writer.

Worker processes get a **copy** of the parent's singletons via fork (or none at all via
spawn); they must never touch the DB singleton and must route logging through
`init_worker_logging()`.

## Tag conventions

Every run is identified by `config.checkpoint.save_tag` — the **tag** — `{command}_{YYYYMMDD_HHMMSS}`,
resolved once at startup by `cli.resolve_save_tag()` (before `init_logger`, so the log / config /
artifacts all share one datetime). The tag keys every DB row and is the run's canonical identity;
on-disk **filenames, plot titles, and Slack messages instead carry the machine-scoped _display tag_**
`{command}_{machine}_{YYYYMMDD_HHMMSS}` (`aetherscan.display_tag`, host from `db.get_machine_name()`,
with the spliced machine name sanitized to filename-safe characters — identity on real RFC-1123
hostnames — so the display tag is safe to embed in a path by construction), so two hosts that resolve
the same command+datetime do not collide when their artifacts land in one directory (e.g. weights
copied bla0→blpc3). The display tag is presentation-only — nothing that keys
a DB row, `save_tag` included, changes:

| On the CLI | Resolves to | Use |
| --- | --- | --- |
| `--save-tag {test\|train\|inf\|bench}` | `{prefix}_{YYYYMMDD_HHMMSS}` | The user supplies only the prefix; the datetime is stamped at run time. |
| `--save-tag` omitted | `{subcommand}_{YYYYMMDD_HHMMSS}` (`train`→`train_…`, `inference`→`inf_…`) | The default label per subcommand. |
| `--load-tag {prefix}_{YYYYMMDD_HHMMSS}` | *(that tag is adopted)* | **Resume in place** — the run continues under the loaded tag (same `run_state` / DB rows / artifacts). |
| `--load-tag round_XX` | *(a fresh save-tag)* | Load a per-round checkpoint (needs `--load-dir checkpoints`; `CheckpointConfig.infer_start_round()` sets the start round to `XX+1`) into a **new** run. |

`round_XX` is the intermediate per-round checkpoint tag and is **load-only** (rejected on
`--save-tag`). A full-tag training relaunch requires the run's own readable manifest. A
configuration mismatch refuses the relaunch unless `--restart-tag` requests a fresh run under the
same tag. With a matching configuration, a manifest with no completed rounds and an unfinished
VAE stage resumes at round 1 with fresh weights. Otherwise the resume plan selects the run's
own final weights or the checkpoint for the last completed round. Before loading a
manifest-selected pair, the pipeline checks both files against the manifest's SHA-256 digests
when recorded.
If the live round pair is missing, unreadable during the digest check, or mismatched, the
relaunch loads a pair with the recorded digests from `checkpoints/archive/` in place if it
finds one. The pipeline searches in reverse order of directory names. The date and time in
start-up archive names put their most recent directory first. The search also considers
directories with other names. The pipeline checks the archive copy against the recorded
digests before and after reading it. A round load without a digest record warns that ownership
could not be verified. A final load without a digest record logs at INFO. Such a record may be
absent in an older manifest or after forest retraining invalidates `final_save`.
Inference uses the `inference_cadences` manifest for in-process
retries. Stale rows from failed attempts are flagged `superseded` in the DB
([`DATABASE.md`](DATABASE.md)). Because model filenames carry the
display tag, `--load-tag` resolves against **this host's** display tag — a run's artifacts copied
from another host are not found by `--load-tag`; load them with explicit
`--encoder-path`/`--rf-path`/`--config-path`, or via the HuggingFace path (fixed filenames).

## Directory layout & artifact map

Three roots, set by `AETHERSCAN_{DATA,MODEL,OUTPUT}_PATH` (defaults under
`/datax/scratch/zachy/...`; the container binds them 1:1 so absolute paths stay valid):

```
{data_path}/
├── training/                          # legacy background .npy files (data.train_files)
├── testing/                           # preprocessed test .npy files (config.data.test_files)
├── inference/                         # CSV catalogs (config.data.inference_files)
└── cache/                             # unified preprocessing-cache root (#412)
    ├── stamps/ed_<fingerprint12>/     # content-addressed per-cadence stamp .npy + metadata
    │                                  #   .json — <sha12-of-ordered-h5-paths>.npy: runs and
    │                                  #   catalogs sharing an ED config reuse each other's stamps
    │                                  #   (with --skip-receiver-regions the name also hashes
    │                                  #   the band label and its receiver-table entry)
    ├── tiles/<display-tag>/run_<fp12>/ # tile metadata and pixels, per run and fingerprint
    └── pfb/pfb_response_*.npy         # content-addressed PFB passband responses (tag-independent)

{model_path}/
├── vae_encoder_{tag}.keras            # final encoder (the inference model)
├── vae_decoder_{tag}.keras            # final decoder (needed for latent traversal)
├── random_forest_{tag}.joblib         # final RF classifier (the winning latent variant)
├── random_forest_{tag}_{variant}.joblib   # every variant of the #282 sweep (post-hoc comparison)
├── rf_calibrator_{tag}.joblib         # kept probability calibrator (only calibrated runs)
├── rf_eval_artifacts_{tag}.joblib     # val features/labels/probas consumed by all RF plots
├── rf_shap_values_{tag}.joblib        # cached SHAP values (summary/interaction/log-loss)
├── rf_shap_clustering_{tag}.joblib    # cached SHAP-space UMAP embedding + KMeans labels
├── umap_{obs,cadence}_nn{n}_md{m}_{tag}.joblib   # persisted UMAP projections
└── checkpoints/                       # per-round vae_{encoder,decoder}_round_XX.keras
    └── archive/<timestamp>[_NN]/      # previous runs' checkpoints, moved aside at startup

{output_path}/
├── config_{tag}.json                  # resolved config snapshot (written by final_save / inference)
├── run_state_{tag}.json               # training manifest (stages, completed rounds, checkpoint digests)
├── inference_reference_cloud_{tag}.npz # MC-scored survey reference cloud (candidate uncertainty plot)
├── inference_reference_cloud_state_{tag}.npz         # resumable reference-cloud snapshot
├── inference_reference_cloud_state_{tag}.npz.refused # most recent snapshot refused on load
├── db/aetherscan.db                   # SQLite (WAL) — all stats/results tables
├── logs/aetherscan_{display_tag}.log  # this run's log (appends when the run adopts a tag)
├── logs/aetherscan_{display_tag}.lock # advisory lock file with the last holder's JSON record
├── round_data/{tag}/round_XX/         # per-round training memmaps (deleted after the round trains)
│   └── rf/                            #   plus the RF training dataset
└── plots/
    ├── resource_utilization_{tag}.png # monitor resource plot (mode-agnostic)
    ├── benchmark_report_{tag}.png      # end-of-run resource report (mode-agnostic)
    ├── perband_inference_perf_{tag}.png # per-band ED wall-clock (inference only; same report gate)
    ├── training/{tag}/*.png            # end-of-training diagnostics (incl. posterior_collapse_{tag}.png
    │                                   #   and latent_variant_selection_{tag}.png)
    │   └── checkpoints/*_round_XX.png  #   per-round diagnostics (archived like model checkpoints)
    └── inference/{tag}/
        ├── *.png                      # inference viz suite (incl. candidate_uncertainty_{tag}.png)
        ├── candidate_events_{tag}.csv
        ├── candidate_events_{tag}.json
        ├── candidate_event_stamps_{tag}.csv
        └── events/
            └── candidate_event_{event_id}_{tag}.png
```

The inference visualization suite and the standalone candidate event command use
the same writer for the event files.

> In the tree above `{tag}` is shorthand: on disk these filenames carry the machine-scoped display
> tag (`{command}_{machine}_{datetime}`, see [Tag conventions](#tag-conventions)) while DB rows key
> off the plain tag. The UMAP joblibs (`umap_*_{tag}.joblib`) are the one deliberate exception —
> they keep the **plain** tag so a cross-host reader (inference on another node) can reconstruct
> their path from the *training* run's DB tag.

The tag lock file stays on disk: the pipeline never removes one. Removing one by hand is safe only
while nothing can be starting or running under that tag (a start that had already opened the old
file and one that creates a new file would both acquire; a surviving worker may still hold the old
one); for a tag whose run ended long ago that is the case. Each output root and host has its own
lock for the tag. Starts on different hosts or with `--output-path` values that select different
roots can both acquire the same tag even if they share the model and data roots. On local file
systems, forked children can keep the lock after the parent exits (measured on the cluster's XFS).
Where `flock` is emulated with POSIX record locks, as on NFS, a forked child is not expected to
keep it (not measured here). Children started by spawn or exec do not inherit it. If the file
system lacks `flock` support, startup proceeds with a warning and a second start can use the same
tag.

Startup hygiene: `train.py:archive_directory()` moves (fresh run) or copies (resume) existing
checkpoints/plots into `archive/<timestamp>/` and deletes `round_XX`-stamped files at or above
the resume round; `round_data.py:prepare_round_data_dir()` applies the same policy to round
data, except it deletes rather than archives (a round is ~295 GB) and keeps completed rounds
only when their `.done` manifest validates.
If that second's timestamp is taken, the start-up uses the first free suffix from `_01` to `_99`.
If all 100 names are taken, archiving fails before moving or copying files. An exclusive lock on
the checkpoint or plot directory serialises its start-up archiving. If `flock` is unsupported,
as on NFS where a read-only directory descriptor cannot take an exclusive lock, every start-up
warns and concurrent archiving can interleave.

## Fault-tolerance model (summary)

Both commands wrap their pipeline in a bounded retry loop (`max_retries`/`retry_delay`,
Pattern C flags — the two modes have independent settings). What makes retries _safe_ is
persistent state, not the loop:

- **Training**: `run_state_{tag}.json` records completed rounds and pipeline stages
  (`vae_rounds → vae_plots → rf_train → final_save → rf_plots → hf_upload`, with upload
  optional). Saving before RF plots makes the models and config available while diagnostics
  run. A rebuilt pipeline skips finished work, resumes mid-round-loop from the last checkpoint,
  and marks stale DB rows superseded. RF plotting publishes both SHAP caches and the SHAP
  worker forest re-dump atomically. Unreadable SHAP caches are rebuilt when their inputs are
  available. Details in
  [`TRAINING_PIPELINE.md`](TRAINING_PIPELINE.md).
- **Inference**: preprocessing resumes off each cadence's on-disk `.npy`; the inference stage
  resumes off live `status='inferred'` rows in the `inference_cadences` DB manifest. One bad
  cadence never aborts the catalog. Details in
  [`INFERENCE_PIPELINE.md`](INFERENCE_PIPELINE.md).

SIGINT and SIGTERM raise `ShutdownRequested`, which bypasses the retry loops and unwinds
to main-thread cleanup. A direct `KeyboardInterrupt` also propagates out of either retry
loop. See [`RUNTIME_SERVICES.md`](RUNTIME_SERVICES.md#signal-handling).

## Where to go next

- Run/build/debug the container and GPUs: [`GPU_RUNTIME_GUIDE.md`](GPU_RUNTIME_GUIDE.md)
- Add a flag or config field: [`CONFIG_AND_CLI.md`](CONFIG_AND_CLI.md)
- Training internals: [`TRAINING_PIPELINE.md`](TRAINING_PIPELINE.md)
- Inference internals: [`INFERENCE_PIPELINE.md`](INFERENCE_PIPELINE.md)
- Energy detection & signal injection: [`PREPROCESSING.md`](PREPROCESSING.md)
- Model math: [`MODELS.md`](MODELS.md)
- Storage & schema: [`DATABASE.md`](DATABASE.md)
- Logging/cleanup/monitoring: [`RUNTIME_SERVICES.md`](RUNTIME_SERVICES.md)
- Stage timing & benchmarking: [`BENCHMARKING.md`](BENCHMARKING.md)
- Tests: [`TESTING.md`](TESTING.md)
- CI/CD & assistant workflows: [`GITHUB_AUTOMATION.md`](GITHUB_AUTOMATION.md)
- Releases: [`RELEASE.md`](RELEASE.md)
