---
name: aetherscan-repo-context
description: Deep-dive context for working inside the Aetherscan repo — Breakthrough Listen's deep-learning SETI pipeline (Beta-VAE → Random Forest, multi-GPU). Use when developing, debugging, configuring, running, or reviewing changes to this codebase, or when answering questions about its install paths, CLI, config system, conventions, contribution workflow, or security practices.
---

# Working in the Aetherscan Repo

Aetherscan is Breakthrough Listen's first end-to-end production-grade deep-learning pipeline for SETI at scale. It detects anomalies in radio spectrograms with technosignature-like characteristics by pairing a **beta-VAE** (dimensionality reduction / feature extraction) with a **Random Forest** ensemble (candidate detection). It is based on [Ma et al. 2023](https://arxiv.org/abs/2301.12670) and runs single-node data-parallel distributed training/inference.

> **Scope.** `CLAUDE.md` (repo root) holds the lean, always-on rules; this skill is the on-demand deep-dive — read it when a task needs more than the essentials. The authoritative sources are `README.md`, `CONTRIBUTING.md`, `SECURITY.md`, `KNOWN_ISSUES.md`, and `docs/`; when this file disagrees with them, they win and this file should be updated. **All paths below are relative to the repository root** (an agent's working directory).

---

## Entry Point & How to Run

`src/aetherscan/main.py` is the **primary** designated entry point for the pipeline. Non-development workflows should never call other scripts/modules directly — the exceptions are `aetherscan-dashboard`, the console script for manual dashboard runs against a saved DB (see `dashboard_cli.py`), and the standalone tools under `utils/` (background compilation, injection recovery, the location probe and the reports). `main.py` dispatches to one of two subcommands via the first positional argument: `train` or `inference`.

There are three install paths — two off the same source tree, plus the published PyPI package for off-cluster use:

| Path                                        | Status                                                     | When                          | Launcher                                                                    |
| ------------------------------------------- | ---------------------------------------------------------- | ----------------------------- | --------------------------------------------------------------------------- |
| **NGC container** (Apptainer/SingularityCE) | Canonical; runs on both clusters; only option on Blackwell | Default                       | `./utils/run_container.sh python -m aetherscan.main {train\|inference} ...` |
| **Conda env**                               | Alternative; **Ampere only**                               | When containers aren't usable | `PYTHONPATH=src python -m aetherscan.main {train\|inference} ...`           |
| **PyPI package** (`pip install aetherscan`) | Off-cluster analysis; container still **mandatory on Blackwell** | Local / off-cluster use | `pip install aetherscan` → `python -m aetherscan.main {train\|inference} ...` (a **v1.0.0** install — pinned, or resolved while it is still the newest published release — needs the `tf_keras` workaround; see the **Install From PyPI (pip)** section of `README.md`; fixed from v1.1.0) |

CLI flags are identical across all three install paths; only the launcher differs. For the two source-tree paths, `PYTHONPATH=src` makes the `aetherscan` package importable from `src/` without a `pip install -e .` (the container sets `PYTHONPATH` automatically); the installed PyPI wheel needs no `PYTHONPATH`.

- **Container image:** `utils/run_container.sh` pulls the prebuilt image from GHCR on first run and caches it as `aetherscan-ngc25.02.sif` — the canonical path (on a release checkout, no manual build). A release checkout pulls `ghcr.io/zachtheyek/aetherscan:v<version>` exactly; a `.devN`/`master` checkout resolves the newest published release tag **at or below its own version** via the anonymous GHCR tag API (#424 — strictly below the `.dev` base, so a checkout never silently runs an image newer than its own code; on resolver failure the cached sidecar's ceiling-compatible tag is preferred, then `:latest`). The `<sif>.pulled-tag` sidecar records the pulled ref (line 1) + manifest digest (line 2), and a wrapper-pulled `.sif` is digest-checked against the registry on every run — a retag is warned about and re-pulled over automatically (atomic publish; the cached image survives a failed pull), while a sidecar-less (user-built or manually pulled) `.sif` is never verified or deleted by default: the wrapper warns it cannot vouch for it, and only `AETHERSCAN_FORCE_REPULL=1` replaces it with a fresh pull of the published image (kept if that pull fails). All registry checks fail open — an unreachable registry never blocks a run that has a cached image (only a first-ever pull with nothing cached still needs the registry). Building from `aetherscan.def` (`singularity build aetherscan-ngc25.02.sif aetherscan.def`, or `apptainer build ...` — same recipe, either runtime, on the cluster you'll run on) is the **fallback**: a non-x86_64 host, a driver below the CUDA 12.8 floor, local `requirements-container.txt` edits, or no matching published image — no release qualifies under the checkout's ceiling, or a `.devN`/`master` checkout whose `requirements-container.txt` has moved past the release it resolves (a pull fetches a *released* image, never a master build).
- **Conda env:** `conda env create -f environment.yml && conda activate aetherscan`
- **PyPI (off-cluster):** `pip install aetherscan`; full detail in `README.md` → "Install From PyPI (pip)". A **v1.0.0** install — pinned, or resolved while it is still the newest published release — needs a one-time workaround (fixed from v1.1.0, issue #323): `pip install "tf_keras~=2.17.0"` plus `export TF_USE_LEGACY_KERAS=1`, because the released `.keras` weights are Keras-2 format while the v1.0.0 manifest pulls Keras 3. Point `AETHERSCAN_{DATA,MODEL,OUTPUT}_PATH` at writable paths (they default to the on-cluster `/datax/scratch/zachy/...` roots); bare `inference` with no `--encoder-path`/`--rf-path`/`--config-path` resolves and downloads the installed release's matching HF weights (`v<installed version>` exactly); a non-release install (e.g. `.devN`) instead takes the newest release tag at or below its own version — the same ceiling rule as the container and conda runtimes (#424). Caveats: **no CPU mode** (both `train` and `inference` hard-exit when no GPU is visible); Blackwell must use the container; the two end-of-run report PNGs never render because the wheel ships only `src/aetherscan`, not `utils/` (`benchmark_report.py` / `perband_report.py` log a warning and skip — the inference viz suite, DB, and results are unaffected); the live dashboard needs `pip install 'aetherscan[dashboard]'`.
- **`utils/fetch_run_outputs.sh`** rsyncs one run's outputs from remote cluster node(s) to the local `outputs/` tree, selecting tagged files by the `*_<save_tag>.*` suffix and renaming each to `<machine>_<basename>` (collision-free across nodes). `<train|inference> <save_tag> <machine>...`. Training fetches tagged models, plots, and logs; inference fetches tagged plots and logs only, and that branch of the script is still marked provisional. `--all` adds training checkpoints/archive (nothing for inference yet), `--db` pulls SQLite DBs into `outputs/data/db/`, and `--dry-run` previews transfers.
- **`utils/kill_pipeline.sh`** stops one run of the invoking user on the same machine. Use `--pid PID` for a live main or `--tag TAG` with the full round-data directory name to select a training run or orphan through `producer.pid`. Main selection checks the UID and launch command and rejects workers with a live pipeline parent. Start the run as `python -m aetherscan.main ...` with a space-free interpreter path. Flags such as `-uB` are allowed before `-m`. Flags with separate arguments are unsupported. A producer must match the Python spawn command and have started no later than one minute after the pidfile's mtime. An inspectable non-Python parent (init or a subreaper) marks an orphan. A Python parent must pass live main-process validation. With no selector the script stops a sole main or, if none exists, a sole orphan. It lists multiple candidates without signalling, removes a reaped orphan's matching pidfile, and leaves stale pidfiles in place. The default sends SIGTERM for cleanup, then SIGKILL after 120 seconds if needed. Options include `--force`, `--dry-run`, `--timeout N`, and `--round-data-root DIR`.
- **`utils/run_container.sh`** auto-detects apptainer vs singularity (Apptainer wins when both present), sets `--nv` for GPU passthrough, auto-loads `<repo>/.env`, and bind-mounts the repo + `AETHERSCAN_{DATA,MODEL,OUTPUT}_PATH` 1:1 so absolute paths persisted in the DB stay valid across host and container. **The repo bind is over `/workspace/aetherscan` with `PYTHONPATH=/workspace/aetherscan/src`, so the container executes the CURRENT LOCAL CHECKOUT — the image tag does not pin the code you run.** Pulling master mid-experiment silently changes what subsequent container runs execute (this once contaminated a benchmarking grid); for a code-pinned run, check out the wanted ref first. `AETHERSCAN_EXTRA_BINDS` (comma-separated host paths) appends additional 1:1 binds for data outside the standard dirs (e.g. raw `.h5` files under `/datag` for inference); the runtime's native `SINGULARITY_BIND` / `APPTAINER_BIND` still pass through and are additive. When `HF_HOME` is set it is bound 1:1 and forwarded too — it must be an existing absolute directory (the wrapper fails fast otherwise); point it at scratch so HF weight downloads persist and don't fill `$HOME`.
- **`utils/start_tmux_session.sh`** (optional) spins up a four-window tmux session — a single-pane `pipeline` working window plus three monitoring windows: `htop` (htop 75% / CPU-MEM ticker 25%), `nvidia-smi`, and `data` (four vertical panes: `/dev/shm`, then `tree` of data / models / outputs). Idempotent.

**Common invocations:**

```bash
# Train (container, canonical)
./utils/run_container.sh python -m aetherscan.main train --save-tag train

# Train (conda source, Ampere)
PYTHONPATH=src python -m aetherscan.main train --save-tag train

# Inference from a pre-processed .npy
./utils/run_container.sh python -m aetherscan.main inference \
    --test-files real_filtered_LARGE_test_HIP15638.npy \
    --encoder-path /path/to/vae_encoder.keras \
    --rf-path /path/to/random_forest.joblib \
    --config-path /path/to/config.json

# Inference from raw .h5 (triggers energy-detection preprocessing) — bind
# extra host paths if the .h5 files live outside the standard bind mounts
AETHERSCAN_EXTRA_BINDS=/datag ./utils/run_container.sh python -m aetherscan.main inference \
    --inference-files complete_cadences_catalog.csv \
    --encoder-path /path/to/vae_encoder.keras \
    --rf-path /path/to/random_forest.joblib \
    --config-path /path/to/config.json
```

---

## Configuration & CLI

Hierarchical, dataclass-based config with a thread-safe singleton. Resolution order at command time:

1. **Defaults** — in `src/aetherscan/config.py`
2. **Environment variables** — for paths and secrets
3. **CLI flags** — override both on startup

At runtime, the singleton `Config` is read via `get_config()` and may be modified programmatically. See `docs/CONFIG_AND_CLI.md`.

- **Inference inputs** — a configured `--inference-files` catalog list selects energy detection on raw `.h5` files and takes precedence over legacy `--test-files` arrays. Validation checks file existence only for the active mode, warns if both flags were passed, and rejects an empty catalog list.
- **Training generator and normalization** — `--generator legacy` and `--normalization legacy_split` are the defaults. `--generator v2` requires a compiled `--background-dir` and an explicit shared `--normalization`; `--injection-spec` optionally overrides the versioned defaults via JSON. A v2 resume repeats these selections. The model config saves the normalization mode and version, which inference restores and validates.

**Secrets & paths** come from a `.env` file at the repo root (gitignored). Shell `export` takes precedence over `.env`. The container wrapper forwards `SLACK_*`, `AETHERSCAN_*`, `HF_TOKEN`, and (when set) `HF_HOME` via `--env` (`HF_HOME` is additionally bound 1:1 and must be an existing absolute dir; the wrapper fails fast otherwise); the source path loads the **whole** `.env` into `os.environ` at the top of `main.py` via python-dotenv.

```ini
# .env example
# Defaults to /datax/scratch/zachy/{data|models|outputs}/aetherscan; CLI flags override
AETHERSCAN_DATA_PATH=/path/to/data
AETHERSCAN_MODEL_PATH=/path/to/models
AETHERSCAN_OUTPUT_PATH=/path/to/outputs
# Optional: comma-separated extra host paths for run_container.sh to bind 1:1
AETHERSCAN_EXTRA_BINDS=/extra/host/paths
# Only needed for uploading model weights to the HuggingFace Hub (train --hf-upload);
# downloads (the inference default) hit a public repo and need no token
HF_TOKEN=your-huggingface-write-token
# Optional: redirect the HuggingFace download cache off $HOME (existing absolute dir;
# run_container.sh binds + forwards it)
# HF_HOME=/path/to/hf_home
# Slack integration auto-disables if unset
SLACK_BOT_TOKEN=your-slack-bot-token
SLACK_CHANNEL=your-slack-channel
```

See the [CLI Reference](../../../README.md#cli-reference) for commands that print the help.

---

## Project Structure

The tree below annotates the **source** layout. For the complete repository structure — root-level build/config files (`pyproject.toml`, `environment.yml`, `aetherscan.def`, `Dockerfile`, `requirements-container.txt`, `.pre-commit-config.yaml`), governance docs (`CLAUDE.md`, `CONTRIBUTING.md`, `SECURITY.md`, `KNOWN_ISSUES.md`, `AI_POLICY.md`), and the `.claude/` and `.github/` directories — see the Project Structure tree in `CONTRIBUTING.md` (the canonical source).

```
src/aetherscan/
├── main.py              # Entry point, command dispatch, GPU strategy setup (NCCL + fallback)
├── cli.py               # Argument parsing, validation, config override
├── config.py            # Configuration dataclasses & defaults (singleton)
├── train.py             # Training orchestration, curriculum learning, checkpointing
├── round_data.py        # Disk-backed (memmap) round datasets + background producer process
├── run_state.py         # Persisted training-run manifest (stage-aware resume)
├── inference.py         # Inference orchestration, candidate detection
├── tile_grid.py         # Grid placement and block reads for tile inference
├── tile_reader.py       # Tile workers and bounded read-ahead into shared buffers
├── receiver_bands.py    # Shared receiver ranges, notch filters, and interval rules
├── location_probe.py    # Preprocessing and scoring at one cadence frequency
├── injection_recovery.py # Physical injections and isolated/joint cascade replay
├── inference_viz.py     # End-of-run inference visualization suite
├── candidate_figures.py # Candidate and event figures (TF-free forkserver renderer)
├── candidate_events.py  # Group candidate stamps and write event catalogues
├── candidate_triage.py  # Report-time frequency exclusion + OOD review ordering (TF-free; stdlib-only at import)
├── normalization.py     # Shared model input transforms and display inversion
├── preprocessing.py     # Loading / downsampling / log-normalization + energy detection
├── backgrounds.py       # Compile raw background shards and split by session
├── owned_tmp.py         # Owner-tagged cache temporaries and abandoned-file cleanup
├── pfb.py               # PFB static passband equalization (bandpass flattening)
├── data_generation.py   # Synthetic signal injection — batched memmap workers + background producer
├── data_generation_v2.py # Physical injection into native background shards
├── signal_model.py      # Physical narrowband model and native-resolution renderer
├── track_vetting.py     # Native-resolution candidate track families and ON/OFF measurements
├── seeding.py           # Root-seed stream derivation (reproducible train + inference runs)
├── benchmark.py         # Always-on stage timing to the pipeline_stages table
├── dashboard.py         # Streamlit live-monitoring dashboard (DB-driven)
├── dashboard_launcher.py # Spawns the headless dashboard subprocess (guarded)
├── dashboard_cli.py     # Console entry point for manual dashboard runs (aetherscan-dashboard)
├── hf_hub.py            # HuggingFace Hub artifact upload/download
├── tag_guards.py        # Fail-early --save-tag dedup guards
├── display_tag.py       # Machine-scoped {command}_{machine}_{datetime} for filenames + plot titles (stdlib-only; DB tag unchanged)
├── rf_metrics.py        # Pure RF eval-metric helper (persisted to training_stats by train.py)
├── shap_parallel.py     # RF SHAP process-pool wrapper (TF-free; called by train.py)
├── latent_variants.py   # Latent-representation variant catalogue + selection/calibration (TF-free; shared by train.py + inference.py)
├── latent_gif.py        # Process-parallel latent-GIF frame renderer (TF-free; called by train.py)
├── models/{vae,random_forest}.py
├── db/db.py             # Thread-safe SQLite, async queue-based writes, schema migration, supersede semantics
├── logger/              # Multi-handler logging + Slack integration
├── monitor/monitor.py   # Background resource monitoring (CPU, RAM, GPU)
└── manager/manager.py   # Resource lifecycle management (pools, shared memory)
utils/                   # benchmark_report.py, candidate_rfi_report.py,
                         # candidate_event_report.py (standalone event catalogue),
                         # compile_backgrounds.py, fetch_run_outputs.sh, find_optimal_configs.py,
                         # get_system_info.sh, hf_tag_release.py, injection_recovery.py, kill_pipeline.sh,
                         # perband_report.py, print_cli_help.py,
                         # probe_candidate_location.py, run_container.sh,
                         # start_tmux_session.sh, verify_train_test_files.py
docs/                    # Full technical doc suite, one doc per pipeline surface —
                         # indexed in docs/README.md; start at docs/ARCHITECTURE.md
tests/                   # Pytest suite: unit/ (CI surface) + gpu/cluster-marked
                         # integration/ smokes — see the "Testing" section below
benchmarks/              # Standalone benchmarks — CPU micro-benchmarks + a GPU
                         # benchmark (bench_gpu.py, container-only); not collected
                         # by pytest. See benchmarks/README.md + docs/BENCHMARKING.md
```

---

## Architecture Patterns (load-bearing)

- **Distributed training/inference** — Gradients sync via TF `MirroredStrategy` + NCCL AllReduce, with gradient accumulation for larger effective batches under low VRAM. All TensorFlow model ops **must** occur within `strategy.scope()`.
- **Cadence-aware composite loss** — beta-VAE reconstruction + β-weighted KL divergence + α-weighted true/false clustering (ON-ON / OFF-OFF proximity, ON-OFF separation for true signals; uniform for false).
- **Curriculum training** — progressive SNR difficulty with adaptive LR that decays on validation plateaus and resets each round; per-round checkpointing. A persisted run manifest (`run_state_{save_tag}.json`) drives fault-tolerant resume: an explicit stage machine (vae_rounds → vae_plots → rf_train → final_save → rf_plots; the final models and config are written before the RF diagnostics) skips completed stages, and stale DB rows from failed attempts are marked superseded (never deleted).
- **Thread-safe singletons** — `Config`, `Database`, `ResourceManager`. Always use the accessors `get_config()`, `get_db()`, `get_manager()`; never instantiate directly.
- **Shared-memory zero-copy parallelism** — worker pools communicate via shared memory (no serialization). Allocate via `manager.create_shared_memory()`; ResourceManager owns cleanup. Only the **creator** may call `shm.unlink()`, never workers. Training-round datasets are disk-backed memmaps (`round_data.py`): workers write disjoint row ranges in-place, eliminating per-sample IPC; steady-state reads come from page cache.
- **Data holders** — `TrainDataHolder` / `VizDataHolder` (`train.py`) wrap memmap references (or arrays) with a lock. RF training reuses `TrainDataHolder` via `prepare_distributed_train_dataset`. Call `holder.clear()` after processing completes. (Inference encodes directly from numpy slices since #298 — no holder on that path.)
- **Generator v2** — `utils/compile_backgrounds.py` cuts native-resolution raw-power shards from inference catalogs. Generation draws from session-disjoint train/validation/test partitions and stores per-row partition and injection provenance. `signal_model.py` integrates a drifting Gaussian line over signed frequency bins and real integration times, including gaps between observations. v2 injects at native resolution before frequency averaging and shared normalization. See `docs/TRAINING_DATA.md`, `docs/TRAINING_PIPELINE.md`, and `docs/PREPROCESSING.md`.
- **Background data producer** — `RoundDataProducer` (spawn-started process with its own worker pool) generates round k+1 while round k trains, and pre-generates the RF training dataset while the **last** round trains (queued at the top of the final round; the producer stays alive only until `train_random_forest` consumes it, then winds down). Registered with ResourceManager as a `ManagedProcess`. `CUDA_VISIBLE_DEVICES` is blanked so the producer tree never initializes CUDA; logging crosses the spawn boundary via a `QueueListener` relay.
- **Producer shutdown and restart** — producer workers watch a pipe for producer death. The producer's SIGTERM handler kills its workers directly and attempts to remove its v2 spool. On a graceful exit, pool teardown gets five seconds before worker kill. The parent's `shutdown()` bounds both the producer wait and the log-relay join. Before loading the training manifest or deleting round data, `reap_stale_producer()` checks the scoped PID/start-time record, refuses a concurrently live run, and reaps a verified orphan. A pidfile alone cannot authorize a signal. See `docs/TRAINING_PIPELINE.md`.
- **Signals** — SIGINT/SIGTERM unwind to main-thread cleanup with watchdog deadlines for acknowledgement and cleanup. Exit statuses are 130 and 143, respectively. Pool workers take SIGTERM with the default action (`init_shutdown_neutral_worker` for managed pools, `_init_producer_worker` for the producer's pool, and the worker initializers for standalone use). Forkserver plot workers inherit the default. This lets the kernel stop workers blocked on task-queue locks. **Never log, lock, or wait inside a SIGTERM handler.** See `docs/RUNTIME_SERVICES.md`.
- **Plot-stage pools** — candidate figures, latent GIF frames, UMAP sweeps, and SHAP use the managed forkserver `plot_worker_pool()`. Normal context exit drains work. Exceptional exit or manager cleanup cancels queued work, terminates workers, and kills survivors after the shared timeout. See `docs/RUNTIME_SERVICES.md`.
- **Inference decision and uncertainty** — `--decision-score deterministic` is the default: the pass-1 probability decides and the screen gates uncertainty sampling (`--mc-draws 0` disables it). `mc_mean` requires a pass above the screen and at least one draw, then uses the sampled mean. Both compare strictly against the classification threshold in float32. MC draws and reference-cloud priorities use separate streams keyed by root seed, the cadence digest from ordered observation paths, and each stamp's start fine-channel. Legacy arrays use a basename/size digest and original row positions if start channels are absent. See `docs/INFERENCE_PIPELINE.md`.
- **Cascade diagnostics** — `utils/probe_candidate_location.py` wraps `aetherscan.location_probe` and traces a cadence frequency through the cascade. On the PFB path it recomputes and uses the passband response on each probe, checking any cached response without populating or repairing the cache. `utils/injection_recovery.py` uses the physical signal model on held-out cadences and replays production proposal and scoring. Isolated trials drive the recovery curves, and joint replay measures merge interactions. See `docs/BENCHMARKING.md` and `docs/INJECTION_RECOVERY.md`.

---

## Code Style & Conventions

Enforced by **ruff** (lint + format) via pre-commit; full config in `pyproject.toml` under `[tool.ruff]`.

- **Target**: Python 3.10 (lowest common denominator across the conda 3.10 and container 3.12 paths). **Line length 100** (formatter wraps; `E501` is intentionally ignored).
- **Modern typing** — every module starts with `from __future__ import annotations` (isort's `required-imports`/`I002` auto-inserts it). Use PEP 604 unions (`X | None`, not `Optional[X]`) and PEP 585 generics (`list[int]`, `dict[str, float]`, not `typing.List`/`Dict`). Annotate args **and** return types. The `UP` family auto-fixes legacy idioms.
- **Docstrings** — short, plain prose. No Sphinx/Google/Numpy section markers. One-liners are fine for self-evident helpers.
- **Logging** — `logger = logging.getLogger(__name__)`, f-strings for messages. `T20` rejects bare `print()` outside one-off `utils/` scripts (and the self-logging `slack_handler.py`); `G001`–`G003` reject `%`/`str.format()`/`+` pre-formatted log messages. The Slack handler attaches automatically when `SLACK_BOT_TOKEN` is set, so anything at `INFO+` may surface in Slack — keep messages information-dense and **free of secrets**.
- **Config access** — `get_config()` returns `Config | None`; the canonical idiom guards `if config is None: raise ValueError(...)` (None only happens if `init_config()` hasn't run — a programming error).
- **Dataclass mutable defaults** — always `field(default_factory=...)`, never a bare `[...]` (shared mutable state; `B`/bugbear flags it).
- **Retry/error-handling** — pipeline retry loops catch `KeyboardInterrupt` separately and re-raise, log with `logger.error`, then either retry after `time.sleep(retry_delay)` or `sys.exit(1)`. On a retry or best-effort path the first statement after `except Exception as e` is `raise_if_shutdown_requested(e)`, before logging or retrying, so a requested stop is never retried. Resume is manifest-driven (no checkpoint hunting): the `TrainingRunState` manifest tells the new pipeline which rounds/stages already completed. Non-critical stages (plots) record failures without forcing a retry; `main.py` exits nonzero if they never recover. Reference: `train_command` / `inference_command`, `run_state.py`.
- **Naming** — descriptive full words (`num_training_rounds`, not `n`/`bs`). Single letters only in tight loops / math / indexing.

| Element       | Convention  | Example                  |
| ------------- | ----------- | ------------------------ |
| Classes       | PascalCase  | `DataGenerator`          |
| Functions     | snake_case  | `run_training_pipeline`  |
| Constants     | UPPER_SNAKE | `MAX_RETRIES`            |
| Private       | \_prefix    | `_init_worker`           |
| Config fields | snake_case  | `per_replica_batch_size` |

**Grep-friendly inline comment markers** (used consistently): `# TODO:` (actionable work), `# NOTE:` (rationale/question), `# FIX:` (known issue, no time now), `# BUG:` (known bug, often with workaround), `# TEST:` (behavior to verify — now backed by the `tests/` suite). Prefer `# NOTE:` over `# TODO:` when there's no obvious action.

---

## Testing

The `tests/` suite splits along a hardware axis:

- **`tests/unit/`** — hardware-independent tests for modules, cross-module contracts, tooling, and subprocess behavior. This is the CI surface and must pass on a CPU-only runner.
- **`tests/integration/`** — `gpu`+`cluster`-marked checks outside CI. The training and inference smokes launch `python -m aetherscan.main ...` as a subprocess. Model behavior and seeding determinism exercise generation, scoring, or training in-process. The recovery smoke compares joint replay with ordinary GPU inference on synthetic HDF5 copies using a local smoke model bundle.

**Default selection — matches what CI runs** (`.github/workflows/tests.yml`, on Python 3.10, 3.11, and 3.12), no GPUs or cluster data needed. CI adds an explicit `and not integration` as a defense-in-depth leak-guard (see the markers table below), so the exact CI expression is `pytest -m "not gpu and not cluster and not integration" -q`; today the two expressions select the same set because every `integration` test is also `gpu`+`cluster`.

```bash
pytest -m "not gpu and not cluster" -q
```

`pyproject.toml`'s `[tool.pytest.ini_options]` sets `pythonpath = ["src"]`, so **pytest needs no `PYTHONPATH=src` prefix** (unlike running `main.py` from source); it also sets `testpaths = ["tests"]` and `--strict-markers` (a typo'd marker is a collection error, not a silently-ignored one).

**Markers** (declared in `pyproject.toml`; `--strict-markers` rejects undeclared ones):

| Marker        | Meaning                                          | In default selection?   |
| ------------- | ------------------------------------------------ | ----------------------- |
| `slow`        | Slower CPU tests (e.g. builds real TF graphs)    | **Yes** — CI runs them  |
| `gpu`         | Needs one or more physical GPUs                  | No                      |
| `cluster`     | Needs cluster-resident data/models (blpc3/bla0)  | No                      |
| `integration` | End-to-end pipeline runs; **skips isolation**    | No — also `gpu`+`cluster`; CI excludes by marker too as a leak-guard |

**Isolation.** The autouse `aetherscan_isolated_env` fixture in `tests/conftest.py` wraps every non-integration test: it points `AETHERSCAN_{DATA,MODEL,OUTPUT}_PATH` at a fresh `tmp_path` tree, deletes `SLACK_BOT_TOKEN`/`SLACK_CHANNEL` (tests must never talk to Slack), resets all five singletons (`Config`, `Database`, `Logger`, `ResourceManager`, `ResourceMonitor`) via their `_reset()` hooks, then on teardown stops any leaked background threads/pools and restores the snapshotted SIGINT/SIGTERM handlers and stdout/stderr. Net effect: tests never touch real data and can't leak state into one another. Integration tests are exempt and inherit the real environment.

**Discipline.** Run the suite (or the subset you can) before claiming a change works, and **ship unit tests with new logic** — every behavior change should land tests under `tests/unit/` in the matching `test_<module>.py` (create it if the module is new).

**Dependencies in CI.** `tensorflow-cpu==2.17.*` stands in for the container's GPU TensorFlow, with legacy `tf_keras` installed separately using `--no-deps`. All jobs install the image-build pins from `requirements-container.txt`. The Python 3.10 job uses conda pins for h5py, pandas, psutil, and pytest. Python 3.11 uses the declared h5py, pandas, and psutil ranges, and Python 3.12 uses the NGC base minors for those three. The declared ranges must cover both runtimes. `tests/unit/test_dependency_ranges.py` checks the manifests, CI pins, installed versions, and a Bitshuffle HDF5 read.

**Gotcha.** A bare `pytest` needs the full dependency stack because unit modules import TensorFlow at collection time. If that stack isn't available locally, run the TF-free subset you can — e.g. `pytest tests/unit/test_config.py -q` — and **say exactly what you ran** rather than claiming the whole suite passed.

Deep dive: `docs/TESTING.md` covers the full layout, the synthetic data factories, the coverage-and-deliberate-gaps notes (`logger` / `slack_handler` / `benchmark` stage-timing wiring), CI specifics, how to run the cluster smokes, and the adding-tests checklist.

---

## Contribution Workflow

> **All issues are actionable, and all PRs must be tied to an existing issue.** Read `AI_POLICY.md` before doing AI-assisted work — the project has strict AI-usage rules.

1. **Discussion first** — check for existing PRs/issues/discussions; otherwise open a [GitHub Discussion](https://github.com/zachtheyek/Aetherscan/discussions) or Slack thread. "Drive-by" issues with no prior discussion may be closed.
2. **Open an issue** via the template; Claude auto-triages and labels it.
3. **Feature branch** — `category/description` with prefix: `feature/` (new functionality), `hotfix/` (bug fixes), `misc/` (housekeeping), `claude/` (reserved for the Claude assistant).
4. **Implement** — focused commits, pass all pre-commit hooks, follow `pyproject.toml` style.
5. **PR** — rebase (not merge) onto `master`; **all commits need verified GPG signatures**; fill the PR template; link the issue via the Development sidebar or `Closes #N` / `Fixes #N` (enables label sync). PRs not tied to an issue may be closed.
6. **Review** — needs passing checks, ≥1 maintainer approval, all conversations resolved, branch up to date. Approvals are voided when new commits are pushed. Claude provides an initial review automatically.

**Invoking vs. mentioning the assistant.** The assistant workflow (`claude.yml`) triggers whenever the assistant handle — an `@` immediately followed by `claude` — appears in the title/body of a Discussion, issue, or PR (or a comment on one). Write it only when you actually want to summon the assistant (e.g. an auto-filed docs issue asking it to open a PR). To refer to the handle as plain text anywhere else — a PR description, issue body, commit message, review comment — write it as `"@ claude"` (a space after the `@`, double quotes on both sides) so the `contains(…, '@claude')` trigger can't match. Tagging it unintentionally spawns a spurious assistant run and follow-up PR (this is what happened around issue #83).

**Responding to the automated review.** Opening (or marking ready) a PR triggers `claude-code-review.yml`, which posts a first-pass review with inline comments (catalogued in `docs/GITHUB_AUTOMATION.md`). Treat it as input, not verdict: wait for the review to land, then work through each comment individually, weighing it against your own understanding of the codebase and the change you actually made — don't assume the reviewer is right. Where a comment exposes a genuine blind spot, fix it in a focused, self-contained commit pushed to the *same* PR; where you're convinced it's wrong, leave the code untouched and be ready to explain concretely why. Then post a single PR comment covering both halves — first the points you addressed (what you changed and the rationale), then the points you think the reviewer got wrong (with your reasoning) — and close that comment by deliberately tagging the assistant handle to kick off a second-pass review. This is precisely the "you actually want to summon it" case from the paragraph above, not a violation of the don't-tag-unintentionally rule. Then repeat the loop — wait, read, validate, address, rebut, comment, re-invoke — until the reviews either come back clean (no further notes / LGTM) or they start drifting out of scope (raising points unrelated to the PR's theme) or turn nonsensical. At that stopping point, post a comment explaining why you're stopping, and do **not** tag the assistant handle again.

Two terminal conventions: **cosmetic suggestions arriving with/after an LGTM** are applied verbatim, pushed, and closed out with a comment — no re-tag (the loop is already over). And once the loop is done with every check green, the **maintainer-side** completion is `gh pr merge <N> --admin --merge --delete-branch` (`--admin` bypasses the approval gate — `docs/RELEASE.md` frames it as the after-approval fallback), followed by `git checkout master && git pull`; `--delete-branch` already removed the merged local branch, and `git fetch --prune` clears the stale remote-tracking ref (leftover locals need `git branch -d`). Note `gh` here has **no `packages` scope** by default — either `gh auth refresh -s read:packages`, or use the anonymous token recipe in **Cluster & Release-Ops Gotchas** below.

**Pre-commit hooks** (`pre-commit install` to activate): `ruff` (lint, `--fix`), `ruff-format`, general `pre-commit-hooks` (large files >1 MB, case conflict, merge conflict, YAML/TOML syntax, EOF/trailing-whitespace, private-key detection, `no-commit-to-branch` on master), and `gitleaks` (secret detection). Ruff-format auto-reformats on commit — **re-run `git add` after** it modifies files, then commit again. Bypass only sparingly with `git commit --no-verify`.

`tests/unit/test_dependency_ranges.py` enforces that the pre-commit ruff `rev` matches the `dev` extra's ruff floor.

```bash
pre-commit run                # staged files
pre-commit run --all-files    # everything
pre-commit run ruff --all-files
```

---

## Security

- **Never commit secrets** (tokens, credentials, private data, internal URLs/IPs). Use `.env` (gitignored). `gitleaks` pre-commit hook + GitHub Dependabot back this up but aren't foolproof.
- **Secrets in use**: `SLACK_BOT_TOKEN` (Slack alerts/notifications); `HF_TOKEN` (HuggingFace Hub upload via `train --hf-upload` — inference downloads hit a public repo and need no token). Use separate dev/prod tokens; store via a secrets manager or restricted-permission encrypted env files.
- **If a token leaks** — rotate immediately. Slack: revoke in [Slack API](https://api.slack.com/apps) → OAuth & Permissions, reinstall with scopes `channels:read, chat:write, files:write, groups:read`, update `SLACK_BOT_TOKEN` everywhere, then verify with the check in `SECURITY.md`'s rotation steps (it asks Slack whether it accepts the token and posts one test line to the channel). HuggingFace: invalidate/delete the token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens), create a replacement (**write** scope only if you upload), update `HF_TOKEN` everywhere — full steps in `SECURITY.md`.
- **Incident response**: Contain (revoke creds) → Assess → Notify → Remediate (rotate secrets) → Document → Improve.
- **Reporting**: non-critical → [GitHub Discussion](https://github.com/zachtheyek/Aetherscan/discussions) with the "security" label; critical → contact [@zachtheyek](https://breakthroughlisten.slack.com/archives/D01SJG0L0TE) on Slack directly (do **not** open a public issue), expect a response in 48–72h.
- **Data security**: major outputs (weights, code, search results, training/inference data) are publicly disclosed via HuggingFace / GitHub / publications / [BL Open Data Archive](https://breakthroughinitiatives.org/opendatasearch); intermediate products (DB records, plots) stay on access-controlled HPC servers.
- **HuggingFace artifact scan**: HF runs ProtectAI's scanner over uploaded artifacts and flags `vae_encoder.keras` as **"unsafe."** This is a known **benign** false positive — it fires because loading the encoder deserializes the model's registered custom `Sampling` layer, not because of a pickle-exec or embedded-malware finding; `random_forest.joblib` carries only the generic sklearn/joblib **"Caution"** notice. Accepted and documented; do not re-report it as a vulnerability. Full rationale in `SECURITY.md` → "HuggingFace Hub artifact scan (ProtectAI)".
- **Dependency versions**: when bumping a dep, don't chase the latest — target the **newer** of {two minors below the latest stable, the latest stable ≥6 months old}, stable releases only (no alpha/beta/rc/nightly). A known advisory on that target overrides the lag → jump to the minimum patched version. Never cross a documented ceiling (`numpy<2.0`, `setuptools<81`, `ruff<0.16`) or the NGC TF 2.17 ABI, and keep `environment.yml` / `requirements-container.txt` / `aetherscan.def` / `Dockerfile` / `pyproject.toml` in lockstep for shared deps (`aetherscan.def` + `Dockerfile` both pin the NGC base digest). Two couplings sit outside those five manifests: `.pre-commit-config.yaml`'s ruff hook `rev` and `pyproject.toml`'s `dev` extra pin the **same** ruff version deliberately, so local `ruff check/format` agrees with the CI gate — bump both together and only in their own single-theme PR (ruff is **held** below 0.16 because 0.16 rewrites the default rule set, 59 → 413 rules, and removes 18 pycodestyle/pyflakes rules; the hold rationale and upgrade recipe are in the `.pre-commit-config.yaml` header comment, #419). And `.github/workflows/release.yml`'s verify-weights gate is a fourth `huggingface_hub` pin site, mirroring `requirements-container.txt`'s range. Full policy in `SECURITY.md` → Security Scanning → Version Selection Policy.
- **Image dependencies**: the NGC base supplies `tensorflow`, `tf_keras`, `h5py`, `psutil`, and `pandas` through its pinned digest. The image build gets `hdf5plugin` and `pytest` from `requirements-container.txt`.
- False positives: add `file:line` to `.gitleaksignore` or inline `# gitleaks:allow` (less preferred).

---

## Cluster & Release-Ops Gotchas

**Cluster identities.** `blpc3` is the **Blackwell** cluster (5× RTX PRO 6000, sm_120): the NGC container is mandatory (pip/conda TF wheels lack sm_120 kernels), its `/tmp` is mounted **noexec** (venvs there can't map C extensions — use `/datax/scratch/<user>` for anything executable), and its HOST python has a broken `huggingface_hub` (`httpcore` missing) — run HF tooling (e.g. `utils/hf_tag_release.py`) inside the container via `./utils/run_container.sh`. `bla0` is the **Ampere** cluster (6× A4000): the conda source path works there. Don't run pip-path checks on blpc3 — documented unsupported. Deep dive: `docs/GPU_RUNTIME_GUIDE.md`.

**Release operations.**
- **GHCR visibility check** (anchors the "set it public once" step in `docs/RELEASE.md`): a bare `curl` against the registry returns 401 even for PUBLIC packages. The correct anonymous check is `TOKEN=$(curl -s "https://ghcr.io/token?scope=repository:zachtheyek/aetherscan:pull" | jq -r .token)` then `curl -s -H "Authorization: Bearer $TOKEN" https://ghcr.io/v2/zachtheyek/aetherscan/tags/list`. The full recipe (including the manifests HEAD for the `Docker-Content-Digest`) is documented in `SECURITY.md` → "Registry access for verification" — it is exactly what `run_container.sh` uses for ceiling resolution + digest drift checks (#424).
- **PyPI publish gate**: the `pypi` GitHub environment has a required-reviewer gate — a release's `publish` job waits for approval (`gh api .../pending_deployments` + POST `state=approved` as the maintainer).
- **Weekly automations** are staggered across Monday-UTC hours (#413): dependency-check 01:00, flaky-test-tracker 02:00, update-docs 03:00 (`docs/GITHUB_AUTOMATION.md`); each carries a `concurrency: group: ${{ github.workflow }}` / `cancel-in-progress: false` block so delayed+manual runs of one workflow queue instead of racing. GitHub's scheduler commonly delays them 1–4 h (load-dependent, unbounded).

**Runtime gotchas.**
- **Bare-keras weight loads need `import aetherscan.models` first** — that import registers the custom `Sampling` layer; without it, Keras-2's deserializer degrades the unregistered custom to a bare string and `load_model` dies with a cryptic `'str' object is not callable`. The pipeline's own import path always does this; only hand-rolled snippets can miss it.
- **First launch against an existing catalog-scale DB after a schema bump** can stall minutes to tens of minutes in migration (index builds + WAL headroom). Expected and logged — don't kill it.
- **The #412 cache re-key is not backward-compatible.** Stamps are content-addressed at `{data_path}/cache/stamps/ed_<fingerprint12>/<sha12>.npy` (keyed on the ED config + the cadence's *ordered* h5 path list — the catalog name is no longer in the key), and the PFB response cache moved `{output_path}/cache/pfb/` to `{data_path}/cache/pfb/`. Pre-#412 trees are **orphaned in place** and should be deleted by hand, and a `--save-tag` started before #412 must **not** be resumed across the upgrade (resume/supersede key on `npy_path`). Migration note + re-keying recipe: `docs/INFERENCE_PIPELINE.md`.
- **Cache write ownership.** Stamp and PFB cache writes publish process-owned temporaries via `os.replace`. The writer removes its temporary on failure, and ResourceManager removes those still open in its process after stopping pools. Sweeps keep live writers' files and reclaim a dead or reused PID's files immediately when the writer matches the host, boot, PID namespace, and user. The owner tag includes the process start time. Unverifiable or untagged files fall back to a 24-hour age check, and an access error for a matching process is treated as live. Where `/proc` cannot be verified to use this process's PID numbering, writes are unowned and sweeps use age alone. See `docs/INFERENCE_PIPELINE.md`.

---

## Reference Files

Paths relative to the repo root:

- `CLAUDE.md` — condensed always-on agent rules (this skill is its deep-dive companion)
- `README.md` — overview, install matrix, usage examples, CLI help commands
- `CONTRIBUTING.md` — workflow, project structure, code style, pre-commit
- `SECURITY.md` — security policy, secrets management, token rotation
- `KNOWN_ISSUES.md` — known bugs and workarounds
- `AI_POLICY.md` — AI usage policy (read before AI-assisted contributions)
- `docs/README.md` — index of the technical documentation suite (one doc per surface)
- `docs/ARCHITECTURE.md` — system map: data model, module map, init order, artifact layout
- `docs/TRAINING_PIPELINE.md` — rounds, round data + producer, retries, every training plot
- `docs/TRAINING_DATA.md` — native background compilation, provenance, and session partitions
- `docs/INFERENCE_PIPELINE.md` — catalogs, streaming flow, manifest retries, inference figures
- `docs/INJECTION_RECOVERY.md` — recovery replay, trial records, and recovery curves
- `docs/PREPROCESSING.md` — energy detection math (PFB/spline, k² derivation), signal injection
- `docs/MODELS.md` — Beta-VAE architecture/loss math, RF features + threshold semantics
- `docs/DATABASE.md` — schema, writer thread, flush/supersede protocols, migrations
- `docs/RUNTIME_SERVICES.md` — logger/Slack, ResourceManager lifecycle, resource monitor
- `docs/BENCHMARKING.md` — always-on stage timing, benchmark/perband reports, the cascade location probe, micro-benchmarks
- `docs/TESTING.md` — suite layout, markers, isolation fixtures, CI, cluster smokes
- `docs/GITHUB_AUTOMATION.md` — every workflow, dedup guards, assistant-handle rules
- `docs/RELEASE.md` — the SemVer versioning policy (which segment to bump; a same-contract retrain is at least a MINOR), the four-object version-coupling contract (git/PyPI + GitHub Release + HF weights + GHCR image), CD gates, release runbook
- `docs/GPU_RUNTIME_GUIDE.md` — container setup/runtime runbook (GHCR pull canonical, `.def` build fallback)
- `docs/CONFIG_AND_CLI.md` — config system deep dive
