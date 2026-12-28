<h1 align="center">📡 Aetherscan 📡</h1>
<p align="center">
    <img src="docs/assets/aetherscan-banner.png" alt="Aetherscan">
</p>
<p align="center">
    Breakthrough Listen's first end-to-end production-grade deep learning pipeline for SETI @ scale
    <br />
    <br />
    <a href="https://github.com/zachtheyek/Aetherscan/actions/workflows/tests.yml"><img src="https://github.com/zachtheyek/Aetherscan/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
    <a href="https://pypi.org/project/aetherscan/"><img src="https://img.shields.io/pypi/v/aetherscan.svg" alt="PyPI"></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-BSD_3--Clause-blue.svg" alt="License"></a>
    <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%E2%80%933.12-blue.svg" alt="Python"></a>
    <a href="https://www.tensorflow.org/"><img src="https://img.shields.io/badge/TensorFlow-2.17-orange.svg" alt="TensorFlow"></a>
    <a href="https://developer.nvidia.com/cuda-toolkit"><img src="https://img.shields.io/badge/CUDA-12.4%E2%80%9312.8-green.svg" alt="CUDA"></a>
  </p>
</p>

---

## Overview

Aetherscan is a deep learning pipeline for detecting anomalies in radio spectrograms with technosignature-like characteristics. It combines a beta-VAE (for dimensionality reduction/feature extraction) with a Random Forest ensemble (for candidate detection), trained on ~30m unique cadence snippets using a composite loss that balances reconstruction, KL divergence, and true/false clustering. The pipeline is designed with performance in mind, by default running single-node distributed training & inference, using zero-copy parallelism during pre- and post-processing.

The model architecture is based on [Ma et al. 2023](https://arxiv.org/abs/2301.12670) ("_A deep-learning search for technosignatures from 820 unique stars_"), extending the research prototype into a production-ready system capable of near real-time inference.

---

## Installation

### System Requirements

Aetherscan supports two install paths off the same source tree — the **NGC container** (the canonical runtime on both clusters) and a **conda env** (an alternative on Ampere for those who can't or won't use containers) — plus the published **PyPI package** for off-cluster use (see [Install From PyPI (pip)](#install-from-pypi-pip) for its v1.0.0 caveats).

**NGC container (canonical, runs on both clusters)**

- Ubuntu 24.04
- ≥1x NVIDIA GPU:
  - Blackwell (sm_120, e.g. RTX PRO 6000) — driver ≥570 (native CUDA 12.8)
  - Ampere (sm_86, e.g. RTX A4000) — driver ≥550 (host CUDA 12.3) via CUDA forward compatibility
- VRAM: **≥8 GB per GPU** recommended — measured peaks ~6 GB/GPU (training) and ~2.5 GB/GPU (inference) on the v1.0.0 release runs; gradient accumulation keeps per-GPU VRAM low
- RAM: **≥288 GB** for full-scale training and default catalog-scale inference (measured peaks ~260 GB training / ~215 GB inference at the depth-4 default, plus headroom — a strict-256 GB host sits too close to the training peak and risks OOM under page-cache pressure). Means are much lower (~150 GB training / ~36 GB inference); inference RAM scales with `--prefetch-depth` × the largest in-flight cadence, and the depth-4 default's RFI-dense worst case (~5 in-flight × ~65 GB ≈ 325 GB) can exceed the 288 GB floor — hosts at or near that minimum should pass `--prefetch-depth 3`, and smaller-RAM hosts lower it further (run start logs a catalog-derived RAM-preflight warning with a suggested depth when the worst case exceeds ~90% of host RAM — a warning only, nothing is clamped)
- Disk: full-scale training round data ~147 GB per retained round (float16 default), up to ~7.4 TB (~147 GB × 50) with `--keep-round-data` at the 50-round default; inference stamp caches are retained by default (~1 GB/cadence average — re-scores under the same energy-detection config then skip preprocessing entirely; pass `--prune-stamps` on catalog-scale runs, which keeps ~1 MB/cadence metadata + a transient ~5–20 GB/cadence × `--prefetch-depth` during extraction)
- Apptainer 1.4+ or SingularityCE 4.1+ (Python 3.12 / TF 2.17 / CUDA 12.8 live inside the container)
- Prebuilt image published to GHCR (`ghcr.io/zachtheyek/aetherscan:vX.Y.Z`, `linux/amd64`); `utils/run_container.sh` pulls it automatically, or prints `aetherscan.def` build instructions if the pull fails — see [Run From Container](#run-from-container)
- See [`docs/GPU_RUNTIME_GUIDE.md`](docs/GPU_RUNTIME_GUIDE.md) for the full runbook

**Conda env (alternative, Ampere only)**

- Ubuntu 24.04
- ≥1x NVIDIA GPU:
  - Ampere with CUDA 12.3+ driver
- VRAM / RAM same as above
- Python 3.10 / TF 2.17 + tf_keras 2.17, legacy-Keras mode (managed by conda)

> [!NOTE]
> There are no plans to support non-Nvidia GPUs

> [!NOTE]
> The figures above are measured from the v1.0.0 release runs — training on 6× RTX A4000 (16 GB) + 503 GB RAM (tag `train_20260729_152426`) and inference on 5× RTX PRO 6000 (96 GB) + 503 GB RAM over a 350-cadence `/datag` catalog subset (tag `inf_20260731_182011`; the inference RAM peak is refreshed from the #406 depth-4 grid run on the same subset) — via the always-on resource instrumentation (`system_resources` DB rows). The v1.2.0 weights' own training run (tag `train_20260806_063117`, same 6× A4000 host at the 50-round default) re-measured a hair above the recorded training peak (~262 GB vs ~260 GB system RAM) and well inside the ≥288 GB floor, with per-GPU VRAM (~4.8 GB) below the documented ~6 GB — so the stated requirements carry forward unchanged. They characterize full-scale runs; small runs need substantially less.

### Install From PyPI (pip)

For **off-cluster** use, Aetherscan is published on PyPI. The container stays canonical on the clusters (and is **mandatory on Blackwell** — see the caveats):

```bash
pip install aetherscan

# Data roots (default to /datax/scratch/zachy/... on-cluster). Off-cluster, set them to writable
# paths — AETHERSCAN_DATA_PATH must hold your catalog + inputs; the model/output roots are made on demand:
export AETHERSCAN_DATA_PATH=...  AETHERSCAN_MODEL_PATH=...  AETHERSCAN_OUTPUT_PATH=...

# Bare inference (no --encoder-path/--rf-path/--config-path) resolves + downloads the release's
# matching HF weights (revision v<installed version>; a non-release install, e.g. a .devN
# pre-release, instead takes the newest release tag at or below its own version — #424):
python -m aetherscan.main inference --inference-files catalog.csv --save-tag inf
```

**If the version you resolve is v1.0.0** — whether by pinning `aetherscan==1.0.0` or because it is still the newest published release when you install — that release predates the packaged legacy-Keras fix ([#323](https://github.com/zachtheyek/Aetherscan/issues/323), fixed by [#340](https://github.com/zachtheyek/Aetherscan/pull/340) from v1.1.0): its manifest doesn't pull `tf_keras`, so you must add the two-step workaround yourself — `pip install "tf_keras~=2.17.0"` and `export TF_USE_LEGACY_KERAS=1` — or the released Keras-2 weights fail to load (see [KNOWN_ISSUES.md](KNOWN_ISSUES.md#19-v100-pipconda-install-cannot-load-the-encoder-legacy-keras)).

**Caveats:**

- **Blackwell (sm_120) needs the NGC container, not pip.** pip's `tensorflow[and-cuda]` ships CUDA-12.3 kernels with no sm_120 support, so a Blackwell GPU raises `CUDA_ERROR_INVALID_PTX`. Ampere works on the pip path.
- **No CPU mode.** Both `train` and `inference` hard-exit when no GPU is visible (`"… requires GPU"`).
- **The two end-of-run report PNGs do not render on a pip install.** The wheel ships only `src/aetherscan` (not `utils/`), so `benchmark_report.py` / `perband_report.py` aren't found — those two plots log a warning and skip; the inference viz suite, DB, and results are unaffected. Use the container or source tree if you need them.
- The live dashboard needs the extra: `pip install 'aetherscan[dashboard]'`.
- From **v1.1.0** the manifests declare `tf_keras` and the package sets `TF_USE_LEGACY_KERAS` itself at import time — no manual steps. Only a **v1.0.0** install (pinned, or resolved while it is the newest published release) needs the workaround above.

### Run From Container

> [!NOTE]
> This is the canonical install path, and the only option for Blackwell clusters

**1. Clone the repository**

```bash
git clone https://github.com/zachtheyek/Aetherscan.git
cd Aetherscan
```

**2. Get the `.sif` image**

`utils/run_container.sh` acquires the image on first use, in priority order: **(1)** use a local `aetherscan-ngc25.02.sif` if present; **(2)** else **pull the release-pinned image from GHCR** and cache it as that `.sif` — a release checkout pulls `ghcr.io/zachtheyek/aetherscan:v<version>` exactly (derived from `pyproject.toml`), while a `.devN` checkout resolves the **newest published release tag at or below its own version** via the anonymous GHCR tag API ([#424](https://github.com/zachtheyek/Aetherscan/issues/424); strictly below the `.dev` base, so a checkout never silently runs an image newer than its own code), falling back — when the registry/`curl` is unavailable or `AETHERSCAN_IMAGE` points off-GHCR — first to the cached sidecar's ceiling-compatible tag, then to `:latest` (fail-open, so a network failure never blocks a run that has a cached image); **(3)** else fail loudly with build instructions. So on a release checkout you normally build nothing — the first `run_container.sh` call pulls and caches the image (the runtime converts the OCI image to its own native `.sif`, so the same published image works under both Apptainer and SingularityCE).

> [!NOTE]
> **On a hardened HPC node, set `SINGULARITY_TMPDIR` / `SINGULARITY_CACHEDIR` (or the `APPTAINER_*` equivalents) to scratch _before_ the first pull** — whether that pull comes from `run_container.sh` or the manual commands below. The runtime unpacks the ~9 GB image through them exactly as a build does, so leaving them unset fills `TMPDIR`'s default `/tmp` (the staging area needs ~15 GB) and/or the blob cache under `$HOME` — either of which is likely to fail on a quota'd or hardened node. See [`docs/GPU_RUNTIME_GUIDE.md`](docs/GPU_RUNTIME_GUIDE.md#hardened-hpc-nodes).

To pre-pull explicitly (optional):

```bash
# Apptainer (Ampere) or SingularityCE (Blackwell) — either converts the OCI image to a native .sif;
# substitute your checkout's release version (the `version` in pyproject.toml) for vX.Y.Z
apptainer   pull aetherscan-ngc25.02.sif docker://ghcr.io/zachtheyek/aetherscan:vX.Y.Z
singularity pull aetherscan-ngc25.02.sif docker://ghcr.io/zachtheyek/aetherscan:vX.Y.Z
```

A **manual** pull (or build) writes no `<sif>.pulled-tag` sidecar, so the wrapper treats the result like a local build: it is never verified or deleted by default — the wrapper warns that it cannot vouch for the image and keeps it across version bumps (set `AETHERSCAN_FORCE_REPULL=1` to replace it with a fresh pull of the published image — the existing image is kept if that pull fails — or `rm` the `.sif` yourself when you bump versions). Let `run_container.sh` do the pulling if you want provenance tracked for you: the sidecar records the pinned ref (`repo:tag`, so both a version bump and an `AETHERSCAN_IMAGE` change trigger a re-pull) plus the image's manifest digest, which is re-checked against the registry on every run — if the remote digest has moved (a retag), the wrapper warns and re-pulls over it automatically (atomic publish; the cached image survives a failed pull) ([#424](https://github.com/zachtheyek/Aetherscan/issues/424)).

**Build locally instead** — necessary when the prebuilt image doesn't fit the host:

- **non-x86_64 host** (e.g. aarch64 Grace/GH200): the published image is `linux/amd64` only;
- **host driver below the base's CUDA 12.8 floor** (Blackwell <570 / Ampere <550): a pull succeeds but the container won't see the GPUs — upgrade the driver, or build;
- **you edited `requirements-container.txt` or rebuilt TF from source** locally: a pull fetches the *released* image, not your variant;
- **no published image fits your checkout** — a `master`/`.devN` clone resolves the newest published release **at or below its own version** ([#424](https://github.com/zachtheyek/Aetherscan/issues/424)), so it pulls a *released* image, never a master build: if `requirements-container.txt` has moved since that release, or no release qualifies at all (the pull has nothing to fetch, so the wrapper prints these build instructions and exits), build locally.

A local build placed over the default `.sif` path is safe: `run_container.sh` caches pulled images with a `<sif>.pulled-tag` sidecar and detects a locally-built `.sif` by mtime, so your build is kept and never overwritten by a pull — even across version bumps. The wrapper does warn that it cannot vouch for an image it didn't pull; only setting `AETHERSCAN_FORCE_REPULL=1` replaces it with a fresh pull of the published image (your build is kept if that pull fails) ([#424](https://github.com/zachtheyek/Aetherscan/issues/424)).

The same [`aetherscan.def`](aetherscan.def) recipe builds with either runtime. Build on the cluster you intend to run on so the resulting `.sif` is produced by that cluster's native runtime:

```bash
# SingularityCE (e.g. Blackwell cluster running 4.1.1)
singularity build aetherscan-ngc25.02.sif aetherscan.def

# Apptainer (e.g. Ampere cluster running v1.4.5)
apptainer build aetherscan-ngc25.02.sif aetherscan.def
```

Build takes ~9 minutes and produces a ~9 GB image. On hardened HPC nodes a build additionally needs the `--fakeroot` flag, and the `noexec /tmp` FATAL it can hit is fixed by the same `TMPDIR`/`CACHEDIR` scratch redirect the pull path needs (see the note above — the symptom is build-only, the remedy is shared); the full troubleshooting walkthrough lives in [`docs/GPU_RUNTIME_GUIDE.md`](docs/GPU_RUNTIME_GUIDE.md#hardened-hpc-nodes).

> [!NOTE]
> The GHCR image is a derivative of NVIDIA's NGC TensorFlow container, so it is governed by the [NVIDIA Deep Learning Container License](https://developer.download.nvidia.com/licenses/NVIDIA_Deep_Learning_Container_License.pdf) — not the repo's BSD-3-Clause, which covers only the (bind-mounted) Aetherscan source.

**3. Set up monitoring dashboards in tmux (optional)**

> [!Tip]
> Subsequent pipeline runs may proceed from the current step (3) onward

The repo ships a convenience script that instantiates a four-window tmux session for monitoring system resources (`htop` + a CPU/MEM ticker), GPU state (`watch nvidia-smi`), shared memory buffers (`watch ls /dev/shm`), and models/outputs dirs (`watch tree`):

```bash
./utils/start_tmux_session.sh
```

Idempotent — re-running attaches to the existing session instead of recreating it.

**4. Configure secrets and paths (optional)**

Aetherscan reads secrets and path overrides from a `.env` file at the repo root. [`utils/run_container.sh`](utils/run_container.sh) auto-loads `<repo>/.env` into its own environment before launching the container and forwards the relevant keys via `--env`, so no `source .env` or inline prefix is needed.

```ini
# .env example

# If none specified, defaults to /datax/scratch/zachy/{data|models|outputs}/aetherscan
# Note, CLI flags (--data-path, --model-path, --output-path) override these
AETHERSCAN_DATA_PATH=/path/to/data
AETHERSCAN_MODEL_PATH=/path/to/models
AETHERSCAN_OUTPUT_PATH=/path/to/outputs

# Optional: comma-separated extra host paths for run_container.sh to bind 1:1, for
# data outside the standard dirs (e.g. parent dir with raw .h5 files for inference)
AETHERSCAN_EXTRA_BINDS=/extra/host/paths

# If none specified, Slack integration is automatically disabled
SLACK_BOT_TOKEN=your-slack-bot-token
SLACK_CHANNEL=your-slack-channel

# Only needed for uploading model weights to the HuggingFace Hub (train --hf-upload);
# downloads (the inference default) hit a public repo and need no token
HF_TOKEN=your-huggingface-write-token

# Optional: redirect the HuggingFace download cache off $HOME — must be an existing absolute
# dir; run_container.sh binds + forwards it (equally settable in ~/.bashrc)
# HF_HOME=/path/to/hf_home
```

> [!TIP]
> See [`SECURITY.md`](SECURITY.md) for best practices on managing `.env` files.

If you'd rather set them directly in your shell (skipping `.env`), `export` works equivalently and takes precedence over `.env` for any keys it sets — useful for one-off overrides:

```bash
export SLACK_BOT_TOKEN="your-slack-bot-token"
export SLACK_CHANNEL="your-slack-channel"
...

./utils/run_container.sh python -m aetherscan.main train ...
```

The `AETHERSCAN_*` paths are bind-mounted 1:1 between host and container, so they must already exist on the host before the pipeline starts. The `utils/run_container.sh` wrapper forwards `SLACK_*`, `AETHERSCAN_*`, `HF_TOKEN`, and (when set) `HF_HOME` into the container explicitly — `HF_HOME` is additionally bound 1:1, so it must be an existing absolute directory; if you need additional env vars on the container side, extend the wrapper's `--env` list.

**5. Run pipeline**

```bash
./utils/run_container.sh python -m aetherscan.main {train|inference} \
  --save-tag train
```

The `utils/run_container.sh` wrapper auto-detects whether `apptainer` or `singularity` is on PATH (Apptainer wins when both are present), sets `--nv` for GPU passthrough, and binds the repo + `AETHERSCAN_{DATA,MODEL,OUTPUT}_PATH` 1:1 between host and container so absolute paths persisted in the DB stay valid across both. `PYTHONPATH` is set automatically inside the container — no inline prefix needed.

See the [Usage Examples](#usage-examples) section below for further ways to invoke the Aetherscan pipeline.

### Run From Source

> [!NOTE]
> This is an alternative install path for Ampere clusters

**1. Clone the repository**

```bash
git clone https://github.com/zachtheyek/Aetherscan.git
cd Aetherscan
```

**2. Create conda environment**

```bash
conda env create -f environment.yml
conda activate aetherscan
```

**3. Set up monitoring dashboards in tmux (optional)**

> [!Tip]
> Subsequent pipeline runs may proceed from the current step (3) onward

The repo ships a convenience script that instantiates a four-window tmux session for monitoring system resources (`htop` + a CPU/MEM ticker), GPU state (`watch nvidia-smi`), shared memory buffers (`watch ls /dev/shm`), and models/outputs dirs (`watch tree`):

```bash
./utils/start_tmux_session.sh
```

Idempotent — re-running attaches to the existing session instead of recreating it.

> [!Note]
> If you skip the tmux helper, it's recommended to run these two exports manually before launching the pipeline — the script's pipeline pane sets them for you, and without them you may hit TF library-loading issues or noisy startup logs:

```bash
export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
export TF_CPP_MIN_LOG_LEVEL=1
```

**4. Configure secrets and paths (optional)**

Same `.env` file format and precedence rules as [Run From Container](#run-from-container) step 4. Two differences on this path:

- `<repo>/.env` is loaded directly into `os.environ` at the top of `main.py` via [python-dotenv](https://pypi.org/project/python-dotenv/) — no wrapper script in the loop — so **every** key in `.env` is visible to the pipeline, not just the subset the container wrapper forwards via `--env`.
- No host→container bind mounts, so `AETHERSCAN_*` paths only need to exist when the pipeline actually accesses them, not at startup.

Multiprocess worker pools inherit the values via `os.environ` as usual.

**5. Run pipeline**

```bash
PYTHONPATH=src python -m aetherscan.main {train|inference} \
  --save-tag train
```

`PYTHONPATH=src` makes the `aetherscan` package importable from `src/` without a `pip install -e .` step. No inline `KEY=VALUE` prefix is needed for Slack credentials — the `.env` auto-load runs before any worker process is spawned, so `os.environ` inheritance to multiprocess pools is automatic.

Bare inference (no `--encoder-path`/`--rf-path`/`--config-path`) resolves HF weights on this path exactly as the container and pip runtimes do: it downloads the newest published release tag at or below the checkout's `pyproject.toml` version ([#424](https://github.com/zachtheyek/Aetherscan/issues/424)); `--hf-revision` or the three local artifact paths override.

See the [Usage Examples](#usage-examples) section below for further ways to invoke the Aetherscan pipeline.

---

## Usage Examples

> [!NOTE]
> `main.py` is the designated pipeline entry point.
> Non-development workflows should avoid directly calling other scripts/modules.
> The standalone tools under `utils/` shown below (background compilation, injection
> recovery, diagnostics) are the exception.

> [!NOTE]
> Each scenario below is shown twice — first with the container wrapper (canonical), then with the conda-env source invocation (alternative). CLI flags are identical between the two; only the launcher differs.

### Training

> [!TIP]
> The examples below cover a small number of scenarios. For the full set of available flags, see how to print training help in the [CLI Reference](#cli-reference).

**Default training run**

```bash
# Container (canonical)
./utils/run_container.sh python -m aetherscan.main train

# Source (Ampere conda env)
PYTHONPATH=src python -m aetherscan.main train
```

**Training with custom parameters**

```bash
# Container
./utils/run_container.sh python -m aetherscan.main train \
    --train-files real_filtered_LARGE_HIP110750.npy real_filtered_LARGE_HIP13402.npy real_filtered_LARGE_HIP8497.npy \
    --num-training-rounds 10 \
    --epochs-per-round 100 \
    --curriculum-schedule exponential \
    --save-tag test

# Source
PYTHONPATH=src python -m aetherscan.main train \
    --train-files real_filtered_LARGE_HIP110750.npy real_filtered_LARGE_HIP13402.npy real_filtered_LARGE_HIP8497.npy \
    --num-training-rounds 10 \
    --epochs-per-round 100 \
    --curriculum-schedule exponential \
    --save-tag test
```

**Resume from checkpoint**

```bash
# Container
./utils/run_container.sh python -m aetherscan.main train \
    --load-dir checkpoints \
    --load-tag round_10 \
    --save-tag test

# Source
PYTHONPATH=src python -m aetherscan.main train \
    --load-dir checkpoints \
    --load-tag round_10 \
    --save-tag test
```

> [!WARNING]
> Per-round checkpoints live under `checkpoints/` — `--load-tag round_XX` without `--load-dir checkpoints` is rejected at validation (it used to silently resume from the newest stale model in the models root instead).

**Training with an explicit per-GPU memory cap (e.g. on an older Ampere GPU with lower VRAM)**

```bash
# Container
./utils/run_container.sh python -m aetherscan.main train \
    --gpu-memory-limit-mb 14000 \
    --save-tag test

# Source
PYTHONPATH=src python -m aetherscan.main train \
    --gpu-memory-limit-mb 14000 \
    --save-tag test
```

**Watching the live dashboard from your local browser (SSH port forwarding)**

Each `train`/`inference` run auto-launches a Streamlit dashboard on the cluster node (enabled by
default), bound to that node's `127.0.0.1:8501` (`config.monitor.dashboard_port` defaults to
`8501`).
It reads the run's live SQLite DB, so it updates as the pipeline progresses. Because it binds to the
node's loopback interface, view it locally by opening an SSH tunnel that forwards the port, then
browsing to the forwarded address:

```bash
# From your local machine — forward the dashboard port from the cluster node running the pipeline:
ssh -L 8501:localhost:8501 <cluster-host>
# ...then open http://localhost:8501 in your local browser. Keep the tunnel open while you watch.
```

If you launched the run on a non-default port, forward that port instead. The pipeline also logs the
exact `ssh -L …` command for a loopback bind. Use `--dashboard-address` to choose a different
bind address. A non-loopback address exposes an unauthenticated dashboard and is the operator's
responsibility.

For a saved run, `aetherscan-dashboard --db-path /path/to/aetherscan.db --tag <run-tag>` also binds
to `127.0.0.1` by default. To override the manual bind address, pass `--server.address <address>`
before any `--` separator.

#### Training with generator v2

`--generator v2` injects physical narrowband signals into native-resolution backgrounds from
real cadences before downsampling and normalization. `legacy` remains the default and writes
byte-identical training arrays for the same seeded inputs with the default `legacy_split`
normalization.

Compile backgrounds from an inference-format catalog, then pass the compiled directory and an
explicit shared normalization to training:

```bash
# Container (the catalog's HDF5 files live under /datag, which is not bound by default)
AETHERSCAN_EXTRA_BINDS=/datag ./utils/run_container.sh python utils/compile_backgrounds.py \
    --catalog complete_cadences_catalog.csv --out-dir /path/to/backgrounds \
    --cadences-per-band 2 --channels-per-cadence 2 --random-per-channel 5 --hits-per-channel 5
./utils/run_container.sh python -m aetherscan.main train \
    --generator v2 --background-dir /path/to/backgrounds --normalization observation_robust_log

# Source
PYTHONPATH=src python utils/compile_backgrounds.py \
    --catalog complete_cadences_catalog.csv --out-dir /path/to/backgrounds \
    --cadences-per-band 2 --channels-per-cadence 2 --random-per-channel 5 --hits-per-channel 5
PYTHONPATH=src python -m aetherscan.main train \
    --generator v2 --background-dir /path/to/backgrounds --normalization observation_robust_log
```

Keep `/path/to/backgrounds` outside the checkout (compiled shards are large and only `outputs/`
is gitignored). For the container it must be under a path the wrapper binds: the data, model
or output path, or one named in `AETHERSCAN_EXTRA_BINDS` (pass that prefix on the training
command too). The compiled set needs usable plates in all three session partitions. Use
`--injection-spec` with a JSON file to override the v2 injection defaults. See
[Compiling training backgrounds](docs/TRAINING_DATA.md) and
[Generator v2](docs/TRAINING_PIPELINE.md#generator-v2).

### Inference

> [!TIP]
> The examples below cover a small number of scenarios. For the full set of available flags, see how to print inference help in the [CLI Reference](#cli-reference).

**Default inference run**

```bash
# Container (canonical)
./utils/run_container.sh python -m aetherscan.main inference

# Source (Ampere conda env)
PYTHONPATH=src python -m aetherscan.main inference
```

**Inference on a pre-processed `.npy` file**

```bash
# Container
./utils/run_container.sh python -m aetherscan.main inference \
    --test-files real_filtered_LARGE_test_HIP15638.npy \
    --encoder-path /datax/scratch/zachy/models/aetherscan/vae_encoder_train_20260101_120000.keras \
    --rf-path /datax/scratch/zachy/models/aetherscan/random_forest_train_20260101_120000.joblib \
    --config-path /datax/scratch/zachy/models/aetherscan/config_train_20260101_120000.json \
    --classification-threshold 0.99

# Source
PYTHONPATH=src python -m aetherscan.main inference \
    --test-files real_filtered_LARGE_test_HIP15638.npy \
    --encoder-path /datax/scratch/zachy/models/aetherscan/vae_encoder_train_20260101_120000.keras \
    --rf-path /datax/scratch/zachy/models/aetherscan/random_forest_train_20260101_120000.joblib \
    --config-path /datax/scratch/zachy/models/aetherscan/config_train_20260101_120000.json \
    --classification-threshold 0.99
```

**Inference from raw `.h5` files (invokes energy detection preprocessing)**

```bash
# Container — if the raw .h5 paths in the CSV live outside the standard bind
# mounts (e.g. under /datag), then we bind them via AETHERSCAN_EXTRA_BINDS
AETHERSCAN_EXTRA_BINDS=/datag ./utils/run_container.sh python -m aetherscan.main inference \
    --inference-files complete_cadences_catalog.csv \
    --encoder-path /path/to/vae_encoder.keras \
    --rf-path /path/to/random_forest.joblib \
    --config-path /path/to/config.json \
    --save-tag inf

# Source
PYTHONPATH=src python -m aetherscan.main inference \
    --inference-files complete_cadences_catalog.csv \
    --encoder-path /path/to/vae_encoder.keras \
    --rf-path /path/to/random_forest.joblib \
    --config-path /path/to/config.json \
    --save-tag inf
```

**Inference with async-allocator fallbacks (e.g. on a 5-GPU Blackwell topology)**

```bash
# Container
./utils/run_container.sh python -m aetherscan.main inference \
    --no-async-allocator \
    --save-tag inf

# Source
PYTHONPATH=src python -m aetherscan.main inference \
    --no-async-allocator \
    --save-tag inf
```

#### Inference diagnostics

- [`utils/probe_candidate_location.py`](utils/probe_candidate_location.py) is the command line
  for `aetherscan.location_probe`. It traces a cadence frequency through energy detection, stamp
  preprocessing, and scoring. [Location probe documentation](docs/BENCHMARKING.md#the-cascade-location-probe-utilsprobe_candidate_locationpy).
- [`utils/injection_recovery.py`](utils/injection_recovery.py) measures recovery of injected
  signals on held-out cadences through the inference cascade.
  [Injection recovery documentation](docs/INJECTION_RECOVERY.md).

---

## CLI Reference

Aetherscan uses a hierarchical configuration system with dataclass-based configs, whose state can be modified both at command time and runtime. At command time, the user can specify values via:

1. **Defaults** - Defined in `src/aetherscan/config.py`
2. **Environment variables** - For paths and secrets
3. **CLI flags** - Override defaults & environment variables on startup

At runtime, the singleton `Config` instance can be accessed via `get_config()` and modified programmatically.

Read [docs/CONFIG_AND_CLI.md](/docs/CONFIG_AND_CLI.md) to learn more.

Every flag and its description is printed by the CLI itself (the defaults are in
`src/aetherscan/config.py`). Run from the repository root:

```bash
# Through the container (the canonical path); from source, use `PYTHONPATH=src python` instead
./utils/run_container.sh python -m aetherscan.main --help
./utils/run_container.sh python -m aetherscan.main train --help
./utils/run_container.sh python -m aetherscan.main inference --help

# The same flags and descriptions without TensorFlow or a GPU, with short program names
# and 80-column wrapping (targets: top, train, inference, all)
PYTHONPATH=src python utils/print_cli_help.py all
```

---

## Known Issues

For a list of known issues, limitations, and workarounds, see [`KNOWN_ISSUES.md`](/KNOWN_ISSUES.md).

---

## Contributing To Aetherscan

Contributions are welcome! Quick start:

```bash
git clone https://github.com/zachtheyek/Aetherscan.git
cd Aetherscan

# The first `utils/run_container.sh` run pulls the prebuilt image from GHCR and caches it as
# aetherscan-ngc25.02.sif. A fresh `master` clone resolves the newest published release at or
# below its own version automatically (#424), so you normally build nothing — build once here
# only if you'll run offline, requirements-container.txt has moved past that release, or the
# published image can't serve your host.
# singularity build aetherscan-ngc25.02.sif aetherscan.def   # (or apptainer) only if the pull can't serve you

./utils/start_tmux_session.sh

pre-commit install
```

- PRs: Must be linked to an existing issue and pass all hooks
- Commits: Must carry a verified GPG signature — see [Commit Signing (GPG)](CONTRIBUTING.md#commit-signing-gpg)
- Branches: Use `feature/`, `hotfix/`, or `misc/` prefixes
- Code style: PEP-8 with minor relaxations, enforced via [ruff](https://docs.astral.sh/ruff/) (see [pyproject.toml](pyproject.toml))

See [`CONTRIBUTING.md`](/CONTRIBUTING.md) for full guidelines on workflow, project structure, and testing.

---

## Citations

If you use Aetherscan in your research, please cite it using GitHub's citations feature.

<p align="center">
    <img src="docs/assets/github-citation-button.png" alt="Citations">
</p>

See [`CITATION.cff`](CITATION.cff) for details

---

## Security

Aetherscan is committed to responsible disclosure. Quick reference:

- **Report vulnerabilities:** Open a [GitHub Discussion](https://github.com/zachtheyek/Aetherscan/discussions) with the "security" label (non-critical) or contact [@zachtheyek](https://breakthroughlisten.slack.com/archives/D01SJG0L0TE) on Slack (critical; expect a response within 48-72h)
- **Incident response:** Contain compromised credentials immediately, then assess scope, notify affected parties, remediate, and document
- **Secrets:** Never commit tokens; use `.env` files (gitignored). Rotate immediately if compromised
- **Automated scanning:** [gitleaks](https://github.com/gitleaks/gitleaks) pre-commit hook blocks accidental secret commits; GitHub Dependabot monitors for vulnerable dependencies

See [`SECURITY.md`](SECURITY.md) for more details.

---

## License

Aetherscan is distributed under the BSD-3-Clause license, a permissive license that allows commercial use, modification, and distribution with minimal restrictions. See [LICENSE](LICENSE) for details. All contributions to the project are assumed to be licensed under the same terms.
