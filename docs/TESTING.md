# Testing

This document covers the pytest suite: layout, markers, the singleton-isolation machinery in
`conftest.py`, the synthetic data factories, what CI runs, how to run the cluster-marked
integration smokes, and the checklist for adding tests. The quick-start version lives in
[`CONTRIBUTING.md`](../CONTRIBUTING.md#testing); this is the deeper reference.

## TL;DR

```bash
# Default selection — matches what CI runs (no GPUs, no cluster data needed).
# CI additionally appends `and not integration` as a leak-guard; see the `## CI`
# section below. The two expressions select the same set today.
pytest -m "not gpu and not cluster" -q

# One file / one test while iterating:
pytest tests/unit/test_preprocessing.py -q
pytest tests/unit/test_db.py -k supersede -q

# Cluster integration smokes on blpc3 in the release container:
AETHERSCAN_EXTRA_BINDS=/datag ./utils/run_container.sh python -m pytest \
    tests/integration -m "gpu or cluster" -q
```

Configuration lives in [`pyproject.toml`](../pyproject.toml) under
`[tool.pytest.ini_options]`: `pythonpath = ["src"]` (no `PYTHONPATH` prefix needed),
`testpaths = ["tests"]`, and `--strict-markers` (a typo'd marker is a collection error, not a
silently-ignored one).

## Layout

```
tests/
├── conftest.py                  # isolation fixture + data factories (below)
├── fixtures/
│   └── ed_real_slice.npz        # recorded real coarse-channel slice — the energy-detection
│                                #   equivalence gate runs against real data, not just synthetic
├── unit/                        # fast, hardware-independent; the CI surface
│   ├── test_config.py               # singleton semantics, to_dict round-trip
│   ├── test_cli_validation.py       # tag pattern, divisibility, saved config, active inference inputs, proposal selection and model geometry
│   │                                # receiver flags, saved boolean values, proposal checks
│   ├── test_print_cli_help.py       # Standalone help output and target validation
│   ├── test_headless_backend.py     # fresh interpreter: Agg default, explicit MPLBACKEND preserved
│   ├── test_tag_guards.py           # save-tag dedup matrix: local/HF collisions, --force-tag
│   ├── test_data_generation.py      # log_norm, create_* shapes/labels, intersection checks,
│   │                                #   chunk segments / batched task partitioning
│   ├── test_backgrounds.py          # compiler sampling, shard metadata, session splits, PFB cache, resume
│   ├── test_data_generation_v2.py   # native-shard replay, session isolation, worker-independent bytes and training dispatch
│   ├── test_signal_model.py         # native line rendering, power conservation, S/N and seeded draws
│   ├── test_track_vetting.py        # track families, the eight background estimates, gates and tiers on constructed cadences
│   ├── test_round_data.py           # paths/manifest protocol, reuse/delete semantics, producer
│   ├── test_seeding.py              # root-seed stream derivation (reproducible runs)
│   ├── test_run_state.py            # manifest round-trip, stage machine transitions, proposal kept out of default fingerprints
│   │                                # receiver skipping enters both hashes only when enabled
│   ├── test_train_utils.py          # load-tag resolution, curriculum schedules, archiving
│   ├── test_train_datasets.py       # batched generators: coverage, stratification, alignment,
│   │                                #   zero-copy tensor wrapping (alignment gate + fallback)
│   ├── test_train_accumulation.py   # graph-side accumulated train step vs eager reference,
│   │                                #   accumulator reset, NaN-guard apply skip, val loop
│   ├── test_train_distribution.py   # 2-logical-CPU MirroredStrategy subprocess: per-replica
│   │                                #   element split == global batch order (RF alignment)
│   ├── test_latent_traversal.py     # traversal grid math with a stub decoder
│   ├── test_latent_gif.py           # parallel GIF frame renderer: byte-identity across worker
│   │                                #   counts, batched-transform split preservation
│   ├── test_models.py               # feature layout, RF train/predict, encoder/decoder symmetry
│   ├── test_latent_variants.py      # variant feature builders, active-unit detection, recall@FPR/
│   │                                #   ECE/min-margin selection, probability calibrator, variant/active-dims stamp joblib round-trip (TF-free)
│   ├── test_rf_metrics.py           # pure RF eval-metric helper: AUC/AP/Brier/confusion/quantile hand-computed cases, degenerate single-class split
│   ├── test_shap_parallel.py        # positive-class shape normalization + MP-vs-single-process byte-identity (all three passes)
│   ├── test_preprocessing.py        # k² equivalence gates, dedup, grouping, DC spike, spline, tile planning, tag paths and directory guards
│   │                                # receiver sidecars, unknown bands, duplicate conflicts
│   ├── test_preprocessing_geometry.py # HDF5 grid and time rows, cache fingerprints, skip provenance
│   ├── test_normalization.py        # transform and inverse parity, scratch bounds, training/inference parity
│   ├── test_pfb.py                  # response shape/symmetry/flatness, C++ sinc cross-check
│   ├── test_inference.py            # padding fix, provenance mapping, confidence summaries, split-cadence completion and snapshot rollback
│   ├── test_inference_decision.py   # both rules, float32 cutoff and stamp-keyed MC/reference-cloud stability
│   ├── test_inference_viz.py        # every figure smoke-tested against tiny synthetic inputs; tile runs' figure selection
│   ├── test_main.py                 # streaming-loop resume/containment with stubbed stages; tile scoring, sidecar refusals and observation changes
│   │                                # pooled tile timings, cache keywords, shutdown, worker loss
│   │                                # gap-free reads, planned geometry, inferred rejection runs
│   │                                # applied receiver band on retries, including ragged CSVs
│   ├── test_hf_hub.py               # revision resolution, artifact download, upload staging, card
│   ├── test_db.py                   # writer thread, flush/supersede sentinels, migrations, queries
│   ├── test_manager.py              # pool/SHM tracking and cleanup idempotence
│   ├── test_owned_tmp.py            # owner identity, namespace checks, write cleanup, abandoned-file sweeps
│   ├── test_plot_worker_pool.py     # ordered drain, cancellation, worker escalation and cleanup races
│   ├── test_signal_shutdown.py      # POSIX signal exit status, lock handoffs, bounded cleanup and escalation
│   ├── test_kill_pipeline.py        # utils/kill_pipeline.sh against small real process trees:
│   │                                #   selection, orphans, escalation (scoped; see Isolation)
│   ├── test_report_refused_actions.py # weekly workflow wiring and reporter tests (script cases use jq and fake gh)
│   ├── test_monitor.py              # Process cache, resident counters and RSS fallback, RAM-only path, outer guard
│   ├── test_benchmark.py            # stage_timer nesting/failures, report tree math + suggestions
│   │                                # accumulated and worker-time rows in the report's rules
│   │                                # and timeline; CLI wall-clock; metadata that is not an object
│   │                                # tags with accumulated rows only
│   ├── test_bench_common.py         # benchmarks/_common.py default_bench_data_dir: env-var + fallback parity with config.data_path
│   ├── test_bench_track_vetting.py  # the vetting benchmark's class map and table arithmetic
│   ├── test_display_tag.py          # display_tag derivation: {command}_{machine}_{datetime} from the DB tag, pure/TF-free
│   ├── test_perband_report.py       # per-band plot: umbrella-vs-child span isolation, catalog
│   │                                #   join + count-guard skip, per-band stats, non-empty PNG
│   ├── test_injection_recovery.py   # overlays, recovery replay, S/N, cutoff, resume and intervals
│   │                                # recovery on the tile grid, the same injections in both,
│   │                                # number spelling, manifests, refused settings
│   ├── test_location_probe.py       # reader parity, dtype validation, lazy imports, CLI diagnostics, model geometry rules
│   ├── test_tile_grid.py            # tile coverage, block sizing, coalesced reads, and bitwise probe parity
│   │                                # receiver tile selection and block boundaries at grid gaps
│   ├── test_receiver_bands.py       # stdlib import, labels, and index interval parity
│   ├── test_tile_reader.py          # pooled tile parity, read-ahead, and shared-buffer cleanup
│   │                                # lost workers (a fake pool; a real worker killed in a
│   │                                # task), failed startup, worker and wait timings
│   │                                # worker startup count, same-PID replacement, and reordering
│   │                                # real-pool read-ahead and reuse of a released slot
│   ├── test_probe_candidate_location.py # cascade location probe: frequency->bin under both foff
│   │                                #   signs, stamp clamping, ED window predicate, CSV row contract
│   ├── test_candidate_events.py     # Native-channel grouping, anchors, ranking, identity
│   │                                # tile-grid sidecars: events of tiles, kept apart from
│   │                                # detected stamps
│   ├── test_candidate_event_report.py # Read-only CLI and deterministic event artifacts
│   ├── test_candidate_figures.py    # TF-free candidate and event figures, pool/serial parity, containment
│   ├── test_candidate_triage.py     # report-time frequency exclusion + OOD scoring / review ordering
│   ├── test_candidate_rfi_report.py # standalone RFI-triage report: coincidence, allocation flags, exclusion parity
│   ├── test_dashboard.py            # dashboard pure data layer (DB-driven plot data)
│   │                                # accumulated stage rows left out
│   ├── test_dashboard_cli.py        # aetherscan-dashboard console entry: exec-argv builder + streamlit-missing guard
│   ├── test_dashboard_launcher.py   # dashboard launcher argv builder + guard paths
│   ├── test_logger.py               # StreamToLogger redirect probes + log_path_for_tag / tagged FileHandler
│   ├── test_isolation.py            # per-test log-level isolation: the wrapper's restore, the configured level,
│   │                                #   and the guard over the package's setLevel calls
│   ├── test_legacy_keras_env.py     # TF_USE_LEGACY_KERAS default: import sets it, explicit value kept, tf.keras == tf_keras
│   ├── test_dependency_ranges.py    # runtime pin and CI ranges, Ruff coupling, Bitshuffle HDF5 round-trip
│   ├── test_security_md.py          # the Slack token check in SECURITY.md: one command, a program that parses as written
│   └── test_release_metadata.py     # CITATION.cff version tracks pyproject.toml (release-PR coupling)
└── integration/                 # marked integration+gpu+cluster: needs real GPUs + cluster data
    ├── conftest.py                  # repo-root launcher + cluster path resolution
    ├── test_train_smoke.py          # known-good training smoke config, end to end
    ├── test_injection_recovery_smoke.py # synthetic HDF5 overlay vs. ordinary GPU inference
    ├── test_inference_smoke.py      # subset CSV inference against cluster-resident .h5 data
    ├── test_model_behavior.py       # SNR→confidence monotonicity gate vs the persisted VAE+RF
    └── test_seeding_determinism.py  # byte-identical encoder weights after one step, repeatable multi-GPU sampling
```

## Coverage and deliberate gaps

A couple of modules are unit-tested lightly or not at all, by design rather than oversight:

- **`monitor`** now has a dedicated unit-test module (`tests/unit/test_monitor.py`) covering
  `get_process_tree_stats()` process-object reuse, warm-up, eviction, access-denied retention,
  resident-counter parsing and aggregation, RSS fallback, the no-cache RAM-only path, and the
  outer guard.
  The 1 Hz background sampling thread and the matplotlib rendering of the resource plot remain
  exercised only by the integration smokes (real runs) and verified by manual inspection of
  the resource-utilization plot uploaded to Slack. (The pure helper `select_annotation_spans`
  is also covered — in `test_benchmark.py`.)
- **`logger`** is unit-tested in `test_logger.py` for the `StreamToLogger` stdout/stderr-redirect
  probes (`isatty`/`writable`/`readable`/`fileno`), the pure `log_path_for_tag` tag→path
  derivation, and that a `Logger` builds its `FileHandler` from the tagged path; the QueueListener,
  SlackHandler, and stderr-to-logger redirect are exercised by the integration smokes rather
  than unit tests. In particular `src/aetherscan/logger/slack_handler.py` — a `logging.Handler`
  that batches records, posts them as threaded replies to a per-run summary message, color-codes
  by level, retries with exponential backoff, throttles via a consecutive-failure cooldown, and
  uploads images — has no unit tests at all; its batching / level-to-color coding / backoff /
  throttling are only ever driven by real runs. It also carries two known `# BUG:` markers at the
  top of the module (batch messages colored by the wrong priority level, and over-long batched
  messages truncated to a trailing `...`), both observability-only cosmetics that do not affect
  pipeline results.

The inference pipeline follows the suite's usual shape: its logic is unit-tested at the
function level (`test_inference.py`, `test_main.py`, `test_inference_viz.py`), with full
end-to-end behavior covered by `test_inference_smoke.py` — there is no unit-level end-to-end
inference test by nature.

A few narrower gaps in the training-data pipeline were identified during that PR's
verification pass and left as low-risk follow-ups (each is safe by construction or covered
indirectly today; a direct test would only harden against future refactors):

- **`_distributed_encode`'s step-count drift guard** (`train.py`) has no direct unit test. It
  fires loudly (`RuntimeError`) when the caller's `train_steps × accumulation_steps` disagrees
  with what `prepare_distributed_train_dataset` will yield; the alignment it protects *is*
  pinned by `test_train_datasets.py`, but the guard itself is only reached via the full encode
  path. A CPU-strategy test that drives a deliberately mismatched geometry would pin it.
- **Per-task RNG determinism** in `data_generation._run_memmap_task` — that the same
  `(task, seed)` produces byte-identical output regardless of worker scheduling or prior global
  RNG state — is asserted by `test_round_data.py`'s same-seed-twice test
  (`test_same_seed_regenerates_byte_identical_data`, which perturbs the global RNGs between
  runs), but only through the sequential in-process path; worker-scheduling independence under
  a real pool is still only exercised implicitly.
- **Round-data manifest corruption cases**: `test_round_data.py` covers missing/mismatched
  manifests, shape mismatch, and whole-array value corruption, but truncation and array-swap
  are only caught *implicitly* (via the broad `except` and the sampled checksum). The checksum
  is a probabilistic smoke test by design (see `round_data._array_checksum`), so these aren't
  integrity guarantees; a truncation test would at least pin the current behavior.
- **Stage-timing *wiring* in the real train/inference paths** (issue #167 item 4): the
  `stage_timer`/`record_stage` machinery and the report consumers are unit-tested against
  synthetic `pipeline_stages` rows, but nothing at unit level asserts that the real pipeline
  code paths emit the expected span names at the expected places (e.g. `train.round_NN`,
  `train.round_NN.data_generation`, `inference.infer_cadence_NNN`). Driving the real
  `train_round`/`_infer_cadence` in a unit test would need heavy TF-stack mocking for modest
  signal, so this stays a cluster-smoke-only concern — mitigated by the shared
  `round_stage_name()` helper (pins producer/trainer name agreement) and by
  `test_round_data.py`'s timing test, which drives the real drainer-to-`record_stage` path
  with a real span name.

**Model-behavior gates** (issue #139): validation gates on model *quality*, as opposed to
function-level correctness, need a trained model and therefore live outside the CI selection.
Gate 1 — the opt-in `training.min_val_auc` floor on the RF's validation ROC-AUC (a loud
WARNING at train time when unmet; see [`CONFIG_AND_CLI.md`](CONFIG_AND_CLI.md)) — has its
guard logic unit-tested in `test_train_utils.py`, but whether a given run *clears* it is only
ever observed on real training runs. Gate 2 — the SNR→confidence monotonicity check in
`tests/integration/test_model_behavior.py` — generates cadences at controlled SNRs with the
training pipeline's own injection code and scores them in-process against the persisted
VAE+RF, so it is `gpu`+`cluster`-only by nature (it can never run in CI).

Two further gaps are accepted as-is (neither affects pipeline correctness):

- **`slack_handler.py`** carries no unit tests — it is observability-only (a `logging.Handler`
  that posts records to Slack), so its absence never affects pipeline results. Its network-free
  helpers — the consecutive-failure cooldown, exponential backoff, and level-to-color coding —
  would be cheap to unit-test in isolation if the module is ever hardened.
- **End-to-end training-loop resume after SIGTERM/SIGINT** remains a cluster coverage gap.
  `test_signal_shutdown.py` exercises real signals and cleanup in subprocesses, and
  `test_run_state.py` covers manifest resume. A full training run that is interrupted and
  restarted from its persisted checkpoint and manifest still has no automated test. The
  standing TODO at the top of [`tests/conftest.py`](../tests/conftest.py) still covers this
  area.

## Markers

| Marker | Meaning | In default selection? |
| --- | --- | --- |
| `slow` | Slower CPU tests (e.g. builds real TF graphs) | **Yes** — CI runs them |
| `gpu` | Needs one or more physical GPUs | No |
| `cluster` | Needs cluster-resident data/models (blpc3/bla0 paths) | No |
| `integration` | End-to-end pipeline runs; **skips the isolation fixture** | No — also `gpu`+`cluster`; CI excludes by marker too as a leak-guard |

`--strict-markers` rejects anything not declared in `pyproject.toml` — add new markers there
first.

## Isolation: singletons, env, and teardown

Every singleton class (`Config`, `Database`, `Logger`, `ResourceManager`, `ResourceMonitor`)
carries a `_reset()` classmethod designed for tests. The autouse fixture
`aetherscan_isolated_env` in [`tests/conftest.py`](../tests/conftest.py) wraps every
non-integration test:

**Setup** — point `AETHERSCAN_{DATA,MODEL,OUTPUT}_PATH` at a fresh `tmp_path` tree (with
`training/`/`testing/`/`inference/` subdirs), delete `SLACK_BOT_TOKEN`/`SLACK_CHANNEL` (tests
must never talk to Slack), snapshot the current SIGINT/SIGTERM handlers and
stdout/stderr, reset all singletons, and `init_config()`.

**Teardown** — `_teardown_singletons()` mirrors `ResourceManager.cleanup_all()`'s ordering
(processes → pools → shared memory → monitor → DB → logger) without its logging side effects,
**unregisters the manager's `atexit` callback** (otherwise every test's manager instance
would pile up a stale cleanup hook for interpreter exit), resets all singletons again, and
restores the signal handlers and streams.

**Log levels** — `pyproject.toml` sets pytest's `log_level` to `INFO`: for each test pytest
lowers the root logger to INFO (it keeps a level that is already lower, as
`--log-cli-level=DEBUG` gives) and restores the root's level afterwards. A wrapper around each
test in `tests/conftest.py` (`pytest_runtest_protocol`) does the same for the named loggers: it
records their levels before the test's fixtures are set up and puts them back after the last
teardown, also when a fixture fails. The two loggers the pipeline's logger configures when it
starts (`tensorflow`, `py.warnings`) are created by the wrapper so that they are covered from
the first test on; any other logger that first appears during a test keeps the level it was
given. One consequence: a level that a module- or session-scoped fixture sets on a logger that
already exists is undone after the first test that uses the fixture, so a fixture that sets a
logger's level must be function-scoped. Before this, the level a test saw was whatever an
earlier test had left, and what `caplog` captured depended on the test order and on the
selection (#595).

Consequences worth knowing:

- Constructing a `ResourceManager` in a test installs real signal handlers — the fixture
  restores them, but don't spawn threads that outlive the test.
- `MPLBACKEND=Agg`, `TF_CPP_MIN_LOG_LEVEL=2`, and `TF_USE_LEGACY_KERAS=1` are set before any
  aetherscan or TensorFlow import (train.py imports pyplot at module level; CI runners are
  headless; the legacy-Keras default (#323) must land before any test module imports TF, not just
  the ones that import aetherscan first). If collection fails with `ImportError: Keras cannot be
  imported`, the env has TensorFlow but not `tf_keras` — `pip install "tf_keras==2.17.*"` (the
  conda/pip manifests already pull it; this only bites hand-rolled environments).
- `test_kill_pipeline.py` starts small real process trees and runs the real
  `utils/kill_pipeline.sh` on them, so it must never see another process of the same user.
  Two independent things keep it away from them. A `pgrep` wrapper on the test `PATH` lists
  only the fixtures' process groups. And before any automatic selection may signal, a dry run
  must name a process the test started, or the test fails with nothing signalled. The module
  **skips itself when the wrappers cannot be executed**: on a temporary directory mounted
  `noexec` (the cluster's `/tmp`), Bash passes over them and silently runs the real `pgrep`,
  which sees every run of the user. To run the module there, pass `--basetemp` on a
  filesystem that allows execution; on a shared machine also give it a private PID namespace
  (with SingularityCE: `SINGULARITY_PID=1 ./utils/run_container.sh python -m pytest
  tests/unit/test_kill_pipeline.py --basetemp=<dir>`).
- Singleton imports inside the fixture are deferred so the fixture leaves TensorFlow imports
  to the integration modules. Training and inference smokes use subprocesses, while model
  behavior, seeding determinism, and recovery replay also exercise TensorFlow in-process.

## Synthetic data factories

Three factory fixtures produce inputs shaped like the real thing but sized for speed:

| Fixture | Produces |
| --- | --- |
| `make_background_npy(filename, n_cadences=8, width_bin=512)` | Positive chi-squared-ish float32 plates `(n, 6, 16, width_bin)` under the tmp `data/training/` dir. |
| `make_h5_observation(filename, n_chans=2048, time_bins=16)` | A filterbank-style `.h5` with a `data` dset `(time_bins, 1, n_chans)` + `fch1`/`foff`/`nchans` attrs. Pass `compression` to exercise a codec. |
| `make_inference_csv(filename, groups)` | A cadence-grouping CSV whose column names come from the live `InferenceConfig` (`cadence_group_by_cols` / `cadence_h5_path_col`). |

Prefer these over hand-rolling arrays — they stay in sync with config defaults, and they're
the reason a preprocessing test can run the *real* grouping/detection code paths in
milliseconds.

For numerical-equivalence tests, `tests/fixtures/ed_real_slice.npz` is a small recorded slice
of a real coarse channel: the vectorized D'Agostino–Pearson implementation is pinned against
`scipy.stats.normaltest` at `rtol=1e-9` on synthetic distributions *and* asserted to produce
identical hit sets on real data (see [`PREPROCESSING.md`](PREPROCESSING.md)).

## CI

`tests/unit/test_signal_shutdown.py` stays in the default selection. It drives real POSIX
signals in a subprocess for each signal scenario and injects retries at chosen bytecode
offsets to exercise lock handoffs. The release-container unit selection took about 624
seconds with the file and 570 seconds without it. Hosted CI legs were roughly 11 minutes
either way. The wall-clock bounds are deliberately loose to allow shared-runner scheduling
while still detecting hung cleanup, forced escalation, and excessive retry delivery.

[`.github/workflows/tests.yml`](../.github/workflows/tests.yml) runs on every PR and on
pushes to master, on Python **3.10, 3.11, and 3.12**. All jobs report independently
(`fail-fast: false`). The workflow substitutes the job's `runtime-pins` arguments below.

| Job | Runtime exercised | `runtime-pins` install arguments |
| --- | --- | --- |
| 3.10 | Conda pins, including its narrower pytest range | `"h5py==3.11.*" "pandas>=2.3,<2.4" "psutil==6.0.*" "pytest>=9.0.3,<9.1"` |
| 3.11 | Declared ranges | `"h5py>=3.10,<3.12" "pandas>=2.2,<2.4" "psutil>=6.0,<6.2"` |
| 3.12 | NGC base minor versions | `"h5py==3.10.*" "pandas==2.2.*" "psutil==6.1.*"` |

```
pip install "tensorflow-cpu==2.17.*" -r requirements-container.txt ${{ matrix.runtime-pins }}
pip install --no-deps "tf_keras==2.17.*"   # legacy-Keras backend; --no-deps avoids the GPU TF wheel
pytest -m "not gpu and not cluster and not integration" -q
```

The trailing `and not integration` is a defense-in-depth leak-guard: it catches
any future test marked *only* `integration` (which skips the singleton-isolation
fixture) that would otherwise leak into CI without a `gpu` or `cluster`
co-marker. Today every `integration` test is also `gpu`+`cluster`, so the
`and not integration` clause is a no-op on the current suite.

`tensorflow-cpu` stands in for the container's GPU TF 2.17 build. All three jobs use the image-build
pins in `requirements-container.txt`, including `hdf5plugin` and `pytest`. The declared ranges must
cover the versions the NGC base ships and the pins in `environment.yml` and
`requirements-container.txt`. `tests/unit/test_dependency_ranges.py` checks those pins, the CI matrix,
and installed versions, and reads back a Bitshuffle-compressed HDF5 dataset. It also holds the
ruff version of the pre-commit hook and the `dev` extra's ruff floor together: bumping one alone fails.

`tf_keras` is installed separately with `--no-deps`. It backs legacy-Keras mode
(`conftest.py` sets `TF_USE_LEGACY_KERAS=1`, #323, so the
suite exercises the same backend the pipeline runs on), and a plain install would drag the 601 MB
GPU `tensorflow` wheel in on top of `tensorflow-cpu` (its `tensorflow>=2.17` edge isn't satisfied
by the `-cpu` distribution name). A few tests assert Linux-only
behavior (such as comparing `/proc/<pid>/status` resident counters with RSS) and self-skip
elsewhere — the suite is green on macOS
locally, with skips. See [`GITHUB_AUTOMATION.md`](GITHUB_AUTOMATION.md) for how the test
workflow feeds the weekly flaky-test tracker.

## Running the cluster smokes

The training and inference smokes launch `python -m aetherscan.main ...` as a subprocess from the
repo root (their conftest prepends `<repo>/src` to `PYTHONPATH`) with the known-good smoke
configs. They inherit the cluster environment and check return codes and artifacts.
`test_model_behavior.py` generates and scores synthetic cadences in-process against the
saved encoder and forest. Run the three tests in one pytest session from the repo root on
blpc3 with all five GPUs available, the release container, and the cluster data. The
training and inference subprocesses each have a two-hour timeout.

```bash
AETHERSCAN_EXTRA_BINDS=/datag ./utils/run_container.sh python -m pytest \
    tests/integration/test_train_smoke.py \
    tests/integration/test_inference_smoke.py \
    tests/integration/test_model_behavior.py \
    -m "gpu or cluster" -q
```

Training can start with an empty model directory. It passes `--save-tag test`, reads the
resolved tag from the new config snapshot, and reports the on-disk model tag (for example,
`test_blpc3_20261223_120759`). Inference reports the model tag and its own run tag. The model
behavior test reports the model tag and mean RF P(true) at each tested SNR. In the full
integration suite, seeding determinism runs after model behavior because it changes
TensorFlow's process-wide determinism setting.

The inference, model-behavior, and recovery smokes first use the bundle produced by a
successful training smoke in the same pytest session. The selection message names any
`AETHERSCAN_SMOKE_MODEL_TAG` value it shadows. If the session's training smoke fails, consumers
that run after it skip and report the failure.
If training was skipped or omitted, the consumers use a nonempty `AETHERSCAN_SMOKE_MODEL_TAG`
value when set. With the variable unset or empty, they search for `test_<machine>_<datetime>`
tags, newest first on the current machine, then newest first across the other machines.
Each consumer reports the selected tag and the reason through pytest's terminal reporter.

A complete bundle has regular files for the matching encoder and forest in
`AETHERSCAN_MODEL_PATH` and a readable matching config JSON there or in `AETHERSCAN_OUTPUT_PATH`.
If the config marks probability calibration active, the bundle also requires
`rf_calibrator_<tag>.joblib` beside the forest. Inference applies the active calibrator.
The model behavior gate uses the saved frequency and time resolutions and scores the forest's
raw probabilities using the same latent features as inference's deterministic screen. Run
`test_train_smoke.py` by itself with the wrapper above to produce a bundle for standalone
consumer runs. The `AETHERSCAN_*` path variables override the wrapper's cluster defaults.

`test_seeding_determinism.py` exercises training and sampling in-process with deterministic ops.
It checks byte-identical encoder weights and repeatable multi-GPU sampling. The full-suite
command in [TL;DR](#tldr) includes it.

Be a good citizen: check `nvidia-smi`/`htop` for other users' jobs first, and clean up
`/dev/shm` and scratch artifacts afterwards.

The recovery smoke builds a synthetic six-file cadence in temporary storage and needs a
GPU plus a complete local smoke model bundle, including its calibrator when active.
It uses the existing `AETHERSCAN_SMOKE_MODEL_TAG` fixture and compares the physical
HDF5 copies against joint replay under both decision rules. It can run without a
survey-data bind.

```bash
./utils/run_container.sh python -m pytest \
    tests/integration/test_injection_recovery_smoke.py -m 'gpu and cluster' -q
```

## Adding tests — checklist

1. **Ship unit tests with new logic.** Every PR that adds or changes behavior lands tests for
   it under `tests/unit/` in the matching `test_<module>.py` (create it if the module is
   new).
2. **Use the fixtures.** Never instantiate singletons directly — the autouse fixture already
   gave you a clean `Config` against tmp paths; use `get_config()` and mutate it in the test
   if you need non-defaults. Use the data factories for inputs.
3. **Mark honestly.** `slow` for anything that builds real TF graphs; `gpu`/`cluster` for
   anything the default selection couldn't run on a laptop. Everything unmarked must pass on
   a CPU-only CI runner.
4. **Test the seam, not the world.** The codebase exposes deliberate test seams — e.g. the
   producer's `generate_fn` stub, duck-typed pipelines in `_execute_training_stages`, and
   module-level pure functions (`_sliding_normality_k2`, `build_chunk_segments`,
   `build_traversal_latents`) — prefer them over patching internals.
5. **Numerical claims get gates.** If you vectorize or port math, pin equivalence against the
   reference implementation with an explicit tolerance, on synthetic *and* (where feasible) a
   small recorded real fixture.
6. **Pin the level when you compare log records exactly.** The suite runs at INFO, so
   `caplog` holds the code's INFO lines as well as its warnings — and drops its DEBUG ones,
   since `log_level` sets the capture handler's level too. A DEBUG record needs
   `caplog.set_level(logging.DEBUG, ...)` or `caplog.at_level` (as `test_benchmark.py`
   does), not just a logger at DEBUG. A test that asserts on the
   full list of records (or on its absence) sets the level it means first:
   `caplog.set_level(logging.WARNING, logger=module.logger.name)`.
7. **Style applies.** Ruff lint+format runs on `tests/` too; same conventions as `src/`
   ([`CONTRIBUTING.md`](../CONTRIBUTING.md#code-style)).
