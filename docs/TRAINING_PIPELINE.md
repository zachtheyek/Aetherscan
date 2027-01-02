# Training Pipeline

This document covers the `train` command end to end: the curriculum round lifecycle, the
disk-backed round-data pipeline with background generation, the distributed training loop,
checkpointing, the run-state manifest that makes retries seamless, and every diagnostic plot
the pipeline produces (and what to look for in each). The orchestration lives in
[`src/aetherscan/train.py`](../src/aetherscan/train.py) with two supporting modules:
[`round_data.py`](../src/aetherscan/round_data.py) (memmap datasets + producer process) and
[`run_state.py`](../src/aetherscan/run_state.py) (persisted run manifest). For the model math
see [`MODELS.md`](MODELS.md); for signal injection internals see
[`PREPROCESSING.md`](PREPROCESSING.md).

## TL;DR

```
train_command() (main.py)
└── retry loop (training.max_retries, training.retry_delay)
    └── run_training_pipeline() → _execute_training_stages():
        1. vae_rounds   — for each round: get data → epochs → checkpoint and manifest → per-round plots
        2. vae_plots    — final loss/stability/collapse/injection plots, latent GIF, latent traversal
        3. rf_train     — generate RF data → encode latents → 8-variant RF sweep → calibrate →
                          persist winner+artifacts
        4. final_save   — final models + config_{tag}.json
        5. rf_plots     — the ten RF diagnostics
        6. hf_upload    — publish artifacts + model card to the HuggingFace Hub (opt-in)
```

`final_save` runs before `rf_plots` so the models and config are available while SHAP and
other RF diagnostics run.

Stages 1/3/4 are critical (failures raise → retry); 2/5/6 are non-critical (failures are
recorded in the manifest and retried on the next run, but never cost a data regeneration).
Stage 6 (`hf_upload`) runs only when `config.hf.upload_after_training` is set — a failed
upload leaves the local weights available and causes a nonzero exit if the failure is unresolved.
Every stage is skipped if the persisted manifest (`run_state_{tag}.json`) already records it
as done, so the in-process retry loop resumes exactly where the last attempt died. Resuming
across a full process relaunch is explicit: pass `--load-tag {full-tag}` (a bare re-run mints a
fresh datetime tag and starts a new run).

## Generator v2

Train on compiled native-resolution backgrounds by choosing a shared input transform:

```bash
python -m aetherscan.main train --generator v2 --background-dir /path/to/shards \
    --normalization observation_robust_log --save-tag train
```

With v2 selected, a fresh start requires a background directory and a shared normalization.
Without `--generator v2`, either `--background-dir` or `--injection-spec` stops startup.
If you omit the generator and both v2-only options on a fresh start, training uses the
legacy generator.

For a full-tag v2 relaunch, the run manifest supplies any omitted generator, background
directory, normalization and injection spec. If you relocate the compiled backgrounds,
pass the new path with `--background-dir`. The same compiled background identity resumes
the run. Older manifests require the original options on the command line until a matching
relaunch records them. See [The run-state manifest](#the-run-state-manifest).

The [background compiler and loader](TRAINING_DATA.md) retain raw power. v2 checks the
catalog once at start-up and assigns each observing session to train, validation or test.
Workers open read-only shard maps on demand and keep up to eight open per worker. Each of
the three arrays independently draws a background from the row's partition. It chooses
a hit with probability `training.hit_fraction` and switches category when the chosen
category has no plates in that partition.

`partition.npy` uses one byte per row (0 train, 1 validation, 2 test). The row position
modulo `training.partition_period` determines its partition. VAE rounds place the first
`round(train_val_split * period)` positions in train and the remainder in validation.
RF rounds use cumulative pool fractions of 70%, 85% and 100%. Python rounds cuts to the
nearest integer and ties to even, so period 20 yields 14/3/3 RF positions. v2 refuses a
period or sample count that leaves a required partition empty. Each injection chunk's
quarter, including any trailing partial chunk in a VAE or RF round, must be a multiple of
the period so every subtype covers the same partition positions. The batch preparation
function keeps its existing index-array contract. It permutes indices with the dataset
seed when trimming is necessary, drops the trailing excess, and sorts the retained indices
for gathering. The RF evaluation pass gathers both held-out partitions. It splits only
the validation positions into selection and calibration in the configured ratio, with
ties rounded to even, and uses all retained test positions for test metrics.

The generator draws physical signals using each plate's signed channel step, row
duration and observation start times. Both slopes and widths enter the double-signal
coincidence check. A placement failure or exhausted pairing attempts redraws the plate and
signals. The VAE clustering arrays use all-panel interference with unit amplitudes so
their clustering loss sees interference of equal strength across panels, while the main
array and RF dataset use the configured probabilities and amplitudes to model real variation.
Within each array, subtype quarters and halves follow the legacy chunk layout.

The renderer adds a signal to native float32 pixels with one line power based on the
median of the six plate noise estimates. It averages adjacent channels by
`data.downsample_factor` to 512 bins, applies the shared transform once per cadence,
and writes the rows and per-observation normalisation parameters. The matched S/N record
is the arithmetic mean over active observations at model resolution, using ON observations
only for weak-OFF interference. This is the [signal model's matched S/N definition](PREPROCESSING.md#signal-model-v2).
Matched specs must use the model's averaging factor. Line specs still draw in native line
S/N, with matched S/N evaluated at model resolution.

The existing curriculum shapes schedule the lower bound from
`training.v2_snr_min_initial` (30) to `training.v2_snr_min_final` (the spec minimum
when unset). A single VAE round uses the initial bound. RF generation uses the final
bound, and all stages retain the spec maximum. Epoch and segment stats carry the draw
bounds, including for specs that draw in line S/N.

Each `injections_{main,true,false}.npy` row records the plate's 64 ASCII hex digits in
a fixed-length bytes field, its partition byte, category, band (up to 16 UTF-8 bytes),
and reference noise.
It includes a signal count and two signal slots containing kind, signed sky frequency
offset and drift, FWHM, line and matched S/N, six panel factors and line power.
Unoccupied slots are zero-filled. `labels.npy` labels main-array rows.
The generator seeds each row from the round seed, array and row index, so worker count
and task size leave the results byte-identical. The atomic manifest records the request,
source hashes, dropped plate IDs and counts, per-generation retry and fallback totals, and
sidecar hashes. It omits wall-clock fields so seeded manifests also replay byte-for-byte.
Within a run, the trainer can reuse a matching producer round. A mismatch logs the first
differing field and triggers generation. On resume, startup deletes the RF directory and
round directories at or after the resume point. Generation writes fresh statistics, and
repeating the same seeded request regenerates identical files. Valid completed rounds
before the resume point can remain on disk for inspection.


## Round lifecycle

`TrainingPipeline.train_beta_vae()` runs `training.num_training_rounds` rounds (default 50) of
`training.epochs_per_round` epochs (default 100). Each round (`train_round()`):

1. **Obtain data** — reuse a validated on-disk round dataset if one exists, else wait on the
   background producer (or generate in-process when overlap is disabled).
2. **Queue the producer's next job** — generation of round *k+1* is requested immediately, so
   it runs in the producer process while round *k* trains. The **last** round instead queues
   the **RF dataset** (`num_samples_rf` samples at `snr_base` + the wide `initial_snr_range`,
   into `round_data/{tag}/rf/`), so `rf_train` finds it ready instead of generating it with
   the GPUs idle. The request carries the same `num_training_rounds + 1` sentinel
   `round_num` as the in-process path, so per-task seeds derive identically and the arrays
   are byte-identical to what `rf_train`'s fallback would generate.
3. **Build datasets** — `prepare_distributed_train_dataset()` over the round's memmaps
   (stratified 80/20 train/val split on the labels array).
4. **Prepare the latent-viz batch** (first round only) — 960 held-out val cadences per signal
   type, persisted across rounds so latent-space snapshots aren't confounded by curriculum
   distribution shift.
5. **Epoch loop** — `_train_epoch()` + `_validate_epoch()`, ~23 `training_stats` rows per
   epoch (losses, gradient norms, LR, durations, SNR range) plus `latent_dim` per-dimension
   KL rows (`kl_dim_NN`), adaptive LR update. At round end `check_posterior_collapse()`
   WARNs loudly (never fails) when latent dims are going dark — see
   [the playbook](#posterior_collapse_tagpng--the-collapse-playbook).
6. **Checkpoint** — attempt a non-strict flush of queued foreground database writes. A
   failed writer stops the round before saving or recording it. If the writer is still
   catching up, training warns that the pending statistics can be lost to a hard kill
   before the writer commits them, then continues. Save the checkpoint with
   `save_models(tag="round_XX", dir="checkpoints")` and record the round in the run
   manifest (`completed_rounds`).
7. **Per-round plots** — loss curves, training stability, injection stats (tagged
   `round_XX`, saved under `plots/training/{save_tag}/checkpoints/`; the injection queries
   are scoped to this round only), plus the latent traversal when
   `--latent-traversal-every-round` is set. Each per-round plot is best-effort: a failure
   (including a skipped plot whose DB flush timed out) logs an error and the remaining
   plots are attempted. A shutdown during plotting ends the attempt with the round already
   complete. The next attempt skips that round, including its per-round plots.
8. **Cleanup** — holders cleared, `tf.keras.backend.clear_session()`, pools reset, and the
   round's data directory deleted (unless `--keep-round-data`).

At the start of each round the learning rate resets to `training.base_learning_rate` and the
adaptive-LR state (`best_val_loss`, `patience_counter`) is dropped — each curriculum stage is
a fresh optimization problem. Adam moments are curriculum-stage-local by the same reasoning.

### Curriculum schedules

`_calculate_curriculum_snr(round_idx)` narrows the injection SNR range from
`initial_snr_range` (99) down to `final_snr_range` (9) above `snr_base` (1) across the
rounds — the easiest window spans SNR 1–100, the hardest narrows to the quietest decade
(1–10); early rounds see bright, easy signals; late rounds see predominantly faint ones.
Three schedules (`--curriculum-schedule`):

| Schedule | Behavior | Knobs |
| --- | --- | --- |
| `linear` | Uniform narrowing: `range = initial - progress·(initial - final)` with `progress = round_idx / (total - 1)`. | — |
| `exponential` (default) | Fast-then-slow decay, normalized so progress 0 and 1 hit the exact endpoints: `range = final + (initial - final) · (e^{r·p} - e^{r}) / (1 - e^{r})`. More negative `r` = fewer easy rounds. | `exponential_decay_rate` (must be < 0; default −3.0) |
| `step` | `initial_snr_range` for the first `step_easy_rounds`, then `final_snr_range` for `step_hard_rounds`. The two must sum to `num_training_rounds`. | `step_easy_rounds`, `step_hard_rounds` |

Each injected signal draws `snr = snr_base + U(0,1) · snr_range`, so the *floor* stays fixed
while the ceiling tightens. The per-round floor/ceiling is written to both `training_stats`
and `injection_stats` and shows up as background shading on the training plots.

## Round data: memmaps + background producer

A full-scale round is three arrays (`main`, `true`, `false`) of shape
`(499200, 6, 16, 512)` — ≈ 49 GB each at the `training.round_array_dtype` default of
`"float16"` (~147 GB per round; the `"float32"` setting doubles that and restores the
historical input numerics byte-for-byte; see the
[performance-engineering section](#performance-engineering-the-276-follow-up-july-2026)).
Holding that in RAM is what used to OOM-kill 503 GB training nodes; instead each round lives
on disk under `{round_data_dir}/{save_tag}/round_{k:02d}/` (default root
`{data_path}/training/round_data`):

```
round_02/
├── main.npy  true.npy  false.npy        # (n, 6, 16, 512) round_array_dtype memmaps
├── main_lognorm.npy  true_lognorm.npy  false_lognorm.npy   # (n, 6, 2) normalisation params
├── labels.npy                            # (n,) signal-type strings
├── partition.npy                         # v2 session partition per row
├── injections_{main,true,false}.npy      # v2 physical parameters and background IDs
└── round_02.done                         # atomic JSON manifest
```

Generation applies the selected [normalisation](PREPROCESSING.md#normalisation) after
injection. The default `legacy_split` normalises each observation using the original
training arithmetic. The other modes normalise each assembled cadence in float32 before
round storage. The sidecars record the transform's parameters and the `.done` manifest
records its name and version. Reuse requires both to match the current training config.
The model's saved config carries the selection into inference.

Key properties (all in [`round_data.py`](../src/aetherscan/round_data.py) /
[`data_generation.py`](../src/aetherscan/data_generation.py)):

- **Workers write straight into the memmaps.** `generate_round_to_memmap()` dispatches
  batched tasks (`training.data_gen_task_size` cadences each, default 64) covering disjoint
  row ranges; each worker opens the `.npy` in `r+` mode, writes its rows in place, and
  returns only small stats dicts. No per-sample IPC pickling, one `pool.map` barrier per
  chunk.
- **The `.done` manifest is the completion contract.** Written atomically
  (`.tmp` → `os.replace`) only after every chunk finishes and every array is msync'd; it
  records shapes, per-array dtypes (plus the requested `array_dtype`), SNR params, and cheap
  sampled checksums. `validate_done_manifest()` re-checks all of it — a directory without a
  valid manifest is garbage and gets regenerated, and every reuse/resume path (producer
  short-circuit, round reuse, RF-dataset reuse, `prepare_round_data_dir`) also gates on the
  dtype, so a round generated under a different `round_array_dtype` is regenerated rather than
  silently changing input numerics mid-run (manifests predating the dtype keys validate as
  float32).
- **Page-cache-backed reads.** Training opens the arrays with `np.load(mmap_mode="r")`;
  after the first epoch the OS caches the round in otherwise-free RAM, so steady-state reads
  run at RAM speed — but under memory pressure the kernel evicts pages instead of OOM-killing
  the process.
- **Disk budget.** ~147 GB per round at the `float16` default, ~2 rounds on disk at once with
  overlap (~294 GB peak; the `float32` setting doubles both to ~295 GB / ~590 GB).
  `cli.py:collect_validation_errors` checks free space at startup
  (`_estimate_round_data_nbytes`: 2.2× one round with overlap, 1.1× without) and hard-fails
  with the computed numbers. Round *k*'s directory is deleted as soon as round *k* finishes
  training (`--keep-round-data` retains it for debugging). During the last round the RF
  dataset (`num_samples_rf` = ⅕ of a round at defaults) is pre-generated alongside that
  round's data — well under the two-round peak the preflight budgets for.

> [!TIP]
> **For official tagged training releases, pass `--keep-round-data`.** By default each round's
> memmaps are deleted the moment that round finishes training (delete-as-you-go keeps the disk
> footprint at ~294 GB). `--keep-round-data` retains every round's exact on-disk dataset (plus the
> RF training set) under `{data_path}/training/round_data/{save_tag}/{round_XX,rf}/`, so a release
> model's training data is reproducible/inspectable after the fact — at the cost of holding the full
> run on disk (~147 GB × num_training_rounds, e.g. ~7.35 TB for a 50-round run; double both under
> the `float32` setting). Nothing in the pipeline
> *reads* an earlier round once it has trained, so this flag is purely for post-hoc retention.

### The producer process

`RoundDataProducer` generates round *k+1* while round *k* trains (and pre-generates the RF
dataset while the last round trains), and isolates generation from the trainer's GIL (TF's
prefetch/callback threads used to make round-2+ generation far slower than round 1's):

- A **spawn**-started `multiprocessing.Process` (never fork — the TF/NCCL/CUDA-laden parent
  holds locks a forked child can inherit mid-acquisition and deadlock on). The producer owns
  a private worker pool. Legacy workers attach to the background-plate shared memory
  created by the main process. v2 workers open the spooled background-pool file by path.
  The producer removes the spool after pool teardown, and first of all on SIGTERM.
- Protocol over two spawn-context queues: main sends `("generate", round_idx, snr_base,
  snr_range[, overrides])` / `("shutdown",)`; the producer streams back `stats` (per
  class-segment injection statistics), `progress`, and terminal `done`/`error` messages.
  The optional `overrides` dict serves the RF request: `dir_name` targets `rf/` instead of
  `round_XX/`, `n_samples` swaps in `num_samples_rf`, and the request's `round_idx` is the
  seed-identity `round_num` (`num_training_rounds + 1`) rather than a directory index.
- **Lifecycle.** The producer normally winds down when the round loop exits — except after a
  successful last round, where it still owes the pre-generated RF dataset: it then stays
  alive (idle or finishing that generation, including across `vae_plots`) until
  `train_random_forest` awaits the result and shuts it down. On a producer error — or with
  no producer at all (overlap disabled, or a resumed run entering `rf_train` directly) —
  `rf_train` falls back to the unchanged in-process generation path; every failure/skip path
  (round-loop crash, RF-stage skips, pipeline teardown) still shuts the producer down
  exactly once.
- **DB writes stay in the main process**: a drainer thread consumes the `stats` messages and
  calls `data_generation.write_segment_stats()` — the DB writer queue is a thread
  `queue.Queue`, not process-safe. The drainer runs while the GPUs compute, so injection-stat
  writes are off the training critical path.
- The producer logs into its own spawn-context queue, relayed into the main process's
  handlers by a `QueueListener`; `CUDA_VISIBLE_DEVICES` is blanked during the spawn so the
  child's TF import can never initialize CUDA.
- Registered with the ResourceManager (`ManagedProcess`), so cleanup escalates
  terminate → join → kill. `shutdown()` escalates the same way when there is no manager.
- **Parent-death watch.** The request loop's `get(timeout=5)` doubles as a
  heartbeat: each timeout re-checks `os.getppid()`, and if the parent PID has
  changed (reparented to init/systemd after an ungraceful main-process death),
  the producer terminates its pool and exits — no `shutdown_ack` is sent. On
  Linux, `prctl(PR_SET_PDEATHSIG, SIGTERM)` provides immediate coverage for
  mid-generation parent death via the existing SIGTERM handler.
- **The producer and its workers stop together**
  ([#524](https://github.com/zachtheyek/Aetherscan/issues/524)).
  - The workers take SIGTERM with the default action (see
    [RUNTIME_SERVICES.md](RUNTIME_SERVICES.md)), so the pool's own teardown cannot be held by
    a worker that lost its signal.
  - Every worker watches its producer: it holds the read end of a pipe whose only write end
    the producer keeps and never uses, and a thread that waits on it. When the producer dies,
    whatever kills it, the pipe closes and the worker ends itself, on every platform. A worker
    asleep on the task queue's lock, which a dead producer held, would otherwise sleep for
    good. The watch needs the worker to be running: a worker that is stopped (SIGSTOP) ends
    when it is continued, and one in a long native call when that call returns. The kernel's
    parent-death signal (`PR_SET_PDEATHSIG`) is not used for the workers, and must not be:
    it follows the *thread* that started the child, and the pool starts replacement workers
    from a thread that it ends at the start of its own teardown, so the signal would reach a
    replacement in the middle of the teardown, possibly while it holds the task queue's lock.
    Each worker also sets SIGTERM to the default action before anything else, so that none
    can ever run the producer's handler.
  - The producer's SIGTERM handler sends SIGKILL straight to its pool workers (which also
    ends one that cannot run its watch), removes the v2 spool and dies by the signal. It
    never calls `Pool.terminate()`, which takes the task queue's lock, signals the workers
    and joins each one without a timeout. A pool that was still running may replace a
    killed worker in that moment; the replacement ends through its watch.
  - On a graceful exit the pool's own teardown gets five seconds. After that the producer
    kills its workers and leaves without it, so it does not depend on anyone being left to
    signal it. A teardown that is merely slow, or that raises, is treated the same way. The
    producer leaves with exit status 1 then and can log nothing on the way; `shutdown()`
    logs a warning for any exit status other than 0, which is the trace this leaves in the
    run's log.
  - `shutdown()` ends with a kill with or without a manager. Without one it first kills the
    children of a producer that does not react, found through the producer's PID and start
    time, so that a PID in other hands yields nothing. If the children cannot be inspected
    the producer is not killed: it stays, with its files, and the error says so.
  - `shutdown()` stops waiting for the log relay after its timeout, and the main process does
    not wait at exit for its own write to that queue: a process killed while it held the log
    queue's write lock would otherwise hold the main process in either place.
  - `await_round()` gives up ten seconds after the producer has died if the drainer has not
    finished by then: a producer that died in the middle of writing a message leaves the
    drainer in a read that never completes
    ([#537](https://github.com/zachtheyek/Aetherscan/issues/537)).
  - What is left:
    - A producer that is stopped when its main dies can run nothing, and its workers stay
      with it. The restart-race guard below and the kill script find that tree through the
      producer's files.
    - A worker that is stopped when its producer is killed outright with SIGKILL stays until
      it is continued. Nothing in the pipeline finds it: it was never recorded, and both
      the guard and the kill script start from a producer that is still there.
    - The removal of the v2 spool (one unlink in the system's temporary directory) is
      bounded only on the deadline's way out. In the SIGTERM handler and on the ordinary
      way out it waits for that file system, as it always did: a signal handler cannot
      safely start the thread that a bound needs. The workers have been sent SIGKILL by
      then (the handler does not wait for them to be gone); a producer held there is found
      through its files.
    - Older than this fix and unchanged by it: the producer's own kernel death signal is
      not checked when it is registered, and while the producer is generating (outside its
      request loop and its teardown) only that signal tells it that its main has died; the
      manager's sweep of a producer's children goes by the PID alone
      ([#528](https://github.com/zachtheyek/Aetherscan/issues/528)).
  - A producer's PID with its start time is only trusted where `/proc` numbers processes as
    the pipeline does (the kernel's `NStgid` line for this process has one entry, its own
    PID). In a container that shows an outer namespace's `/proc`, and on a kernel older
    than 4.1 (which has no such line; the supported systems are far newer), no identity is
    read: no record is written, the restart-race guard refuses a start whenever a producer
    file is there (a record or a bare pidfile), and `shutdown()` does not kill a producer
    that does not react.
- **Pidfile (`producer.pid`) and producer record (`producer.json`).**
  `start()` writes both into `{round_data_root}/{tag}/`; `shutdown()` removes
  them on graceful exit, and leaves them if the producer did not stop. The
  pidfile holds the producer's PID and is what the kill script reads. The
  record holds that PID with the producer's kernel start time, the same pair
  for the main that started it, and the scope (host, PID namespace, boot) in
  which those PIDs mean anything: a PID with its start time names one process,
  whatever takes the PID later, and it is what the pipeline's own guard reads
  (below). Use `kill_pipeline.sh --tag TAG` with the full, machine-scoped
  round-data directory name. The script reads that directory's pidfile to
  select the producer's live main process or reap the producer if it is
  orphaned. An orphan's parent is not a Python process: init or a subreaper took it
  over when its main died. A Python
  parent must pass live main-process validation under your UID for the script
  to select the run. Start the pipeline as `python -m aetherscan.main ...` with
  a space-free interpreter path. Flags such as `-uB` can precede `-m`. Flags
  with separate arguments, such as `-X faulthandler`, are unsupported.
  The script checks that the producer's
  start time is no later than the pidfile's modification time plus one minute
  (the two can come from different clocks when the directory is on a file server)
  and verifies its Python spawn command line. It removes the pidfile of a
  reaped orphan and leaves other pidfiles in place for the pipeline's
  `reap_stale_producer()`. Use `--pid` for a live run without a producer.
- **Restart-race guard.** `_init_run_state()` calls `reap_stale_producer()` after the
  configuration check and before it writes the manifest, supersedes rows, or archives
  model artifacts. `prepare_round_data_dir()` checks again before clearing any round
  directories. A new run therefore cannot race an orphan's live writes.
  A launch refused on configuration does not reap. An orphan can keep writing to the
  tag's round directories until a launch proceeds with that round-data root or you stop it
  with `./utils/kill_pipeline.sh --tag FULL_DISPLAY_TAG --round-data-root /path/to/round_data`
  on the same machine.

  With a producer record a process is known by its PID and start time
  together, within one host, PID namespace and boot. The start time has to
  match with no allowance; a process is only signalled through a handle that
  was taken before its start time was compared, and `psutil` compares the
  identity once more immediately before each signal (the signal itself still
  goes by PID, as every signal does):
  - The recorded producer is gone, or another process holds its PID now:
    that process is not signalled. Processes that an earlier attempt set out
    to stop (below) are signalled and checked again; then both files are
    removed and the start goes on.
  - It is running and its parent is still the main that started it: a run with
    this tag is alive. Nothing is signalled and the start is refused with a
    `RuntimeError` that names both PIDs and the kill-script command. If that
    main is this very process, the producer is left from an earlier attempt
    and is stopped like an orphan.
  - It is running without that main: an orphan. The producer and its
    workers, each with its start time, are written into the record before the
    first signal. The producer gets SIGTERM and a grace period; workers it
    started meanwhile are looked for and recorded too; then SIGKILL goes to
    the producer first (so that its pool cannot replace a worker that is
    killed) and to every worker found. If that second look fails, the tree is
    not known in full and nothing more is signalled in this attempt (the
    producer has been asked to stop and reaps its own pool when it does). The
    files are removed once none of the recorded processes is running; a
    process that has exited counts as stopped, whether it is reported as a
    zombie or as `dead` (#649).
  - The record is from another host, PID namespace or boot: its PIDs name
    nothing that can be looked at from here, and it is dropped.
  - The pidfile names another PID than the record (the kill script removes a
    pidfile and leaves the record; a version without the record may then have
    written a new pidfile): each file is judged by its own rule, the record
    first, then the pidfile by the rule below. A pidfile that is empty or was
    never replaced says nothing against the record.

  A pidfile without a record (written by a version before the record, or when
  the record could not be written) names a PID and nothing else, and no
  process is signalled on that. If the process holding the PID could be the
  producer by the kill script's conditions (this user's, not exited, started
  no later than a minute after the pidfile's modification time in whole
  seconds, a multiprocessing spawn child, or with a command line that cannot
  be seen), the start is refused and the message gives the kill-script
  command, which stops an orphaned producer by its own rules. Otherwise the
  pidfile is stale and is removed, as is one that holds no positive 32-bit
  PID. One state differs from the script for now: a process reported as
  `dead` counts as exited here (#649), where the script tests for the zombie
  state only (#659).

  The start is also refused whenever the answer could not be established: a
  file that cannot be read, a process that cannot be inspected, or part of an
  orphan's tree still running after the kill. Because the tree is in the
  record, the next attempt signals and checks those processes again, even
  when the producer itself has gone by then or the earlier attempt was cut
  short. A process that cannot be killed or inspected does not spare the
  others, and the failure is reported afterwards. An error is never read as
  an answer. A start refused by the first check has not touched the tag's
  run manifest, database rows, checkpoints or round directories (it may have
  stopped an orphan), and the training retry loop repeats the check on each
  attempt.

  Limits ([#528](https://github.com/zachtheyek/Aetherscan/issues/528)): the
  kill script still goes by the pidfile and a time window. Workers are only
  found through a producer that is still there, which
  leaves none behind since #524: each worker ends itself when its producer
  dies (a stopped worker when it is continued); a PID that changes hands within one of
  `psutil`'s own scans of the process table, or between its identity check
  and the signal, is beyond what a signal by PID can rule out; and an orphan
  in another container's PID namespace cannot be seen from here.

`--no-overlap-data-generation` falls back to sequential in-process generation (the debugging
path, also used automatically when `manager.n_processes == 1`).

## Distributed training

### Datasets

`prepare_distributed_train_dataset()` builds infinite `tf.data` datasets from cheap
**index generators** followed by a parallel, deterministic `.map()` of **pure `tf.gather`
ops** over zero-copy tensor views of the round memmaps (`_as_cpu_tensor`: dlpack export of
the `mmap_mode="c"` arrays — no allocation, no copy, and gathers stream through the OS page
cache exactly as before, but inside tf.data's C++ threadpool with no Python and no GIL in
the hot path). This is the durable #276 fix: the historical single generator starved the
GPUs on per-sample Python crossings, and the interim `tf.numpy_function` gather re-entered
the interpreter from every map worker, so its benefit inverted whenever another Python
thread (DB writer, producer relay) competed for the GIL — see the follow-up section of
[`benchmarks/README.md`](../benchmarks/README.md) for the measured ladder.

Each index-stream element is one **per-replica batch** (replica *r* of global batch *g* is
element `g·R + r`), distributed via `strategy.distribute_datasets_from_function`, which
hands consecutive elements to consecutive replicas — reproducing exactly the contiguous
split `experimental_distribute_dataset` used to apply to whole global batches, while
skipping the split op and prefetching each replica's batches straight to its GPU
(`InputOptions(experimental_fetch_to_device=True)`), so host→device copies overlap compute.
`deterministic=True` preserves the exact batch order of the index stream, so parallelism
changes throughput only — epoch composition and ordering (and therefore the seeding
contract below) are byte-identical to the previous implementations. Randomness lives at the
epoch level (train indices reshuffled per pass); within a batch, indices are sorted for
memmap read locality (the model is order-invariant within a batch).

The train/val split is **stratified** over the four signal types (generation lays labels out
contiguously per chunk, so a positional split would skew val), then trimmed to exact multiples
of `effective_batch_size` (train) and the global val batch size. With `shuffle=False`
(used by RF training) the yield order is pinned to the returned `train_indices`/`val_indices`
— the alignment contract that lets encoded latents be matched back to labels.

### Gradient accumulation

Each training step accumulates `accumulation_steps = effective_batch_size /
(per_replica_batch_size × num_replicas)` micro-batch gradients before applying, giving an
effective batch of 7680 at defaults (chosen so it divides evenly on 4-, 5-, or 6-GPU hosts)
regardless of per-GPU memory. **Note:** 7680 is ~2.5× the previous 3072, so there are ~2.5×
fewer optimizer updates per epoch; LR-schedule behavior calibrated to the old cadence may
differ. On a fixed 4- or 6-GPU host you can pass `--effective-batch-size 3072` to restore the
old cadence (it stays valid there).

The whole optimizer step runs inside **one `tf.function`**
(`_train_epoch()` → `_build_accumulated_train_step()`): the K micro-batches accumulate into
per-replica `ON_READ` accumulator variables inside a `tf.range` loop (sequential graph loop —
bounded activation memory, which is what keeps peak VRAM at ~8.4 GB/GPU instead of the
~23 GB/GPU an unrolled K=12 loop measures, and what lets the 16 GB A4000 release host run it),
then ONE cross-replica reduction per variable, an in-graph NaN/Inf guard (a bad step skips the
apply so weights are never corrupted, then the Python caller raises exactly as before), a
global-norm clip at 1.0 with the pre-clip norm recorded per step (the `clipping_rate`
statistic), and one apply. The interpreter is re-entered once per optimizer step — the
previous loop re-entered per micro-batch and additionally ran one `strategy.reduce` per
variable per micro-batch plus per-variable eager NaN checks, which the #276 profiler traces
showed dominated the host-side wall. Validation is likewise one traced graph call per epoch
(`_build_val_loop`).

The divisibility preconditions (`effective_batch_size % (per_replica × replicas) == 0`, sample
counts divisible by batch sizes, etc.) are validated up front by
`cli.py:collect_validation_errors` — see [`CONFIG_AND_CLI.md`](CONFIG_AND_CLI.md) for the
cross-replica constraint system and the fix proposer.

### Performance engineering (the #276 follow-up, July 2026)

The 2026-07 release-rehearsal runs showed the GPUs idle >90% of every epoch (profiler-verified;
`nvidia-smi`'s sampled "utilization" reads higher — see `benchmarks/parse_xplane_occupancy.py`).
Three successive host-side walls were identified and removed; the full measured evidence chain
lives in the follow-up section of [`benchmarks/README.md`](../benchmarks/README.md), and every
number below is from blpc3 (5× RTX PRO 6000, NGC 25.02).

1. **Python in the gather** — first a single generator thread doing the memmap gathers, then
   (post-#283) a `tf.numpy_function` gather whose map workers re-entered the interpreter and
   convoyed on the GIL with the DB writer / producer-relay threads (+38% idle turned into
   −11% under two competing Python threads). *Fix:* pure `tf.gather` over zero-copy dlpack
   tensor views of the `mmap_mode="c"` round arrays; index generators yield one epoch table
   per epoch, streamed by `.unbatch()`. Python touches the input path once per epoch.
2. **Python in the training loop** — per micro-batch: one interpreter re-entry, one
   `strategy.reduce` per variable (an all-reduce launch per variable per micro-batch), eager
   gradient sums, and per-variable NaN checks that forced device syncs. *Fix:* the
   accumulated-step graph described above (one re-entry and one reduction per variable per
   optimizer step).
3. **Per-epoch iterator lifecycle** — `iter(distributed_dataset)` costs ~9 s per call on a
   5-GPU MirroredStrategy (measured; stable across calls, it is construction cost, not
   tracing — trace counts were probed and stay flat), and the old loop paid it twice per
   epoch (train + val) while also discarding whatever the pipeline had prefetched across the
   boundary. *Fix:* iterators are created once per round in `train_round` and passed to every
   epoch; the infinite datasets make epoch boundaries purely step-counted, so batch
   composition is unchanged. A fresh-eyes audit then found the SAME disease in the
   latent-snapshot path (a fresh viz-dataset iterator plus a gc pass per capture: ~1.2 s of
   the ~1.5 s per-snapshot cost, at up to 6 captures per epoch at full scale) — fixed the
   same way (round-scoped viz iterator, `_distributed_encode(iterator=...)`), alongside
   batching the snapshot's ~3,840 per-row DB writes into one bulk call.

Design decisions worth knowing before touching this code:

- **`tf.range`, not an unrolled micro-batch loop.** Unrolling K=12 overlaps enough in-flight
  activations to peak at 23–26 GB/GPU — it does not fit the 16 GB A4000 release host. The
  `tf.while_loop` form peaks at ~8.4 GB and still pipelines (autograph's default
  `parallel_iterations=10`); at the step level it costs nothing (a fresh-eyes audit measured
  the production tf.range step FASTER than the unrolled single-GPU benchmark, 3,015 vs
  2,907 cad/s — the shipped configuration sits at ~85% of the measured 15,112 cad/s
  zero-communication bound, with the residual split ~7.4% MirroredStrategy lockstep +
  ~7.6% input h2d interference, both probed for further levers with null results; see
  `benchmarks/README.md`, "Corrected ceiling decomposition").
- **Zero-copy has an alignment gate.** TF CHECK-aborts (uncatchable SIGABRT, not an
  exception) on CPU tensors whose buffers are under 64-byte aligned; `_as_cpu_tensor` only
  dlpack-wraps 64-aligned writable arrays (`.npy` memmaps always qualify) and falls back to a
  copying `tf.convert_to_tensor` otherwise.
- **Avoid replica-context collective ops on blpc3.** `CollectiveReduceV2` (e.g. a
  replica-context `all_reduce`, or tf_keras' own aggregation when `apply_gradients` runs in
  replica context) aborts with an NCCL "unhandled cuda error" on the 5-GPU Blackwell host;
  the pipeline keeps all cross-replica communication on the `strategy.reduce` /
  cross-replica-apply path, which is proven there.
- **Same-seed results are deterministic but not bit-compatible** with the pre-follow-up
  implementation (gather backend and float summation order changed). The #49 contract —
  same seed ⇒ same split, same per-epoch batch order, byte-identical reruns — is preserved
  and pinned by `test_train_datasets.py` / `test_train_accumulation.py` /
  `test_train_distribution.py` (the last one pins the cross-replica accumulator semantics at
  2 CPU replicas, where a silent gradient mis-scale would otherwise hide).

End-to-end effect (5 GPUs, accumulation 12): optimizer-step throughput 1,453 → 12,317 cad/s
(8.5×), GPU occupancy 8.3% → 73.7%, the step loop is insensitive to the production DB
writer at full flood (−0.3%), and real-run training epochs went 48.5 → 5.8 s quiet /
56.5 → 10.9 s with generation overlapped (8.4× / 5.2×), validation 16.7 → 1.7 s. The full
A/B and the measured ladder live in `benchmarks/README.md`.

**The second pass (late July 2026)** attacked the walls left standing once training epochs got
fast, with the same byte-identity discipline:

1. **Data generation** — with training 8.5× faster, generation became the run's dominant wall
   (a killed production-scale blpc3 run measured ~6.2 h/round, GPUs at 0%, 32 workers at
   ~94.5% CPU / ~97% user-mode). Three producer-path fixes, all byte-identical and gated by
   `benchmarks/bench_datagen.py`'s per-array sha256 A/B: the per-injection `gc.collect()` in
   `new_cadence` is gone (~2.5M calls per round in TF-laden pool workers; measured ~23 ms per
   call against ~4.5 ms for the entire rest of the function), `create_true_double` draws both
   signals' geometry first and materializes setigen injections only for the accepted pair (at
   the measured p≈0.42 acceptance, ~41% of injections were computed and discarded), and the
   per-task memmap msync is one flush per array before the `.done` manifest (same durability
   contract). Measured on blpc3 (8192 samples × 3 arrays, 32 workers, TF preloaded):
   282.0 → 13.1 s (**21.5×**), checksums identical — projecting a production round from
   ~6.2 h to ~20 min on the same 32-core host (a projection, not a measured production
   round). Ladder + mechanisms in `benchmarks/README.md`.
2. **Injection-plot query windows** — `plot_injection_stats` issues ~165 round-scoped queries
   per call, but `idx_injection_stats_filter` leads with `(tag, timestamp)` and
   `round_number` is not in it, so the run-wide `[run-start, now]` window re-scanned the
   tag's entire row history per query (measured 10.5× slower at 12M rows).
   `Database.query_injection_stat_time_span` — one whole-partition MIN/MAX aggregate, a
   deliberate superset bound — now tightens the window to the plotted rounds' actual row
   span (±1 s); intersection can only narrow scans, never change a result set (see
   [`DATABASE.md`](DATABASE.md#query-api)).
3. **The UMAP GIF sweep** — the 24-combo sweep in `plot_latent_space_gif` ran strictly
   serially at ~95% single-core (~1.7–1.9 h per run) even after #278 parallelized frame
   rendering; whole combos now run across forkserver workers. First parallel measurement
   (reduced 60-frame shape, 24 workers on blpc3): ~93 min — 24 concurrent single-threaded
   UMAP fits/transforms contend for memory bandwidth, so the wall is well below the naive
   per-combo × 24 serial bound but far from core-count scaling; the production-scale number
   and the fit-vs-transform-vs-JIT attribution (plus whether a smaller worker cap beats 24
   under contention) are open follow-ups. Byte-identity pinned by test. Details in
   [the latent-GIF plot section](#latent_space_obscadence_nnn_mdm_taggif) below.
4. **GPU thread mode** — `gpu.gpu_thread_mode` (default `"gpu_private"`, also
   `"global"`/`"gpu_shared"`) and `gpu.gpu_thread_count` (default 2) set
   `TF_GPU_THREAD_MODE`/`TF_GPU_THREAD_COUNT` in `setup_gpu_strategy` before the GPU runtime
   initializes: dedicated per-GPU kernel-launch threads that tf.data host work cannot steal,
   aimed at the measured ~7.6% input h2d/scheduling interference (the one residual with no
   pinned null result). The flipped default is provisional pending the bench A/B on blpc3
   (validation in flight) — flip back to `"global"` if the step ladder regresses.

Two further levers landed **default-off behind an A/B gate**, because flipping either changes
numerics. The gate is a val-metric A/B (3 seeds × 2 arms): val AUC within max(2σ, 0.002),
losses and recalls within 2σ, active-dimension count within the controls' own seed
variation (the raw count flips 6–8 across control seeds at scaled shape — judge the per-dim
variance margins, not the count), and zero NaN-guard trips. The 2026-07 verdicts: **fp16
PASSED** (4 seeds; default flipped) and **bf16 FAILED** (7 seeds; a reproducible seed-13
pathology — see below). `"float32"` / `False` restore the historical numerics byte-for-byte:

- **`training.round_array_dtype`** (**`"float16"` default since 2026-07-29** — passed the
  gate: every fp16 seed's scores inside the 6-seed control spread, no calibration trips).
  `"float16"` halves the ~294.5 GB
  round footprint to ~147 GB — and with it the gather volume and the page-cache working set,
  the lever that keeps overlapped epochs at page-cache speed once two rounds no longer fit in
  RAM at full scale. Quantization is ≤ 2⁻¹² on the [0, 1] log-normed inputs; the gather map's
  existing `tf.cast` becomes the host-side upcast (the viz fancy-index path upcasts
  identically), so the training graph and loss math see float32 unchanged either way. Labels
  and lognorm sidecars stay float32; `.done` manifests record the dtypes and every
  reuse/resume path gates on them (legacy manifests read as float32). This fp16 economy is
  specific to the log-normed `[0, 1]` round arrays: the inference candidate **stamps** stay
  float32 (`candidate_figures.py`), since raw energy-detection amplitudes routinely exceed
  fp16's 65504 ceiling — fp16 was only ever safe for the round arrays, not the stamps.
- **`beta_vae.mixed_precision`** (`False` default — **kept off after failing the 7-seed
  gate**: six seeds clean, but bf16-seed-13 reproducibly degrades, recall .8432 / val AUC
  .9807 vs the .9449 / .9925 control floor, and was the only configuration to trip the
  ECE→calibrator gate — twice, across configs). `True` sets the keras `mixed_bfloat16`
  global policy before the model build, with fp32 islands pinned in `models/vae.py` — the
  z_mean/z_log_var heads, `Sampling`, and the decoder's sigmoid output — so everything
  reaching `compute_total_loss` stays fp32. bf16 needs no loss scaling; variables, Adam
  state, and the step's gradient/loss accumulators stay fp32. Saved `.keras` files carry the
  per-layer dtypes, so inference follows automatically. `bench_gpu.py --mixed-precision` is
  the Phase-0 throughput A/B.

Deferred with rationale (recorded in `benchmarks/README.md` so they are not blindly retried):
a direct-numpy injection bundle, pool thread-pinning, and fused moments — the 21.5× generation
result collapsed their absolute value. RF-dataset pre-generation on the producer and the
SHAP-stage overlap, originally deferred with them, have since landed (see the
[`rf_train` section](#random-forest-training-rf_train-stage) and the
[SHAP performance section](#shap-explainability-performance-cpu-multiprocessing-gpu-is-a-documented-alternative)).

### Adaptive learning rate

`_update_learning_rate()` tracks validation total loss: if it fails to improve by
`min_pct_improvement` (0.1 %) for `patience_threshold` (3) consecutive epochs, the LR is
scaled by `1 − reduction_factor` (×0.8), floored at `min_learning_rate` (1e-6). The LR resets
to `base_learning_rate` (1e-3) at each round start. Rule of thumb from the docstring: the LR
can only bottom out within a round if
`base_learning_rate · (1 − reduction_factor)^(epochs_per_round / patience_threshold)`
reaches `min_learning_rate`.

## Reproducibility

Runs are reproducible **out of the box**: one root seed — `config.reproducibility.seed`,
default **11** (#279 flipped this from the historical `None`) — drives every random stream in
*both* pipelines. Setting it to `None` restores the OS-entropy behavior (non-reproducible,
warned once per process).

- **`--seed`** (mirrors `config.reproducibility.seed`; `int | None`, must be `>= 0`; on
  **both** subcommands). Every consumer derives an independent stream from it: synthetic data
  generation (per-round worker-task seeds derived from `(seed, round_number)`, identical on the
  background-producer and the sequential in-process paths), the dataset split/trim/per-epoch
  train shuffles (`prepare_distributed_train_dataset`, one stream per round),
  latent-visualization batch selection and padding, plot subsampling (injection-bias figures,
  SHAP sample selection, RF learning-curve/decision-boundary points), every UMAP/KMeans
  `random_state`, the Random Forest (below), and the TensorFlow global RNG (fixing
  `HeNormal`/`GlorotNormal` weight init and the VAE `Sampling` layer) via
  `seeding.seed_tensorflow` — called by **both** pipeline constructors so training and
  inference can't drift, and again at each round boundary (sub-keyed by round number) and at
  the RF stage, so a resumed run reproduces an uninterrupted one (a single `__init__`-time
  `set_seed` is not resume-safe: skipping rounds shifts the stream position). Inference
  additionally re-seeds per cadence — see [`INFERENCE_PIPELINE.md`](INFERENCE_PIPELINE.md).

  > **Why `seed_tensorflow` also seeds Python's `random`.** `tf.random.set_seed()` alone does
  > **not** pin weight initialization on this stack: tf_keras's initializers build a
  > `backend.RandomGenerator(seed=None, rng_type="stateless")` whose `_create_seed()` falls
  > back to `random.randint(...)` on Python's *global* `random` module. Before this was fixed,
  > every VAE initialized from OS entropy regardless of `--seed`. The `Sampling` layer calls
  > `tf.random.normal` directly and was always covered — only initialization was affected.
  > **Do not replace this with `tf_keras.utils.set_random_seed()`**, the canonical Keras API:
  > it populates the thread-local `_SEED_GENERATOR`, after which `_create_seed()` calls
  > `randint(1, 1e9)` with a *float* bound that Python 3.12 rejects, and every subsequent
  > initializer raises `TypeError`. Verified on the NGC 2.17 image; guarded by a regression
  > test in `tests/unit/test_models.py`.
- **The Random Forest seed derives from the root** (`STREAM_RF`). `config.rf.seed` is now an
  explicit-override-only field (default `None`); the **deprecated** `--rf-seed` alias still
  sets it for existing scripts but logs a deprecation warning.
  `Config.resolved_rf_seed()` reports the value actually used. The RF *dataset* borrows the
  round-`0` `STREAM_DATASET` key while curriculum (beta-VAE) rounds are 1-based, so their
  streams never collide.
- **`--tf-deterministic-ops`** (`config.reproducibility.tf_deterministic_ops`, **ON by
  default** since #298; on both subcommands) forces deterministic TF/cuDNN kernels via
  `tf.config.experimental.enable_op_determinism()`. It costs some speed and is only
  meaningful alongside a seed. Opt out with `--no-tf-deterministic-ops` — without it, cuDNN
  autotune may pick different conv algorithms run to run, whose low-bit drift is enough to
  flip near-threshold inference candidates between otherwise identical runs (measured live).
  Likewise `--unseeded` is the explicit opt-out of the seeded default. Neither
  reproducibility field is ever layered from a saved `--config-path` (they are run-scoped,
  not model provenance), so disabling either is always a deliberate CLI act.
- **Approximate vs. bit-exact.** Seeding alone gives *approximate* run-to-run reproducibility;
  *bit-exact* GPU reproducibility additionally requires `--tf-deterministic-ops` plus identical
  hardware and software.

Stream derivation lives in [`seeding.py`](../src/aetherscan/seeding.py): `derive_rng(root_seed,
*stream_key)` builds an independent NumPy `Generator` per consumer from
`SeedSequence([root_seed, *stream_key])` — `derive_seed` is its int-valued sibling for APIs
that take an integer `random_state` (sklearn, umap, `tf.random.set_seed`) — so distinct keys
are statistically independent and each consumer's stream is stable regardless of what the
others draw. The deliberately *unseeded* sites (uuid4 temp names, content-keyed checksums,
per-PID worker init) are catalogued in the module docstring; don't "fix" them.

Both `seed` and `tf_deterministic_ops` are emitted by `Config.to_dict()["reproducibility"]`
(alongside a provenance-only `derived_rf_seed`), so they are part of the run-manifest config
fingerprint: a tag started before these fields existed — or under a different seed — cannot
resume across the change under the same `--save-tag`. The guard refuses the mismatch unless
you pass `--restart-tag` to start over. See [`CONFIG_AND_CLI.md`](CONFIG_AND_CLI.md) and
the [CLI Reference](../README.md#cli-reference) for commands that print the flag help.

## Checkpointing, the run manifest, and retries

### What gets saved when

| Artifact | When | Where |
| --- | --- | --- |
| `vae_{encoder,decoder}_round_XX.keras` | End of every round | `{model_path}/checkpoints/` |
| `random_forest_{tag}.joblib` (the winning variant) + `random_forest_{tag}_{variant}.joblib` (all 8 variants) + `rf_calibrator_{tag}.joblib` (only when calibration is kept) + `rf_eval_artifacts_{tag}.joblib` | End of `rf_train` | `{model_path}/` |
| `vae_{encoder,decoder}_{tag}.keras` + `random_forest_{tag}.joblib` (if an in-memory forest needs to be saved) | `final_save`, after `rf_train` and before `rf_plots` | `{model_path}/` |
| `config_{tag}.json` (resolved config snapshot) | Published atomically by `final_save`, before `rf_plots` | `{output_path}/` |
| `run_state_{tag}.json` | Updated after tracked VAE pair saves and every stage/round transition | `{output_path}/` |

The RF forests are **self-describing** (#318): each is stamped at the fit site with
`aetherscan_latent_variant_` (the variant it was trained on) and `aetherscan_active_dims_` (the
run's active-dim set), so `random_forest_{tag}.joblib` and all 8 `random_forest_{tag}_{variant}.joblib`
sweep artifacts record their own representation. Inference reads these back in
`_check_rf_feature_layout` to reject a config↔weights mismatch the feature-count check alone cannot
see — the same-width variants (`z`/`z_mean`/`z_aug`) and, for `z_mean_logvar_active`, two
equal-length active-dim sets (see [`INFERENCE_PIPELINE.md`](INFERENCE_PIPELINE.md) and
[`MODELS.md`](MODELS.md)).

### The run-state manifest

[`run_state.py`](../src/aetherscan/run_state.py)`:TrainingRunState` persists (atomically,
`.tmp` → `os.replace`):

- `run_start_time` — wall clock of **attempt 1**. `TrainingPipeline.__init__` seeds
  `self.start_time` from it, so every DB query and plot spans the whole run, not just the
  current attempt (earlier attempts' epochs stay in the loss curves).
- `attempt` — incremented per pipeline rebuild.
- `config_fingerprint` / `run_config` — the result-affecting configuration hash and the
  configuration record. The record keeps complete training configuration sections and
  includes the compiled background identity for generator v2.
- `completed_rounds` — rounds whose checkpoint landed; the round loop resumes at
  `max(completed_rounds) + 1`, reloading `round_{k:02d}` weights from `checkpoints/` or
  a matching archive entry when the plan selects a round pair.
- `checkpoint_digests` — SHA-256 of both VAE files, stored as `encoder` and `decoder`
  under each `round_XX` key and under `final` for the run's final pair. The pipeline hashes
  the owned temporary files and records the digests after both files are published, before
  marking a round complete.
  A reset discards digests for dropped rounds and invalidated final weights.
- `stages_done` / `stages_failed` — drive the stage machine
  (`train.py:_execute_training_stages`).

On resume, `_init_run_state()` also calls
`db.mark_superseded(table, tag, round_ge=resume_round)` for `training_stats`,
`injection_stats`, and `latent_snapshots`: partial rows written by the dead attempt are
flagged so default queries (and therefore the plots) ignore them — otherwise re-run epochs
would appear twice and corrupt every curve. Rows from completed rounds stay live; they are
valid history. See [`DATABASE.md`](DATABASE.md) for the supersede mechanics.

`--load-dir checkpoints --load-tag round_XX` seeds a new run. On an in-process retry, the same
explicit options override the manifest, trim `completed_rounds` below the selected start round,
and clear `stages_done` so downstream stages re-run against the re-trained rounds. A full
`--load-tag {full-tag}` adopts that run's tag and always requires its own readable manifest,
even when final weights are on disk. When the resume plan selects the final pair, `--load-dir`
specifies where to load it from. The manifest may be unavailable because the run stopped
before the pipeline constructor wrote it, because the file is unreadable, or because it was
written on another host whose name is part of the filename. In those cases, start a new run
without `--load-tag` or supply a tag with a readable manifest on this host. The CLI takes the
tag's advisory lock before checking the manifest or opening the log. A live run holds the tag
in every stage and across retries, and startup refuses a second start even with `--restart-tag`.
On a local file system, forked children can keep the lock after the main process exits. Spawned
children and those started by exec do not inherit it. A file system without `flock` support
allows startup with a warning, so a second start can use the same tag. If the log already has
content, the relaunch appends a continuation line with the time and the new process's PID before
startup messages.

Before validation, a full-tag training relaunch takes omitted `--generator`, `--background-dir`,
`--normalization`, and `--injection-spec` from the manifest. The launch uses the current
version of the normalization transform and compares it with the recorded version. The resolved
injection spec is in the manifest, so its original JSON file is optional on relaunch.
Explicit options take precedence. Other settings come from the current configuration and
command line.

Training compares the same settings used for the fingerprint, including the v2 compiled
background identity. The comparison omits the background directory path, retry knobs,
runtime-only sections, inactive v2 settings, and legacy normalization settings. The fingerprint
uses the startup defaults for the four RF sweep outputs, so recording those outputs during
training does not interrupt an in-process retry. The SHAP budget is excluded from the fingerprint.
With a stored configuration, a relaunch logs and allows differences in the GPU memory limit, NCCL
pack count, async allocator, GPU thread mode and count, round-data directory and retention,
generation mode (`overlap_data_generation`), latent GIF frame duration
(`latent_viz_gif_duration_ms`), SHAP summary and interaction sample caps, and SHAP dependence
panel count.

The generation mode may change because both modes write the same bytes, and tests pin it. For
the legacy generator, a round requested through the producer's own code is compared with the
in-process call (a VAE round and the RF dataset, without a pool, the producer's arguments taken
from the method the training loop itself uses), and a spawned producer with a worker pool is
compared with in-process generation. For v2, a spawned producer is compared with a direct call
of the generator (a VAE round and the RF dataset), and the bytes are the same across worker
counts.

The GIF frame duration is read only when a GIF is encoded. A completed `vae_plots` stage is
skipped. A pending stage uses the current duration for every GIF it renders, with fresh
temporary frames. The duration does not enter the saved UMAP fits.

A manifest that holds only the hash of its configuration (it predates the record, or the
record is damaged) requires an exact match of every setting, the runtime-only ones included,
and cannot name the one that differs. The replica count still has to match. Training also
compares the following settings.

| Training settings | Why they must match |
| --- | --- |
| `latent_viz_num_cadences_per_type` | Selects the cadences captured in `latent_snapshots`. |
| `latent_viz_step_interval` | Sets how often rounds write `latent_snapshots`. |
| `plot_injection_subsampling_count` | Sets the per-round injection scatter plot sample count. |
| `plot_injection_outlier_percentile` | Sets the per-round injection scatter plot threshold. |
| `latent_traversal_every_round` | Controls whether each remaining round plots traversal. |
| `latent_traversal_num_steps` | Sets the per-round traversal step count. |
| `latent_traversal_max_sigma` | Sets the per-round traversal range. |
| `latent_viz_gif_max_frames` | Selects the snapshots used to fit saved UMAP models. |
| `latent_viz_umap_fit_max_samples` | Caps the samples used to fit saved UMAP models. |
| `latent_viz_umap_n_neighbors` | Selects saved UMAP model files by neighbor count. |
| `latent_viz_umap_min_dist` | Selects saved UMAP model files by minimum distance. |

The RF decision-boundary plot and inference latent projection load those saved UMAP models.
Other mismatches refuse the relaunch and list the differing settings with their recorded and current
values.
The refusal preserves the manifest, training rows, checkpoints, plots, and round data.
A manifest with a missing or damaged configuration record still requires an exact hash match.
The next matching relaunch fills in its configuration record.

Repeat the recorded options to resume, use a new `--save-tag` without the old `--load-tag`,
or pass `--restart-tag` with a full `--load-tag` to start over under the adopted tag.
A matching configuration resumes even with `--restart-tag`. With a mismatch, the restart
warns that it will overwrite the earlier attempt's outputs. It archives the tag's encoder,
decoder, forests, RF evaluation artifacts, calibrator, saved UMAP models, and saved config in
`{model_path}/archive/{display_tag}_{integer_run_start_time}/`. It moves the RF evaluation
artifacts first, then the config, then the models. This order breaks the verified set before
removing the config and removes the config before moving the forest. It then supersedes all prior
rows for the tag in the three training tables above and writes the new manifest at attempt 1.
If the launch stops during archiving, repeat the same command to complete the archive.
`--force-tag` overrides tag collision guards, including the Hub guard for `--hf-upload`. A
restart that also uploads needs both options when the tag already exists on the Hub: the Hub
guard runs at start-up whatever else is given, and stops the launch before the pipeline is
built.
After checking the configuration and choosing a weight source, the constructor checks for a
stale round-data producer, flags stale training rows on resume, and records the attempt in
the manifest before loading any weights.

An explicit checkpoint reset of an existing tag occurs only on an in-process retry of a launch
seeded with explicit checkpoint options. The retry archives the same files before loading the
checkpoint. Its archive name includes the manifest attempt number. A new manifest also archives any
earlier files for its tag in `{model_path}/archive/{display_tag}_{integer_run_start_time}_earlier_run/`.
The pipeline creates no archive for a tag with no earlier files.

The local tag guard treats a run as unfinished when any of `vae_rounds`, `vae_plots`,
`rf_train`, `final_save`, or `rf_plots` is incomplete, when upload is enabled for the
relaunch and `hf_upload` is incomplete, or when any stage has a pending failure.
An interrupted `rf_plots` stage can therefore resume with the models and config already
saved. The relaunch runs the remaining diagnostics, then optional upload. A manifest from
the old order with `rf_plots` done and `final_save` pending skips the plots and saves the
final artifacts. With upload disabled, an interrupted upload alone leaves the run complete
for the local tag guard. If a previous upload failed, relaunching with upload disabled
clears that pending failure when the pipeline reaches the upload stage.

The RF set contains `random_forest_{tag}.joblib`, `rf_calibrator_{tag}.joblib` when
calibration is active, and `rf_eval_artifacts_{tag}.joblib`. The eval file commits the set.
Before replacing the set, training persists the invalidation of `final_save`, `rf_plots`, and
`hf_upload` in the manifest, then removes the old config. It removes the old eval file,
atomically publishes the forest, and atomically publishes the kept calibrator or removes an
earlier one. It publishes the eval file atomically last, with SHA-256 digests of the forest
and any kept calibrator. It keeps the `rf_train` completion mark so a relaunch can attempt
reload. The sweep publishes each per-variant forest atomically.

An unfinished run can reuse the forest when the eval file loads and its digests match. The
pipeline restores the recorded feature and calibration settings. Legacy eval files without a
forest digest are accepted with a warning if calibration is inactive or the calibrator loads
as a dictionary with `method` and `model` keys. The method must be `isotonic` or `sigmoid`
and must match any method recorded in the eval file. The fitted model must map the probe
input `0.5` to one finite probability in `[0, 1]`.
When reload fails on an unfinished run with no preloaded forest or with its own forest preloaded,
the pipeline trains again. A missing forest also permits retraining. If a finished run's forest
exists but cannot be loaded, the pipeline refuses to replace it.

When a finished run's eval file is missing or unreadable, a relaunch loads the forest from disk
if needed and keeps it with its on-disk digest. When the saved config requires calibration, the
relaunch checks that the calibrator loads as a dictionary with `method` and `model` keys.
The same method and probability-mapping checks apply, using the method recorded in the saved
config when present. The relaunch then restores the sweep outcome. If a later read succeeds,
RF plots can use an eval file whose recorded forest digest matches the kept forest. The plot loader
checks the recorded digest against the retained digest and caches the refusal for later plots
if they differ. SHAP uses the kept file. When SHAP recomputes without a remembered digest for
the tag, it publishes the forest through the model's atomic save. If a readable forest's
SHA-256 digest differs from the eval file's record at reload, remove the eval file to keep the
forest without its RF plots. If a required calibrator is missing, unreadable, has the wrong
structure or method, or has a different digest, restore the calibrator that belongs to the forest.
Restore an unreadable forest or a missing or unreadable saved config when the refusal names
that file. To replace a finished model after a refusal, start a new run without
`--load-tag`, `--load-dir`, `--start-round` or
`--restart-tag`. A refusal stops the relaunch before final save, RF plots, or Hub upload.

`final_save` saves the encoder and decoder to owned `.tmp.keras` files in the destination
directory. After both saves succeed, it replaces each file atomically. A stop between the
replacements can leave a new encoder beside the previous decoder, with both files complete.
A stop before recording the digests can also leave the manifest behind the published files.
Either case can fail verification. A pending `final_save` writes both files again after any
successful load. The stage also publishes the config atomically and records completion after
publishing its outputs. Round checkpoints use the same model save and are recorded as complete
only after it succeeds.
`final_save` skips the forest write when the file matches the remembered digest and publishes it
atomically otherwise. Hub upload takes the calibrator when the saved config records active
calibration.

On a full-tag relaunch, a manifest with an unfinished VAE stage and no
completed rounds restarts training at round 1 with fresh weights under the same tag.
`--start-round` has no effect in this case. Otherwise the plan selects the final pair when
both files exist in the model root, or uses the last completed round number in the manifest to
select a pair from the shared `checkpoints/` directory. If the planned final pair fails to load
from an explicit `--load-dir`, drop `--load-dir` to load the pair in the model root.

Before loading a manifest-selected pair, the pipeline compares both files with its recorded
digests. It also checks a recorded live round pair after reading it because another run can
replace either file between the first check and the read. Round checkpoints share `checkpoints/`
across runs under the same model path, so a different run may have replaced them. A round load
without a digest record warns once per attempt that ownership could not be verified. For a final
pair with no digest record, the pipeline logs at INFO. A record can be absent on older manifests
or after forest retraining invalidates `final_save`. The manifest loader keeps well-formed digest
entries and logs one warning with the number it dropped. If the entire record has an invalid
format, the loader ignores it and warns. Explicit seed files bypass digest verification.

An explicit checkpoint that is missing or unreadable stops a warm start or its in-process
retry on the attempt that cannot load it. The refusal names the requested checkpoint and
includes the archive location if the retry moved the tag's existing outputs. A missing round
seed at or above the start round may have been moved into `checkpoints/archive/` during the
first attempt's start-up.
A failed load leaves the launch configuration as it was. If a file could not be read and the
error was temporary, the same command can be repeated. Fresh launches and restarts that request
no weights start with fresh weights.

If a recorded live round pair is missing, cannot be read for the digest check, or does not match,
or if loading fails and the pair no longer verifies against its record, the pipeline searches
`checkpoints/archive/` in reverse order of directory names. Start-up archives use date and time in
their names, so the most recent of those comes first. The search also considers directories with
other names. The pipeline checks the archive copy against the recorded digests before and after
reading it. The warning names the archive directory. Loading from it leaves the live and archived
files in place. The usual start-up archiving then runs. If the search finds no matching pair or
cannot list the archive, the relaunch refuses and names the recorded round and expected paths. The
refusal reports any unreadable directories it skipped or the error that prevented listing the
archive. To resume the existing tag, restore both files with the recorded contents into a
directory of their own under `checkpoints/archive/`. To seed a new run from a trusted earlier
checkpoint, use `--load-dir checkpoints --load-tag round_XX`. To start fresh, launch without
`--load-tag`, `--load-dir`, `--start-round` and `--restart-tag`.

Each start-up with files to archive creates its own folder under `checkpoints/archive/`. If the
timestamp for that second is taken, archiving uses the first free suffix from `_01` to `_99` and
fails before moving or copying files if all 100 names are taken. An exclusive lock on
`checkpoints/` serialises its start-up archiving, and a start-up that has to wait logs
`Waiting for another start-up's archiving of {base_dir}` at INFO. If `flock` is unsupported,
as on NFS where a read-only directory descriptor cannot take an exclusive lock, every start-up
warns and concurrent archiving can interleave.

If a full-tag relaunch cannot verify or load the planned final pair in the model root and
`final_save` is pending, it can try the round number recorded in the manifest and checks the
fallback pair's digests when recorded. The same archive search applies to the fallback round. The
warning names the problem with the final pair and where the fallback was loaded from. The relaunch
refuses if there is no completed round or the fallback pair cannot be loaded. Final pairs are
looked for by tag in the model root. Once `final_save` is recorded as done, an unreadable or
mismatching planned final file stops the relaunch without replacing the saved models or config.
The attempt still counts in the manifest. Restore a trusted copy that matches the recorded digests
when present, or start a new run, launched without those four options.

A run seeded past the last VAE round with an explicit checkpoint can record the VAE stage as
done with zero completed rounds of its own. With a matching configuration and the run's own
final weights, a full-tag relaunch loads those weights and continues with the remaining stages.
If the run was interrupted before it wrote final weights, the full-tag relaunch refuses because
it cannot identify the original checkpoint. Start a new run with the same explicit checkpoint
options (`--load-dir checkpoints --load-tag round_XX`); the refusal leaves that checkpoint in
place. A run seeded before its last round and interrupted before its first completed round
is not told apart from an unseeded one: the manifest does not record the seed, so a full-tag
relaunch restarts it at round 1 with fresh weights under the same tag.

### Retry semantics

`main.py:train_command` retries up to `training.max_retries` times with
`training.retry_delay` between attempts. Each attempt rebuilds the `TrainingPipeline` from
scratch (no corrupted in-memory state survives); the manifest tells the new pipeline where to
resume. Background plates are loaded once in `train_command` and reused across attempts.
A resume refusal exits with status 1 on the first attempt.
The manifest is on disk, so the in-process retry loop resumes off it automatically; a
crash-and-relaunch resumes identically **only when re-invoked with `--load-tag {full-tag}`** (a
bare relaunch mints a fresh datetime tag and starts a new run).

SIGINT and SIGTERM unwind training to main-thread cleanup and exit with status 130 and 143,
respectively. The watchdog separately bounds unwind and cleanup. See
[`RUNTIME_SERVICES.md`](RUNTIME_SERVICES.md#signal-handling).

If the launch stops during the Hub upload, resume with the same command plus
`--load-tag {full-tag}`, keeping upload enabled. You can keep or omit the original
`--save-tag`. The pipeline skips the stages marked done in the manifest and runs the upload.
If the interrupted upload already created the tag on the Hub, also pass `--force-tag` to
move the Hub tag. The Hub guard requires it even when you omit `--save-tag`.

You can also publish a completed run for the first time by relaunching it with
`--load-tag {full-tag}` and `--hf-upload`. The manifest uses the same pending stage for
an interrupted upload and an upload that was never enabled. You can keep or omit
`--save-tag` on this relaunch.

Non-critical plot stages (`vae_plots`, `rf_plots`) never trigger a retry: each plot in the
group is attempted even if a sibling fails (`_run_plot_group`), failures are recorded in
`stages_failed`, and `train_command` exits **nonzero at the very end** if any recorded failure
never recovered — artifacts can be lost loudly, but a broken plot can't cost a
data-regeneration cycle. During `rf_plots`, SHAP workers use the verified forest's existing
file. On resume, unreadable SHAP caches are rebuilt when their inputs are available.

## Training plots — what each one shows

Per-round copies (tagged `round_XX`) land in `{output_path}/plots/training/{save_tag}/checkpoints/`;
the end-of-training set (tagged with the run tag) in `{output_path}/plots/training/{save_tag}/`. Every
figure is also
uploaded to the run's Slack thread. All of them query the DB with `start_time =
run_start_time`, so multi-attempt runs plot complete histories with superseded rows filtered
out.

### `beta_vae_loss_curves_{tag}.png`

Total loss (full-width top panel) plus reconstruction / KL / true-clustering /
false-clustering components (bottom row), train and val overlaid,
epochs on the x-axis with per-round SNR-range shading in the background. Since #277 the x-axis is the **real**
global-epoch position (`(round − 1) · epochs_per_round + epoch`, via `build_epoch_history`):
epochs with no committed row render as visible NaN gaps instead of silently shifting later
epochs left, and a failed pre-plot DB flush now **skips the figure** (raised as a
non-critical plot failure) rather than rendering a partial result set as if it were
complete. What to look for:

- Both curves trending down within each round; **val tracking train** (a widening gap =
  overfitting the current curriculum stage).
- Small upward steps at round boundaries are expected — the data gets harder; a *large*
  sustained jump means the curriculum narrowed too fast (`exponential_decay_rate` too
  negative).
- KL should settle to a moderate plateau: collapsing toward 0 means the posterior ignores the
  input (posterior collapse — see the [per-dimension diagnostics and
  playbook](#posterior_collapse_tagpng--the-collapse-playbook)); growing without bound means
  the latent space isn't regularizing.
- True/false clustering losses should decay and stay low; if `true_loss` dominates late
  rounds, the ON/OFF separation is failing on faint signals.
- Doubled/serrated series are the signature of stale rows from a failed attempt leaking in —
  they should never appear now that resumes mark old rows superseded; if you see them, check
  the `mark_superseded` warnings in the log.

### `beta_vae_training_stability_{tag}.png`

2×3 grid: gradient **clipping rate** across the top, gradient-norm mean/std/max across the
bottom, same SNR shading; same real-epoch axis / NaN-gap / skip-on-failed-flush contract as
the loss curves. What to look for: clipping rate near zero after the first epochs
(sustained clipping = LR too high for the stage); norm mean smooth and slowly decaying;
isolated max spikes are fine, but spikes that coincide with loss cliffs point at bad batches
or an injection bug. NaN/Inf gradients abort the epoch outright, so anything you see here was
at least finite.

### `posterior_collapse_{tag}.png` + the collapse playbook

Per-dimension KL diagnostics (#282), from the `kl_dim_NN` `training_stats` rows written each
epoch: a `latent_dim × global-epoch` **KL heatmap** (collapsing dims visibly go dark) over an
**active-units curve** (dims with KL > `training.posterior_collapse_kl_epsilon` per epoch,
with the `min_active_units_fraction` alarm line). Same flush-skip contract as the loss
curves. The plot is the offline view of the per-round `check_posterior_collapse()` guard,
which WARNs (reaching Slack, never failing the run) when the active fraction drops below
`training.min_active_units_fraction` or any dim's KL sits under epsilon for
`training.posterior_collapse_patience` consecutive epochs.

What to look for — and what to do about it:

- With `beta > 1` some pruning is **expected and even desirable**: 6–8 active dims of 8 is
  healthy; 1–2 is pathological (the VAE is ignoring its latent capacity and the RF has almost
  nothing to work with).
- Remedies, least → most intrusive: **KL warm-up** (anneal `beta` in from 0 over early
  epochs), **free bits** (exempt a per-dim KL floor from the loss), **lower `vae_beta`**,
  **shrink `latent_dim`** (if dims stay dead across remedies, the capacity was never needed).
- If the check *passes*, read it as evidence the `log_var`-carrying RF variants (below)
  deserve their weight — and confirm the active dims are actually discriminative via the
  SHAP summary plot (active-but-uninformative dims are possible).

### Injection-stats figures (from `plot_injection_stats`, 8 PNGs)

Bias/leakage analysis of the synthetic data itself, sourced from the `injection_stats` table
(intensity statistics captured at stage **A** = raw background, **B** = post-injection,
**C** = post-normalization; see [`PREPROCESSING.md`](PREPROCESSING.md)). Since #277 every
query is **round-scoped**: the per-round call passes its own `round_number`, and the
end-of-run call spans rounds `1..num_training_rounds` — so the background producer's
pre-generated next-round rows and the RF stage's sentinel round
(`num_training_rounds + 1`) can no longer bleed into the figures. Injection rows ride the
DB's bulk lane (which `flush()` deliberately does not cover), so before rendering the
function gates on `db.injection_backlog_rows(max_round=...)` and skips (non-critically)
while any row for the plotted rounds is still queued — never a partial result set:

| File | Contents | What to look for |
| --- | --- | --- |
| `injected_signal_characteristics_{tag}.png` | Distributions of realized SNR, drift rate, signal width, starting bin, slope, intercept for ETI vs RFI injections, plus background-index usage. | ETI and RFI parameter distributions should match (the classifier must not be able to tell them apart from injection parameters alone); background usage should be uniform. |
| `injection_stability_{tag}.png` | Per-round NaN/Inf sanitization rate per statistic + slope-clamping rate. | Both ≈ 0. A rising sanitization rate means numerically degenerate cadences; clamping spikes mean the drift-slope edge case is being hit unusually often. |
| `{signal_type}_global_intensity_distributions_{tag}.png` (×4) | 2×3 histograms of mean/median/std/MAD/skew/kurtosis at stages A/B/C for one signal type. | Stage C distributions should be near-identical **across** the four types — any statistic that separates the types at stage C is leakage the models could shortcut on instead of learning morphology. |
| `a_b_global_intensity_biases_{tag}.png` | A→B scatter (pre- vs post-injection) per statistic, colored by signal type, outliers always kept. | Points should hug the diagonal with a modest, SNR-consistent offset for injected classes. Big vertical excursions = injections that dominate the background (dynamic-range bug). |
| `final_global_intensity_biases_{tag}.png` | Stage-C box plots per statistic, compared across signal types. | Boxes should overlap heavily. Separated medians = the normalization didn't erase injection-strength cues. |

### `latent_space_{obs,cadence}_nn{n}_md{m}_{tag}.gif`

UMAP animations of latent-space evolution over training, one GIF per
(n_neighbors, min_dist) combination in the configured sweep, built from the
`latent_snapshots` table (the withheld viz batch is re-encoded every
`latent_viz_step_interval` steps):

- **obs-level**: each point is one observation's 8-dim latent, 8 classes (4 signal types ×
  ON/OFF) — the VAE's view.
- **cadence-level**: each point is a cadence's 48-dim concatenated latent, 4 classes — the
  RF's view.

When `--latent-viz-umap-fit-max-samples` is below the number of strata present in a fit
pool, the sampler takes one latent per stratum and logs a warning. If either fit pool has
fewer than four latents, the latent GIF stage is skipped with a warning.

What to look for: over the animation, true-class ON points should drift away from OFF/false
points (the clustering loss doing its job); by the final frames the cadence-level view should
show 4 separable — not necessarily linearly — clusters. Classes collapsing back together in
late rounds mean the faint-SNR curriculum is destroying earlier structure. The fitted UMAP
models are persisted (`umap_*.joblib`) and reused by the RF decision-boundary plot and by
inference's latent-projection figure.

The sweep is combo-parallel (the #278 follow-up): each (n_neighbors × min_dist ×
obs/cadence) combo — 18 at the current defaults (3 × 3 × 2; the sweep was 24 until
`n_neighbors=30` was dropped as redundant between 15 and 50) — is an independent UMAP fit
with its own derived `random_state` (sub-keyed `(level, nn, md)`, #279), reads the shared
inputs read-only (shipped to workers through one on-disk joblib bundle), and writes
distinct files — so
[`latent_gif.py`](../src/aetherscan/latent_gif.py)`:run_umap_gif_sweep` farms WHOLE combos
(fit + joblib persist + per-snapshot transforms + frame render + GIF assembly) to forkserver
workers (empty preload; BLAS-family thread pools pinned per the `shap_parallel.py` isolation
pattern — but deliberately NOT numba's or OMP's: UMAP grows numba's pool itself on large-N
paths and numba hard-errors past a capped launch, see `_sweep_worker_init`). At production
shape the serial tail is ~1.7–1.9 h (~95% single-core, even after #278 parallelized frame
rendering); the first parallel measurement, at a reduced 60-frame shape with 24 workers on
blpc3, is ~93 min (memory-bandwidth contention between concurrent single-threaded fits), so
no production-shape speedup can be quoted yet. Logging and Slack uploads stay in the parent
process, in the serial loop's order; byte-identity of the GIFs is pinned by a slow-marked unit test
comparing serial vs pooled output. This is disjoint from the #278-**rejected** within-fit
ideas: batching the per-snapshot `.transform()` calls and reusing a precomputed kNN graph
across the sweep remain rejected because they change how UMAP consumes its `random_state`
stream (per-snapshot transforms stay serial *within* each combo) — process isolation between
combos changes no stream at all.

### `latent_traversal_{signal_type}_{tag}.png` + `latent_traversal_spectra_{signal_type}_{tag}.png`

Decoder-based interpretation of the latent dimensions (`plot_latent_traversal`, helpers
`build_traversal_latents` / `compute_traversal_panels` / `unpreprocess_traversal_panels`).
For each signal type: the class-mean latent `z_t` (mean encoder `z_mean` over that type's ON
observations) is nudged one dimension at a time, `z_t + s·σ_d·e_d` for steps
`s ∈ linspace(−max_sigma, +max_sigma, num_steps)` (defaults 3.0, 7; `num_steps` validated odd
so the center column is the exact unperturbed decode), and decoded:

- The **waterfall grid** (`latent_dim × num_steps` panels, shared per-row color scale) shows
  what each dimension *does*: scan a row and watch the reconstruction morph.
- The **spectra figure** (per-dim time-integrated spectra, one line per step) makes
  brightness/width/position shifts quantitative at a glance.

What to look for: each row should vary one interpretable property (signal brightness, drift,
width, position...) — that's the disentanglement `beta` buys. Rows that do nothing are dead
dimensions (latent capacity to spare); rows that change everything at once suggest an
entangled space. Display inversion is an honest approximation (stated on the figure):
downsampling is undone by ×8 nearest-neighbor repetition, and the selected transform is inverted
where usable per-observation parameters were recorded at generation time (the `*_lognorm.npy`
sidecars). Under `observation_robust_log` a saturated decode is clamped to its row's brightest
unsaturated power, so a flat row can be a saturated decode and not a dead dimension (the
figure says so). Runs once at end of training (`vae_plots` stage); `--latent-traversal-every-round`
adds per-round copies. On a resumed run whose rounds all completed before the resume, the
in-memory viz batch never existed, so the plot skips with a warning.

### RF diagnostics (`rf_plots` stage, 10 PNGs)

All consume `rf_eval_artifacts_{tag}.joblib` (val features/labels/probas thresholded at the
**deployment** `classification_threshold`, not sklearn's 0.5 default); the five SHAP figures
share `rf_shap_values_{tag}.joblib` (computed once — on a background thread overlapped with
the five non-SHAP figures, see the next section — and cached). Since #282 the artifacts carry
the *winning variant's* features, both raw (`val_probas` — rank plots are
calibration-invariant) and deployment-scored (`val_probas_deployed`, calibrated when a
calibrator is active) probabilities, plus the sweep record (variant metrics, calibration
outcome, val partition indices).

| File | Contents | What to look for |
| --- | --- | --- |
| `rf_confusion_matrices_{tag}.png` | Binary (2×2) and per-subtype (4×2) confusion matrices at the deployment threshold. | With the default 0.99 threshold expect conservative behavior: near-zero false positives at the cost of true-class recall. Check the subtype panel for *which* true class carries the misses (usually `true_eti_rfi`). |
| `rf_classification_curves_{tag}.png` | ROC + AUC, PR + AP, confidence histograms (overall and per subtype). | AUC/AP near 1 on synthetic val is normal; the interesting part is the confidence histograms — a clean bimodal split means the threshold placement is easy, mass near the threshold means candidate counts will be sensitive to it. |
| `rf_shap_summary_{tag}.png` | Beeswarm of top features driving P(true). | Features are `obs{i}_z{d}` (observation × latent dim). ON-observation features (obs 0/2/4) should dominate — that's the physics. OFF features ranking high means the RF keys on OFF-source structure (leakage or RFI shortcuts). |
| `rf_shap_dependence_{tag}.png` | Dependence panels for the top-K features, colored by the strongest interacting feature. | Smooth monotone-ish trends = healthy; vertical striping = the RF memorizing discrete latent values. |
| `rf_shap_interactions_{tag}.png` | Pairwise interaction matrix (diagonal = main effects). | Strong off-diagonal ON×OFF blocks mean the forest genuinely compares ON against OFF within a cadence (good — that's the ABACAD logic); a purely diagonal matrix means per-observation features alone are being used. |
| `rf_shap_loss_monitoring_{tag}.png` | Per-sample log-loss histogram by class + per-feature loss-increasing/decreasing decomposition. | The high-loss tail is your inspection queue; any feature whose net contribution *increases* loss is actively harmful. |
| `rf_shap_explanation_clustering_{tag}.png` | UMAP of SHAP explanation vectors, colored by subtype, markers for correct/incorrect. | Errors concentrated in one explanation cluster = a single confusable mode (fixable with targeted data); errors scattered everywhere = noise-floor performance. |
| `rf_calibration_curve_{tag}.png` | Reliability diagram (quantile-binned) + Brier/ECE + probability histogram. | With a 0.99 threshold, calibration in the top bins is what matters: if the top-bin empirical frequency is well below its predicted probability, the threshold is less conservative than it looks. |
| `rf_oob_accuracy_curve_{tag}.png` (from `plot_rf_ensemble_accuracy_curve`) | Cumulative accuracy vs number of trees (val + train-subsample baseline), elbow annotated. Also persists the per-tree `ensemble_val_accuracy` series to `training_stats` (`model_name='rf'`, `epoch_number` = tree count) for the dashboard RF tab — so the DB series only lands when `rf_plots` succeeds. | Should saturate well before 1000 trees; if it's still climbing at the end, raise `rf.n_estimators`. |
| `rf_latent_decision_boundary_nn{n}_md{m}_{tag}.png` | RF P(true) contour over each persisted cadence-level UMAP plane, val points + 0.5 contour. The UMAP lives in the 48-dim `z_mean` space; wide #282 variants project their lead columns only, and grid features the inverse transform can't reconstruct (the uncertainty extras) are held at their training-set means — the boundary is then the slice through typical uncertainty (a stated approximation). | A coherent boundary separating the true classes; ragged islands = the forest partitioning noise. Depends on the UMAPs from `plot_latent_space_gif`, so `vae_plots` must have succeeded. |

### SHAP explainability performance (CPU multiprocessing; GPU is a documented alternative)

The five SHAP figures share `rf_shap_values_{tag}.joblib`, computed once by
`_compute_or_load_shap_values`. Both this cache and `rf_shap_clustering_{tag}.joblib` are
published atomically. If the values cache is unreadable, the pipeline logs a warning and
recomputes it when a trained RF is loaded. It raises an error if no trained RF is loaded.
If the clustering cache is unreadable, the pipeline warns and refits it from the summary
values. Both caches are **self-validating on load** (#359/#414):
the values cache passes shape/config checks *and* an `input_fingerprint` comparison — a sha256
of the train + eval matrices, labels, and the persisted RF artifact's bytes — so a leftover
cache from an older model or a changed val split recomputes with a warning instead of being
served. Degraded cases key on whether a recompute is possible: with a model in memory, a
pre-#414 cache or an unverifiable fingerprint triggers recomputation. When the pipeline has
verified a forest for this tag, recomputation requires the same on-disk bytes for the workers.
With no model loaded, best-effort warn-and-reuse keeps plots-only reruns rendering. The clustering
cache carries its own content fingerprint of the exact SHAP matrix it was fit on. Together the two
fingerprints close the coherently-stale-pair gap: a values+clustering pair that is internally
consistent but belongs to a previous model can no longer slip through as a matched set.
shap's TreeSHAP C extension is **single-threaded** (no OpenMP, no
`n_jobs`; the RF's own `n_jobs` does not apply — shap re-walks the trees itself), so on a 1000-tree
forest the step is dominated by the **interaction** pass and runs for hours-to-days if left serial
(measured ~183 s/sample on a depth-53 RF → ~76 h for 1500 interaction samples; the whole tail is
~95% interaction).

SHAP values are per-sample independent, so we **chunk the samples across all cores**
(`aetherscan.shap_parallel`, driven by `manager.n_processes` = `cpu_count()` by default): each worker
builds a *stock* `TreeExplainer` and explains its chunks, and the results are byte-identical to the
serial computation (measured ~40-45x on a 96-core node). This is the shipped path for all three
passes (summary, interaction, log-loss), and they share **one forkserver pool** (`shap_pool`): the
workers start, load the RF, and parse it into their explainers once per session instead of once per
pass (one cached explainer per pass family — plain for summary/interaction, interventional for
log-loss). With one worker, the same passes run in-process and check the deadline between chunks.
The scheduler keeps at most as many submitted chunks as workers, with up to eight samples per
chunk for summary and log-loss or one sample for interaction. TreeSHAP is exact and independent per
sample, so a complete pass produces the same values in validation-row order for any chunking.

`--shap-time-budget-minutes` defaults to 60 minutes for all three passes. Use 0 to disable the
limit. The clock starts when the summary pass begins, before the first chunk is submitted. The
forest file check or write, the input fingerprint, and the expected-value explainer run before
the budget starts. The pool shuts down and the cache is written after the last pass. Pool workers
start with the first submissions, so loading the forest in those workers and building their
explainers count against the budget. In-process mode loads the
forest when the shared session opens, then builds its explainers during the passes. Summary,
interaction, and log-loss may submit work until one third, two thirds, and all of the budget has
elapsed, respectively. Time saved by one pass is available to the next. Every pass submits its
first chunk per worker even if its deadline has already passed. After the first wave, the
scheduler stops submitting at the deadline and keeps the results of every submitted chunk. The
first wave runs in parallel, so each pass can extend past its deadline by up to one chunk per
worker (plus any worker startup in progress), and a pass that starts after its deadline still
runs its first wave: the stage can end later than the budget by up to one chunk time per pass. A
budget reduces the sample count while allowing the SHAP stage to complete. A cut pass holds at
least eight summary rows, one interaction row, or eight log-loss rows, respectively. The log
reports the starting sample and chunk counts, progress at five-minute intervals, and the held
count, elapsed time, and rate at the end. An incomplete pass ends with a warning.

The three original draws for summary rows, interaction rows, and background rows are preserved.
Each validation draw is submitted in a seeded random order, then kept values are sorted by
validation row. A cut pass holds every sample whose chunk was submitted in the first wave or
before its deadline: a prefix of that random order. Whether a chunk is submitted in time depends
on the chunks ahead of it and not on its own cost, so every drawn sample has the same chance of
being held, whatever the spread of costs. This is why the scheduler keeps the chunks in flight:
keeping only the chunks that had finished would favour cheap samples. One run's held set is
still not an exactly uniform draw, because the number held depends on the costs: a run that
holds only a few chunks per worker leans toward slow samples. A count chosen from a probe would
not bound the time when the node's load changes.

Costs do differ, and with the class. On a 1,000-tree forest with 1.5 million nodes and 48
features, one process took 0.47 s per summary sample, 38 s per interaction sample and 1.2 s per
log-loss sample, with coefficients of variation of 0.09, 0.13 and 0.29, and false samples cost
up to 30% more than true ones. A forest six times larger (8.9 million nodes) took 4.2 s, 354 s
and 5.4 s: its 1,500 interaction samples alone are about 150 CPU-hours. Simulated with the
spreads measured on the first forest and 32 or 96 workers, the mean cost of one run's held
samples stays within 0.05% of the population's and the class share within 0.13 points, both at
the noise level of the simulation. The lean shows only far from there: with one worker holding
two to three chunks and a coefficient of variation of 1, the mean cost of the held samples is
4.6% high; with four workers and about one and a half chunks each, 1.5%. Keeping only the
finished chunks instead lowers it at 32 workers and that spread: by about 5% when 60% of the
samples are held, and by more for a deeper cut.

The cache records the budget and each pass's requested count, held count, elapsed seconds, and
whether it was cut. Log-loss has its own validation indices and records when a decomposition
failure left a zero-filled fallback. The figures show the number of samples held and, for a cut
pass, the requested count and the time limit. The log-loss figure labels a zero-filled fallback.

A full-tag relaunch repeats pending RF plots. When a cache matches the inputs, shapes, and
requested counts, a cut result is recomputed if the new budget allows more time and an RF is
loaded. A budget of 0 allows unlimited time. Otherwise the cache is reused, and the log names
the cut passes, their held and requested counts, and their recorded budget. A plots-only rerun
warns if a larger budget would call for recomputation. Whichever of these lines is logged for a
verified cache (the reuse, the warning that a larger budget cannot be used without a loaded
forest, or the warning that announces a recompute) also says when the cached log-loss pass is
the zero fallback of a failed decomposition; a cache reused unverified, with nothing to check
it against, logs its own warning instead. Delete `rf_shap_values_{tag}.joblib` from the model
directory to force recomputation with the same budget. A completed RF plot stage is skipped.

The whole computation also **overlaps the non-SHAP diagnostics**: `plot_rf_diagnostics` runs
`_compute_or_load_shap_values` on a background thread (which mostly blocks on the worker pool, so
the GIL stays free for main-thread matplotlib) while the five non-SHAP figures render, then joins
before the five SHAP figures — saving ~min(SHAP time, non-SHAP plot time) of wall clock. Failure
semantics are unchanged: every figure is still attempted and recorded individually, and a failed
SHAP computation marks exactly the five SHAP figures failed while the non-SHAP figures are
unaffected. The thread records whatever ends the computation, a stop request or an interrupt
handed back by a pool worker included, and nothing is raised out of the thread itself: after
the join the main thread raises the stop request if the run is stopping, and fails the five
SHAP figures with the recorded error otherwise.

#### GPU is faster on interaction, but we don't use it — here's why, and how to switch

shap's `GPUTreeExplainer` (GPUTreeShap) runs each pass in ~seconds regardless of sample count (~1000x
on interaction). We benchmarked it on both clusters; it works and is **correct** for the summary and
interaction passes (`np.allclose` vs CPU). We still ship CPU multiprocessing, because the GPU route
buys only a few minutes at the very end of a multi-day/-week run in exchange for maintaining an extra
CUDA + from-source dependency on an experimental shap code path:

- **Not in the stock wheel.** `GPUTreeExplainer` needs a `_cext_gpu` CUDA extension that exists only
  if shap is built from source with `SHAP_ENABLE_CUDA=1` + a CUDA toolkit — a bespoke build baked into
  the container/conda and re-verified on every container/shap/CUDA bump.
- **Hard depth limit (fixed lane overflow).** GPUTreeShap maps one path element per CUDA warp *lane*
  (`warpSize == 32`, fixed on every NVIDIA arch), so an over-long root-to-leaf path overflows and the
  kernel aborts (`Tree depth must be < 32`, core dump). Precisely, it caps the number of **distinct
  features per root-to-leaf path at ≤ 31** (paths are de-duplicated by feature before the length
  check), so `max_depth ≤ 31` is a *sufficient*, guaranteed-safe setting; a deeper forest can still
  run if no path uses > 31 features, but that is not guaranteed. It is **not** fixable by a different
  build.
- **Log-loss is broken on GPU.** The interventional `model_output="log_loss"` path silently returns
  raw-margin numbers (the GPU kernel drops the output-transform pointer — shap #4270/#3936/#1726,
  unfixed as of the 0.46 line; re-verify against the pinned 0.49.x before relying on the GPU path) and fails the additivity axiom, so log-loss would have to stay on CPU anyway.

**To switch to GPU later** (if interaction runtime ever becomes the bottleneck): (1) cap the RF at
`max_depth = 31` in `RandomForestConfig` and confirm val-AUC is unaffected with an A/B; (2) bake a
CUDA-built shap into `aetherscan.def` / `environment.yml`
(`SHAP_ENABLE_CUDA=1 CUDA_PATH=/usr/local/cuda pip install --no-binary shap shap==<pinned>`);
(3) route **summary + interaction** through `shap.explainers.GPUTree`, keeping **log-loss** on the CPU
multiprocessing path; (4) CPU-validate the GPU output with `np.allclose` before trusting it.

**On the depth cap:** we keep `max_depth` **unbounded** (its sklearn default; not set in
`RandomForestConfig`) — the `< 32` limit only matters *if* we adopt GPU SHAP. A cap would be low-risk
in practice: the Beta-VAE's objective is to make the classes separable in latent space, so a
well-trained VAE yields simple decision boundaries and naturally shallow trees, and the cap then just
acts as a mild regularizer aligned with the upstream objective. It could bite an **undertrained** VAE
(muddy latents → deep trees) or a future extension to more complex signal morphologies whose latents
genuinely need deeper trees for accuracy — which the val-AUC A/B in step (1) would catch.

### `resource_utilization_{tag}.png`

Written by the resource monitor at shutdown, not by `train.py` — see
[`RUNTIME_SERVICES.md`](RUNTIME_SERVICES.md). Read it alongside the log timeline: data
generation shows as CPU-saturated plateaus, epochs as GPU-utilization bands, and (with
overlap enabled) the two should visibly coincide from round 2 onward.

## Random Forest training (`rf_train` stage)

`train_random_forest()` consumes a fresh dataset (`num_samples_rf`, default 99 840; SNR range
= `initial_snr_range` — the wide range, so the RF sees the full difficulty spectrum) at
`round_data/{tag}/rf/`, built with the same memmap machinery. With overlap enabled the
background producer **pre-generates it while the last beta-VAE round trains** (queued from
`train_round`, awaited and validated here, after which the producer shuts down); on a
producer error or with no producer (overlap disabled, or a resumed run entering `rf_train`
directly — startup cleanup deletes any stale `rf/` dir) the stage generates it in-process,
exactly as before. Both paths pass the same `num_training_rounds + 1` sentinel `round_num`
and root seed, so the arrays — and the sentinel-tagged `injection_stats` rows — are
identical either way. One span-attribution consequence: the producer-side generation is
recorded as `train.rf.data_generation` (`source: producer`) but its wall time overlaps the
last round's training (during `vae_rounds`), so it no longer nests chronologically inside
the `train.rf` umbrella span the way the in-process (`source: in-process`) span does.
The stage reuses `prepare_distributed_train_dataset(shuffle=False)` and encodes train and
val cadences through the (frozen) encoder with `_distributed_encode` — note the
`train_steps × accumulation_steps` step-count correction, guarded by an exact-count assertion.
Since #282 the encode keeps **all three** encoder outputs (`z_mean`, `z_log_var`, `z` — the
posterior parameters used to be computed and thrown away here), which makes the
representation sweep below free on the GPU side. A `check_encoder_trained()`
heuristic (weight-std deviation from initializer expectations) guards against accidentally
encoding with untrained weights and falls back to loading the newest checkpoint.

### The latent-representation sweep (#282)

The RF historically consumed the stochastic sampled `z`; nobody had ever tested whether that
is the best representation. `train_random_forest()` now trains **all 8 variants** of the
catalogue in [`latent_variants.py`](../src/aetherscan/latent_variants.py) (see
[`MODELS.md`](MODELS.md) for the table) on the same generated data and split, and picks the
winner empirically:

1. **Active units** are measured first (Burda et al.: dims whose `z_mean` variance exceeds
   `rf.active_units_threshold`) — they gate the `z_mean_logvar_active` variant and size any
   collapse problem retroactively.
2. **The val split is partitioned** (seeded) into *selection* / *calibration* / *test* via
   `rf.val_selection_fraction` / `rf.val_calibration_fraction` (remainder = test). Release
   metrics are reported on the held-out test split — best-of-8 on the selection split alone
   would be optimistically biased.
3. **Every variant is fit and evaluated under its deterministic inference-time form**
   (`z_mean` in the lead feature slot — for the `z`/`z_aug` variants that is deliberately the
   deployed configuration, not the training one) and saved as
   `random_forest_{tag}_{variant}.joblib`.
4. **Selection**: the primary metric is recall at `rf.selection_max_fpr` on the selection
   split (AUC averages over operating points the pipeline never uses). The best variant must
   beat every *simpler* (fewer-feature) variant by more than a bootstrap CI of the recall
   difference (`rf.selection_bootstrap_rounds`), else the simpler variant wins the tie —
   `select_winner()`'s minimum-margin rule. The comparison this rule ran is charted per run in
   [the variant-selection plot](#the-variant-selection-plot-latent_variant_selection_tagpng).
5. **The winner becomes THE model** — canonical `random_forest_{tag}.joblib` filename, HF
   upload, and release tagging all pick it up unchanged — and the sweep outcome is recorded
   on the config (`rf.latent_variant`, `rf.active_dims`) so `config_{tag}.json` tells
   inference exactly how to rebuild features. A relaunch that verifies the saved set restores
   these fields from the eval artifacts.
6. **ECE-gated calibration**: the winner's ECE is measured on the calibration split; only
   when it exceeds `rf.max_ece` is a calibrator fit (isotonic with ≥
   `rf.calibration_min_isotonic` rows, else sigmoid/Platt — isotonic overfits small sets),
   and it is **kept only if** it improves ECE without worsening Brier on the held-out test
   split. A kept calibrator is persisted as `rf_calibrator_{tag}.joblib` and recorded as
   `rf.calibration_active` / `rf.calibration_method`; inference applies it identically
   (an unapplied calibrator would be a silent train/serve mismatch).
7. **Screening-threshold validation**: `check_screening_threshold()` replays the two-pass
   inference cascade on the test split and WARNs (advisory, like `check_val_auc_floor`) if it
   loses more than `rf.screen_recall_tolerance` recall versus MC-scoring *everything* at the
   science threshold — anything pass 1 rejects never gets a second look, so the screen must
   be demonstrably safe before a science run. The log also reports the largest zero-loss
   screening threshold on that split. See [`INFERENCE_PIPELINE.md`](INFERENCE_PIPELINE.md)
   for the cascade itself.

At the tail of the stage, `train_random_forest()` also persists scalar RF eval metrics
(accuracy, ROC-AUC, average precision, Brier score, per-sub-type accuracies, binary +
sub-type × prediction confusion cell counts, val P(true) quantiles) to `training_stats`
under `model_name='rf'` via the pure (TF-free) helper
[`compute_rf_eval_metrics()`](../src/aetherscan/rf_metrics.py); the deployment
`inference.classification_threshold` used to derive `val_accuracy` is written alongside as
its own `classification_threshold` row, and since #282 so are the held-out test metrics
(`test_*`), the screening-validation numbers (`screen_*`), the active-unit count, and the
per-variant selection metrics (`variant_{name}_{metric}`). `plot_rf_ensemble_accuracy_curve()` (in the
downstream `rf_plots` stage) then writes the per-tree `ensemble_val_accuracy` series
(`epoch_number` = tree count) so the dashboard's RF tab is live end-to-end. The ensemble
curve keeps its pre-existing hard-coded 0.5 threshold (the dashboard shows a caption to
disambiguate it from the deployment-threshold scalar). Metric persistence is best-effort:
an sklearn edge case (e.g. a single-class val split) logs a warning and never fails the
training run.

### The variant-selection plot (`latent_variant_selection_{tag}.png`)

The sweep's outcome used to surface only as a log line plus `training_stats` scalars, which
made "why did the pipeline deploy *this* representation?" an archaeology exercise.
`plot_rf_latent_variant_selection()` renders it instead, to
`plots/training/{tag}/latent_variant_selection_{tag}.png`:

| Panel | Contents | What to look for |
| --- | --- | --- |
| Recall@`rf.selection_max_fpr` bars | Every swept variant on the selection split, ordered simple → complex down the y-axis (`VARIANT_ORDER`), winner highlighted and tagged `★ winner`, x-axis auto-zoomed to the spread. When the minimum-margin tie-break passed over a *higher*-recall variant, a shaded band spans the winner's recall up to that best recall. | The band is the point: it's the recall the pipeline deliberately traded for a simpler representation because the difference didn't clear bootstrap noise. A wide band on a run where the margin barely failed is the flag to re-check `rf.selection_bootstrap_rounds` or grow the selection split. |
| ROC-AUC / Brier / ECE / feature count | The same variants on the secondary metrics, feature count being the complexity axis the tie-break trades against. | A winner that's mid-pack on AUC is normal (selection optimizes recall at the deployed FPR, not averaged operating points); a winner with a visibly worse ECE is the one to watch — it raises the odds that step 6's ECE gate fits a calibrator. |

Unlike the ten diagnostics catalogued under [RF diagnostics](#rf-diagnostics-rf_plots-stage-10-pngs),
this figure is rendered **inline in `rf_train`, not `rf_plots`**: it reads the in-memory
`variant_metrics` the sweep just computed, so it needs no DB round-trip and no
`rf_eval_artifacts_{tag}.joblib`. Rendering is best-effort — a failure warns and the run
continues — and it never touches the selection numerics. See
[`MODELS.md`](MODELS.md#latent-representation-variants-282) for the variant catalogue itself.

## Configuration quick reference

Training-specific fields live on `TrainingConfig`
([`config.py`](../src/aetherscan/config.py)); flag routing and validation are documented in
[`CONFIG_AND_CLI.md`](CONFIG_AND_CLI.md). The load-bearing groups:

| Group | Fields |
| --- | --- |
| Scale | `num_training_rounds`, `epochs_per_round`, `num_samples_beta_vae`, `num_samples_rf`, `train_val_split` |
| Posterior-collapse guard | `posterior_collapse_kl_epsilon`, `min_active_units_fraction`, `posterior_collapse_patience` |
| Batching | `per_replica_batch_size`, `effective_batch_size`, `per_replica_val_batch_size` |
| Round data | `round_data_dir`, `overlap_data_generation`, `keep_round_data`, `signal_injection_chunk_size`, `data_gen_task_size`, `round_array_dtype` (A/B-gated) |
| Curriculum | `snr_base`, `initial_snr_range`, `final_snr_range`, `curriculum_schedule`, `exponential_decay_rate`, `step_easy_rounds`, `step_hard_rounds` |
| Adaptive LR | `base_learning_rate`, `min_learning_rate`, `min_pct_improvement`, `patience_threshold`, `reduction_factor` |
| Latent viz / traversal | `latent_viz_*`, `latent_traversal_every_round`, `latent_traversal_num_steps`, `latent_traversal_max_sigma` |
| RF plots | `shap_max_samples_*`, `shap_top_k_features_dependence`, `rf_decision_boundary_*` |
| Fault tolerance | `max_retries`, `retry_delay` |
