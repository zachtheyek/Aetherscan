# Known Issues

This document lists known issues, limitations, and workarounds in Aetherscan.

## Reporting New Issues

If you encounter an issue not listed here:

1. Check [GitHub Discussions](https://github.com/zachtheyek/Aetherscan/discussions) for existing reports
2. If new, open a discussion with:
   - Clear description of the problem
   - Steps to reproduce
   - System information (use `utils/get_system_info.sh` and append outputs as attachments)
   - Relevant log outputs
   - Configuration used

See [`CONTRIBUTING.md`](/CONTRIBUTING.md) for more details.

---

## Issue Status Definitions

| Status        | Meaning                                              |
| ------------- | ---------------------------------------------------- |
| **Open**      | Actively investigating or planned for fix            |
| **Mitigated** | Workaround implemented, full fix pending             |
| **Won't fix** | Expected behavior or not worth the complexity to fix |
| **Closed**    | Fixed in a specific version                          |

---

## Released weights use a new default decision rule (#447, #449)

Inference config files without `decision_score` now use the deterministic forest probability.
This intentionally changes verdicts for released weights. In the December 2026 audit, the
v1.2.0 weights passed 0.84% of held-out clean ON-only injections under the legacy MC rule and
78.6% under the deterministic rule at 0.99, with zero deterministic synthetic false positives
in 60,000 matched examples. The v1.1.0 weights passed 79.8% under the same legacy MC rule.

Use `--decision-score mc_mean` to restore the legacy screen and MC mean rule. Current MC draws
are keyed to each stamp's content identity, so historical catalog-position-dependent draws
and borderline verdicts may differ.

---

## RF diagnostics can take hours (#583, #587)

SHAP work in `rf_plots` can take hours on large forests. `final_save` runs immediately
after `rf_train` so the trained models and resolved config are available during RF plotting.
An interrupted plot stage leaves the run resumable under the same tag. Optional Hugging
Face upload runs after the plots.

---

## Experimental tile-grid inference has limited downstream support (#451)

`--proposal tile_grid` is a first version, off by default. The location probe still uses
energy-detection placements. Tiles outside the receiver's frequency range are scored like the
rest of the recorded band when `--skip-receiver-regions` is off, as it is by default.
Tile support in the location probe is a later part of #451; see [the tile-grid
proposal](docs/INFERENCE_PIPELINE.md#the-tile-grid-proposal-experimental).
Neighbouring candidate tiles can chain into one event without a span cap: on a band dense
with interference one event can cover a large part of the band, with every member tile in
the report, and such a wide extent can overlap many other events in the recurrence check.
The figure collector retains every candidate's latent vector, so memory grows with the
number of candidates (#645). An unexpected error during cadence planning records that cadence
as `skipped_preprocessing_error` and the run continues (#646). A cadence scored again after
its snapshot was saved keeps its first contribution to the reference cloud, also when its
files changed in between (#647). All three hold for energy detection too.
Tile normalization starts when the main process asks for a block, after scoring the previous
one, and with six or fewer workers it waits behind the next block's queued reads (see the
[tile-grid proposal](docs/INFERENCE_PIPELINE.md#the-tile-grid-proposal-experimental)).
The dashboard shows no per-stage breakdown for tile cadences.
A tile worker process that exits ends the pass at the next wait that times out, and the next
attempt starts a new pool. A worker that dies on the same cadence at every attempt therefore
ends every attempt there, and most of the cadences behind it can stay unscored: leave that
cadence out of the catalogue. The `multiprocessing` pools of energy detection and data
generation do not notice a dead worker at all (#642).

---

## 1. CUDA Factory Registration Warnings

### Symptom

At pipeline startup, you'll see warnings like:

```
E external/local_xla/xla/stream_executor/cuda/cuda_fft.cc:479] Unable to register cuFFT factory: Attempting to register factory for plugin cuFFT when one has already been registered
E external/local_xla/xla/stream_executor/cuda/cuda_dnn.cc:10575] Unable to register cuDNN factory: Attempting to register factory for plugin cuDNN when one has already been registered
E external/local_xla/xla/stream_executor/cuda/cuda_blas.cc:1442] Unable to register cuBLAS factory: Attempting to register factory for plugin cuBLAS when one has already been registered
```

### Cause

This is a known TensorFlow issue where CUDA plugin factories (cuFFT, cuDNN, cuBLAS) attempt to register multiple times during initialization. This typically occurs due to how TensorFlow's plugin system handles dynamic library loading.

### Impact

**None.** Despite being logged, these messages are harmless and do not affect GPU computation or training/inference correctness.

### Workaround

No action required. The warnings can be safely ignored.

### Status

**Won't fix.** Upstream TensorFlow issue. See [tensorflow/tensorflow#62075](https://github.com/tensorflow/tensorflow/issues/62075).

---

## 2. CPU Optimization Warnings

### Symptom

At pipeline startup, you'll see:

```
I tensorflow/core/platform/cpu_feature_guard.cc:210] This TensorFlow binary is optimized to use available CPU instructions in performance-critical operations.
To enable the following instructions: AVX2 FMA, in other operations, rebuild TensorFlow with the appropriate compiler flags.
```

### Cause

TensorFlow detects that the CPU supports additional instruction sets (AVX2, FMA) that could be used for optimization, but the pre-built TensorFlow binary wasn't compiled to use them in all operations.

### Impact

**None.** This is informational only. TensorFlow still uses these optimized instructions for performance-critical operations. The message suggests that rebuilding from source could enable them more broadly, but this provides minimal benefit for GPU-accelerated workloads like Aetherscan.

### Workaround

No action required. For GPU-based training/inference, CPU instruction optimizations have negligible impact.

### Status

**Won't fix.** Informational message, not a warning or error.

---

## 3. TensorRT Warning

### Symptom

At pipeline startup, you'll see:

```
W tensorflow/compiler/tf2tensorrt/utils/py_utils.cc:38] TF-TRT Warning: Could not find TensorRT
```

### Cause

TensorFlow's TensorRT integration looks for TensorRT libraries at startup. When TensorRT is not installed (which is typical for most setups), this warning is emitted.

### Impact

**None.** TensorRT is an optional optimization library for inference acceleration. Aetherscan does not require or use TensorRT, so this warning has no functional impact.

### Workaround

No action required. The warning can be safely ignored.

### Status

**Won't fix.** Expected behavior when TensorRT is not installed. See [tensorflow/tensorflow#64809](https://github.com/tensorflow/tensorflow/issues/64809).

---

## 4. Blimpy pkg_resources Deprecation Warning

### Symptom

At pipeline startup, you'll see:

```
/home/.../site-packages/blimpy/__init__.py:21: UserWarning: pkg_resources is deprecated as an API. See https://setuptools.pypa.io/en/latest/pkg_resources.html. The pkg_resources package is slated for removal as early as 2025-11-30. Refrain from using this package or pin to Setuptools<81.
  from pkg_resources import get_distribution, DistributionNotFound
```

### Cause

The `blimpy` library (a dependency of `setigen`, which Aetherscan uses for signal injection) uses the deprecated `pkg_resources` API from setuptools for version detection.

### Impact

**None currently.** The warning indicates future incompatibility with newer setuptools versions, but does not affect current functionality.

### Workaround

No action required. A fix has been submitted upstream: [UCBerkeleySETI/blimpy#281](https://github.com/UCBerkeleySETI/blimpy/pull/281), though it may not be merged soon due to the library's maintenance status.

### Status

**Won't fix.** Upstream dependency issue outside Aetherscan's control.

---

## 5. TensorFlow Prefetch Warnings

### Symptom

During training/inference, you may see warnings like:

```
2026-01-24 03:52:38.996928: W tensorflow/core/framework/local_rendezvous.cc:404] Local rendezvous is aborting with status: CANCELLED: GetNextFromShard was cancelled
         [[{{node MultiDeviceIteratorGetNextFromShard}}]]
2026-01-24 03:52:38.997040: W tensorflow/core/framework/local_rendezvous.cc:404] Local rendezvous is aborting with status: CANCELLED: GetNextFromShard was cancelled
         [[{{node MultiDeviceIteratorGetNextFromShard}}]]
         [[RemoteCall]] [type.googleapis.com/tensorflow.DerivedStatus='']
```

### Cause

Since we use `strategy.experimental_distribute_dataset()`, TensorFlow creates a `MultiDeviceIterator` that coordinates data distribution across GPUs. This iterator has background threads that prefetch data (via `.prefetch(tf.data.AUTOTUNE)`). These warnings occur when TensorFlow's prefetch threads are cancelled mid-operation, which happens when:

1. Iterator isn't fully consumed - Datasets use `.repeat()` making them infinite, so they never "finish" naturally. When the training/inference loop ends after a fixed number of steps, the iterator is abandoned with prefetch operations still pending.
2. Generator exits early - `DataHolder.clear()` pattern causes generators to return when `_cleared` is True, which abruptly stops the data pipeline.
3. Phase transitions - Switching between training and validation (or ending a run) causes pending `GetNextFromShard` operations to be cancelled.

### Impact

**None.** These warnings are benign and do not indicate data loss or training/inference issues. `CANCELLED` status simply means "we stopped asking for more data", which is the normal cleanup path when you don't consume an infinite iterator to completion.

### Workaround

No action required. The warnings can be safely ignored. If they cause log noise, you can suppress TensorFlow warnings:

```python
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Suppress INFO and WARNING
```

However, this also suppresses other potentially useful warnings, so it's not recommended.

### Status

**Won't fix.** This is expected TensorFlow behavior when using infinite datasets with `.repeat()` and cleaning up between epochs.

---

## 6. Resource Monitor CPU Undercounting

### Symptom

Aetherscan CPU usage is systematically lower than system total CPU usage in resource monitoring plots, particularly during multiprocessing workloads.

### Cause

The issue was in the `get_process_tree_stats()` function. Every monitoring interval, `process.children(recursive=True)` created **new `psutil.Process` objects** for all child processes. When `cpu_percent(interval=0.0)` is called on a newly created Process object, psutil has no baseline CPU measurements to compare against, so it returns `0.0`.

With 96+ child processes being recreated every interval, the majority reported `0.0` CPU, leading to severe undercounting.

### Impact

**Minor.** Resource utilization plots showed inaccurate CPU values. Training and inference correctness were not affected.

### Status

**Closed.** `get_process_tree_stats()` now maintains a PID -> `psutil.Process` cache across monitoring intervals, so `cpu_percent(interval=0)` measures against the previous sample's baseline. Each newly spawned process contributes one `0.0` reading the first interval it is seen (accurate thereafter); PIDs that leave the tree are evicted from the cache. See [GitHub Issue #12](https://github.com/zachtheyek/Aetherscan/issues/12).

### Related Code

`src/aetherscan/monitor/monitor.py:get_process_tree_stats()`

---

## 7. Pool Cleanup Hangs

### Symptom

Pool teardown can stall during shutdown or between training rounds. Logs may show:

```
Terminating pool 'data_generation'
Pool 'data_generation' terminate() timed out, escalating to SIGKILL
Pool 'data_generation' join() timed out (Pool internal threads may be stuck)
```

### Cause

Python's `multiprocessing.Pool` has internal threads (feeder thread, result handler) that can get stuck in certain edge cases:

1. A process-group SIGTERM can kill an idle pool worker holding the input queue lock.
   Pool termination and join can each wait out their configured timeout. The default
   took 20 seconds in the review probe, followed by a clean exit.
2. Large data in the result queue that can't be pickled/unpickled quickly
3. Database or Slack logger connections not properly closed in child processes

### Impact

**Moderate.** A stuck pool can delay cleanup. Since #463, the main process exits with
status 130 for SIGINT or 143 for SIGTERM even if cleanup stalls. The unwind and cleanup
deadlines or a later SIGINT or SIGTERM can end the process before resource cleanup and queued
writes finish. Signals within one second of the first request are treated as the same request.
See [`RUNTIME_SERVICES.md`](docs/RUNTIME_SERVICES.md#signal-handling). For a run interrupted
by a signal, check its persisted output as described in
[entry 29](#29-sigint-and-sigterm-can-leave-runs-alive).

The watchdog re-delivers shutdown with SIGUSR2. The main thread's handler checks its
interrupted frame before raising. A native call holding the GIL on any thread can
delay both signal handling and the watchdog. Forkserver plot pools now stop their workers
during shutdown ([#494](https://github.com/zachtheyek/Aetherscan/issues/494)). The plot worker
initializers leave SIGINT at its default.

### Workaround

The pipeline uses a timeout-based escalation strategy:

1. `pool.terminate()` with timeout
2. If timeout, SIGKILL individual workers
3. `pool.join()` with timeout
4. Log warning and continue if join times out

To stop a stalled run, use [`utils/kill_pipeline.sh`](utils/kill_pipeline.sh)
from a separate shell on the same machine. It selects one of your runs in either
container or source mode. Use `--pid` for the live main process, including inference,
or `--tag` with the full training round-data directory name to select via its producer.
The script recognizes a fork worker when both it and its parent are Python
processes running `-m aetherscan.main`. A main launched by a Python driver remains selectable.
Start the pipeline as `python -m aetherscan.main ...`. The interpreter path must
have no spaces. Flags such as `-uB` are supported before `-m`. Flags with separate
arguments, such as `-X faulthandler`, are unsupported.
Without a selector, the script stops a sole main process. When it finds several, it
lists them and exits without signalling. It tries SIGTERM first so the `ResourceManager`
can close pools and shared memory. Use `--timeout` to allow a longer drain.

```bash
# Graceful stop, escalating to SIGKILL after a timeout (default 120s)
./utils/kill_pipeline.sh --pid 12345

# Skip straight to SIGKILL if the process tree is wedged
./utils/kill_pipeline.sh --pid 12345 --force

# Preview the process tree without sending any signals
./utils/kill_pipeline.sh --pid 12345 --dry-run

# Select a training run or its orphan by its round-data directory and root
./utils/kill_pipeline.sh --tag train_node01_20261227_010000 --round-data-root /path/to/round_data
```

With no selector and no live main process of yours, the script checks
`{round_data_root}/*/producer.pid` for orphaned producers you own. It reaps a
sole orphan or lists multiple orphans so you can choose with `--tag`.
An orphan's parent is not a Python process: init or a subreaper took it over
when its main died. A producer with another
Python parent that fails main-process validation is left alone.
It leaves stale pidfiles in place and removes only the pidfile of an orphan it
reaps.
Right after a main has died without cleanup (SIGKILL, out of memory), its pool
workers still look like main processes: the same command line, and no Python
parent any more. They finish what they are doing and exit on their own
(measured on a real extraction pool of eight: one left after 2 s, none after
30 s), so in that window automatic selection can list them or pick one. A
training run's producer ends when its main dies
([#524](https://github.com/zachtheyek/Aetherscan/issues/524)): the kernel
signals it (Linux), its handler kills its pool workers and it exits; without
that signal, or if it is not acted on at once, the request loop's five-second
check of its parent ends it while it waits for a request, and the five-second
deadline of its pool's teardown once it has left that loop. Each worker also
watches its producer and ends itself when the producer dies, whatever killed
it, provided the worker itself is running (one that is stopped ends when it
is continued). Before the fix, one or two workers stayed for good in 2 of 30 kills of the
main of a generating producer with eight workers (blpc3), and a producer could
wait in its pool's teardown until it was signalled again. What the sweep, or
`--tag`, reaps is an orphan from an older version, or a producer that was
stopped (SIGSTOP) when its main died.
A training launch that proceeds stops such an orphan before updating the run's state.
A configuration refusal leaves the orphan running until a launch proceeds with that
round-data root or `kill_pipeline.sh --tag` stops it.
The pipeline knows the producer by the record that the producer's start
leaves next to the pidfile (`producer.json`: the PID with its start time, and
the same for the main that started it), so it never signals a process that
merely holds the PID. It refuses to start while the producer still runs under
that main (a run with the tag is alive), when a file or a process cannot be
inspected, or when part of the orphan's tree is still running after the kill;
the error says which, and what to do. A pidfile without a record (from a
version before the record) is never acted on with a signal: if its process
could be the producer, the start is refused and the message gives the
kill-script command for it. The per-tag advisory lock now covers every stage,
including stages without a producer, and refuses a second start before log or
manifest access. The lock is per output root and host. Starts with different
output roots or on different hosts can acquire the same tag even if they share
the model and data roots. Forked children can keep the lock after the main
process exits on local file systems (measured on the cluster's XFS). Where
`flock` is emulated with POSIX record locks, as on NFS, a forked child is not
expected to keep it (not measured here). Spawned children and those started by
exec do not inherit it. So the round-data producer, which is started with
spawn, never holds the tag, and neither do the generation workers it starts on
a default training run: an orphaned producer is found by its record, as above.
The children that can hold the tag are the workers of pools created in the
main process (preprocessing, inference's energy-detection pool, and data
generation on the sequential path) where the multiprocessing start method is
`fork`, the Linux default. A refusal that says the tag "was last recorded for
PID ..." points at one of those workers still running, or at a start that has
only just taken the tag. On a file system without `flock` support, startup
warns and a second start can use the same tag. What is still open
([#528](https://github.com/zachtheyek/Aetherscan/issues/528)): the kill
script goes by the pidfile alone.
It exits 0 after a successful stop or preview, or when automatic selection
finds nothing. It exits 1 if any selected processes survive or it cannot
refresh the process tree after signalling, 2 for usage errors, and 3 when
the target is invalid, ambiguous, or cannot be determined.

A `ResourceManager` forced exit spares Python's resource tracker so it can unlink
registered shared memory. An external SIGKILL that also kills the tracker skips that
cleanup. Leftovers in `/dev/shm` can include `psm_*` segments from the pipeline's shared
memory, `sem.mp-*` semaphores from multiprocessing queues and locks, and `sem.loky-*`
semaphores from joblib-backed stages that use loky.

In one interrupted training run, producer workers respawned after shared memory had been
unlinked, and the log contained 166 tracebacks. The audit also found `sem.loky-*` entries in
`/dev/shm` after that run.

After the affected run and its workers have stopped, list the directory (`ls -l /dev/shm`)
and remove only files you own and can attribute to that run. Other runs on the same node use
the same prefixes, so never remove by pattern.

### Status

**Open.** Investigating root cause. May be related to Slack logger connections in child processes.
The two audit observations above are tracked in
[#482](https://github.com/zachtheyek/Aetherscan/issues/482).
[Audit section 4](docs/audits/2026-12-pre-roadmap-audit.md#4-operations-and-robustness).

### Related Code

- `src/aetherscan/manager/manager.py:ManagedPool.close()`
- `src/aetherscan/manager/manager.py:1` (BUG comment)

---

## 8. Data Generation Performance Bottleneck

### Symptom

Data generation takes approximately 160 minutes per round on a 96-core system, creating a severe bottleneck that dominates total training time. Additionally, rounds 2+ exhibit a 3-5x slowdown compared to round 1, despite identical workloads.

### Cause

Four independent bottlenecks contribute to this issue:

1. **Excessive task dispatch overhead**: `pool.imap()` called with `chunksize=1` results in 120,000 individual task dispatches per round, with scheduling overhead dominating actual computation.

2. **IPC data transfer bottleneck**: Each worker returns a 192KB numpy array through the multiprocessing result queue. Per round, this is ~23GB of pickle serialization, which requires the GIL.

3. **Sequential synchronization barriers**: `generate_batch()` makes 8 sequential calls to `batch_create_cadence()`, each with its own synchronization barrier, causing workers to sit idle.

4. **TensorFlow thread pool GIL contention**: After round 1, TensorFlow's 192 inter-op and intra-op threads continuously poll for work, periodically acquiring GIL and interrupting main process pickle operations.

### Impact

**High.** Data generation dominates training time, significantly increasing total training duration.

### Fix

Resolved in [PR #117](https://github.com/zachtheyek/Aetherscan/pull/117) (commit 6e89608). The implemented design addresses all four bottlenecks:

- **Memmap-backed rounds** — workers write directly into on-disk memmaps (`round_data.py`), eliminating per-sample IPC pickle overhead
- **Batched tasks** — `--data-gen-task-size` groups multiple cadences per worker task, reducing dispatch overhead from 120k dispatches to a few hundred
- **Unified dispatch** — one `pool.map` barrier replaces 8 sequential `batch_create_cadence()` calls
- **Process-isolated generation** — background producer process (`RoundDataProducer`) is spawn-started and never imports TensorFlow, eliminating GIL contention from TF thread pools

See also [GitHub Issue #114](https://github.com/zachtheyek/Aetherscan/issues/114).

### Status

**Closed.** Fixed in [PR #117](https://github.com/zachtheyek/Aetherscan/pull/117).

### Related Code

- `src/aetherscan/round_data.py` — disk-backed per-round dataset lifecycle (memmap creation, manifests, cleanup)
- `src/aetherscan/data_generation.py` — batched memmap workers + background producer integration

---

## 9. Slack Message Truncation

### Symptom

Some batched Slack messages that are too long get cut off with "..." even after clicking "show more".

### Cause

Slack API has character limits for message blocks. When batched messages exceed this limit, they are truncated without warning.

### Impact

**Minor.** Some log information may be lost in Slack notifications. Full logs are still available in file logs.

### Status

**Open.**

### Related Code

`src/aetherscan/logger/slack_handler.py:4` (BUG comment)

---

## 10. Missing Sections in Resource Monitor Plots

### Symptom

Entire sections (e.g., data generation for round X) don't appear in the resource utilization plot.

### Cause

Unknown. Not verified whether data isn't being written to the database properly or if there's a plotting issue.

### Impact

**Minor.** Incomplete resource utilization visualization. Training correctness is not affected.

### Status

**Open.** Needs investigation.

### Related Code

`src/aetherscan/monitor/monitor.py:1` (BUG comment)

---

## 11. Negative Memory Freed Calculation

### Symptom

The `total_memory_freed_gb` value in cleanup logs sometimes appears negative.

### Cause

Race condition or measurement timing issue when calculating memory before and after cleanup operations.

### Impact

**Minor.** Cosmetic issue in logs. Cleanup still functions correctly.

### Status

**Open.**

### Related Code

`src/aetherscan/manager/manager.py:443` (BUG comment)

---

## 12. sys.exit() Blocked by Non-Daemon Threads

### Symptom

In the published v1.2.0, inference can hang after a signal even after the resource cleanup has
finished.

### Cause

In v1.2.0, the signal handler calls `sys.exit(0)`. The exit path joins the Python prefetch pool,
whose threads are still waiting on the terminated worker pool. This is the inference
case of [entry 29](#29-sigint-and-sigterm-can-leave-runs-alive).

### Impact

**High.** The process can remain alive until it is forcibly stopped.

### Workaround

Follow the process and output checks in [entry 29](#29-sigint-and-sigterm-can-leave-runs-alive).

### Status

**Closed.** Fixed by [#505](https://github.com/zachtheyek/Aetherscan/pull/505) (on master,
unreleased), closing [#463](https://github.com/zachtheyek/Aetherscan/issues/463). On master the
handler raises a shutdown exception on the main thread, prefetch work runs on daemon threads, and
the process leaves through `os._exit` after cleanup, so no thread join can hold it. See
[Signal handling](docs/RUNTIME_SERVICES.md#signal-handling). The workaround above applies to the
published v1.2.0.
[Audit section 4](docs/audits/2026-12-pre-roadmap-audit.md#4-operations-and-robustness).

---

## 13. Matplotlib tight_layout Warning

### Symptom

During plot generation, you may see:

```
UserWarning: This figure includes Axes that are not compatible with tight_layout, so results might be incorrect.
```

### Cause

Some plotting functions use axes configurations (e.g., colorbars, insets) that are not fully compatible with `plt.tight_layout()`.

### Impact

**None.** Plots are still generated correctly. This is a cosmetic warning.

### Workaround

No action required. The warning can be safely ignored.

### Status

**Won't fix.** Expected matplotlib behavior for complex figure layouts.

### Related Code

`src/aetherscan/train.py:1974-1976` (WARN comment)

---

## 14. XLA "Skipping the delay kernel" Warnings

### Symptom

During training and inference — on **both** the Ampere (conda) and Blackwell (NGC
container) clusters — the console is flooded with:

```
...u_timer.cc:114] Skipping the delay kernel, measurement accuracy will be reduced
```

(observed ~1,400–1,600 times in a single short run).

### Cause

This comes from XLA's GPU timer (`gpu_timer.cc`). To time GPU ops precisely for
autotuning, XLA normally launches a small "delay kernel"; when it opts to skip it, the
internal timing measurements it feeds to its autotuning heuristics are slightly less
precise. It is emitted per-measurement, hence the high count.

### Impact

**None on correctness.** Only the precision of XLA's internal _timing measurements_ is
reduced, which at worst could nudge autotuning toward a marginally suboptimal kernel
variant — a negligible perf delta in practice. It is not specific to the Blackwell
migration (it appears identically on the Ampere cluster), and runs complete normally.

### Workaround

No action required; safe to ignore. If the log volume is bothersome it is gated by
`TF_CPP_MIN_LOG_LEVEL` along with TF's other INFO/WARNING output (raising it to `2`
silences it but also hides other potentially useful warnings, so it's not recommended).

### Status

**Won't fix.** Benign upstream TensorFlow/XLA behavior. See also
[`docs/GPU_RUNTIME_GUIDE.md`](docs/GPU_RUNTIME_GUIDE.md).

---

## 15. LLVM "+ptxNN is not a recognized feature" Warnings (Blackwell only)

### Symptom

On the **Blackwell** cluster (NGC 25.02 container) only, stderr repeats:

```
'+ptx85' is not a recognized feature for this target (ignoring feature)
```

### Cause

LLVM (via XLA's NVPTX backend) expresses CUDA capabilities as feature flags. The
container's LLVM was built against CUDA 12.8 (PTX ISA ≤ 8.4); the newer host driver
advertises PTX 8.5. When XLA asks LLVM to enable the newer PTX level, LLVM doesn't
recognize the flag and falls back to a level it knows.

### Impact

**None.** Code still compiles and runs; only a handful of PTX 8.5-only instructions are
unavailable. Negligible perf delta, zero correctness impact. Does not appear on the
Ampere cluster.

### Workaround

No action required; safe to ignore. The line goes straight to stderr and is **not** gated
by `TF_CPP_MIN_LOG_LEVEL`, so it can't be suppressed without redirecting stderr.

### Status

**Won't fix.** Expected LLVM/PTX version-skew behavior. See also
[`docs/GPU_RUNTIME_GUIDE.md`](docs/GPU_RUNTIME_GUIDE.md).

---

## 16. Container-Build pip Resolver Warning (pydot/pyparsing)

### Symptom

During `singularity/apptainer build` of `aetherscan.def`, while `%post` runs
`pip install -r requirements-container.txt`, the build log prints:

```
ERROR: pip's dependency resolver does not currently take into account all the packages
that are installed. This behaviour is the source of the following dependency conflicts.
pydot 3.0.4 requires pyparsing>=3.0.9, but you have pyparsing 2.4.7 which is incompatible.
```

### Cause

The conflict is **pre-existing inside the NGC `tensorflow:25.02-tf2-py3` base image**,
which ships `pydot 3.0.4` alongside `pyparsing 2.4.7`. Installing our extras makes pip's
resolver re-inspect the environment and report the already-broken pair; nothing in
`requirements-container.txt` installs or touches either package.

### Impact

**None.** Aetherscan never imports `pydot` (it is only used by
`keras.utils.plot_model`-style graph plotting, which we don't call). The build completes
and the image is fully functional.

### Workaround

None needed; safe to ignore. Do not "fix" by upgrading `pyparsing` in the base image —
that risks disturbing NGC-pinned packages. NGC 25.02 is the final TF container release,
so this won't change upstream.

### Status

**Won't fix.** Pre-existing conflict in the upstream NGC base image; documented here.

---

## 17. RF-Dataset Injection Stats Rows Not Superseded on Retry

### Symptom

After an `rf_train` retry that regenerates the RF dataset, stale RF-generation `injection_stats` rows (written with `round_number=NULL`) remain live in the DB.

### Cause

`mark_superseded(round_ge=k)` can't target rows with `round_number=NULL` (SQL comparisons against NULL never match).

### Impact

**Minor.** Bounded to partial-generation rows from a failed `rf_train` attempt; does not affect training correctness or final model quality.

### Status

**Closed.** Fixed in [PR #211](https://github.com/zachtheyek/Aetherscan/pull/211): RF-generation rows now carry a sentinel round number (`num_training_rounds + 1`, one past the last beta-VAE round) instead of `NULL`, making them reachable by the existing `round_ge` supersede call — no NULL-aware special case needed.

### Related Code

`src/aetherscan/db/db.py` (`mark_superseded`), `src/aetherscan/train.py` (RF dataset generation), `src/aetherscan/data_generation.py` (writes the `round_number` rows)

---

## 18. setuptools sdist MANIFEST.in Bypass (Dependabot Alert)

### Symptom

Dependabot flags [alert #1](https://github.com/zachtheyek/Aetherscan/security/dependabot/1): setuptools `< 83.0.0` is affected by [CVE-2026-59890](https://github.com/advisories/GHSA-h35f-9h28-mq5c) (GHSA-h35f-9h28-mq5c, **medium**) — a `MANIFEST.in` exclusion bypass when building an sdist, via a Unicode normalization (NFC/NFD) filename collision on macOS APFS/HFS+ filesystems. Our pin is `setuptools>=78.1.1,<81`, which is inside the vulnerable range.

### Cause

`setuptools` is a transitive dependency only: it is installed so that `pkg_resources` is importable (`blimpy`, pulled in via `setigen`, imports it at module load — see issue #4). Nothing in Aetherscan imports `setuptools` or `pkg_resources` directly.

### Impact

**None.** The vulnerable code path is sdist construction (`setuptools` reading `MANIFEST.in` while packaging a source distribution). Aetherscan's build backend is **hatchling**, not setuptools (`pyproject.toml` `[build-system]`), so setuptools never builds a distribution here — the affected path is never exercised. The bypass additionally requires a macOS APFS/HFS+ filesystem's Unicode normalization; production runs are on Linux clusters.

### Workaround

No action required. The alert is not exploitable in this project's usage.

### Status

**Won't fix.** Not reachable (setuptools is present only for `pkg_resources`, never used to build), and the fix is unreachable under our constraints anyway: the patched release is `83.0.0`, which crosses the documented `setuptools<81` ceiling. That ceiling exists because setuptools 81 removed the vendored `pkg_resources` submodule that `blimpy` still imports (issue #4); raising the ceiling to reach 83.0.0 would break `blimpy`. Revisit if `blimpy` migrates off `pkg_resources` (letting the `setuptools` dependency be dropped entirely) or if setuptools becomes a direct build-time dependency.

### Related Code

`pyproject.toml` / `requirements-container.txt` / `environment.yml` (the `setuptools>=78.1.1,<81` pin and its rationale comment), issue #4 (the `pkg_resources`/`blimpy` coupling that fixes the `<81` ceiling).

---

## 19. v1.0.0 pip/conda Install Cannot Load the Encoder (legacy Keras)

### Symptom

After a clean `pip install aetherscan==1.0.0` (or a conda env built from the v1.0.0 `environment.yml`), inference fails while loading the encoder:

```
TypeError: Could not locate class 'Functional'. Make sure custom classes are decorated with
`@keras.saving.register_keras_serializable()`. Full object config: {'module': 'tf_keras.src.engine.functional', ...}
```

### Cause

The released `.keras` weights are **Keras-2** (`tf_keras`) artifacts, but no v1.0.0 manifest pulls `tf_keras` and TF 2.17 defaults to **Keras 3** unless `TF_USE_LEGACY_KERAS=1` is set. Keras 3 therefore tries to deserialize a `tf_keras.src.engine.functional` config it has no class for. See issue #323.

### Impact

**pip / conda install paths only.** The NGC container path is unaffected — its base image ships `tf_keras` 2.17 and already sets `TF_USE_LEGACY_KERAS`. Training on a fresh pip install is also unaffected until it reloads a released checkpoint; the failure is specific to loading the v1.0.0 artifacts.

### Workaround

Install `tf_keras` and set the flag before running — the two extra steps in [Install From PyPI (pip)](README.md#install-from-pypi-pip):

```bash
pip install "tf_keras~=2.17.0"
export TF_USE_LEGACY_KERAS=1
```

### Status

**Closed.** Fixed in **v1.1.0** by PR #340: `tf_keras==2.17.*` is a declared dependency in `pyproject.toml` / `environment.yml`, and `src/aetherscan/__init__.py` sets `TF_USE_LEGACY_KERAS=1` via `os.environ.setdefault` at package-import time (`aetherscan.def`'s `%environment` and the `Dockerfile`'s `ENV` export it explicitly too). The workaround remains necessary only for the published **v1.0.0** wheel / env manifest.

### Related Code

`src/aetherscan/__init__.py` (the `setdefault`), `pyproject.toml` / `environment.yml` (the `tf_keras==2.17.*` pin), `requirements-container.txt` (intentionally omits it — the NGC base provides it), `aetherscan.def` / `Dockerfile` (the explicit exports), `src/aetherscan/models/vae.py` (the `Sampling` back-compat serialization comment).

---

## 20. The Production Decision Rule Rejects Clean ON-Only Signals

### Symptom

With the published v1.2.0, clean ON-only signals can pass the deterministic screen and still
fail the final candidate rule.

### Cause

In v1.2.0, the final rule averages 32 Monte-Carlo scores and requires the mean to exceed 0.99.

### Impact

**Critical.** The v1.2.0 rule rejected most clean ON-only injections that passed the
deterministic cutoff in the audit.

High deterministic screening scores also occurred at pure-noise locations in the
quiet-location pilot. Five of 187 locations tried exceeded the 0.5 screen threshold.

### Workaround

Pass `--classification-threshold 0.90` to keep the Monte-Carlo rule and lower its final cutoff.
In the audit, this passed 72.8% of clean synthetic signals. The estimated review queue was a
few thousand for the full survey, an order-of-magnitude estimate. The deterministic rule
is on master and not in v1.2.0. v1.2.0 has no injection-recovery tool and saves only candidates
as per-snippet result rows.

### Status

**Closed** for the decision rule: fixed by
[#504](https://github.com/zachtheyek/Aetherscan/pull/504) (on master, unreleased), closing
[#447](https://github.com/zachtheyek/Aetherscan/issues/447). On master `inference.decision_score`
names the rule. The default, `deterministic`, compares the forest's calibrated probability on the
encoder's mean latents with the classification threshold, and `--decision-score mc_mean` keeps
the released rule. The new default changes verdicts for the released weights; see
[Released weights use a new default decision rule](#released-weights-use-a-new-default-decision-rule-447-449).
The workaround above applies to the published v1.2.0. Still **open**: the training-time check
([#448](https://github.com/zachtheyek/Aetherscan/issues/448)) and the pure-noise screening result
([#445](https://github.com/zachtheyek/Aetherscan/issues/445)).
[Audit section 1.1](docs/audits/2026-12-pre-roadmap-audit.md#11-the-final-decision-rule-rejects-clean-signals-f-36--critical).
[Audit section 1.4](docs/audits/2026-12-pre-roadmap-audit.md#14-end-to-end-recovery-on-real-data).

---

## 21. The Default Energy Threshold Misses Fainter Signals

### Symptom

Faint signals can fail to produce a stamp for classification.

### Cause

The energy detector uses a default statistic threshold of 2048.

### Impact

**High.** The detector proposed no injection below harness SNR 50 (the injection tool's
per-pixel signal-to-noise ratio at native resolution) at the quiet locations in the pilot.
See the audit section linked below for the conversion to training SNR.
In the main pilot, end-to-end recovery at the deployed settings was 2.6–10.6% at
harness SNR 50–200 for ON-only signals in the tested training range.

### Workaround

For a controlled comparison, pass `--stat-threshold 512` and compare stamp volume and candidate
review load on representative data. The final decision rule still applies.

### Status

**Open.** Tracked in [#451](https://github.com/zachtheyek/Aetherscan/issues/451), with the
injection-recovery follow-up in [#452](https://github.com/zachtheyek/Aetherscan/issues/452).
[Audit section 1.3](docs/audits/2026-12-pre-roadmap-audit.md#13-energy-detection-passes-few-signals-in-the-training-brightness-range-f-46--high).

---

## 22. Candidate Verdicts Can Change When a Catalog Is Reordered

### Symptom

In the published v1.2.0, reordering or subsetting a catalog can change near-threshold candidate
verdicts.

### Cause

In v1.2.0, the Monte-Carlo stream depends on each cadence's position in the catalog.

### Impact

**High.** The same stamp can appear as a candidate in one run and be absent from the candidate
database in another.

### Workaround

Archive the ordered input catalog, configuration and weights, and reuse them for a rerun. When
comparing runs, check which candidates appear in each and compare the stored screening scores
for candidates present in both. The database has no corresponding score for a rejected snippet.
See also [entry 39](#39-historical-cadence-ids-can-be-altered-or-missing)
for the effect of catalog order on cadence group labels.

### Status

**Closed.** Fixed by [#504](https://github.com/zachtheyek/Aetherscan/pull/504) (on master,
unreleased), closing [#449](https://github.com/zachtheyek/Aetherscan/issues/449). On master every
random draw that affects a verdict is keyed on the cadence's content (the digest of its ordered
observation paths) and on the stamp's start channel, and the encoder runs every step at one
batch shape, so a verdict depends neither on catalog order, nor on which other cadences are in
the run, nor on how many stamps a cadence has. On real data, reversing a three-cadence catalog
left every result row identical under both decision rules. See
[the inference pipeline](docs/INFERENCE_PIPELINE.md). The workaround above applies to the
published v1.2.0.
[Audit section 1.2](docs/audits/2026-12-pre-roadmap-audit.md#12-candidate-verdicts-near-the-threshold-are-not-reproducible-f-40--high).

---

## 23. Validation Shares Backgrounds With Training

### Symptom

The validation and test scores shown after training include data from backgrounds used to
fit the model.

### Cause

The generator draws backgrounds with replacement and splits the generated data by row.

### Impact

**High.** The stored metrics cannot serve as independent checks of model performance.
89.8% of the encoder's validation noise rows per round and 34.6% of the forest's are exact
copies of training rows. The audit did not isolate how much this changed the metrics.

### Workaround

The user-side mitigation in v1.2.0 is to keep an entire target out of training and evaluate on
it separately. A proper split requires #450.

### Status

**Open.** Tracked in [#450](https://github.com/zachtheyek/Aetherscan/issues/450), with
related evaluation work in [#448](https://github.com/zachtheyek/Aetherscan/issues/448).
[Audit section 1.6](docs/audits/2026-12-pre-roadmap-audit.md#16-validation-data-is-not-independent-of-training-data-f-07--high).

---

## 24. Generator Drift and Width Labels Use the Wrong Units

### Symptom

Recorded injection drift and width from the training pipeline are 8 times smaller than
the rendered values.

### Cause

The generator uses the native frequency spacing when injecting into downsampled plates.

### Impact

**High.** The recorded labels give incorrect physical drift and width.

### Workaround

Check drift and width on the rendered track before using the metadata as physical ground truth.

### Status

**Open.** Tracked in [#454](https://github.com/zachtheyek/Aetherscan/issues/454), with
related drift coverage in [#456](https://github.com/zachtheyek/Aetherscan/issues/456)
and the signal-model follow-up in [#460](https://github.com/zachtheyek/Aetherscan/issues/460).
[Audit section 2](docs/audits/2026-12-pre-roadmap-audit.md#2-training-data-generator).

---

## 25. The True-Double Gate Allows Crossing Tracks

### Symptom

Tracks crossed in an ON panel in 18–20% of true-double cadences accepted by the training
generator in the audit sample.

### Cause

The gate checks different lines from the rendered tracks, and the recorded gate line can differ
from the rendered track.

### Impact

**High.** Acceptance by the gate does not establish that the two rendered tracks stay separate.

### Workaround

Check both rendered tracks in every ON panel before using an accepted pair as a non-crossing
example.

### Status

**Open.** Tracked in [#455](https://github.com/zachtheyek/Aetherscan/issues/455), with the
signal-model follow-up in [#460](https://github.com/zachtheyek/Aetherscan/issues/460).
[Audit section 2](docs/audits/2026-12-pre-roadmap-audit.md#2-training-data-generator).

---

## 26. Training Lacks Zero Drift and Has Poor Slow-Drift Coverage

### Symptom

Narrow, slowly drifting injections rarely passed the classifier screen in the audit pilot.

### Cause

The training pipeline's generator omits zero drift and provides little coverage of slow drifts.

### Impact

**High.** The audit did not establish sensitivity to near-stationary signals.

### Workaround

v1.2.0 has no workaround. Use a search validated for that drift range when near-stationary
signals matter.

### Status

**Open.** Tracked in [#456](https://github.com/zachtheyek/Aetherscan/issues/456). Related
work covers injection recovery ([#452](https://github.com/zachtheyek/Aetherscan/issues/452)),
generator units ([#454](https://github.com/zachtheyek/Aetherscan/issues/454)), and the signal
model ([#460](https://github.com/zachtheyek/Aetherscan/issues/460)).
[Audit section 1.4](docs/audits/2026-12-pre-roadmap-audit.md#14-end-to-end-recovery-on-real-data).

---

## 27. Fixed Channelisation and Mixed Frequency Grids

### Symptom

In the published v1.2.0, the default configuration mis-tiles the 2016 files studied in the
audit and can score a mixed-grid cadence as if its files were aligned.

### Cause

In v1.2.0, inference uses a fixed coarse-channel width and takes the frequency grid from the
first ON file.

### Impact

**High.** Stamps can be placed incorrectly or drawn from differing frequencies across panels.

### Workaround

Check headers for all six files and exclude mixed-grid cadences unless separately realigned and
validated. Process each channelisation separately. Use `--coarse-channel-width 1033216` for
verified 2016 files with that width.

### Status

**Closed.** Fixed by [#498](https://github.com/zachtheyek/Aetherscan/pull/498) (on master,
unreleased), closing [#458](https://github.com/zachtheyek/Aetherscan/issues/458). Master reads each
file's coarse-channel width from its header, requires the six files' frequency grids to agree
at both band ends within half a fine channel, and records a refusal
(`skipped_unresolved_channelisation`, `skipped_grid_mismatch`) instead of scoring a cadence
that does not. `--coarse-channel-width` remains as an explicit override. See
[Cadence geometry and time rows](docs/PREPROCESSING.md#cadence-geometry-and-time-rows).
The workaround above applies to the published v1.2.0.
[Audit section 3](docs/audits/2026-12-pre-roadmap-audit.md#3-data-geometry-and-provenance).

---

## 28. Short Files Are Skipped and Longer Files Are Truncated

### Symptom

In the published v1.2.0, a file with 15 time rows drops its cadence without a record in the
run manifest. For a file with 32 rows, inference reads only the first 16.

### Cause

In v1.2.0, inference expects 16 time rows per file and keeps no record when a file has fewer.
Master keeps the first-16-rows window as a stated policy.

### Impact

**Moderate.** Short cadences are skipped and longer files receive partial coverage.

### Workaround

Check row counts up front and record exclusions and partial coverage. Process unsupported rows
separately with a method validated for their geometry.

### Status

**Closed.** Addressed by [#498](https://github.com/zachtheyek/Aetherscan/pull/498) (on master,
unreleased), closing [#459](https://github.com/zachtheyek/Aetherscan/issues/459). Master records a
cadence with a file shorter than 16 rows as `skipped_short_observation` in the run manifest.
A longer file is still read for its first 16 rows only: that is now a stated policy, logged
once per cadence, and the stamp sidecar records the rows available in each file. Scoring the
remaining rows is not supported. See
[Cadence geometry and time rows](docs/PREPROCESSING.md#cadence-geometry-and-time-rows).
The workaround above applies to the published v1.2.0.
[Audit section 3](docs/audits/2026-12-pre-roadmap-audit.md#3-data-geometry-and-provenance).

---

## 29. SIGINT and SIGTERM Can Leave Runs Alive

### Symptom

In the published v1.2.0, inference can hang after a signal and cleanup, training can continue
and checkpoint after SIGTERM, and a clean exit after a signal reports status 0.

### Cause

In v1.2.0, the signal handler calls `sys.exit(0)`. In inference the resulting exit can block
while joining prefetch threads as described in
[entry 12](#12-sysexit-blocked-by-non-daemon-threads). In training CPython can ignore the exit
inside a weakref callback.

### Impact

**High.** A stopped or apparently successful run can leave incomplete output. Training can mark
a round complete after closing the database and logger, without saving that round's statistics.

### Workaround

On a shared node, use `utils/kill_pipeline.sh --pid PID` with the affected run's
main PID. See [Pool Cleanup Hangs](#7-pool-cleanup-hangs) for the script's options
and exit behavior. Check manifests, statistics and checkpoints before reusing
interrupted output.

### Status

**Closed** for signal handling: fixed by
[#505](https://github.com/zachtheyek/Aetherscan/pull/505) (on master, unreleased), closing
[#463](https://github.com/zachtheyek/Aetherscan/issues/463). On master a SIGINT or SIGTERM ends
either command with status 130 or 143 after one cleanup that is bounded by deadlines, a signal
that an exception handler or a finaliser swallows is delivered again, a second signal later than
one second forces the exit, and an interrupted cadence or file is not recorded as failed. See
[Signal handling](docs/RUNTIME_SERVICES.md#signal-handling). The workaround above applies to the
published v1.2.0. The kill script's process selection is addressed by
[#473](https://github.com/zachtheyek/Aetherscan/issues/473), and a signal during a plot stage by
[#494](https://github.com/zachtheyek/Aetherscan/issues/494).
[#503](https://github.com/zachtheyek/Aetherscan/issues/503) is fixed in the training pipeline.
Training flushes queued foreground statistics, checkpoints the round, and records it before
plotting. A full-tag relaunch requires the run's readable manifest. With a matching
configuration, it restarts at round 1 under the same tag if the manifest records no completed
rounds and does not mark the VAE stage done. A refused relaunch exits without retrying. The
temporary stamp file issue in [entry 37](#37-interrupted-inference-can-leave-large-temporary-stamp-files)
remains **open**.
[Audit section 4](docs/audits/2026-12-pre-roadmap-audit.md#4-operations-and-robustness).

---

## 30. Database Write Failures Can Be Reported as Success

### Symptom

In the published v1.2.0, `flush()` or `mark_superseded()` can report success after a failed
database transaction.

### Cause

In v1.2.0, the writer can log and swallow a database error, then clear the buffer.

### Impact

**High.** Lost rows can leave the manifest out of sync with persisted results.

### Workaround

Check logs for database errors or timeouts and reconcile persisted rows with the run manifest
before trusting completion or deleting inputs. Check whether a `mark_superseded()` timeout
left stale rows active. A score exactly at the float32 threshold can count toward the
manifest's `n_above_threshold` without meeting the candidate rule (audit finding F-52). That count
difference alone does not indicate a lost write. Rerun affected work if rows are missing.

### Status

**Closed** for write failures and timeouts: fixed by
[#497](https://github.com/zachtheyek/Aetherscan/pull/497) (on master, unreleased), closing
[#462](https://github.com/zachtheyek/Aetherscan/issues/462). On master a failed batch is retried row
by row and rows that cannot be written are counted and reported, a cadence's results and its
manifest row are committed in one transaction, `flush()` and `mark_superseded()` report failure
to their callers, and a write whose outcome is unknown ends the run with a non-zero status. See
[Flush protocol](docs/DATABASE.md#flush-protocol). The workaround above applies to the published
v1.2.0. The threshold-count difference is still **open**, tracked in
[#481](https://github.com/zachtheyek/Aetherscan/issues/481).
[Audit section 4](docs/audits/2026-12-pre-roadmap-audit.md#4-operations-and-robustness).

---

## 31. A Rejected Stamp Row Can Shift Candidate Snippet Indices

### Symptom

In the published v1.2.0, candidate figures or sidecars can show the wrong stamp, and the
candidate frequency can be missing.

### Cause

In v1.2.0, rejections during stamp loading compact the rows without preserving the original
`snippet_index` mapping.

### Impact

**High.** A candidate's plotted stamp or saved coordinates can refer to a different stamp.

### Workaround

Check logs for load-time row rejections. For affected cadences, verify candidate plots, sidecars
and frequencies against the original stamps and coordinates before using them.

### Status

**Closed.** Fixed by [#496](https://github.com/zachtheyek/Aetherscan/pull/496) (on master,
unreleased), closing [#461](https://github.com/zachtheyek/Aetherscan/issues/461). On master the
loader returns the original row index of every stamp it keeps, and inference uses that index for
the stamp, its metadata and the candidate record. A load that rejects rows reports the count and
the first rejected row indices, and a file that cannot be loaded is recorded as a failed input
with its reason and retried only when the failure can be transient. See
[Loading paths](docs/PREPROCESSING.md#loading-paths). The workaround above applies to the
published v1.2.0.
[Audit section 3](docs/audits/2026-12-pre-roadmap-audit.md#3-data-geometry-and-provenance).

---

## 32. The Dashboard Listens on All Interfaces

### Symptom

In the published v1.2.0, the auto-launched dashboard listens on all interfaces without
authentication.

### Cause

The v1.2.0 launcher leaves Streamlit's bind address at its default. In that release, the
`aetherscan-dashboard` shim passes arguments to `dashboard.py`, so it cannot set Streamlit's
server flags.

### Impact

**Moderate.** Other hosts that can reach the dashboard port can view the run data.

### Workaround

On v1.2.0, pass `--no-dashboard` to disable automatic launch. To view the dashboard over SSH
forwarding, run Streamlit directly with the packaged `aetherscan/dashboard.py` file and bind it
to loopback.

```sh
python -m streamlit run /path/to/aetherscan/dashboard.py --server.address 127.0.0.1 \
  --server.headless true -- --db-path /path/to/aetherscan.db --tag YOUR_RUN_TAG
```

Use the `dashboard.py` file alongside the installed `aetherscan` package's `__init__.py`. In a
source checkout it is `src/aetherscan/dashboard.py`.

### Status

**Closed.** Fixed by [#468](https://github.com/zachtheyek/Aetherscan/pull/468) (on master,
unreleased), closing [#465](https://github.com/zachtheyek/Aetherscan/issues/465). Master binds to
loopback by default and adds `--dashboard-address`. See
[Live dashboard access](SECURITY.md#live-dashboard-access).
The workaround above applies to the published v1.2.0.
[Audit section 4](docs/audits/2026-12-pre-roadmap-audit.md#4-operations-and-robustness).

---

## 33. Cluster Integration Tests Fail or Skip

### Symptom

At the v1.2.0 tag, the training smoke fails. The inference and model-behaviour smokes skip
unless their model fixture is supplied.

### Cause

At that tag, the training test passes an unsupported save tag. The consumer tests expect an
unavailable fixture, and the inference test also expects a config filename the pipeline no
longer writes.

### Impact

**High.** The cluster suite does not verify end-to-end release behaviour as written.

### Workaround

At the v1.2.0 tag, run a small training job and then inference by hand in the release
container using a valid tag (`test`, `train`, `inf` or `bench`) and the model from that
training run. The environment and inputs described in
[Running the cluster smokes](docs/TESTING.md#running-the-cluster-smokes) still apply. The
audit's hand-run training smoke took 17 min 47 s and used 144 GB peak memory.

### Status

**Closed.** Fixed by [#495](https://github.com/zachtheyek/Aetherscan/pull/495) (on master,
unreleased), closing [#464](https://github.com/zachtheyek/Aetherscan/issues/464). On master the
cluster suite runs in order on an empty model directory: the training smoke uses a valid tag,
and the inference and model-behaviour tests use the model that the same session's training
smoke produced. See [Running the cluster smokes](docs/TESTING.md#running-the-cluster-smokes).
[Audit section 5](docs/audits/2026-12-pre-roadmap-audit.md#5-tests-ci-benchmarks-documentation).

---

## 34. Training and Inference Use Different Normalisation Scopes

### Symptom

With `legacy_split` (the default, and the mode the released weights were trained under), the
same inputs can produce different scores under the training and inference preprocessing paths.

### Cause

Under `legacy_split`, training log-normalises each observation separately. Inference
log-normalises the entire cadence together.

### Impact

**Moderate–high (secondary).** In the section 1.5 test on held-out backgrounds, applying
training's per-observation normalisation in place of inference's per-cadence normalisation
raised clean-signal recall through the production rule from 0.97% to 9.0% and the screen's
false-positive rate from 1.8% to 6.5%.

### Workaround

v1.2.0 has no workaround to make the two paths use the same normalisation scope. Use
inference-mode results when assessing how the released pipeline behaves.

### Status

**Closed** for the mechanism: fixed by
[#499](https://github.com/zachtheyek/Aetherscan/pull/499) (on master, unreleased), closing
[#453](https://github.com/zachtheyek/Aetherscan/issues/453). On master training and inference
take the transform from one module, a model's `data.normalization` mode and its version are saved
in its config, and inference applies the saved mode and refuses a version it does not implement.
Three shared modes exist (`observation_minmax_log`, `cadence_minmax_log`,
`observation_robust_log`). The difference itself is still **open** for the released weights and
for any model trained with the default: the released weights were trained under the split, which
stays the default (`legacy_split`) so that they reproduce. The difference ends with the first
model trained in a shared mode; the native-resolution generator planned in
[#460](https://github.com/zachtheyek/Aetherscan/issues/460) requires one. See
[Normalisation](docs/PREPROCESSING.md#normalisation).
[Audit section 1.5](docs/audits/2026-12-pre-roadmap-audit.md#15-training-and-inference-normalise-differently-f-03--mediumhigh-secondary).

---

## 35. Catalog Inference Skips Multi-Node Cadence Groups

### Symptom

Before the fix, the run logs flagged and skipped multi-node cadence groups even when the
catalog contained a complete set of observations for each node.

### Cause

The default grouping columns omit the observing node. Rows for multiple nodes can land in
one group, which the pipeline used to reject because it expected six observations.

### Impact

**High.** The audit found 704 unique multi-node groups skipped in the galaxy catalog,
representing 1,680 valid streams. Both counts are of the same catalog: it lists some
cadences under more than one `Frequency` value, so there are 837 oversized groups by key
with 704 distinct file lists, and the 1,680 streams by key are 1,414 distinct cadences
(C 750, X 640, S 24). The planner drops repeated file lists, so 1,414 is the number of
cadences that were not searched.

### Workaround

On versions before the fix, add a `Node` column to the catalog and populate it with the
node for each observation. Add it to the existing `--cadence-group-by-cols` list.
For the default grouping, pass
`--cadence-group-by-cols Target Session Band 'Cadence ID' Frequency Node`. Keep the
observations in cadence order, and check that each node group is a complete six-observation
cadence.

### Status

**Closed** for inference: fixed by [#615](https://github.com/zachtheyek/Aetherscan/pull/615)
(on master, unreleased), closing [#434](https://github.com/zachtheyek/Aetherscan/issues/434).
Inference searches each complete unspliced node stream separately as `{Cadence ID}-{node}`.
The training-background compiler still skips these groups
([#616](https://github.com/zachtheyek/Aetherscan/issues/616)).
Wrong-count groups still get skipped if they have incomplete streams, missing node prefixes,
a missing `Cadence ID` grouping column, a blank identifier, or a qualified key already used
by another cadence in the catalog. Related catalog-compiler work is tracked in
[#484](https://github.com/zachtheyek/Aetherscan/issues/484).
[Audit section 3](docs/audits/2026-12-pre-roadmap-audit.md#3-data-geometry-and-provenance).

---

## 36. Catalog Inference Can Fail on a Missing Test Array

### Symptom

An inference run with `--inference-files` can fail validation with a missing `--test-files`
array, even when the CSV and all its observations are available.

### Cause

The CLI checks that the test-array path exists before dispatching to the catalog loader.
The catalog loader gets its inputs from the CSV.

### Impact

**Moderate.** A fresh install without the default test array can fail before processing
any catalog data.

### Workaround

Keep `--inference-files` and pass `--test-files /path/to/existing.npy` with an absolute path
to any existing `.npy` file. In catalog mode, v1.2.0 checks that the test file exists and
does not read its contents.

### Status

**Closed.** Fixed by [#511](https://github.com/zachtheyek/Aetherscan/pull/511) (on master,
unreleased), closing
[#475](https://github.com/zachtheyek/Aetherscan/issues/475). Startup validation checks only
the files for the active inference mode. The workaround above applies to the published v1.2.0.
[Audit section 4](docs/audits/2026-12-pre-roadmap-audit.md#4-operations-and-robustness).

---

## 37. Interrupted Inference Can Leave Large Temporary Stamp Files

### Symptom

After an interrupted inference run, multi-gigabyte `*.tmp.npy` files can remain in
`{data_path}/cache/stamps/ed_<hash12>/` or the directory set by `--preprocess-output-dir`.
Smaller `<stem>.*.tmp` siblings can also remain, including temporary metadata and candidate
sidecars.

### Cause

Workers write a temporary stamp array next to its final path. The pipeline publishes the
finished array by renaming it after extraction completes. An interruption before the rename
can leave the temporary array behind.

### Impact

**Moderate.** Abandoned arrays can consume disk space after the run ends. In the published
release, a later extraction of the same cadence for the same cache entry sweeps those files
once they are older than 24 hours.

### Workaround

Delete only `*.tmp.npy` files and their `<stem>.*.tmp` siblings confirmed to be abandoned
after the creating run and its extraction workers have stopped. If the cache is shared,
check for writers on other nodes before removing anything. Leave completed stamp arrays
and sidecars in place.

### Status

**Closed.** Fixed by [#520](https://github.com/zachtheyek/Aetherscan/pull/520) (on master,
unreleased), closing [#472](https://github.com/zachtheyek/Aetherscan/issues/472). On master a
writer removes its own temporary when a write fails on the writing thread. When a run ends
through its cleanup (a stop request, an error, or normal completion), the resource manager
removes the temporaries the process still has open, after the pools stop.
A kill or forced exit can leave files for the next run's startup sweep, which checks the stamp
cache even next to completed cadences. The sweep removes a temporary immediately when its
writer belonged to the same machine, boot, PID namespace, and user account and is known to be
gone. It keeps files of known live writers and uses the 24-hour cutoff when the owner cannot
be judged. See [`INFERENCE_PIPELINE.md`](docs/INFERENCE_PIPELINE.md). The workaround above
applies to the published release.
[Audit section 4](docs/audits/2026-12-pre-roadmap-audit.md#4-operations-and-robustness).

---

## 38. Older Checkouts Can Use Older Weights by Default

### Symptom

Inference on a checkout behind the latest release can resolve the previous release's
weights without warning that a newer release is available.

### Cause

Without explicit paths or a revision pin, an installed release uses its own Hugging Face
tag. A source checkout with a detectable version selects the newest release tag allowed
by that local version.

### Impact

**Moderate.** In the section 1.1 comparison on 30,000 matched clean ON-only cadences, the
production rule passed 79.8% with v1.1.0 weights and 0.84% with v1.2.0 weights. It produced
11 synthetic false positives out of 60,000 with v1.1.0 weights and 0 with v1.2.0 weights.
On these data, v1.2.0 performed better at the deterministic operating point.

### Workaround

Use the pipeline release that matches the intended weights. For newer weights, upgrade the
pipeline first. To select an older compatible release from a newer checkout, use
`--hf-revision`, for example `--hf-revision v1.2.0` to reproduce the September runs. Pinning
above the checkout's version bypasses the compatibility ceiling (#424) and can load newer
weights under older code. Check the startup message for the Hugging Face repository and
revision. For local artifacts, pass `--encoder-path`, `--rf-path`, and `--config-path` from
the same model release or training run.

### Status

**Open.** Weight selection is tracked in
[#474](https://github.com/zachtheyek/Aetherscan/issues/474).
The measured decision-rule change is tracked in
[#447](https://github.com/zachtheyek/Aetherscan/issues/447) and the training-time check in
[#448](https://github.com/zachtheyek/Aetherscan/issues/448).
[Audit section 3](docs/audits/2026-12-pre-roadmap-audit.md#3-data-geometry-and-provenance).

---

## 39. Historical Cadence IDs Can Be Altered or Missing

### Symptom

Before schema v10, a candidate's `cadence_id` could be silently altered or stored as NULL.
By design, the manifest's `cadence_key` is a catalog group label. It can change when the same
ordered observation files are listed under multiple `Frequency` values and a different
listing appears first.

### Cause

Candidate provenance used `int()` on the catalog identifier. It silently turned
`57899_3577` into `578993577` and stored NULL with a warning for IDs such as
`52305_blc03`. Catalog planning keeps the first group for each ordered file list, so
that group's `Frequency` becomes part of the stored label with default grouping.

### Impact

**Moderate in the September runs.** There were 1,409 parse warnings and one candidate row
with a NULL ID from this issue. In the catalog-order comparison, 51 of 332 cadences had
different group labels, which is expected when the catalog presents a different listing
first. Use `cadence_identity` as the stable key for these comparisons.

### Workaround

For a historical candidate, first look up the manifest row with the same tag and `npy_path`.
Its `cadence_key` is that run's group key as JSON text and preserves the original spelling
when the grouping includes `Cadence ID`. The stamp sidecar is a fallback. Its group key
comes from the catalog that first extracted the stamps into the shared cache.

Current inference qualifies the catalogue identifier as `{Cadence ID}-{node}` when it
splits a multi-node group. See
[entry 35](#35-catalog-inference-skips-multi-node-cadence-groups) for the workaround on older
versions. Archive and reuse the same ordered catalog for reruns. When comparing historical
runs, match cadences by their ordered observation files.

### Status

**Closed.** Fixed by [#604](https://github.com/zachtheyek/Aetherscan/pull/604) in schema v10
for [#470](https://github.com/zachtheyek/Aetherscan/issues/470). New candidate rows preserve
the identifier in `catalog_cadence_id`, and manifest rows record `cadence_identity` when
paths are known. Historical rows retain their values. The multi-node grouping itself is
entry 35 (closed for inference by
[#615](https://github.com/zachtheyek/Aetherscan/pull/615); the training-background
compiler's side is [#616](https://github.com/zachtheyek/Aetherscan/issues/616)).
The original findings are in [Audit section 3](docs/audits/2026-12-pre-roadmap-audit.md#3-data-geometry-and-provenance).

---

## 40. The Per-Band Plot Can Be Missing After Inference

### Symptom

The run completes but logs `Per-band inference plot skipped`. The audit observed this on
full-catalog and warm-cache runs.

### Cause

The plot joins recorded preprocessing timings to catalog cadences by plan index. It
skips rendering when preprocessing spans are missing or cannot be matched to the
catalog.

### Impact

**Moderate.** The run can produce inference results without a per-band timing breakdown.

### Workaround

v1.2.0 has no workaround to recover the plot for an affected run. Running
`utils/perband_report.py` manually on the same run and catalog applies the same checks.

### Status

**Open.** Tracked in [#481](https://github.com/zachtheyek/Aetherscan/issues/481).
[Audit section 4](docs/audits/2026-12-pre-roadmap-audit.md#4-operations-and-robustness).

---

## 41. A Benign Hugging Face Notice Can Be Logged at ERROR

### Symptom

On a fresh install without a Hugging Face token, the notice about unauthenticated
requests can appear at ERROR during a public model download.

### Cause

Aetherscan captures all standard error output at ERROR, including informational
notices from third-party libraries.

### Impact

**Minor.** The message can look like a failed download even when inference completes.

### Workaround

No action is needed for this notice if the log confirms that the model artifacts were
downloaded and inference completed successfully.

### Status

**Closed.** Fixed by [#510](https://github.com/zachtheyek/Aetherscan/pull/510) (on master,
unreleased): text written to standard error is logged at WARNING unless it is a traceback or
a line Python itself marks as an error. v1.2.0 and earlier log the notice at ERROR.
[Audit section 5](docs/audits/2026-12-pre-roadmap-audit.md#5-tests-ci-benchmarks-documentation).

---

## 42. Energy Detection Leaves a Gap at Each Coarse-Channel Edge

### Symptom

With the default coarse-channel width and window settings, energy detection never tests
the last 128 fine channels of each coarse channel.

### Cause

The sliding-window loop excludes the last start position where a window fits.

### Impact

**Minor.** Signals confined to those bins can be missed by energy detection. The audit
pilot sampled locations away from channel edges.

### Workaround

The released detector has no setting that covers the final bin. Account for the gap when
interpreting a non-detection, or check those frequencies with a detector that covers the
channel edge.

### Status

**Open.** Tracked in [#481](https://github.com/zachtheyek/Aetherscan/issues/481).
[Audit section 1.3](docs/audits/2026-12-pre-roadmap-audit.md#13-energy-detection-passes-few-signals-in-the-training-brightness-range-f-46--high).

---

## 43. Duplicate Stamp Starts Get Separate Monte-Carlo Draws

### Symptom

The same stamp start can appear more than once in a cadence. In the audit's one-cadence
physical-injection test, 26 of 1,312 distinct starts were emitted twice. The baseline
without injections duplicated 1 of 98 distinct starts.

### Cause

Overlap offsets can give different detection hits the same stamp start. The pipeline keeps
both rows. In v1.2.0 it also draws Monte-Carlo samples separately for each row that passes the
screen.

### Impact

**Minor to moderate.** The same start can appear more than once in the candidate list, and
in v1.2.0 it gets another chance to pass the final threshold. See
[entry 22](#22-candidate-verdicts-can-change-when-a-catalog-is-reordered) for the separate
effect of catalog order on the random draws.

### Workaround

For review, use the [candidate event list](docs/CANDIDATE_EVENTS.md) to group overlapping
and abutting stamps while retaining every source row. If loading rejected any stamp rows,
verify the row mapping as described in
[entry 31](#31-a-rejected-stamp-row-can-shift-candidate-snippet-indices).
Grouping the results leaves the extra scoring trials in the original run.

### Status

**Mitigated** on master by [#504](https://github.com/zachtheyek/Aetherscan/pull/504)
(unreleased): the Monte-Carlo draws are keyed on the stamp's start channel, so rows with the same
start get the same draws and the same verdict, and a duplicate is no longer a second chance at
the threshold. The duplicate rows themselves are still emitted. Tracked in
[#481](https://github.com/zachtheyek/Aetherscan/issues/481).
[Audit section 1.3](docs/audits/2026-12-pre-roadmap-audit.md#13-energy-detection-passes-few-signals-in-the-training-brightness-range-f-46--high).

---

## 44. Local Model Artifacts Can Come From Different Runs

### Symptom

Inference can accept an encoder, forest, and config from different training runs when
their feature shapes are compatible.

### Cause

Inference checks the supplied paths and model compatibility, but has no manifest binding
the artifacts to one training run.

### Impact

**Moderate.** Scores can come from a combination of artifacts that was never trained or
validated together.

### Workaround

Use the encoder, forest, and config from one training run or one model release. If the
config requires calibration, keep its matching calibrator beside the forest.

### Status

**Open.** Tracked in [#457](https://github.com/zachtheyek/Aetherscan/issues/457).
[Audit section 3](docs/audits/2026-12-pre-roadmap-audit.md#3-data-geometry-and-provenance).

---

## 45. Inference Cannot Resume Its Tag From a New Process

### Symptom

Relaunching an interrupted inference command starts a fresh run tag.

### Cause

`--load-tag` is a training option. An inference relaunch cannot adopt the previous
process's manifest as its own.

### Impact

**Moderate.** A relaunch can reuse matching, retained stamps, but it scores them again as
part of a new run.

### Workaround

Relaunch with the same inputs and preprocessing settings to reuse retained, compatible
stamps. Use the new run tag when checking completion or collecting results.

### Status

**Open.** Tracked in [#471](https://github.com/zachtheyek/Aetherscan/issues/471).
[Audit section 4](docs/audits/2026-12-pre-roadmap-audit.md#4-operations-and-robustness).

---

## 46. An Unreadable Archive File Can Leave a Gap in Catalog Coverage

### Symptom

A cadence fails preprocessing if one of its archive files cannot be read. The run can
continue and finish successfully without that cadence. The log records an ERROR in the
form `Failed to process cadence <key>: <error>`.

### Cause

The preprocessing handler catches the read error and skips the cadence before writing a
row to the cadence manifest.

### Impact

**Not rated.** The audit treated corrupt archive files as an input defect. A successful
run can still leave part of the catalog unprocessed.

### Workaround

Compare the number of cadences in the catalog with the number of distinct cadences that
have a live `inferred` row in the manifest for the run's tag (`status = 'inferred'` and
`superseded = 0`, counted by distinct `npy_path`). Do not count all live rows: the manifest
holds one row per stage transition, and a cadence whose scoring failed keeps its
`preprocessed` row and one `failed` row per attempt, so a row count can hide a missing
cadence. Search for `Failed to process cadence` in the log to identify failed reads. Other
skips, such as cadences with no stamps, can also leave no manifest row.

### Status

**Open.** Tracked in [#484](https://github.com/zachtheyek/Aetherscan/issues/484).
[Audit section 4](docs/audits/2026-12-pre-roadmap-audit.md#4-operations-and-robustness).

---

## 47. The Resource Monitor Stalls Training on Large Rounds

### Symptom

In released versions, the GPUs periodically idle together during training on large rounds.
One trainer thread spends that time in system time.

### Cause

Each PSS sample reads `/proc/<pid>/smaps_rollup`. The kernel walks the trainer's mapped
pages while holding its address-space lock. Threads that need the lock wait until the
sample finishes.

### Impact

**High.** With round data from the background producer, cluster epochs took 141 to 148 s
with PSS sampling and 81 s with the fix (the median of epochs 5 to 8; 79 to 88 s over
epochs 2 to 8). One launch that generated its round data in-process took 182 s per epoch
with PSS sampling.

### Workaround

There is no workaround in released versions because `monitor_interval` has no command-line
option.

### Status

**Closed.** Fixed by #619 (on master, unreleased), closing
[#617](https://github.com/zachtheyek/Aetherscan/issues/617). The monitor and cleanup now
use [resident-memory counters](docs/RUNTIME_SERVICES.md#process-tree-memory-accounting).

---

## 48. A Relaunch Can Load Another Run's Round Checkpoint

### Symptom

In released versions, a training run resumed under its full tag can continue from weights
that another run wrote. Nothing in the log says so.

### Cause

Round checkpoints are named by round number alone (`vae_encoder_round_XX.keras`,
`vae_decoder_round_XX.keras`) and written to `{model_path}/checkpoints/`, which every run
under one model path shares. A fresh run's start-up moves the files it finds there into
`checkpoints/archive/<timestamp>/` and then writes its own. A relaunch of the first run
reads `round_XX` from `checkpoints/` by name.

### Impact

**High.** The resumed run trains on from the other run's weights, so its later rounds, its
forest and its final models are not what its manifest describes. It takes two runs under
one model path, with the second one started between the first one's last completed round
and its relaunch.

### Workaround

In released versions, give each training run its own `AETHERSCAN_MODEL_PATH`, or do not
start another run under a model path while a run there may still be resumed. If it has
happened, the first run's own files are in one of the `checkpoints/archive/<timestamp>/`
directories.

### Status

**Closed.** Fixed by #621 (on master, unreleased), closing
[#613](https://github.com/zachtheyek/Aetherscan/issues/613). A relaunch now checks the pair
against SHA-256 digests recorded in its manifest and loads its own copy from the archive when
the live pair is another run's (see
[the run-state manifest](docs/TRAINING_PIPELINE.md#the-run-state-manifest)). A manifest
written before the fix has no digests; a relaunch from it warns that ownership could not
be verified. Each start-up with files to archive now gets its own archive folder
([#620](https://github.com/zachtheyek/Aetherscan/issues/620)).

---

## Pre-#283 saved configs: `training.seed` / `training.tf_deterministic_ops` are silently skipped on restore

PR #283 (issue #279) moved the root seed to `reproducibility.seed` (new default **11**) and
`tf_deterministic_ops` alongside it. `apply_saved_config` skips unknown keys by design, so
reloading a `config_{tag}.json` written **before** #283 silently ignores the old
`training.seed` / `training.tf_deterministic_ops` values and the run uses the new defaults
instead. **Workaround:** pass the old value explicitly (`--seed N` / `--tf-deterministic-ops`
— both flags now exist on `train` *and* `inference`). Same clean-break precedent as the #272
tag-scheme change.

## Pre-#293 saved configs: `beta_vae.regularization_active` is silently skipped on restore

PR #324 (issue #293) removed the `beta_vae.regularization_active` field along with the L1/L2
declarations themselves, after the #293 sweep found no benefit at any calibrated strength. A
`config_{tag}.json` written **before** #324 still carries the key; `apply_saved_config`'s
`hasattr` guard drops it without even a "fields NOT layered" diff line (that log only covers
fields that still exist but are not allowlisted). **No action required** — unlike the pre-#283
seed case, nothing is lost: the flag defaulted to `False`, and the objective now has no
regularization term at any setting, so loading a pre-#324 config (including the released
v1.0.0 one) reproduces the same numerics it always did.

The same field removal also shifts the **training-resume** config fingerprint. `config_fingerprint`
hashes the whole `beta_vae` section, so a run-state manifest persisted **mid-training** under
v1.0.0 (whose `beta_vae` dict still carried `regularization_active`) hashes differently after the
#324 upgrade. An in-place `--load-tag` relaunch refuses the mismatch. Use a new run tag or pass
`--restart-tag` to start over under the existing tag and overwrite the older attempt's outputs.
A fresh (post-#324) training run is unaffected.

## Pre-#458/#459 cadence geometry

Older runs tiled all files at 1 048 576 fine channels per coarse channel by default and
used the first ON file's frequency grid for all six observations. This mis-tiled some
2016 files and allowed mismatched grids through. From #458/#459 onward, preprocessing
resolves the width from the files by default, checks all six grids, and records skips
for incompatible grids and short observations. For observations longer than the configured
time window, it keeps the first rows and records the available row counts. Released-weights
runs ignore the width in their saved model config and correctly tile the affected 2016
files at 1 033 216 fine channels per coarse channel by default. See the
[stamp-cache migration](docs/INFERENCE_PIPELINE.md#input-csv-catalogs-and-cadence-grouping).
