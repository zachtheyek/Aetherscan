# Runtime Services

This document covers the three infrastructure singletons every run stands on: the **logger**
([`src/aetherscan/logger/`](../src/aetherscan/logger)) with its queue architecture and Slack
integration, the **ResourceManager**
([`src/aetherscan/manager/manager.py`](../src/aetherscan/manager/manager.py)) that owns
pool/shared-memory/process lifecycles, signal handling, and cleanup ordering, and the
**resource monitor**
([`src/aetherscan/monitor/monitor.py`](../src/aetherscan/monitor/monitor.py)). They
initialize early (see the init order in [`ARCHITECTURE.md`](ARCHITECTURE.md)) and outlive
everything else.

## Logger

### Queue architecture

Naive logging from a process tree — dozens of pool workers plus a handful of main-process
threads — interleaves output and contends on handler locks. Aetherscan funnels runtime log
records through one consumer:

```
main process:  logging.* → QueueHandler ─┐
pool workers:  logging.* → QueueHandler ─┼→ multiprocessing.Queue → QueueListener thread
producer tree: QueueHandler (own queue,  ─┘        │
               relayed by RoundDataProducer)       ├→ FileHandler   logs/aetherscan_{display_tag}.log
                                                   ├→ StreamHandler stdout
                                                   └→ SlackHandler  (optional)
```

`Logger.__init__` sets the root logger to DEBUG (handlers do the filtering), attaches a
`QueueHandler` writing to a shared `multiprocessing.Queue`, and starts a `QueueListener`
thread that drains it into the real handlers, each with its own configured level
(`logger.{console,file,slack}_level`, all INFO by default). Consequences:

- Each run writes `logs/aetherscan_{display_tag}.log` under `--output-path` when supplied,
  otherwise under the configured output path. A fresh tag starts from an empty file. A training
  relaunch that adopts a full `--load-tag` continues the same log. When that log has content, the
  new process writes a continuation line with its timestamp and PID before the queue listener
  emits any records; that line is written whatever the configured file level. Every writer
  appends (a fresh tag's file is opened in append mode and emptied), so if a relaunch adopts the
  tag of a run that is still alive, neither process writes over the other's lines. That holds
  between processes of a version with this behaviour: a run started by an earlier version opened
  its log without append mode and can still write over what a relaunch appends. The append
  design also has one window: a fresh tag's file is emptied near the end of startup (just
  before the Slack summary is attempted), not when it is opened, so what another process
  appends to that file between the two (seconds, with a cold TensorFlow import) is emptied
  away with the rest. A run that an
  earlier version started with `--output-path` left its log under the configured default; its
  first relaunch on this version starts a new log under the override, and the earlier file stays
  where it was.
- Logger startup rolls back its resources and process-wide logging changes on failure, so a
  later call can retry. Construction is serialised, so concurrent callers receive the started
  singleton or an exception chained to the original startup error. An interrupt during Slack's
  final `start_run()` rolls back startup after the fresh log has been emptied or the
  continuation marker written, and the summary may already be posted because file I/O
  deliberately comes first. Records queued by other threads are held until the listener is
  released and dropped if startup fails before release. On rollback, the listener and feeder
  threads exit and the queue pipe closes promptly unless a producer keeps writing to the
  queue after the abort. The queue object may survive until the cyclic garbage collector runs.
- If logger initialization fails, CLI startup writes one line to stderr with the attempted log
  path when known, the exception's type and its message, then exits with status 1.
- **Fork-started workers** inherit the queue: `init_worker_logging()` (called from every pool
  initializer) resets the worker's root logger to a single `QueueHandler` — and resets
  `sys.stdout`/`sys.stderr` to the real streams, because the inherited `StreamToLogger`
  objects (below) would otherwise re-enqueue everything twice.
- **Spawn-started processes** (the `RoundDataProducer`) can't inherit the singleton; they log
  into their own spawn-context queue which the parent relays into the same handler set via a
  second `QueueListener` (see [`TRAINING_PIPELINE.md`](TRAINING_PIPELINE.md)).
- TF's logger is stripped of its handlers and set to propagate into the root; Python
  warnings are captured (`logging.captureWarnings(True)`).

### Python stream redirection

`Logger.__init__` redirects Python's `sys.stdout` to INFO. On `sys.stderr`, ordinary text
and Python warnings are WARNING. Tracebacks through their summary, exception-group blocks,
chaining lines, and recognizable Python exception diagnostics are ERROR. Lines that begin in
the same write as a traceback summary also stay at ERROR. `add_note` text and a logging error's
`Call stack` / `Message` / `Arguments` lines are WARNING when they arrive in separate writes.
Blank lines are skipped and end an incomplete plain traceback. Newlines and carriage returns
end stderr lines, and pieces of a line emitted at the 8 KiB limit keep the line's level. Split
writes are buffered per thread. An ordinary flush logs the calling thread's unfinished line.
Shutdown logs the unfinished line of every thread that wrote, including threads that have
exited. From then on the redirect is over: text written through a reference to the old stream
goes to the original stderr. Shutdown does not wait for a write or flush that another thread
is in the middle of at that moment: the lines it is still logging can miss the log (as any
record logged while the listener stops can), and its unfinished line can be logged ahead of
them. Each thread writes under a lock of its own, held only while the line state changes and
never across a logging call, and no lock is shared, so a worker process forked in the middle
of another thread's write can still use the stream it inherits. The lock is re-entrant, so
cleanup that runs on a thread in the middle of its own write does not wait for itself.

Native writes to file descriptor 2, including TensorFlow startup output written there,
bypass Python stream redirection. Child processes keep their existing stderr handling,
including the original streams restored by `init_worker_logging()`. A library that prints
a real error as plain text produces a WARNING.

Progress bars such as SHAP's tqdm write each refresh to stderr. Each refresh still becomes
a WARNING record and reaches the Slack run thread. Disable the progress bar or wrap a new
dependency that draws one the same way `train.py:_silence_stderr()` wraps SHAP's explainer
calls. Python exceptions still propagate out of the wrapped block.

### Shutdown safety (#281)

Teardown used to be able to arm a recursion loop: after `stop()` disposed the queue, any
late log record made the vanilla `QueueHandler.emit()` raise on the closed queue, logging's
`handleError()` printed that traceback to `sys.stderr` — still a `StreamToLogger` redirect —
which logged again, raised again, and recursed without bound (the observed `RecursionError`
+ "lost sys.stderr" at teardown). Three guards make the loop structurally impossible:

- **`Logger.stop()` is idempotent** (a second call is a no-op — `QueueListener.stop()`
  raises if called twice, and cleanup paths can legitimately overlap) and its *first* act is
  restoring `sys.stdout`/`sys.stderr` to the real streams — guarded with `isinstance`
  checks, so a foreign redirect installed on top of ours (e.g. pytest's capture) is left
  alone. Anything printed during or after shutdown reaches the real console.
- **`ShutdownSafeQueueHandler`** (used for the main-process root handler *and* by
  `init_worker_logging`) silently drops records once its queue is closed or its pipe broken
  — the only sane destination for late shutdown-time records.
- **`StreamToLogger` has a thread-local re-entrancy guard**: if anything downstream of
  `logger.log` ever writes back into the stream, the second entry is dropped instead of
  recursing.

### Slack integration

When `SLACK_BOT_TOKEN` (and a channel via `SLACK_CHANNEL` or `logger.slack_channel`) is set,
a `SlackHandler` ([`slack_handler.py`](../src/aetherscan/logger/slack_handler.py)) joins the
listener's handler list; otherwise Slack quietly disables itself.

- **Per-run thread.** `start_run()` posts one summary message (host, CPU/GPU/RAM inventory,
  the CLI invocation) and caches its thread timestamp; every subsequent record is posted as a
  **reply in that thread**, so one channel can carry many runs without interleaving.
- **Batching.** Records buffer up to `slack_buffer_size` (20) or `slack_flush_interval`
  (60 s) and go out as one combined message, color-coded by the batch's highest severity and
  truncated to Slack's limits.
- **Broadcast escalation.** Records at `slack_broadcast_level`+ (ERROR) are echoed to the
  main channel, not just the thread — failures surface without opening the thread.
- **Image uploads.** Every plot the pipeline saves is pushed via
  `Logger.upload_image_to_slack()` → `SlackHandler.upload_file()`: the file lands in the run
  thread, with a link-back message broadcast to the main channel by default.
- **Failure hygiene.** Send failures retry (`slack_retry_attempts`) and repeated failures
  put the handler in a cooldown so an unreachable Slack can't stall the run. The handler's own
  diagnostics print to the *real* stderr (`sys.__stderr__`) — logging them would recurse.

> [!WARNING]
> Anything logged at INFO or above may reach Slack. Never log secrets, tokens, or
> internal URLs ([`SECURITY.md`](../SECURITY.md)).

## ResourceManager

The ResourceManager is the registry of everything that must not outlive the run:
multiprocessing pools, spawned processes, POSIX shared memory, and the other service
singletons. Modules never call `Pool(...)`/`SharedMemory(...)` directly for long-lived
resources — they go through the manager so cleanup is centralized and ordered.

### Managed resources

| Wrapper | Created via | Cleanup behavior |
| --- | --- | --- |
| `ManagedPool` | `create_pool(n_processes, name, initializer, initargs)` | `terminate()` → `join()` with `manager.pool_terminate_timeout`; workers still alive after the timeout are **SIGKILL-escalated** individually (`_force_kill_workers`). Termination sends SIGTERM first. |
| `ManagedProcess` | `register_process(process, name)` (e.g. the RoundDataProducer) | `terminate()` → `join(timeout)` → `kill()` escalation (`close_process`). `_reap_process_subtree()` (best-effort recursive-children kill) now runs in **all three** `close()` paths — survived-SIGTERM, exception fallback, and dead-on-entry — not just the SIGKILL escalation. The dead-on-entry path is best-effort (children have already been reparented); on the producer side this is covered by the ppid watch. |
| plot pool (`_ManagedPlotPool`) | `plot_worker_pool(max_workers, name=..., initializer, initargs)`, a context manager around a forkserver `ProcessPoolExecutor` (candidate figures, latent GIF frames, UMAP sweep, SHAP) | Leaving the block normally waits for the work. Leaving it by an exception, or manager cleanup while it is open, cancels queued work, `terminate()`s the workers, waits `manager.pool_terminate_timeout` in total and `kill()`s the survivors. Registered while open, and until manager cleanup if its own stop did not finish (cleanup then finishes it). |
| `ManagedSharedMemory` | `create_shared_memory(size, name)` | `close()` + `unlink()` in the creator, then a verification probe (`_check_unlinked`) that re-attaches by name to confirm the segment is really gone — leaked `/dev/shm` blocks survive process death and eat node RAM. |

The **creator-unlinks rule** ([`CLAUDE.md`](../CLAUDE.md)): workers attaching to a shared
block never unlink it; their mapping goes when the worker ends. Only the main process, via
the manager, unlinks.

**Pool workers take SIGTERM with the default action.** A forked worker inherits its parent's
handler, so the default is set explicitly, and where every worker of a pool starts, not
left to an initializer: in `init_shutdown_neutral_worker`, through which every managed pool
starts its workers, and in `round_data._init_producer_worker`, through which the round-data
producer's own pool starts its (those are spawn-started and have the default anyway; the
line makes it hold whatever starts them, because a worker that ran the producer's handler
would remove the spool its siblings load). The four worker initializers set it again
themselves (`data_generation._init_worker`, `data_generation_v2.init_v2_worker`, and
`preprocessing`'s `_init_worker` and `_init_plain_worker`), since they are also used
outside the manager. The forkserver plot workers are forked from a server that never had a
handler.
A handler written in Python runs only
when the main thread returns to the interpreter, and a worker that is about to sleep on the
task queue's lock looks at signals only if that sleep is interrupted: a SIGTERM that lands just
before it is recorded and never acted on, and `Pool.terminate()` then waits for that worker
without a timeout ([#524](https://github.com/zachtheyek/Aetherscan/issues/524): 2 of 1,500
producer shutdowns on blpc3, each leaving a worker behind). With the default action the kernel
ends the worker whatever it is doing. The handlers that remain, the main process's and the
round-data producer's, **never log** (the queue handler's feeder thread needs the GIL, and a
blocked handler deadlocks termination) and never take a lock or wait.

**A log queue that a killed process left locked.** A worker that dies in the middle of
writing a log record leaves the queue's write lock taken; nothing can be written to that
queue afterwards, and `QueueListener.stop()`, which sends a sentinel through it and joins
without a timeout, would wait for good. Both places that stop a listener go through
`stop_listener_within()`: the main logger (30 s, generous for a healthy backlog; a line on
the real stderr if it did not stop) and the round-data producer's relay (`shutdown()`'s
timeout). It is the listener's own stop with a timeout on the join. It starts no thread,
because it also runs while the interpreter shuts down, when none can be started; a sentinel
that cannot be handed to the queue then counts as "did not stop". The timeout bounds the
wait for the listener: handing over the sentinel does not wait for the pipe, only for the
queue's lock inside this process. It also cancels this process's own feeder join for that
queue, which the interpreter would otherwise wait on at exit
([#538](https://github.com/zachtheyek/Aetherscan/issues/538)).

### Signal handling

The ResourceManager registers `cleanup_all` with `atexit` and handles SIGINT, SIGTERM,
and SIGUSR2 in both commands (#463):

- **First SIGINT or SIGTERM**. The handler records the exit status and starts a
  watchdog without logging. From the interrupted main-thread frame it decides
  whether to raise `ShutdownRequested`. For the first 100 ms it defers in
  `logging`, `threading`, `queue`, `concurrent.futures`, and `multiprocessing`
  code. With Python signal delivery running normally, acknowledgement takes about
  0.1 seconds in ordinary code and timed waits, and about a second when blocked in a
  call protected anywhere on the stack. An innermost lock handoff stays protected
  until it returns. If reacquiring the condition lock is contended, that can take as
  long as the other thread holds it, up to the acknowledgement deadline. The main
  thread unwinds to the command boundary, acknowledges the request, and runs the usual
  cleanup once. An exception that replaces the shutdown during unwind is logged once
  after acknowledgement, and the process still exits with the original signal status.
- **SIGUSR2**. The watchdog sends this internal signal directly to the main thread
  using `pthread_kill` until it acknowledges shutdown. A delivery the handler deferred
  is retried after about 20 ms. While a delivery remains unhandled, or if a weakref
  callback or finalizer discards the exception, the interval is about a second. Python
  reports a discarded exception on stderr, so the log of an interrupted run can contain an
  "Exception ignored in:" block whose traceback ends in `ShutdownRequested`; the shutdown
  itself proceeds on the next retry. The same frame
  checks apply to the first signal and each retry. While the handler is installed,
  an external SIGUSR2 outside a pending shutdown has no effect and does not terminate
  the process. Retries after acknowledgement also have no effect.
  Cleanup drains the DB and logger and flushes stdout and stderr before
  `os._exit(128 + signum)` using the original request (130 for SIGINT, 143 for SIGTERM).
  It also sweeps surviving children, including a pool worker started before the pool
  was registered. The multiprocessing resource tracker is spared.
- **Deadlines**. `manager.signal_ack_timeout` defaults to 30 seconds from handler entry.
  `manager.signal_cleanup_timeout` starts at acknowledgement. Its default (`None`) uses
  `2 × manager.pool_terminate_timeout × (tracked pools + open plot pools + tracked
  processes)`, plus
  `db.stop_drain_timeout`, `db.stop_writer_timeout`, `monitor.stop_monitor_timeout`,
  `monitor.final_plot_timeout`, and a 30-second margin for dashboard, logging, and service
  timeout rounding. With default service settings the cleanup budget is 710 seconds plus
  20 seconds per tracked pool or process. A first signal during normal cleanup starts the cleanup deadline.
  At acknowledgement, the main thread logs the signal and cleanup budget. The watchdog
  writes elapsed time and the budget to stderr after 10 seconds and every 30 seconds
  thereafter. Each heartbeat is written by a thread of its own so a stalled stderr consumer
  cannot hold up the watchdog; if no thread can be started, the line is written without
  blocking. Both messages explain how to force exit.
  `utils/kill_pipeline.sh` waits 120 seconds by default before escalating to SIGKILL.
  It targets one run of the invoking user. Use `--pid PID` for a live main or
  `--tag TAG` with a full round-data directory name to select a training run
  or orphan via its producer pidfile. A fork worker and its parent both run
  `-m aetherscan.main` in Python. A main launched by a Python driver remains
  selectable when started as `python -m aetherscan.main ...`. Use an
  interpreter path without spaces and only flags such as `-uB` before `-m`.
  Flags with separate arguments, such as `-X faulthandler`, are unsupported.
  A producer is an orphan if its parent is not a Python process (init or a
  subreaper took it over when its main died).
  A producer with any other Python parent is skipped unless that parent
  passes main-process validation. Without a selector the script stops a sole main
  or, if none exists, a sole orphan. It lists ambiguous targets without
  signalling. For some seconds after a main has died without cleanup, its pool
  workers look like mains (same command line, no Python parent) until they exit
  on their own; the producer of a training run can stay (#524), and is what
  `--tag` or the sweep reaps. The script reports its own exit status: 0 for a stopped tree,
  a dry-run preview, or no target with automatic selection, 1 for survivors
  or a failed descendant refresh after signalling, 2 for usage errors, and
  3 when a target is invalid, ambiguous, or cannot be determined.
- **Repeated signals and forced exit**. SIGINT and SIGTERM received within one second of the first
  request are treated as the same request. This covers a terminal signal that reaches the pipeline
  directly and is also forwarded by the container runtime. A SIGINT or SIGTERM after that grace
  period forces exit with its own status, even when cleanup is running and making progress.
  Queued DB writes and buffered log messages can be lost. An expired deadline uses the
  first signal's status.
  The process sends SIGKILL to its visible descendants and the detached
  dashboard group, warns on stderr, and exits. The multiprocessing resource tracker stays
  alive to unlink registered shared-memory segments and semaphores after its clients exit.
  Queued writes can be lost. A native call holding the GIL on any thread can delay both
  the Python signal handler and the watchdog. A NumPy call took 53 seconds in the review probe
  and delayed both deadlines. Python cannot bound this delay while native code holds the GIL.
- **Pool workers**. The main-process handler has a PID guard. Aetherscan blocks SIGUSR2
  across multiprocessing startup so fork, spawn, and forkserver children inherit a
  protected mask. A forkserver child inherits the server's mask, so every plot pool gets
  its context from `plot_worker_context()`, which starts the server with SIGUSR2 blocked.
  The mask on the SHAP compute thread protects child bootstrap. The watchdog still targets
  the main thread. Worker initializers ignore SIGUSR2. Managed preprocessing and
  data-generation worker initializers ignore SIGINT. No pool worker handles SIGTERM in Python:
  the managed pools and the producer's pool set the default action where their workers
  start, and the forkserver plot workers start with it (see the paragraph on pool workers
  above). The forkserver plot-pool initializers leave SIGINT at its default.
- **Group signals and plotting**. A process-group SIGTERM, such as a scheduler cancellation,
  can kill idle pool workers holding the input queue lock. Pool termination and join can
  then each wait for the full configured timeout (20 seconds total observed with the
  10-second default), followed by a clean exit. When the block that owns a plot pool is left by
  an exception (a stop request or any other), the pool cancels pending work, terminates its
  workers, and kills any that survive `manager.pool_terminate_timeout`. Manager cleanup also
  stops registered plot pools, including SHAP when its compute thread still owns the pool, and
  finishes a stop that a signal cut short (#494). A pool owned by the main thread is stopped
  while the stack unwinds, that is before the acknowledgement: keep
  `manager.pool_terminate_timeout` well below `manager.signal_ack_timeout` (10 s against 30 s
  by default), or a worker that survives SIGTERM pushes the run onto the forced exit.

The table lists protections after the initial 100 ms. The handoff test cases are in
`tests/unit/test_signal_shutdown.py`.

The initial 100 ms grace also covers nested logging calls whose innermost frame is not a
protected lock caller. After that grace, unwinding in such a call can leave the module
lock held. The main thread's lock is reentrant, but other threads can block on it and
stall the logging drain until the cleanup deadline. Unwinding between
`Condition._waiters.append` and `_release_save` can leave a waiter behind, which is
harmless at process exit.

| Frame | Scope | Hazard | Regression |
| --- | --- | --- | --- |
| `Condition.__enter__` | Innermost until return | The lock can be acquired before the caller installs its `with` cleanup. | `cond-enter` |
| `Condition.__exit__` | Innermost until return | An exception before release leaves the caller's lock held. | `cond-exit` |
| `Condition._release_save` | Innermost until return | The lock can be released before the caller has arranged to restore it. | `cond-release` |
| `Condition._acquire_restore` | Innermost until return | Unwinding while reacquiring a plain lock can release the other thread's lock. | `cond-restore`, `park-reacquire` |
| `Condition._is_owned` | Innermost until return | The ownership check on a plain lock can temporarily acquire it. | `cond-owned` |
| `Condition.wait` release and restore bytecode | Innermost during those instructions | After release and before the `try`, or during restore on either path through `finally`, the caller cannot unwind safely. The native RLock helpers also use this frame. The waiter acquire inside the `try` is interruptible. | `after-condition-release`, `after-saved-state`, `exception-restore`, parked waits |
| `Handler.acquire` | Innermost until return | The handler lock can be acquired before the caller installs its `finally`. | `handler-acquire` |
| `Handler.release` | Innermost until return | Interrupting the release can leave a held handler lock. | `handler-release` |
| `Handler.handle` | Innermost until return | The handler acquires its lock before entering `try`. | `handler-handle` |
| `StreamHandler.flush` | Innermost until return | The stream handler acquires its lock before entering `try`. | `stream-flush` |
| `StreamHandler.setStream` | Innermost until return | Changing the stream acquires the handler lock before entering `try`. | `stream-set` |
| `FileHandler.close` | Innermost until return | Closing the file acquires the handler lock before entering `try`. | `file-close` |
| `logging._acquireLock` and logging package callers that reference it | Innermost until return | The module lock can be acquired before its caller installs `finally`, including in logger lookup, handler mutation and level-cache invalidation. The caller code objects are collected at import on Python versions that define the helper. | `logging-acquire`, `is-enabled`, `test_signal_keeps_logging_module_lock_balanced` |
| `logging._releaseLock` | Innermost until return | Interrupting the release can leave the module lock held. | `logging-release` |
| `Thread.start` | Anywhere on the stack for up to one second | Startup can be interrupted after adding a thread to `_limbo` or before it finishes registering itself. | `thread-start`, `park-start` |
| `block_shutdown_retry_for_children` | Anywhere on the stack for up to one second | The mask can change before the restoration `finally` is installed, leaving retries blocked in the parent. | `child-mask` |

An "until return" frame stays protected for as long as it is innermost. If the main
thread stays blocked there before acknowledgement, retries keep deferring and the
watchdog forces exit at `manager.signal_ack_timeout`. This scope is wider than the
lock hazard in `Condition.__enter__`, `Handler.acquire`, `StreamHandler.flush`, and
`FileHandler.close`: unwinding while still waiting to acquire the lock is safe, and
the stream flush and close calls already have lock-release cleanup. The gap after
acquisition and before cleanup is armed remains unsafe. The whole
`Condition._acquire_restore` frame needs protection because unwinding before it
reacquires a plain lock can make the caller release another thread's lock.
The four broader guards have no `Condition.wait`-style bytecode windows. During ordinary
pipeline logging, the main thread uses a queue handler that does not wait for queue space,
the listener handles stream I/O, and condition locks are normally held briefly. Enqueue
can still contend for a lock, and the main thread flushes and closes file handlers after
acknowledgement, when the cleanup deadline already applies.

### Cleanup order

`cleanup_all()` (idempotent, lock-guarded) tears down in a strict order — each stage may
still need the ones after it:

1. **Processes** — before shared memory: the producer's workers hold attachments to the
   background-plate block.
2. **Pools** — stop managed multiprocessing pools and any registered plot pools before shared
   memory is released.
   After the pools stop, remove the process's registered temporaries, including `.tmp.keras`
   files from an interrupted VAE model save. Model saves sweep abandoned temporaries for the
   files they publish.
3. **Shared memory** — nothing is attached anymore; unlink + verify.
4. **Monitor** — stopping it triggers the final resource plot, which *queries the DB*.
5. **Database** — final buffer flush; nothing writes after this.
6. **Logger** — last, so every earlier stage could still log. Nothing can log after it stops.

The dashboard group is stopped before managed processes and pools. The command boundary
explicitly calls `cleanup_all()` before interpreter shutdown so the service threads finish
before the interpreter waits on them.

## Resource monitor

A 1 Hz background thread (`monitor.monitor_interval`) sampling into the `system_resources`
table ([`DATABASE.md`](DATABASE.md)) via the normal write queue:

| Metric (`resource_type` / `resource_name`) | Source |
| --- | --- |
| `cpu / system_total`, `ram / system_total` | `psutil.cpu_percent()`, `psutil.virtual_memory().percent` |
| `cpu / process_tree`, `ram / process_tree` | `get_process_tree_stats()` over the main process + all descendants |
| `gpu / {name}_utilization`, `gpu / {name}_memory` | `nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total` per device |

### Process-tree memory accounting

On Linux 4.5 and later, `get_process_tree_stats()` reads three resident-memory counters
from `/proc/<pid>/status`. Summing `RssAnon` across the tree counts anonymous memory exactly
for processes started by spawn (the round-data producer and its workers, and the pool of
the injection-recovery tool) or by forkserver (the plot pool). The pools that
`ResourceManager.create_pool` builds use `multiprocessing.Pool` with the default start
method, which is fork on Linux through Python 3.13: the legacy generator's pool,
in-process v2 generation and the preprocessing pools. A forked worker also counts inherited
anonymous pages it has yet to write, so the sum is capped by `AnonPages` from
`/proc/meminfo` when available. On a node used only by the run, that cap is approximately
the tree's own anonymous memory (it also holds the node's services and the launching
shell); a value below the largest single process's `RssAnon` cannot be the machine's and is
ignored. In a cluster measurement, a parent with 1,042 MiB and eight idle forked children
had a tree `RssAnon` sum of 9,378 MiB for a footprint of about 1,042 MiB, with each child
reporting 1,042 MiB of `RssAnon` and 117 MiB of `Pss_Anon`.

The estimate adds the largest `RssFile` and largest `RssShmem`, which can come from different
processes. Each kind of shared memory is counted once by its largest user, a lower bound for
that part. Legacy generation workers use shared-memory background plates, while generator v2
workers map file-backed shards with `np.load(..., mmap_mode="r")`. When the trainer's round
arrays supply the largest `RssFile`, the workers' file-backed mappings add nothing to that part.

If the counters are unavailable for a process, its RSS is added separately from the capped
anonymous sum. On a platform without the counters, the resulting sum of RSS can count shared
memory several times.

The monitor records the estimate as a percentage of system RAM, and cleanup uses the same
estimate in GB. CPU is normalized against the system core count, so 100 % means "all cores busy".
See [`KNOWN_ISSUES.md`](../KNOWN_ISSUES.md) for the CPU undercount fix (#6) and the negative
memory-freed reading (#11).

Proportional Set Size (PSS) requires a page-table walk under the process's address-space lock.
Reading the resident counters uses values the kernel already keeps. For a trainer with 145 GB
mapped, one `smaps_rollup` reading took 1.7 to 2.7 s, and one `status` reading took 4 ms.
With round data from the background producer, epochs took 141 to 148 s with PSS and 81 s
with the counters described here (the median of epochs 5 to 8; 79 to 88 s over epochs 2
to 8). A one-line stand-in that first confirmed the cause, with psutil's RSS reading,
measured 72 s (64 to 76 s) in an earlier launch, and one launch that generated its round
data in-process took 182 s per epoch with PSS. [Issue #617](https://github.com/zachtheyek/Aetherscan/issues/617)

### The shutdown plot

The package defaults an unset or empty `MPLBACKEND` to `Agg` for headless plotting, including
training plots. This takes effect when `aetherscan` is imported before Matplotlib, as the pipeline
entry point guarantees. A nonempty `MPLBACKEND` takes precedence, and programs that import
Matplotlib first keep their backend. The monitor renders its own figure with an Agg canvas.

Cleanup stops sampling first, within `monitor.stop_monitor_timeout` (default 10 s), then
logs its outcome separately from the final plot. The plot has its own budget because it can
take longer than sampling takes to stop: in a local SQLite probe with 300,000 rows, the
resource query took 1.4 s and rendering took 2.0 s, and with a busy writer `db.flush()`
alone took 9 s.
If the sampler stalls past its timeout, cleanup still renders the plot with sample writes disabled.

`monitor.final_plot_timeout` (default 60 s) gives one budget to the database queries, flush
wait, Agg rendering, and Slack upload. If rendering times out, the cleanup caller logs one
WARNING with the plot and sampling outcomes. Sampling stops
queuing writes before the caller joins the sampler. The plot worker renders to memory and
the database writer owns the flush under its normal shutdown rules. The cleanup caller
publishes the completed PNG and waits for the Slack upload only for the remaining budget.
If the upload overruns, cleanup logs one WARNING and continues. An upload that outlives
the budget keeps running on a daemon thread until it finishes or the process exits, and
the Slack handler's own diagnostics can still reach the original stderr. The sampler and
plot worker also run as daemons.

`_save_plot()` queries the run's samples —
decimated per series since #301 (`db.query_system_resource_decimated`, ≤ 4,096
uniformly-strided points per `(resource_type, resource_name)` line: a multi-week run holds
tens of millions of rows while the plot renders ~2 k px wide, and materializing them all
cost a multi-GB teardown RAM spike; see [`DATABASE.md`](DATABASE.md)) — and renders
`plots/resource_utilization_{tag}.png` — three stacked, time-aligned panels:

1. **CPU** — Aetherscan process tree (filled) vs system total.
2. **RAM** — same pair; the gap between them is other users/jobs on the node.
3. **GPU** — per-device utilization (solid, left axis) and memory (dashed, right axis) on a
   shared twin-axis panel with a combined legend.

The x-axis is minutes since monitor start, so the panels line up with the log timeline: data
generation reads as CPU plateaus, epochs as GPU bands, per-cadence inference as alternating
CPU/GPU activity. The figure is uploaded to the run's Slack thread like every other plot.
Missing stretches in the panels are a known symptom
([`KNOWN_ISSUES.md`](../KNOWN_ISSUES.md) #10).

### Stage annotations

When `monitor.annotate_stages` is enabled (config default `True`), `_save_plot()` overlays the
run's pipeline-stage spans with **one** dashed, semi-transparent
`dimgray` vertical line per span end (a figure-level `ConnectionPatch`, #280) spanning
continuously from the top of the CPU panel to the bottom of the GPU panel — crossing the
inter-panel gaps instead of rendering as three clipped per-panel segments (the panels share
an x-axis, so one data-coordinate x value is valid for all of them). Figure-level artists
draw over panel contents, hence dashed and lighter (alpha 0.4) than the old per-panel solid
lines so titles and tick labels stay readable underneath. The leaf
stage name is labeled once, just left of each line and angled 30° from horizontal, on the
**CPU (top) panel only** so the other panels stay uncluttered. This turns the utilization curves
into a self-explaining timeline: the region ending at a `round_03` line is round 3 data
generation, the region ending at an `epochs` line is training, and so on. The spans come from
the `pipeline_stages` table written by the always-on stage timers — see
[`BENCHMARKING.md`](BENCHMARKING.md) for the timers and [`DATABASE.md`](DATABASE.md#pipeline_stages-stage-timers-schema-v4)
for the table.

Two details keep it readable and correct:

- **Depth ≤ 2 only.** `select_annotation_spans` keeps spans whose dot-name has at most two
  components (`train.round_03`, not `train.round_03.epochs`) — the deep per-ON-file and
  encode/rf sub-stages stay report-tool-only so the panels don't drown in divider lines. Every
  line uses the same `dimgray` color (`_ANNOTATION_COLOR`) and is labeled (once, on the CPU
  panel) with the leaf component (`round_03`).
- **Flush before the span query.** The method calls `db.flush()` so spans recorded moments
  before shutdown (`rf_plots`, `inference.viz`) make it onto the plot. This is safe because
  the writer thread outlives the monitor in the cleanup order. If the flush does not complete,
  the plot still draws the spans already in the database, and the INFO summary says the newest
  spans may be missing. An annotation failure is reported as one WARNING after rendering.

Training records `train.final_save` before `train.rf_plots` so the models and config are
available during long diagnostics. Optional Hugging Face upload follows the plots.

## Live monitoring dashboard

An auto-launched Streamlit app ([`src/aetherscan/dashboard.py`](../src/aetherscan/dashboard.py))
gives a live view of a run without waiting for the shutdown plot. `launch_dashboard()`
([`src/aetherscan/dashboard_launcher.py`](../src/aetherscan/dashboard_launcher.py)) spawns it
from `main.py` at run start, gated on `config.monitor.dashboard_enabled` (default `True`) and
bound to `config.monitor.dashboard_address` (default `127.0.0.1`) and
`config.monitor.dashboard_port` (default `8501`). It reads every plot the DB can reconstruct
plus a PNG gallery.

- **First-class RF tab.** Alongside the beta-VAE views, the dashboard surfaces the RF stage's
  eval metrics as a dedicated **RF** tab: metric tiles (accuracy, ROC-AUC, average precision,
  Brier score), binary + sub-type confusion heatmaps, per-sub-type accuracy bars, the
  ensemble-accuracy-vs-tree-count curve, and val P(true) confidence quantiles. These are
  driven by the scalars and `ensemble_val_accuracy` series that `train.py` writes to
  `training_stats` under `model_name='rf'` (see [`DATABASE.md`](DATABASE.md) and
  [`TRAINING_PIPELINE.md`](TRAINING_PIPELINE.md)); the SHAP, decision-boundary, and
  calibration figures stay available under the PNG gallery.
- **Served headless.** Use `ssh -L 8501:localhost:8501 <cluster-host>` to reach the default bind
  from your local browser. The launcher logs the bind address and prints the forwarding command
  for loopback addresses.
- **Configure the launcher.** Both subcommands accept `--dashboard` / `--no-dashboard`,
  `--dashboard-port`, and `--dashboard-address`. A non-loopback bind exposes an unauthenticated
  dashboard and triggers a warning.
- **Bind address precedence.** The pipeline and the console script always pass the bind address
  on Streamlit's command line, which takes precedence over `STREAMLIT_SERVER_ADDRESS` and
  `.streamlit/config.toml`. Use `--dashboard-address` for the pipeline or `--server.address`
  for `aetherscan-dashboard` to change the bind address.
  With Docker or Podman port publishing, a dashboard bound to loopback inside the container stays
  reachable only inside that container. For host access, pass `--dashboard-address 0.0.0.0` and
  publish to the host's loopback with `-p 127.0.0.1:8501:8501`.
- **Fully guarded.** A missing `streamlit` (it lives in the optional `dashboard` extra) or any
  spawn failure only warns and never aborts the run — the dashboard is optional observability.
  The launcher registers the dashboard's detached process group with the command's
  ResourceManager for normal cleanup and forced shutdown.
- **Manual runs against a saved DB.** The `aetherscan-dashboard` console script
  ([`src/aetherscan/dashboard_cli.py`](../src/aetherscan/dashboard_cli.py), registered under
  `[project.scripts]`) forwards dashboard arguments to `dashboard.py`'s argparse:
  `aetherscan-dashboard --db-path /path/to/aetherscan.db --tag train_20260101_120000`. In a source checkout /
  the container (no installed entry point), run the same shim as
  `PYTHONPATH=src python -m aetherscan.dashboard_cli <args>`. Either way it re-execs
  `python -m streamlit run <packaged dashboard.py> --server.address 127.0.0.1 -- <args>`
  by default. Streamlit owns the process so `st.*` calls run inside its `ScriptRunContext`.
  Running `python -m aetherscan.dashboard` directly calls `st.*` outside a `ScriptRunContext`
  and renders nothing.
  To override the bind, pass `--server.address <address>` or
  `--server.address=<address>` before the optional `--`. The shim forwards dashboard arguments
  (`--db-path` / `--tag` / `--plots-dir` / `--refresh`) to the dashboard script. For other
  Streamlit options, run Streamlit directly and specify the bind address:
  `python -m streamlit run <packaged dashboard.py> --server.address 127.0.0.1 --server.port 9000 -- --db-path … --tag …`.
