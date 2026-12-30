# Compiling training backgrounds

Use [`utils/compile_backgrounds.py`](../utils/compile_backgrounds.py) to cut native-resolution
stamps from real cadences for training and evaluation. The compiler runs on the CPU and reads
the catalog and HDF5 inputs in place. It uses the
[inference catalog format](INFERENCE_PIPELINE.md) and preserves ABACAD row order.
The library lives in [`backgrounds.py`](../src/aetherscan/backgrounds.py).

## Cluster smoke run

From the checkout root, with `complete_cadences_catalog.csv` in the checkout and its
HDF5 paths accessible under `/datag`:

```bash
AETHERSCAN_EXTRA_BINDS=/datag ./utils/run_container.sh sh -c '
  python utils/compile_backgrounds.py --catalog complete_cadences_catalog.csv \
    --out-dir "$AETHERSCAN_OUTPUT_PATH/backgrounds_466_v4_smoke" \
    --cadences-per-band 2 --channels-per-cadence 2 \
    --random-per-channel 5 --hits-per-channel 5 --seed 466 \
    --workers 2 --read-timeout-s 60 \
    --pfb-cache-dir "$AETHERSCAN_DATA_PATH/cache/pfb" \
    --exclude-targets HIP13402 --exclude-groups AGBT16A_999_212
'
```

Run with the active Aetherscan environment when launching Python directly. The library
and `--help` import without TensorFlow. Compilation imports the shared inference
preprocessing module, which imports TensorFlow through its runtime monitor. The
compiler uses neither models nor accelerators.

## Cadence selection and exclusions

Partition by observing session to keep shared observations and same-epoch interference in
one split. Sliding cadences can share observations even when their ordered path lists differ.
`--partition-by` selects the grouping column (default `Session`), and `--stratify-by`
selects the stratification column (default `Band`). Both values must be constant within a
cadence. Compilation fails if the same resolved HDF5 path belongs to more than one
partition group. The error lists the resolved path and one catalog path per group.
The check follows symbolic links. Shard provenance retains the catalog paths.

The compiler draws from catalog groups with exactly six rows. An unspliced multi-node
group, which inference searches as one stream per backend node, is not sampled
([#616](https://github.com/zachtheyek/Aetherscan/issues/616)).

The compiler visits groups round-robin within each band, with seeded group and within-group
orders. Each pass visits up to one cadence per group. A skipped cadence leaves room for
another cadence until the band quota is met or the band runs out. Identical ordered
path lists are deduplicated, including aliases of an excluded cadence. Within a cadence,
the compiler samples distinct coarse channels, up to the number available.

`--exclude-targets` and `--exclude-targets-file` (one name per line) match the catalog
target and every observation header's `source_name`. Target matching folds case and removes
whitespace, underscores and hyphens. `--exclude-groups` matches partition column values after
trimming and folding case. A target exclusion is unmatched when it matches no catalog
target and no header among cadences examined for sampling. A group exclusion is unmatched
when it matches no catalog partition group. Warnings and the manifest report this scope
and the number of cadences examined. That count includes skipped sampling candidates
with a recorded outcome. The compiler opens headers only for sampling candidates and
finalizes the manifest without a separate header audit.

## Stamps and provenance

Before sampling, each cadence must have six finite `tstart` values in strictly increasing
order and a finite, positive `tsamp` in every header. Each observation must start at or
after the latest end time of all earlier files. A file's end is its start plus its full
dataset row count times its own `tsamp`.
Overlap details report the two file paths and the compared start and end times in MJD.
Shared geometry validation checks for a finite, nonzero frequency increment. The manifest
records unusable timing or frequency increments as `invalid_observation` and names the
offending file.

The training shard format requires exactly six observations per cadence. The compiler
rejects other `inference.cadence_expected_obs` settings at startup.

Each coarse-channel read takes the first `data.time_bins` rows of polarization 0. The
compiler uses shared geometry validation and the production detection window, step, DC
interpolation and bandpass correction. PFB responses are mapped from inference's
`{data_path}/cache/pfb/` by default. Use `--pfb-cache-dir` to supply a different directory
containing inference-generated responses. The compiler checks shape, dtype and finiteness
and uses a valid cached array directly. A missing or invalid entry triggers one generation
at a time, with an INFO message giving the geometry and FFT length before each calculation.
Cold generation can still need inference's full-band FFT workspace. Inference verifies
cached values against its computed response.

Random stamp centres are uniform across the sampled coarse channel. Hit stamp centres are
the **start bins** of windows that strictly exceed the ON k² threshold (default 512).
Both categories discard placements outside the file. A valid stamp can span coarse
channels. Workers keep one coarse channel per observation in memory and read any missing
stamp slices directly. Hit sampling visits populated logarithmic k² bins in seeded random
order and separates hit starts by at least one stamp width within a sampled coarse channel.
Dense hits can yield fewer than requested. The detection statistic uses a processed copy.
The stamps contain original power in file frequency order.

- `backgrounds_<source_id>.npy` and its paired `.csv` form one shard per cadence. The array
  is float32 with shape `(n, 6, 16, 4096)` at production defaults. CSV row `i` describes
  array row `i`. Cadences yielding no plates are recorded as `no_stamps`.
- `source_id` hashes the ordered absolute HDF5 paths. `plate_id` hashes that source ID
  and the zero-based starting fine channel in the file. `partition_group` and
  `partition_stratum` carry the chosen catalog values in plate and shard metadata.
  The CSV also stores catalog fields, path and timing lists, available row counts, signed
  channel spacing, and centre frequency on the first observation's grid.
- `hit_window_start` is the absolute triggering window index. `hit_observation` is the
  ABACAD position (0, 2 or 4) with the largest k² for that window. Both are blank for
  random plates. `k2_windows` counts complete detection windows of the sampled coarse
  channel that fall within the stamp. A crossing stamp can have fewer windows than an
  interior stamp. `max_k2_on` and `max_k2_all` summarize finite statistics from those
  windows. A missing maximum is blank.
- Per-observation noise uses the shared 3-sigma clipping definition on saved power.
  `covers_dc` includes either interpolated DC bin. `near_edge` marks stamps crossing
  a coarse-channel boundary or lying within 5% of the sampled coarse-channel edge.

Every written plate has finite, non-negative pixels, at least one nonzero pixel per
observation, and six finite, positive noise estimates. The first failing observation
determines the plate's rejection reason (`finite`, `non_negative`, `no_zero_observation`
or `noise_std`, in that order within an observation). `rejected_plates` gives these counts
per shard and in the manifest totals. A cadence with no usable plates is skipped as
`no_stamps` with its rejection counts.

The manifest declares these guarantees in `plate_checks`. A consumer that trusts the
manifest and its listed shards can rely on `plate_checks.version >= 1` in place of
scanning every pixel again for these checks.

## Read failures and resume

Each header or data read has a `--read-timeout-s` deadline. After a timeout, HDF5 error,
or reader exit, the compiler uses a fresh reader to retry the failed read up to
`--read-retries` times (default 2). A final failure records its path and error as
`read_timeout`, `read_error` or `reader_crashed`. If the number of consecutive cadence
read failures reaches `--max-consecutive-read-failures` (default 10), compilation stops
and leaves that streak pending. Resume attempts the streak again in the same order.

The manifest records the tool version, catalog SHA-256, effective sampling arguments
and settings, counts, skipped cadences, and SHA-256 hashes for each registered shard.
The compiler fsyncs shard files and directories before registering them. It writes an
initial manifest and checkpoints progress at most once per `--manifest-interval-s`
seconds (default 30). It also checkpoints at completion and on a sampling error.
The first SIGINT or SIGTERM waits for the cadence in flight, publishes any shard from
that cadence, and checkpoints. Other active workers may still be finishing. A second
SIGINT or SIGTERM terminates the process immediately. At most the progress since the last
checkpoint is lost.
The second signal leaves reader subprocesses running. They exit when their pipes close,
but a reader blocked on a stalled filesystem stays until its read returns. Readers run
in their own sessions, so the terminal's signal does not reach them.
On resume, the compiler rebuilds and atomically replaces any published shard absent
from that checkpoint. Resume verifies the recorded hashes,
rebuilding missing or corrupt shards. The tool version, catalog hash and
content-changing settings must match. Worker count, timeout, retries, paths and git
commit are recorded per invocation. Relative observation paths resolve against the
working directory of the original invocation. The PFB cache directory is recorded per
invocation and can change on resume. Tool version 4 checks overlap using every row in
the observation. Runs created with version 3 or earlier require a new output directory.

For the smoke run, check that the manifest is complete, that the exclusions matched or
are listed as unmatched, and that there are up to two shards per band from distinct
sessions where available. Expect up to ten random and ten hit plates per two-channel
cadence. Check the hashes and compare a CSV row and array row against the listed HDF5
slice. For hits, check that `hit_window_start == start_fine_channel + 2048` and
`hit_observation` is ON. Check that crossing stamps have valid file bounds and fewer
`k2_windows` than interior stamps. Rerun and confirm healthy shards retain their hashes
and modification times. With the survey cache populated, expect shards to appear without
a `Generating PFB response` message. If that message appears, check the reported geometry
and cache directory.

## Splitting by partition group

```python
from aetherscan.backgrounds import assign_partitions, load_background_shards

shards, metadata = load_background_shards("backgrounds_466_v4_smoke")
partitions, summary = assign_partitions(metadata, salt=466)
metadata["partition"] = metadata["partition_group"].map(partitions)
```

The loader requires a completed output directory whose tool version matches the loader's.
Resume an interrupted compile with the same arguments before loading. The loader
concatenates the shards' CSV rows in manifest order and returns the arrays as a read-only
sequence: `shards[i]`, or iterating, memory-maps that shard, and nothing stays open in
between. Every index is a fresh map, so keep the one in use. A full catalog compiles to
more shards than a process may have files open (1,024 by default), so hold only the
shards in use: training start-up reads them one after another, and each generation worker
keeps eight open (nine while it swaps one in). A compile is expected not to change while
it is in use. The sequence refuses a shard whose row count differs from the one it was
loaded with, which covers training start-up; the generation workers reopen shards by path
for the whole run and rely on the directory staying as it was.
The default probabilities are 70% train, 15% validation, and 15% test. The initial
assignment hashes each group with the salt independently. A group belongs to the stratum
where it has the most distinct cadences, with alphabetical ties. A stratum with at least
as many home groups as partitions with a positive fraction fills every such partition.
For each empty partition, the repair moves the group with the smallest hash from the
partition that currently holds the most home groups. Ties favor the partition with the
largest configured fraction (train by default), then the name that sorts first.
Each move updates the counts, and a partition keeps its last group. Moving a group also
moves its cadences in other strata to the new partition. This repair is the only case
where adding groups can change an existing assignment. The rule is part of the consuming
code, so consumers that need a fixed split across code versions must record the assignments
they used.

The summary reports group, cadence and plate counts and realised fractions both overall and
per stratum, so the effect of a repair is visible across strata. It also lists any repairs.
Cadences and plates count in their own strata. A plate fraction below half or above twice
the target in any stratum logs a warning.

### Consuming the compiled set in training

Pass the compiler output directory as `--background-dir` to `train --generator v2`
with an explicit shared `--normalization`. The loader requires a completed manifest from
the current compiler version. When the manifest declares `plate_checks.version >= 1`,
training trusts the compiler's pixel checks. If a supported manifest lacks that declaration,
training checks for non-finite values, negatives and all-zero observations and logs the scan duration. It always checks the metadata, including all six start times, their
order and overlap, the sample duration, signed channel step and all six noise estimates.
Each rejection reason has a count in the log. The round manifest keeps the affected plate
IDs by reason in the top-level `rejected_plates` field. For reuse, it compares
`rejection_counts` and `rejected_plates_sha256`, the SHA-256 of the compact JSON mapping
with sorted reasons and sorted IDs within each reason. A plate can contribute to several
reason counts. Start-up requires usable plates in all three session partitions.
Use `--partition-by Session` when compiling,
or a grouping that keeps every observing session in just one assigned partition.
See [Generator v2](TRAINING_PIPELINE.md#generator-v2) for generation and RF evaluation.
