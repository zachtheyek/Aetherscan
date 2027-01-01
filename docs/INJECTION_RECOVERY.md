# Injection recovery

`utils/injection_recovery.py` measures how often a narrowband signal inserted into a real
cadence produces a candidate. ETI trials inject into the three ON observations. All-six RFI
controls inject into every observation with the panel amplitudes drawn by signal model v2.
The curves describe the selected cadences, placements, signal family, and the configured
operating point. Interference in the survey has other morphologies, and these measurements
do not estimate the survey false-positive rate.

## Run on the cluster

Use a held-out inference-format catalog with six observations in ABACAD row order. Exclude
training targets and sessions and approve the held-out set before running. Keep the published
Ma et al. (2023) candidate hosts and sessions out of recovery development, tuning, and tests.

```bash
AETHERSCAN_EXTRA_BINDS=/datag ./utils/run_container.sh python utils/injection_recovery.py \
  --catalog /path/to/held_out.csv --cadences-per-band 4 \
  --exclude-targets-file /path/to/excluded_targets.txt --exclude-groups SESSION_A SESSION_B \
  --encoder-path /path/to/vae_encoder_TAG.keras \
  --rf-path /path/to/random_forest_TAG.joblib --config-path /path/to/config_TAG.json \
  --seed 11 --workers 8 --output-dir /path/to/recovery
```

The example asks for eight detection workers, which is what the measurements under
[What a run costs](#what-a-run-costs) used. `--workers` defaults to one, the
conservative choice on a shared node.

The three model files are local. Calibration, when active, loads the matching
`rf_calibrator_TAG.joblib` next to the forest. Target exclusions ignore case, whitespace,
underscores and hyphens. Group exclusions are case-insensitive and use the `Session` column
by default, or the column named in `--partition-by`. The sampler draws independently per band
from the eligible set. Use `--cadence TARGET BAND SESSION ID` repeatedly to name catalog
cadences, or `--band BAND --h5-files A B A2 C A3 D` for six explicit paths.
Use the same path spelling and working directory as inference for path-keyed Monte Carlo draws.
`--seed` controls which cadences and injections are sampled. `--inference-seed` controls
the production inference seed and defaults to the production configuration default.
The curves describe production runs with that inference seed. An unseeded production
run cannot be matched.

The cascade settings default to the saved model config layered over production defaults.
Use the production flag names to match inference overrides, including `--overlap-search`,
`--overlap-fraction`, `--detection-window-size`, `--detection-step-size`, `--stamp-width`,
`--store-downsampled-stamps`, `--spline-order`, and `--pfb-taps-per-channel`.
The stamp width must match the model's saved width.

`--snr`, `--drift-edges`, `--width-edges`, `--kinds`, and `--injections-per-cell`
control the grid. Drift has an exactly zero cell plus separate negative and positive cells.
The first nonzero class is strictly below its slow cutoff in magnitude. FWHM draws are
log-uniform within each width class. The tool uses the saved v2 injection spec when present,
or the default v2 spec. `--spec` can load a complete spec JSON and `--snr-definition` can
select its S/N axis. A custom spec with different drift, width, or S/N bounds may require
the corresponding grid flags. Run `--help` for the defaults.

Trials are allocated across selected cadences before opening the files. Each cadence uses
the actual observation start times, integration duration, and signed channel step. The
reference bin is the closest native bin to the track at the midpoint of the cadence.
Its distance from either coarse edge must be at least one stamp width plus the overlap
offset. The active track and rendered support must fit inside the local reference plate
and on one side of the bins used by DC interpolation. Placement also requires a usable
clean background plate. The generator v2 convention uses the median of six clipped
native-pixel noise estimates and converts line S/N to line power with that noise
reference and the row count. Matched S/N is calibrated on the reference plate at the
model's averaging factor. The actual production stamps may use a different averaging
phase or contain only part of the track. Integer samples truncate towards zero and
saturate at the dataset limits. Floating samples are rounded to the dataset dtype.

## Cascade proposal, scoring, and interactions

The raw hit flag answers the location probe's pre-merge proposal question. The actual
proposal flag requires a covering production stamp after the cadence-wide greedy merge.
The tool extracts and scores the covering starts, including overlap placements, and
calls a trial a candidate if any covering stamp passes the configured decision rule.
The cutoff is strict in float32. Under the deterministic rule a candidate may be below
the screen when the classification cutoff is lower than the screen. A proposed stamp
that fails production input validation is flagged in the record.

The baseline takes one energy-detection pass over the cadence. Each injection pass has
at most one injection per coarse channel and reruns energy detection only in the changed
channels. It reuses the baseline energy hits elsewhere. `--channels-per-pass` defaults to
eight to bound the amount of scoring work and overlays per pass while retaining parallel
channel work. `--workers` defaults to one and processes observation/channel reads
independently. Raw samples are read from the original files and overlays are rendered in
memory for the current pass.

## On the tile grid

`--proposal tile_grid` measures recovery when production scores the regular grid of
fully contained tiles. As with cascade stamps, a tile must cover the reference bin to
count, even when another tile contains part of the signal. A trial is recovered if any
covering tile is a candidate. With the default half-width stride, two tiles cover an
interior reference bin and together span the whole injection plate. Turning off overlap
gives one tile per placed injection. Both counts are for receiver skipping off: with it
on, a tile wholly inside a skipped region is not on the grid, so a reference bin next to
an edge can have one covering tile, or none. When a covering tile is searchable,
`proposed` is true and the baseline scores the same tiles on clean data.

Placement keeps the reference bin at least one stamp width plus the overlap offset from
either edge of its coarse channel. Every covering tile stays inside that channel. Each
pass allows only one injection per coarse channel, so `joint` equals `injected`.

For the response by position inside a tile, use each covering tile's own `is_candidate`
at its `reference_offset`. At the default overlap, one trial contributes two tile
outcomes (fewer next to a skipped region). The trial verdict combines them and belongs to
no single offset. Grid recovery has one outcome per trial, which can be grouped by
`reference_bin` modulo the grid step.
For a drifting signal, `reference_offset` locates the reference bin at the cadence midpoint.

Counts per offset are dependent because tiles in a trial share the injection and trials
from a cadence share the background. The coarse-channel edge margin and the exclusion
around the DC bins determine which offsets can be sampled. Report the sampled count for
each offset and limit conclusions to sampled offsets.

With otherwise identical sampling and placement settings, the same seed gives the same
injections under both proposals, so the runs can be compared trial by trial. A cell's
numbers are part of what seeds its injections, and they are written one way whatever way
they were given: an integer-valued number as an integer (`10`, also for `--snr 10.0`). The
default grid draws what it always drew; records of an earlier format that were made from
explicitly given values pair only with cells that are written the same. In addition
to the background plates used for placement, each cadence reads only the covering tiles
on the clean and injected data.

The grid runs no energy detection and computes no bandpass response. Records use JSON
`null` for the energy-detection fields and `bandpass`. The effective values of
`--stat-threshold`, `--detection-step-size`, `--spline-order`, `--pfb-taps-per-channel`,
and `--bandpass-method` have no effect on valid grid results. Those values are part of
run provenance, so changing any of them requires a fresh output directory.
`--workers` is unused and omitted from provenance. `--detection-window-size` still
enters cadence geometry validation, as in production.

## Receiver-region skipping

The tool honors `inference.skip_receiver_regions` in the saved config for both proposals.
It uses the cadence's band label and resolved frequency axis. A coarse channel, detection
window, stamp, or tile is skipped only if its whole closed extent lies in a skipped region.
Extents that straddle a boundary are searched. An unknown band label skips nothing: the
tool says so once per band on the console, and the run's provenance (`receiver_regions` in
`run.json` and in the summary) records, for each band of the run, whether the table knows
it and the range and notches applied. See
[receiver-region skipping in preprocessing](PREPROCESSING.md#receiver-region-skipping).

With the same inputs and seed, switching the setting leaves the placements and injected
signals identical. Use a separate output directory for each setting to compare trials.

## What a run costs

In cascade mode, the baseline pass reads every coarse channel of the three ON observations
once. Each injection then reads its own coarse channel of the three ON observations again
for detection with the overlay, and spans of all six observations for its background plate
and for each distinct covering stamp it scores. With receiver-region skipping on, the
baseline pass and the detection reads leave out the coarse channels the search does not
read. GBT-style files with chunks of shape
`(1, 1, 1048576)` store one full coarse channel per time row, so a span read decompresses
the same chunks as a whole-channel read: about 15 to 27 slice reads per injection with
one to three scored stamps. That counts decompressions, not time: a span read copies out
far less than a whole-channel read and is quicker (about 0.04 s against 0.065 s).

What that costs was measured on blpc3 on one L-band cadence (512 coarse channels, six
48 GB files on GlusterFS, release container, the released model), with 168 injections,
while the machine carried a load of about 22:

| Stage | One worker | Eight workers |
| --- | --- | --- |
| Whole run, files in the page cache | 742 s | 439 s |
| Opening the cadence: the PFB response, once per geometry, in the parent | 180 s | 188 s |
| Baseline detection, 1,536 channel slices | 312 s | 80 s |
| The 23 injection passes | 208 s | 125 s |
| Of which detection in the changed channels, 504 slices | 118 s | 34 s |
| Of which stamp extraction and scoring | 80 s | 80 s |
| Placing the 168 injections (their background plates) | 38 s | 38 s |

- **Reading is cheap once the files are in the page cache and dominant when they are
  not.** One coarse-channel slice (64 MB of float32, about 48 MB stored) took 0.065 s to
  read and decompress warm and about 1.5 s cold, which is about 30 MB/s from the archive
  for a single reader taking channels in scattered order. With one worker, a run that
  found the files cold took 3,025 s and later runs of the same grid 742 to 925 s. A cold
  run reads the 16 time rows it uses from every coarse channel of the three ON files
  (about 73 GB here) and three OFF slices per injected channel; it takes the channels in
  file order, and the time it lost to a warm run of the same kind (3,025 s against 821 s)
  comes to about 1.1 s for each of the 2,040 slices it reads first (512 x 3 ON, 168 x 3
  OFF).
- **`--workers` parallelises detection**, which is the baseline pass and the changed
  channels of each pass: about four times faster with eight workers on a busy machine.
  The PFB response, the plates, the stamps and the scoring run in the parent either way.
- **Keeping decompressed slices does not pay.** A read cache in the parent (tried for
  [#542](https://github.com/zachtheyek/Aetherscan/issues/542), up to 8 GiB, records
  byte-identical) took 821 s against 791 s without it with the files equally warm, and
  925 s on a run that still found part of them cold: the operating system already keeps
  the stored bytes, and holding slices in the parent means detection cannot use the pool.
  The table says how little there was to gain: detection costs about 0.20 s a slice with
  one worker (312 s over 1,536), of which the warm read is 0.065 s, so a cache that cost
  nothing could remove at most that third.

The default trial grid averages about 1,260 injections per cadence. Each injection costs about
1.0 s with eight workers and 1.5 s with one (the run above less the PFB response and the
baseline pass, divided by 168). On top of that each cadence pays its baseline pass, and
the first cadence of a geometry in a run pays the PFB response, which is kept for the
rest of the process. With the files cached that comes to about 22 minutes per cadence
with eight workers and 36 with one, and three minutes more for the first cadence of a
geometry; the first read of the files, when they are not cached, comes on top. This
applies a cost measured at 168 injections to 1,260, which should hold: a pass carries
about as many injections there as here, and the reads grow with the injections. A
checkpoint is written per completed cadence, so an interruption costs at most one
cadence.

Each cascade curve uses the verdict with that injection alone. The tool replaces its channel's
hit lists in the clean cadence and runs the full merge. Separate coarse channels cannot
interact through DC removal, bandpass correction, or covering stamp pixels. The joint
pass additionally measures changes caused by merging all of a pass's hit lists together.
The `interactions` counts compare isolated and joint proposed and candidate flags. Changing
the pass capacity can change those counts. The cluster smoke compares all joint stamp
starts and stored pixels with ordinary inference on injected HDF5 copies, covering-stamp
scores with the scores returned by inference, and candidates with the inference database.

## Limits

With receiver skipping on, the pipeline refuses a cadence that has no searchable coarse
channel or tile (`skipped_no_searchable_channels`, `skipped_no_searchable_tiles`). The tool
still measures such a cadence, so that every trial keeps its pair in a run with the setting
off: receiver skipping alone does not discard it. Its placed trials are all
`skipped_region`; they count in `measured` and in the rates over all trials, and they are
left out of `candidate_given_searched`. Placement misses are listed as misses, as always.

For `mc_mean`, recovery is conditional on the configured screen, finite draw count,
and seed. Near the cutoff, another draw count or seed can change a verdict. The binomial
intervals concern trial outcomes under the chosen run and do not quantify this
Monte Carlo variability. Keep the production encoder batch shape, replica arrangement,
and runtime fixed for exact score comparisons. The tool's encoder batches contain only
stamps that cover injection locations. Production batches are drawn from the whole cadence.
The cluster check tests whether batch composition changes scores near the cutoff. The CPU
tests exercise staging order and size with synthetic arrays and do not test GPU arithmetic.

## Read the outputs

- **`records.jsonl`** (format version 4) contains one measured trial per line. It includes the
  cadence and reference bin, the draw and both S/N values, the line power, and the isolated, clean
  baseline, and joint stage values. Attributes distinguish `no_raw_hit`, `absorbed`,
  `invalid_stamp`, `screened_out`, `failed_decision`, and `candidate`. `no_tile` cannot occur
  for a placed injection (the placement margin keeps every reference bin inside a tile); it
  remains for a bin outside the grid. The S/N cell denotes the requested value.
  With receiver skipping on, `reference_in_skipped_region` records whether the reference
  bin itself lies in a skipped region. Its verdict has attribution `skipped_region` when the
  reference bin is in a skipped region, no kept stamp or tile covers it, and `raw_hit` is
  not true. A covering straddler uses the ordinary verdict stages. `absorbed` comes first:
  when a stamp the pipeline would place covers the bin (`raw_hit`) and merging removed its
  hit, the trial was searched, also when the bin lies in a skipped region under a
  straddling stamp.
  The signal's `f0_hz` is relative to the recorded `plate_start_bin`. Each stamp's
  `reference_offset` is its reference bin minus its start bin, in native channels from zero
  through the stamp width minus one.
  Every stamp has the same keys. Unavailable scores are JSON `null`,
  and `error` is `null` for a valid stamp. Under the deterministic rule `screened_out`
  and `failed_decision` partition the non-candidates by the screen value, which that
  rule does not use as a gate.
- **`summary.json`** gives counts and exact 95% binomial intervals for proposals, raw
  candidates, candidates given a proposal, baseline candidates, and net candidates.
  Net candidates are injected candidates whose matching baseline is clear, divided by
  all measured trials. Empty denominators produce null rates and bounds. Compare the
  requested and measured counts and inspect the placement misses, skipped cadences,
  and path-qualified read errors before using the curves. Eligible cadences outside the
  sample are listed separately in `not_sampled_cadences`. The intervals treat trials
  as binomial outcomes. For release comparisons use the same trials and account for
  dependence among trials from the same cadence.
  With receiver skipping on, `candidate_given_searched` divides the injected candidate
  count by the number of measured trials whose injected attribution is other than
  `skipped_region`.
- **`recovery_<band>.png`** plots the proposed, raw candidate, and net candidate curves
  by signed drift and FWHM, with the net candidate interval shaded.
- **`checkpoints/`** holds the fingerprinted run manifest and one atomic checkpoint per
  completed cadence. The checkpoint unit is the whole cadence: an interruption or a
  read error partway through one discards that cadence's completed passes, and the
  resume measures it again from its first injection. A default cascade cadence takes 20 to 40
  minutes with its files cached and longer on a first read (see "What a run costs"),
  which is worth knowing before a run on a shared node. Read errors are
  reported in the current summary and retried on resume. Re-run the command against
  the same directory after an interruption or read error. Use a fresh directory for
  changes to the model, completed inputs, or experiment settings. Use one CLI process
  per output directory.

The summary records artifact and catalog SHA-256 digests, effective config, the selected
cadences, sampling and inference seeds, Git commit when available, and the tool version.
Keep these with the curves for future comparisons.
