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
  --seed 11 --workers 4 --output-dir /path/to/recovery
```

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

## Proposal, scoring, and interactions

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

Each injection reads at least three coarse-channel slices for energy detection in the
ON observations, six more for its background plate, and six for each distinct covering
stamp scored in the injected or baseline context. GBT-style files with chunks of shape
`(1, 1, 1048576)` store one full coarse channel per time row, so even a narrow stamp
read decompresses the full channel for each row read. The reader opens the file anew for
each read, so the decompressed chunks cannot be reused. With one to three scored stamps
this is about 15 to 27 coarse-channel slices per injection. Repeated injections in the
same channel re-read it regardless of `--channels-per-pass`. Read reuse is tracked in
[#542](https://github.com/zachtheyek/Aetherscan/issues/542).

One measured run of 168 injections on one cadence took 28 minutes with eight workers
on blpc3 (GlusterFS). The default grid averages about 1,260 injections per cadence.
Extrapolating from that single measurement, with eight workers that would take about
three to four hours per cadence, or roughly half a day per band at four cadences per
band. A run with every default uses one worker and takes longer, by an amount bounded
by the share of the run spent in energy detection: only that stage runs in the pool.
The plate reads, the merge, the stamp reads and the scoring are serial in the parent
either way, so that share is also all that raising `--workers` can buy.

Each curve uses the verdict with that injection alone. The tool replaces its channel's
hit lists in the clean cadence and runs the full merge. Separate coarse channels cannot
interact through DC removal, bandpass correction, or covering stamp pixels. The joint
pass additionally measures changes caused by merging all of a pass's hit lists together.
The `interactions` counts compare isolated and joint proposed and candidate flags. Changing
the pass capacity can change those counts. The cluster smoke compares all joint stamp
starts and stored pixels with ordinary inference on injected HDF5 copies, covering-stamp
scores with the scores returned by inference, and candidates with the inference database.

## Limits

For `mc_mean`, recovery is conditional on the configured screen, finite draw count,
and seed. Near the cutoff, another draw count or seed can change a verdict. The binomial
intervals concern trial outcomes under the chosen run and do not quantify this
Monte Carlo variability. Keep the production encoder batch shape, replica arrangement,
and runtime fixed for exact score comparisons. The tool's encoder batches contain only
stamps that cover injection locations. Production batches are drawn from the whole cadence.
The cluster check tests whether batch composition changes scores near the cutoff. The CPU
tests exercise staging order and size with synthetic arrays and do not test GPU arithmetic.

## Read the outputs

- **`records.jsonl`** contains one measured trial per line. It includes the cadence and
  reference bin, the draw and both S/N values, the line power, and the isolated, clean
  baseline, and joint stage values. Attributes distinguish `no_raw_hit`, `absorbed`,
  `invalid_stamp`, `screened_out`, `failed_decision`, and `candidate`. The S/N cell
  denotes the requested value. The signal's `f0_hz` is relative to the recorded
  `plate_start_bin`. Every stamp has the same keys. Unavailable scores are JSON `null`,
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
- **`recovery_<band>.png`** plots the proposed, raw candidate, and net candidate curves
  by signed drift and FWHM, with the net candidate interval shaded.
- **`checkpoints/`** holds the fingerprinted run manifest and one atomic checkpoint per
  completed cadence. The checkpoint unit is the whole cadence: an interruption or a
  read error partway through one discards that cadence's completed passes, and the
  resume measures it again from its first injection. At three to four hours per
  cadence that is worth knowing before a run on a shared node. Read errors are
  reported in the current summary and retried on resume. Re-run the command against
  the same directory after an interruption or read error. Use a fresh directory for
  changes to the model, completed inputs, or experiment settings. Use one CLI process
  per output directory.

The summary records artifact and catalog SHA-256 digests, effective config, the selected
cadences, sampling and inference seeds, Git commit when available, and the tool version.
Keep these with the curves for future comparisons.
