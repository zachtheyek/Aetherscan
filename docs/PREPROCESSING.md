# Preprocessing

This document covers everything that happens to data before a model sees it, on both sides of
the pipeline: **energy detection** (inference: raw `.h5` filterbank files → stamp `.npy`
arrays), including the bandpass-flattening math (spline vs PFB) and the vectorized
D'Agostino–Pearson normality test, and **signal injection** (training: real backgrounds →
labeled synthetic cadences), plus the background/stamp loading paths. Code:
[`src/aetherscan/preprocessing.py`](../src/aetherscan/preprocessing.py),
[`src/aetherscan/pfb.py`](../src/aetherscan/pfb.py),
[`src/aetherscan/data_generation.py`](../src/aetherscan/data_generation.py).

## Energy detection (inference side)

Goal: reduce a cadence of six ~1-billion-bin observations to a few thousand
`stamp_width`-wide frequency windows worth encoding. Detection runs on the **ON-source**
observations only (ABACAD positions 0/2/4); the hits found there define the slices extracted
from all six observations, so the models see the full ON/OFF context at each hit frequency.

Per cadence (`DataPreprocessor._process_cadence`), the chain is:

```
one ordered file-major imap over all 3 ON files   (one fused pool task per coarse channel;
                                                   the PFB residual check rides the pool
                                                   alongside — #298)
    read h5 slice → remove DC spike → flatten bandpass (pfb | spline)
    → vectorized k² over sliding windows → threshold → per-channel hit list
aggregate hits → deduplicate → build stamp centers (± overlap offsets)
→ parallel memmap stamp extraction (downsample-at-extraction) → .npy + metadata .json
```

One **persistent worker pool** (started once per run by `start_energy_detection_pool()`)
serves every channel of every file of every cadence, and the extraction stage reuses it. Each
task returns only a small hit list plus a fixed-size statistic histogram — and, for the few
sampled channels of the primary ON file, the despiked channel's time-integrated spectrum
(the `want_spectrum` task flag, #301: the parent turns those into the persisted bandpass
envelopes below at zero extra `.h5` reads) — the bulky
`(time_bins, coarse_channel_width)` intermediates never leave the worker, so there is no
shared memory and no block-sized array in the parent at all
(`_energy_detect_channel_worker`). Progress logs default to ~25 % milestones per ON file
(#301 — the per-channel lines measured 62 % of a run's total, Slack-bound, log volume); an
explicit `--coarse-channel-log-interval N` restores the historical every-N-channels lines.

### Receiver-region skipping

`--skip-receiver-regions` applies to both proposals and is off by default. Energy detection
uses the catalogue's band label and the cadence's resolved frequency axis. Each extent is
closed, from its first fine channel to its last. An extent is skipped when it lies wholly
outside the receiver range or wholly inside one notch. Straddling extents are kept whole.
An unknown or missing band skips nothing and produces one warning per label per run.

- Coarse channels are filtered before any sample data is read. Detection tasks for each ON
  observation, persisted bandpass envelopes, the PFB sanity check, and the diagnostic overlay
  use the kept channels. If none remain, the status is `skipped_no_searchable_channels`.
- Detection windows in kept channels are filtered by their full width before thresholding
  and histogramming. The statistic and hit histograms and hit counts describe the searched
  windows.
- Placed stamps, including overlap flanks, are filtered before extraction and scoring.

One reader is not covered: when a sidecar has no persisted bandpass envelopes, the
post-inference bandpass figure reads a few coarse channels sampled across the whole band.

The sidecar's `receiver_regions` records `band`, `known_band`, `range_mhz`, `notches_mhz`,
`n_coarse_channels`, and `n_skipped_coarse_channels`. Channel counts are per ON observation.
The inferred manifest row carries the normalized label and both counts. With skipping
enabled, the stamp filename hashes the ordered-path identity and the four receiver fields
(`band`, `known_band`, `range_mhz`, and `notches_mhz`). Stamp reuse and inference also verify
these fields against the current catalogue and table, and check that the counts are valid.
A corrected band label therefore leaves the earlier label's published stamp file and
sidecar in the shared `ed_<fingerprint12>/` directory. They are never reused, and the cache
sweep only reclaims abandoned temporary files, so they stay until they are removed by
hand. The manifest rows recorded under the earlier name are handled at resume (see
[the streaming loop](INFERENCE_PIPELINE.md#the-streaming-loop)).

### Cadence geometry and time rows

Preprocessing reads the headers and shapes of all six observations before energy detection.
For each file, a positive integer header `nfpc` that divides `nchans` gives the fine
channels per coarse channel. Otherwise the width is
`round(inference.coarse_channel_bandwidth_mhz / abs(foff))` with both frequencies in MHz.
The estimate must divide `nchans` and have less than `1e-4` relative rounding error. Use
`--coarse-channel-bandwidth-mhz` for a different backend and retain per-file width
agreement checks. The default 2.9296875 MHz bandwidth resolves both archive widths
(1 048 576 and 1 033 216 fine bins). If both calculations yield valid widths and disagree,
preprocessing warns with the file name and both widths, and uses `nfpc`. If the files
do not resolve to one width, preprocessing records `skipped_unresolved_channelisation`
and logs the per-file header values and the assumed bandwidth. Use `--coarse-channel-width` when you know the fine
channels per coarse channel. The resolved or overridden width must be even, divide
`nchans` exactly, and be at least `--detection-window-size`. Preprocessing now refuses
products with a trailing partial coarse channel. Previous versions dropped that remainder.

Released-weights runs use the 2016 files' own width of 1 033 216 by default. Any integer
width in the saved model config is ignored. An explicit `--coarse-channel-width` sets
the width for the cadence and logs one warning if any resolved file width differs.

All six observations must have the same `nchans` and signed `foff` to `1e-9` relative
tolerance. Each file's first and last channel must be within half a fine bin of the first
ON observation's corresponding channel, allowing for floating-point rounding. A larger
difference records `skipped_grid_mismatch` and names the files. Accepted `fch1` offsets
are logged at INFO. Stamp frequency labels use the first ON observation's axis and the
files are read at matching indices without re-gridding.

Detection and extraction both use the first `data.time_bins` rows (16 by default). Any
observation with fewer rows records `skipped_short_observation` for the cadence. If a file
has extra rows, preprocessing logs truncation once at INFO. The stamp sidecar's
`geometry.rows_available` records the original row count for each path, in cadence order.

### Coarse channels and the DC spike

The resolved fine-channel width determines the coarse tiling used for DC-spike removal,
bandpass flattening and energy-detection windows.
Each coarse channel carries a 2-bin **DC spike** at its center, an FFT artifact of the
backend. `_remove_dc_spike` interpolates over it in place, pulling replacement values from
bins ±2/±3 away (the immediate neighbors are themselves contaminated; the asymmetric offsets
match the reference implementation byte-for-byte). The interpolation reaches at most ±3 bins
around the channel center, so per-channel processing touches exactly the same bins the
historical block-based implementation did.

### Bandpass flattening — spline vs PFB

The backend's polyphase filterbank imprints a scalloped passband shape onto every coarse
channel. Left in place, that shape — not astrophysics — would dominate the normality
statistic, so each channel is flattened first. The stage is pluggable
(`_get_bandpass_flattener()` returns a picklable callable shipped to the workers); two
implementations exist, selected by `--bandpass-method`:

**Spline (`spline`, the historical data-driven method).** For a channel
`X ∈ ℝ^{time_bins × W}`:

1. Time-integrate: `x̄ = mean_t X[t, :]` (shape `(W,)`).
2. Fit a cubic smoothing spline through `x̄` with interior knots every
   `W // spline_order + 1` bins (`spline_order` default 16, i.e. ~16 knots across the
   channel — smooth enough to follow the passband, too stiff to follow narrowband signals):
   `scipy.interpolate.splrep(x, x̄, t=knots[1:])`.
3. Evaluate the spline at every bin and **subtract** it from every time row:
   `X_flat = X − spl(x)`.

Cost: one spline fit per coarse channel per file, every file.

**PFB static equalization (`pfb`, the default).** The passband shape is a property of the
instrument's prototype filter, not of the data — so compute it once from the filter design
and **divide** it out ([`pfb.py`](../src/aetherscan/pfb.py), a native NumPy port of the bliss
reference implementation):

1. **Prototype filter** (`firdes`): a windowed-sinc lowpass with
   `N = taps_per_channel × num_coarse_channels` taps and cutoff `f_c = 1/num_coarse_channels`
   (critically sampled PFB):
   `h[n] = sinc(f_c · (n − (N−1)/2)) · w[n]`, `w` the Hamming window
   `0.54 − 0.46·cos(2πn/(N−1))`.
2. **Response** (`gen_coarse_channel_response`): zero-pad `h` to
   `num_coarse × fine_per_coarse` points; take the power spectrum
   `|fftshift(FFT(h_pad))|²`; drop half a fine channel from each end so the remaining band is
   an integer number of coarse-channel spans centered on channel boundaries; reshape to
   `(num_coarse − 1, fine_per_coarse)` and **sum across spans** — the fold adds in
   adjacent-channel leakage, which is why the method needs ≥ 2 coarse channels (files with one
   fall back to spline with a warning); normalize to peak 1.0. The result `H` (shape
   `(fine_per_coarse,)`) is `lru_cache`d per parameter tuple.
3. **Equalize** (`equalize_passband`): `X_flat = X / max(H, 10⁻¹⁰)` broadcast over time (the
   floor guards against a pathologically sharp filter design driving edge bins to zero).

At GBT scale the one-time FFT is an ~`n_chans`-point transform with a tens-of-GB transient,
so it runs **once in the parent**, is persisted to a content-addressed sidecar
(`{data_path}/cache/pfb/pfb_response_w{W}_c{C}_t{T}.npy`, atomic write), and workers just
read the ~8 MB file (cached per process by `_load_pfb_response`). Afterwards, flattening a
channel is a single vectorized divide — versus a fresh spline fit per channel per file.

**Why subtract-vs-divide doesn't change detection.** The spline path subtracts its fit; the
PFB path divides by `H`, leaving each channel its DC offset and a bin-dependent scale. The
detection statistic below is built from skewness and kurtosis — *central* moments (location
cancels) normalized by powers of the variance (scale cancels) — so only the bandpass *shape*
matters, and both methods remove exactly that. `taps_per_channel` (default 12, the
GBT/Breakthrough Listen value) is **instrument-dependent** and must match the backend that
produced the `.h5`; a cheap residual-flatness sanity check (`_warn_on_pfb_response_mismatch`)
flattens several sampled channels of each cadence's primary ON file with the active response
and compares the median flattened edge/mid power ratio (`pfb.edge_mid_power_ratio`) against
1.0 — i.e. it asks directly whether dividing by `H` actually flattens the data — warning once
per file when the deviation exceeds ~10 %. The sampled-channel reads ride the worker pool
alongside energy detection (#298 — the old parent-serial form idled every worker for its
band reads; the per-cadence warning semantics, including the cross-file consistency signal,
are unchanged). The warning is **informational**: the residual
still carries analog-frontend tilt and edge RFI the response doesn't model, so only a large
or consistent deviation across files points at a wrong tap count (fallback:
`--bandpass-method spline`); the threshold stays provisional until the pfb_taps-vs-backend
characterization fixes the legitimate baseline. Only the edge/mid bands of each sampled
channel are read (float32, time-integrated on read), keeping the check cheap at GBT scale.
`--bandpass-debug-plot` saves a raw-vs-flattened overlay for visual confirmation.

**Provenance of the GBT/BL parameters.** The defaults `pfb_taps_per_channel = 12`, the Hamming
window, and the sinc prototype aren't guesses: the GBT Breakthrough Listen backend PFB was
confirmed as the CASPER `GBT512` configuration — `nchan=1024, ntaps=12, width=1.0,
window=hamming, lpf=sinc` (from
[PFBPassband.jl](https://github.com/david-macmahon/PFBPassband.jl)) — which is exactly what
[`pfb.py`](../src/aetherscan/pfb.py) models. That reference config also carries a `bug=true`
flag: the CASPER coefficient generator omits the half-sample offset from the sinc argument
(`sinc((n − N/2) / nchan)` instead of the bug-free `sinc((n + 0.5 − N/2) / nchan)`,
`N = ntaps × nchan`), so the real hardware runs a sinc mis-centered by half a sample relative
to its Hamming window while `pfb.py` models the bug-free design. That deviation is quantified
and negligible (issue #180): the folded per-channel power responses agree to ~10⁻⁵ (relative)
at a typical GBT geometry (64 coarse channels, 12 taps) — bounded below 10⁻⁴ by a unit test in
[`test_pfb.py`](../tests/unit/test_pfb.py) and 3–4 orders of magnitude under the 5 %
mismatch-warning tolerance — so `pfb.py` keeps the exact bug-free form.

### The detection statistic: vectorized D'Agostino–Pearson

Narrowband signals make the flattened residuals *non-Gaussian* within a small frequency
window. Detection therefore slides a window of `detection_window_size` (256) bins with step
`detection_step_size` (128) across each flattened channel — window *j* covering columns
`[j·step, j·step + window)` — and computes D'Agostino–Pearson's k² over each window's
flattened `(time_bins × window)` sample, flagging windows with
`k² > stat_threshold` (default 2048).

The reference statistic is `scipy.stats.normaltest`:

```
k² = Z₁(g₁)² + Z₂(b₂)²   ~  χ²(df=2) under normality
```

where `g₁ = m₃/m₂^{3/2}` (sample skewness), `b₂ = m₄/m₂²` (sample kurtosis), and `Z₁`/`Z₂`
are D'Agostino's and Anscombe–Glynn's normalizing transforms. Calling `normaltest` per window
in Python — ~8 190 windows per channel × 3 ON files × hundreds of channels, several array
allocations each — was the single largest cost of inference. `_sliding_normality_k2`
computes the identical statistic in closed form:

1. **Constant n.** Every window has `n = time_bins × window_size` samples (4 096 at
   defaults), so every n-dependent constant in `Z₁`/`Z₂` is a scalar computed once.
2. **Conditioning shift.** The channel mean is subtracted up front — central moments are
   shift-invariant, and the `S₂/n − mean²`-style differencing below loses precision when
   `|mean| ≫ std` (flattened residuals are near-zero-mean anyway; the shift makes it
   unconditional).
3. **Per-column power sums.** `p_k[c] = Σ_t X[t,c]^k` for k = 1..4, accumulated row-by-row in
   float64 (temporaries stay at `(W,)`).
4. **Block → window sums.** Columns are aggregated into blocks of size `step` (fast path,
   when `step | window` — the default 128 | 256) or `gcd(window, step)` (general path), via
   `np.add.reduceat`; window sums `S₁..S₄` are then length-`window/block` moving sums over
   the block sums, sampled every `step/block` blocks — one entry per window, no long
   cumulative accumulation.
5. **Raw → central moments.** With `μ = S₁/n`:
   `m₂ = S₂/n − μ²`, `m₃ = S₃/n − 3μ(S₂/n) + 2μ³`,
   `m₄ = S₄/n − 4μ(S₃/n) + 6μ²(S₂/n) − 3μ⁴`.
6. **Z transforms.** Elementwise transcriptions of
   `scipy.stats._stats_py::skewtest/kurtosistest` (variable names follow scipy), then
   `k² = Z₁² + Z₂²`. Zero-variance windows are forced to NaN, matching scipy (and preventing
   a tiny negative `m₂` from float cancellation fabricating a huge k²).

The per-window Python/scipy overhead collapses into a handful of large ndarray operations.
Equivalence is pinned by unit tests (`tests/unit/test_preprocessing.py`) to
`rtol = 1e-9` against `scipy.stats.normaltest` across several input distributions — since the
math is exact, hit sets on identical inputs match the historical loop **exactly**. p-values
(`chi2.sf(k², 2)`) are computed only for the hit subset (they're metadata, not selection).
Each worker also folds *all* finite window statistics into a fixed 121-edge log-spaced
histogram (`ED_STAT_HIST_EDGES`, 10⁻³–10⁹) — per-channel counts add, giving the run's full
statistic distribution for `ed_stat_distributions_{tag}.png` at negligible cost.

### Deduplication and overlap stamps

Hits from all three ON files are pooled and **greedily merged**
(`_deduplicate_hits`): hits sorted by fine-channel index; any hit within
`stamp_width // 2` bins of the previous survivor is merged into it, keeping the higher
statistic. One drifting signal (or one RFI comb tooth) therefore yields one stamp instead of
dozens of step-offset duplicates.

Each surviving hit becomes a stamp center; with `overlap_search` (default on), two extra
copies offset by `±overlap_fraction × stamp_width` (±2 048 bins at defaults) are added so a
signal drifting out of one stamp's frame is centered in a neighbor. Out-of-band stamps are
dropped; centers are sorted by start index before extraction, and each worker's handle is
opened with an HDF5 chunk cache **sized from the file's actual chunk layout** (#298:
`_chunk_cache_kwargs` — h5py's 1 MiB default cannot hold one decompressed BL-scale
bitshuffle chunk, so every stamp used to re-decompress its full ~16-chunk stripe; with the
sized cache, sequential start order makes each chunk decompress once per task, the reuse
the sort was always meant to buy). The sizing is computed **once per obs file in the
parent** and shipped in the task args (#301 — each task used to re-open the file just to
inspect its chunk layout, ~2 redundant network-FS open/inspect cycles × ~132 tasks per
cadence; the same hoist the PFB-check tasks already used).

### Stamp extraction and storage math

Extraction writes straight into a memmap-backed `.npy` of shape
`(n_stamps, 6, time_bins, stored_width)` float32, filled by pool workers over disjoint
(observation, stamp-range) slices (`_extract_stamps_worker`) at ~4 tasks per worker (#298 —
oversubscription keeps the stage's final wave to a fraction of one task, drained via
`imap_unordered`; rows land at absolute indices, so completion order is irrelevant), with a
per-writer temporary (`<stem>.<scope>.<pid>.<start>.<hex>.tmp.npy`) published
by `os.replace`. The resume path treats the `.npy`'s existence as proof of a complete write.
The stamp, metadata, candidate sidecar, and PFB response writers remove their own temporaries
when a write fails on the writing thread. When a run ends through its cleanup (a stop request,
an error, or normal completion), the resource manager removes any temporaries still open after
its pools have stopped. A kill or forced exit can leave temporaries for the next run's sweep. See the cross-run stamp cache in
[`INFERENCE_PIPELINE.md`](INFERENCE_PIPELINE.md) for owner scope and the age fallback.

Within a task, overlapping or abutting stamp windows (the overlap_search triplets abut at
`stamp_width // 2`) are **coalesced into one wide h5 read** and sliced per stamp
(`_coalesce_stamp_groups`, #301) — byte-identical values, ~one read instead of three across
an RFI comb, the wide buffer bounded by `_COALESCE_MAX_BINS` (~64 MiB per worker); disjoint
windows stay singleton groups, i.e. exactly the historical per-stamp read pattern. The
per-task memmap `flush()` is also gone (#301): `flush()` `msync(MS_SYNC)`s the *entire*
multi-GB mapping once per task, serializing writeback into worker time — read coherence is
the unified page cache either way, and crash durability is unchanged (the `os.replace`
publication never fsynced data pages; an unpublished tmp re-extracts by design).

**Downsample-at-extraction** (`store_downsampled_stamps`, default on): each stamp is reduced
along frequency with `skimage.transform.downscale_local_mean(stamp, (1, downsample_factor))`
*before* writing, so `stored_width = stamp_width // downsample_factor` (512 at defaults).
Per stamp:

```
full width:   6 obs × 16 t × 4096 f × 4 B = 1.5   MiB
downsampled:  6 obs × 16 t ×  512 f × 4 B = 0.1875 MiB   (÷ 8)
```

A cadence yielding ~10⁴–10⁵ stamps (RFI-heavy bands, with overlap ×3) thus costs ~2–20 GB
instead of ~15–150 GB, and the separate downsample pass at load time disappears. The sibling
metadata JSON records `stored_width` and `downsample_factor_applied`; the `.npy` shape
self-describes, and the loader handles both layouts (below). Disable to archive raw-resolution
stamps.

The metadata JSON also carries the full ED provenance for the visualization suite —
per-stamp starts/frequencies/statistics/p-values, the per-ON-file statistic histograms, and
the `.h5` header — plus the resolved `geometry` (width, coarse count, frequency grid,
sampling interval, per-file available rows and frequency offsets), the `ed_config_fingerprint` and per-h5 `(size, mtime)` (recorded at
extraction) that the stamp-cache resume guard verifies before reuse (#298/#412 — a
size/mtime mismatch means the h5 was re-staged at the same path, and that cadence warns and
re-extracts). Hit frequencies are stored **pre-binned** since #301: `hit_spectrum_hist` (8,192
bins spanning the file band — `freq_lo`/`freq_hi`/`n_bins`, raw + merged counts, and the
exact raw-hit min/max so the figure reproduces the historical axis bounds) replaces the raw
per-hit frequency list, which ran ~19 MB of JSON on an RFI-dense cadence and had exactly
one consumer — the hit-spectrum figure, which now rebins the histogram instead; the small
post-dedup `merged_hit_frequencies_mhz` list stays. The sidecar also persists
`bandpass_envelopes` (#301): per sampled coarse channel of the primary ON file, decimated
raw / flattened / overlay integrated-spectrum lines (`{idx, values}` each, plus the channel
and overlay label) — computed in the parent from the despiked spectra the ED workers return,
exact w.r.t. the figure's own math (the PFB divide and the spline subtraction both commute
with the time mean) — so the bandpass-flattening figure renders from ~KB of stored points
instead of re-reading cold coarse channels at viz time. The JSON is written with compact
separators (the old `indent=2` pretty-printing cost ~0.5–1.5 s per RFI-dense cadence on the
prefetch critical path).

## Loading paths

**Training backgrounds** (`load_train_data`): each file in `data.train_files`
(`{data_path}/training/*.npy`, raw width 4096) is memory-mapped and processed in chunks of
`background_load_chunk_size` (15 000 cadences): the chunk is copied into a shared-memory
block, and a pool downsamples each cadence ×8 per observation (`_downsample_worker`).
Per-file loading is bounded by `max_chunks_per_file` (default 1) — by default only the first
`background_load_chunk_size` (15 000) cadences of each file are consumed, so reaching
`num_target_backgrounds` (45 000) needs enough distinct files (raise `max_chunks_per_file` to
draw more from one file).
Cadences containing NaN/Inf or with non-positive max are dropped. **Normalisation is
deferred** — training applies it to each example *after* signal injection (injection
must operate on linear intensities). Loading stops at `num_target_backgrounds` (45 000)
cadences — about 9 GB at model resolution (45 000 × 6 × 16 × 512 × 4 B) — held in RAM for
the whole run and shared with injection workers via shared memory.
The legacy generator rejects plates at construction if their observation count, time bin count,
or channel count differs from `data.num_observations`, `data.time_bins`, or
`data.width_bin // data.downsample_factor`, respectively.

**Inference snippets** (`load_inference_data`): same chunked SHM+pool pattern, branching on
the stored width: files already at `width_bin // downsample_factor` (512 — written by
downsample-at-extraction) need only normalisation, applied per stamp in pool workers
(`_lognorm_worker`) or to a batch in the sequential loader. Legacy full-width files (4096)
are downsampled before normalisation. One call loads one file and raises for an unsupported
width. The inference drivers record a failed input and decide whether to retry it. The loader
rejects rows with non-finite or negative power or a non-positive maximum. It warns once
per call with rejections, giving the total rejected, the loaded row count and file row
range, and up to the first ten rejected original, zero-based row indices. The normalized
array carries the original index for each kept row, including when a subset is loaded.
Inference uses that index for both the stamp and its metadata. The loader spot-checks
the first kept snippet for values outside [0, 1], NaN, and Inf.
`parallel=False` forces the sequential in-process branch (no chunk pool / SHM) — the
streaming per-cadence path uses it so the loader never competes with the persistent
energy-detection pool for cores. On that branch an already-downsampled file loads as **one
chunk** (#301): the chunking bounds the SHM block on the pooled path and RAM on legacy
full-width loads, but here it only split one cadence's stamps into blocks that then paid a
full-array `np.concatenate` re-copy — peak transient with min-max is ~2× the array either way.

## Normalisation

[`normalization.py`](../src/aetherscan/normalization.py) owns the transforms used by
training and inference. Let `L = ln(x + 10⁻¹⁰)` for non-negative linear power `x`.
The transforms return float32 values in [0, 1] and a float32 pair per observation.

| Transform | Formula and parameters |
| --- | --- |
| `observation_minmax_log` | Per observation, `y = (L − min(L)) / (max(L) − min(L))`. A zero range gives zeros. Parameters are `(min_log, range_log)`. |
| `cadence_minmax_log` | Same formula over the whole cadence. The pair is repeated for each observation. |
| `observation_robust_log` | Per observation, `m = median(L)`, `s = 1.4826 × median(\|L − m\|)` with zero replaced by 1, and `z = (L − m) / s`. With `C_LO = asinh(10/3)` and `C_HI = asinh(100)`, output `clip((asinh(z/3) + C_LO) / (C_LO + C_HI), 0, 1)`. Parameters are `(m, s)`. |

Robust normalisation measures excess above each observation's noise floor in units of
its own noise. A bright line no longer sets the scale for the rest of the cadence, so
ON/OFF strength can be compared in noise units across gains. Gain invariance is approximate
below about 10⁻⁶ because of the log epsilon. Arcsinh is approximately linear near the
noise floor and compresses bright values up to the clip. The interval within ±3 noise units
maps to approximately [0.143, 0.388].

| `data.normalization` | Training | Inference |
| --- | --- | --- |
| `legacy_split` (default) | Observation min-max, with the original float64 arithmetic on injection stacks | Cadence min-max in float32 |
| `observation_minmax_log` | Observation min-max in float32 | Observation min-max in float32 |
| `cadence_minmax_log` | Cadence min-max in float32 | Cadence min-max in float32 |
| `observation_robust_log` | Observation robust in float32 | Observation robust in float32 |

Training selects the mode with `--normalization` and saves it in the model's
`config_{tag}.json` alongside the transform version. Inference restores the mode and
rejects an incompatible version. A saved config without the mode uses `legacy_split`
and an omitted version means version 1. Non-legacy generation normalises the assembled
cadence once after injection. In those modes, training and inference produce identical
normalisation bits for the same input on one machine and NumPy build. Across machines with
different vector instruction sets, float32 `log` and `arcsinh` can differ in the last place.
In the vectorised loader, `observation_robust_log` normalises blocks of complete cadences
with a reusable float32 scratch buffer of at most 256 MiB (or one cadence if larger), plus
small per-block reductions. This workspace is independent of the chunk or file size.
The loader still keeps the input and normalised stamps, and the transform returns a
parameter pair per observation.
The [latent traversal](TRAINING_PIPELINE.md) uses the recorded pairs
for approximate display inversion. The robust transform loses information at the clip bounds.
The inverse clips its input to [0, 1], works in float64 and bounds the exponent, so any
decode gives a finite power; the traversal additionally clamps each row to its brightest
unsaturated power.

## Signal injection (training side)

This section describes the legacy generator. See [Signal model v2](#signal-model-v2) for the
native-resolution model.

Training data is synthetic: setigen injects drifting narrowband signals into real observed
backgrounds ([`data_generation.py`](../src/aetherscan/data_generation.py)). The atom is
`new_cadence(data, snr, ...)`, which injects **one** signal into a vertically stacked cadence
(`(96, 4096)` = 6 obs × 16 time rows):

- `starting_bin ~ U(1, width_bin−1)`; drift direction ±1 with equal probability.
- The pixel-space slope runs the signal across the full stacked height:
  `slope_pixel = total_time / starting_bin` (positive drift) or
  `total_time / (starting_bin − width_bin)` (negative), converted to physical units via
  `time_resolution / freq_resolution` plus `U(0, 3)` noise; near-zero physical slopes are
  clamped to ±10⁻⁶ (recorded via `slope_clamped` so queries can filter them) and
  `drift_rate = −1 / slope_physical`.
- `signal_width = U(0, 50) + 18·|drift_rate|` Hz — the drift-proportional term keeps fast
  drifters coherent across a time bin.
- setigen frame: `constant_path` (linear drift), `constant_t_profile` at
  `frame.get_intensity(snr=snr)` (intensity calibrated to the requested SNR against the
  actual background noise), `gaussian_f_profile(signal_width)`, flat bandpass profile.
- Realized parameters (`snr`, `drift_rate`, `signal_width`, `starting_bin`, `slope_pixel`,
  `y_intercept`) are returned as `signal_info` and written to `injection_stats`.

Signals are injected into the *stacked* array, so a drifting line naturally traverses
observation boundaries — appearing at shifted frequencies in successive observations exactly
as a real drifting source would.

### The four signal types

| `signal_type` | Builder | Construction | Semantics |
| --- | --- | --- | --- |
| `false_no_signal` | `create_false(inject=False)` | Background, log-normed as-is | Pure noise |
| `false_with_rfi` | `create_false(inject=True)` | One signal in **all 6** observations | RFI: persists in OFFs |
| `true_only_eti` | `create_true_single` | One signal; ONs take the injected rows, OFFs keep the original background | Technosignature: ON-only |
| `true_eti_rfi` | `create_true_double` | RFI signal everywhere + ETI signal in ONs, re-drawn until the two tracks don't intersect inside any ON region (`check_valid_intersection`), up to `MAX_INTERSECTION_RETRIES` (100) attempts; if the cap is exhausted the last drawn pair is kept and the sample is flagged (`intersection_retry_capped`) | Technosignature under RFI |

Each builder picks a random background plate, records **intensity statistics at three
stages** — **A** (raw background, pre-injection), **B** (post-injection, pre-normalization),
**C** (post-normalization, exactly what the model sees) — six global statistics each (mean,
median, std, MAD, skew, kurtosis, float64 to survive higher-order moments), plus the
per-observation parameters of the selected normalisation. The A/B/C staging is what powers the injection-bias
plots: A→B isolates what injection adds, B→C what normalization erases, and any statistic
that still separates the classes at stage C is leakage a model could shortcut on
(see [`TRAINING_PIPELINE.md`](TRAINING_PIPELINE.md)).

### Round generation layout

`generate_round_to_memmap()` fills three arrays per round — `main` (4-way balanced across the
types, the reconstruction input), `false` and `true` (2-way balanced, feeding the clustering
losses; see [`MODELS.md`](MODELS.md)) — in chunks of `signal_injection_chunk_size` (50 000,
validated divisible by 4). Each chunk decomposes into 8 contiguous class segments
(`build_chunk_segments`: 4 quarters for `main`, 2 halves each for `false`/`true`), and each
segment into batched tasks of `data_gen_task_size` cadences (`build_segment_tasks`) submitted
as **one unified `pool.map` per chunk**. Each task carries a fresh RNG seed drawn in the
parent, so results don't depend on which persistent worker picks it up. Workers write rows
directly into the round memmaps and return only stats dicts; per-segment statistics flow back
through the producer's `stats` channel and are written to `injection_stats` by the
main-process drainer ([`TRAINING_PIPELINE.md`](TRAINING_PIPELINE.md)). The labels array
mirrors `main`'s contiguous per-chunk layout, which is what the stratified train/val split
keys on.

## Signal model v2

[Training generator v2](TRAINING_PIPELINE.md#generator-v2) uses this model on native
backgrounds before averaging and applying the selected shared normalisation.

[`signal_model.py`](../src/aetherscan/signal_model.py) defines the physical model and renderer.
A native stamp has six observations, 16 integration rows per observation, and 4096
frequency channels. `StampGeometry` carries these counts, signed channel step `df_hz`
(about 2.79 Hz in magnitude), row duration `dt_s` (about 18.25 s), and observation starts
`obs_start_s` measured in seconds from the first start. Observation gaps run from the
end of one observation to the start of the next. Channel `k` is centred at `fₖ = k · df`
relative to channel 0. A negative step describes descending-frequency arrays in their
existing order, including Breakthrough Listen data.

`SignalParams` gives the line centre `f0_hz` at time zero relative to channel 0's centre,
the linear drift `drift_hz_s`, the intrinsic Gaussian `fwhm_hz` (with a 10⁻⁹ Hz floor),
the native line S/N `snr`, the recorded model-resolution `matched_snr`, one non-negative
`panel_amplitude` per observation, and a `kind` label. The centre is `ν(t) = f0 + D · t`,
where `D` is the drift rate. Both `f0` and `D` are measured along the sky frequency axis
regardless of array orientation.
Every row starts at `tᵢᵣ = obs_start_s[i] + r · dt`, so the line moves through the gaps.
`track_hz` and `track_channels` report both row endpoints.

With `σ = FWHM / (2√(2 ln 2))`, let `G` be a unit-area Gaussian of standard deviation
`σ`. The deposited power in each pixel is

```text
P[i,r,k] = panel_amplitude[i] · line_power / dt
           · ∫₀ᵈᵗ ds ∫[fₖ−|df|/2, fₖ+|df|/2] df′ G(f′ − ν(tᵢᵣ + s); σ)
```

For an edge at offset `x` from the centre at the start of the row, define
`z(x,s) = (x − D·s)/(σ√2)` and `F(z) = z·erf(z) + exp(−z²)/√π`. The frequency
integral is `½ · [erf(z(x_hi,s)) − erf(z(x_lo,s))]`. Averaging in time replaces
each edge's `erf` with `A(x)`.

```text
A(x) = σ√2 · [F(z(x,0)) − F(z(x,dt))] / (D·dt)   for D ≠ 0
A(x) = erf(z(x,0))                               for D = 0
```

The renderer evaluates local channel windows out to eight Gaussian standard
deviations, with a midpoint expansion for very small drift and a stable evaluation
of the drift-box limit for very small width. An unresolved tone exactly on a channel
boundary splits evenly at zero drift. With drift, the limiting channel profile is
the overlap of the channel box and the swept frequency interval divided by the length
of that interval. Power outside the stamp falls beyond its channel edges. The renderer
preserves the per-row power of a fully in-band line to floating-point accuracy, and
`fraction_in_band` measures the in-band fraction for each observation.

The native line S/N is `snr = √n_rows · line_power / noise_std`. For one unresolved,
stationary, channel-centred tone with unit panel amplitude, this is the matched-filter
S/N at native resolution. Its per-row power `snr · noise_std / √n_rows` agrees with
setigen's `get_intensity`. For a broad setigen Gaussian sampled at channel centres,
the peak level corresponds to `line_power ≈ level · σ√(2π) / |df|`. The cadence uses one
reference noise level (the mean robust noise of the ON observations for real data).
`robust_noise_std` estimates the native per-pixel deviation by applying up to five
rounds of 3-sigma clipping around the median.

At the classifier's frequency resolution, `matched_snr_per_obs` averages the unit-line-power
template in groups of `d` adjacent channels starting at array index 0 in either
orientation. Reversing the grid preserves matched S/N when the groups span the same
sky channels. Let `t_d` be this averaged template including the panel factor. For
independent native noise, the per-observation matched S/N is
`line_power · √Σ(t_d²) / (noise_std / √d)`, summed over all
rows and frequency groups. With `d = 1` it gives the native matched-filter S/N. With
`d = 8`, an unresolved stationary channel-centred line with a unit panel factor
has matched S/N `snr / √8`. Broader lines and drift smearing can lower this ratio.

| Example line | Matched S/N after ×8 averaging divided by native line S/N |
| --- | ---: |
| 1 Hz FWHM, zero drift | 0.349 |
| 1 Hz FWHM, 4 Hz/s drift | 0.171 |
| 100 Hz FWHM | 0.135 |
| 200 Hz FWHM | 0.096 |

By default `snr_definition = "matched"`. The spec draws a target averaged over active
observations and solves for the native line S/N with the same template. For weak-OFF
RFI, the target and recorded value average the ON observations. The line power is
raised if needed to bring every OFF observation up to `snr_min`, so the ON mean can
exceed `snr_max`. With `snr_definition = "line"`, the spec draws native line S/N and
applies the weak-OFF floor in native line units. Both modes record the achieved
`matched_snr` at `matched_downsample`. Hand-constructed parameters default that field
to NaN. Report recovery curves against the recorded matched S/N as well as the native
line S/N.

To replay the previous line-mode draws, use `snr_definition = "line"` with bounds
`[8, 150]`. A stored spec must include every field, including its version and
the two matched S/N settings.

After averaging eight adjacent native channels, a row's brightest pixel has excess
power `panel_amplitude · line_power · q / 8`, where `q` is the fraction of the row's
line power in that eight-channel group. With equal independent native noise, the
noise standard deviation falls by `√8`, giving peak-pixel S/N
`panel_amplitude · q · snr / √(8 · n_rows)` when the observation has the reference
noise. A narrow line fully contained in one group has `q ≈ 1`. Width, drift smearing,
or crossing a group boundary can lower `q`. Correlated native noise requires the
standard deviation of the averaged pixels.

| Version 2 parameter | Default | Rationale |
| --- | --- | --- |
| Drift | 40% uniform in [−4, 4], 30% in [−1, 1], 30% in [−0.2, 0.2] Hz/s | The overlapping components concentrate draws near zero while retaining faster tracks in both directions. |
| Intrinsic FWHM | Log-uniform in [1, 200] Hz | Sampling by decade covers unresolved tones and broader narrowband lines. |
| Matched S/N | Log-uniform in [3.5, 300] | Drawing at the classifier's resolution covers weak and strong lines with a configurable visibility floor. |
| Matched frequency averaging | 8 adjacent channels | This matches the classifier's input resolution. |
| Synthetic observation gaps | Independent uniform draws in [20, 60] s | These gaps cover the central range seen in archive cadences. |
| Start frequency | Uniform among starts with a margin of 3σ + 2 channels throughout the active span | This keeps most line power away from the band edges. |
| Drift attempts | Up to 100 component and drift draws if the track does not fit | A finite retry budget lets custom geometries surface impossible placements. |
| ETI pattern | ON only, factors (1, 0, 1, 0, 1, 0) | This encodes a persistent signal visible only on target. |
| All-panel RFI | 60% of RFI draws, independent factors uniform in [0.7, 1.3] | This represents interference that persists with varying strength across observations. |
| Partial RFI | 25% of RFI draws, activation probability 0.5 per panel, active factors uniform in [0.7, 1.3] | This represents intermittent interference, with all-off and exact ON-only masks redrawn. |
| Weak-OFF RFI | 15% of RFI draws, ON factors 1, common OFF factor uniform in [0.2, 0.6] | The OFF floor keeps deliberately weaker interference visible in those panels. |

The start-frequency rule conditions the accepted drift distribution on the track
fitting the stamp. The default drifts fit the default 4096-channel stamp, so this
has no effect there. Fast drifts are strongly under-represented on a 1024-channel
stamp with the same timing and channel width. Narrow the drift mixture when using a
narrower stamp. If placement attempts are exhausted, `draw_signal` raises
`SignalPlacementError` and the caller redraws the whole sample.

For the widest default line (200 Hz FWHM, `σ ≈ 84.93 Hz`), the margin on the
4096-channel stamp is about 260.38 Hz, or `3.0657σ`. The maximum loss occurs when
the line centre is at that margin. The near edge cuts off about **0.109%** of
the Gaussian power, the opposite tail is negligible, and the total loss is under
**0.11%**. Matched S/N is calibrated using the in-band power.

The partial RFI pattern deliberately includes signals in just one or two ON
observations with no OFF detections. The search criterion is persistence across
all three ON observations, as in Ma et al. (2023).

The overlap check measures the fraction of shared active rows whose tracks approach
within the larger of the minimum separation and the width factor times the mean
of the lines' intrinsic FWHMs. The channel response is modelled as a box. The instrument
forms fine channels with an FFT of each coarse channel, so a stationary tone at a channel
edge can have about 19% less peak power than the box model predicts at native resolution,
with that power redistributed to neighbouring channels. The difference is a few per cent
after ×8 averaging and matters when quoting native-resolution sensitivity. Amplitude
modulation, non-linear drift, broadband signals, polarisation, and the measured instrument
channel response are outside this model.
