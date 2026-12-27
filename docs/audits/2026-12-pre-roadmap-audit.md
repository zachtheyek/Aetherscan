# Aetherscan pre-roadmap audit, December 2026

The audit concluded on 2026-12-24 (blpc3 local date).

**How much to trust each number.** Experiment scripts were written with AI assistance. Each
was reviewed by a second model before its full run. On 2026-12-24 a model from a different
family re-reviewed all of them and the follow-up analyses. The cross-family reviewer reproduced
the counts and requested scope and wording corrections, which were incorporated. Where an
experiment could resolve a review objection, the audit ran it and cites the result below.

**Glossary**

- **MLc** refers to the eight candidates of Ma et al. (2023).
- **The Ma catalog** contains the 2016–2017 L-band cadences that paper searched.
- **Rev 1A** refers to the files with 1,033,216 fine channels per coarse channel. All of those
  found in the census were from 2016 AGBT16A sessions.
- **Harness SNR** is the injection tool's per-pixel signal-to-noise ratio at native resolution.
  Section 1.3 explains the conversion to training SNR.
- **The September runs** are the three science runs of August–September 2026 (survey, recovery,
  Ma rerun).
- **Finding IDs** (`F-nn`) were assigned as the audit proceeded. Numbers 17–19 were never used,
  and the numbering stayed as assigned.

---

## 0. Summary

**What works.** The unit suite passed in the release container (1,333 tests). The pipeline ran
end to end on a fresh clone and image, including the default path that downloads the released
weights, which are byte-identical to the ones used in the September runs. Preprocessing and
deterministic scores reproduced exactly four months on and across interrupted and relaunched
runs; the same cadence on one and on five GPUs gave the same candidates. The September runs
were internally consistent (the manifests agreed with the results and no silent row loss
occurred).

**What is wrong, most important first.**

1. **The deployed pipeline recovers almost none of the signals it was built to find (sections
   1.1–1.4).** Two independent gates cause this; both are measured and both can be opened
   without retraining.
   - *Decision rule.* In the held-out synthetic test (40,000 cadences per class), the v1.2.0
     production rule (mean of 32 Monte-Carlo scores above 0.99) passed 0.97% of clean ON-only
     cadences. The deterministic score above 0.99 passed 77.9%. In the release comparison on
     30,000 matched clean cadences, the production rule passed 0.84% with v1.2.0 and 79.8% with
     v1.1.0. At the same cutoff, the deterministic score passed 78.6% with v1.2.0. In the
     posterior measurement on 12,000 matched cadences, the sampling noise was about four
     times larger relative to the latent spread with v1.2.0. The rule was not revalidated.
   - *Energy detection.* At the inherited threshold of 2048, the pilot proposed no injected
     signal below harness SNR 50 at any tested width in the four sampled bands. In the
     lower-threshold end-to-end harness test (3,600 injections at 12 locations), threshold 512
     produced a covering stamp for 91.5% of training-range signals at harness SNR 20. In a
     separate cost test, 512 produced 1.45 times the stamps and took 3% more wall time.
   - *Together.* In that lower-threshold test, threshold 512 with the deterministic score
     above 0.99 recovered 84% of training-range signals at harness SNR 20. Under the deployed
     settings, the main pilot recovered 0% at SNR 20 and 2.6–10.6% at SNR 50–200.
   - *Consequence.* The survey's result (10 candidates, all interference) and "0 of 8 MLc
     candidates recovered" say little about the model; they mostly reflect these two gates.
2. **Near-threshold candidate verdicts depend on a cadence's position in the catalog (1.2).**
   Re-running the same ordered catalog reproduces the verdicts with the same weights, stamps
   and code. Re-running a 350-cadence subset changed 3 of 8 candidates. In the injection
   harness, 71% of the signals that qualified under at least one of three seeds failed to
   qualify under all three.
3. **Validation data is not independent of training data (1.6).** Every validation plate is also
   a training plate in all 50 rounds; 90% of the encoder's validation noise rows and 35% of the
   forest's are byte-identical copies of training rows. Stored metrics cannot be used to choose
   or compare models.
4. **The training-data generator has defects (sections 2 and 1.4).** Tracks crossed in 18–20% of
   sampled "true double" cadences. Recorded drift and width are 8 times smaller than the
   rendered values. The generator omits zero drift, and the model rarely passed narrow,
   slowly drifting injections.
5. **The pipeline assumes archive geometry (section 3).** The header census found 2,622
   archive files from the 2016 AGBT16A sessions with 1,033,216 fine channels per coarse
   channel. In the September runs, 416 of the Ma catalog's 786 cadences were mis-tiled.
   The audit found one mixed-grid cadence scored as if aligned and 704 multi-node groups
   skipped in the galaxy catalog (#434). The pipeline also rejects 15-row files.
6. **Runs cannot be stopped, resumed or trusted to have written everything (section 4):**
   signals leave inference hung and training running; a failed database transaction loses rows
   while reporting success; inference cannot resume its tag; the dashboard listens on all
   interfaces.
7. **Tests and automation (section 5).** The cluster integration suite does not run as written,
   and three scheduled workflows remain disabled.

**What this means for the roadmap.** Items 1–3 come first because every later step (a retrain
for Parkes or SRT, a more diverse training set, active learning, the archival run) is judged
with the decision rule and the evaluation protocol. Section 6 maps each roadmap item to its
prerequisites. Section 7 lists the filed issues.

The injection harness was checked against the unmodified pipeline on 480 signals injected into
one quiet L-band cadence's files. Section 1 gives the scope and limits of the sensitivity
results.

---

## 1. The sensitivity chain (most important)

The deployed pipeline has three gates in series. The audit measured them separately and together
using synthetic signals over real backgrounds. Energy detection and the final decision rule
accounted for the low recovery of the target signal, a narrowband drifting signal present only
in the ON observations.

### 1.1 The final decision rule rejects clean signals (F-36) — CRITICAL

Production replaces each surviving snippet's deterministic score by the mean of 32 Monte-Carlo
scores and calls it a candidate only above 0.99. The test used the repository's generator on
backgrounds the model never saw (target HIP15638, 40,000 cadences per class). The reviewed
script used production normalisation and matched the `run_inference` cascade statement for
statement.

| Class | screen > 0.5 | screen > 0.99 | production rule |
|---|---|---|---|
| signal in ON panels only | 96.6% | 77.9% | **0.97%** |
| signal in ON + RFI in all six | 99.3% | 95.9% | 90.5% |
| RFI only | 0.3% | 0 | 0 |
| noise only | 3.3% | 0 | 0 |

- Clean-signal pass rates remained low across brightness ranges: 0.01% at SNR 10–20 and 1.6% at
  SNR 50–100.
- False positives through the full rule: 0 of 80,000.
- Why it was missed: the forest is fitted on deterministic `z_mean` features, the MC step feeds
  it sampled latents it never saw, and the training-time check (`check_screening_threshold`)
  compares the cascade only with MC-on-everything (it logged 0.6442 for both, pooled over
  classes, on training backgrounds).
- Consequence: every "recovered / not recovered" statement made so far with the 0.99 rule
  (including 0 of 8 MLc) is a statement about this rule more than about the model.
- **F-48 (CRITICAL).** The drop came with the v1.2.0 retrain. The test compared it with the
  v1.1.0 weights (`train_20260729_152426`) on 30,000 clean cadences in the three shared SNR
  ranges (matched subtype, SNR and background row). Clean recall through the production rule was
  **79.8%** (v1.2.0: **0.84%**), 11 synthetic false positives in 60,000 (v1.2.0: 0). On the
  deterministic score the two models had similar clean recall (80.7% vs 78.6% at 0.99) and
  v1.2.0 had far fewer false positives (0 vs 47 at 0.99; 0 vs 1,315 at 0.9, all ranges). For
  clean survivors the MC mean was 0.0004 below the deterministic score with v1.1.0 and 0.046
  below with v1.2.0. This compares the two releases' artifacts under master's scoring code;
  counts reproduced by the cross-family reviewer. On these data, v1.2.0 performed better at the
  deterministic operating point. On 12,000 matched cadences, posterior width was similar in both
  releases (sigma about 0.03). The spread of the latent means across cadences was not: in
  v1.1.0 seven of the eight dimensions had a spread of 0.43 or more, in v1.2.0 six of the
  eight had a spread of 0.23 or less (the dimensions of two independently trained models are
  not paired, so this compares the two sets, not dimension with dimension). The MC sampling
  noise was therefore about four times larger relative to the latent spread (0.17 vs 0.04)
  and moved the forest's features much further. The retrain changed the curriculum (SNR 1–100
  easing to 1–10 over 50 rounds, against 10–50 easing to 10–20 over 10) and left the thresholds
  untouched; the link between that change and the contraction is likely but untested. In a
  separate sigma-scaling test (3,000 clean ON-only cadences per release on held-out
  backgrounds, over the three SNR ranges common to both releases), multiplying sigma by 0.25
  in the MC step alone lifted v1.2.0's recall from 0.7% at its usual noise to 73% (78%
  deterministic). Multiplying v1.1.0's sigma by 4 dropped recall from 80% to 29%. The sampling
  noise was the main cause. The two forests also differed. At four times its usual noise,
  v1.1.0 still did better than v1.2.0 at its usual noise. The September runs loaded v1.2.0
  (verified in their logs).
- Rules compared without retraining (same data; queue = fraction of 99,803 real survey
  snippets passing, scaled to the survey's 17.7M; order of magnitude only):

  | Rule | clean recall | signal+RFI recall | rough survey queue |
  |---|---|---|---|
  | production (MC mean > 0.99) | 0.97% | 90.5% | 10 found |
  | MC mean > 0.90 | 72.8% | 97.1% | ~3,500 |
  | deterministic > 0.999 | 67.6% | 93.6% | ~350 |
  | deterministic > 0.99 | 77.9% | 95.9% | ~1,200 |
  | deterministic > 0.95 | 84.2% | 97.5% | ~5,700 |

  Each row had 0 synthetic false positives out of 80,000. The deterministic score ranked the
  clean class better than the MC mean at every queue size.

### 1.2 Candidate verdicts near the threshold are not reproducible (F-40) — HIGH

The MC seed is keyed on a cadence's position in the catalog. Re-running the 350-cadence subset
with identical weights, stamps and code changed 3 of the 8 NGC1172 candidates (2 lost, 1 new),
while deterministic scores were identical in all 332 cadences that were scored (of the 350,
17 had no energy-detection hit and one failed on a corrupt file). The same real stamp scored
0.9908 in the survey and 0.9875 in the injection harness.

Measured at scale in the injection harness: 4,656 identical injections (12 locations in four
cadences) scored under three seed keys. Energy detection and both screen scores were identical
on every row. The MC mean of the best covering stamp moved by a median of 0.006 between keys
(99th percentile 0.028; 1,856 screen-passing injections), against a margin of at most 0.01 above
the threshold. Of the 227 injections that are a candidate under at least one key, 66 qualified
under all three. The key affected 71% of candidate verdicts (3.5% of all injections). Aggregate
recovery was stable (9.9 / 11.2 / 10.0% at SNR 50). Individual recovery varied by key. The
harness seeds per stamp and production draws across a cadence's survivors. The subset rerun
directly measured production behaviour. The three-key harness experiment estimated how often
verdicts changed at scale.

### 1.3 Energy detection passes few signals in the training brightness range (F-46) — HIGH

Injection pilot: 40,572 synthetic signals injected into real cadences in memory at 46 quiet
locations (16 cadences; C 10, L 12, S 12, X 12) and traced through the deployed cascade. The
harness reproduced the reviewed probe bit for bit with zero injection and reached a candidate
verdict at the survey's NGC1172 candidate. Energy detection (k² > 2048) proposed **no injection
below harness SNR 50, at any width, at any location** (0 of the 10,120 grid injections below
SNR 50, five of the nine SNR levels in the 18,216-row ON-only grid arm; 0 of the 1,012 all-six
control injections below SNR 50, one of the three SNR levels in the 3,036-row arm; and 0 of
11,040 training-range injections at SNR <= 20, four of the seven SNR levels in the 19,320-row
arm). At SNR 50 it proposed 27% of 2.79 Hz tones, 80–83% at 22–100 Hz and 98% at 250 Hz. Harness
SNR is per-pixel at native resolution and its relation to training SNR depends on width:
training-equivalent SNR is about 6.93 q S, where q is the share of the native peak left in the
brightest pixel after the x8 averaging. For the broad signals the model was mostly trained on
(median rendered width 236 Hz) q is near 1, so harness 50 is about 346 in training units, 3.5
times the top of the training range; for a one-bin tone q is about 0.13, so harness 50 is about
46, inside the range, and energy detection proposes only 27% of those. Either way the front end
passes little that lies inside the classifier's training distribution.

**F-50 (HIGH).** The lower-threshold analysis counted injections with at least one covering
window above the threshold. The statistic recorded in the pilot matched the proposal decision
at 2048 on all 40,572 rows. Production then merges hits. The audit measured end-to-end
recovery at 512 and 128 separately because the window statistic alone cannot predict which
hits survive merging.

| harness SNR (training-range signals) | k² > 2048 (today) | > 1024 | > 512 | > 256 | > 128 |
|---|---|---|---|---|---|
| 10 | 0% | 2% | 3% | 7% | 83% |
| 20 | 0% | 9% | 93% | 98% | 99% |
| 50 | 94% | 99% | 100% | 100% | 100% |

The un-injected statistic was bimodal: a floor near 80 at quiet locations (95th percentile 107;
power spectra are not normal, so the floor is not zero) and far above 2048 at busy ones. In 14
of 16 pilot cadences, 3 of 79 random locations exceeded 2048 and 4 exceeded 512. Two cadences
were saturated at every threshold (NGC1172 in the 3.85–4.03 GHz node, inside the satellite
downlink band, the same cadence that produced 7 of the survey's 10 candidates; NGC1052 at 1.52
GHz).

Cost, measured directly with the unmodified pipeline (`--stat-threshold`) on a band-stratified
random sample of 40 cadences (six RFI-saturated cadences excluded):

| threshold | stamps vs 2048 | median per-cadence ratio | wall time, 40 cadences (cold) |
|---|---|---|---|
| 2047 (baseline) | x1.00 | x1.00 | 29.2 min |
| 512 | x1.45 | x1.40 | 30.0 min |
| 256 | x1.69 | x1.61 | 31.4 min |
| 128 | x2.10 | x2.81 | 35.1 min |

Stamp volumes used 2048 as the baseline and were conditional on the cadences it scored. Four
cadences contributed 62% of the baseline volume. The cold timing baseline used 2047 to trigger a
fresh energy-detection run. The production rule returned no candidates at any tested threshold.
Wall time changed little (+3% at 512 and +20% at 128 on a shared node) because energy detection
dominated the cost.

Recovery end to end at lower thresholds (harness; the same 3,600 training-range injections at 12
locations, 3 per band, under all three thresholds; "det" is the deterministic score above 0.99,
"MC" the production rule):

| harness SNR | covering stamp: 2048 / 512 / 128 | det: 2048 / 512 / 128 | MC: 2048 / 512 / 128 |
|---|---|---|---|
| 5 | 0% / 0% / 0% | 0% / 0% / 0% | 0% / 0% / 0% |
| 10 | 0% / 0% / 80.4% | 0% / 0% / 74.3% | 0% / 0% / 7.5% |
| 20 | 0% / 91.5% / 98.8% | 0% / 84.0% / 90.6% | 0% / 23.3% / 24.6% |
| 50 | 93.2% / 99.9% / 100% | 87.1% / 92.6% / 92.8% | 11.0% / 10.3% / 10.3% |
| 100 | 99.4% / 100% / 100% | 89.7% / 90.3% / 90.3% | 5.7% / 4.6% / 4.6% |

The recorded statistic predicted the placed stamps exactly at both lower thresholds (0 of 3,600
off the diagonal each), so merging did not change the outcome at these 12 locations. Both gates
can be opened without retraining. Threshold 512 with a deterministic score above 0.99 recovered
84% of these signals at harness SNR 20, compared with 0% with the deployed combination.
Threshold 128 recovered 74% at SNR 10 for about twice the stamps. The 40-cadence runs used the
production rule. The operating-point study will need to measure how lower thresholds affect the
false-candidate queue on real data under a deterministic rule
([#447](https://github.com/zachtheyek/Aetherscan/issues/447),
[#451](https://github.com/zachtheyek/Aetherscan/issues/451)).

Also in energy detection:

| ID | Sev | Finding | Evidence |
|---|---|---|---|
| F-34 | LOW | With the audited window settings, the last 128 fine bins of each coarse channel are never tested by energy detection (window range is exclusive). | reproduction |
| F-53 | LOW–MED | In the one-cadence physical-injection test, 26 of 1,312 distinct stamp starts were emitted twice. The baseline without injections duplicated 1 of 98 distinct starts. Each copy got its own Monte-Carlo draws, giving the same start another chance to pass the threshold. | physical-injection test stamp records |

### 1.4 End-to-end recovery on real data

**F-37 (HIGH).** End-to-end recovery in the pilot was low for ON-only signals in the training
range of width and drift (width 20–500 Hz, |drift| 0.05–6 Hz/s, drawn independently). Training
couples width to drift and renders in model pixels, so only the parameter ranges match.

| harness SNR | energy detection proposes | end-to-end candidate | classifier alone: screen > 0.5 | classifier alone: MC mean > 0.99 |
|---|---|---|---|---|
| 2 | 0% | 0% | 84.9% | 0% |
| 5 | 0% | 0% | 95.7% | 0.5% |
| 10 | 0% | 0% | 98.0% | 9.7% |
| 20 | 0% | 0% | 98.3% | 20.5% |
| 50 | 94.0% | 10.6% | 98.0% | 9.1% |
| 100 | 99.5% | 7.0% | 98.0% | 1.0% |
| 200 | 99.9% | 2.6% | 97.5% | 0% |

(Candidate columns use production's exact comparison, float32 score above float32 0.99.)

- The deterministic score recognised these signals on real backgrounds. The MC rule passed few
  of them, with lower rates above the training brightness range. Outcomes varied by location (at
  SNR 20 the median location passed 0%, the best 95%). 12 of 46 locations produced no candidate
  from 816 positive injections each.
- Fixed-width grid: never above 7.5% end to end in any width x SNR cell; 0% for 2.79 Hz tones at
  every SNR up to 500.
- **F-47 (MED).** Slow drifters (|drift| <= 0.1 Hz/s) rarely passed even the screen (4–8% for
  narrow signals; 87–100% from 1 Hz/s). Training contains no zero drift (F-04).
- The rule rejected the all-six control (0 candidates of 3,036).
- **F-49 (MED).** Pure-noise quiet locations sometimes scored high on the deterministic screen
  (5 of 187 tried above 0.5).
- The pilot used quiet, correctly tiled locations away from channel edges and the DC bin, with
  the signal centred on a fine channel (46 of 187 tried). One saturated cadence accounted for
  the low C-band count. The rates apply to that sample. The pilot did not estimate whole-survey
  sensitivity or measure the direction of the selection bias. The measured rates did not differ
  materially by band.
- What counts as recovery: a stamp that contains the injection's reference bin at mid-cadence
  passes. 83 of the 698 candidate rows had a winning stamp that missed the track centre in at
  least one ON panel.
- The cross-family review verified the harness's placement arithmetic and preprocessing order,
  with zero disagreements between proposal and local deduplication in 40,572 rows. The harness
  draws Monte-Carlo samples per stamp and production draws once per cadence, so individual
  candidate verdicts can differ.
- **Tested directly on one cadence:** 480 injections were written into real copies of one quiet
  L-band cadence's six files and run through the unmodified pipeline (one GPU). The set of
  distinct stamp starts covering each injection (480 of 480), the stamp pixels (826 rows,
  difference 0), and the energy-detection and screen verdicts (353 and 351 of 480 on both sides)
  matched the harness's predictions. Candidates: harness 10 (2.1%), production 14 (2.9%); the
  difference is +0.8 points with a 95% interval of about -0.6 to +2.4, and only 5 of the 19
  signals either side called a candidate were called by both. The deterministic stages matched
  on this cadence. Candidate rates agreed within a couple of points, and individual verdicts
  differed. The cross-family reviewer checked the exported tables. A rerun on five GPUs
  returned the same 14 candidates with identical scores.
  This physical-file comparison covered one cadence.
- In the quiet-location pilot, no tested injection below nominal harness SNR 50 produced a
  reference-bin energy-detection proposal. For ON-only injections drawn from 20–500 Hz width and
  0.05–6 Hz/s absolute drift, the harness reported candidate recovery of 10.6% (293 of 2,760),
  7.0% (192 of 2,760) and 2.6% (73 of 2,760) at nominal SNR 50, 100 and 200 with the strict
  float32 cutoff. These rates use the harness's raw-power SNR and per-stamp MC draws.
- MC-seed sensitivity: see 1.2.

### 1.5 Training and inference normalise differently (F-03) — MEDIUM–HIGH, secondary

Training log-normalises each observation; inference (and the 2023 paper) normalises the whole
cadence. On unseen backgrounds, scoring with the training convention lifted clean-signal
recovery through the production rule from 0.97% to 9.0% and overall recall from 0.44–0.47 to
0.45–0.54, and raised screen false positives from 1.8% to 6.5%. Normalisation scope explained
almost all of the aggregate recall gap. Float precision and float16 storage still changed some
individual verdicts. The choice is a design decision. Per-cadence scaling keeps the relative
power between ON and OFF panels. Per-observation scaling discards it.

### 1.6 Validation data is not independent of training data (F-07) — HIGH

Backgrounds are drawn with replacement and the train/validation split is by generated row.
Replayed for all 50 rounds (plate draws and the real split; the replay matches the real
generator and the production log's curriculum): each round's training rows covered all 43,701
plates. In each round, 100% of validation rows used plates in that round's training rows, and
the encoder's training rows included every plate used to evaluate the forest. Noise-only rows
are produced without injection, so a repeated plate is a byte-identical row: 89.8% of the
encoder's validation noise-only rows per round had an exact copy in training, as did 34.6% of
the forest's (37.0% of its test partition). All of this is what drawing with replacement
predicts; no further mechanism is involved. All stored validation, selection, calibration and
test metrics are affected.

What this costs is not established. Under the trained convention, screen false positives were
0.1–0.3% on the three training targets and 6.5% on the held-out target, and cascade recall was
0.58–0.70 vs 0.50, but the held-out arm differs in target and in injection draws as well as in
exposure, so the gap cannot be assigned to memorisation (cross-family reviewer). Measuring it
needs a retrain that holds out plates of the same targets.

---

## 2. Training-data generator

| ID | Sev | Finding | Evidence |
|---|---|---|---|
| F-08 | HIGH | 18–20% of accepted "true double" cadences sampled in round 1, chunk 1 had rendered tracks that crossed inside an ON panel (19.7% counting the continuous crossing time, 18.4% requiring two sampled rows of the same panel to bracket it). The gate tests a time-reversed line with slope noise, so its verdict is nearly uninformative; the fix must test the rendered tracks, noise included. The DB's `slope_pixel`/`y_intercept` describe the gate line, not the rendered track. | measurement and independent NumPy reproduction |
| F-04 | HIGH | setigen frames use the raw 2.79 Hz bin width on data already averaged x8, so recorded drift and width are 8x smaller than rendered: the generator's draws span \|drift\| 0.013–6.5 Hz/s (median 1.9) and width 0.7–509 Hz (median 236 Hz), never zero drift (ranges of the draws before the "true double" gate, which selects on direction and start). The near-zero clamp is dead code; the width law has a literal 18.0 (config says 18.25 s); 0.64% of signals are narrower than a pixel. | measurement and code reading |

---

## 3. Data geometry and provenance

| ID | Sev | Finding | Evidence |
|---|---|---|---|
| F-02 | HIGH | Every file is tiled at 1,048,576 fine channels per coarse channel with no header check. 2,622 archive files (all 2016 "AGBT16A" sessions) have 1,033,216: 416 of the Ma catalog's 786 cadences were mis-tiled in the September runs, including 5 of the 6 cadences hosting the eight MLc candidates. Rerun at the right width (416 cadences, 13.1 h): PFB-mismatch warnings 422 -> 8; a median of 735 fewer stamps per cadence (the un-removed DC spikes: 256 channels x 3 overlap stamps); 6 candidates vs 5, all in GNSS/GPS bands. Re-probe of the eight MLc locations under both widths: identical energy-detection statistic, screen and MC values, so the location-level scorecard from the September runs needs no tiling caveat. | header census, rerun and measurement |
| F-09 | HIGH | The frequency grid comes from the first ON file only. One real cadence (HIP102101, AGBT17B_999_04) has files 1–2 and 3–6 on grids 325 MHz apart; it was scored as if aligned (22,795 stamps). | header census, run logs and database (read-only) |
| F-01 | HIGH | #434: 704 unique multi-node groups in the galaxy catalog are dropped (1,680 valid streams). | catalog census |
| F-22 | MED | Cadence identity is unstable: `cadence_id` is an INTEGER column (non-integer ids stored as NULL: 1,409 warnings, one candidate row); 51 of 332 cadences get a different `cadence_key` depending on which `Frequency` row comes first. | run logs, database (read-only) and reproduction |
| F-26 | MED | A cadence is dropped if any file has fewer than 16 time rows: 15 cadences have six 15-row files. | header census and code reading |
| F-27 | LOW | 134 files have 32 time rows and only the first 16 are read. | header census and code reading |
| F-10 | MED | Nothing binds encoder, forest and config to one training run. | code reading |
| F-31 | MED | A checkout behind the latest release silently serves the previous release's weights: among the blpc3 runs with config snapshots, two of the September runs used v1.2.0 and the other runs used v1.1.0, including one on 2026-12-08. The third September run lacked a snapshot. Its log confirmed v1.2.0 (section 1.1). | 19 config snapshots and run logs |
| F-05 | HIGH, latent | When the load-time filter rejects a row, later `snippet_index` values no longer match the stamp file: figures, sidecars and frequency labels use the wrong stamp and the stored frequency becomes NULL. Did not fire in the September runs (0 rejections logged). | reproduction and run logs |
| F-28 | LOW | `/mask` is ignored; it is all zeros in a 40-file sample of this archive. | header census, mask sampling and code reading |

---

## 4. Operations and robustness

| ID | Sev | Finding | Evidence |
|---|---|---|---|
| F-13 | HIGH | SIGINT and SIGTERM do not stop an inference run (3 of 3): cleanup finishes in ~13 s, then the process hangs until SIGKILL. A clean exit would also have reported status 0. | reproduction, run logs and code reading |
| F-42 | HIGH | Training ignores SIGTERM: after cleanup closes the DB and logger it keeps training and checkpointing; the next round's stats are lost while the manifest marks it complete. | reproduction and run logs |
| F-06 | HIGH, latent | A failed DB transaction loses rows while `flush()` and `mark_superseded()` return success; manifest and candidates then disagree. Did not fire in the September runs. | reproduction and run logs |
| F-23 | MED | A `mark_superseded()` timeout can produce only a warning. One such warning occurred in the September runs. | run logs |
| F-11 | MED | Inference cannot resume its tag from a new process (`--load-tag` is train-only; docs say otherwise). A relaunch does reproduce the uninterrupted results exactly and reuses finished stamps. | code reading and reproduction |
| F-43 | MED | An interrupted run leaves multi-GB `*.tmp.npy` files, swept only after 24 h. | reproduction and cache inspection |
| F-32 | LOW | The audit found one abandoned extraction temporary in the production stamp cache. | cache inspection |
| F-44 | MED | `utils/kill_pipeline.sh` selects by `-m aetherscan.main` node-wide. | code reading |
| F-12 | MED | Catalog-mode inference fails if the unused default test array is absent (breaks fresh installs elsewhere). | reproduction and code reading |
| F-25 | not rated | Six cadences failed on corrupt (bitshuffle) archive files, an archive defect outside the pipeline code. A preprocessing read failure is logged and leaves the cadence out of the run manifest. | run logs and code reading |
| F-38 | MED, security | The auto-launched dashboard listens on all interfaces (`*:8501`), unauthenticated, on every run. | socket inspection (`ss -ltnp`) |
| F-21 | MED | The per-band plot is skipped on full-catalog and on warm-cache runs. | run logs |
| F-52 | LOW | The manifest counts scores above the cutoff in float64, while the candidate decision compares in float32. A score equal to `float32(0.99)` can count toward the manifest's `n_above_threshold` without qualifying as a candidate. | physical-injection test and database (read-only) |
| F-20 | LOW | The monitor thread did not stop cleanly in the September runs. | run logs |
| F-24 | LOW | An energy-detection pool termination timeout escalated to SIGKILL at shutdown. | run logs |
| F-33 | LOW | Training write paths are validated after the 4.5-minute background load. | reproduction |
| F-45 | LOW | In one interrupted training run, producer workers respawned after shared memory had been unlinked (166 tracebacks). The audit also found `sem.loky-*` entries in `/dev/shm` after that run. | interrupted training log and shared-memory directory inspection |
| F-39 | LOW | The training smoke emitted 14 Matplotlib `tight_layout` warnings and 9 colour-override warnings. The random forest plotting stage took about 9 minutes even at smoke scale. | training smoke logs and stage timings |

Root cause: the handler's only exit is `sys.exit(0)`, which fails differently in the two modes.
In inference it unwinds into the prefetch thread-pool join while those threads
wait forever on the terminated worker pool (traced in code, high confidence). In training it was
raised inside a weakref callback and ignored by CPython: the console log of the interrupted run
shows "Exception ignored in … SystemExit: 0" (confirmed). A clean exit would report status 0,
the same as success. Minimal fix: `os._exit(128 + signum)` after cleanup.

---

## 5. Tests, CI, benchmarks, documentation

- **Unit suite: green** (1,333 passed in the v1.2.0 container, real TensorFlow).
- **F-30 (HIGH).** The cluster integration suite is broken. `test_train_smoke` passes a
  `--save-tag` the CLI has rejected since #272. `test_inference_smoke` and `test_model_behavior`
  skip because the `test_v17` model is unavailable. Un-skipped, the inference smoke fails on a
  plain-tag config filename. The hand-run pipeline worked end to end (training smoke 17 min
  47 s, 144 GB peak; inference on 2 cadences).
- **Reproducibility of preprocessing and pass 1: confirmed** four months on, on a fresh clone
  and image (identical stamp counts and deterministic scores for 332 cadences; byte-identical
  stamps after every interrupted-and-relaunched case; cache fingerprint unchanged).
- **F-14 (LOW).** The benchmark rerun reproduced the baselines except for `bench_injection`
  (5.8 -> 19.6/s). It added baselines for RF on blpc3, the injection index, DB index shapes
  (the new index was slower for three training queries), and bf16 (+13.5%). July's 5-GPU
  `bench_input_pipeline.py` step number reproduced (12,245 vs 12,317 cadences/s, three
  repeats), so there is no regression there. `TF_GPU_THREAD_MODE` had no measurable effect
  over three interleaved repeats (7,219 vs 7,259 cadences/s); the A/B the docs list as pending
  can be closed as "no effect".
- **F-41 (LOW).** `bench_gpu.py --num-gpus 5`, a different benchmark, aborted in NCCL,
  although the pipeline itself trained on 5 GPUs and the `bench_input_pipeline.py` step arm
  above ran.
- **F-35 (MED).** The probe utility leaves TensorFlow unseeded (identical runs differ in the
  third decimal) and falls back to spline with only a warning when the PFB cache file is missing.
- **F-15 (not rated).** Three scheduled workflows remain disabled for inactivity. Before
  that they failed in ~2 s (credential or quota) or hit a 20-minute timeout.
- **F-16 (not rated).** The read-only audit found 32 instances of documentation drift. It also
  found that `ARCHITECTURE.md` places round data under the output path. The code uses the data
  path.
- **Fresh install path:** pull + image build + first start took 8 min 02 s. Inference with no
  model paths resolved release v1.2.0, downloaded the weights without a token and completed
  (2 cadences, 2 min 31 s). The published encoder and forest were byte-identical (sha256) to the
  files loaded in the September runs.
- **F-29 (LOW).** The container ships h5py 3.10 while `pyproject.toml` declares 3.11.
- **F-51 (LOW).** A benign Hugging Face notice is logged at ERROR.
- **README CLI reference and pre-commit:** the reference matched the generated help text
  exactly. Every pre-commit hook checked on master passed.

---

## 6. Roadmap readiness

Shared prerequisites, in order:

1. **Settle the decision rule and the evaluation protocol** (F-36, F-40, F-07): per-class
   metrics on held-out sources at the production operating point; a seed keyed on content.
   Everything downstream (retrains for Parkes/SRT, diversification, active learning) is judged
   with this.
2. **One versioned input/model contract** (F-03, F-04, F-10, F-02, F-09): normalisation,
   physical units, geometry profile per telescope/backend, and a manifest binding
   encoder/forest/calibrator/config with digests.
3. **Stable identity and provenance** (F-01, F-05, F-22, F-26): cadence identity from the file
   list, original row indices carried through, per-file geometry preflight with a disposition
   for every input.
4. **Durable, restartable runs** (F-06, F-11, F-13, F-42, F-43): acknowledged commits before
   pruning, cross-process resume, signals that stop the run, a watchdog for hung reads.
5. **A working cluster test suite and recorded baselines** (F-30, F-14).

Per item:
- **Reverse search:** a different model (single 16x256 native windows, real-data
  self-reconstruction, frequency offset added after encoding, cosine ranking). Needs latents for
  all snippets with a locator (about 3.4 GB of vectors per 17.7M snippets). Blocked by 3.
- **Training-set diversification / active learning:** generator hard-codes linear tracks, four
  subtypes in fixed positions, positional string labels; nothing is captured for review before
  stamps are pruned. Blocked by 1 and 2; F-08 and F-04 must be fixed first.
- **Parkes / SRT:** no code or rule exists for cutting training backgrounds (the GBT arrays are
  inherited; the paper says they came from above-average-RFI sub-bands). Needs a compiler
  module, per-telescope profiles, and 1.
- **Full archival run:** 3.2–13.3 blpc3 node-days per 10,000 cadences; needs a catalog compiler,
  geometry preflight for the different channelisations (the census found Rev 1A files in
  2016 AGBT16A sessions), 3 and 4, and a merge path (`merge_db()` is empty).
- **Interferometers and Stelline/Nexus:** the six-panel ABACAD layout is structural (loss pair
  weights, feature order, plots). Each model needs a declared panel layout. The encoder-to-ONNX
  step can proceed independently of that layout change.

---

## 7. Issues

| Issue | Finding group | Findings |
|---|---|---|
| [#434](https://github.com/zachtheyek/Aetherscan/issues/434) | Multi-node groups | F-01, F-22 |
| [#446](https://github.com/zachtheyek/Aetherscan/issues/446) | Audit report and known issues | No finding ID cited |
| [#447](https://github.com/zachtheyek/Aetherscan/issues/447) | Production decision rule | F-36, F-48 |
| [#448](https://github.com/zachtheyek/Aetherscan/issues/448) | Training-time gate | F-36, F-48, F-07 |
| [#449](https://github.com/zachtheyek/Aetherscan/issues/449) | Monte-Carlo seed | F-40 |
| [#450](https://github.com/zachtheyek/Aetherscan/issues/450) | Training and validation split | F-07 |
| [#451](https://github.com/zachtheyek/Aetherscan/issues/451) | Energy-detection threshold | F-46, F-50 |
| [#452](https://github.com/zachtheyek/Aetherscan/issues/452) | Injection-recovery tool | F-37, F-46, F-47 |
| [#453](https://github.com/zachtheyek/Aetherscan/issues/453) | Normalisation | F-03 |
| [#454](https://github.com/zachtheyek/Aetherscan/issues/454) | Generator units | F-04 |
| [#455](https://github.com/zachtheyek/Aetherscan/issues/455) | True-double gate | F-08 |
| [#456](https://github.com/zachtheyek/Aetherscan/issues/456) | Drift coverage | F-04, F-47 |
| [#457](https://github.com/zachtheyek/Aetherscan/issues/457) | Model manifest | F-10 |
| [#458](https://github.com/zachtheyek/Aetherscan/issues/458) | Channelisation and frequency grids | F-02, F-09 |
| [#459](https://github.com/zachtheyek/Aetherscan/issues/459) | Time rows | F-26, F-27 |
| [#460](https://github.com/zachtheyek/Aetherscan/issues/460) | Signal model v2 | F-04, F-08, F-47 |
| [#461](https://github.com/zachtheyek/Aetherscan/issues/461) | Snippet index | F-05 |
| [#462](https://github.com/zachtheyek/Aetherscan/issues/462) | Database write failures | F-06, F-23 |
| [#463](https://github.com/zachtheyek/Aetherscan/issues/463) | Signals and shutdown | F-13, F-42 |
| [#464](https://github.com/zachtheyek/Aetherscan/issues/464) | Cluster integration suite | F-30 |
| [#465](https://github.com/zachtheyek/Aetherscan/issues/465) | Dashboard binding | F-38 |
| [#466](https://github.com/zachtheyek/Aetherscan/issues/466) | Training-background compiler and telescope profiles | No finding ID cited |
| [#467](https://github.com/zachtheyek/Aetherscan/issues/467) | Versioned injection spec and row-aligned labels | No finding ID cited |
| [#470](https://github.com/zachtheyek/Aetherscan/issues/470) | Cadence identifiers and catalog order | F-22 |
| [#471](https://github.com/zachtheyek/Aetherscan/issues/471) | Cross-process inference resume | F-11 |
| [#472](https://github.com/zachtheyek/Aetherscan/issues/472) | Interrupted-run stamp-cache temporaries | F-43, F-32 |
| [#473](https://github.com/zachtheyek/Aetherscan/issues/473) | Node-wide process selection in `kill_pipeline.sh` | F-44 |
| [#474](https://github.com/zachtheyek/Aetherscan/issues/474) | Weights resolved by older checkouts | F-31 |
| [#475](https://github.com/zachtheyek/Aetherscan/issues/475) | Validation of unused test files in catalog mode | F-12 |
| [#476](https://github.com/zachtheyek/Aetherscan/issues/476) | Candidate probe seeding and bandpass fallback | F-35 |
| [#477](https://github.com/zachtheyek/Aetherscan/issues/477) | Multi-GPU benchmark failures | F-41 |
| [#478](https://github.com/zachtheyek/Aetherscan/issues/478) | Benchmark and science-run baselines | F-14 |
| [#479](https://github.com/zachtheyek/Aetherscan/issues/479) | Disabled scheduled workflows | F-15 |
| [#480](https://github.com/zachtheyek/Aetherscan/issues/480) | Documentation drift | F-16 |
| [#481](https://github.com/zachtheyek/Aetherscan/issues/481) | Inference fixes including the per-band plot | F-21, F-34, F-52, F-53 |
| [#482](https://github.com/zachtheyek/Aetherscan/issues/482) | Runtime fixes including stderr logging | F-20, F-33, F-45, F-51, F-39 |
| [#483](https://github.com/zachtheyek/Aetherscan/issues/483) | h5py version mismatch | F-29 |
| [#484](https://github.com/zachtheyek/Aetherscan/issues/484) | Catalog compiler and bad-file list | F-25, F-01 |
| [#485](https://github.com/zachtheyek/Aetherscan/issues/485) | Sharded archival runs, database merge, and watchdog | No finding ID cited |
| [#486](https://github.com/zachtheyek/Aetherscan/issues/486) | Persisted latents with source locators | No finding ID cited |
| [#487](https://github.com/zachtheyek/Aetherscan/issues/487) | Model-specific panel layout | No finding ID cited |
| [#488](https://github.com/zachtheyek/Aetherscan/issues/488) | Review queue and reviewer verdicts | No finding ID cited |
| [#489](https://github.com/zachtheyek/Aetherscan/issues/489) | Candidate review product and event deduplication | No finding ID cited |
| [#490](https://github.com/zachtheyek/Aetherscan/issues/490) | Scripted MLc and Choza et al. acceptance checks | No finding ID cited |

[Known Issues](../../KNOWN_ISSUES.md) covers audit findings rated Moderate or higher that affect
use or verification of the published release, plus Low findings that affect science coverage,
result interpretation, safe recovery, or whether a reported error indicates failure, and
unrated archive defects that leave gaps in catalog coverage.

The findings without an issue row above (F-24, F-28, and F-49) are tracked in
[#445](https://github.com/zachtheyek/Aetherscan/issues/445).
The audit discussion is [#444](https://github.com/zachtheyek/Aetherscan/discussions/444).

After the audit, [PR #468](https://github.com/zachtheyek/Aetherscan/pull/468) fixed #465 on
master by binding the dashboard to loopback by default and adding `--dashboard-address`.
The fix is unreleased. See [Live dashboard access](../../SECURITY.md#live-dashboard-access).
[PR #492](https://github.com/zachtheyek/Aetherscan/pull/492) merged the standalone signal-model
module (#491). The training pipeline still uses the generator described in section 2.
[PR #495](https://github.com/zachtheyek/Aetherscan/pull/495) rebuilt the cluster integration suite
(#464). [PR #497](https://github.com/zachtheyek/Aetherscan/pull/497) made database write failures
visible to callers and cadence commits atomic (#462).
[PR #498](https://github.com/zachtheyek/Aetherscan/pull/498) reads the channelisation from each file,
refuses mixed grids and states the time-row policy (#458, #459).
[PR #499](https://github.com/zachtheyek/Aetherscan/pull/499) put training and inference on one
normalisation module and saves the mode with the model; the released split stays the default
(#453). [PR #496](https://github.com/zachtheyek/Aetherscan/pull/496) keeps each stamp's original row
index through the load-time filter and records inputs that cannot be loaded (#461).
[PR #504](https://github.com/zachtheyek/Aetherscan/pull/504) names the decision rule, makes the
forest's own probability the default and keys every random draw on stamp content (#447, #449).
[PR #505](https://github.com/zachtheyek/Aetherscan/pull/505) ends a run on SIGINT or SIGTERM with
status 130 or 143 after a bounded cleanup (#463).
[PR #511](https://github.com/zachtheyek/Aetherscan/pull/511) makes start-up validation check
only the files of the active inference input mode (#475).
[PR #510](https://github.com/zachtheyek/Aetherscan/pull/510) stops the resource monitor's
sampling at once, draws its final plot without pyplot within its own budget, and logs
standard-error notices at WARNING (#506, part of #482).
All of these are on master and unreleased.

## 8. Method and reproducibility

The audit ran on blpc3 (5x RTX PRO 6000 Blackwell) against master `b2600ea` (1.2.1.dev0),
using the `ghcr.io/zachtheyek/aetherscan:v1.2.0` image and the v1.2.0 weights
(`train_20260806_063117`, the database tag). Production data, models, outputs and archive storage
were mounted read-only, and the production database was opened read-only. The audit made no
changes to the repository or production tree. The six archive files used for the physical
injection test were checked afterwards. The audit account could not write to them, and their
sizes and 2022 modification times were unchanged.

The maintainer keeps the audit scripts and raw results outside the repository. The
injection-recovery tool is being ported into the repository under
[#452](https://github.com/zachtheyek/Aetherscan/issues/452).
