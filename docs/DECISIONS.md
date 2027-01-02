# Design and method decisions

This file records the technical decisions behind Aetherscan's current design: the default
decision rule, the training-data generator and its normalisation, the candidate product, the
track-vetting method, checkpoint and resume rules, shutdown handling, and the protocols used to
measure recovery and false positives. It covers decisions that are in force or still pending.
A decision that was later replaced appears only where the replacement cannot be understood
without it, as one "replaces ..." clause.

**How to read an entry.** Each entry starts with the decision in bold, followed by these fields:

- **Decided:** the date, and who decided. "Maintainer" means the project maintainer decided.
  "Assistant" means the AI assistant (Claude) decided under the maintainer's standing delegation
  for this improvement work.
- **Instead of:** the alternatives that were considered, where they were recorded.
- **Why:** the reason, with the numbers measured at the time, copied exactly. Where no reason
  was recorded with the decision, the entry says "reason recorded on the issue".
- **Where:** the GitHub issues (#NNN) and pull requests (PR #NNN) that hold the evidence, the
  discussion and the implementation.
- **Status:** in force, or pending (decided but not yet implemented or merged). A qualifier
  may follow ("in force as frozen", "in force (evidence for entry 1.1)"). What still has to be
  measured is said in the entry itself and collected under Open measurements at the end.

The evidence for each decision (tables, runs, review threads) lives on the issues and pull
requests named in the entry, not in this file. The audit that started this work is summarised
in Discussion #444 and tracked in issue #445; its report is in the repository as
[`docs/audits/2026-12-pre-roadmap-audit.md`](audits/2026-12-pre-roadmap-audit.md) ("audit
report" below).

**How this file is maintained.** A new decision is added in the same pull request that
implements it, under the matching heading. A decision that is reversed keeps its entry, gains a
"replaced by" line, and the new entry says what it replaces.

**Terms used below.** A *cadence* is a sequence of observations alternating between the target
(ON) and comparison positions (OFF). The *proposal stage* (energy detection) scans a cadence
and proposes *stamps*, small time-frequency cut-outs, wherever its statistic (k²) exceeds a
threshold (`--stat-threshold`, 2048 in the released configuration). A *tile* is a window of
the grid on which a stamp can be cut. The Beta-VAE encoder turns each stamp into latent
features, and the Random Forest scores them. The *deterministic score* (also called the
screening score) is the forest's probability on the encoder's posterior-mean features; the
*screen* is the 0.5 cutoff on it that decides which stamps get Monte-Carlo scoring. The
*cascade* is the proposal stage followed by the scoring stage. *Recovery* is the fraction of
injected (artificial) signals that come out as candidates. *Controls* are un-injected sites,
used to count false positives. S/N is the signal-to-noise ratio. *Matched-filter S/N* is
defined in entry 2.1. *Harness S/N* is the audit injection harness's per-pixel S/N at native
resolution (audit report, glossary); the two definitions differ. The *injection harness* is
the audit's out-of-tree tool; the *injection-recovery tool* is `utils/injection_recovery.py`.
The *pilots* are two reduced training runs (10 rounds x 60 epochs x 249,600 samples), one per
generator. *Stage 1/2* are the two parts of the full-size v2 training (entry 2.6).

Dates are those recorded when the decision was taken.

---

## 1. Detection and scoring

**1.1 The proposal stage becomes a streaming path that scores every tile (option C). It is
then extended by a report-time exclusion of allocated satellite frequency ranges as the default
report setting (option D).**
- Decided: 2026-12-31, maintainer, choosing among options set out by the assistant on #451.
- Instead of: A, keep the 2048 threshold; B, lower the threshold per band. (C is the streaming
  every-tile path; D is C plus the report-time exclusion of allocated satellite ranges.) The
  assistant had named two ways to reach S/N ~10: another proposal statistic, or no proposal
  stage (scoring every tile); option C is the second.
- Why: the power samples are chi-squared with 204 degrees of freedom, which gives the statistic
  a median of 26.4 on noise (simulation); a line one channel wide (S/N summed over the 16 time
  bins of one scan) has a median statistic above 2048 from S/N 36, 256 from 18 and 128 from 15,
  so the threshold alone cannot reach S/N ~10. On 20 held-out L-band cadences scored by the v2
  pilot model, 863 of 5,044,533 every-window stamps scored above 0.99 (1.71e-4), against 741
  of 606,460 (1.22e-3) through the cascade. All but 7 of the 863 lie in ranges allocated to
  satellite navigation, mobile-satellite and meteorological services, radar, or outside the
  receiver's band. The every-window run took about 3.0 times the wall time (approximate: the
  node was shared) and peaked at 263 GB on a 450,000-stamp cadence, against 35 GB sampled on
  one cadence through the cascade. That memory cost is why the path must stream: tile,
  normalise, score, and drop, without writing stamp files of everything it scores (only
  candidates are kept, entry 1.3).
- Where: #451.
- Status: C is in force, off by default (entries 1.3, 1.8 and 1.9). The location probe and
  the injection-recovery tool follow the configured proposal (entries 1.10 and 8.13). D is
  pending: it is not built. The default does not move to C before C has been measured against
  the cascade on the same held-out trials; that comparison is in progress (see Open
  measurements).

**1.2 Energy detection skips frequencies outside the receiver's range and inside its notch,
using the same receiver-band table as the report-time flags (entry 4.4).**
- Decided: 2026-12-31, maintainer.
- Instead of: flagging those frequencies at report time only.
- Why: on the three-cadence real-data run (three L-band cadences at classification threshold
  0.5), 2,576 of 5,796 events (44%) lie entirely outside 1100–1900 MHz and 553 (10%) lie in
  the notch. Ma et al. also skipped these frequencies.
- Where: #632, #451.
- Status: in force for both proposals behind `--skip-receiver-regions`, off by default.
  Measured in part (entry 1.10); what is still owed before the default can be decided is
  listed under Open measurements. That decision remains with the maintainer.

**1.3 The every-tile path (option C of entry 1.1) is designed as follows: tiles on a regular
grid whose stride is the proposal stage's existing flank offset (half the stamp width with the
default settings); pixels cut by the same operation the proposal stage uses to store a stamp;
only candidates are kept on disk, in the format a cadence already has once its stamp file is
pruned (the sidecar, and the candidates' pixels in `.candidates.npz`), with a candidate's index
being its tile's index; a tile carries no proposal statistic, and an event made of tiles is
anchored at the centre of its representative tile; the kept files live in a directory keyed by
the run's fingerprint; the settings that switch the path on are off by default and enter the
fingerprints only when they are not at their default. A flank offset of zero channels means no
overlap: the stride is then the stamp width.**
- Decided: 2026-12-31, assistant (the design; that the path is built is entry 1.1). The kept
  format and the zero-offset rule were settled the same day, the second on a review note.
- Instead of: a stride of a full stamp width (a narrow line at a tile's edge is never centred)
  or of a third (half as many tiles again); keeping every tile above the screening threshold;
  computing the proposal statistic for kept tiles; the shared stamp cache (the kept files
  depend on the model and the thresholds); a stamp file holding one row per candidate (a
  candidate's database index would be its row in a file that is only complete once the whole
  cadence is scored); refusing a zero flank offset (the command line accepts it and the
  proposal stage runs with it); a threshold near zero on the existing path (entry 1.1 gives
  its measured cost).
- Why: a stamp's pixels are raw file power averaged in groups of eight and do not depend on the
  proposal stage, and the scoring code can already take a cadence in parts. A read-only census
  of the 5,587 cadence units in the production stamp cache gives 161.6 million tiles of 4,096
  channels, 81.6% of them inside the receiver's range and outside its notch (entry 4.4), against
  36.1 million stamps cut by the proposal stage; the half-width grid over the usable band is
  264 million tiles, 7.3 times the stamps. The encoder kernel runs at about 200,000
  observations a second per GPU, so reading dominates: about 4.9 band-reads per cadence against
  3 plus the extraction's today. Measured on the node: normalisation at 6,574 stamps a second
  per core with `legacy_split` and 492 with `observation_robust_log`; the forest at 137,000 to
  181,000 rows a second.
- Where: #451 (the design, the cost model and the amendment, comments of 2026-12-31); PR #638
  (the tile grid and its reader, whose tiles are bit-identical to the proposal stage's stamps
  at the same start: 5,872 tiles compared in review, no mismatch); PR #641 (the path itself,
  entry 1.8); PR #650 (events made of tiles); PR #651 (the pooled reader, entry 1.9); PR #652
  (recovery on the grid, entry 8.13).
- Status: in force, off by default. Of the five measurements owed before it can become the
  default, one is complete: a tile's score does not depend on how the cadence is scored
  (entry 1.8). Two are partial. Recovery on the grid by S/N is measured on two C-band
  cadences (5,067 to 5,251 and 6,190 to 6,376 MHz) and on two cadences covering 160 MHz of
  the L receiver's range (#643); it is still owed for the rest of the C and L bands (entry
  8.14) and for the S and X bands. Candidates per cadence:
  the tiles above each cutoff from 0.5 to 0.99 are counted on 30 L-band and 25 C-band
  validation units (#632); candidate and event counts per cadence under the production rule
  are still owed. Two are not made: wall time and peak memory against the existing path, and
  the encoder's steady-state rate inside the pipeline. The comparison with the cascade on
  the same held-out trials is in progress (Open measurements).

**1.4 The default decision rule is the deterministic score: a stamp is a candidate when the
forest's probability on the posterior-mean features exceeds 0.99**
(`inference.decision_score = "deterministic"`, `inference.classification_threshold = 0.99`).
- Decided: 2026-12-27. The assistant proposed it and the maintainer approved it.
- Instead of: the previous default: the screen, then the mean of 32 Monte-Carlo draws (latent
  samples from the encoder's posterior) above 0.99. A stamp had to pass both, so that rule's
  candidates are a subset of the screen's. It can still be selected with
  `--decision-score mc_mean`.
- Why: two audit measurements of clean ON-only recall with the v1.2.0 weights, both on
  backgrounds of a target the model never saw, HIP15638 (issue #447 says so for the release
  comparison, the audit report's section 1.1 for the synthetic test). In the release
  comparison, 30,000 clean cadences in the three S/N ranges shared by the two releases (matched
  subtype, S/N and background row): 0.84% under the old default and 78.6% under the
  deterministic score above 0.99. In the held-out synthetic test, 40,000 cadences per class:
  0.97% under the old default, 77.9% under the deterministic score above 0.99, and 96.6% above
  0.5. The two samples differ in size, and agree within a point on the deterministic score
  above 0.99.
- Where: #447, #449, PR #504; [audit report](audits/2026-12-pre-roadmap-audit.md), summary
  and section 1.1.
- Status: in force. The deterministic rule's real-data row count (16,547) replaces the old
  rule's count (14,776) as the regression reference (entry 8.1).

**1.5 A Monte-Carlo threshold is not carried from one retrain to the next. Any such threshold
is chosen per release from held-out per-class recall. The ratio of posterior noise to latent
spread serves as a cheap warning sign at training time.**
- Decided: 2026-12-24, assistant.
- Instead of: not recorded.
- Why: the posterior did not widen; the latent space contracted. Posterior sigma was about 0.03
  in both releases. In v1.1.0 seven of eight latent dimensions had a spread of 0.43 or more; in
  v1.2.0 six of eight had 0.23 or less (two independently trained models, so sets are
  compared, not dimensions). Sampling noise relative to latent spread was therefore about four
  times larger (0.17 against 0.04). Scaling sigma by 0.25 in the Monte-Carlo step alone lifted
  v1.2.0's clean recall from 0.7% to 73%; scaling v1.1.0's by 4 dropped it from 80% to 29%.
  Sampling noise and a different forest boundary both contribute. A link to a specific training
  change was not tested.
- Where: audit report, section 1.1 (F-48); #447, #448.
- Status: in force. The per-release check itself is #448 (open).

**1.6 The forest scores in 32 fixed, contiguous tree groups, summed in a fixed order, so that
scores depend only on content and not on catalogue order.**
- Decided: 2026-12-27, assistant.
- Instead of: single-threaded scoring or fixed row chunks on threads, both slower (reason
  recorded on PR #504).
- Why: forest stage 4.5 s against 4.2 s for the code before the change; identical rows for
  opposite catalogue orders; `screening_proba` equal to that of the code before the change.
- Where: #447, #449, PR #504.
- Status: in force.

**1.7 The probability calibrator is loaded once, and that load is checked. The check asks the
applying code to map 0.5 and accepts only one finite value in [0, 1]. A refusal states its
cause.**
- Decided: 2026-12-30, assistant; strengthened after review.
- Instead of: a first design that only checked that the scoring call exists (too weak).
- Why: review notes. No released model checked contains a calibrator file.
- Where: #628, PR #631; the retry behaviour is #630.
- Status: in force.

**1.8 How the tile proposal runs a cadence (`--proposal tile_grid`, off by default): blocks of
tiles, bounded in bytes, are read and scored one at a time; a cadence scored in parts is
completed by one explicit call, and a half-scored cadence is restored, also when its snapshot
cannot be saved; the candidates' pixels are written before the database commit; a tile run
keeps its files under `<display tag>/run_<fingerprint>` and uses only a directory that is
new, empty or its own; an energy-detection run refuses a tile run's directory; the sidecar
must hold the configured grid, and the observation files must be the planned ones when the
last block has been scored; validation requires `--inference-files`, the model's geometry in
positive integers and a usable grid step; the setting enters the fingerprints only when it is
not `energy_detection`, whatever the default becomes.**
- Decided: 2026-12-31, assistant. Two points were settled on questions of the implementing
  worker before any code was written: what survives a failure of the last steps, and a tile run
  and an energy-detection run in one directory. Six points were changed later the same day,
  after a senior review of the pull request and that reviewer's second pass: the run's tag in
  the directory and the rule for whose directory it is, the marker that keeps an
  energy-detection run out, the sidecar checks, the check of the observation files, the
  restore after a failed snapshot save, and the geometry rules at validation.
- Instead of: a completing scoring call on the last block with one block of lookahead (two
  blocks alive, and a special case for a last block without a valid tile); leaving the
  reference-cloud reservoir refusing every other cadence after a failed part, which is what the
  split scoring did before (nothing used it); an explicit `--preprocess-output-dir` used as
  given (a stamp file of an energy-detection run at the same path would give the figures the
  wrong pixels, and two tile runs with different thresholds would overwrite each other's
  candidate files); a directory named by the fingerprint alone, which was the first version
  (see Why); the plain tag in the directory (two machines that resolve the same second's tag
  on a shared data path would share it; a run's other files carry the display tag); refusing
  only a stamp file at a planned path (a pruned stamp directory has none left, and its
  sidecars and pixel files would have been replaced); a sidecar accepted when its starts
  were increasing, on the grid's phase and inside the band (starts 0, 8 and 4,096 passed
  where the grid was 0, 2,048 and 4,096); comparing the files by size and modification time
  only, as the stamp cache does (a restored file keeps both); the change time in that
  comparison (it also shows a file rewritten in place, but GlusterFS, which holds the
  archive, takes time attributes from a replica's bricks and cannot make change times match
  again after a self-heal or a rebalance, as its feature document on consistent time
  attributes says, so unchanged cadences could fail; tar's "file changed as we read it" on
  GlusterFS is that); holding the six files open
  for a whole cadence (the pooled reader that follows opens them per task, in worker
  processes); dropping
  the reservoir's backup when the cadence is marked as covered (a snapshot that could not be
  written then left the failed cadence's rows in the reservoir); a fixed number of tiles per
  block (eight times the memory when stamps are kept at native width); per-block progress
  lines at INFO (INFO reaches Slack); a user setting for the block size; hashing the proposal
  against the current default (a later change of default would change every
  energy-detection fingerprint).
- Why: the scoring call uses its completion flag only for the reference-cloud reservoir, so
  completion can be one call after the last part, and with the restore a failed cadence is
  recorded as failed and the next one is scored. What a tile run keeps is the outcome of
  scoring, not of preprocessing: two runs with one fingerprint can select different candidates
  (unseeded Monte-Carlo draws, a tile at the threshold, a forest setting the fingerprint does
  not cover, #644), and under the fingerprint alone the second run replaced the pixel file
  that the first run's rows point to. Scores are kept per tag in the database, so the files
  that hold their pixels are kept per run too. The stamp cache is different: its files depend
  only on the data and the energy-detection settings, so runs share them. A cadence's blocks
  are read one after another, and the files are opened again for each, so the planner records
  each file's inode number, size and modification time before it opens a header, and the same
  three are taken again after the last block: a difference fails the cadence for that pass.
  Each of the later points has a test that fails when the change is taken out. Five findings of
  the same review are not changed here, because energy detection shares them: #644, #645, #646,
  #647 and #648. In review, a randomised comparison of the reservoir against a reference model
  (4,000 sequences, 83,368 operations) found no mismatch, and both fingerprints of the default
  configuration and of five others are equal, hex for hex, on master and on the change. A block
  is 1 GiB of stored tiles in whole encoder steps: 5,120 tiles with the defaults and five GPUs,
  1.8 GB at the reading peak for float32 files and 2.5 GB for float64 files (measured in the
  release container).
- Where: #451, PR #641; [`INFERENCE_PIPELINE.md`](INFERENCE_PIPELINE.md), section "The
  tile-grid proposal (experimental)".
- Status: in force, off by default (merged as PR #641). Before the merge one validation
  cadence per band (L and C; v2 pilot model; threshold 0.5 so that there are rows to compare)
  was scored end to end twice: 1,996 and 767 candidate rows, none differing between the two
  runs. Every candidate and 2,000 other tiles per band were then cut and scored one at a time
  with the location probe's library: 3,996 and 2,767 tiles, no score mismatch and no
  membership mismatch (PR #641). Decision 1.9 covers pooled reading and normalization. The
  remaining limits are listed in `KNOWN_ISSUES.md`.

**1.9 Tile pool workers read and normalize blocks into shared memory owned by the main
process. Two blocks can be in flight within a cadence, and a tile cadence writes one row
per stage.**
- Decided: 2027-01-01, assistant. One point was settled on a question of the implementing
  worker: a pool worker is given its settings and buffers explicitly and relies on nothing
  it would inherit from a forked parent, so the same code is correct where pools are spawned.
- Instead of: returning pixel arrays through the pool's pipes, a memory-mapped scratch file
  per block, reading and normalizing in main-process threads, creating a pool per block, or
  attaching to shared memory for each task.
- Why: passing arrays through pipes serializes and copies blocks that can be about 1 GiB.
  Scratch files add file lifecycle and dirty-page writeback to transient data. Threads share
  the interpreter and would compete with the encoder feed for execution time. Forking new pools
  while prefetch threads run risks inheriting locks, and attaching for each task repeats work
  that a worker can do once at startup. Workers open their own HDF5 files because handles are
  unsafe to share across forks. The main process writes accumulated timing rows because only
  its database queue has a writer thread. One row per stage per cadence replaces the first
  version's roughly six new `pipeline_stages` rows per block (entry 1.8). The reader requires
  a full startup snapshot of worker objects. If a wait for a result times out and an original
  worker object is missing, the pass ends: a task it was running can never complete, and
  the reader cannot tell that task from the other pending ones, nor whether the
  worker was running one at all. At the default tile geometry a read task peaks at 0.79 GB for
  a float32 file and 1.56 GB for a float64 file (measured in the release container), so twelve
  concurrent readers hold about 9.5 GB or 19 GB beside 4.03 GB of shared memory.
- Where: #451, PR #651.
- Status: in force, off by default with the tile proposal (merged as PR #651).

**1.10 Receiver-region skipping uses one setting for both proposals and stays off until
measured. A tile is skipped only when its whole extent lies outside the receiver range or
inside a notch. Straddlers are searched. An unknown band label skips nothing. Record skips in
the sidecar and manifest. Tile blocks never span gaps in the kept grid. Energy detection
applies the same whole-extent test to coarse channels, detection windows and stamps.**
- Senior review: if skipping is enabled, refuse duplicate ordered files with conflicting
  normalized band labels so catalogue order cannot change what is searched. Compare the
  sidecar geometry with the planner's in-memory values before building the grid, and check
  the raw start types and count so corrupted metadata cannot determine the search grid.
  Require a boolean setting so a saved string cannot silently enable skipping. Record
  maximal inclusive ranges of rejected kept-tile indices on inferred rows so the counted
  rejections can be located in frequency. A failed cadence's next attempt can replace its
  sidecar and change the indices, so its failed row carries no ranges. When skipping is on,
  record the applied normalized band on the inferred row. Require a new tag if that label
  differs from the current normalized label or is unreadable. The label decides which tiles
  are searched, so a changed label is a changed run.
- Hosted review: refuse the setting unless the grouping columns contain exactly one band
  column. The band is read from the cadence group key, so without the column every label
  would be empty and nothing would be skipped, without an error. Log an unknown band label
  as a warning, not at INFO: for those cadences the setting the operator asked for does
  nothing.
- Energy detection (part 2): one rule at every level. The detection stage does not read a
  coarse channel wholly in a skipped region. A detection window wholly in one is neither a
  hit nor counted in the statistic's histogram. A stamp wholly in one is not placed.
  Anything that contains a searchable channel is kept whole. Two points differ from the
  design posted on #632.
  That design dropped a hit when its own frequency, its window's first channel, is skipped.
  A window is judged by its whole extent instead: the searchable channels next to an edge
  are covered only by windows that straddle it (fewer than one detection step of channels,
  128 by default), so the first-channel rule would leave them unsearched. The design also
  kept every stamp placed around a kept hit. With overlap search a flank stamp sits
  `int(overlap_fraction * stamp_width)` channels from the hit, half a stamp by default,
  and can lie wholly in a skipped region; it is not placed, so that nothing wholly inside
  a skipped region is read or scored. The record holds the label, the table values applied
  and the number of coarse channels left out per ON observation, not counts of windows,
  hits or stamps: no decision uses those, and the label, the table values and the rule say
  which part of the band a "no candidate" covers. With skipping enabled, the cascade's
  stamp file name hashes the label and table entry as well as the ordered paths. The first
  version compared the sidecar's record alone. Senior review showed that this could pair
  the wrong stamp file and sidecar if publication was interrupted between them or if two
  runs with different labels shared the cache. Stamp reuse and scoring still verify the
  sidecar record. Inference finds a cadence's earlier rows by identity, so a changed label
  requires a new tag even if other settings or the cache path also changed. With skipping
  enabled the receiver table itself is part of both configuration fingerprints, so a
  revised table is a changed run: its cached stamps are not reused, and a tag with rows
  scored under the earlier table is refused and needs a new `--save-tag`.
  A run made with the setting on before the table entered the fingerprints (the tile grid
  of part 1, which has not been in a release) cannot be resumed and needs a new tag.
- Band-label report (2027-01-01, assistant): in the closing summary of an inference command
  with skipping enabled, log each band's cadence count, count left out entirely, and minimum,
  median, and maximum skipped share among scored cadences. Warn once for each label whose
  cadences all had no searchable frequency. The report covers the cadences planned by the
  command's latest attempt, if that attempt passed its resume checks. A cadence counts as left
  out when that attempt itself refused it for lack of searchable frequency (preprocessing marks
  the planned unit). A score counts when the manifest holds it under the current configuration
  and the planned label. It is reported after failed attempts too, and before the exit after a
  permanent failure: a catalogue whose labels leave out every cadence ends with "No cadence
  results produced by preprocessing", and the report says why. It is not made when the command
  ends before its summary (a database write failure, an interrupt, a configuration file that
  cannot be saved). Instead of: (a) reading refusals from the manifest. Three versions did, and
  the senior review failed each on 2027-01-01. By the cadence key of every live row: rows left
  by an earlier catalogue, grouping or stamp directory were counted, and a changed grouping
  order read another column as the label. By configuration fingerprint: preprocessed and failed
  rows carry none and do not supersede, so a refusal left by an earlier attempt decided for a
  cadence whose files had been replaced. By row id above the attempt's start: an extra manifest
  read that could fail a run, and an id orders rows without saying who wrote them. (b) A check
  of each file's frequencies against its label. The census of 5,587 production sidecars on
  2027-01-01 found 310 units with no usable frequency under their label. All 310 were
  legitimate single compute-node slices at the edges of the recorded band. A wrong label on one
  slice looks the same, so a per-file check would flag legitimate slices.
- Decided: 2026-12-31, assistant. The rule for energy detection: 2027-01-01, assistant.
  The cache key and identity-based guard: 2027-01-01, assistant, on the senior review.
- Instead of: separate settings per proposal, skipping tiles that merely touch a skipped
  region, or recording skipped tiles only in the log. For energy detection: judging a
  window by its first channel, keeping stamps that lie wholly in a skipped region, or
  relying on sidecar comparison alone when different receiver labels share a cache.
- Why: reading the archive bounds a survey's wall time: a cold cadence is read at about 0.8
  GB/s whatever the reader does (#451, measurement of 2026-12-31). The geometry census reported
  there finds 18.4% of all tiles in these regions (29.8% of the recorded span at L, 19.3% at S,
  10.8% at C, 4.3% at X). Straddling tiles may contain usable channels. Breaking blocks at gaps
  avoids reads across skipped tiles, and recording the counts in the sidecar and manifest
  preserves the selection.
- Where: #632, [the tile-grid proposal](INFERENCE_PIPELINE.md#the-tile-grid-proposal-experimental),
  [receiver-region skipping in preprocessing](PREPROCESSING.md#receiver-region-skipping).
- Measurement protocol (2027-01-01, assistant): the injection-recovery tool keeps its
  placements independent of the setting, so a run with it on is paired, trial for trial,
  with a run with it off. A trial whose reference bin lies in a skipped region and that no
  kept stamp or tile covers is attributed `skipped_region`, unless a stamp the pipeline
  would place covers the bin and merging removed its hit (`absorbed`: it was searched).
  The rate read off the run with the setting on is `candidate_given_searched`: injected
  candidates over the measured trials whose attribution is not `skipped_region`. Instead
  of: placing injections only where the search looks, which would use another random
  stream and show nothing about the skipped regions. See
  [injection recovery](INJECTION_RECOVERY.md#receiver-region-skipping).
- Location probe (2027-01-01, assistant): the probe follows the configured proposal
  (`--proposal` overrides the saved value) and applies the setting in both modes. On the grid
  it lists every tile that contains the requested bin, scores each valid one, and marks the
  ones the search skips as not searched. The location's outcome is injection recovery's
  `verdict` on the searched tiles, so the two tools cannot disagree. The cascade CSV gains
  three final columns (`receiver_band`, `in_skipped_region`, `ed_covered`), empty with the
  setting off; the grid has its own layout, one row per covering tile. Instead of: refusing a
  tile-grid configuration (until now the probe accepted one and analysed it as a cascade); not
  scoring skipped tiles (the probe has always scored where the search does not look, and says
  so); one CSV layout for both modes (one row per frequency cannot hold two covering tiles).
- Measured (2027-01-01; #632, PR #656): in paired recovery runs with the setting on and off
  (tile grid at L and C, cascade at L) no placement's score changes and every trial's outcome
  is that of its searched placements. On the tile grid with the setting off and every tile
  above 0.5 listed, 30 L-band node units, one per validation cadence, hold 72.9% of their
  983,010 tiles where the setting would not search, and 63% to 79% (v2 pilot) or 69% to 73%
  (stage 1) of the tiles listed at cutoffs from 0.5 to 0.95 lie there; for 25 C-band units
  the figures are 14.7% of 819,175 tiles and 13% to 15% of the tiles listed up to 0.8. The
  share of listed tiles the setting removes is close to the share of scored tiles it
  removes, so it does not remove a dirtier part of the spectrum. How large that share is
  depends on the catalogue's units: 13 of the 30 L-band node units lie wholly outside the
  receiver's range.
- Status: in force for both proposals behind the setting, off by default (PR #653, PR #655).
  The injection-recovery tool (PR #656), the per-band report (PR #657) and the location probe
  in both modes (PR #658) apply it. Of what the decision of entry 1.2 asked to be measured
  first, the part above is done; the rest is listed under Open measurements. The default
  remains with the maintainer.

## 2. Training data and normalisation

**2.1 Training signals for generator v2 come from a physical signal model. Signals are rendered
in exact closed form at native resolution, with channel integration and Doppler smearing on the
real time axis. S/N is sampled as the matched-filter S/N per observation at the model's x8
resolution.**
- Decided: 2026-12-27, assistant; S/N definition settled in review on PR #492.
- Instead of: sampling the native-line S/N (sqrt(rows) x line power / per-channel noise).
- Why: the released models never saw narrow or slow signals. Ma et al. 2023 trained on drift
  within ±8 Hz/s, including zero. Consecutive observations start 17–81 s after the previous one
  ends (median 29 s over 5,197 cadences). The reason for the matched-filter definition is
  recorded on PR #492. Parameters: drift is a mixture within ±4 Hz/s weighted towards slow
  drift; FWHM log-uniform 1–200 Hz; gaps uniform 20–60 s; RFI patterns; default S/N log-uniform
  3.5–300. Both S/N values are recorded for every signal.
- Where: #460, #491, PR #492, #529, PR #530.
- Status: in force.

**2.2 The normalisation transform is an explicit, versioned contract, and the previous
behaviour is the byte-identical default. Generator v2's recipe uses `observation_robust_log`:
per observation, log power minus its median, in units of 1.4826 x MAD, passed through an
arcsinh.**
- Decided: assistant. The contract was set in PR #499 (2026-12-27); the transform was chosen as
  part of the v2 recipe in the plan on #460 (2026-12-28).
- Instead of: the two conventions that the audit found disagreeing. Inference normalised per
  cadence, as in the 2023 paper, which keeps the relative power of ON and OFF. Training
  normalised per observation, which discards it. Selectable transforms include
  `cadence_minmax_log` and `observation_robust_log`; the legacy recipe used `legacy_split`.
- Why: in the audit, applying training's per-observation scaling at inference lifted clean
  ON-only recall through the production rule from 0.97% to 9.0% and raised screen false
  positives from 1.8% to 6.5% (#453; audit report section 1.5). PR #499 left the choice of
  transform for the next model to a controlled comparison once generator v2 existed. That
  comparison (entries 8.3 and 8.4) compared whole recipes.
- Where: #453, PR #499, #460.
- Status: in force as part of the v2 recipe. The transform's own contribution has not been
  separated from the generator's (see Open measurements).

**2.3 Training backgrounds are partitioned by observing session into three partitions
(0.70/0.15/0.15). A per-band repair takes from the fullest partition and never empties one.
Hit stamps follow the inference convention.**
- Decided: 2026-12-27, assistant; corrected after review.
- Instead of: partitioning by a hash of the path list, which can split cadences that share
  files.
- Why: sliding cadences that share observations must not straddle partitions, and no file was
  found in two sessions (PR #502). Before the repair change, 17 of 535 strata of repairable size
  had an empty partition; after it, none did.
- Where: #466, #501, PR #502.
- Status: in force.

**2.4 Full-size v2 background set: 300 cadences per band, 8 coarse channels each, random plates
and plates around hits with k² of 128 or more.**
- Decided: 2026-12-27, assistant.
- Instead of: not recorded.
- Why: a hit threshold of 128 covers any production threshold down to that value. Result:
  1,200 shards, 55,380 plates (38,400 random, 16,980 hit), 257 sessions; 240 plates re-read
  without mismatch.
- Where: #460, #466.
- Status: in force (the set used by the v2 pilot and by stage 1).

**2.5 Generator v2 becomes the default only after these steps: a full-size background set, a
training run, recovery and leakage measurements, and then the change of default.**
- Decided: 2026-12-27, assistant.
- Instead of: not recorded.
- Why: reason recorded on the issue.
- Where: #460, PR #530.
- Status: pending.

**2.6 The full-size v2 training goes in two stages. Stage 1 is 20 rounds x 60 epochs x 499,200
samples. Stage 2 runs only if stage 1 beats the v2 pilot by at least five points in recovery of
proposed ON-only injections at S/N 30 (or at S/N 10 with every tile scored), with no more
controls accepted. Design iterations use validation-session cadences only. The eight
test-session cadences of the pilot comparison (entry 8.3) do not steer the recipe.**
- Decided: 2026-12-29, assistant.
- Instead of: going straight to the production budget (~8 days at pilot speed, later
  re-estimated at ~5 days).
- Why: production v1.2.0 used 50 x 100 x 499,200. The pilot took 11.3 h for ten rounds, with
  GPUs at a median 66% utilisation. Two declared measurements come first: throughput by
  per-replica batch (entry 2.7) and signals next to interference (entry 8.7).
- Where: #460.
- Status: in force. Stage 1 ran from 2026-12-30 to 2027-01-01 and ended with status 0 after
  41 h 37 min. Its evaluation (point 4 of the plan on #460) is in progress, and stage 2 has
  not been decided. The leakage measurement of entry 8.17 is context for that decision and
  does not enter the rule above.

**2.7 The per-replica batch size stays at 128.**
- Decided: 2026-12-30, assistant.
- Instead of: batches of 512 and 1,536.
- Why: median epoch time over epochs 5–8 was 77.5 s at 128, 115.3 s at 512 and 114.1 s at
  1,536. A second pass could not change the outcome.
- Where: #460.
- Status: in force.

**2.8 The dual-injection gate is to be fixed by testing the rendered tracks
(`starting_bin + drift*dt/df*y`, noise included), not by flipping the time axis.**
- Decided: 2026-12-23, assistant, after review.
- Instead of: flipping the time axis only; details on the issue.
- Why: 18–20% of accepted "true double" cadences had rendered tracks crossing inside an ON
  panel (19.7% by continuous crossing time, 18.4% requiring two sampled rows to bracket it).
  The gate tests a time-reversed line with slope noise, so its verdict is nearly uninformative.
- Where: #455 (open); audit report section 2 (F-08); #460.
- Status: pending. Generator v2 has no such gate; the legacy generator is unchanged until v2
  becomes the default (#455 open).

**2.9 The background compiler's catalogue-wide `realpath` pass for the partition-conflict check
is left unchanged.**
- Decided: 2026-12-27, assistant.
- Instead of: not recorded.
- Why: 41,274 calls take 76 s cold, 45 s warm and 12.6 min under load. That is the whole cost
  of re-running on a completed directory.
- Where: PR #502.
- Status: in force.

## 3. Input data and catalogue handling

**3.1 `coarse_channel_width` describes the data, not the model. It is no longer restored from
saved model configurations (later also the bandwidth), and `--coarse-channel-bandwidth-mhz`
is added.**
- Decided: 2026-12-27, assistant; corrected after review.
- Instead of: an explicit integer width as an override. Every released model restores 1048576,
  so the override would still mis-tile 2016 files.
- Why: on the 2016 cadence HIP63942, default mode now equals the code before the change run
  with `--coarse-channel-width 1033216`. The previous default mis-tiles it, and its scores
  differ by up to 0.47. Related rules: grid tolerance is half a fine channel; deterministic
  skips are final on resume only while the files and the configuration are unchanged; details
  on the issue.
- Where: #458, #459, PR #498.
- Status: in force.

**3.2 Oversized cadence groups that were not spliced across nodes are split into per-node
streams by file prefix, with stream key `"{Cadence ID}-{node}"`. The split is a grouping
parameter: on for inference, off for the background compiler.**
- Decided: 2026-12-30, assistant.
- Instead of: calling the shared grouper from the standalone per-band report. The report keeps
  its own grouper, with a parity test.
- Why: of 837 oversized groups, 836 split cleanly into 1,680 streams; one (NGC636) cannot be
  split. This adds 1,414 distinct cadences (3,661 -> 5,075).
- Where: #434, PR #615, #616.
- Status: in force.

**3.3 The catalogue cadence identifier is stored in its own TEXT column (`catalog_cadence_id`).
The INTEGER column is written only for canonical integers. The manifest records
`cadence_identity` (schema 10).**
- Decided: 2026-12-29, assistant.
- Instead of: writing the text into the existing INTEGER column (SQLite's affinity would still
  alter some values).
- Why: `int("57899_3577")` is 578993577, so the identifier is altered, not dropped. SQLite
  INTEGER affinity turns `'007'` into 7, `'5.0'` into 5 and `'1e3'` into 1000. Non-canonical
  spellings such as `-0` and `-05` are kept as text and do not match integer rows.
- Where: #470, PR #604.
- Status: in force.

## 4. The candidate product

**4.1 An event is a maximal chain of candidate stamps of one cadence unit, on one frequency
grid, whose channel ranges overlap or abut. Its representative is the member the triage order
ranks first; a Monte-Carlo spread of exactly 0.0 is a value, not a missing one; sidecars
written before #458 give their geometry through their `header`.**
- Decided: 2026-12-30, assistant; two points corrected by review before the first pull request.
- Instead of: one row per stamp (the triage CSV, which stays); a cap on the length of a chain;
  an ordering shorthand that treated a spread of 0.0 as missing.
- Why: the proposal stage places overlapping copies of a stamp at half-width offsets, so one
  detection is several rows. On a real three-cadence run at a loose threshold, 14,776 candidate
  stamps become 5,796 events; 3,005 events have one stamp; the extent of an event has a median
  of 11.4 kHz, a 90th percentile of 31 kHz and a maximum of 196 kHz (22 hits), so a chain does
  not run away on that data. That run, made on 2026-12-26 before the deterministic rule became
  the default (entry 1.4), is the regression reference of entry 8.1: its 14,776 candidate
  stamps are those of the previous rule (the screen, then the Monte-Carlo mean) with the
  candidate cutoff lowered to 0.5 and the screen at its default 0.5, a subset of the 16,547
  that the deterministic rule gives on the same cadences. The event figures of this entry and
  of entries 1.2, 4.2 and 4.4 all come from that candidate set; they describe the list's
  behaviour on real data, not the current default's candidate count.
- Where: #489, PR #626.
- Status: in force.

**4.2 Each event carries flags with their evidence: recurrence when at least three distinct
targets have an event within half a 0.2 MHz window of its extent, an allocation flag when its
extent overlaps a known satellite band, and an exclusion flag for the report's excluded ranges.
The list is ordered in two classes, events without a flag first, not by the number of flags.
Target names are listed once per recurrence group; an event carries a sample of at most six.
An exclusion range must be finite and positive with `LO < HI`, the same rule as the pipeline's
own option.**
- Decided: 2026-12-30, assistant; three points changed by review.
- Instead of: ordering by the count of flags (an allocation and a configured exclusion of the
  same band are one observation and would count twice); a per-event list of every nearby
  target (it named fewer targets than the count beside it, and its size grew with the square of
  the local density); accepting `LO == HI`.
- Why: on the same real run the defaults flag 1,517 of 5,796 events (allocation only 272,
  allocation and recurrence 618, recurrence only 627). With the per-event target lists, 26 of
  27 s at 100,000 events went into those lists and the JSON reached 186 MB at 30,000 events;
  after the change 100,000 events are annotated in 4.2 s.
- Where: #489, PR #629.
- Status: in force.

**4.3 The identifier of an event with geometry covers the cadence identity, the frequency grid
and the channel extent, so no two such events of a list share one. An event can have a figure:
up to five member stamps as columns, each normalised as the model saw it; a member whose pixels
cannot be loaded leaves an empty column. An inference run writes the event list itself at its
end, with the run's configuration handed to the writer.**
- Decided: 2026-12-30 and 2026-12-31, assistant.
- Instead of: an identifier of identity and extent only (two events of one cadence identity on
  two different grids shared it; figure files, `--event-id` and the evidence lists all key on
  the identifier); reading the run's configuration from its snapshot file (the inference
  command writes that file only after the visualisation suite); changing the order of the
  inference command to write the snapshot earlier.
- Why: under stated conditions (same machine and output path, same number of figures, same
  database rows, reference cloud and training artifacts) the command run later reproduces the
  run's three files byte for byte, which a test does in the real order. On the real run, 13
  figures are written in 6.4 s and twelve of them were byte-identical between two runs and two
  versions of the code.
- Where: #489, PR #633.
- Status: in force.

**4.4 Report-time flags use a cited receiver-band table that takes the widest range in print
for each band, each value read verbatim from the papers: L 1100–1900 MHz with notch
1200–1340; S 1700–2800 with notch 2300–2360; C 3900–8000; X 7800–12300. An event is flagged
only when it lies entirely outside its receiver's range or entirely inside its notch; a flag
reorders the list and says why, and drops nothing. The L notch is the value of three of the
four sources, not the narrowest in print.**
- Decided: 2026-12-30 and 2026-12-31, assistant. The search-time use of the table was the
  maintainer's decision (entry 1.2).
- Instead of: an earlier table that used only Price et al. 2020 values. It was corrected because
  it contradicted the widest-printed-range rule. For the notch: the intersection of the printed
  notches, 1200–1330 MHz. A wider notch flags more events, so the widest-range rule would mean
  the narrowest notch; the table takes 1200–1340 because Price et al. 2020, Lebofsky et al.
  2019 and Ma et al. 2023 give it and it is the interval Ma et al. excluded. The consequence is
  that an event entirely within 1330–1340 MHz is flagged, although the notch stated by Enriquez
  et al. 2017 (1.20–1.33 GHz) would leave it in band.
- Why: on the three-cadence real-data run (three L-band cadences at classification threshold
  0.5), 2,667 events are in range, 2,576 are outside it (44% of 5,796) and 553 are in the
  notch. Of the 4,279 events without an interference flag, 2,576 are outside the receiver's
  range and 454 in the notch; the flags move these 3,030 below the rest.
- Where: #632, PR #636; the citations are in [`CANDIDATE_EVENTS.md`](CANDIDATE_EVENTS.md).
- Status: in force.

## 5. Candidate vetting

**5.1 Track vetting (#500) predicts OFF positions with a linear or curvature-bounded quadratic
model. Presence needs any valid test; absence needs every test. A persistent line-shaped OFF
excess counts as a counterpart, whatever its origin. Estimates form an envelope: a claim is
tested against the highest estimate, and absence and upper limits against the lowest of eight
(`s12`, `s13`, `s23`, `left`, `right`, `nearest`, `clearance`, `floor`).**
- Decided: 2026-12-27 to 2026-12-28, assistant, through several reviewed versions. The module
  was frozen at method version 5.
- Instead of: earlier method versions (PR #575), among them version 2 (per-ON seed, independent
  tiles, Gumbel p, local noise per 256 channels, tracks peeled); and a fifth repair of a single
  reference estimate, which was declined.
- Why: earlier versions failed on noise, OFF dropouts, ripple and gain steps (review history on
  PR #575). On the vetting benchmark matrix (372 scenarios x 500 synthetic cadences,
  [`benchmarks/README.md`](../benchmarks/README.md)), an ON-only call with a limit below the
  true counterpart occurred in 581 of 93,500 counterpart cadences (0.6%), 485 of them for
  notches of half-width one, which the clutter gate does not detect. Upper limits are nominal
  one-sided 95% bounds; `on_only` also requires `upper_limit_thermal` <= 4.5 (`limit_gate`).
  Measured with a reduced search, not the defaults (#574).
- Where: #500, PR #575.
- Status: in force as frozen.

**5.2 The vetting input contract is that the cadence is float32 power, whatever dtype carries
it. A channel is unusable if a sample exceeds the float32 maximum or its time mean is below the
smallest normal. A row is unusable if a residual exceeds the float32 maximum.**
- Decided: 2026-12-28, assistant.
- Instead of: patching arithmetic sites one by one. That approach never ends, and it would
  change ordinary numbers; for example, `hypot` changes the last bit of every limit.
- Why: successive review rounds found new overflow paths (a 1e-300 scale, a 2e-322 subnormal).
- Where: PR #575; residual adversarial overflow is tracked in #577.
- Status: in force.

**5.3 A ratio to an overflowed (infinite) thermal error is `None`, not 0.0
(`control_to_thermal`). ON-only gates do not pass on NaN.**
- Decided: 2026-12-28, assistant.
- Instead of: keeping 0.0.
- Why: a ratio to an overflowed thermal error is not zero, and `upper_limit_thermal` already
  uses the same predicate. 0 of 30,951 ON-only events of the vetting benchmark matrix rest on a
  missing quantity.
- Where: PR #575.
- Status: in force.

**5.4 The vetting benchmark matrix (372 x 500) is re-measured once, on the frozen module, after
review is clean. Intermediate commits get only a cheap pre-flight. The comparison and the
differences it allows are declared before the run. Further non-blocking suggestions go to
issues, not into the module.**
- Decided: 2026-12-28, assistant.
- Instead of: re-running the matrix for every intermediate commit; a pairwise reach check,
  which was tried and reverted after it showed a regression and a miss.
- Why: the final run had 0 events differing beyond the declared differences, 0 of 372 summary
  rows differing, and tables identical in 153 of 154 lines.
- Where: #500, PR #575.
- Status: in force.

## 6. Training runs, checkpoints and resume

**6.1 Each training round is made durable in this order: flush, checkpoint, manifest, then
plots. A run's own manifest with no completed round, and with the VAE stage not recorded as
done, means a fresh start under the tag. A relaunch of a full tag needs the run's own manifest.
`ResumeRefusedError` is not retried.**
- Decided: 2026-12-28, assistant; corrected after review.
- Instead of: a first fresh-start rule that would have trained the forest on a randomly
  initialised encoder.
- Why: in real interruption tests, the code before the change loses the round and refuses
  relaunches, while the code after the change continues. In a seeded-run test, the code before
  the fix exits 0 with "Encoder appears untrained"; the code after the fix exits 1 and writes
  nothing.
- Where: #503, PR #551; known limits noted on #531.
- Status: in force.

**6.2 Resume restores or refuses. The manifest stores the configuration that defines the run.
A relaunch by tag restores omitted data options and refuses if anything differs. Restarting
uses `--restart-tag` (training only; needs a full `--load-tag`).**
- Decided: 2026-12-28, assistant; corrected by review.
- Instead of: `--force-tag` for starting over. That flag is the Hugging Face Hub re-upload
  option.
- Why: the Random Forest hyperparameter sweep's result, written into the hashed configuration,
  silently restarted runs from round 1 (also in the code before the change, #594), and unseeded
  runs could never resume. `training.overlap_data_generation` joined the runtime-only keys once
  a byte-identity test passed (#607).
- Where: #531, #594, PR #597, PR #607; #596, #600.
- Status: in force.

**6.3 Round checkpoints are checked against the manifest's digests. A relaunch loads the
matching pair from the checkpoint archive in place and copies nothing. Refusals never tell the
user to put files back into `checkpoints/`. Each start-up gets its own archive folder,
created with an exclusive `mkdir` with a numeric suffix plus an exclusive `flock` (on NFS: a
warning and no lock).**
- Decided: 2026-12-30, assistant, after review.
- Instead of: copying files back, which could overwrite another run's only copy; advising
  "start a new run under a new --save-tag", which is not a way out.
- Why: a real-run check with two runs under one model path passed (five launches). With the
  lock there were 0 failures in 600 trials, against 461 without it.
- Where: #606, PR #614; #613, PR #621; #620, PR #624; #625.
- Status: in force. Known gap: #625 (open).

**6.4 The forest set is committed by its evaluation artifacts, written last with the sha256 of
the forest and the calibrator. Publication order: invalidate, remove old artifacts, forest,
calibrator, artifacts. Invariants: the set is consumed only after verification; a
configuration on disk describes the forest on disk, or there is no configuration; a relaunch
never replaces a finished model. Every fresh start of a run tag archives earlier model files
and configuration.**
- Decided: 2026-12-29, assistant.
- Instead of: two intermediate designs removed in review (PR #609); a `return False` guard,
  which was not taken because it would train over a finished forest.
- Why: a reproduced review finding; 38 of 41 deliberately broken copies of the code (mutants)
  were each caught by a test.
- Where: #589, PR #609; #611. Out of scope on purpose: #596, #457, #606.
- Status: in force.

**6.5 In the forest stage, `final_save` runs before `rf_plots`. The invalidation anchor sits at
`final_save`.**
- Decided: 2026-12-28, assistant, after three failed reviews of earlier anchors. The final
  anchor was the reviewer's proposal, later moved after a review note.
- Instead of: anchoring after the retrain; in the stage machine before the retrain, which
  overwrote a correct configuration; or inside `train_random_forest`, which could pair an old
  forest with new artifacts.
- Why: 13,312 stub scenarios, with no crash point worse than the first anchor.
- Where: #587, PR #590; #589, #591.
- Status: in force.

**6.6 The SHAP stage has a time budget. Every pass submits its first chunk per worker, so a
budget never fails the stage. The scheduler does not cancel futures. A cache that was cut short
is recomputed when more time is allowed. Pass-level persistence is deliberately not built,
because the budget bounds the stage.**
- Decided: 2026-12-28 to 2026-12-29, assistant.
- Instead of: cancelling at the deadline (which races with the manager's stop); a minimum per
  pass, enforced as an error.
- Why: in simulation (1,500 samples, 32 workers), the mean cost of the samples kept relative to
  all samples is 1.0000 when started chunks are kept, against 0.9526 otherwise. One interaction
  sample on the v2 pilot's forest takes about 360 s, so its 1,500 interaction samples are about
  150 CPU-hours.
- Where: #583, #599, PR #602; #601, #603.
- Status: in force.

## 7. Runtime robustness and shutdown

**7.1 Signal handling (#463): a watchdog sends SIGUSR2 to the main thread, and the ordinary
handler decides on the interrupted frame, with bounded deferral (at most one second in
protected frames). No exception is injected into a thread through the C API. The
energy-detection pool initializer resets SIGTERM. Only the handoff instructions of
`Condition.wait` are protected. A repeat Ctrl-C within 1 s counts as the same request. SIGINT
and SIGTERM end the run with status 130 and 143.**
- Decided: 2026-12-27, assistant, after four independent reviews.
- Instead of: parking the main thread (deadlock on held locks); other unwind and deferral
  schemes rejected in review (PR #505); resending the same signal (cannot be told apart from a
  user's second signal).
- Why: a third review failed on `Condition.wait` (forced exit at the 30 s deadline). In the
  final cluster tests, one Ctrl-C was graceful in 9 of 9 runs (2.4–5.6 s, status 130). The
  container runtime delivers Ctrl-C twice.
- Where: #463, PR #505.
- Status: in force.

**7.2 On retry and best-effort paths, `raise_if_shutdown_requested(e)` is the first statement
after `except Exception as e`.**
- Decided: 2026-12-28, assistant.
- Instead of: not recorded.
- Why: reason recorded on the issue.
- Where: #545, PR #550.
- Status: in force. Known gap: the inference figure suite's handlers (#637, open). A handler
  that runs in a thread other than the main one must not get the check (entry 7.8).

**7.3 Lost-SIGTERM fix: workers take SIGTERM with the default action. The producer's handler
SIGKILLs its workers directly (no `Pool.terminate()`). Each worker watches a pipe from its
parent. Teardown has its own 5 s deadline. `shutdown()` kills a producer's children by PID and
start time if the producer does not react. `await_round()` gives up 10 s after the producer
dies.**
- Decided: 2026-12-27, assistant; revised under review.
- Instead of: `PR_SET_PDEATHSIG` SIGKILL for workers (wrong for replacement workers in a spawn
  pool); a thread started in the handler for spool removal, which was replaced by a direct
  call.
- Why: in reproduction, the code before the change got stuck in 2 of 1,500 cycles and the fix
  in 0 of 6,000. Killing the main process left the code before the change stuck in 2 of 30 and
  the fix in 0 of 30. 33 of 33 deliberately broken copies of the code (mutants, each removing a
  single rule) were caught by a test.
- Where: #524, PR #536 (also closes #537, #538); #539.
- Status: in force.

**7.4 A durable record (`producer.json`) decides whether a stale producer is reaped. It holds
the PID with kernel start time for producer and main, plus host, PID namespace and boot. A
pidfile without a record is never acted on. The guard runs first in
`TrainingPipeline.__init__`.**
- Decided: 2026-12-27, assistant.
- Instead of: a one-minute window plus conditions.
- Why: about seventy deliberately broken copies of the code (mutants, each changing a single
  rule), each caught by a test (64, then 9 more); five real-process tests; an end-to-end guard
  check on the main branch. Known limit, shared with the code before the change: the workers of
  a producer that is already gone cannot be found, which is bounded at one task per worker.
  Non-atomic signalling by PID is not addressed.
- Where: #523, PR #527; #528.
- Amended: 2027-01-01, assistant. A recorded process counts as stopped when it is reported
  as a zombie or as `dead` (state `X`), not as a zombie only. Why: two unit lanes failed with
  "survived" for processes that had exited; in the release container on the cluster, of 400
  killed orphans polled until gone, 39 were seen as `dead` and 37 of them after having been
  seen as zombies, so a zombie-only test reads an exited process as running again. Here the
  old rule could only refuse to clear a directory, never clear one under a live process.
  Where: #649, PR #660. The kill script still tests for the zombie state only (#659).
- Status: in force.

**7.5 Database failure policy: permanent errors are isolated per row. Transient errors get a
bounded retry, then a failed state. A PENDING/STARTED/DONE/ABANDONED handshake makes a caller's
timeout on a queued request always mean "not committed". Once the writer has started a request,
the caller waits for its outcome up to `db.request_hard_timeout_s` (3,600 s, a warning every
60 s), then raises a distinct outcome-unknown error; inference then writes no `failed` row and
prunes nothing.**
- Decided: 2026-12-27, assistant, after a failed review.
- Instead of: removing the per-row fallback, which the first review failed.
- Why: a reviewer showed a live `inferred` row next to a `failed` one after a timeout.
- Where: #462, PR #497.
- Status: in force.

**7.6 Captured stderr is drained at shutdown without holding locks across a logging call, and
the drain waits for no other thread. The cost is that a racing write's unfinished line may be
logged ahead; the docstring and the documentation state this. The signal-cleanup budget
includes the new `monitor.final_plot_timeout` (60 s), which raises the default budget from 650
to 710 s.**
- Decided: 2026-12-27, assistant, after three rounds of independent review.
- Instead of: a shared condition with an unbounded wait; per-thread locks (the drain waited for
  its own lock); the owner holding its lock across logging (deadlocks); a bounded wait plus
  hand-over (strands text).
- Why: reason recorded on the issue.
- Where: #506, PR #510.
- Status: in force.

**7.7 In captured stderr, a traceback ends at its summary line. Continuations from the same
write stay with it, and a group ends at the first line without the group margin.**
- Decided: 2026-12-27, assistant.
- Instead of: keeping lines after a traceback at ERROR until a blank line. Python prints no
  blank line after a traceback, so every later thread notice became an ERROR.
- Why: found in review.
- Where: #506, PR #510.
- Status: in force.

**7.8 The SHAP thread's wrapper records any `BaseException`. Without a stop request, the five
SHAP plots fail with the recorded error. The thread's shutdown check stays
`if shutdown_requested(): raise`.**
- Decided: 2026-12-28 to 2026-12-29, assistant, after review.
- Instead of: recording `ShutdownRequested` only (a `KeyboardInterrupt` from a pool worker
  escapes the same way); using `raise_if_shutdown_requested` in the thread (a `BaseException`
  would end the thread).
- Why: a reviewer showed the SIGINT path in the manager.
- Where: #601, PR #605; #599.
- Status: in force.

**7.9 Under a `/proc` that cannot be verified as the pipeline's own, temporary file names carry
no owner, and the sweep looks none up. Owner-less name: `<target>.unowned.<pid>.<hex>.tmp`.**
- Decided: 2026-12-28, assistant.
- Instead of: a first version that a review failed on an ambiguity.
- Why: reason recorded on the issue.
- Where: #539, PR #540.
- Status: in force.

**7.10 Kill script selection: a producer under PID 1 is no longer called an orphan without
looking, because in a container the main process can be PID 1. The test for a Python parent is
case-insensitive.**
- Decided: 2026-12-27, assistant.
- Instead of: not recorded.
- Why: a review found text from `ps`'s error stream parsed as data. In private namespaces, real
  runs were stopped and reaped as designed.
- Where: #473, PR #519.
- Status: in force.

**7.11 Kill-script tests run only inside a private PID namespace. They skip unless both test
wrappers resolve as files on PATH. A dry run must name a fixture process before any automatic
selection may send a signal.**
- Decided: 2026-12-27, assistant.
- Instead of: relying on a `pgrep` wrapper. On a node whose temporary directory is mounted
  `noexec` the wrapper is skipped and the real `pgrep` runs.
- Why: outside a private namespace, the script's automatic selection can match any pipeline
  process on the same node.
- Where: #473 (the kill script); no separate issue recorded.
- Status: in force.

## 8. Measurement and evaluation protocol

**8.1 Real-data regression: each change is compared, before and after it is merged, against the
code before it on three real cadences with the released v1.2.0 weights. The candidate threshold
is lowered to 0.5 so that there are rows to compare (14,776; 16,547 under the deterministic
rule). Runs share cached stamps. Changes that touch detection, merge or placement run cold,
without shared stamps.**
- Decided: 2026-12-27, assistant.
- Instead of: the released threshold, which gives zero candidates, so the comparison is empty.
- Why: sharing cached stamps saves the extraction time of each run; the first regression on
  PR #541 linked cached stamps and never executed the changed functions.
- Where: PR #541 (the cold-cache rule), PR #504 (the 14,776 and 16,547 row counts).
- Status: in force.

**8.2 The injection-recovery tool replays production's merge and placement exactly, through two
extracted functions. It places one injection per coarse channel per pass, each evaluated alone
against the baseline hit list. The joint result of a pass serves the cluster parity test.**
- Decided: 2026-12-28, assistant.
- Instead of: the pre-merge "would propose" of the candidate-location probe
  (`utils/probe_candidate_location.py`).
- Why: parity showed 0 mismatches over 5,121 stamps. On the real cadence NGC7454, the decision,
  screening, `mc_mean` and `mc_std` differ by exactly 0.
- Where: #535, PR #541.
- Status: in force.

**8.3 The generator comparison (#460) was pre-registered on the issue before any record was
read. Held-out catalogue: the 37 test-partition sessions minus legacy training targets and
other exclusions (686 cadences). Settings: tool defaults, 2 cadences per band, seed 11,
6 injections per cell, production cascade. Reading rule: a full-size v2 run is justified if v2
is not worse at S/N ≥ 100, is at least as good on zero/slow drift and narrow signals, and
accepts no more controls.**
- Decided: 2026-12-28, assistant.
- Instead of: not recorded.
- Why: the test partition is uneven (3.1% of C plates, 36.7% of X plates). The matched
  operating point, negatives, reference count, trial score and cutoff rule were fixed before
  any record was read. The analysis script was written before the runs and checks pairing
  first: all 5,040 trials per model were paired, with no difference in twelve quantities the
  model cannot influence.
- Where: #460.
- Status: in force as the protocol of record for the pilot comparison.

**8.4 Outcome of the pre-registered comparison: all four conditions hold, so a full-size v2 run
is justified. This does not decide the default generator.**
- Decided: 2026-12-28, assistant, applying the reading rule of entry 8.3.
- Instead of: not recorded.
- Why: among ON-only injections that the proposal stage covered, candidates under each model's
  production rule: 14.1% (legacy) against 69.6% (v2); zero drift 0 of 154 against 61.7%. At
  the matched operating point: 25.9% against 78.5%. Controls: 0 of 2,520 for both. AUC 0.768
  against 0.970. Limits: the test is in-distribution for v2, uses eight cadences, and uses
  pilot-size models. The legacy pilot was a reduced recipe (10 rounds x 60 epochs x 249,600
  samples, seed 20261227).
- Where: #460.
- Status: in force.

**8.5 Recovery with every tile scored (`utils/injection_recovery.py --stat-threshold 0`) was
exploratory. Its read-outs were declared before launch, it was read only after the
pre-registered report, and no threshold, rule or model was chosen from it.**
- Decided: 2026-12-28, assistant.
- Instead of: not recorded.
- Why: C and L were added because 42% of un-injected L sites already carry a proposal at 2048
  and 67% at 128. Results for v2 at S/N 100: 97–99% (X, S), 94% (C), 87% (L). In every band, 0
  un-injected sites had a candidate.
- Where: #451.
- Status: in force (evidence for entry 1.1).

**8.6 False positives per tile: production inference of the v2 pilot on a seeded sample (seed
451) of 20 held-out L-band cadences, with every window proposed (`--stat-threshold 1e-9`,
`--classification-threshold 0.5`), then the same catalogue through the cascade at 2048 for
comparison. Read-outs were fixed in advance, and no cutoff, threshold or design was chosen from
the run.**
- Decided: 2026-12-29, assistant.
- Instead of: a threshold of 0, which the CLI refuses.
- Why: see entry 1.1 for the result (863 of 5,044,533 every-window stamps above 0.99).
- Where: #451.
- Status: in force (evidence for entry 1.1).

**8.7 Interference read-out for v2 training: ON-only injections are grouped by the largest k²
of the un-injected stamp. "Outside what training covers" means that more than half of the
failures at interference sites at S/N 100 fall in the top group. Because k² saturates, a second
ruler (peak amplitude in robust sigmas) was declared before reading.**
- Decided: 2026-12-30, assistant.
- Instead of: k² alone.
- Why: k² ceilings depend on shape (a one-bin line reaches about 8e3 by 100 sigma and never
  exceeds 8.05e3). At L, 1 of 26 failures lies above the 99th percentile by k² and 0 by
  amplitude. At C, all 630 trials were on clean sites. Outcome: L and C give no reason to
  change the background set.
- Where: #460.
- Status: in force.

**8.8 Training throughput protocol: eight epochs per launch, with the figure taken as the median
of epochs 5 to 8, two passes, and no other work on the node.**
- Decided: 2026-12-30, assistant; amended before any result was read.
- Instead of: the original three-epoch protocol.
- Why: the pilot log shows warm-up in the first epochs, and other work had shared the node.
- Where: #460.
- Status: in force.

**8.9 Audit measurements of the decision rule go through the production decision, not the
deterministic score compared with `≥`. They include a per-observation float32 arm and a
held-out background source (target HIP15638).**
- Decided: 2026-12-23, assistant, accepting review findings.
- Instead of: reporting headline recall from the deterministic score alone.
- Why: production's decision is the cascade with a float32 comparison, and only backgrounds the
  model never saw measure generalisation.
- Where: audit report, section 1.1; #447.
- Status: in force.

**8.10 The proposal threshold's effect was measured two ways. The injection harness was re-run
with only `inference.stat_threshold` changed (512, 128). The unmodified pipeline was run at
512, 256 and 128 on a band-stratified random sample of 40 cadences (six RFI-saturated cadences
excluded), with a cold baseline at 2047.**
- Decided: 2026-12-24, assistant.
- Instead of: reading thresholds off the recorded statistic alone, or off a raw
  window-exceedance rate.
- Why: the proposal stage proposes nothing below harness S/N 50, with a noise floor of ~80
  (95th percentile 107). The recorded statistic predicted the placed stamps exactly (0 of 3,600
  off the diagonal at both thresholds). At 512, the deterministic score > 0.99 recovers 84.0% at
  harness S/N 20, against 0% at today's threshold; the Monte-Carlo rule recovers 23.3%. On the
  40 cadences (cold runs on a shared node), stamps grew x1.45 / x1.69 / x2.10 and wall time was
  29.2 / 30.0 / 31.4 / 35.1 min.
- Where: audit report, section 1.3 (F-46, F-50); #451.
- Status: in force (evidence for entries 1.1 and 1.4).

**8.11 The injection harness was checked against physical injection: injections were written
into real copies of one cadence's files, and the unmodified pipeline was run. The parity claim
is limited to that one quiet L-band cadence.**
- Decided: 2026-12-24, assistant; claim narrowed after review.
- Instead of: accepting the argument that aggregate rates are unbiased without measuring it; the
  wording that the harness's results are the deployed pipeline's results.
- Why: the harness gave 10 of 480 candidates and production 14 of 480 (2.1% against 2.9%;
  difference +0.8 points, 95% interval about -0.6 to +2.4). Only 5 of the 19 signals called by
  either were called by both. The deterministic stages agree exactly. A five-GPU run gave the
  same 14 candidates with identical scores.
- Where: audit report, section 1.4; #452.
- Status: in force.

**8.12 The injection harness has a width axis (the 2.79 Hz tone and widths from 22 to 250 Hz), a
zero-injection positive control and a training-like mode (width 20–500 Hz, |drift| 0.05–6
Hz/s). Rows of different width are not pooled as equal power.**
- Decided: 2026-12-23, assistant; grid revised after review.
- Instead of: an earlier grid; the revised grid adds S/N 1 and 2, with training-like harness
  S/N 2–200 (details on #452).
- Why: the harness tone is 2.79 Hz, while training widths were 0.7–509 Hz (median about
  236 Hz). Training-equivalent S/N is about 6.93 q x harness S/N, where q is the share of the
  native peak left in the brightest pixel after the x8 averaging: about 1 for broad signals and
  about 0.13 for a one-bin tone, so no single conversion applies across the grid.
- Where: audit report, sections 1.3–1.4; #452.
- Status: in force as the harness definition.

**8.13 Recovery on the tile grid counts the grid tiles that cover the reference bin, with the
same injections as a cascade run of the same seed.**
- Decided: 2027-01-01, assistant.
- Instead of: `--stat-threshold 0` on the cascade (entry 8.5), which places stamps around
  hits. Running energy detection in grid mode for a "would the cascade have proposed it"
  column would read every coarse channel. Two runs with one seed give the same comparison.
- Why: Placement and pass packing are shared across proposals. Both proposals count coverage
  of the reference bin, so the two runs can be compared trial by trial. The harness uses
  production's grid starts and scores only the tiles covering a pass's reference bins, once
  with the overlays and once on clean data. Each tile's own candidate flag and reference
  offset measure the response by position inside a tile. Grid recovery counts one outcome
  per trial.
- Where: #451, PR #652.
- Status: in force.

**8.14 Recovery and candidate-load figures are reported by receiver region: inside the
receiver's range and outside its notch ("searchable"), in the notch, and outside the range. A
figure quoted for a band counts the searchable trials only and says how many there are.**
- Decided: 2027-01-01, assistant.
- Instead of: one figure per catalogue band label.
- Why: a catalogue unit is one backend node (187.5 MHz) or a splice of several, and it
  records frequencies the receiver does not deliver: the L-band nodes run from 751.5 to
  2,251.5 MHz, the receiver from 1,100 to 1,900 MHz less its notch (entry 4.4). The two
  L-band validation cadences used by every recovery run up to then span 751.6 to 938.6 MHz
  and 1,127.1 to 1,312.8 MHz: 505 of their 630 ON-only trials lie outside the range or in the
  notch, so the "L band" figures reported from them were not figures for the L band. This was
  found when the first recovery run with `--skip-receiver-regions` left 80% of its L trials
  unsearched, and the earlier statements were corrected on the issues that held them.
- Where: #460 (the correction, and the region-restricted tables declared for the stage
  evaluation before any stage-1 result existed), #643, #632.
- Status: in force.

**8.15 A comparison between groups of observing sessions carries its uncertainty by session:
whole sessions are redrawn with replacement within band and partition, every row of a drawn
session goes with it, and the estimator is recomputed. Intervals that count rows are not used
for such comparisons.**
- Decided: 2027-01-01, assistant; declared on #460 before the rows of the measurement it was
  first applied to existed.
- Instead of: binomial intervals and tests on rows, which the first reports of point 4.3 of
  #460 used and which were then corrected; redrawing cadences (the partition and the
  interference environment are by session); a mixed-effects model.
- Why: rows of one session are not independent. In the data of entry 8.17, stage 1 accepts
  between 22% and 58% of the true rows of a test session under the production rule (37
  sessions), and 46% of the test-session rows come from 6 X-band sessions. In a simulation
  with those session counts and a true gap of 10 points, the row-counting 95% interval held
  the truth in 193, 126 and 83 of 200 cases at a session spread of 0, 4 and 8 points, the
  session interval in 188, 182 and 178 (the third addendum on the issue, from an earlier
  version of the code, has 179 for the last). Recomputed by session, the intervals of entry 8.17
  are 1.5 to 2 times as wide as first posted. Known limit: a band with few sessions in a
  partition gives the redraw little to work with (the test partition of the v2 background
  set holds two C-band sessions), so such an interval is itself too narrow.
- Also decided: the bands of an estimate are fixed by the data, a redraw that leaves one side
  without rows in one of them is not used, and when more than 5% of the redraws are unusable
  no interval is given. Two tests of agreement between two datasets, both built on
  per-session differences, failed independent review before any result was read (the tail
  of a percentile bootstrap is not a test of the null; a sign-change test is invalid when
  the two sides have unequal rows and acceptance is rare). That comparison is reported as a
  description, with the rule for its use fixed in advance.
- Where: #460 (point 4.3: the second, third and fourth addendum of the third part, and the
  correction of the second part).
- Status: in force.

**8.16 A comparison at a cutoff chosen from the data re-estimates the cutoff inside the
resampling.**
- Decided: 2027-01-01, assistant.
- Instead of: treating the matched cutoff as known.
- Why: the cutoff that accepts at most 1% of the false rows is fixed by the 60 to 75 false
  rows above it. With the cutoff treated as known, the first report gave the difference
  between stage 1 and the v2 pilot at their matched cutoffs as -3.34 points with the interval
  [-4.85, -1.82]. With each cutoff re-estimated in every replicate the interval is
  [-6.06, -0.01], and on fresh rows scored by both models the difference is +1.10
  [-0.89, +3.90] (sessions redrawn as well, entry 8.15). The first statement was withdrawn on
  the issue.
- Where: #460 (point 4.3, the corrections to its first and second part).
- Status: in force.

**8.17 The leakage of training backgrounds into evaluation is measured on generated rows that
no model has seen. One fresh dataset, scored by both v2 models, is split by the partition the
models were trained under. A second background set, compiled from the same catalogue with
another seed, has every plate classified against the first set, which separates the plates
from the sessions.**
- Decided: 2027-01-01, assistant; each method was posted on #460 before its rows were
  generated, the second with four addenda.
- Instead of: a retrain with held-out plates (days of GPU time); the training runs' own saved
  evaluation rows (the two runs' rows are different draws, and the saved rows carry no
  session labels).
- Why: the measurement needs rows drawn the same way for both models, and the two background
  sets must mean the same by a cadence and by a plate. They were compiled at different
  commits, so this was checked: the 1,625 cadences set aside at planning are the same, the
  167 cadences both sets hold agree in every per-cadence column, and the 22 plates both sets
  hold are identical bit for bit.
- Result: under the production rule the v2 pilot accepts 50.4% of the true rows on
  training-session backgrounds and 40.4% on test-session backgrounds, stage 1 62.8% and 44.8%.
  Stratified by band, the gaps are +10.19 [+7.78, +12.52] and +18.35 [+15.39, +20.94] points
  (intervals by session, entry 8.15). Validation sessions sit with test sessions (-0.16
  [-2.50, +2.00] and -1.23 [-4.22, +1.35]). On the second set, new plates from cadences the
  first set holds, in training sessions, are accepted +3.90 [+1.49, +6.07] and +3.20
  [+0.35, +5.63] points more often than plates of test sessions. That difference comes from
  the C band, where the test partition is two sessions: without that band it is +1.27
  [-1.38, +3.53] and +0.02 [-3.39, +2.77] (a look made after the result was read, and
  labelled so on the issue). The advantage therefore belongs mostly, and possibly wholly, to
  the individual plates, and the partition by session (entry 2.3) does what it was made for.
- Where: #460 (point 4.3: the method notes, the results and the corrections), #450.
- Status: in force as the measurement of record for the v2 models. It does not enter the
  stage-2 rule of entry 2.6.

## 9. Tooling, reports and dependencies

**9.1 The resource monitor reads memory from `/proc/<pid>/status` counters:
`min(sum RssAnon, AnonPages)` + largest `RssFile` + largest `RssShmem` + RSS of processes
without counters.**
- Decided: 2026-12-30, assistant; corrected after review.
- Instead of: `memory_full_info().pss`; a sum of `RssAnon`, which over-counts forked children
  (9,378 MiB for ~1,042 MiB held). An exact `Pss_Anon` reading at round boundaries was noted
  but not built.
- Why: one `smaps_rollup` read takes 1.7–2.7 s. Training epochs went from 141–148 s to 81 s
  (median of epochs 5–8) with the fix.
- Where: #617, PR #619.
- Status: in force.

**9.2 The candidate-location probe (`utils/probe_candidate_location.py`) divides by the PFB
response it computes, and always by the in-memory response it has verified. It never falls
back to spline flattening.**
- Decided: 2026-12-27, assistant.
- Instead of: a silent spline fallback.
- Why: without a cache, 8 of 8 rows from the code before the change differ from its own
  with-cache output; the code after the change is byte-identical in both cases.
- Where: #476, PR #518.
- Status: in force.

**9.3 Configuration suggestions advance one step per round: the solver's patch or one simple
proposal, first error first, never returning to a state already seen (`_MAX_SUGGESTION_SOLVES =
8`). "Unresolved" is keyed by `(field, fix_kind, cli_flag)`. No partial sentence is printed
under an empty set.**
- Decided: 2026-12-28, assistant.
- Instead of: applying every proposal together, which set a valid
  `--detection-window-size 256` to 0.
- Why: on 3,284 seeded failing command lines, every set reported complete re-validated (0 of
  2,328 left an error), and 298 lines went from partial to complete against the first version.
- Where: #572, PR #582.
- Status: in force.

**9.4 In the solver's count check, the two neighbouring multiples of 4 are candidates.**
- Decided: 2026-12-28, assistant; corrected after review.
- Instead of: requiring both counts to be multiples of 4, which left the solver with no nearby
  candidate.
- Why: a review finding was reproduced; a sweep of 762,432 cases found no disagreement.
- Where: #565, PR #573; #569, #572.
- Status: in force.

**9.5 A UMAP fit pool of fewer than four latents skips the latent GIFs with a warning and is not
counted as a plot failure (`UMAP_MIN_FIT_POOL = 4`).**
- Decided: 2026-12-28, assistant.
- Instead of: a bound of 8 on the UMAP fit cap, which was withdrawn because the number of strata
  depends on the data.
- Why: in umap-learn 0.5.7, pools of 1 to 3 raise, and pools of 4 and above fit and transform.
- Where: #557, PR #555, PR #581.
- Status: in force.

**9.6 The read cache for the injection-recovery tool is not merged; only the guide's cost
section changed.**
- Decided: 2026-12-28, assistant.
- Instead of: the read cache (records byte-identical); a redesign that shares slices between the
  baseline and injection passes.
- Why: a slice read takes 0.065 s warm against ~1.5 s cold. With the cache, the run took 821 s,
  against 791 s without it. The earlier comparison had mixed cold and warm runs.
- Where: #542, PR #558.
- Status: in force.

**9.7 The README's CLI reference is replaced by the command that prints it.**
- Decided: 2026-12-28, maintainer.
- Instead of: not recorded.
- Why: the README goes from 1,310 to 583 lines.
- Where: #561, PR #564.
- Status: in force.

**9.8 `pytest` and `hdf5plugin` are pinned in `requirements-container.txt`. CI's three jobs stand
for the conda runtime (3.10), the ranges (3.11) and the container (3.12). Checks enforce that
every manifest pin lies inside the declared range and that the image build pins everything it
installs.**
- Decided: 2026-12-27, assistant.
- Instead of: not recorded.
- Why: `pytest 9.1.1` and `hdf5plugin 7.0.0` arrived unpinned through `setigen`, and the index
  then offered 9.2.0 and 7.1.0, outside the declared ranges.
- Where: #483, PR #512; #516, #517.
- Status: in force.

**9.9 Tests import `benchmarks` by file path, because CI runs bare `pytest` and the repository
root is not importable there.**
- Decided: 2026-12-28, assistant.
- Instead of: package imports.
- Why: the first CI run failed with `ModuleNotFoundError: No module named 'benchmarks'`.
- Where: PR #575.
- Status: in force.

**9.10 The dependency check's time limit goes from 20 to 45 min.**
- Decided: 2026-12-27, assistant.
- Instead of: not recorded.
- Why: reason recorded on the issue.
- Where: #508, PR #509.
- Status: in force.

**9.11 No action on the low-severity setuptools alert. Its fix lies only above the documented
`setuptools<81` ceiling, and the alert belongs with the dependency items.**
- Decided: 2026-12-28 and 2026-12-30, assistant.
- Instead of: not recorded.
- Why: the alert concerns a Windows-only path escape, first patched in 84.1.0.
- Where: #543; #479.
- Status: in force.

---

## Open measurements

Measurements still owed:

- **Normalisation against generator.** The v2 recipe changed the generator and the
  normalisation (`observation_robust_log`) together. The pilot comparison measured the whole
  recipe, so the transform's own contribution has not been separated from the generator's. It
  should be stated as such wherever the v2 result is reported (entry 2.2).
- **Every-tile path against the threshold path.** Option C becomes the default only after it
  has been measured against the cascade on the same held-out trials (entries 1.1 and 1.3).
  The runs are in progress (#460, point 4).
- **Receiver-band skipping.** Before the setting becomes the default, #632 asks for stamps,
  candidates and events per cadence before and after on the validation cadences of each
  band, and for the assurance that no injected signal inside the receiver's range is lost;
  its design note adds the wall time with and without the setting, per band. Done (entries
  1.2 and 1.10): the paired recovery runs (tile grid at L and C, cascade at L), and the
  tiles the grid lists at L and C. Still owed: the cascade's paired run at C; the S and X
  bands (the draw of one unit per validation cadence on #632 gave L and C units only); the
  cascade's stamps, candidates and events per cadence with the setting on against off; wall
  time with and without, per band.
- **Generator v2 as default.** Stage 1 has run and leakage has been measured for the v2 models
  (entries 2.6 and 8.17). Recovery on held-out cadences is in progress (#460, point 4). Stage
  2 at the production budget runs only if stage 1 beats the v2 pilot by at least five points
  (entry 2.6).
- **Background leakage of the legacy model.** The effect is measured for the v2 models (entry
  8.17). The legacy model's own overstatement has not been measured: its evaluation rows were
  not kept by session (#450).
- **Max-pool or two-channel input.** Averaging 8 fine channels lowers the per-pixel S/N of a
  one-channel tone by up to sqrt(8). A max-pool or two-channel (mean, max) input is to be
  tested as a training arm, not assumed. No issue has been filed yet.
- **Monitor fix and inference speed.** Training epochs went from about 145 s to 81 s. The gain
  for inference is real but has not been quantified. The monitor's kernel time and read
  durations are to be measured instead of an end-to-end figure.
- **Candidate event list.** Part 4 of #489 (track vetting of the events) is not started.
