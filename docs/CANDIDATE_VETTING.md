# Candidate vetting

[`vet_event`](../src/aetherscan/track_vetting.py) searches one cadence at native resolution
for narrowband tracks and says, for each, whether the OFF observations hold a counterpart. The
classifier sees averaged, normalized power; vetting uses the native power, so it can measure
a weak OFF counterpart that averaging hides. The module is standalone: nothing in the training
or inference pipeline calls it yet.

A track family links narrowband excesses in the ON observations of one cadence. With a
candidate, read the event's `matched_track` (it is `None` when nothing matched) and that
family's `tier`, `off_status`, `decision_tests` and `reasons`; without one, the event's tier is
the best tier among the families inside the search (the order is given below). Each
observation record gives two things: the strongest window peak found near the family's
predicted place (its `statistic`, `offset_hz` and `drift_offset_hz_s`), and the power
**along the family's fitted track** (`power`, `power_ratio`, `upper_limit`). The ratio and
the limit refer to the second: a displaced peak's power can lie outside that aperture.

| Tier | Interpretation for review |
| --- | --- |
| `on_only` | All scheduled ONs belong to the family and every ON member has a measured power. The OFF searches completed, found nothing significant, and every OFF supplied a sufficiently tight limit with acceptable surroundings. A weaker counterpart can be present. |
| `off_counterpart` | At least one valid OFF test detected power consistent with a counterpart. This includes instrumental power and a neighbouring line reaching into the search window. It does not require every ON to be confirmed. |
| `on_only_incomplete` | Evidence is marginal, observations or tests are missing, the ON family is incomplete, or a sensitivity gate failed. Read the reasons before interpreting a limit. |
| `no_track` | No eligible family was returned for the event or supplied candidate. This is a search outcome, not an OFF limit. |
| `unmeasurable` | Fewer than two ON observations survived flattening. No search was run and `tracks` is empty. |

Supply native power as a float32 or float64 array (observation, time row, channel), the stamp
geometry, channel-zero sky frequency and half-open channel search. The ON observations default
to indices 0, 2 and 4; `masked_channels` is optional. A negative channel width is accepted: the
array is reversed internally and everything is reported on an ascending sky-frequency axis,
frequencies and offsets in Hz, drifts in Hz/s. The slice has to hold the search plus the reach
of the drift range and the widest boxcar on both sides: too small a slice raises
`Provide at least N channels ...`, and a test that runs out of room says how many channels it
needs. A candidate supplies frequency,
frequency tolerance and optionally drift, drift tolerance and epoch. The default epoch is the
mean of the scheduled ON mid-times. The default drift tolerance is two drift-grid steps.
Among eligible in-search matches the search prefers a confirmed family, then the closest
frequency at the candidate epoch. Without a candidate it reports the best in-search tier in
the order shown by `on_only`, `off_counterpart`, `on_only_incomplete`, `no_track`.
A different family can therefore set the event tier. All families remain available in
`tracks`; `in_search` marks those whose reference frequency lies inside the search.

Every event record carries `method_version` (now 5). It is raised by any change to the
module that can alter a record for some input: a tier or a status, a measured quantity, the
wording of a reason, or the parameter record. Records with different versions are not
comparable field by field; the benchmark guide names the version its tables were measured
with.

## From native pixels to a family

**Flattening.** Each observation excludes masked channels and channels with invalid or
nonpositive time means. For either dtype a channel is also excluded if one of its samples
has a magnitude above the largest finite float32 number (about 3.4e38), or if its time
mean is below the smallest normal float32 number (about 1.2e-38). The reason that counts
an observation's unusable channels names three kinds among them: a sample above that
range, a time mean that is not positive (a zeroed channel, for one), and a positive time
mean below that floor; masked channels and channels with a non-finite sample are in the
total only. The bandpass uses medians in 64-channel blocks, smoothed across nine blocks
and interpolated. After dividing by the bandpass, each row's gain is a clipped mean. Rows
need finite positive gain and scatter, and no gain-corrected residual above the largest
finite float32 number in magnitude. By default three quarters of the rows must survive.
A noise map over overlapping 256-channel blocks is also computed; it enters no statistic,
but an observation without a positive local noise scale is unusable.

These limits keep data that cannot be power spectra away from the arithmetic. They are
not a proof against overflow: a cadence built to combine both ends of that range in one
observation, or extreme observation times, can still make `vet_event` raise an arithmetic
error instead of returning a record (#577). The reach that sizes the slice is checked: if
the drift range, the curvature factor and the observation times give one that is not
finite, the call is refused like a slice too small for it. Later steps are not covered
by that check.

For local evidence the module restores the bandpass to the gain-corrected samples,
aligns rows at each trial drift, and collapses each channel in time with a mean winsorized
at its quartile-based fences. Comparisons across frequency are scaled by each channel's
temporal scatter (a scaled MAD, median-filtered over 33 channels).

**Seeding and confirmation.** Each usable ON supplies its strongest boxcar on the drift grid
(spacing one channel per exposure). Seeds subtract the two-inner-ring reference `s12`.
They standardize against the median and lower-half scatter of their search scores. Ties favor
smaller absolute drift, lower frequency, then smaller width. Each seed predicts a window in
the other ONs, allowing for position, drift and curvature. Confirmation searches matched widths
within a factor of two and tests the peak against translated windows of the same shape. An ON
confirmation takes, at each trial cell, the smallest excess over the six background
estimates described in the next section. Its nominal threshold is
`alpha_on / [n_on (n_on − 1)]` for usable ONs. The winning family has the most members,
then the strongest seed. A seed alone cannot establish recurrence.

The member frequencies define a linear or curvature-bounded quadratic model. Its predicted
position and uncertainty place the OFF windows. Found tracks are masked for later passes.
A fully tested, unconfirmed seed can be peeled and the search continued if its scan maximum
stands out against noise maxima. A seed with untestable confirmations can instead yield an
incomplete family with a reason. Masks, peeled pixels, stamp edges and too few translated
controls can prevent a test.

## Evidence and decisions

Three rings on each side of the aligned aperture sample the surrounding band. Block levels
combine three sub-block means with clipping. Their distances depend on aperture width.
The nearest flanks leave clearance for matched width and within-row drift smear.

| Record name | Estimate of background at the track |
| --- | --- |
| `s12`, `s13`, `s23` | Pair the two sides of each numbered ring, then extrapolate the named two rings to the center using their second moments. Symmetry cancels a linear trend and the extrapolation removes quadratic curvature. |
| `left`, `right` | Extrapolate the three ring levels on one side to the center with a linear fit. |
| `nearest` | Average the two nearest flanks outside the clearance. |
| `clearance` | Average the channels between the aperture edges and the nearest flanks. A narrow dip can lower this estimate. |
| `floor` | Pool nearest flanks and innermost rings, take the 20th percentile, and correct its zero point on the controls. Dense positive teeth can raise it less than a mean. |

Window tests use the first six estimates. Presence takes the excess over the highest background
at each trial cell, then the maximum across cells. The absence-side window statistic takes the
largest excess over the lowest background. Both use the single estimate with the widest control
scatter to calibrate window maxima. A Gumbel upper tail estimates the chance of a control-like
window producing at least the observed statistic. The chance fraction is the observed fraction
of controls at or above the presence score. Default minimum control counts are 80 for ON
confirmations and 100 for OFF tests. The two minima are set independently, and neither may
exceed the cap on controls per test (`max_tiles`, 400 by default): parameters that ask for
more are refused when they are made.

**Fixed aperture.** All power measurements follow the fitted model at the largest member width.
At least 75% of the aperture must be usable; translations use the same pixel pattern.
Subtract each estimate's own median control residual. The point power uses `s12`.
Presence takes the smallest centered excess among six estimates; absence and limits take the
largest among all eight. `presence_estimate` and `absence_estimate` name those extrema.
`reference_spread_sigma` gives the six-reference spread in units of their widest control
scatter. Each side uses its own widest single-estimate scatter. Power errors also include
the change in captured power when the aperture is shifted by the fitted position uncertainty.

**OFF family.** Each OFF has a window and a fixed-aperture test. With two or more OFFs there
are also joint-window and fixed-sum tests. The joint controls add scores at common frequency
offsets across observations, preserving shared structure. The fixed tests approximate their
upper tails with a Student distribution using the control median, scaled MAD and finite-sample
prediction factor. These are background-tail probabilities, not probabilities of an
astrophysical source. Each test gets an equal share of the family levels
(`alpha_off=0.01`, `alpha_marginal=0.05` by default). A presence-side rejection gives
`present`. Otherwise an absence-side tail within its marginal share gives `marginal`.
Missing evidence can give `undetermined`; `absent` requires all tests to clear both comparisons.

**Limits and gates.** Divide the OFF point power by the positive mean power of the measured ON
members listed in `mean_on_observations`. A limit uses the absence-side ratio instead.
Its upper endpoint is the nonnegative part of that ratio plus 1.645 propagated errors,
including uncertainty in the ON mean. The multiplier targets a one-sided 95% upper limit
under a centered normal error model. A measurable present OFF also carries a limit.
A missing limit is null. The track reports the largest available OFF limit.

For `on_only`, each OFF limit must be below the mean ON power (ratio less than one) and
`upper_limit_thermal` must be at most **4.5**. The latter expresses the limit in aperture
thermal errors: time samples are resampled within fixed-frequency channels, their collapsed
variance pooled locally and propagated through the actual aperture mask and weights.
`control_to_thermal` compares the absence-side control scatter with this thermal error.

Every OFF must also have `surroundings_to_thermal` at most **1.5**. This is the largest of
the ring-pair channel scatters after centering each flank, pooling the nearest flanks with
the inner ring, and scaling the interquartile range to collapsed-channel thermal errors.
**A limit printed for an OFF that fails this gate is uncalibrated.** Inspect the observation
field even on a present family. On the incomplete-tier path the track reason reads
`Observation N OFF surroundings_to_thermal VALUE (gate 1.5).` with N counted from one. A
missing or non-finite quantity reads `unavailable`, here and in the two limit reasons.
Presence takes precedence and can bypass that reason.

Thus `on_only` promises a completed negative search with measurable, tight limits in the
tested surroundings: every ON member has a finite power with a positive error, each OFF's
three gate quantities are finite and pass, and a missing or non-finite one demotes the
family with a reason. An `upper_limit` of 0.3 is a nominal one-sided 95% bound on that
OFF's power along the fitted track, as a fraction of the mean ON power; it is meaningful where the
gates passed and the background resembles those measured below. Limit coverage is an ensemble
property of the error model and background. Neither a gate pass nor the tier guarantees
coverage for an individual observation.

## Measured performance and limits

Every number in this section comes from one matrix of synthetic cadences, described under
[What the matrix does not show](#what-the-matrix-does-not-show). It was run with a reduced
search (widths 1, 2 and 4 channels, drifts within 0.04 Hz/s, at most three passes, a
candidate supplied each time), **not with the `VettingParams` defaults** (widths 1 to 64,
4 Hz/s, ten passes). No rate here was measured with the defaults
([#574](https://github.com/zachtheyek/Aetherscan/issues/574)).

**Clean background.** Of 500 truly ON-only cadences, 455 retained the tier (91.0%), 45
were incomplete and none claimed a counterpart. At injected ratios 0.05, 0.1 and 0.2,
87, 445 and 500 of 500 were recognized; 126, 3 and 0 retained ON-only. Limits below truth
numbered 0, 31 and 21 of 1,500. Recognition and limit coverage answer different questions.
[Clean cells](../benchmarks/README.md#clean-cells)

**Costly errors.** An ON-only event with at least one limit below the true counterpart
occurred 581 times in 93,500 injected-counterpart cadences (0.6%). Notches accounted for
517, including 485 at half-width one. Outside notches the count was 64 of 86,000.
The worst such cell was `comb_2_e3_d3_off_r0.1`, at 5/500.
[Costly errors and clutter](../benchmarks/README.md#costly-errors-and-clutter)

**Narrow notches.** A notch covering only the track channel and its immediate neighbours
can escape even the clearance reference. At 5%, 10% and 20% depth, 75, 274 and 370 of 500
counterpart events retained ON-only, including 49, 197 and 239 with an under-covering limit.
The corresponding counts of low limits were 155, 363 and 484 of 1,500. At half-widths two
and three, the nonzero costly counts were respectively 10 and 6, and 8 and 2, each out of 500.
**The clutter gate does not detect these notches:** at half-width one, 1,496 of 1,500
cadences pass it, and nothing in the record marks such a limit as unsafe.
[Individual structure cells](../benchmarks/README.md#notches-plateaus-neighbours-and-dense-combs)

**Recognition under structure.** At ratio 0.1 (OFF S/N 3) a counterpart was recognized in
445 of 500 clean-background events, but in only 27.7% of events beside bumps, 33.1% beside
single steps, 22.0% in ripple, 2.5% in repeated steps, 4.5% to 9.7% in the notch classes
and 44.3% to 48.8% among S/N 4 and 8 combs. Most of the rest were `on_only_incomplete`.
In a structured background an incomplete tier is not weak evidence that no counterpart is
present.
[With an injected counterpart](../benchmarks/README.md#with-an-injected-counterpart)

**Clutter and coverage.** Outside notches, class-pooled miss rates in all-three-clear
cadences ranged from 0.0% (rounded) to 3.3%. Across all counterpart combs, 1,756/65,142
clear-cadence limits missed (2.70%), versus 2,282/49,054 (4.65%) in the complement.
With OFF-only teeth on every second channel starting three channels from the track, limits
below truth numbered 165, 178 and 171 of 1,500 at tooth S/N 4, 8 and 25
(`comb_4_e2_d3_off_r0.1`, `comb_8_e2_d3_off_r0.1`, `comb_25_e2_d3_off_r0.1`). None of those
cadences cleared the gate or retained ON-only. Even a pass has limits: with S/N 2 teeth at that same spacing and
start, clear-cadence misses were 15/213 for OFF-only teeth (7.04%, interval 3.99–11.35%)
and 16/237 for teeth in all observations (6.75%, 3.91–10.73%). Each cell had 4/500 costly
events (0.80%, 0.22–2.04%). Other gate-clear cells also sit at or above the nominal 5%:
with OFF-only teeth on every fifth channel, 5.3%, 5.6% and 5.0% of clear limits fell below
truth at S/N 4, 8 and 25 (42/795, 38/675, 37/747). The intervals are exact binomial 95%
intervals. Those for limits, including 15/213 and 16/237 (71 and 79 cadences), are nominal:
the three OFFs of a cadence share a fit and an ON denominator. Those for costly events count
independent cadences.
[Comb intervals](../benchmarks/README.md#comb-intervals) ·
[Cell counts](../benchmarks/README.md#notches-plateaus-neighbours-and-dense-combs) ·
[Clear-cadence class rates](../benchmarks/README.md#costly-errors-and-clutter)

**Sensitivity cost.** With empty OFF injections, retention was 72.9% beside bumps, 36.4%
beside single steps, 29.3% in ripple, 25.7% in repeated steps and 14.7% beside dips.
For teeth in all observations versus OFFs alone, retention was 59.4/59.7%, 22.2/21.8%,
and 4.7/4.2% at tooth S/N 2, 4 and 8, respectively. At S/N 25 the counts were one
of 5,000 and zero of 5,000, both 0.0% to one decimal place. Plateau classes retained
at most 53 of 1,500 (3.5% rounded).
Notch retention was 83.7%, 60.5%, 59.7%, 94.7% and 27.7% at half-widths 1, 2, 3, 8 and 20.
Other outcomes include an incomplete measurement, a detected excess and loss of the ON track:
with S/N 25 teeth in all observations, 38.0% of events returned `no_track` (1,899 of 5,000),
most of them with teeth on every second or third channel. `no_track` there does not mean
that the ONs are empty.
[Without an injected counterpart](../benchmarks/README.md#without-an-injected-counterpart)

**Power in an OFF.** A plateau centered at the candidate frequency can itself supply
counterpart evidence. At half-width three and heights +5%, +10% and +20%, 128, 499 and 500
of 500 were called present. S/N 25 combs in OFFs alone gave 79.9% pooled presence.
A single S/N 25 neighbour of FWHM 3 Hz, present in all six observations at offsets 4, 8 and
14 channels, gave 500, 477 and
0 claims per 500, with 454 ON-only at offset 14. The S/N 100, 1 Hz neighbour at offset four
gave 500 incomplete and no measurable limits; at offset twelve, 455 retained ON-only.
Origin cannot be inferred from a significant excess.
[Individual structure cells](../benchmarks/README.md#notches-plateaus-neighbours-and-dense-combs) ·
[Class rates](../benchmarks/README.md#without-an-injected-counterpart)

## What the matrix does not show

These measurements use one synthetic geometry: six 16-row observations, 18.25 s rows,
40 s inter-observation gaps and 2.79 Hz channels (positive channel width only, so the internal
reversal of a descending axis was not exercised). Each ON contains the same stationary,
channel-centered 1 Hz line at S/N 30. The stamps (8,192 channels), the search range (129
channels), the cadence order, the target position (1.5 GHz at the central channel) and its
zero drift are fixed. A candidate was supplied every time, with a frequency tolerance of
8.37 Hz and a drift tolerance of two grid steps, so the candidate-free event tier was not
measured. Random draws use gamma pixel noise of shape 51 and observation and row gains; the
sloping baseline is fixed. OFF counterpart strengths are equal across all three OFFs.

**The search was reduced:** widths 1, 2 and 4 channels, a maximum drift of 0.04 Hz/s and at
most three passes. These are not the `VettingParams` defaults (widths 1 to 64 channels,
4 Hz/s, ten passes). The drift grid then has about four steps on either side of zero, against
several hundred at the defaults, which changes the number of trials, the controls and the
number of passes. The gates and the family levels were at their defaults.

The matrix varies background structure, clutter location and strength, neighbour separation
and the stated OFF ratios. Each cadence has one kind of structure, never a combination. Gain
structures (bumps, dips, steps, ripples, plateaus, notches) are identical in all six
observations and fixed in time; only combs differ between ONs and OFFs. Single neighbours lie
on one side of the track and are present in the ONs too. The matrix supplies no calibration for
the default search, other ON strengths, wider, sub-channel, drifting or intermittent targets,
displaced counterparts, unequal OFF strengths, clutter that changes between observations,
missing rows, masks, other pixel noise laws or other observing geometries. Other benchmark
groups do not contribute to these tables. This run contains no observational data.

One requirement of `on_only` was never tested by the matrix: every ON member needs a
measured power, and none of the run's ON-only tracks lacked one. How often a single ON
aperture cannot be measured in observed cadences (a track at the stamp edge, less than 75%
of the aperture usable, too few controls) is therefore unknown; a family that would
otherwise be `on_only` then becomes `on_only_incomplete` with a reason that names the
observation, and one with an OFF counterpart keeps its tier.
