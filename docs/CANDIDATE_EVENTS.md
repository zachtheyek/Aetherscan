# Candidate events

Run the standalone report after inference to review one row per event. It reads live
candidate rows and cadence identities from SQLite in read-only mode. A tag with no
candidates exits successfully with a message.

```sh
python utils/candidate_event_report.py --save-tag inf_20261231_120000
```

Use the plain database tag with `--save-tag`. With no overrides, the command reads
`{output_path}/db/aetherscan.db` and writes to
`{output_path}/plots/inference/{display_tag}/`, the same directory as the candidate
triage CSV. `AETHERSCAN_OUTPUT_PATH` sets the default output root.

Survey OOD uses the run's `inference_reference_cloud_{display_tag}.npz` at the
output root or the path supplied with `--reference-cloud`. Training OOD uses the
training config and model directory recorded in the run's
`config_{display_tag}.json` when those artifacts are available. Missing OOD scores
appear as empty cells in CSV. The command warns if the reference cloud or snapshot
is missing.

## Away from the cluster

Copy the database after inference has stopped and its WAL has been checkpointed.
Copy the stamp JSON sidecars, the run's configuration snapshot, and its reference
cloud. For figures, also copy the stamp `.npy` files or the `.candidates.npz` files
kept when stamps were pruned. Use `--stamp-dir` to look up stamp files and sidecars
by basename and `--display-tag` to match the original host's artifact names. The
report keeps the database's original paths and rejects duplicate basenames when
remapping. Use `--reference-cloud` if the copied cloud is outside the output root.

```sh
python utils/candidate_event_report.py --save-tag inf_20261231_120000 \
    --display-tag inf_cluster_20261231_120000 --db-path /copy/aetherscan.db \
    --stamp-dir /copy/stamps --reference-cloud /copy/reference.npz --out-dir /copy/review
```

SQLite first opens the file read-only. If the WAL database requires side files
and SQLite rejects the read-only open, the command retries in immutable mode and
warns that it is reading the database as it exists on disk. A database read this
way must not be written at the same time because a reader without write permission
to the directory cannot take part in the write-ahead log.

## Grouping and ranking

- Within each cadence and grid (`fch1`, `foff`, and stamp width), overlapping or
  abutting native half-open channel ranges connect. Each maximal chain is an event.
  Duplicate stamp starts on the same grid share an event and every source stamp
  stays in the membership list. The chain has no span cap.
- Supported sidecars have `stamp_starts`, `stamp_width`, `stamp_frequencies_mhz`,
  `stamp_statistics`, `overlap_search`, `overlap_fraction`, and either
  `geometry` or `header` with `fch1`, `foff`, and `nchans`. The report
  checks `geometry` first. If it is absent,
  incomplete, or disagrees with the sidecar's recorded stamp frequencies, the
  report checks `header`.
  The JSON counts distinct cadences that used each source. Sidecars written before
  2026-07-12 lack `merged_hit_frequencies_mhz`. A missing or non-list value still
  allows stamps to group without hit attribution. The JSON counts these cadences
  in `cadences_without_hit_list`.
- Cadence identity comes from the manifest, then the digest of the ordered sidecar
  `h5_paths`, then the stamp file's basename. These sources appear as
  `manifest`, `sidecar`, and `stamp_file_name`. An ID based on the basename survives
  a directory move. Renaming that file changes the ID. An event with geometry has
  an ID unique within a list. It hashes the cadence identity, the frequency grid
  (`fch1`, `foff`, and stamp width), and the channel extent (first and exclusive last
  channel). An event without geometry hashes the cadence identity together with the
  stamp file's basename and snippet index. For the same cadence, stamps from two
  directories with the same basename and index share an ID.
- The representative uses confidence descending, survey OOD distance descending,
  and MC spread ascending with missing spread last. Ties prefer the centre copy
  of its own hit, followed by start channel and snippet index. A report rank starts
  at zero. The original triage order (`rank_triage`) uses
  the representative's confidence, survey OOD distance, and MC spread, followed
  by the event's lower frequency, cadence identity, first channel, and
  representative snippet index. The event ID resolves any remaining ties. Zero
  spread sorts before positive spreads, and missing spread sorts last.
  The published order (`rank`) has two classes. Events without interference
  flags come first, and the original triage order applies within each class.
  A flag is evidence of interference. Using two classes gives correlated
  flags, such as allocation and exclusion, the same weight as a single flag.
- The anchor uses members with the largest energy detection statistic. Prefer the
  centre copy (`center_stamp`), then the hit that produced a flank (`flank_hit`),
  then the stamp centre (`stamp_center`). Centre and flank copies follow the
  recorded extraction settings and row order within a duplicate start. Ties
  between flanks of different hits use the lowest channel and the source
  `flank_hit_ambiguous`. Merged hit channels are recovered by rounding
  `(frequency_mhz - fch1) / foff`, skipping non-finite frequencies. The
  `n_ed_hits` field counts distinct attributed hit channels and adds distinct
  statistics from stamps without attribution only when no attributed stamp has
  that statistic.
- Missing or invalid sidecar data, a geometry mismatch, or a mismatch with the
  database frequency leaves the stamp in a singleton event. The database supplies
  its frequency. For an event without geometry, `freq_lo_mhz` is the database
  frequency and `freq_hi_mhz` is empty. Its ID uses cadence identity, stamp
  basename, and snippet index, and its channel bounds are empty. The JSON and
  the command's INFO log count each reason separately.

## Interference and evidence

- **Recurrence** uses the whole frequency extent, or a single frequency for a
  singleton without channel geometry. The default window is 0.2 MHz
  (`--recurrence-window-mhz W`). Pad both ends by half the window. The largest
  number of distinct targets covering any one point inside that padded extent
  is `recurrence_n_targets`. Endpoints are inclusive. Pad endpoints with
  floating-point arithmetic, so two events exactly one window apart can link
  or stay separate. At 0.2 MHz, 1575.0 and 1575.2 stay separate, while 8421.7
  and 8421.9 link. Each result is deterministic across platforms.
  `recurrence_n_targets_exact` uses the original extents, and
  `recurrence_n_cadences` counts distinct cadence identities using padded extents.
  Target names are stripped and case-folded. A missing name, the empty string,
  `unknown`, and `?` all mean unknown. An event with an unknown target
  contributes no target to anyone's count. It still receives its own counts
  from nearby events and contributes its cadence to `recurrence_n_cadences`.
  At least three targets trigger the flag by default (`--min-targets N`).
- Padded extents that connect form a recurrence group. The JSON lists groups
  spanning at least two named targets, with their padded limits, all distinct
  named targets, and all member event IDs. Events refer to their group by
  `recurrence_group`, which is empty unless the group is listed in
  `recurrence_groups`. The counts are exact. The evidence list
  (`recurrence_event_ids`) samples up to five nearby events on other named
  targets. Each direction checks at most 32 steps and collects at most five
  candidates. When more than 32 other events lie between an event and an
  overlapping event on another target in frequency order, the sample can omit
  that overlap or be empty. The evidence walk compares the unpadded gap to
  the window. Near the boundary, rounding can make the sample omit an event
  whose padded extent overlaps. The target sample (`recurrence_targets` on the
  event and `targets` on the recurrence flag) lists the sorted distinct names
  from those evidence events and the event itself, up to six names. The sample
  describes the evidence, while the count measures the peak overlap, so it can
  list more or fewer names than the count.
- **Allocation** matches any known band that overlaps the event's frequency
  extent, including at its edges. **Exclusion** checks the event's extent
  against the report's filter ranges. The stamp CSV marks each stamp by its
  own frequency, following the candidate triage CSV's rule. Repeat
  `--exclude-frequency-range LO HI` to override the saved ranges. Both
  endpoints must be finite and positive, with `LO < HI`. The pipeline's
  `--report-exclude-frequency-range` option and `utils/candidate_rfi_report.py`
  use the same rule. The JSON's `exclusion_ranges_source` is `cli` for an explicit
  override, `run_config` for the run's configuration supplied directly or read
  from its snapshot, and `none` when neither source is available. A malformed
  range in the run's configuration is reported in the log and the report then
  filters nothing: the JSON shows the source `run_config` with no ranges, as for
  a configuration without any. The JSON parameters also record the ranges,
  allocation table, recurrence window, and target threshold.
- The JSON's `flags` list carries the values behind each flag and links to the
  evidence events and detections. Recurrence links use representative stamps.
  Allocation and exclusion use the event's member stamps. Events without a
  frequency have no frequency flags or recurrence counts. The JSON always
  includes their tally in `events_without_frequency`, including zero.

## Files

- `candidate_events_{display_tag}.csv` holds one row per event in rank order.
- `candidate_events_{display_tag}.json` holds the versioned event records with full
  stamp membership, counts, and the input and ordering parameters.
- `candidate_event_stamps_{display_tag}.csv` holds one row per source stamp with its
  event ID, rank, representative marker, scores, and energy detection statistic.
  An empty `is_center_stamp` marker means the stamp has no hit attribution.

If publication stops between file replacements, the directory can contain files
from different runs of the command, and rerunning the command repairs them.

Event schema version 1 reserves the vetting fields. Frequencies are
in MHz, spans are in kHz, and `last_channel` is exclusive.

## Figures

Use `--figures N` to render the first N events by published rank. The default
is zero. Repeat `--event-id ID` to render specific events at any rank.

Each figure shows up to five stamp columns, with six observation waterfalls
per column. It includes the marked representative and up to four other stamps
chosen by the same preference order, then displays them in start-channel order.
The columns show center frequency and confidence, and the bottom axes show
border frequencies when the sidecar supplies them. The text panel shows the
event's ranks, target, anchor and extent, stamp and hit counts, confidence, OOD
and MC scores, and values behind each interference flag.

If another displayed stamp's pixels are unavailable, its column is left empty
and marked `pixels unavailable` below its frequency and confidence. The
representative's pixels are required to render the figure.

The waterfalls use the run's display normalization. A readable run configuration
without `data.normalization` uses the legacy transform. Pruned stamps render from
the `.candidates.npz` sidecars. The standalone command warns and uses the current
configuration's normalization when the snapshot is missing or unreadable, or
when `data.normalization` is present and is not a non-empty string.

Figures go in `events/candidate_event_{event_id}_{display_tag}.png` under the
report directory. The CSV and JSON record a relative `figure` path for each
successful render. The report skips selected events whose identifier is shared
and emits one warning with their identifier count and up to five shared
identifiers in sorted order. The JSON is the authority on which figures belong
to the current list. PNGs from earlier lists remain on disk.

## At the end of a run

The inference visualization suite runs the `candidate_events` stage directly
after `candidate_triage`. The stage flushes the database and passes the run's
configuration directly to the report writer because inference saves the
configuration snapshot after the suite. It requests
`inference.max_candidate_plots` figures and saves the reports and PNGs locally.

To reproduce the run's three report files byte for byte, run the standalone
command on the same machine with the same output path and `--figures N` equal to
the run's `inference.max_candidate_plots`. The display tag includes the machine
name. Use the same database rows, stamp sidecars, reference cloud, and training
artifacts. A later inference attempt that adds database rows writes the event
list again.
