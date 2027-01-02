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
  `geometry` or `header` with `fch1`, `foff`, and `nchans`. A tile-grid sidecar
  (`"proposal": "tile_grid"`, see below) needs no `stamp_statistics`. The report
  checks `geometry` first. If it is absent,
  incomplete, or disagrees with the sidecar's recorded stamp frequencies, the
  report checks `header`.
  The JSON counts distinct cadences that used each source. Sidecars written before
  2026-07-12 lack `merged_hit_frequencies_mhz`. A missing or non-list value still
  allows stamps to group without hit attribution. The JSON counts these cadences
  in `cadences_without_hit_list`.
- Cadence identity comes from the manifest, then the digest of the ordered
  sidecar `h5_paths`, then the stamp file's basename. These sources appear as
  `manifest`, `sidecar`, and `stamp_file_name`. An ID based on the basename
  survives a directory move. Renaming that file changes the ID. An event with
  geometry has an ID unique within a list. It hashes the cadence identity, the
  frequency grid (`fch1`, `foff`, and stamp width), and the channel extent
  (first and exclusive last channel). An event without geometry hashes the
  cadence identity together with the stamp file's basename and snippet index. An
  event of tiles (a tile-grid sidecar, see below) adds the marker `tile_grid` to
  either key, so it never shares an ID with an event of detected stamps. For the
  same cadence, stamps of one kind from two directories with the same basename
  and index share an ID.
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
- A run made with `inference --proposal tile_grid` writes tile-grid sidecars.
  Such a sidecar lists every tile of a regular grid over the band, and has no
  detection statistic and no hit list: no detection ran. Its candidate tiles
  group like stamps. At the default step of half a stamp width, neighbouring
  candidate tiles overlap and form one event; with a step of a full stamp width
  they abut, and also form one. The anchor of such an event is the centre of its
  representative tile (`tile_center`). Its `n_ed_hits`, `n_center_stamps` and
  `ed_statistic_max` are empty, not zero, and so is the `is_center_stamp` marker of
  its stamps. Its
  cadence is not counted in `cadences_without_hit_list`. An event of tiles is at
  least one stamp wide, so its extent says where the candidate tiles are, not
  how wide the signal is. Only the exact marker makes a sidecar a tile grid's;
  whatever statistics or hit list such a sidecar might also hold are not read.
  Tiles and detected stamps of one cadence are never joined into one event, and
  an event of tiles has its own identifier even over the same channels. A tile
  must lie inside the band at its full width.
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
  Allocation, exclusion, `receiver_range`, and `receiver_notch` use the
  event's member stamps. Events without a frequency have no frequency flags
  or recurrence counts. The JSON always includes their tally in
  `events_without_frequency`, including zero.

## Receiver range and notch filter

The shared receiver table lives in [`receiver_bands.py`](../src/aetherscan/receiver_bands.py).

| Catalogue band | Receiver range (MHz) | Notch (MHz) |
| --- | ---: | ---: |
| L | 1100–1900 | 1200–1340 |
| S | 1700–2800 | 2300–2360 |
| C | 3900–8000 | None |
| X | 7800–12300 | None |

The range for each band is the union of the printed ranges, so the report flags
the fewest events where the sources disagree. In GHz, S combines 1.80–2.80 and
1.7–2.7, C combines 4.0–7.8, 3.9–8.0, and 4.0–8.0, and X combines 7.8–12.3 and
8.0–11.6.

A notch works the other way round: the wider the notch, the more events are
flagged, so the fewest flags would come from the intersection of the printed
notches. The table does not take the intersection. The L notch is 1.20–1.34 GHz,
the value of Price, Lebofsky, and Ma: three of the four sources, and exactly the
interval that the search this pipeline follows excluded. The consequence is
that an event lying entirely within 1330–1340 MHz is flagged `receiver_notch`,
although Enriquez's stated notch of 1.20–1.33 GHz would leave it in band.
Enriquez also reports no hits up to 1.35 GHz, and Price also gives 1.341 GHz.
The two sources that give an S notch agree on 2.30–2.36 GHz.

- Price et al. (2020), *AJ* 159, 86. Table 1 gives the L and S ranges.
  Section 2.3 gives the L and S notches and the C and X ranges. Section 6 gives
  the alternate C and X ranges. Section 4.1.1 gives the 1.200–1.341 GHz L notch.
  [arXiv:1906.07750](https://arxiv.org/abs/1906.07750)
- Lebofsky et al. (2019), *PASP* 131, 124505. Table 6 gives the L, S, C, and
  X ranges. The captions of Figures 11 and 12 give the L and S notches.
  [arXiv:1906.07391](https://arxiv.org/abs/1906.07391)
- Enriquez et al. (2017), *ApJ* 849, 104. The L range is 1.1–1.9 GHz, the
  stated notch is 1.20–1.33 GHz, and the reported gap in hits is 1.20–1.35 GHz.
  [arXiv:1709.03491](https://arxiv.org/abs/1709.03491)
- Ma et al. (2023), *Nat. Astron.* 7, 492. The Methods place the excluded
  frequencies below 1.1 GHz, above 1.9 GHz, and between 1.2 and 1.34 GHz.
  [arXiv:2301.12670](https://arxiv.org/abs/2301.12670)

The report strips whitespace from the catalogue's band label and converts it to
uppercase for lookup. It uses the full event extent, or the single frequency of
a singleton without geometry. Intervals include both endpoints. The event CSV
lists `receiver_band_status` immediately after `excluded_by_report_filter`.

- `outside` means the event is disjoint from the receiver range. Its
  `receiver_range` flag records `band` and `range_mhz`.
- `notch` means the entire event lies in a single notch. Its
  `receiver_notch` flag records `band` and `notch_mhz`.
- `in_range` covers the remaining events with a known band and frequency.
  Events that straddle a range or notch edge can contain usable frequencies,
  so they receive no receiver flag.
- `unknown` means the catalogue label is missing or unrecognized, or the
  event has no frequency.

The JSON counts `events_with_unknown_band` even when it is zero: the events
whose catalogue label is missing or not in the table. An event of a known band
without a frequency also has the status `unknown`, and is counted under
`events_without_frequency`. The JSON's `parameters` include `receiver_bands`
with `range_mhz` and `notches_mhz` for each band, and `receiver_bands_source`.
The build logs the four status counts at INFO level. Receiver flags count
toward `n_interference_flags` and are listed in `interference_flags`.

The search this pipeline is modelled on (Ma et al. 2023) left these L-band
regions out altogether. This pipeline still searches these frequencies (#632).
The report keeps every event and applies the published two-class order.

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
