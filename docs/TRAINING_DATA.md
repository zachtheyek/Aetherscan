# Compiling training backgrounds

Use [`utils/compile_backgrounds.py`](../utils/compile_backgrounds.py) to cut native-resolution
stamps from real cadences for training and evaluation. The compiler runs on the CPU and reads
the catalog and HDF5 inputs in place. It uses the
[inference catalog format](INFERENCE_PIPELINE.md) and preserves the catalog's ABACAD row
order. The library lives in [`backgrounds.py`](../src/aetherscan/backgrounds.py).

## Cluster smoke run

From the checkout root, with `complete_cadences_catalog.csv` in the checkout and its
HDF5 paths accessible under `/datag`:

```bash
AETHERSCAN_EXTRA_BINDS=/datag ./utils/run_container.sh sh -c '
  python utils/compile_backgrounds.py --catalog complete_cadences_catalog.csv \
    --out-dir "$AETHERSCAN_OUTPUT_PATH/backgrounds_466_smoke" \
    --cadences-per-band 2 --channels-per-cadence 2 \
    --random-per-channel 5 --hits-per-channel 5 --seed 466 \
    --workers 2 --read-timeout-s 60
'
```

Run with the active Aetherscan environment when launching Python directly. The module
and `--help` import without TensorFlow. Compilation imports the shared inference
preprocessing module, which imports TensorFlow through its runtime monitor. The
compiler uses neither models nor accelerators.

The compiler visits a seeded order of six-observation groups in each band, replacing
skipped groups with the next available group until the quota is met or the band is
exhausted. It samples distinct coarse channels, up to the number available. Use
`--exclude-targets` for names to exclude and `--exclude-targets-file` for a file with
one name per line. Both lists are combined and matched case-insensitively.

Each read takes the first `data.time_bins` rows of polarization 0 across a full coarse
channel. Each worker holds one coarse channel from six observations at a time. A timed-out
header or channel read skips the entire cadence. The compiler uses the shared geometry
resolver and production detection window, step, DC interpolation and bandpass method.
PFB response generation is serialized and shared across workers. Its first use for a
geometry incurs the same full-band FFT workspace as inference.

Random starts are uniform without replacement, including the edges and DC region.
Hit stamps use strict ON-observation k² exceedances (default threshold 512). The compiler
samples across logarithmic k² strata, clamps edge starts inside the coarse channel, and
keeps hit starts at least one stamp width apart. The statistic uses a processed copy.
The saved stamps contain the original power in file frequency order.

## Outputs and checks

- `backgrounds_<source_id>.npy` and its paired `.csv` form one shard per cadence. The
  array is float32 and has shape `(n, 6, 16, 4096)` at production defaults. CSV row
  `i` describes array row `i`.
- `source_id` hashes the ordered HDF5 path list. `plate_id` hashes that source ID and
  the zero-based starting fine channel in the file. The CSV holds the catalog
  fields, ordered paths, header timing and row counts, signed frequency spacing, and
  centre-bin frequency on the first observation's grid. Path, MJD, row-count and
  noise-standard-deviation lists are JSON in the CSV.
- `max_k2_on` and `max_k2_all` are maxima over finite detection windows fully
  contained in the stamp. A missing maximum is blank. Noise standard deviations
  use the saved power and the shared 3-sigma clipping definition. `covers_dc`
  includes either interpolated DC bin, and `near_edge` tests whether the nearest
  stamp boundary is within 5% of the coarse-channel width.
- `manifest.json` records the compiler version and git commit, run arguments, effective
  settings, catalog SHA-256, band/category counts, skipped cadences with reasons, and
  both file hashes for every shard. It registers a shard after both files land.
  Rerun the same command from the same directory to resume. Keep the catalog and
  source files fixed across attempts. The loader reads only registered shards.

For the smoke run, check `complete` in the manifest and expect up to two shards per
band, with ten random stamps per cadence that has two available coarse channels.
Hit counts can range from zero to ten per such cadence. Check skip reasons if a band
falls short, verify both hashes for each shard, and compare an array row with the
raw HDF5 slice named in the corresponding CSV row. Check that ON k² exceeds 512
for every hit row. Rerun the exact command and check that registered shard files
retain their hashes and modification times.

## Splitting by source

```python
from aetherscan.backgrounds import assign_partitions, load_background_shards

shards, metadata = load_background_shards("backgrounds_466_smoke")
partitions = assign_partitions(metadata["source_id"], seed=466)
metadata["partition"] = metadata["source_id"].map(partitions)
```

`shards` is a list of read-only memmaps in manifest order. The metadata table
concatenates the CSVs in that same order. The default source fractions are 70%
train, 10% validation, 5% selection, 5% calibration and 10% test. The fractions
are probabilities, so realized counts vary. A source keeps its assignment when
other sources are added and the fractions and seed stay fixed.
