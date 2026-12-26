# Open learning-curve data for trend-pred

Downloaded and converted on 2026-12-24. Everything lives under
`data/curve_datasets/`; the raw downloads are kept next to the converted
output so the conversion can be re-run or audited.

## Layout

```
data/curve_datasets/
  hudson/                 native tfevents, no conversion needed
  pd1/
    raw/pd1.tar.gz        original tarball (240 MB)
    pd1/                  extracted JSONL results + LICENSE
    tfevents/             converted series (see below)
  lcbench/
    raw/data_2k_lw.zip    original zip (339 MB)
    data_2k_lw.json       extracted (974 MB)
    tfevents/             converted series
  taskset/
    raw/cfbo_data.zip     mirror bundle used for the download (46 MB)
    raw/cfbo/data/taskset_chosen.json
    tfevents/             converted series
  nasbench201/
    raw/NAS-Bench-201-v1_0-e61699.pth   converted (restricted unpickler)
    raw/lapt/*.json                     downloaded, finals only
```

`train.py --logs-dir data` picks up every `events.out.tfevents*`
file under `data/` recursively. To train on a single source,
point `--logs-dir` at that source's directory (e.g.
`data/curve_datasets/pd1/tfevents`); the loader groups series by the
directory that contains the events file.

Balance note: the open sources add far more short series than
the in-house logs (see the stats table) and dominate the series
pool under `--logs-dir data` even after the loader's sqrt(length)
sampling weight. Treat source selection as a training decision,
not a default.

## Reproduction

```sh
.venv/bin/python download_curve_datasets.py            # all sources
.venv/bin/python download_curve_datasets.py pd1 hudson  # subset
.venv/bin/python convert_curve_datasets.py pd1 lcbench taskset
.venv/bin/python convert_curve_datasets.py --stats data/curve_datasets/pd1/tfevents
```

`download_curve_datasets.py` skips files that are already complete and
resumes partial big files with `curl -C -`. PD1 conversion packs
shards by uncompressed byte size (row cost varies by >50x; fixed
row-count shards left most workers idle at the tail).

## Sources

### Hudson Esplanade (native tfevents)

- What: training traces of 47 Gaussian-splatting runs, 146 scalar
  tags (loss, GPU telemetry, pruning counters, ...).
- Source: Hugging Face dataset
  `ASASLab/hudson-esplanade-tensorboard`
  https://huggingface.co/datasets/ASASLab/hudson-esplanade-tensorboard
- Licence: CC BY 4.0.
- Download: file list from the Hub API
  (`/api/datasets/.../tree/main?recursive=true`), files fetched
  from the `resolve/main` URLs. 143 files, 67.5 MB total.
- Conversion: none. The events files are used as downloaded.

### PD1

- What: hyperparameter tuning trials for deep-learning tasks
  (ImageNet ResNet, CIFAR-100 WideResNet, LM1B / WMT
  transformers, UniRef50, MNIST / Fashion-MNIST / SVHN CNNs, ...).
  Each trial logs metrics per evaluation step; curve lengths vary
  (roughly 22 to 1,414 points). From Wang et al., "Pre-trained
  Gaussian Processes for Bayesian Optimization" (HyperBO).
- Source: `http://storage.googleapis.com/gresearch/pint/pd1.tar.gz`
  (240,084,713 bytes), linked from
  https://github.com/google-research/hyperbo
- Licence: CC BY 4.0 (per the tarball's README.txt / LICENSE).
- Conversion (`convert_curve_datasets.py pd1`): reads the four
  `pd1_*_results.jsonl.gz` files. One series per (trial, metric)
  for the metrics `train/ce_loss`, `valid/ce_loss`,
  `train/error_rate`, `valid/error_rate`, using the row's
  `global_step` array as steps. Non-finite points (diverged
  trials) are dropped; series shorter than 20 points are skipped.
  Output is grouped by (dataset, model) into chunked
  SummaryWriter directories of at most 4,000 series each.

### LCBench (light version)

- What: learning curves of 2,000 MLP hyperparameter
  configurations on each of 35 OpenML tabular datasets, 50 epochs
  each, one seed (the `lw` file). Zimmer, Lindauer, Hutter,
  "LCBench" (TPAMI 2021).
- Source: figshare project 74151, article 11662422
  (`data_2k_lw.zip`, 339,058,687 bytes); the download URL is
  resolved through the figshare API in `download_curve_datasets.py`.
- Licence: CC BY 4.0.
- Conversion (`convert_curve_datasets.py lcbench`): parses
  `data_2k_lw.json` with Python's `json` module (the file
  contains bare `Infinity` literals from diverged
  configurations, which strict streaming parsers reject;
  non-finite points are dropped during cleaning). One series
  per (configuration, metric) for `Train/val_accuracy` and
  `Train/loss` only (the file carries 11 more metrics per
  epoch; add them in `LC_METRICS` if wanted). One output
  directory per dataset, 4,000 series per configuration chunk,
  50 points per series.

### TaskSet (chosen subset, via CFBO mirror)

- What: optimizer hyperparameter curves from Metz et al.,
  "Using a Thousand Optimization Tasks to Learn
  Hyperparameter Search Strategies" (TaskSet). The official
  data bucket `gs://task_set_data/task_set_data/` does not allow
  anonymous listing, so the full set was not mirrored. Instead
  this uses `taskset_chosen.json`, the subset assembled for
  learning-curve extrapolation research (30 task families x
  1,000 configurations, one logged metric per configuration,
  51 points per curve).
- Source: `data.zip` from the CFBO repository's Google Drive
  link (file id `1SWhf1v6QGFDvYvPxXv7yVZiTfOCD0oAs`, linked
  from https://github.com/db-Lee/CFBO), 48,660,556 bytes; the
  zip also contains `data_2k.json` (LCBench full) and
  `od_datasets.json`, which are kept unextracted in the zip.
- Licence: TaskSet data is released by Google Research for
  research use; the CFBO bundle is a research mirror. No explicit
  licence file was present in the mirror.
- Conversion (`convert_curve_datasets.py taskset`): one series per
  (family, configuration, logged metric), grouped by family.

### NAS-Bench-201 — converted via restricted unpickling

- What: per-epoch curves for 15,625 architectures on CIFAR-10
  (incl. cifar10-valid), CIFAR-100 and ImageNet16-120.
- Downloaded: the official v1.0 benchmark file
  `NAS-Bench-201-v1_0-e61699.pth` (2,284,164,798 bytes) via the
  Google Drive mirror (file id `1SKW0Cu0u8-gb18zDpaAGi0f74UdXeGKs`;
  originally the figshare private link published in the naszilla
  README, https://github.com/naszilla/naszilla; the sha256 pinned in
  `convert_curve_datasets.py` is the same for both), plus the LAPT
  repository's `nasbench201_*.json` files (final metrics only,
  no curves; unused).
- Safety path (plain `torch.load` was rejected because
  unpickling can execute code): the file is a legacy torch.save
  artifact — three small header pickle streams, then one
  2.28 GB main pickle stream, no tensor storages. A streaming
  opcode scan (`scan_pth.py`, pickletools.genops, nothing
  executed) showed the main stream's 285M opcodes reference
  exactly three globals — `numpy.core.multiarray.scalar`,
  `numpy.dtype`, `_codecs.encode` — with all 293,779 REDUCEs
  against those three and no other
  GLOBAL/STACK_GLOBAL/NEWOBJ/EXT opcodes. (fickling was tried
  first but exhausted RAM building its AST, killed at ~28 GB.)
  Conversion therefore loads the file with an Unpickler whose
  `find_class` allowlists exactly those three globals and
  refuses everything else (`convert_curve_datasets.py nasbench201`).
  The conversion first checks the file's sha256 against the audited
  one (`NB201_SHA256`, `b6ff2736…efa42886`) and refuses any other
  file; a different `.pth` needs a new scan and allowlist first.
- Conversion: only the `full` (200-epoch) regime and seed 888
  (the only seed with complete coverage), metrics ending in
  `_acc1es` or `_losses` (train/valid/test; `_times` and
  `_acc5es` excluded). Epoch keys are ints in most entries,
  strings like `ori-test@199` in some; the numeric part is
  used. 250,000 series / 50,156,984 points written. To widen:
  edit `NB201_SEEDS` / `NB201_METRIC_SUFFIXES` and rerun.

## Converted series statistics

Measured with the project's own loader
(`convert_curve_datasets.py --stats <dir>`), 2026-12-24:

| source | files | series | points | len p50 | len p95 | len max | >=600 | >=1280 | >=6000 |
|---|---|---|---|---|---|---|---|---|---|
| in-house (data/, before) | 411 | 21,820 | 29.8M | — | — | 145,681 | 5,803+ | 3,645+ | 415+ |
| hudson | 47 | 4,733 | 794,585 | 20 | 380 | 30,780 | 179 | 112 | 16 |
| pd1 | 74 | 99,866 | 19,810,348 | 44 | 1,414 | 1,414 | 7,364 | 7,364 | 0 |
| lcbench | 35 | 139,787 | 7,268,920 | 52 | 52 | 52 | 0 | 0 | 0 |
| taskset | 30 | 30,000 | 1,530,000 | 51 | 51 | 51 | 0 | 0 | 0 |
| nasbench201 | 72 | 249,318 | 49,863,336 | 200 | 200 | 200 | 0 | 0 | 0 |

Open sources combined: 523,704 series / 79.3M points, ~2.7x the
in-house points — but the bulk is short curves (lcbench +
taskset: 169,787 series of <=52 points; nasbench201: 249,318 of
exactly 200). Long-series supply barely grows: pd1 adds 7,364
series of exactly 1,414 points and hudson 112 series >=1,280
(16 >=6,000); nothing else exceeds 600 points. Loader counts
run slightly below converter counts (e.g. pd1 99,942 written)
because the loader drops series that become empty or
duplicated.

(+: train split only, from the sampling analysis; the in-house
row counts train+val series.)
