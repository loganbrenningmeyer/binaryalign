# BinaryAlign

Helpful slides explaining the paper!: [BinaryAlign Slides](https://docs.google.com/presentation/d/1DWKJRzsG9Wa9Tmpg4rygu-GGT5A7HSM59KuXiEH4-fQ/edit?usp=sharing)

## Prepare the multilingual data

For the configured training run, run these commands from the repository root
in your BinaryAlign training environment. The supervised download uses nine
pinned inputs plus the January data already tracked in Git.

```sh
python datasets/download.py --only supervised
python datasets/prepare.py --only supervised
python -m binaryalign.train --config configs/train.yml
```

To also build the Tatoeba and DGT parallel-text collections, install the optional
data dependencies and run the full pipeline.

```sh
python -m pip install '.[data]'
python datasets/download.py
python datasets/prepare.py
```

Use Python 3.10 or newer. Downloading verifies SHA-256 for the 114 inputs in
`datasets/source_urls.json`. The raw downloads, intermediate TMX conversions and
prepared data live under `datasets/raw/` and `datasets/prepared/` locally.
The Tatoeba URLs point to rolling weekly exports. A clean checkout after the
snapshot changes can run `python datasets/download.py --refresh-tatoeba` and
then prepare again. That command updates the recorded Tatoeba hashes.

The default preparation builds the supervised JSONL splits and all ten parallel
text pairs. For a partial rebuild, pass `--only supervised`, `--only tatoeba`
or `--only dgt`. The original January JSONL files are tracked in
`datasets/processed/` and supply the legacy corpora. The previous raw-to-January
conversion is available with `--legacy` when the historical raw inputs are present.

### Word-labeled data

Each split in `datasets/prepared/{train,valid,test}/` contains a
`manifest.json` in stored sentence order and a `bidirectional.json` that also
exposes transposed examples through the dataset loader. Both use zero-based
indices into the stored word arrays. When a fine-tuning language is selected,
its paired shards stay together in both orientations. The branch training config selects the
bidirectional train and validation manifests and uses a new run directory.
The config initializes from the Microsoft backbone. Training is a separate command.

Set `data.possible_links` in `configs/train.yml` to `positive` (the branch default)
to train on sure and possible links, or `ignore` to exclude possible-only links
from the loss and validation metrics. Sure links are positive in both modes.
The selection applies to both directions and training stages. Existing prepared
files work directly. Older configs without the setting retain the historical
`negative` treatment. For comparisons, use distinct run names and evaluate both
checkpoints under the same scoring rule.

- Padó–Lapata publishes 987 four-line English–German records, using ASCII
  transliterations in German. The importer expands the one-to-many BLINKER links
  and drops explicit NULL links. We split by a stable hash of English sentence
  text (80/10/10 buckets). The publisher describes research use.
  [Padó–Lapata](https://nlpado.de/~sebastian/data/srl_data.shtml)
- XL-WA contributes English–Italian and English–Spanish. The upstream training
  files contain automatic silver links. Development and test use human links
  and retain their published split. The publisher specifies CC BY-NC-SA 4.0.
  [XL-WA](https://github.com/SapienzaNLP/XL-WA)
- Graça et al. supplies six pairings of the same 100 Europarl passages.
  All variants of each English passage follow the same January holdout.
  `alignment` contains sure links, and `possible_alignment` includes both
  sure and possible links. The paper requests citation. The zip is an archived
  copy of the authors’ download. These shared passages were used in the
  January experiment. [Golden Collection](https://aclanthology.org/L08-1185/)
- KFTT is rebuilt from the numbered articles in its published archive.
  Articles 001–007 form training, 008 forms validation, and 009–015 form the
  official test portion. The January checkpoint has seen content from these
  articles. The remaining legacy corpora use the checked-in processed snapshot.
  We remap KFTT links around standalone ideographic whitespace, remove former
  Hindi NULL indices, exclude one Hindi row with an out-of-range index, and
  give held-out rows priority when deduplicating exact case-insensitive
  sentence pairs. See `datasets/prepared/excluded.json`. The original legacy
  corpora retain their January source conventions and evaluation limitations.
  [KFTT](https://www.phontron.com/kftt/) · [Legacy sources](datasets/links.md)

### Run the Babeling reader comparison in WSL

Run `bash scripts/compare_reader.sh` in the Linux training environment. It uses
the current and candidate 50,000-step checkpoints, installs the reader dependencies,
and writes `runs/reader-comparison-output/report.md`. To use different checkpoints,
pass their WSL paths in order, current then candidate. For example:

```bash
bash scripts/compare_reader.sh "/mnt/c/models/current.ckpt" "/mnt/c/models/candidate.ckpt"
```

### Compare checkpoints and choose a cutoff

From the repo root in the training environment, pass the paths to the deployed
and candidate checkpoints. With the prepared validation split and both training
manifests present, run:

```sh
python -m pip install matplotlib
python scripts/compare_checkpoints.py --current path/to/current.ckpt --candidate path/to/candidate.ckpt
```

The script runs each model once over validation, then scores 33 cutoffs including
0.025 and 0.5. It writes two PNG plots, per-direction scores in `scores.csv`,
and a recommendation in `runs/checkpoint-comparison/report.md`. The recommendation
maximizes average word-link F1 across labeled Babeling directions after excluding
exact text pairs found in either training set. Ties favor higher precision, then
a higher cutoff. The report also compares exact multiword and blank highlights
and gives full-validation subtoken F1 at 0.5 for comparison with W&B.
Pass `--output` for a separate results directory or `--cutoffs` for a custom grid.

### Text available for word annotation

`datasets/prepared/parallel/{tatoeba,dgt}.json` describe the Parquet files
for all ten unordered reader pairs. Each file contains `source` and `target`
strings. Tokenize and annotate these before feeding them to the supervised loader.

- Tatoeba includes one row per resolved, directly linked ID pair from the
  November 28, 2026 weekly export. Rows retain sentence IDs, contributor names
  when supplied, and per-side licensing (CC BY 2.0 FR or CC0). The manifest
  counts unresolved link IDs. Different ID pairs may share text. Preserve the
  contributor information when reusing sentences.
  [Downloads](https://tatoeba.org/en/downloads) · [Terms](https://tatoeba.org/en/terms_of_use)
- DGT uses the European Commission's 85 listed volumes from the 2007,
  2011–2021 releases. Each output row identifies its release, TMX document,
  and zero-based translation unit. Both sides must have 5–60 whitespace words,
  at least 55% letters, no URLs or replacement characters, distinct text,
  and a character-length ratio between 0.4 and 2.5. Each release is screened
  against the 2021 sample's language-ID accuracy. The importer requires at
  least 250 sampled segments and a rate within five percentage points of 2021.
  Newer releases take precedence for a repeated bilingual sentence pair
  after whitespace normalization and lowercasing. Published DGT text is EU
  legal prose. The European Commission owns the database; the linked source
  page covers the 2021 update and earlier releases, retrieved December 2, 2026.
  [DGT-TM downloads and reuse terms](https://joint-research-centre.ec.europa.eu/language-technology-resources/dgt-translation-memory_en)

See [the data inventory](datasets/inventory.md) for the prepared counts and
the historical quality comparison. The raw input checksums identify this snapshot.

With the repository package installed, run `python datasets/verify.py` to
check all word indices, reverse links, split uniqueness and shard counts.
