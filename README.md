# BinaryAlign

Helpful slides explaining the paper!: [BinaryAlign Slides](https://docs.google.com/presentation/d/1DWKJRzsG9Wa9Tmpg4rygu-GGT5A7HSM59KuXiEH4-fQ/edit?usp=sharing)



## Train the one-pass word-pair student

The student runs mDeBERTa once per unmarked sentence pair. It averages the
contextual subwords within each word and scores all source–target combinations
with a 128-dimensional projection for each role and a shared scalar bias.
Both projections are shared across languages. The existing marked-word model
and its training config remain available.

In the BinaryAlign training environment, run:

```sh
python -m binaryalign.train --config configs/student.yml
```

Set `run.teacher_checkpoint` to your marked-word checkpoint. The default uses
the multilingual 50,000-step checkpoint. The student starts from a copy of
its backbone. Training updates that copy and the new head with an equal mix
of binary cross-entropy on the annotated links and on the frozen teacher’s
word probabilities. Teacher probabilities use the strongest target subword
for each word. Missing teacher scores after truncation are masked.

The config uses the checked-in train and validation manifests, adding the
reverse of each sentence pair to both splits. For a bidirectional manifest,
set `data.add_reverse: false`. The `possible_links` option applies to
possible-only annotations when the corpus provides them. Sure links always
take precedence.

The first epoch computes teacher targets in batches of marked words and
caches them in SQLite under the student’s training directory. Later epochs
reuse the cached matrices. Adjust `train.teacher_batch_size` for teacher
memory and `train.batch_size` for student memory. Automatic device selection
uses CUDA when available and CPU otherwise.

After each epoch, training reports validation word-link F1, chooses a cutoff
on scorable word pairs, and saves the model, cutoff and optimizer in
`runs/word_pair_student/training/checkpoints/student-epoch-N.ckpt`.
To resume, set `run.resume` to the latest checkpoint path and `train.epochs`
to the desired total.

## Run student inference

```sh
python -m binaryalign.test --config configs/test_student.yml
```

The example loads epoch 1 and writes English–French word links under
`runs/word_pair_student/testing/student_en_fr/`. Set `run.checkpoint` to
the epoch you want to evaluate. Omitting `inference.threshold` uses its
validation cutoff. The inference command uses the trained student alone.
The same student works with `BinaryAlign.align_text_pair` for page input.

## Sweep student distillation weights in WSL

From the checkout in the Linux training environment, install the reporting
dependencies, sign in to W&B, and launch the sequential sweep:

```bash
python -m pip install -e '.[sweep]'
wandb login
bash scripts/student_sweep.sh
```

By default the launcher uses the January `all_langs` checkpoint from
`configs/student.yml` and logs to the `binaryalign` W&B project. For a checkpoint
on your Windows drive, pass its WSL path, for example
`--teacher-checkpoint "/mnt/c/models/model-pretrain-step50000.ckpt"`.
Use `--entity` and `--project` to select a W&B destination. Use `--output`
to choose the directory for checkpoints, the shared teacher cache and reports.
Budget around 45 GiB of free disk for up to 14 resumable checkpoints plus cache
and temporary files. The script uses the active Python interpreter. Set
`BINARYALIGN_PYTHON` to override it.

Runs use weights 0, 0.25, 0.5 and 0.75 in order. Each starts from the same
teacher backbone and seed, with a new 128-dimensional head, batch size 8,
backbone LR 1e-5 and head LR 2e-4. Each gets three epochs. If the overall
winner peaks strictly at epoch three, it resumes for two additional epochs.
Rerun the same command after an interruption to reuse completed epochs and
the cache. Each weight has its own W&B run in the same group.

Selection uses a single cutoff per checkpoint and the mean word-link F1
over the 16 directions of the original multilingual validation split. Exact
training-pair matches are excluded before both orientations are evaluated.
The historical full-split score uses the same selected cutoff. Ties between
cutoffs favor the higher cutoff. Checkpoint ties favor the earlier epoch,
then the lower teacher weight.

Open `runs/all-langs-student-sweep/report.md` or the group's
`sweep-comparison` W&B run for the winner, teacher comparison, cutoff curves,
per-direction F1 and warm CPU/CUDA page timings. Timings use the local
BinaryAlign sentence inference API on the same presegmented English–French
pages for both models. CUDA is measured when visible to Linux PyTorch.
`results.json` contains the individual timing samples, hardware information
and all score curves. The reported quality is validation performance.

## Compare the January and multilingual-expanded students in WSL

Use the same WSL environment as the original sweep. Keep the completed sweep
directories and their epoch checkpoints. The expanded launcher uses the same
student training data, weight grid, seed and learning rates as the January
launcher. It initializes the backbone and distills targets from
`runs/multilingual_expanded/training/checkpoints/model-pretrain-step50000.ckpt`.
Set `--teacher-checkpoint PATH` if needed.

```bash
bash scripts/student_sweep_expanded.sh
# After both sweeps finish
bash scripts/compare_student_sweeps.sh
```

Both commands need the expanded teacher's actual training manifest and its
JSONL shards. The default is `datasets/prepared/train/bidirectional.json`
from the expanded data preparation run. If it lives in a different checkout,
export `EXPANDED_TRAIN_MANIFEST` with its absolute WSL path before running
both commands.

The comparison reads `runs/all-langs-student-sweep` and
`runs/expanded-student-sweep`. To compare different directories, pass
`--original PATH --expanded PATH`. It reloads every saved epoch and both
teachers, checks each checkpoint's teacher fingerprint, and picks each
checkpoint's global cutoff on the same original multilingual validation
split. Exact training-pair matches from either family are excluded. The
ranking uses mean word-link F1 over language directions. Student ties favor
an earlier epoch, then lower distillation weight. A student wins an exact
quality tie against a teacher. CPU and available CUDA timings compare both
teachers and the two family-winning students on identical presegmented pages.

Open `runs/student-family-comparison/report.md` or the
`student-family-comparison` analysis run in W&B. The report names the
highest-validation-F1 model and the best one-pass student. The CSV ranks
can be reproduced from the per-epoch scores; `comparison.json` includes the
per-direction curves, overlap counts and timing samples. These results
support model selection on the shared validation set.

## Run the student initialization × training data experiment in WSL

```bash
bash scripts/student_2x2.sh
```

Use the same environment and W&B login as the student sweeps. The launcher
runs A then B directly from pretrained multilingual mDeBERTa with a new
word-pair head. It then completes both teacher-initialized controls and
compares all four. Every cell trains on annotated word links at teacher
weight zero. The expanded manifest includes gold and silver annotations.

| Cell | Initial encoder | Student training manifest |
|---|---|---|
| A | Pretrained mDeBERTa | Original |
| B | Pretrained mDeBERTa | Expanded |
| C | Expanded teacher | Expanded |
| D | Expanded teacher | Original |

The default budget is five epochs per cell, batch size 8, backbone LR 1e-5,
head LR 2e-4 and width 128. A and B use the Hugging Face pretrained weights
and tokenizer. The complete experiment also needs the expanded teacher
checkpoint and the prepared training data. Override their locations with
`--teacher-checkpoint PATH` and `--expanded-manifest PATH`. Use the
stored-order `datasets/prepared/train/manifest.json`; the loader adds
both directions. The original split comes from `configs/student.yml`.

For D, the launcher reuses compatible weight-zero epochs under
`runs/expanded-student-sweep` and continues from the optimizer checkpoint
to the same epoch budget. It writes new epochs under `runs/student-2x2`.
Keep the original sweep checkpoints available for later comparisons.
Use `--expanded-sweep PATH` for another location or `--no-reuse` to
start D locally in a fresh output directory. If there is no previous
expanded sweep, D runs from epoch one. Allow roughly 65 GiB of free space
for a fresh five-epoch experiment in addition to earlier sweeps.

Rerun the command to resume from completed epochs. To extend all cells,
increase `--epochs`. The same output directory is bound to the teacher,
data and recipe. The comparison recalibrates every epoch's cutoff and
selects by validation macro F1 across 16 directions on the common split,
excluding exact overlaps with either training corpus.

Results appear in `runs/student-2x2/report.md` and the W&B
`2x2-comparison` run. The folder includes learning curves, per-direction
plots, epoch scores, cutoff curves, overlap counts and the winning
checkpoint path. Epoch budgets match within each dataset. Expanded epochs
contain more optimizer batches; `epochs.csv` includes the batch counts.
Teacher pretraining is an additional, prior training cost.

## Fine-tune and evaluate the partner-count student

The model initializes from the selected word-pair checkpoint. It uses the same
encoder pass and adds source and target classifiers for 0, 1, 2, or 3+ partners.
An 11 → 16 → 1 MLP adjusts each base logit using both count distributions,
the base score, and its gaps to the strongest other visible word in its row and
column. A singleton axis contributes a zero gap. The final layer starts at zero.

From the repository root in the BinaryAlign environment:

```sh
bash scripts/train_partner_count.sh
bash scripts/evaluate_partner_count.sh \
  --checkpoint ../babeling/artifacts/binaryalign/distilled-expanded/student-epoch-3.ckpt \
  --checkpoint runs/partner_count_student/training/checkpoints/student-epoch-1.ckpt \
  --joined --output runs/partner_count_student/comparison.json
```

Set checkpoint and manifest paths in `configs/partner_count.yml` for your
machine. Both scripts accept `--config PATH`. The evaluator also accepts
`--manifest PATH` for a separate annotated set, including natural passages.
Only prepared manifest entries marked `supervision: gold` are used. Use
complete word-alignment annotations for those shards. Each training epoch
saves an optimizer checkpoint and a threshold selected by validation link F1.
Set `run.resume` to a completed epoch and increase `train.epochs` to continue.

Training combines link BCE, count classification loss, and ranking loss on
adjusted logits in both directions. Ranking pools all visible reliable negatives
sharing the endpoint, excluding sure and possible-only partners. Lower
`temperature` emphasizes the strongest false links. Count loss uses words
whose opposite sentence is fully visible and whose degree is unambiguous.
The weights and temperature are configurable starting values.

Evaluation uses each checkpoint's saved threshold. It reports link precision,
recall and F1, recall of visible sure multi-partner links, exact partner sets by
endpoint and degree, and count-bin accuracy for count-enabled checkpoints.
The report includes denominators and visible versus annotated sure links so
truncation is apparent. Possible-only links are ignored for link metrics.
Exact-set metrics use the same complete-word mask as count supervision.
Training-pair matches from the configured gold fine-tuning set are excluded.
With `--joined`, disjoint triples within each direction form a separate stress
test with cross-block false-link counts. No test examples tune the cutoff.

### Run the full matched comparison

From the BinaryAlign environment, run `bash scripts/compare_partner_count.sh`.
The launcher starts the continued-training control and the partner-count student
from the same selected checkpoint with the same gold batches, seed, encoder and
head learning rates, and epoch budget. The control uses ordinary link BCE.
Each arm selects its epoch by highest validation micro link F1 (earliest epoch
wins a tie). The shipped baseline keeps its original cutoff.

The launcher evaluates all three on the same original test pairs and joined
triples, excluding pairs present in the configured gold training or validation
sets. It prints a comparison table and saves `report.md`, `comparison.json`,
configs, and epoch checkpoints under a fresh `runs/partner-count-comparisons/`
subdirectory. Allow space for two sets of resumable epoch checkpoints.
Use `--checkpoint PATH` to select the starting student, `--epochs N` to adjust
both budgets, or `--output PATH` to name a new experiment directory.

### Analyze a completed comparison without training

Run `bash scripts/analyze_partner_count.sh runs/partner-count-comparisons/RUN_NAME`
from the same checkout that produced the comparison. It reads the three paths
from `comparison.json` and defaults to the saved partner-count training config.
The recall target is the shipped student's micro recall over visible sure
multi-partner links on the original validation pairs. Each other checkpoint
sweeps all distinct such positive scores (plus endpoints and its saved cutoff),
picks the nearest achievable recall, and breaks ties by distance to its saved
cutoff. Test data never select thresholds.

The run's `checkpoint-analysis/report.md` summarizes original and joined test
results at those cutoffs, plus missing-only, extra-only and mixed errors among
eligible multi-partner words. `analysis.json` includes the validation curves,
achieved recalls, direction breakdowns and all Candide probes in both language
orders, for the original and merged clause layouts under saved and matched
cutoffs. The bundled replay fixture uses the page 15 pilot's tokenized French,
English and German inputs and its four reviewed lexical correspondences.

### Trace missed partners

After the checkpoint analysis, run
`bash scripts/diagnose_missing_partners.sh runs/partner-count-comparisons/RUN_NAME`.
The default uses its matched cutoffs. Pass `--operating-point saved` to repeat
at the saved cutoffs. The evaluation reads the existing weights and writes
`report.md`, `summary.json`, and `examples.jsonl` under
`missing-partners-matched/` or `missing-partners-saved/` in that run.
Each trace identifies a previously exact source or target word with at least
one newly missing sure partner, its gold and predicted count bin, the missed
partners' base and final ranks, logits and residuals, and the strongest false
alternative. Ranks assign tied logits the same best rank. Compare the count
and ranking diagnostics alongside the same-cutoff residual flips before
choosing a training or architecture ablation.

### Sweep the residual strength

After checkpoint analysis, run
`bash scripts/sweep_residual.sh runs/partner-count-comparisons/RUN_NAME`.
The sweep evaluates the frozen partner-count checkpoint at residual strengths
0, 0.25, 0.5, 0.75 and 1. It selects a cutoff for each strength on original
validation pairs using the shipped model's validation multi-partner recall
target. Test scores and the previously measured matched-cutoff references
appear in `residual-sweep/report.md`; `results.json` includes directional
metrics and counts. The sweep runs one encoder pass per batch across strengths.

### Train the count and residual heads on a frozen selected student

Run `bash scripts/train_frozen_partner.sh runs/partner-count-comparisons/RUN_NAME`
after the matched checkpoint analysis. This uses the saved experiment settings,
locks the selected encoder and original link head in evaluation mode, and trains
the two count classifiers and residual MLP. It chooses the epoch by validation
link F1, then runs the residual sweep in a fresh `frozen-base-*` directory under
the input run. At zero residual strength it uses the shipped cutoff to recover
the baseline. The report includes the prior jointly trained model at full strength
and at 0.75 when the previous residual sweep is available.

### Compare targeted training and word-aware refinement

Run `bash scripts/compare_targeted.sh runs/partner-count-comparisons/RUN_NAME`.
The launcher reads the selected checkpoint and saved training settings from
that comparison. It trains five arms sequentially from the same starting
weights, keeping the original encoder trainable. Each uses the same seed,
update budget, batch size and learning rates. The ordinary continued-training
arm provides a fresh control.

| Arm | Difference from the preceding control |
|---|---|
| targeted | Existing link head; mixed examples, ordinary BCE plus extra BCE on the weakest sure multi-partner edge and strongest verified negative in each row and column |
| targeted_rank | Targeted arm plus score-weighted ranking loss |
| word_aware | Targeted arm plus word-aware refinement; ranking loss off |
| word_aware_counts | Identical word-aware refinement plus auxiliary endpoint count classification during training |

For each language direction and epoch, approximately half of the targeted
examples are ordinary pairs, one quarter are random same-direction joins of
three training pairs, and one quarter are sampled from verified multi-partner
examples. The proportions depend on availability. Joins use the configured
tokenizer length and truncation. All targeted arms see the same mixtures.
Possible-only labels are masked. The interaction MLP sees each endpoint's
projected word vector, the base logit, and a score-weighted summary of other
plausible partners on each side. Context uses up to four top candidates before
excluding the current edge; every visible link receives a score. The residual
starts at zero. Auxiliary count predictions never enter inference.

The launcher keeps the best weights per arm by validation micro F1, breaking
ties in favor of the earlier epoch. It prints original and joined test results
at both saved and validation-recall-matched cutoffs. Paired counts measure
recovered and lost sure edges and gained and broken exact multi-partner sets
relative to the shipped student. Each fresh `targeted-*` folder contains
`report.md`, directional `results.json`, configs and best inference checkpoints.
Allow space for five weights-only checkpoints plus one temporary save.

Pass `--natural-train PATH` to include additional annotated multi-clause
training data in every arm, and `--natural-test PATH` for a distinct natural
evaluation. Both take prepared-format manifests with gold shards. Split natural
documents before preparing manifests. Exact training/validation pairs are
excluded from test; the launcher cannot infer document overlap. Without a
natural-test manifest, the joined-triple results are synthetic stress tests.
Use `--epochs N` to override the saved epoch budget for all arms.

### Preserve confident ordinary links during targeted training

Run `bash scripts/compare_preservation.sh runs/partner-count-comparisons/RUN_NAME`.
The launcher uses the most recently completed targeted comparison in that run;
pass the specific `targeted-*` directory to select it explicitly. It copies
the plain targeted arm's settings and trains one new word-pair student from the
same selected checkpoint. A second frozen copy of that checkpoint supplies
soft probabilities during training, increasing training memory. The default
extra loss weight is 0.25. Only visible gold-confirmed positives with reference
probability ≥0.9 and known negatives with probability ≤0.1 participate.
Positive and negative BCE are averaged separately, then the nonempty class
means are averaged. Synthetic joins and possible-only cells are excluded from
preservation. Use `--weight` and `--confidence` to override those starting values.

The launcher evaluates the shipped, previous targeted and new checkpoint on
identical held-out inputs at saved and validation-recall-matched cutoffs. It
prints paired gains and regressions and writes the report and results JSON to
a new `preservation-*` directory inside the targeted run. Pass
`--natural-test PATH` to include an annotated natural passage set.
