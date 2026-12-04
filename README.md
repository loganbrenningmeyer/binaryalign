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
