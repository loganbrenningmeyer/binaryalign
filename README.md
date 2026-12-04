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
