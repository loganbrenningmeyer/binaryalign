# Running the query-conditioned alignment experiment on WSL

In the existing BinaryAlign checkout and training environment, start with the pilot.

```bash
git switch main && git pull --ff-only origin main
bash scripts/query_short.sh
```

The scripts use the current Python interpreter or the one named by BINARYALIGN_PYTHON. They select CUDA when available. Check the printed device and base path. Use the existing prepared gold manifests under datasets/prepared and the shipped epoch-3 student. The scripts try the expanded sweep, the sibling Babeling distilled-expanded artifact, then the selected path in the previous partner-count comparison. If needed, supply --checkpoint PATH and --data DIRECTORY. The data directory contains train/manifest.json, valid/manifest.json and, for long runs, test/manifest.json. Checkpoints and prepared data stay local. Install matplotlib in the training environment for the PNG.

## Pilot

The pilot samples 1,024 original training pairs with a fixed seed, adds the reverse of each, trains two heads for three epochs with seed 17 and evaluates all overlap-filtered validation pairs in both directions. It never opens the test manifest. The Candide probes are diagnostic examples only. No later run starts automatically.

- **student** is the unmodified checkpoint. The fixed row is the shipped reference. The selected row controls for threshold tuning alone.
- **pair** uses the same trainable parameter count and bidirectional scoring as the attention model. It adds the candidate key directly in place of a weighted context.
- **attention** adds a query-specific weighted average of opposite-side values. The two directions share projections. The per-cell feature is tanh(query times value + context + bias), with elementwise multiplication. A zero-initialized linear readout starts both corrections at zero. Transpose the reverse correction, average the two, and add to the frozen student logit.

Each arm sees the same length-bucketed batches in the same shuffled order. The script caches frozen mean-pooled vectors and base logits in host RAM once per split. Only the correction head trains, with AdamW at 0.001 and binary cross-entropy on visible, known cells. Possible-only annotations are masked. Epoch and cutoff selection maximize validation link F1 on the same grid for all trained arms. The separate matched cutoff approximates shipped validation multi-link recall. Check the achieved recall, since matching on validation cannot guarantee equal test recall.

## Review before continuing

Each invocation creates a unique directory under runs/query-conditioned. Inspect summary.md and comparison.png, then results.json for per-direction metrics, counts, error transitions, epoch histories, timing and individual probes. The plot compares the validation-selected and matched operating points to the shipped fixed baseline. The first page of results is a pilot screen. The previous test set has also been inspected repeatedly.

Look for improved complete sets on both sides over **both** the base and pair control. Check whether gains persist at matched recall and whether strict one-to-one, null decisions, F1 or latency deteriorate. Improvements in ordering alone suggest a selection issue. Gains confined to probes or shared equally by the pair control weaken the case for attention. No automatic promotion or production changes occur. These metrics describe raw links, before reader transformations.

## Medium comparison

```bash
bash scripts/query_medium.sh
```

The medium script starts from the same frozen base. It samples 2,048 original training examples, adds the reverse inputs, and trains each of five heads for four epochs at seeds 17 and 29. All arms use the same sample. It evaluates full filtered validation and the labeled Candide probes. The test manifest stays unopened. It supports --analyze-only with the same options as the pilot.

In addition to pair, attention and no_context, the two new heads test different hypotheses.

- **pair_attention** adds both the candidate key and the attention summary to the query–value product before tanh. It reuses the keys for attention and direct addition. Compare with pair to isolate the contribution of context, and with attention to isolate the direct key term. No extra parameters are required. Adding both terms may saturate tanh.
- **fusion** uses the same attention computation as attention in each direction. It concatenates the channelwise mean, absolute difference and product of the two aligned hidden vectors. A 192 → 32 → 1 network with ReLU between layers scores the correction. The final layer starts at zero. Compare with attention to test nonlinear fusion. The extra 6,145 parameters also change capacity, so a gain alone cannot establish which interaction helped.

Read the results by seed and operating point. Check both multi-partner exact rates against the pair control, then strict pairs, nulls, all-word exact rates and latency. Check whether a gain survives matching validation multi-link recall. Two seeds are a screen for consistency. The existing long script still runs the three original arms only.

## Longer confirmation

```bash
bash scripts/query_long.sh
```

The long script starts fresh on all training pairs for eight epochs with seeds 17, 29 and 41. A third arm, **no_context**, drops the additive context entirely. Its key projection is unused. Selected checkpoints are fixed before scoring original and joined test examples. Pass --natural PATH to evaluate a separate fresh gold manifest too. Pair filtering handles exact duplicates in either order across splits. Keep related documents grouped separately when preparing a fresh manifest. Joined block IDs are used only in scoring.

Both scripts accept --epochs, --seeds, --train-pairs, --valid-pairs, --device, --batch-size, --lr, --backbone and --out. Reduce batch size if GPU memory is tight. The saved .pt files contain only the learned correction and metadata. Use restore_query_student(base, path) from binaryalign.models.query_conditioned with the original WordPairStudent base to get the inference model and cutoff dictionary. Use the selected cutoff for the validation winner. The reader service is unchanged.

## Recover analysis after training

When the run folder already contains all the selected .pt files, rerun the same script with --analyze-only followed by that folder. Keep the same checkpoint, data and seed options. For example, replace RUN_DIRECTORY with the existing folder.

```bash
bash scripts/query_short.sh --analyze-only RUN_DIRECTORY
```

This skips training and creates a new results directory. Older checkpoints lack per-epoch history, so the recovered JSON uses null for that field. The selected epochs, cutoffs and model weights are preserved.

The shell launchers enable Python UTF-8 mode and UTF-8 standard streams even under an ASCII locale. New scripts should keep those exports and specify encoding="utf-8" on text files, including JSON and Markdown. The encoding regression tests cover both conventions.
