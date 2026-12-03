"""Compare two BinaryAlign checkpoints on the prepared bidirectional validation split."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from binaryalign.data.dataset import LanguagePairDataset
from binaryalign.models import BinaryAlignClassifier, BinaryAlignModel, load_backbone
from binaryalign.tokenization import BinaryAlignTokenizer


READER = {"en", "fr", "de", "es", "it"}
DEFAULT_CUTOFFS = [
    .0001, .0003, .001, .003, .005, .01, .015, .02, .025, .03, .04, .05,
    .075, .1, .15, .2, .25, .3, .35, .4, .45, .5, .55, .6, .65, .7,
    .75, .8, .85, .9, .95, .975, .99,
]


def sentence_key(a, b, src, tgt):
    # Match exact bilingual text across corpus names and orientations.
    x, y = " ".join(src).casefold(), " ".join(tgt).casefold()
    return (a, b, x, y) if a < b else (b, a, y, x)


def training_keys(data_root):
    seen = set()
    for folder in ("processed/train", "prepared/train"):
        root = data_root / folder
        for entry in json.loads((root / "manifest.json").read_text(encoding="utf-8"))["data"]:
            with (root / entry["rel_path"]).open(encoding="utf-8") as lines:
                for line in lines:
                    row = json.loads(line)
                    seen.add(sentence_key(entry["src_lang"], entry["tgt_lang"],
                                          row["src_words"], row["tgt_words"]))
    return seen


def load_validation(data_root):
    seen = training_keys(data_root)
    root = data_root / "prepared/valid"
    entries = json.loads((root / "bidirectional.json").read_text(encoding="utf-8"))["data"]
    examples = []
    counts = Counter()
    for entry in entries:
        a, b = entry["src_lang"], entry["tgt_lang"]
        ds = LanguagePairDataset(root / entry["rel_path"], reverse=entry.get("reverse", False))
        direction = f"{a}-{b}"
        for src, tgt in zip(ds.src_sentences, ds.tgt_sentences):
            counts[direction, sentence_key(a, b, src, tgt) in seen] += 1
        for i in range(len(ds)):
            ex = ds[i]
            key = sentence_key(a, b, ex["src_words"], ex["tgt_words"])
            examples.append((direction, key in seen, ex))
    examples.sort(key=lambda item: len(item[2]["src_words"]) + len(item[2]["tgt_words"]))
    return examples, counts


def word_counts(scores, gold, cutoffs):
    """Counts per cutoff for one tap. Missing/truncated words score minus infinity."""
    pred = scores >= cutoffs[:, None]
    found = pred[:, gold].sum(axis=1)
    extra = pred.sum(axis=1) - found
    missed = gold.sum() - found
    exact = (extra == 0) & (missed == 0)
    # Separate exact multiword taps and genuinely blank taps.
    multi = gold.sum() > 1
    blank = not gold.any()
    return np.column_stack((found, extra, missed, exact, np.ones(len(cutoffs)),
                            exact & multi, np.full(len(cutoffs), multi),
                            exact & blank, np.full(len(cutoffs), blank))).astype(np.int64)


@torch.inference_mode()
def evaluate(checkpoint, tokenizer, backbone_name, device, batch_size, examples, cutoffs):
    backbone = load_backbone(backbone_name, tokenizer.vocab_size)
    model = BinaryAlignModel(backbone, BinaryAlignClassifier(backbone.config.hidden_size))
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(weights["model"])
    del weights
    model.to(device).eval()
    totals = defaultdict(lambda: np.zeros((len(cutoffs), 9), dtype=np.int64))
    token_counts = np.zeros(3, dtype=np.int64)
    for start in tqdm(range(0, len(examples), batch_size), desc=checkpoint.parent.parent.parent.name or checkpoint.name):
        batch = examples[start:start + batch_size]
        enc = tokenizer.encode_marked_batch([ex["src_words"] for _, _, ex in batch],
                                           [ex["tgt_words"] for _, _, ex in batch],
                                           [ex["src_word_idx"] for _, _, ex in batch])
        logits = model(enc["input_ids"].to(device), enc["attention_mask"].to(device))
        probs = logits.sigmoid().float().cpu().numpy()
        mask = (enc["token_type_ids"].bool() & enc["attention_mask"].bool()).numpy()
        for n, (direction, overlap, ex) in enumerate(batch):
            target = ex["tgt_words"]
            ids = np.array([i if i is not None else -1 for i in enc.word_ids(n)])
            positives = ex["tgt_word_idxs"] | ex["possible_only_tgt_word_idxs"]
            gold = np.zeros(len(target), dtype=bool)
            gold[list(positives)] = True
            word_scores = np.full(len(target), -np.inf, dtype=np.float32)
            valid_word = mask[n] & (ids >= 0)
            np.maximum.at(word_scores, ids[valid_word], probs[n, valid_word])
            totals[direction, overlap] += word_counts(word_scores, gold, cutoffs)

            # Mirror the trainer's target/attention mask, including target specials.
            true_tokens = np.isin(ids[mask[n]], list(positives))
            predicted = probs[n, mask[n]] >= .5
            token_counts += [np.count_nonzero(predicted & true_tokens), np.count_nonzero(predicted & ~true_tokens),
                             np.count_nonzero(~predicted & true_tokens)]
    return totals, token_counts


def ratio(n, d):
    return n / d if d else float("nan")


def measures(row):
    tp, fp, fn, exact, taps, multi_exact, multi, blank_exact, blank = map(int, row)
    return dict(precision=ratio(tp, tp+fp) if tp+fp else 0.,
                recall=ratio(tp, tp+fn) if tp+fn else 0.,
                f1=ratio(2*tp, 2*tp+fp+fn) if 2*tp+fp+fn else 0.,
                exact_taps=ratio(exact, taps), exact_multiword=ratio(multi_exact, multi),
                correct_blank=ratio(blank_exact, blank))


def summarize(name, totals, counts, cutoffs):
    directions = sorted({direction for direction, _ in totals})
    results = []
    for idx, cutoff in enumerate(cutoffs):
        reader = []
        for direction in directions:
            for scope, overlap_flags in (("full", (False, True)), ("unseen", (False,))):
                sentences = sum(counts[direction, flag] for flag in overlap_flags)
                if not sentences:
                    continue
                row = sum(totals[direction, flag][idx] for flag in overlap_flags)
                metrics = measures(row)
                results.append(dict(model=name, scope=scope, direction=direction, cutoff=cutoff,
                                    sentences=sentences, taps=int(row[4]), **metrics))
                if scope == "unseen" and set(direction.split("-")) <= READER:
                    reader.append(results[-1])
        pooled = sum(rows[idx] for rows in totals.values())
        results.append(dict(model=name, scope="full_micro", direction="all", cutoff=cutoff,
                            sentences=sum(counts.values()), taps=int(pooled[4]), **measures(pooled)))
        if not reader:
            raise ValueError("No overlap-filtered Babeling directions in validation")
        averages = {}
        for key in ("precision", "recall", "f1", "exact_taps", "exact_multiword", "correct_blank"):
            supported = [r[key] for r in reader if np.isfinite(r[key])]
            averages[key] = np.mean(supported) if supported else float("nan")
        results.append(dict(model=name, scope="reader_macro", direction="reader", cutoff=cutoff,
                            sentences=sum(r["sentences"] for r in reader),
                            taps=sum(r["taps"] for r in reader), **averages))
    return results


def make_plots(rows, best, out):
    for scope, title, filename in [
        ("reader_macro", "Babeling directions · overlap-filtered validation", "reader-cutoffs.png"),
        ("full_micro", "All directions · full validation", "all-cutoffs.png"),
    ]:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
        for name, color in [("current", "#245da6"), ("candidate", "#b45116")]:
            curve = [r for r in rows if r["scope"] == scope and r["model"] == name]
            x = [r["cutoff"] for r in curve]
            axes[0].plot(x, [r["f1"] for r in curve], color=color, label=name)
            if scope == "reader_macro":
                b = best[name]
                axes[0].scatter(b["cutoff"], b["f1"], color=color, s=24)
            for metric, style in [("precision", "-"), ("recall", "--")]:
                axes[1].plot(x, [r[metric] for r in curve], style, color=color,
                             label=f"{name} {metric}")
        fig.suptitle(title)
        for ax, ylabel in zip(axes, ("Word-link F1", "Word-link precision / recall")):
            ax.set_xscale("log")
            ax.axvline(.025, color="gray", linestyle=":", label="deployed 0.025")
            ax.set(xlabel="Probability cutoff (log scale)", ylabel=ylabel)
            ax.legend(fontsize=8)
            ax.grid(alpha=.2)
        fig.savefig(out / filename, dpi=160)
        plt.close(fig)


def write_report(rows, scores, counts, out, checkpoints):
    with (out/"scores.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    curves = {name: [r for r in rows if r["model"] == name and r["scope"] == "reader_macro"]
              for name in checkpoints}
    best = {name: max(curve, key=lambda r: (r["f1"], r["precision"], r["cutoff"]))
            for name, curve in curves.items()}
    make_plots(rows, best, out)
    directions = [d for d, overlap in counts if not overlap and counts[d, False]
                  and set(d.split("-")) <= READER]
    texts = ["# BinaryAlign validation comparison", "",
             f"Selection uses mean word-link F1 across {len(directions)} Babeling directions "
             "with gold validation data, weighting each direction equally. Exact bilingual "
             "matches to either training manifest are excluded from selection. Possible links "
             "count as positive for both models. The full-validation plot includes every row.", "",
             "| Model | Cutoff | F1 | Precision | Recall | Exact multiword taps | Correct blank taps |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name, curve in curves.items():
        for r in curve:
            if r["cutoff"] in (.025, .5, best[name]["cutoff"]):
                texts.append(f'| {name} | {r["cutoff"]:g} | {r["f1"]:.4f} | {r["precision"]:.4f} | '
                             f'{r["recall"]:.4f} | {r["exact_multiword"]:.4f} | {r["correct_blank"]:.4f} |')
    delta = best["candidate"]["f1"] - best["current"]["f1"]
    deployed = next(r for r in curves["current"] if r["cutoff"] == .025)
    if delta == 0:
        texts += ["", "Both checkpoints tie on best tested F1. Retain the current model pending independent evidence."]
    else:
        winner = "candidate" if delta > 0 else "current"
        texts += ["", f'Best tested combination: **{winner} at {best[winner]["cutoff"]:g}**. '
                  f'The candidate differs from the individually tuned current model by {delta*100:+.2f} '
                  f'F1 points and from the deployed model at 0.025 by '
                  f'{(best["candidate"]["f1"]-deployed["f1"])*100:+.2f} points.']
    texts += ["", "At their respective best cutoffs, the candidate changes the exact multiword "
              f'highlight rate by {(best["candidate"]["exact_multiword"]-best["current"]["exact_multiword"])*100:+.2f} '
              "percentage points and the correct blank rate by "
              f'{(best["candidate"]["correct_blank"]-best["current"]["correct_blank"])*100:+.2f} points.',
              "", "| Direction | Sentences | Current F1 | Candidate F1 | Difference |",
              "|---|---:|---:|---:|---:|"]
    for direction in sorted(directions):
        values = {r["model"]: r["f1"] for r in rows if r["scope"] == "unseen"
                  and r["direction"] == direction and r["cutoff"] == best[r["model"]]["cutoff"]}
        texts.append(f'| {direction} | {counts[direction, False]} | {values["current"]:.4f} | '
                     f'{values["candidate"]:.4f} | {values["candidate"]-values["current"]:+.4f} |')
    texts += ["", "A validation optimum is a candidate for a separate held-out comparison. "
              "Exact multiword and blank rates are averaged over directions with examples of each type. "
              "Word scores use the strongest target subtoken per marked source word. The reader’s "
              "reverse fallback and dictionary-based highlighting are outside this evaluation.", "",
              "Trainer-style pooled subtoken F1 at 0.5 on the full validation manifest:", ""]
    for name, path in checkpoints.items():
        tp, fp, fn = map(int, scores[name])
        texts.append(f"- {name}: {ratio(2*tp, 2*tp+fp+fn):.4f} ({path})")
    texts += ["", "The two orientations reuse the same sentences. Small directions can move "
              "the macro average appreciably. Other reader directions lack labeled validation data."]
    report = "\n".join(texts) + "\n"
    (out/"report.md").write_text(report, encoding="utf-8")
    print(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--current", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--data-root", type=Path, default=Path("datasets"))
    parser.add_argument("--output", type=Path, default=Path("runs/checkpoint-comparison"))
    parser.add_argument("--backbone", default="microsoft/mdeberta-v3-base")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--cutoffs", type=float, nargs="+", default=DEFAULT_CUTOFFS,
                        help="Cutoffs to sweep; 0.025 and 0.5 are always included")
    args = parser.parse_args()
    checkpoints = {"current": args.current, "candidate": args.candidate}
    for p in checkpoints.values():
        if not p.is_file():
            parser.error(f"Missing checkpoint: {p}")
    cutoffs = np.array(sorted(set(args.cutoffs) | {.025, .5}))
    if not np.all((cutoffs > 0) & (cutoffs <= 1)) or args.batch_size < 1:
        parser.error("Use cutoffs in (0, 1] and a positive batch size")
    examples, counts = load_validation(args.data_root)
    tokenizer = BinaryAlignTokenizer(args.backbone, max_length=256)
    rows, scores = [], {}
    for name, path in checkpoints.items():
        totals, scores[name] = evaluate(path, tokenizer, args.backbone, args.device,
                                        args.batch_size, examples, cutoffs)
        rows.extend(summarize(name, totals, counts, cutoffs))
    args.output.mkdir(parents=True, exist_ok=True)
    write_report(rows, scores, counts, args.output, checkpoints)


if __name__ == "__main__":
    main()
