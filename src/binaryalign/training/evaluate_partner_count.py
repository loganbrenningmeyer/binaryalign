"""Compare saved students at their validation cutoffs on annotated sentence pairs."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from binaryalign.models.partner_count import PartnerCountStudent
from binaryalign.tokenization import BinaryAlignTokenizer

from .partner_count import annotated_rows, batch_inputs, count_targets, load_model
from .student import gold_targets
from .sweep_eval import pair_key


def joined_rows(rows):
    """Join disjoint triples within each direction; retain block IDs for scoring."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["direction"]].append(row)
    for direction, group in groups.items():
        for start in range(0, len(group) - 2, 3):
            joined = {
                "direction": direction,
                "src_words": [],
                "tgt_words": [],
                "alignment": [],
                "possible_alignment": [],
                "source_blocks": [],
                "target_blocks": [],
            }
            for block, row in enumerate(group[start : start + 3]):
                i, j = len(joined["src_words"]), len(joined["tgt_words"])
                for key in ("alignment", "possible_alignment"):
                    joined[key].extend((a + i, b + j) for a, b in row.get(key, []))
                for words, blocks in (
                    ("src_words", "source_blocks"),
                    ("tgt_words", "target_blocks"),
                ):
                    joined[words].extend(row[words])
                    joined[blocks].extend([block] * len(row[words]))
            yield joined


def summarize(c):
    def ratio(a, b):
        return a / b if b else None

    tp, fp, fn = c["tp"], c["fp"], c["fn"]
    return {
        "counts": dict(c),
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "exact_partner_set": {
            f"{side}_{kind}": ratio(
                c[f"{side}_{kind}_exact"], c[f"{side}_{kind}_words"]
            )
            for side in ("source", "target")
            for kind in ("null", "one", "multi")
        },
        "multi_link_recall": ratio(c["multi_hits"], c["multi_sure"]),
        "count_bin_accuracy": ratio(c["count_correct"], c["count_words"]),
    }


@torch.inference_mode()
def evaluate(model, tok, rows, threshold, batch_size):
    model.eval()
    totals = defaultdict(Counter)
    for batch in DataLoader(rows, batch_size=batch_size, collate_fn=list):
        inputs = batch_inputs(tok, batch, model.device)
        counts = (None, None)
        if isinstance(model, PartnerCountStudent):
            scores, visible, *counts = model.score_with_counts(*inputs)
        else:
            scores, visible = model(*inputs)
        labels = gold_targets(batch, scores.shape, "ignore", model.device)
        sure = (labels == 1) & visible
        keep = (scores.sigmoid() >= threshold) & visible & (labels >= 0)
        multi = sure & (
            (sure.sum(-1, keepdim=True) > 1) | (sure.sum(-2, keepdim=True) > 1)
        )
        for i, row in enumerate(batch):
            c = totals[row["direction"]]
            c.update(
                pairs=1,
                tp=int((keep[i] & sure[i]).sum()),
                fp=int((keep[i] & ~sure[i]).sum()),
                fn=int((~keep[i] & sure[i]).sum()),
                multi_hits=int((keep[i] & multi[i]).sum()),
                multi_sure=int(multi[i].sum()),
                visible_sure=int(sure[i].sum()),
                annotated_sure=len(set(map(tuple, row["alignment"]))),
            )
            if "source_blocks" in row:
                src = torch.tensor(row["source_blocks"], device=model.device)
                tgt = torch.tensor(row["target_blocks"], device=model.device)
                cross = src[:, None] != tgt
                cross = cross[: keep.size(1), : keep.size(2)]
                h, w = cross.shape
                c["cross_false_links"] += int((cross & keep[i, :h, :w]).sum())
        for side, gold, mask, pred, bins, key in (
            ("source", labels, visible, keep, counts[0], "tgt_words"),
            ("target", labels.mT, visible.mT, keep.mT, counts[1], "src_words"),
        ):
            degree, complete = count_targets(batch, gold, mask, key)
            exact = (pred == ((gold == 1) & mask)).all(-1)
            for i, row in enumerate(batch):
                c = totals[row["direction"]]
                for name, group in (
                    ("null", degree[i] == 0),
                    ("one", degree[i] == 1),
                    ("multi", degree[i] >= 2),
                ):
                    eligible = group & complete[i]
                    c[f"{side}_{name}_words"] += int(eligible.sum())
                    c[f"{side}_{name}_exact"] += int((exact[i] & eligible).sum())
                eligible = complete[i] & (degree[i] >= 2)
                missing = ((gold[i] == 1) & mask[i] & ~pred[i]).any(-1)
                extra = (pred[i] & (gold[i] == 0)).any(-1)
                for error, pattern in (
                    ("missing_only", missing & ~extra),
                    ("extra_only", extra & ~missing),
                    ("both", missing & extra),
                ):
                    c[f"{side}_multi_{error}"] += int((eligible & pattern).sum())
                if bins is not None:
                    correct = bins[i].argmax(-1) == degree[i].clamp_max(3)
                    c["count_correct"] += int((correct & complete[i]).sum())
                    c["count_words"] += int(complete[i].sum())
    return {
        "overall": summarize(sum(totals.values(), Counter())),
        "directions": {k: summarize(v) for k, v in totals.items()},
    }


def evaluate_checkpoints(cfg, checkpoints, manifest, joined, exclude_manifests=()):
    tok = BinaryAlignTokenizer(cfg.model.backbone, cfg.model.max_length)
    device = cfg.run.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    excluded = {pair_key(row) for row in annotated_rows(cfg.data.train_manifest, False)}
    for path in exclude_manifests:
        excluded.update(pair_key(row) for row in annotated_rows(path, False))
    rows = [
        r
        for r in annotated_rows(manifest, cfg.data.add_reverse)
        if pair_key(r) not in excluded
    ]
    if not rows:
        raise ValueError("No eligible gold evaluation rows")
    report = {}
    for filename in checkpoints:
        state = torch.load(filename, weights_only=True, mmap=True, map_location="cpu")
        model = load_model(state, cfg.model.backbone, tok).to(device)
        cutoff = float(state["threshold"])
        del state
        result = {
            "threshold": cutoff,
            "original": evaluate(model, tok, rows, cutoff, cfg.train.batch_size),
        }
        if joined:
            result["joined_triples"] = evaluate(
                model, tok, list(joined_rows(rows)), cutoff, cfg.train.batch_size
            )
        report[filename] = result
        del model
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True, action="append")
    parser.add_argument("--manifest")
    parser.add_argument("--joined", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)
    report = evaluate_checkpoints(
        cfg, args.checkpoint, args.manifest or cfg.data.test_manifest, args.joined
    )
    output = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n")
    else:
        print(output)


if __name__ == "__main__":
    main()
