"""Evaluate residual strengths from a frozen checkpoint with validation-matched recall."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from binaryalign.tokenization import BinaryAlignTokenizer

from .analyze_partner_count import sweep
from .evaluate_partner_count import accumulate_metrics, joined_rows, summarize
from .partner_count import annotated_rows, batch_inputs, load_model
from .student import gold_targets
from .sweep_eval import pair_key

STRENGTHS = (0.0, 0.25, 0.5, 0.75, 1.0)


def scaled_logits(base, final, alpha):
    if alpha == 0:
        return base
    if alpha == 1:
        return final
    return base + alpha * (final - base)


@torch.inference_mode()
def run(folder, *, frozen_checkpoint=None, output=None):
    cfg = OmegaConf.load(folder / "partner_count/training/config.yml")
    prior = json.loads((folder / "checkpoint-analysis/analysis.json").read_text(encoding="utf-8"))
    arm = prior["Partner-count student"]
    target = prior["Selected student"]["target_validation_recall"]
    checkpoint = str(frozen_checkpoint) if frozen_checkpoint else arm["checkpoint"]
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    saved = float(state["threshold"])
    tok = BinaryAlignTokenizer(cfg.model.backbone, cfg.model.max_length)
    device = cfg.run.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(state, cfg.model.backbone, tok).to(device).eval()
    del state
    seen = {pair_key(r) for r in annotated_rows(cfg.data.train_manifest, False)}

    def filtered(path):
        return [
            r
            for r in annotated_rows(path, cfg.data.add_reverse)
            if pair_key(r) not in seen
        ]

    valid = filtered(cfg.data.valid_manifest)
    seen.update(pair_key(r) for r in valid)
    test = filtered(cfg.data.test_manifest)

    def batches(rows):
        for rows_batch in DataLoader(
            rows, batch_size=cfg.train.batch_size, collate_fn=list
        ):
            final, mask, src, tgt, base = model.score_components(
                *batch_inputs(tok, rows_batch, device)
            )
            labels = gold_targets(rows_batch, final.shape, "ignore", device)
            yield rows_batch, base, final, mask, labels, (src, tgt)

    parts = {a: [] for a in STRENGTHS}
    print("Calibrating on original validation pairs", flush=True)
    for _, base, final, mask, labels, _ in batches(valid):
        sure = mask & (labels == 1)
        multi = sure & (
            (sure.sum(-1, keepdim=True) > 1) | (sure.sum(-2, keepdim=True) > 1)
        )
        for a in STRENGTHS:
            parts[a].append(
                scaled_logits(base[multi], final[multi], a).sigmoid().cpu().numpy()
            )
    result = {}
    for a in STRENGTHS:
        if not parts[a] or not any(v.size for v in parts[a]):
            raise ValueError("Validation split has no visible sure multi-partner links")
        scores = np.sort(np.concatenate(parts[a]))
        anchor = frozen_checkpoint is not None and a == 0
        tie_cutoff = prior["Selected student"]["cutoffs"]["saved"] if anchor else saved
        cutoff, _ = sweep(scores, tie_cutoff, target, anchor)
        result[a] = {
            "threshold": cutoff,
            "validation_recall": float((scores >= cutoff).mean()),
            "validation_links": len(scores),
        }
    for split, rows in [
        ("original", test),
        ("joined_triples", list(joined_rows(test))),
    ]:
        if not rows:
            raise ValueError(f"Empty evaluation split: {split}")
        print(f"Evaluating {split}: {len(rows)} pairs", flush=True)
        totals = {a: defaultdict(Counter) for a in STRENGTHS}
        for batch, base, final, mask, labels, counts in batches(rows):
            # Share the encoder pass; accumulate the five metric grids on CPU.
            base, final, mask, labels = (v.cpu() for v in (base, final, mask, labels))
            counts = tuple(v.cpu() for v in counts)
            for a in STRENGTHS:
                accumulate_metrics(
                    totals[a],
                    batch,
                    scaled_logits(base, final, a),
                    mask,
                    labels,
                    result[a]["threshold"],
                    counts,
                )
        for a in STRENGTHS:
            result[a][split] = {
                "overall": summarize(sum(totals[a].values(), Counter())),
                "directions": {k: summarize(v) for k, v in totals[a].items()},
            }
    references = {
        name: prior[name] for name in ("Selected student", "Continued student")
    }
    if frozen_checkpoint:
        references["Joint training (α = 1)"] = arm
        previous = folder / "residual-sweep/results.json"
        if previous.exists():
            joint = json.loads(previous.read_text(encoding="utf-8"))
            if joint["checkpoint"] == arm["checkpoint"] and joint["target"] == target:
                entry = joint["strengths"]["0.75"]
                references["Joint training (α = 0.75)"] = {
                    "checkpoint": arm["checkpoint"],
                    "cutoffs": {"matched": entry["threshold"]},
                    "achieved_validation_recall": entry["validation_recall"],
                    "original": entry["original"],
                    "joined_triples": entry["joined_triples"],
                }
    out = output or folder / "residual-sweep"
    out.mkdir(exist_ok=True)
    lines = [
        "# Residual-strength sweep",
        "",
        f"Validation multi-link recall target: {target:.2%}. Each cutoff is frozen before test evaluation.",
        (
            "Frozen-base experiment. Alpha 0 uses the selected student at its shipped cutoff."
            if frozen_checkpoint
            else "Alpha 0 uses the fine-tuned base logits."
        )
        + " Alpha 1 uses the complete trained head.",
        "",
        "| Model | Cutoff | Val recall | Original multi recall | Original source exact | Original target exact | Joined multi recall | Joined cross-block FP ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def pct(x):
        return "—" if x is None else f"{x:.2%}"

    def row(name, threshold, recall, entry):
        orig = entry["original"]["overall"]
        joined = entry["joined_triples"]["overall"]
        cells = [
            name,
            f"{threshold:.6g}",
            pct(recall),
            pct(orig["multi_link_recall"]),
            pct(orig["exact_partner_set"]["source_multi"]),
            pct(orig["exact_partner_set"]["target_multi"]),
            pct(joined["multi_link_recall"]),
            str(joined["counts"].get("cross_false_links", 0)),
        ]
        lines.append("| " + " | ".join(cells) + " |")

    for name, r in references.items():
        row(name, r["cutoffs"]["matched"], r["achieved_validation_recall"], r)
    for a, r in result.items():
        row(f"α = {a:g}", r["threshold"], r["validation_recall"], r)
    report = "\n".join(lines)
    (out / "report.md").write_text(report + "\n", encoding="utf-8")
    (out / "results.json").write_text(
        json.dumps(
            {
                "checkpoint": checkpoint,
                "target": target,
                "strengths": result,
                "references": {
                    name: {
                        k: r[k]
                        for k in (
                            "checkpoint",
                            "cutoffs",
                            "achieved_validation_recall",
                            "original",
                            "joined_triples",
                        )
                    }
                    for name, r in references.items()
                },
            },
            indent=2,
        )
        + "\n", encoding="utf-8"
    )
    print(report)
    print(f"Results: {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run",
        type=Path,
        help="Completed comparison directory with checkpoint-analysis/analysis.json",
    )
    run(parser.parse_args().run)


if __name__ == "__main__":
    main()
