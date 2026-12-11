"""Match existing checkpoints on validation recall, then evaluate frozen cutoffs."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from binaryalign.tokenization import BinaryAlignTokenizer

from .evaluate_partner_count import evaluate, joined_rows
from .partner_count import annotated_rows, batch_inputs, load_model
from .student import gold_targets
from .sweep_eval import pair_key


@torch.inference_mode()
def multi_scores(model, tok, rows, batch_size):
    parts = []
    for batch in DataLoader(rows, batch_size=batch_size, collate_fn=list):
        logits, visible = model(*batch_inputs(tok, batch, model.device))
        sure = visible & (
            gold_targets(batch, logits.shape, "ignore", model.device) == 1
        )
        multi = sure & (
            (sure.sum(-1, keepdim=True) > 1) | (sure.sum(-2, keepdim=True) > 1)
        )
        parts.append(logits[multi].sigmoid().cpu().numpy())
    scores = np.sort(np.concatenate(parts))
    if not scores.size:
        raise ValueError("Validation has no visible sure multi-partner links")
    return scores


def sweep(scores, saved, target, anchor):
    cutoffs = np.unique(np.r_[np.array([0, 1, saved], dtype=np.float64), scores])
    # Compare at inference precision, including at the saved threshold.
    cutoffs = np.unique(cutoffs.astype(scores.dtype))
    recalls = 1 - np.searchsorted(scores, cutoffs) / len(scores)
    index = min(
        range(len(cutoffs)),
        key=lambda i: (abs(recalls[i] - target), abs(cutoffs[i] - saved)),
    )
    chosen = saved if anchor else float(cutoffs[index])
    return chosen, [(float(c), float(r)) for c, r in zip(cutoffs, recalls)]


@torch.inference_mode()
def replay(model, tok, cases, cutoffs):
    results = []
    for row in cases:
        for reverse in (False, True):
            source, target = row["src_words"], row["tgt_words"]
            if reverse:
                source, target = target, source
            inputs = batch_inputs(
                tok, [{"src_words": source, "tgt_words": target}], model.device
            )
            logits, valid = model(*inputs)
            for probe in row["probes"]:
                i, j = probe["i"], probe["j"]
                if reverse:
                    i, j = j, i
                if i >= valid.size(1) or j >= valid.size(2) or not valid[0, i, j]:
                    raise ValueError(
                        "Candide probe truncated; check tokenizer max_length"
                    )
                p = float(logits[0, i, j].sigmoid())
                results.append(
                    {
                        "direction": row["direction"],
                        "reverse": reverse,
                        "layout": row["layout"],
                        "source": source[i],
                        "target": target[j],
                        "expected": probe["expected"],
                        "probability": p,
                        "decisions": {k: p >= v for k, v in cutoffs.items()},
                    }
                )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Existing comparison run directory")
    parser.add_argument(
        "--config", type=Path, help="Defaults to saved partner-count training config"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config or args.run / "partner_count/training/config.yml")
    comparison = json.loads((args.run / "comparison.json").read_text(encoding="utf-8"))
    out = args.output or args.run / "checkpoint-analysis"
    out.mkdir(parents=True, exist_ok=True)
    seen = {pair_key(r) for r in annotated_rows(cfg.data.train_manifest, False)}
    valid = [
        r
        for r in annotated_rows(cfg.data.valid_manifest, cfg.data.add_reverse)
        if pair_key(r) not in seen
    ]
    seen.update(pair_key(r) for r in valid)
    test = [
        r
        for r in annotated_rows(cfg.data.test_manifest, cfg.data.add_reverse)
        if pair_key(r) not in seen
    ]
    if not valid or not test:
        raise ValueError("Empty overlap-filtered validation or test set")
    tok = BinaryAlignTokenizer(cfg.model.backbone, cfg.model.max_length)
    device = cfg.run.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    cases = json.loads(
        (
            Path(__file__).resolve().parents[3] / "configs/candide_partner_probe.json"
        ).read_text(encoding="utf-8")
    )
    report = {}
    lines = [
        "# Saved checkpoint analysis",
        "",
        "Cutoffs matched on original validation pairs. Test recall may differ.",
        "",
        "| Checkpoint | Split | Cutoff | Validation recall | Test multi-link recall | Source exact | Target exact | Cross-block FP |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]

    def percent(x):
        return "—" if x is None else f"{x:.2%}"

    for name in ("Selected student", "Continued student", "Partner-count student"):
        path = comparison[name]["checkpoint"]
        print(f"Evaluating {name} from {path}", flush=True)
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        model = load_model(state, cfg.model.backbone, tok).to(device).eval()
        saved = float(state["threshold"])
        del state
        scores = multi_scores(model, tok, valid, cfg.train.batch_size)
        anchor = name == "Selected student"
        if anchor:
            target = float((scores >= saved).mean())
        cutoff, curve = sweep(scores, saved, target, anchor)
        recall = float((scores >= cutoff).mean())
        cutoffs = {"saved": saved, "matched": cutoff}
        result = {
            "checkpoint": path,
            "cutoffs": cutoffs,
            "target_validation_recall": target,
            "achieved_validation_recall": recall,
            "validation_multi_links": len(scores),
            "validation_curve_cutoff_recall": curve,
            "candide": replay(model, tok, cases, cutoffs),
        }
        for split, rows in [
            ("original", test),
            ("joined_triples", list(joined_rows(test))),
        ]:
            result[split] = evaluate(model, tok, rows, cutoff, cfg.train.batch_size)
            m = result[split]["overall"]
            exact = m["exact_partner_set"]
            fp = (
                m["counts"].get("cross_false_links", 0)
                if split == "joined_triples"
                else "—"
            )
            lines.append(
                f"| {name} | {split} | {cutoff:.6g} | {percent(recall)} | {percent(m['multi_link_recall'])} | {percent(exact['source_multi'])} | {percent(exact['target_multi'])} | {fp} |"
            )
        report[name] = result
        del model
    lines += [
        "",
        "## Multi-partner set failures at matched cutoffs",
        "",
        "| Checkpoint | Split | Endpoint | Eligible words | Missing only | Extra only | Both |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for name, result in report.items():
        for split in ("original", "joined_triples"):
            counts = result[split]["overall"]["counts"]
            for side in ("source", "target"):
                cells = [
                    str(counts.get(f"{side}_multi_{k}", 0))
                    for k in ("words", "missing_only", "extra_only", "both")
                ]
                lines.append("| " + " | ".join([name, split, side, *cells]) + " |")
    lines += [
        "",
        "## Candide merged passage, forward direction",
        "",
        "| Checkpoint | Pair | Expected | Score | Saved cutoff hit | Matched cutoff hit |",
        "|---|---|---|---:|---|---|",
    ]
    for name, result in report.items():
        for probe in result["candide"]:
            if (
                probe["layout"] == "merged"
                and not probe["reverse"]
                and (probe["expected"] or any(probe["decisions"].values()))
            ):
                lines.append(
                    f"| {name} | {probe['source']} → {probe['target']} | {probe['expected']} | {probe['probability']:.4f} | {probe['decisions']['saved']} | {probe['decisions']['matched']} |"
                )
    (out / "analysis.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:13]))
    print(f"Full report: {out / 'report.md'}")


if __name__ == "__main__":
    main()
