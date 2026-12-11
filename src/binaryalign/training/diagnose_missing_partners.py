"""Trace omitted gold partners that the selected student recovered exactly."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from binaryalign.tokenization import BinaryAlignTokenizer

from .evaluate_partner_count import joined_rows
from .partner_count import annotated_rows, batch_inputs, load_model
from .student import gold_targets
from .sweep_eval import pair_key


def restore(arm, cfg, tok, device):
    state = torch.load(
        arm["checkpoint"], weights_only=True, map_location="cpu", mmap=True
    )
    return load_model(state, cfg.model.backbone, tok).to(device).eval()


def ranked(scores, index):
    # Equal logits share their best rank. Also record ties at the gold boundary.
    return 1 + int((scores > scores[index]).sum())


def inspect_word(
    words, partners, i, selected, base, final, count_logits, gold, cutoff, stats
):
    degree = int(gold.sum())
    stats["eligible"] += 1
    selected_exact = torch.equal(selected, gold)
    keep = final.sigmoid() >= cutoff
    exact = torch.equal(keep, gold)
    stats["selected_exact"] += int(selected_exact)
    stats["partner_exact"] += int(exact)
    stats["gained_exact"] += int(exact and not selected_exact)
    predicted = int(count_logits.argmax())
    under = predicted < min(degree, 3)
    stats["all_under"] += int(under)
    if not selected_exact or exact:
        return None
    missed = (gold & ~keep).nonzero().flatten().tolist()
    if not missed:
        stats["extra_only_regressions"] += 1
        return None
    stats["regressions_with_misses"] += 1
    stats["regressed_under"] += int(under)
    negatives = (~gold).nonzero().flatten().tolist()
    competitor = max(negatives, key=lambda j: float(final[j])) if negatives else None
    separation = (
        float(final[gold].min() - final[competitor]) if competitor is not None else None
    )
    stats["fully_separated"] += int(separation is None or separation > 0)
    stats["boundary_ties"] += int(separation == 0)
    edges = []
    for j in missed:
        base_hit = bool(base[j].sigmoid() >= cutoff)
        stats["missed_edges"] += 1
        stats["residual_flipped"] += int(base_hit)
        edges.append(
            {
                "partner_index": j,
                "word": partners[j],
                "base_rank": ranked(base, j),
                "final_rank": ranked(final, j),
                "base_logit": float(base[j]),
                "delta": float(final[j] - base[j]),
                "final_logit": float(final[j]),
                "probability": float(final[j].sigmoid()),
                "base_hit": base_hit,
            }
        )
    return {
        "word_index": i,
        "word": words[i],
        "gold_degree": degree,
        "predicted_count_bin": predicted,
        "count_probabilities": count_logits.softmax(-1).tolist(),
        "cutoff": cutoff,
        "gold_indices": gold.nonzero().flatten().tolist(),
        "predicted_indices": keep.nonzero().flatten().tolist(),
        "best_negative_index": competitor,
        "weakest_gold_minus_best_negative": separation,
        "missing": edges,
    }


@torch.inference_mode()
def diagnose(cfg, arms, sets, output, operating_point):
    tok = BinaryAlignTokenizer(cfg.model.backbone, cfg.model.max_length)
    device = cfg.run.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    baseline, partner = (arms[k] for k in ("Selected student", "Partner-count student"))
    cutoff = partner["cutoffs"][operating_point]

    def batches(rows):
        return DataLoader(rows, batch_size=cfg.train.batch_size, collate_fn=list)

    model = restore(baseline, cfg, tok, device)
    hits = {}
    for split, rows in sets.items():
        hits[split] = []
        for batch in batches(rows):
            z, mask = model(*batch_inputs(tok, batch, device))
            hits[split].append(
                ((z.sigmoid() >= baseline["cutoffs"][operating_point]) & mask).cpu()
            )
    del model
    model = restore(partner, cfg, tok, device)
    totals = defaultdict(Counter)
    with (output / "examples.jsonl").open("w", encoding="utf8") as stream:
        for split, rows in sets.items():
            ordinal = 0
            for batch, selected in zip(batches(rows), hits[split], strict=True):
                final, visible, src, tgt, base = [
                    x.cpu()
                    for x in model.score_components(*batch_inputs(tok, batch, device))
                ]
                labels = gold_targets(batch, final.shape, "ignore", "cpu")
                for b, row in enumerate(batch):
                    for side, words, partners, y, v, s, a, z, c in (
                        (
                            "source",
                            row["src_words"],
                            row["tgt_words"],
                            labels[b],
                            visible[b],
                            selected[b],
                            base[b],
                            final[b],
                            src[b],
                        ),
                        (
                            "target",
                            row["tgt_words"],
                            row["src_words"],
                            labels[b].T,
                            visible[b].T,
                            selected[b].T,
                            base[b].T,
                            final[b].T,
                            tgt[b],
                        ),
                    ):
                        eligible = ((v & (y >= 0)).sum(-1) == len(partners)) & (
                            (v & (y == 1)).sum(-1) >= 2
                        )
                        for i in eligible.nonzero().flatten().tolist():
                            sl = slice(0, len(partners))
                            example = inspect_word(
                                words,
                                partners,
                                i,
                                s[i, sl],
                                a[i, sl],
                                z[i, sl],
                                c[i],
                                y[i, sl] == 1,
                                cutoff,
                                totals[split, side],
                            )
                            if example:
                                stream.write(
                                    json.dumps(
                                        dict(
                                            split=split,
                                            case_index=ordinal,
                                            side=side,
                                            direction=row["direction"],
                                            words=words,
                                            partners=partners,
                                            **example,
                                        ),
                                        ensure_ascii=False,
                                    )
                                    + "\n"
                                )
                    ordinal += 1
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument(
        "--operating-point", choices=["matched", "saved"], default="matched"
    )
    args = parser.parse_args()
    cfg = OmegaConf.load(args.run / "partner_count/training/config.yml")
    arms = json.loads((args.run / "checkpoint-analysis/analysis.json").read_text(encoding="utf-8"))
    excluded = {
        pair_key(row)
        for path in (cfg.data.train_manifest, cfg.data.valid_manifest)
        for row in annotated_rows(path, False)
    }
    rows = [
        r
        for r in annotated_rows(cfg.data.test_manifest, cfg.data.add_reverse)
        if pair_key(r) not in excluded
    ]
    if not rows:
        raise ValueError("No eligible test pairs")
    out = args.run / f"missing-partners-{args.operating_point}"
    out.mkdir(exist_ok=True)
    totals = diagnose(
        cfg,
        arms,
        {"original": rows, "joined_triples": list(joined_rows(rows))},
        out,
        args.operating_point,
    )
    lines = [
        "# Missing-partner diagnosis",
        f"Operating point: {args.operating_point}. A regression is a previously exact multi-partner word with an incorrect final set.",
        "",
        "| Split / endpoint | Eligible | Selected exact | Partner exact | Gained exact | Extra-only regressions | Regressions with misses |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for (split, side), c in totals.items():
        lines.append(
            "| "
            + " | ".join(
                [
                    f"{split} / {side}",
                    *[
                        str(c[k])
                        for k in (
                            "eligible",
                            "selected_exact",
                            "partner_exact",
                            "gained_exact",
                            "extra_only_regressions",
                            "regressions_with_misses",
                        )
                    ],
                ]
            )
            + " |"
        )
    lines += [
        "",
        "| Split / endpoint | Under-counted / all eligible | Under-counted / regressions with misses | Gold fully separated / regressions with misses | Boundary ties | Residual flipped / missed links |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for (split, side), c in totals.items():
        lines.append(
            f"| {split} / {side} | {c['all_under']}/{c['eligible']} | {c['regressed_under']}/{c['regressions_with_misses']} | {c['fully_separated']}/{c['regressions_with_misses']} | {c['boundary_ties']} | {c['residual_flipped']}/{c['missed_edges']} |"
        )
    lines += [
        "",
        "Count bins are 0, 1, 2, 3+. Full separation means every sure partner outranks every false candidate before thresholding the final scores.",
        "A flipped link cleared the same cutoff using the fine-tuned model’s base logits and fell below it after the learned residual.",
        "Under-counting is an association. The residual also uses competitor gaps and the other endpoint’s count distribution.",
    ]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "summary.json").write_text(
        json.dumps(
            {f"{split}/{side}": dict(c) for (split, side), c in totals.items()},
            indent=2,
        )
        + "\n", encoding="utf-8"
    )
    print("\n".join(lines), flush=True)
    print(f"Report and per-word traces: {out}")


if __name__ == "__main__":
    main()
