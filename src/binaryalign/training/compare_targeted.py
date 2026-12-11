"""Train targeted alignment ablations, then compare paired predictions on held-out data."""

import argparse
import json
import tempfile
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from binaryalign.tokenization import BinaryAlignTokenizer

from .analyze_partner_count import multi_scores, sweep
from .evaluate_partner_count import accumulate_metrics, joined_rows, summarize
from .partner_count import (
    annotated_rows,
    batch_inputs,
    count_targets,
    load_model,
    train_partner_count,
)
from .student import gold_targets
from .sweep_eval import pair_key


def transitions(c, hit, baseline, gold, visible, batch):
    sure = (gold == 1) & visible
    c["missed_sure_recovered"] += int((hit & ~baseline & sure).sum())
    c["previous_sure_lost"] += int((~hit & baseline & sure).sum())
    c["previously_missed_sure"] += int((~baseline & sure).sum())
    c["new_false_links"] += int((hit & ~baseline & (gold == 0) & visible).sum())
    c["removed_false_links"] += int((~hit & baseline & (gold == 0) & visible).sum())
    for side, y, m, h, b, key in (
        ("src", gold, visible, hit, baseline, "tgt_words"),
        ("tgt", gold.mT, visible.mT, hit.mT, baseline.mT, "src_words"),
    ):
        degree, complete = count_targets(batch, y, m, key)
        eligible = complete & (degree >= 2)
        truth = (y == 1) & m
        old = (b == truth).all(-1)
        new = (h == truth).all(-1)
        c[f"{side}_exact_broken"] += int((eligible & old & ~new).sum())
        c[f"{side}_exact_gained"] += int((eligible & ~old & new).sum())


@torch.inference_mode()
def assess(cfg, paths, sets, valid):
    device = cfg.run.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = BinaryAlignTokenizer(cfg.model.backbone, cfg.model.max_length)
    results = {}
    baseline_hits = defaultdict(list)
    for name, path in paths.items():
        print(f"Evaluating {name}", flush=True)
        state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        model = load_model(state, cfg.model.backbone, tok).to(device).eval()
        epoch = state.get("epoch")
        validation_f1 = state.get("validation_f1")
        saved = float(state["threshold"])
        del state
        scores = multi_scores(model, tok, valid, cfg.train.batch_size)
        anchor = name == "selected"
        if anchor:
            target = float((scores >= saved).mean())
        matched, _ = sweep(scores, saved, target, anchor)
        result = {
            "checkpoint": str(path),
            "cutoffs": {"saved": saved, "matched": matched},
            "epoch": epoch,
            "validation_f1": validation_f1,
            "target_recall": target,
            "validation_recall": float((scores >= matched).mean()),
        }
        for split, rows in sets.items():
            totals = {op: defaultdict(Counter) for op in result["cutoffs"]}
            paired = {op: Counter() for op in totals}
            for index, batch in enumerate(
                DataLoader(rows, batch_size=cfg.train.batch_size, collate_fn=list)
            ):
                logits, mask = model(*batch_inputs(tok, batch, device))
                labels = gold_targets(batch, logits.shape, "ignore", "cpu")
                mask = mask.cpu()
                logits = logits.cpu()
                prob = logits.sigmoid()
                for op, cutoff in result["cutoffs"].items():
                    hit = (prob >= cutoff) & mask & (labels >= 0)
                    if anchor and op == "saved":
                        baseline_hits[split].append(hit)
                    transitions(
                        paired[op],
                        hit,
                        baseline_hits[split][index],
                        labels,
                        mask,
                        batch,
                    )
                    accumulate_metrics(
                        totals[op], batch, logits, mask, labels, cutoff, (None, None)
                    )
            result[split] = {
                op: {
                    "overall": summarize(sum(groups.values(), Counter())),
                    "paired": dict(paired[op]),
                    "directions": {k: summarize(v) for k, v in groups.items()},
                }
                for op, groups in totals.items()
            }
        results[name] = result
        del model
    return results


def evaluation_splits(cfg, natural_test):
    seen = {pair_key(r) for r in annotated_rows(cfg.data.train_manifest, False)}
    if cfg.data.get("extra_train_manifest"):
        extra = list(annotated_rows(cfg.data.get("extra_train_manifest"), False))
        if not extra:
            raise ValueError("No gold natural training rows")
        seen.update(pair_key(r) for r in extra)

    def filtered(path):
        return [
            r
            for r in annotated_rows(path, cfg.data.add_reverse)
            if pair_key(r) not in seen
        ]

    valid = filtered(cfg.data.valid_manifest)
    seen.update(pair_key(r) for r in valid)
    test = filtered(cfg.data.test_manifest)
    sets = {"original": test, "joined": list(joined_rows(test))}
    if natural_test:
        seen.update(pair_key(r) for r in test)
        sets["natural"] = filtered(natural_test)
    if not valid or not all(sets.values()):
        raise ValueError("An overlap-filtered validation or evaluation split is empty")
    return sets, valid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run", type=Path, help="Existing comparison run with comparison.json"
    )
    parser.add_argument(
        "--natural-test",
        type=Path,
        help="Fresh annotated passage manifest with gold shards",
    )
    parser.add_argument(
        "--natural-train",
        type=Path,
        help="Additional gold multi-clause training manifest, shared across new arms",
    )
    parser.add_argument("--epochs", type=int)
    args = parser.parse_args()
    cfg = OmegaConf.load(args.run / "partner_count/training/config.yml")
    selected = json.loads((args.run / "comparison.json").read_text(encoding="utf-8"))[
        "Selected student"
    ]["checkpoint"]
    cfg.run.student_checkpoint = selected
    if args.epochs is not None:
        cfg.train.epochs = args.epochs
    if args.natural_train:
        cfg.data.extra_train_manifest = str(args.natural_train)
    sets, valid = evaluation_splits(cfg, args.natural_test)
    output = Path(tempfile.mkdtemp(prefix="targeted-", dir=args.run))
    print(f"Output: {output}", flush=True)
    paths = {"selected": selected}
    for name, aware, rank, aux in [
        ("continued", False, False, False),
        ("targeted", False, False, False),
        ("targeted_rank", False, True, False),
        ("word_aware", True, False, False),
        ("word_aware_counts", True, False, True),
    ]:
        arm = deepcopy(cfg)
        arm.model.architecture = "word_aware_student" if aware else "word_pair_student"
        arm.run.update(name=name, runs_dir=str(output), resume=None)
        arm.train.update(
            best_weights_only=True,
            targeted=name != "continued",
            mine_weight=0.5,
            auxiliary_counts=aux,
            freeze_base=False,
            rank_weight=cfg.train.rank_weight if rank else 0.0,
        )
        print(f"Training {name}", flush=True)
        train_partner_count(arm, control=name == "continued")
        paths[name] = output / name / "training/checkpoints/best.ckpt"
    results = assess(cfg, paths, sets, valid)
    write_report(
        results,
        sets,
        output,
        [
            ("targeted", "continued"),
            ("targeted_rank", "targeted"),
            ("word_aware", "targeted"),
            ("word_aware_counts", "word_aware"),
        ],
    )


def write_report(results, sets, output, contrasts):
    (output / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Targeted training comparison",
        "",
        "Each arm starts from the selected checkpoint. Paired changes use the shipped baseline on the same examples. Exact-set transitions count eligible multi-partner words.",
    ]
    for split in sets:
        for op in ("saved", "matched"):
            lines.extend(
                [
                    "",
                    f"## {split} · {op} cutoff",
                    "",
                    "| Arm | Cutoff | Link F1 | Precision | Recall | Multi recall | Source exact | Target exact | Cross-block FP | Sure links recovered / lost | False links added / removed | Source sets gained / broken | Target sets gained / broken |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for name, r in results.items():
                m = r[split][op]["overall"]
                c = r[split][op]["paired"]
                rates = [
                    m["f1"],
                    m["precision"],
                    m["recall"],
                    m["multi_link_recall"],
                    m["exact_partner_set"]["source_multi"],
                    m["exact_partner_set"]["target_multi"],
                ]
                cells = [
                    name,
                    f"{r['cutoffs'][op]:.5g}",
                    *["—" if x is None else f"{x:.2%}" for x in rates],
                    str(m["counts"].get("cross_false_links", 0))
                    if split == "joined"
                    else "—",
                    f"{c['missed_sure_recovered']} / {c['previous_sure_lost']}",
                    f"{c['new_false_links']} / {c['removed_false_links']}",
                    f"{c['src_exact_gained']} / {c['src_exact_broken']}",
                    f"{c['tgt_exact_gained']} / {c['tgt_exact_broken']}",
                ]
                lines.append("| " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "## Ablation effects at validation-matched recall",
            "",
            "Positive percentage-point changes improve exact recovery; negative cross-block changes remove false links.",
            "",
            "| Comparison | Original source exact Δ (pp) | Original target exact Δ (pp) | Joined false links Δ |",
            "|---|---:|---:|---:|",
        ]
    )
    for treatment, control in contrasts:
        effects = []
        for side in ("source_multi", "target_multi"):
            values = [
                results[k]["original"]["matched"]["overall"]["exact_partner_set"][side]
                for k in (treatment, control)
            ]
            effects.append(
                "—" if None in values else f"{100 * (values[0] - values[1]):+.2f}"
            )
        false_links = [
            results[k]["joined"]["matched"]["overall"]["counts"].get(
                "cross_false_links", 0
            )
            for k in (treatment, control)
        ]
        lines.append(
            "| "
            + " | ".join(
                [
                    f"{treatment} vs {control}",
                    *effects,
                    f"{false_links[0] - false_links[1]:+d}",
                ]
            )
            + " |"
        )
    try:
        import matplotlib
    except ImportError:
        print("Install matplotlib to generate the optional comparison plot.")
    else:
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), sharey=True)
        names = list(results)
        for ax, side in zip(axes[:2], ("source_multi", "target_multi")):
            ratios = [
                results[k]["original"]["matched"]["overall"]["exact_partner_set"][side]
                for k in names
            ]
            ax.barh(
                names,
                [100 * r if r is not None else float("nan") for r in ratios],
                color="#12786f",
            )
            ax.set_xlabel("Eligible words recovered exactly (%) ↑")
            ax.set_title("Original · " + side.split("_")[0])
        axes[2].barh(
            names,
            [
                results[k]["joined"]["matched"]["overall"]["counts"].get(
                    "cross_false_links", 0
                )
                for k in names
            ],
            color="#a45737",
        )
        axes[2].set_title("Joined triples")
        axes[2].set_xlabel("Cross-block false links (count) ↓")
        axes[0].invert_yaxis()
        fig.suptitle("Checkpoint comparison at validation-matched multi-partner recall")
        fig.tight_layout()
        fig.savefig(output / "comparison.png", dpi=160)
        plt.close(fig)
        lines.extend(["", "![Matched-cutoff comparison](comparison.png)"])
    report = "\n".join(lines)
    (output / "report.md").write_text(report + "\n", encoding="utf8")
    print(report)
    print(f"Results: {output}")


if __name__ == "__main__":
    main()
