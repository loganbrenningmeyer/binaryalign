"""Fine-tune matched student arms and compare their validation winners on held-out data."""

import argparse
import json
import tempfile
from copy import deepcopy
from pathlib import Path

import torch
from omegaconf import OmegaConf

from .evaluate_partner_count import evaluate_checkpoints
from .partner_count import train_partner_count


def best_epoch(folder):
    candidates = []
    for path in folder.glob("student-epoch-*.ckpt"):
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        candidates.append((state["validation_f1"], -state["epoch"], path))
    return max(candidates)[2]


def run(cfg, output):
    selected = {"Selected student": str(cfg.run.student_checkpoint)}
    for name, control in (
        ("Continued student", True),
        ("Partner-count student", False),
    ):
        arm = deepcopy(cfg)
        arm.run.update(
            runs_dir=str(output),
            name="control" if control else "partner_count",
            resume=None,
        )
        if control:
            arm.model.architecture = "word_pair_student"
        print(f"Fine-tuning {name} from {cfg.run.student_checkpoint}", flush=True)
        train_partner_count(arm, control=control)
        folder = output / arm.run.name / "training/checkpoints"
        selected[name] = str(best_epoch(folder))
    reports = evaluate_checkpoints(
        cfg,
        selected.values(),
        cfg.data.test_manifest,
        True,
        exclude_manifests=[cfg.data.valid_manifest],
    )
    comparison = {
        name: {"checkpoint": path, **reports[path]} for name, path in selected.items()
    }
    (output / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Partner-count comparison",
        "",
        (
            "Each trained arm uses its highest validation link F1 epoch and validation cutoff. "
            "The selected student uses its shipped cutoff."
        ),
        "",
    ]
    for split in ("original", "joined_triples"):
        lines.extend(
            [
                f"## {split.replace('_', ' ').title()}",
                "",
                "| Metric | Selected | Continued | Partner-count | Δ vs selected | Δ vs continued |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        metrics = {
            "Link F1": ("f1",),
            "Precision": ("precision",),
            "Recall": ("recall",),
            "Source multi-partner exact": ("exact_partner_set", "source_multi"),
            "Target multi-partner exact": ("exact_partner_set", "target_multi"),
            "Multi-partner link recall": ("multi_link_recall",),
        }
        if split == "joined_triples":
            metrics["Cross-block false links ↓"] = ("counts", "cross_false_links")
        for label, keys in metrics.items():
            vals = []
            count = keys[0] == "counts"
            for report in comparison.values():
                overall = report[split]["overall"]
                value = overall
                for key in keys:
                    value = value.get(key)
                    if value is None:
                        break
                if count and value is None and overall["counts"].get("pairs", 0):
                    value = 0
                vals.append(value)
            cells = [
                ("—" if v is None else str(v) if count else f"{100 * v:.2f}%")
                for v in vals
            ]
            for baseline in vals[:2]:
                if baseline is None or vals[2] is None:
                    cells.append("—")
                else:
                    d = vals[2] - baseline
                    cells.append(f"{d:+d}" if count else f"{d * 100:+.2f} pp")
            lines.append("| " + " | ".join([label, *cells]) + " |")
        lines.append("")
    for name, path in selected.items():
        lines.append(f"- {name}: `{path}` (cutoff {reports[path]['threshold']})")
    summary = "\n".join(lines)
    (output / "report.md").write_text(summary + "\n", encoding="utf-8")
    print(summary)
    print(f"Results: {output.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/partner_count.yml")
    parser.add_argument("--checkpoint", help="Selected word-pair student checkpoint")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--output", type=Path, help="New experiment directory")
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)
    if args.checkpoint:
        cfg.run.student_checkpoint = args.checkpoint
    if args.epochs is not None:
        cfg.train.epochs = args.epochs
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
        output = args.output
    else:
        root = Path(cfg.run.runs_dir) / "partner-count-comparisons"
        root.mkdir(parents=True, exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix="run-", dir=root))
    print(f"Experiment directory: {output.resolve()}", flush=True)
    run(cfg, output)


if __name__ == "__main__":
    main()
