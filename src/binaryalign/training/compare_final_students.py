"""Compare the two selected students on held-out pairs at frozen cutoffs."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from binaryalign.models import BinaryAlignClassifier, BinaryAlignModel, WordPairStudent
from binaryalign.models.student import checkpoint_backbone
from binaryalign.tokenization import BinaryAlignTokenizer
from binaryalign.training.student import gold_targets
from binaryalign.training.student_sweep import (
    load_checkpoint,
    save_json,
    write_report_text,
)
from binaryalign.training.sweep_eval import manifest_rows, pair_key, probabilities


def held_out_pairs(manifest, exclusions):
    # -- Compare in either orientation against training and model-selection data.
    seen = {pair_key(row) for path in exclusions for _, row in manifest_rows(path)}
    retained = set()
    groups = defaultdict(list)
    audit = defaultdict(Counter)
    for shard, row in manifest_rows(manifest):
        langs = (shard["src_lang"], shard["tgt_lang"])
        counts = audit["-".join(langs)]
        key = pair_key(row)
        if key in seen:
            counts["overlap"] += 1
        elif key in retained:
            counts["duplicate"] += 1
        else:
            retained.add(key)
            counts["retained"] += 1
            # -- Group opposite stored orientations together for the macro average.
            if langs != tuple(sorted(langs)):
                langs = langs[::-1]
                row = reverse_pair(row)
            groups[langs].append(row)

    if not groups:
        raise ValueError("No held-out pairs remain after overlap filtering.")
    return groups, audit


def reverse_pair(row):
    return {
        "src_words": row["tgt_words"],
        "tgt_words": row["src_words"],
        "alignment": [(j, i) for i, j in row["alignment"]],
        "possible_alignment": [(j, i) for i, j in row.get("possible_alignment", [])],
    }


def score_checkpoint(path, cutoff, groups, config, tokenizer, device, teacher=False):
    backbone = checkpoint_backbone(config.model.backbone, tokenizer.vocab_size)
    if teacher:
        model = BinaryAlignModel(
            backbone, BinaryAlignClassifier(backbone.config.hidden_size)
        )
    else:
        model = WordPairStudent(backbone, config.model.projection_dim)
    model.load_state_dict(load_checkpoint(path)["model"])
    model.to(device).eval()

    # -- Keep sentence-level counts so both models can be compared on paired draws.
    counts = {}
    for langs, pairs in groups.items():
        values = np.zeros((len(pairs), 2, 3), dtype=np.int64)
        for i, pair in enumerate(pairs):
            for side, row in enumerate((pair, reverse_pair(pair))):
                scores = probabilities(model, tokenizer, row)
                labels = gold_targets(
                    [row], (1, *scores.shape), config.data.possible_links, "cpu"
                )[0].numpy()
                predicted = (scores >= cutoff) & (labels >= 0)
                gold = labels == 1
                values[i, side] = (
                    np.sum(predicted & gold),
                    predicted.sum(),
                    gold.sum(),
                )
        counts[langs] = values
    return counts


def f1(counts):
    hits, predicted, gold = np.moveaxis(counts, -1, 0)
    return 2 * hits / np.maximum(1, predicted + gold)


def paired_interval(direct, distilled):
    # -- Resample sentence pairs within languages. Both directions stay together.
    rng = np.random.default_rng(17)
    draws = np.zeros(2000)
    for langs, first in direct.items():
        for start in range(0, len(draws), 50):
            idx = rng.integers(len(first), size=(50, len(first)))
            delta = f1(distilled[langs][idx].sum(axis=1)) - f1(first[idx].sum(axis=1))
            draws[start : start + 50] += delta.mean(axis=1)
    return np.quantile(draws / len(direct), [0.025, 0.975]).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--test-manifest", type=Path, default="datasets/prepared/test/manifest.json"
    )
    parser.add_argument("--output", type=Path, default="runs/final-student-comparison")
    parser.add_argument("--skip-teacher", action="store_true")
    args = parser.parse_args()

    config = OmegaConf.load("configs/student.yml")
    exclusions = [
        config.data.train_manifest,
        config.data.valid_manifest,
        "datasets/prepared/train/manifest.json",
        "datasets/prepared/valid/manifest.json",
    ]
    groups, audit = held_out_pairs(args.test_manifest, exclusions)
    candidates = {
        "B": (
            "runs/student-2x2/B-pretrained-expanded/training/checkpoints/student-epoch-9.ckpt",
            0.675,
        ),
        "Distilled": (
            "runs/expanded-student-sweep/weight-0.25/training/checkpoints/student-epoch-3.ckpt",
            0.725,
        ),
    }
    if not args.skip_teacher:
        candidates["Original teacher"] = (config.run.teacher_checkpoint, 0.575)
    for path, _ in candidates.values():
        if not Path(path).is_file():
            raise FileNotFoundError(path)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = BinaryAlignTokenizer(config.model.backbone, config.model.max_length)
    counts, results = {}, {}
    for name, (path, cutoff) in candidates.items():
        print(f"Scoring {name} on {device} ...", flush=True)
        counts[name] = score_checkpoint(
            path,
            cutoff,
            groups,
            config,
            tokenizer,
            device,
            teacher=name == "Original teacher",
        )
        directions = {}
        for langs, values in counts[name].items():
            forward, reverse = f1(values.sum(axis=0))
            directions["-".join(langs)] = float(forward)
            directions["-".join(langs[::-1])] = float(reverse)
        results[name] = {
            "path": path,
            "cutoff": cutoff,
            "directions": directions,
            "macro_f1": float(np.mean(list(directions.values()))),
        }

    delta = results["Distilled"]["macro_f1"] - results["B"]["macro_f1"]
    low, high = paired_interval(counts["B"], counts["Distilled"])
    if low > 0:
        decision = "Use the distilled student for the evaluated language mix."
    elif high < 0:
        decision = "Use student B for the evaluated language mix."
    else:
        decision = "The held-out pairs do not clearly distinguish the students. Keep the validation winner (distilled) as the default."

    args.output.mkdir(parents=True, exist_ok=True)
    save_json(
        args.output / "results.json",
        {
            "test_manifest": str(args.test_manifest),
            "excluded_manifests": exclusions,
            "audit": audit,
            "models": results,
            "difference": delta,
            "paired_95_interval": [low, high],
            "decision": decision,
        },
    )
    lines = [
        "# Final student comparison",
        "",
        decision,
        "",
        (
            f"Distilled minus B: {100 * delta:+.2f} F1 points "
            f"(paired bootstrap 95% interval {100 * low:+.2f} to {100 * high:+.2f})."
        ),
        "",
        "| Model | Fixed cutoff | Macro F1 |",
        "|---|---:|---:|",
    ]
    for name, result in results.items():
        lines.append(f"| {name} | {result['cutoff']} | {result['macro_f1']:.4f} |")
    lines += [
        "",
        "| Direction | " + " | ".join(results) + " |",
        "|---|" + "---:|" * len(results),
    ]
    for direction in sorted(results["B"]["directions"]):
        scores = [f"{r['directions'][direction]:.4f}" for r in results.values()]
        lines.append(f"| {direction} | " + " | ".join(scores) + " |")
    lines += [
        "",
        "| Stored direction | Retained pairs | Train/validation overlap | Duplicate |",
        "|---|---:|---:|---:|",
    ]
    for direction, c in sorted(audit.items()):
        lines.append(
            f"| {direction} | {c['retained']} | {c['overlap']} | {c['duplicate']} |"
        )
    write_report_text(args.output, lines)


if __name__ == "__main__":
    main()
