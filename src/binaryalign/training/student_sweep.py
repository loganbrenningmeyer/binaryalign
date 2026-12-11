"""Sequential all_langs distillation sweep, validation report and latency benchmark."""

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
from pathlib import Path
from uuid import uuid4

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import wandb
from filelock import FileLock
from omegaconf import OmegaConf

from binaryalign.models import BinaryAlignClassifier, BinaryAlignModel, WordPairStudent
from binaryalign.models.student import checkpoint_backbone
from binaryalign.tokenization import BinaryAlignTokenizer
from binaryalign.training.student import train_student
from binaryalign.training.sweep_eval import (
    benchmark,
    benchmark_pages,
    evaluate,
    validation_rows,
)


WEIGHTS = (0, 0.25, 0.5, 0.75)


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def save_json(path, values):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(values, indent=2), encoding="utf8")
    temp.replace(path)


def write_report_text(folder, lines):
    text = "\n".join(lines)
    (folder / "report.md").write_text(text + "\n", encoding="utf-8")

    # -- Preserve the full report on disk even when WSL stdout is ASCII.
    encoding = sys.stdout.encoding or "utf-8"
    print(text.encode(encoding, errors="backslashreplace").decode(encoding))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def experiment_id(config, output, project, entity):
    # -- Refuse to combine old epoch checkpoints with a different teacher or split.
    digest = hashlib.sha256()
    digest.update(OmegaConf.to_yaml(config, resolve=True).encode())
    digest.update(json.dumps([project, entity, WEIGHTS]).encode())
    paths = [Path(config.run.teacher_checkpoint)]
    for manifest in (config.data.train_manifest, config.data.valid_manifest):
        path = Path(manifest)
        paths.append(path)
        paths.extend(
            path.parent / shard["rel_path"]
            for shard in json.loads(path.read_text(encoding="utf-8"))["data"]
        )
    for path in paths:
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 << 20), b""):
                digest.update(block)

    for manifest in config.data.get("extra_train_manifests", []):
        path = Path(manifest)
        digest.update(path.read_bytes())
        shards = {entry["rel_path"] for entry in json.loads(path.read_text(encoding="utf-8"))["data"]}
        for shard in sorted(shards):
            digest.update((path.parent / shard).read_bytes())

    identity = output / "experiment.json"
    if identity.exists():
        saved = json.loads(identity.read_text(encoding="utf-8"))
        if saved["fingerprint"] != digest.hexdigest():
            raise ValueError(
                "Inputs changed. Choose a new --output directory for this sweep."
            )
        return saved["id"]
    group = "student-" + uuid4().hex[:12]
    save_json(identity, {"id": group, "fingerprint": digest.hexdigest()})
    return group


def checkpoints(config):
    folder = Path(config.run.runs_dir) / config.run.name / "training/checkpoints"
    return sorted(
        folder.glob("student-epoch-*.ckpt"), key=lambda p: int(p.stem.split("-")[-1])
    )


def train_weight(config, weight, rows, tracking):
    config.run.name = f"weight-{weight:.2f}"
    config.train.teacher_weight = weight
    saved = checkpoints(config)
    config.run.resume = str(saved[-1]) if saved else None
    if len(saved) < config.train.epochs:
        with wandb.init(
            **tracking,
            id=f"{tracking['group']}-{int(weight * 100)}",
            name=config.run.name,
            resume="allow",
            job_type="training",
            config=OmegaConf.to_container(config, resolve=True),
            allow_val_change=True,
        ) as run:

            def score(model, tokenizer):
                return evaluate(
                    model,
                    tokenizer,
                    rows,
                    config.train.thresholds,
                    config.data.possible_links,
                )

            def log(metrics, step):
                run.log(dict(metrics, optimizer_step=step))

            train_student(config, evaluate_epoch=score, log_metrics=log)

    results = []
    for path in checkpoints(config):
        state = load_checkpoint(path)
        results.append(
            dict(
                weight=weight,
                epoch=state["epoch"],
                path=str(path),
                loss=state["train_loss"],
                **state["evaluation"],
            )
        )
    return results


def plot_results(output, candidates, winner, teacher, timings):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
    ax, cutoff_ax, direction_ax, speed_ax = axes.flat
    for weight in WEIGHTS:
        runs = [r for r in candidates if r["weight"] == weight]
        ax.plot(
            [r["epoch"] for r in runs],
            [r["macro_f1"] for r in runs],
            "o-",
            label=str(weight),
        )
    ax.axhline(teacher["macro_f1"], linestyle="--", color="gray", label="Teacher")
    ax.scatter(
        winner["epoch"], winner["macro_f1"], marker="*", s=160, color="black", zorder=4
    )
    ax.set(title="Checkpoint selection", xlabel="Epoch", ylabel="Filtered macro F1")
    ax.set_xticks(sorted({r["epoch"] for r in candidates}))
    ax.legend(title="Teacher weight", fontsize=8)

    directions = sorted(winner["directions"]["filtered"])
    for name, result in (("Student", winner), ("Teacher", teacher)):
        cutoff_ax.plot(result["cutoffs"], result["macro_curve"], label=name)
        cutoff_ax.scatter(result["cutoff"], result["macro_f1"])
        idx = result["cutoffs"].index(result["cutoff"])
        positions = np.arange(len(directions)) + (-0.10 if name == "Student" else 0.10)
        direction_ax.plot(
            positions,
            [result["directions"]["filtered"][d][idx] for d in directions],
            "o",
            label=name,
        )
    cutoff_ax.set(
        title="Global cutoff selection",
        xlabel="Link cutoff",
        ylabel="Filtered macro F1",
    )
    direction_ax.set(
        title="Quality at each model’s selected cutoff", ylabel="Word-link F1"
    )
    direction_ax.set_xticks(range(len(directions)), directions)
    direction_ax.tick_params(axis="x", rotation=65)
    cutoff_ax.legend()
    direction_ax.legend()

    labels = [f"{r['device']}\n{r['model']}" for r in timings]
    speed_ax.bar(labels, [r["median_s"] for r in timings])
    speed_ax.set(
        title="Warm English–French page workload", ylabel="Median seconds per page"
    )
    fig.savefig(output / "comparison.png", dpi=160)
    plt.close(fig)


def analyze(config, candidates, rows, output, tracking, repeats):
    winner = max(candidates, key=lambda r: (r["macro_f1"], -r["epoch"], -r["weight"]))
    tokenizer = BinaryAlignTokenizer(config.model.backbone, config.model.max_length)

    def backbone():
        return checkpoint_backbone(config.model.backbone, tokenizer.vocab_size)

    encoder = backbone()
    teacher = BinaryAlignModel(
        encoder, BinaryAlignClassifier(encoder.config.hidden_size)
    )
    teacher.load_state_dict(load_checkpoint(config.run.teacher_checkpoint)["model"])
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    baseline = evaluate(
        teacher.to(devices[-1]),
        tokenizer,
        rows,
        config.train.thresholds,
        config.data.possible_links,
    )
    student = WordPairStudent(backbone(), config.model.projection_dim)
    student.load_state_dict(load_checkpoint(winner["path"])["model"])

    pages = benchmark_pages(rows)
    timings = []
    for device in devices:
        for name, model, cutoff in (
            ("Teacher", teacher, baseline["cutoff"]),
            ("Student", student, winner["cutoff"]),
        ):
            measured = benchmark(model, tokenizer, pages, cutoff, device, repeats)
            timings.append(dict(device=device, model=name, **measured))
            model.cpu()

    # -- Keep numerical results beside the figure so each comparison is reproducible.
    save_json(
        output / "results.json",
        dict(
            winner=winner,
            teacher=baseline,
            candidates=candidates,
            timings=timings,
            hardware=dict(
                host=platform.platform(),
                torch=str(torch.__version__),
                cpu_threads=torch.get_num_threads(),
                gpu=torch.cuda.get_device_name() if "cuda" in devices else None,
            ),
        ),
    )
    write_csv(
        output / "checkpoints.csv",
        [
            {k: r[k] for k in ("weight", "epoch", "path", "cutoff", "macro_f1", "loss")}
            for r in candidates
        ],
    )
    plot_results(output, candidates, winner, baseline, timings)
    lines = [
        "# Student sweep",
        "",
        f"Selected checkpoint: `{winner['path']}`",
        f"Teacher weight {winner['weight']}, epoch {winner['epoch']}, global cutoff {winner['cutoff']}.",
        "",
        "| Model | Cutoff | Filtered macro F1 | Original split macro F1 |",
        "|---|---:|---:|---:|",
    ]
    for name, result in (("Teacher", baseline), ("Selected student", winner)):
        idx = result["cutoffs"].index(result["cutoff"])
        historical = np.mean(
            [v[idx] for v in result["directions"]["historical"].values()]
        )
        lines.append(
            f"| {name} | {result['cutoff']} | {result['macro_f1']:.4f} | {historical:.4f} |"
        )
    lines += [
        "",
        "Quality uses the validation split used for model selection. Each language direction counts equally.",
        "",
        "| Device | Model | Median seconds/page | p95 | Source words/s | Median speedup |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for timing in timings:
        ref = next(
            r
            for r in timings
            if r["device"] == timing["device"] and r["model"] == "Teacher"
        )
        lines.append(
            f"| {timing['device']} | {timing['model']} | {timing['median_s']:.3f} | "
            f"{timing['p95_s']:.3f} | {timing['words_per_s']:.1f} | {ref['median_s']/timing['median_s']:.2f}× |"
        )
    lines += [
        "",
        "Warm, presegmented English–French workloads include subword tokenization, model execution "
        "and link decoding. Model loading, sentence segmentation and network latency are excluded.",
        "",
        "![Quality and timing comparisons](comparison.png)",
    ]
    write_report_text(output, lines)
    with wandb.init(
        **tracking,
        name="sweep-comparison",
        id=tracking["group"] + "-report",
        resume="allow",
        job_type="analysis",
    ) as run:
        run.log({"comparison": wandb.Image(str(output / "comparison.png"))})
        run.summary.update(
            {k: winner[k] for k in ("weight", "epoch", "cutoff", "macro_f1", "path")}
        )
        run.summary["teacher_macro_f1"] = baseline["macro_f1"]
        for name in (
            "report.md",
            "results.json",
            "checkpoints.csv",
            "overlap.json",
            "comparison.png",
        ):
            run.save(str(output / name), base_path=str(output), policy="now")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/student.yml")
    parser.add_argument("--teacher-checkpoint")
    parser.add_argument("--exclude-train-manifest", action="append", default=[])
    parser.add_argument(
        "--output", type=Path, default=Path("runs/all-langs-student-sweep")
    )
    parser.add_argument(
        "--project", default=os.environ.get("WANDB_PROJECT", "binaryalign")
    )
    parser.add_argument("--entity", default=os.environ.get("WANDB_ENTITY"))
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = OmegaConf.load(args.config)
    config.run.runs_dir = str(output)
    config.run.cache_dir = str(output / "teacher-cache")
    if args.exclude_train_manifest:
        config.data.extra_train_manifests = args.exclude_train_manifest
    if args.teacher_checkpoint:
        config.run.teacher_checkpoint = args.teacher_checkpoint
    config.train.update(dict(epochs=3, batch_size=8, backbone_lr=1e-5, head_lr=2e-4))
    config.train.thresholds = sorted(
        set([0.005, 0.01, 0.025, 0.075] + [i / 40 for i in range(1, 40)])
    )
    if not config.data.add_reverse:
        parser.error(
            "This sweep uses original one-direction manifests with add_reverse enabled"
        )

    with FileLock(str(output / "sweep.lock"), timeout=0):
        group = experiment_id(config, output, args.project, args.entity)
        tracking = dict(
            project=args.project, entity=args.entity, group=group, dir=str(output)
        )
        rows, audit = validation_rows(
            config.data.train_manifest,
            config.data.valid_manifest,
            config.data.get("extra_train_manifests", []),
        )
        save_json(output / "overlap.json", audit)
        candidates = []
        for weight in WEIGHTS:
            candidates.extend(train_weight(config, weight, rows, tracking))

        # -- Extend only a leader whose third epoch exceeded both earlier scores.
        first_three = [r for r in candidates if r["epoch"] <= 3]
        leader = max(
            first_three, key=lambda r: (r["macro_f1"], -r["epoch"], -r["weight"])
        )
        if leader["epoch"] == 3:
            config.train.epochs = 5
            candidates = [r for r in candidates if r["weight"] != leader["weight"]]
            candidates.extend(train_weight(config, leader["weight"], rows, tracking))
        analyze(config, candidates, rows, output, tracking, args.repeats)


if __name__ == "__main__":
    main()
