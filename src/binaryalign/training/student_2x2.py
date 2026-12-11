"""Gold-only student experiment: pretrained vs teacher initialization on two corpora."""

import argparse
import json
import math
import os
from pathlib import Path

import torch
from filelock import FileLock
from omegaconf import OmegaConf

import wandb
from binaryalign.models.student import WordPairStudent, checkpoint_backbone
from binaryalign.tokenization import BinaryAlignTokenizer
from binaryalign.training.compare_student_sweeps import recipe
from binaryalign.training.student import train_student
from binaryalign.training.student_sweep import (
    experiment_id,
    load_checkpoint,
    plt,
    save_json,
    write_csv,
    write_report_text,
)
from binaryalign.training.sweep_eval import evaluate, manifest_rows, validation_rows
from binaryalign.training.teacher_scores import cache_fingerprint

CELLS = (
    ("A", "pretrained", "original"),
    ("B", "pretrained", "expanded"),
    ("C", "teacher", "expanded"),
    ("D", "teacher", "original"),
)


def epoch_paths(folder, budget):
    paths = {}
    for path in folder.glob("student-epoch-*.ckpt"):
        epoch = int(path.stem.split("-")[-1])
        if epoch <= budget:
            paths[epoch] = path
    return paths


def run_cell(config, letter, external, score, tracking, teacher_id):
    folder = Path(config.run.runs_dir) / config.run.name / "training"
    budget = config.train.epochs
    paths = {}
    if external and external.joinpath("config.yml").is_file():
        previous = OmegaConf.load(external / "config.yml")
        if previous.train.teacher_weight != 0 or recipe(previous) != recipe(config):
            raise ValueError(
                "Incompatible weight-0 sweep. Use --no-reuse to train D locally."
            )
        paths.update(epoch_paths(external / "checkpoints", budget))

    # -- A resumed D may span the old sweep and a local continuation.
    paths.update(epoch_paths(folder / "checkpoints", budget))
    if sorted(paths) != list(range(1, len(paths) + 1)):
        raise ValueError(f"Missing intermediate epoch in cell {letter}")
    if paths:
        state = load_checkpoint(paths[max(paths)])
        if teacher_id and state["teacher_cache_id"] != teacher_id:
            raise ValueError(f"Cell {letter} belongs to a different teacher")
        del state
        config.run.resume = str(paths[max(paths)])

    print(f"Cell {letter}: {len(paths)} of {budget} epochs available", flush=True)
    if len(paths) < budget:
        with wandb.init(
            **tracking,
            name=config.run.name,
            id=f"{tracking['group']}-{letter}",
            resume="allow",
            job_type="training",
            config=OmegaConf.to_container(config, resolve=True),
            allow_val_change=True,
        ) as run:
            train_student(
                config,
                evaluate_epoch=score,
                log_metrics=lambda values, step: run.log(
                    dict(values, optimizer_step=step)
                ),
            )
        paths.update(epoch_paths(folder / "checkpoints", budget))
    return paths


def write_report(folder, results):
    winners = []
    fig, (curve, quality) = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for letter, init, dataset in CELLS:
        rows = [r for r in results if r["cell"] == letter]
        winner = max(rows, key=lambda r: (r["macro_f1"], -r["epoch"]))
        winners.append(winner)
        curve.plot(
            [r["epoch"] for r in rows],
            [r["macro_f1"] for r in rows],
            marker="o",
            label=f"{letter} · {init} / {dataset}",
        )
    curve.set(
        title="Learning curves",
        xlabel="Epoch",
        ylabel="Validation macro F1",
        xticks=sorted({r["epoch"] for r in results}),
    )
    curve.legend(fontsize=8)
    lines = [
        "# Gold-only student comparison",
        "",
        "| Cell | Initialization | Data | Best epoch | Cutoff | Macro F1 |",
        "|---|---|---|---:|---:|---:|",
    ]
    for r in winners:
        lines.append(
            f"| {r['cell']} | {r['initialization']} | {r['data']} | {r['epoch']} | {r['cutoff']} | {r['macro_f1']:.4f} |"
        )
    for i, init in enumerate(("pretrained", "teacher")):
        values = [
            next(
                r["macro_f1"]
                for r in winners
                if r["data"] == d and r["initialization"] == init
            )
            for d in ("original", "expanded")
        ]
        quality.bar([x + (i - 0.5) * 0.35 for x in (0, 1)], values, 0.35, label=init)
    quality.set(title="Best epoch per cell", ylabel="Validation macro F1", ylim=(0, 1))
    quality.set_xticks([0, 1], ["Original data", "Expanded data"])
    quality.legend(title="Initialization")
    fig.savefig(folder / "comparison.png", dpi=160)
    plt.close(fig)
    winner = max(
        winners,
        key=lambda r: (r["macro_f1"], r["initialization"] == "pretrained", -r["epoch"]),
    )
    lines += [
        "",
        f"Selected cell **{winner['cell']}**, checkpoint `{winner['path']}`, cutoff **{winner['cutoff']}**.",
        "",
        "Effect of teacher initialization (teacher minus direct, at each cell’s best epoch):",
    ]
    for dataset in ("original", "expanded"):
        scores = {
            r["initialization"]: r["macro_f1"] for r in winners if r["data"] == dataset
        }
        lines.append(
            f"- {dataset}: {100*(scores['teacher']-scores['pretrained']):+.2f} F1 points."
        )
    lines.extend(
        ["", "Effect of expanded student training data (expanded minus original):"]
    )
    for initialization in ("pretrained", "teacher"):
        scores = {
            r["data"]: r["macro_f1"]
            for r in winners
            if r["initialization"] == initialization
        }
        lines.append(
            f"- {initialization}: {100*(scores['expanded']-scores['original']):+.2f} F1 points."
        )

    # -- Show where the average gain holds across individual language directions.
    directions = sorted(winner["directions"]["filtered"])
    fig, ax = plt.subplots(figsize=(11, 4), layout="constrained")
    for i, result in enumerate(winners):
        idx = result["cutoffs"].index(result["cutoff"])
        values = [result["directions"]["filtered"][d][idx] for d in directions]
        ax.scatter(
            [x + (i - 1.5) * 0.12 for x in range(len(values))],
            values,
            label=f"{result['cell']} · {result['initialization']} / {result['data']}",
        )
    ax.set_xticks(range(len(directions)), directions, rotation=55)
    ax.set(
        title="Each cell at its selected epoch and global cutoff",
        ylabel="Validation word-link F1",
    )
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    fig.savefig(folder / "directions.png", dpi=160)
    plt.close(fig)
    lines += [
        "",
        "Each direction counts equally. These are single-seed validation scores used for selection.",
        "",
        "![Learning curves and initialization comparison](comparison.png)",
        "![Per-direction word-link F1](directions.png)",
    ]
    write_report_text(folder, lines)
    save_json(folder / "results.json", {"best": winner, "epochs": results})
    fields = (
        "cell",
        "initialization",
        "data",
        "epoch",
        "batches",
        "macro_f1",
        "cutoff",
        "path",
    )
    write_csv(folder / "epochs.csv", [{k: r[k] for k in fields} for r in results])
    return winner


def experiment(args):
    if args.continue_b:
        checkpoint_dir = args.output / "B-pretrained-expanded/training/checkpoints"
        if not (args.output / "experiment.json").is_file() or not epoch_paths(
            checkpoint_dir, args.epochs
        ):
            raise FileNotFoundError(
                f"No existing B run to continue under {args.output}"
            )

    config = OmegaConf.load(args.config)
    original = config.data.train_manifest
    expanded = str(args.expanded_manifest)
    # -- Both stored manifests must list each ordered shard once. Reverse examples
    #    are generated by the student loader with transposed word links.
    for manifest in (original, expanded):
        entries = json.loads(Path(manifest).read_text(encoding="utf-8"))["data"]
        if any(e.get("reverse") for e in entries) or len(
            {e["rel_path"] for e in entries}
        ) != len(entries):
            raise ValueError(f"Use the stored-order manifest.json for {manifest}")
    if Path(original).resolve() == Path(expanded).resolve():
        raise ValueError("Original and expanded manifests must be distinct")

    config.run.teacher_checkpoint = str(args.teacher_checkpoint)
    config.run.runs_dir = str(args.output.resolve())
    config.run.resume = None
    config.data.add_reverse = True
    config.data.extra_train_manifests = [expanded]
    config.train.update(
        {
            "epochs": args.epochs,
            "batch_size": 8,
            "teacher_weight": 0.0,
            "backbone_lr": 1e-5,
            "head_lr": 2e-4,
        }
    )
    config.train.thresholds = sorted(
        set([0.005, 0.01, 0.025, 0.075] + [i / 40 for i in range(1, 40)])
    )
    # -- The epoch budget can increase when continuing the same experiment.
    identity = OmegaConf.create(OmegaConf.to_container(config, resolve=True))
    del identity.train.epochs
    group = experiment_id(identity, args.output, args.project, args.entity)
    tracking = {
        "project": args.project,
        "entity": args.entity,
        "group": group,
        "dir": str(args.output.resolve()),
    }
    rows, audit = validation_rows(original, config.data.valid_manifest, [expanded])
    rows = [r for r in rows if not r["overlap"]]
    save_json(args.output / "overlap.json", audit)
    steps = {
        d: math.ceil(2 * sum(1 for _ in manifest_rows(p)) / config.train.batch_size)
        for d, p in (("original", original), ("expanded", expanded))
    }
    tokenizer = BinaryAlignTokenizer(config.model.backbone, config.model.max_length)
    teacher_id = (
        None
        if args.continue_b
        else cache_fingerprint(args.teacher_checkpoint, tokenizer)
    )

    def score(model, tok):
        return evaluate(
            model, tok, rows, config.train.thresholds, config.data.possible_links
        )

    # ----------
    # Train A and B back to back, then fill the teacher-initialized controls.
    # ----------
    inventory = []
    for letter, init, data in CELLS:
        if args.continue_b and letter != "B":
            continue
        cfg = OmegaConf.create(OmegaConf.to_container(config, resolve=True))
        cfg.run.name = f"{letter}-{init}-{data}"
        cfg.data.train_manifest = original if data == "original" else expanded
        cfg.run.initialization = init
        if init == "pretrained":
            cfg.run.teacher_checkpoint = None
        external = None
        if letter == "D" and not args.no_reuse:
            external = args.expanded_sweep / "weight-0.00/training"
        paths = run_cell(
            cfg,
            letter,
            external,
            score,
            tracking,
            teacher_id if init == "teacher" else None,
        )
        if args.continue_b:
            # -- Each saved epoch already contains its calibrated validation score.
            scores = []
            for epoch, path in sorted(paths.items()):
                state = load_checkpoint(path)
                scores.append((state["validation_f1"], epoch, state["threshold"], path))
                del state
            f1, epoch, cutoff, path = max(scores, key=lambda row: (row[0], -row[1]))
            print(
                f"Best B through epoch {args.epochs}: epoch {epoch}, macro F1 {f1:.4f}, cutoff {cutoff}, {path}"
            )
            return
        inventory.append((letter, init, data, paths))

    # -- Re-score every epoch, including reused epochs, under the common mask and cutoff grid.
    model = WordPairStudent(
        checkpoint_backbone(config.model.backbone, tokenizer.vocab_size),
        config.model.projection_dim,
    )
    device = config.run.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    results = []
    for letter, init, data, paths in inventory:
        for epoch, path in sorted(paths.items()):
            print(f"Comparing cell {letter}, epoch {epoch}/{args.epochs}", flush=True)
            state = load_checkpoint(path)
            model.load_state_dict(state["model"])
            del state
            results.append(
                dict(
                    cell=letter,
                    initialization=init,
                    data=data,
                    epoch=epoch,
                    batches=steps[data] * epoch,
                    path=str(path.resolve()),
                    **score(model, tokenizer),
                )
            )
    winner = write_report(args.output, results)
    with wandb.init(
        **tracking,
        id=group + "-2x2",
        resume="allow",
        name="2x2-comparison",
        job_type="analysis",
    ) as run:
        run.summary.update(
            {
                "best_cell": winner["cell"],
                "cutoff": winner["cutoff"],
                "macro_f1": winner["macro_f1"],
            }
        )
        run.log({"comparison": wandb.Image(str(args.output / "comparison.png"))})
        for filename in (
            "report.md",
            "comparison.png",
            "directions.png",
            "epochs.csv",
            "results.json",
            "overlap.json",
        ):
            run.save(
                str((args.output / filename).resolve()),
                base_path=str(args.output.resolve()),
                policy="now",
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/student.yml")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument(
        "--continue-b",
        action="store_true",
        help="Resume only the existing pretrained/expanded cell B",
    )
    parser.add_argument(
        "--expanded-manifest",
        type=Path,
        default=Path("datasets/prepared/train/manifest.json"),
    )
    parser.add_argument(
        "--teacher-checkpoint",
        type=Path,
        default=Path(
            "runs/multilingual_expanded/training/checkpoints/model-pretrain-step50000.ckpt"
        ),
    )
    parser.add_argument(
        "--expanded-sweep", type=Path, default=Path("runs/expanded-student-sweep")
    )
    parser.add_argument("--no-reuse", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("runs/student-2x2"))
    parser.add_argument("--project", default=os.getenv("WANDB_PROJECT", "binaryalign"))
    parser.add_argument("--entity", default=os.getenv("WANDB_ENTITY"))
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output / "experiment.lock"), timeout=0):
        experiment(args)


if __name__ == "__main__":
    main()
