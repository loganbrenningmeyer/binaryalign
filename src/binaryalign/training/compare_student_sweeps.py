"""Compare two completed distillation sweeps on the same validation pairs."""

import argparse
import json
import os
from pathlib import Path

import torch
import wandb
from omegaconf import OmegaConf

from binaryalign.models import BinaryAlignClassifier, BinaryAlignModel, WordPairStudent
from binaryalign.models.student import checkpoint_backbone
from binaryalign.tokenization import BinaryAlignTokenizer
from binaryalign.training.student_sweep import (
    WEIGHTS,
    load_checkpoint,
    plt,
    save_json,
    write_csv,
    write_report_text,
)
from binaryalign.training.sweep_eval import (
    benchmark,
    benchmark_pages,
    evaluate,
    validation_rows,
)
from binaryalign.training.teacher_scores import cache_fingerprint


def family_inputs(folder):
    # -- Read the sweep inventory only to locate epochs. Scores are recalculated.
    summary = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    entries = []
    configs = []
    for weight in WEIGHTS:
        training = folder / f"weight-{weight:.2f}" / "training"
        config = OmegaConf.load(training / "config.yml")
        configs.append(config)
        epochs = sorted(
            r["epoch"] for r in summary["candidates"] if r["weight"] == weight
        )
        if (
            epochs not in ([1, 2, 3], [1, 2, 3, 4, 5])
            or config.train.teacher_weight != weight
        ):
            raise ValueError(f"Incomplete or inconsistent sweep in {training}")
        for epoch in epochs:
            path = training / "checkpoints" / f"student-epoch-{epoch}.ckpt"
            if not path.is_file():
                raise FileNotFoundError(path)
            entries.append((weight, epoch, path))
    return configs, entries


def recipe(config):
    return (
        config.model,
        config.data.train_manifest,
        config.data.valid_manifest,
        config.data.possible_links,
        config.data.add_reverse,
        config.run.seed,
        {
            k: v
            for k, v in config.train.items()
            if k not in {"epochs", "teacher_weight"}
        },
    )


def best(records):
    # -- Resolve exact F1 ties by earlier epoch and then lower distillation weight.
    return max(records, key=lambda r: (r["macro_f1"], -r["epoch"], -r["weight"]))


def score_family(name, config, entries, teacher_path, rows, pages, repeats):
    tokenizer = BinaryAlignTokenizer(config.model.backbone, config.model.max_length)
    encoder = checkpoint_backbone(config.model.backbone, tokenizer.vocab_size)
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    student = WordPairStudent(encoder, config.model.projection_dim).to(devices[-1])
    expected_teacher = cache_fingerprint(teacher_path, tokenizer)

    def score(model):
        return evaluate(
            model, tokenizer, rows, config.train.thresholds, config.data.possible_links
        )

    # ----------
    # Calibrate every checkpoint independently on the common validation rows
    # ----------
    records = []
    for weight, epoch, path in entries:
        state = load_checkpoint(path)
        if state["teacher_cache_id"] != expected_teacher:
            raise ValueError(f"Teacher/tokenizer fingerprint mismatch for {path}")
        student.load_state_dict(state["model"])
        records.append(
            dict(
                family=name,
                kind="student",
                weight=weight,
                epoch=epoch,
                path=str(path),
                **score(student),
            )
        )
        del state
        print(
            f"{name} weight {weight:g}, epoch {epoch}: {records[-1]['macro_f1']:.4f}",
            flush=True,
        )

    winner = best(records)
    student.load_state_dict(load_checkpoint(winner["path"])["model"])
    student.cpu()
    # -- Use a separate backbone to keep the winning student intact for timing.
    backbone = checkpoint_backbone(config.model.backbone, tokenizer.vocab_size)
    teacher = BinaryAlignModel(
        backbone, BinaryAlignClassifier(backbone.config.hidden_size)
    )
    teacher.load_state_dict(load_checkpoint(teacher_path)["model"])
    baseline = dict(
        family=name,
        kind="teacher",
        weight=None,
        epoch=None,
        path=str(teacher_path),
        **score(teacher.to(devices[-1])),
    )
    teacher.cpu()

    for result, model in ((winner, student), (baseline, teacher)):
        result["timing"] = {
            d: benchmark(model, tokenizer, pages, result["cutoff"], d, repeats)
            for d in devices
        }
        model.cpu()
    return records, winner, baseline


def report(folder, students, finalists, audit):
    winner = best(students)
    # -- In a quality tie, prefer the one-pass student.
    overall = max(
        [winner] + [r for r in finalists if r["kind"] == "teacher"],
        key=lambda r: r["macro_f1"],
    )
    fields = ("family", "kind", "weight", "epoch", "macro_f1", "cutoff", "path")
    write_csv(
        folder / "checkpoints.csv",
        [
            {k: r[k] for k in fields}
            for r in students + [r for r in finalists if r["kind"] == "teacher"]
        ],
    )
    save_json(
        folder / "comparison.json",
        dict(
            best_student=winner,
            best_quality=overall,
            students=students,
            finalists=finalists,
            overlap=audit,
        ),
    )
    lines = [
        "# Multilingual student comparison",
        "",
        f"Highest validation macro F1: **{overall['family']} {overall['kind']}** ({overall['macro_f1']:.4f}, cutoff {overall['cutoff']}).",
        f"Best student: **{winner['family']}**, weight {winner['weight']}, epoch {winner['epoch']}, cutoff {winner['cutoff']}.",
        f"Student checkpoint: `{winner['path']}`",
        "",
        "| Family | Model | Weight | Epoch | Macro F1 | Cutoff |",
        "|---|---|---:|---:|---:|---:|",
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
    quality, cutoffs, directions, speed = axes.flat
    for family in dict.fromkeys(r["family"] for r in finalists):
        selected = [
            best([r for r in students if r["weight"] == w and r["family"] == family])
            for w in WEIGHTS
        ]
        quality.plot(WEIGHTS, [r["macro_f1"] for r in selected], "o-", label=family)
        for r in selected + [
            v for v in finalists if v["family"] == family and v["kind"] == "teacher"
        ]:
            lines.append(
                f"| {family} | {r['kind']} | {r['weight'] if r['weight'] is not None else '—'} | {r['epoch'] or '—'} | {r['macro_f1']:.4f} | {r['cutoff']} |"
            )
    quality.set(
        title="Best epoch per setup",
        xlabel="Teacher weight",
        ylabel="Validation macro F1",
        xticks=WEIGHTS,
    )
    quality.legend()
    names = [r["family"] + " " + r["kind"] for r in finalists]
    langs = sorted(winner["directions"]["filtered"])
    values = []
    lines += [
        "",
        "| Model | Device | Median s/page | p95 s/page | Source words/s | Speedup vs own teacher |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for label, r in zip(names, finalists):
        cutoffs.plot(r["cutoffs"], r["macro_curve"], label=label)
        cutoffs.scatter(r["cutoff"], r["macro_f1"], s=18)
        i = r["cutoffs"].index(r["cutoff"])
        values.append([r["directions"]["filtered"][d][i] for d in langs])
        ref = next(
            t
            for t in finalists
            if t["family"] == r["family"] and t["kind"] == "teacher"
        )
        for dev, t in r["timing"].items():
            ratio = ref["timing"][dev]["median_s"] / t["median_s"]
            lines.append(
                f"| {label} | {dev} | {t['median_s']:.4f} | {t['p95_s']:.4f} | {t['words_per_s']:.1f} | {ratio:.2f}× |"
            )
    cutoffs.set(
        title="Global cutoff calibration", xlabel="Cutoff", ylabel="Validation macro F1"
    )
    cutoffs.legend(fontsize=8)
    heat = directions.imshow(values, aspect="auto", vmin=0, vmax=1, cmap="viridis")
    directions.set(
        title="F1 per direction", yticks=range(len(names)), yticklabels=names
    )
    directions.set_xticks(range(len(langs)), langs, rotation=70)
    fig.colorbar(heat, ax=directions)
    for dev in winner["timing"]:
        speed.plot(
            names, [r["timing"][dev]["median_s"] for r in finalists], "o-", label=dev
        )
    speed.set(
        title="Warm presegmented English–French pages", ylabel="Median seconds/page"
    )
    speed.tick_params(axis="x", rotation=20)
    speed.legend()
    fig.savefig(folder / "comparison.png", dpi=150)
    plt.close(fig)
    lines += [
        "",
        "Scores are model-selection validation results. Timings cover subword tokenization, inference and decoding.",
        "",
        "![Comparison](comparison.png)",
    ]
    write_report_text(folder, lines)
    return overall, winner


def compare(args):
    inputs = [family_inputs(p) for p in (args.original, args.expanded)]
    config = inputs[0][0][0]
    if any(recipe(c) != recipe(config) for configs, _ in inputs for c in configs):
        raise ValueError(
            "Student recipes differ beyond teacher, weight or epoch budget"
        )

    # -- Both families use the original student training split; also exclude the
    #    expanded teacher's training pairs before scoring either family.
    extras = {args.expanded_train_manifest}
    for configs, _ in inputs:
        extras.update(configs[0].data.get("extra_train_manifests", []))
    rows, audit = validation_rows(
        config.data.train_manifest, config.data.valid_manifest, extras
    )
    rows = [r for r in rows if not r["overlap"]]
    pages = benchmark_pages(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    students, finalists = [], []
    teachers = [
        override or str(configs[0].run.teacher_checkpoint)
        for override, (configs, _) in zip(
            (args.original_teacher, args.expanded_teacher), inputs
        )
    ]
    if Path(teachers[0]).resolve() == Path(teachers[1]).resolve():
        raise ValueError("The two sweeps point to the same teacher")
    for name, (configs, entries), teacher in zip(
        ("all_langs", "multilingual_expanded"), inputs, teachers
    ):
        records, winner, baseline = score_family(
            name, configs[0], entries, teacher, rows, pages, args.repeats
        )
        students.extend(records)
        finalists.extend((winner, baseline))

    return students, finalists, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--original", type=Path, default=Path("runs/all-langs-student-sweep")
    )
    parser.add_argument(
        "--expanded", type=Path, default=Path("runs/expanded-student-sweep")
    )
    parser.add_argument(
        "--expanded-train-manifest",
        default=os.getenv(
            "EXPANDED_TRAIN_MANIFEST", "datasets/prepared/train/bidirectional.json"
        ),
    )
    parser.add_argument("--report-only", action="store_true",
                        help="Rebuild the report and publish to W&B from the existing comparison.json")
    parser.add_argument("--original-teacher")
    parser.add_argument("--expanded-teacher")
    parser.add_argument(
        "--output", type=Path, default=Path("runs/student-family-comparison")
    )
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--project", default=os.getenv("WANDB_PROJECT", "binaryalign"))
    parser.add_argument("--entity", default=os.getenv("WANDB_ENTITY"))
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.output.resolve() in (args.original.resolve(), args.expanded.resolve()):
        parser.error("Use a separate output directory for the comparison")
    if args.report_only:
        saved = json.loads((args.output / "comparison.json").read_text(encoding="utf-8"))
        students, finalists, audit = saved["students"], saved["finalists"], saved["overlap"]
    else:
        students, finalists, audit = compare(args)

    overall, winner = report(args.output, students, finalists, audit)
    with wandb.init(
        project=args.project,
        entity=args.entity,
        name="student-family-comparison",
        job_type="analysis",
    ) as run:
        run.summary.update(
            dict(
                best_model=overall["family"] + " " + overall["kind"],
                best_student=winner["path"],
                student_cutoff=winner["cutoff"],
                best_macro_f1=overall["macro_f1"],
            )
        )
        run.log({"comparison": wandb.Image(str(args.output / "comparison.png"))})
        for filename in (
            "report.md",
            "comparison.json",
            "checkpoints.csv",
            "comparison.png",
        ):
            run.save(
                str((args.output / filename).resolve()),
                base_path=str(args.output.resolve()),
                policy="now",
            )


if __name__ == "__main__":
    main()
