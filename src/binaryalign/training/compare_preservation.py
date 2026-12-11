"""Train the targeted word-pair student with a frozen selected-student reference."""

import argparse
import json
import math
import tempfile
from pathlib import Path

from omegaconf import OmegaConf

from .compare_targeted import assess, evaluation_splits, write_report
from .partner_count import train_partner_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run", type=Path, help="Comparison parent or specific completed targeted run"
    )
    parser.add_argument("--weight", type=float, default=0.25)
    parser.add_argument("--confidence", type=float, default=0.9)
    parser.add_argument("--natural-test", type=Path)
    args = parser.parse_args()
    if (
        not math.isfinite(args.weight)
        or args.weight <= 0
        or not 0.5 < args.confidence <= 1
    ):
        parser.error("Supply a finite positive weight and confidence in (0.5, 1]")
    previous = args.run
    if not (previous / "targeted/training/config.yml").is_file():
        runs = [
            p for p in previous.glob("targeted-*") if (p / "results.json").is_file()
        ]
        if not runs:
            parser.error("No completed targeted comparison found")
        previous = max(runs, key=lambda p: (p / "results.json").stat().st_mtime_ns)
    results = json.loads((previous / "results.json").read_text(encoding="utf-8"))
    paths = {k: results[k]["checkpoint"] for k in ("selected", "targeted")}
    for path in paths.values():
        if not Path(path).is_file():
            parser.error(f"Missing checkpoint: {path}")
    cfg = OmegaConf.load(previous / "targeted/training/config.yml")
    if (
        cfg.model.architecture != "word_pair_student"
        or not cfg.train.targeted
        or cfg.train.rank_weight
    ):
        parser.error("Expected the plain targeted training configuration")
    sets, valid = evaluation_splits(cfg, args.natural_test)
    out = Path(tempfile.mkdtemp(prefix="preservation-", dir=previous))
    cfg.run.update(
        runs_dir=str(out.parent),
        name=out.name,
        resume=None,
        student_checkpoint=paths["selected"],
    )
    cfg.train.update(preserve_weight=args.weight, preserve_confidence=args.confidence)
    print(
        f"Training from {paths['selected']} with weight {args.weight}, confidence {args.confidence}. Results: {out}",
        flush=True,
    )
    train_partner_count(cfg)
    paths["preservation"] = out / "training/checkpoints/best.ckpt"
    write_report(
        assess(cfg, paths, sets, valid),
        sets,
        out,
        [("preservation", "targeted"), ("preservation", "selected")],
    )


if __name__ == "__main__":
    main()
