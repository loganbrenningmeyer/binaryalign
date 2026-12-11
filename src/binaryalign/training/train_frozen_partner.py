"""Train just the new count and residual layers, then run the matched-recall sweep."""

import argparse
import json
import tempfile
from pathlib import Path

from omegaconf import OmegaConf

from .compare_partner_count import best_epoch
from .partner_count import train_partner_count
from .sweep_residual import run as sweep


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Existing matched comparison run")
    args = parser.parse_args()
    folder = args.run
    prior = json.loads((folder / "checkpoint-analysis/analysis.json").read_text(encoding="utf-8"))
    cfg = OmegaConf.load(folder / "partner_count/training/config.yml")
    out = Path(tempfile.mkdtemp(prefix="frozen-base-", dir=folder))
    cfg.run.update(
        runs_dir=str(out.parent),
        name=out.name,
        resume=None,
        student_checkpoint=prior["Selected student"]["checkpoint"],
    )
    cfg.train.freeze_base = True
    print(f"Frozen-base experiment: {out}", flush=True)
    train_partner_count(cfg)
    checkpoint = best_epoch(out / "training/checkpoints")
    print(f"Best validation epoch: {checkpoint}", flush=True)
    sweep(folder, frozen_checkpoint=checkpoint, output=out)


if __name__ == "__main__":
    main()
