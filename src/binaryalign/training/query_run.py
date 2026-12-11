"""Frozen-backbone pilot and multi-seed query-conditioning experiment."""

import argparse
import json
import random
import statistics
import tempfile
import time
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.nn import functional as F

from binaryalign.models.query_conditioned import MODES, QueryHead, QueryStudent
from binaryalign.tokenization import BinaryAlignTokenizer

from .analyze_partner_count import replay
from .evaluate_partner_count import joined_rows
from .partner_count import annotated_rows, batch_inputs, load_model
from .query_analysis import choose, evaluate, metrics, report
from .student import gold_targets
from .sweep_eval import pair_key


@dataclass
class Batch:
    rows: list
    source: torch.Tensor
    target: torch.Tensor
    visible: torch.Tensor
    base: torch.Tensor
    labels: torch.Tensor
    threshold: float

    def logits(self, head, device):
        return self.base.to(device) + head(
            self.source.to(device), self.target.to(device), self.visible.to(device)
        )


def splits(args):
    seen = set()

    def read(path, limit=None):
        rows = list(annotated_rows(path, True))
        pairs = [
            (a, b)
            for a, b in zip(rows[::2], rows[1::2], strict=True)
            if pair_key(a) not in seen
        ]
        seen.update(pair_key(a) for a, b in pairs)
        if not pairs:
            raise ValueError(f"No gold examples after overlap filtering in {path}")
        if limit:
            random.Random(17).shuffle(pairs)
            pairs = pairs[:limit]
        return [r for pair in pairs for r in pair]

    train = read(args.data / "train/manifest.json", args.train_pairs)
    valid = read(args.data / "valid/manifest.json", args.valid_pairs)
    tests = {}
    if args.stage == "long":
        original = read(args.data / "test/manifest.json")
        tests["original"] = original
        tests["joined"] = list(joined_rows(original))
        if not tests["joined"]:
            raise ValueError(
                "Need at least three test pairs in one direction for joined analysis"
            )
        if args.natural:
            tests["natural"] = read(args.natural)
    return train, valid, tests


@torch.no_grad()
def cache(base, tok, rows, size, threshold):
    # FP32 on host. Bucket by length to keep padding and pair tensors small.
    ordered = sorted(rows, key=lambda r: len(r["src_words"]) + len(r["tgt_words"]))
    data = []
    for start in range(0, len(rows), size):
        if start % (size * 100) == 0:
            print(f"  encoding {start}/{len(rows)}")
        batch = ordered[start : start + size]
        s, t, m = base.word_vectors(*batch_inputs(tok, batch, base.device))
        z = base.head(s, t)
        if not z.size(1) or not z.size(2):
            raise ValueError("Empty word axis after tokenization")
        data.append(
            Batch(
                batch,
                s.cpu(),
                t.cpu(),
                m.cpu(),
                z.cpu(),
                gold_targets(batch, z.shape, "ignore", "cpu"),
                threshold,
            )
        )
    return data


@torch.no_grad()
def predict(data, head, device):
    return [b.logits(head, device).cpu() if head is not None else b.base for b in data]


def fit(train, valid, args, mode, seed, device, width, threshold, target):
    torch.manual_seed(seed)
    head = QueryHead(width, 64, mode).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr)
    history = []
    best = -1
    for epoch in range(1, args.epochs + 1):
        order = list(train)
        random.Random(seed + epoch).shuffle(order)
        loss_sum = 0
        cells = 0
        for batch in order:
            known = batch.visible & (batch.labels >= 0)
            n = int(known.sum())
            if not n:
                continue
            opt.zero_grad(set_to_none=True)
            z = batch.logits(head, device)
            loss = F.binary_cross_entropy_with_logits(
                z[known.to(device)], batch.labels[known].to(device)
            )
            loss.backward()
            opt.step()
            loss_sum += loss.detach() * n
            cells += n
        if not cells or not torch.isfinite(loss_sum):
            raise ValueError("Empty training labels or non-finite training loss")
        scores = predict(valid, head, device)
        cutoffs, f1, recall = choose(valid, scores, threshold, target)
        history.append(
            {
                "epoch": epoch,
                "loss": float(loss_sum / cells),
                "validation_f1": f1,
                "cutoffs": cutoffs,
                "matched_recall": recall,
            }
        )
        print(
            f"{mode}-{seed} epoch {epoch}   BCE {history[-1]['loss']:.5f}   validation F1 {f1:.4f}"
        )
        if f1 > best:
            best = f1
            state = {
                "mode": mode,
                "width": 64,
                "seed": seed,
                "epoch": epoch,
                "cutoffs": cutoffs,
                "head": deepcopy(head.state_dict()),
                "base": str(args.checkpoint),
            }
    head.load_state_dict(state["head"])
    return head.eval(), state, history


# epochs, maximum original training pairs, seeds, head variants
STAGES = {
    "short": (3, 1024, [17], MODES[:2]),
    "medium": (4, 2048, [17, 29], MODES),
    "long": (8, None, [17, 29, 41], MODES[:3]),
}


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=STAGES)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument(
        "--analyze-only",
        type=Path,
        metavar="RUN",
        help="Reload trained heads from RUN and write fresh reports without training",
    )
    p.add_argument("--data", type=Path, default=Path("datasets/prepared"))
    p.add_argument("--out", type=Path, default=Path("runs/query-conditioned"))
    p.add_argument(
        "--natural", type=Path, help="Optional fresh gold manifest for long evaluation"
    )
    p.add_argument("--backbone", default="microsoft/mdeberta-v3-base")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--train-pairs", type=int)
    p.add_argument("--valid-pairs", type=int)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--epochs", type=int)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--seeds", type=int, nargs="+")
    args = p.parse_args()
    epochs, limit, seeds, _ = STAGES[args.stage]
    if args.stage != "long" and args.natural:
        p.error("--natural requires long")
    if args.epochs is None:
        args.epochs = epochs
    if args.train_pairs is None:
        args.train_pairs = limit
    args.seeds = args.seeds or seeds
    for x in (
        args.train_pairs,
        args.valid_pairs,
        args.epochs,
        args.batch_size,
        args.lr,
    ):
        if x is not None and x <= 0:
            p.error("Limits, batch size, epochs and learning rate must be positive")
    if args.checkpoint is None:
        paths = [
            Path(
                "runs/expanded-student-sweep/weight-0.25/training/checkpoints/student-epoch-3.ckpt"
            ),
            Path(
                "../babeling/artifacts/binaryalign/distilled-expanded/student-epoch-3.ckpt"
            ),
        ]
        prior = Path("runs/partner-count-comparisons/run-nlh09z7i/comparison.json")
        if prior.is_file():
            paths.append(
                Path(
                    json.loads(prior.read_text(encoding="utf-8"))["Selected student"][
                        "checkpoint"
                    ]
                )
            )
        args.checkpoint = next((x for x in paths if x.is_file()), None)
    if args.checkpoint is None or not args.checkpoint.is_file():
        p.error("Supply --checkpoint PATH to the shipped word-pair student.")
    return args


@torch.inference_mode()
def latency(model, tok, rows):
    # Same single-pair inputs for all arms. Exclude tokenization and host transfer.
    inputs = [batch_inputs(tok, [row], model.device) for row in rows[:16]]
    samples = []
    for batch in inputs[:2] + inputs:
        if model.device.type == "cuda":
            torch.cuda.synchronize(model.device)
        start = time.perf_counter()
        model(*batch)
        if model.device.type == "cuda":
            torch.cuda.synchronize(model.device)
        samples.append(1000 * (time.perf_counter() - start))
    return statistics.median(samples[2:])


def main():
    args = arguments()
    cases = json.loads(
        Path("configs/candide_partner_probe.json").read_text(encoding="utf-8")
    )
    start = time.perf_counter()
    train, valid, tests = splits(args)
    args.out.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=args.stage + "-", dir=args.out))
    print(f"Output {out}\nDevice {args.device}   base {args.checkpoint}")
    print(f"Train {len(train)}   validation {len(valid)}   including reverse examples")
    tok = BinaryAlignTokenizer(args.backbone, 256)
    state = torch.load(
        args.checkpoint, map_location="cpu", mmap=True, weights_only=True
    )
    if state["architecture"] != "word_pair_student":
        raise ValueError("Expected a word_pair_student checkpoint")
    threshold = float(state["threshold"])
    base = (
        load_model(state, args.backbone, tok)
        .to(args.device)
        .eval()
        .requires_grad_(False)
    )
    del state

    def encode(rows):
        return cache(base, tok, rows, args.batch_size, threshold)

    benchmark = random.Random(17).sample(valid, min(len(valid), 16))
    if args.analyze_only:
        print(
            f"Analysis only. Loading heads from {args.analyze_only}, skipping training."
        )
    else:
        train = encode(train)
    valid = encode(valid)
    cutoff, _, target = choose(valid, [b.base for b in valid], threshold)
    arms = {"student": (None, cutoff)}
    results = {"student": {"splits": {}, "cutoffs": cutoff}}
    modes = STAGES[args.stage][3]
    for seed in args.seeds:
        for mode in modes:
            name = f"{mode}-{seed}"
            if args.analyze_only:
                path = args.analyze_only / (name + ".pt")
                state = torch.load(path, map_location="cpu", weights_only=True)
                if (state["mode"], state["seed"]) != (mode, seed) or Path(
                    state["base"]
                ).resolve() != args.checkpoint.resolve():
                    raise ValueError(f"Wrong model, seed or base checkpoint for {path}")
                head = QueryHead(base.backbone.config.hidden_size, state["width"], mode)
                head.load_state_dict(state["head"])
                head = head.to(base.device).eval()
                history = state.get("history")
            else:
                head, state, history = fit(
                    train,
                    valid,
                    args,
                    mode,
                    seed,
                    base.device,
                    base.backbone.config.hidden_size,
                    threshold,
                    target,
                )
                state["history"] = history
                torch.save(state, out / (name + ".pt"))
            arms[name] = (head, state["cutoffs"])
            results[name] = {
                "splits": {},
                "cutoffs": state["cutoffs"],
                "epoch": state["epoch"],
                "history": history,
            }
    del train
    for name, (head, cutoffs) in arms.items():
        model = base if head is None else QueryStudent(base, head)
        results[name]["median_forward_ms"] = latency(model, tok, benchmark)
        results[name]["candide"] = replay(model, tok, cases, cutoffs)
    for split in ["validation", *tests]:
        print("Analyzing", split)
        data = valid if split == "validation" else encode(tests[split])
        for name, (head, cutoffs) in arms.items():
            scores = predict(data, head, base.device)
            res = evaluate(data, scores, cutoffs)
            results[name]["splits"][split] = res
            print(
                name,
                "F1 / precision / multi recall / source exact multi / target exact multi",
                [
                    round(v, 4) if v is not None else None
                    for v in metrics(res["selected"])[:5]
                ],
            )
        del data
        payload = {
            "config": vars(args),
            "validation_multi_target": target,
            "elapsed_seconds": time.perf_counter() - start,
            "models": results,
        }
        (out / "results.json").write_text(
            json.dumps(payload, default=str, indent=2, allow_nan=False),
            encoding="utf-8",
        )
    report(out, results)
    print(f"Done. See {out}/summary.md")


if __name__ == "__main__":
    main()
