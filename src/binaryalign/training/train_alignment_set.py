"""Fine-tune the selected student's edge and set scorers with a frozen encoder."""

import argparse
import json
import math
import tempfile
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from binaryalign.models.alignment_set import AlignmentSetHead
from binaryalign.tokenization import BinaryAlignTokenizer
from .compare_targeted import evaluation_splits, transitions
from .evaluate_partner_count import accumulate_metrics, summarize
from .partner_count import annotated_rows, batch_inputs, load_model
from .student import gold_targets


def alternatives(truth, edges):
    """Gold neighbors with a hard or random insertion/deletion and a partner swap."""
    candidates = [edges.detach() >= 0]
    edits = []
    for mask, priority in ((truth, -edges), (~truth, edges)):
        cells = mask.nonzero()
        if not len(cells):
            continue
        hard = cells[priority.detach()[mask].argmax()]
        edits.append(hard)
        for i, j in (hard, cells[torch.randint(len(cells), ())]):
            candidate = truth.clone()
            candidate[i, j] = ~candidate[i, j]
            candidates.append(candidate)
    if truth.any() and (~truth).any():
        i, j = edits[0]
        neighbors = ~truth.clone()
        incident = torch.zeros_like(truth)
        incident[i] = True
        incident[:, j] = True
        cells = (neighbors & incident).nonzero()
        if len(cells):
            a, b = cells[edges.detach()[neighbors & incident].argmax()]
            swap = truth.clone()
            swap[i, j], swap[a, b] = False, True
            candidates.append(swap)
    graphs = torch.stack(candidates)
    return graphs[(graphs != truth).flatten(1).any(1)]


def vectors(base, tok, batch):
    with torch.no_grad():
        return base.word_vectors(*batch_inputs(tok, batch, base.device))


@torch.inference_mode()
def evaluate(base, head, tok, rows, batch_size, offset, structured, reference=None):
    totals = defaultdict(Counter)
    paired = Counter()
    for batch in DataLoader(rows, batch_size=batch_size, collate_fn=list):
        s, t, mask = vectors(base, tok, batch)
        edges = base.head(s, t) - offset
        labels = gold_targets(batch, mask.shape, "ignore", "cpu")
        hits = (edges >= 0) & mask
        if structured:
            hits = torch.stack(
                [head.decode(*items) for items in zip(s, t, edges, mask)]
            )
        if reference is not None:
            baseline = (reference(s, t) >= offset) & mask
            known = mask.cpu() & (labels >= 0)
            transitions(
                paired,
                hits.cpu() & known,
                baseline.cpu() & known,
                labels,
                mask.cpu(),
                batch,
            )
        accumulate_metrics(
            totals,
            batch,
            hits.cpu().float() * 2 - 1,
            mask.cpu(),
            labels,
            0.5,
            (None, None),
        )
    result = summarize(sum(totals.values(), Counter()))
    result["paired"] = dict(paired)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run",
        nargs="?",
        type=Path,
        default=Path("runs/partner-count-comparisons/run-nlh09z7i"),
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--natural-test", type=Path)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    cfg = OmegaConf.load(args.run / "partner_count/training/config.yml")
    checkpoint = json.loads((args.run / "comparison.json").read_text(encoding="utf-8"))[
        "Selected student"
    ]["checkpoint"]
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    torch.manual_seed(cfg.run.seed)
    device = cfg.run.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = BinaryAlignTokenizer(cfg.model.backbone, cfg.model.max_length)
    base = load_model(state, cfg.model.backbone, tok).to(device).eval()
    cutoff = float(state["threshold"])
    offset = math.log(cutoff / (1 - cutoff))
    del state
    base.backbone.requires_grad_(False)
    head = AlignmentSetHead(base.backbone.config.hidden_size).to(device)
    optimizer = torch.optim.AdamW(
        [*head.parameters(), *base.head.parameters()], lr=cfg.train.head_lr
    )
    sets, valid = evaluation_splits(cfg, args.natural_test)
    rows = list(annotated_rows(cfg.data.train_manifest, cfg.data.add_reverse))
    if cfg.data.get("extra_train_manifest"):
        rows.extend(annotated_rows(cfg.data.extra_train_manifest, cfg.data.add_reverse))
    if not rows:
        raise ValueError("No gold training pairs")
    batch_size = cfg.train.batch_size
    output = Path(tempfile.mkdtemp(prefix="alignment-set-", dir=args.run))
    print(f"Output: {output}", flush=True)
    report = {"selected_checkpoint": str(checkpoint), "validation": []}
    # Defer both arms' held-out evaluation until validation selection is complete.
    reference = deepcopy(base.head).requires_grad_(False)
    best = -1
    for epoch in range(1, args.epochs + 1):
        comparisons = 0
        for batch in DataLoader(
            rows, batch_size=batch_size, shuffle=True, collate_fn=list
        ):
            s, t, mask = vectors(base, tok, batch)
            logits = base.head(s, t)
            labels = gold_targets(batch, mask.shape, "ignore", device)
            known = mask & (labels >= 0)
            if not known.any():
                continue
            loss = F.binary_cross_entropy_with_logits(logits[known], labels[known])
            margins = []
            for i, row in enumerate(batch):
                h, w = len(row["src_words"]), len(row["tgt_words"])
                if not h or not w or int(known[i].sum()) != h * w:
                    continue
                truth = labels[i, :h, :w].bool()
                edges = logits[i, :h, :w] - offset
                negatives = alternatives(truth, edges)
                if len(negatives):
                    graphs = torch.cat((truth[None], negatives))
                    scores = head(s[i, :h], t[i, :w], edges, graphs)
                    margins.append((1 + scores[1:] - scores[0]).relu().mean())
            if margins:
                loss = loss + torch.stack(margins).mean()
                comparisons += len(margins)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if not comparisons:
            raise ValueError("No fully labeled visible graphs for structured training")
        metrics = evaluate(base, head, tok, valid, batch_size, offset, True)
        report["validation"].append(metrics)
        print(f"Epoch {epoch}: validation F1 {metrics['f1']:.4f}", flush=True)
        if metrics["f1"] > best:
            best = metrics["f1"]
            report["best_epoch"] = epoch
            torch.save(
                dict(
                    base_checkpoint=str(checkpoint),
                    threshold=cutoff,
                    edge=base.head.state_dict(),
                    sets=head.state_dict(),
                ),
                output / "best.pt",
            )
    saved = torch.load(output / "best.pt", map_location=device, weights_only=True)
    head.load_state_dict(saved["sets"])
    table = [
        "# Alignment-set comparison",
        "",
        "| Model | Split | Link F1 | Multi-link recall | Source multi exact | Target multi exact | Cross-block FP |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for name, weights, structured in (
        ("selected", reference.state_dict(), False),
        ("trained_edges", saved["edge"], False),
        ("alignment_set", saved["edge"], True),
    ):
        base.head.load_state_dict(weights)
        report[name] = {}
        for split, samples in sets.items():
            metrics = evaluate(
                base, head, tok, samples, batch_size, offset, structured, reference
            )
            report[name][split] = metrics
            exact = metrics["exact_partner_set"]
            values = [
                metrics["f1"],
                metrics["multi_link_recall"],
                exact["source_multi"],
                exact["target_multi"],
            ]
            cells = [name, split] + ["—" if v is None else f"{v:.2%}" for v in values]
            cells.append(str(metrics["counts"].get("cross_false_links", "—")))
            table.append("| " + " | ".join(cells) + " |")
            print(
                name,
                split,
                "F1",
                metrics["f1"],
                "multi recall",
                metrics["multi_link_recall"],
                "exact",
                metrics["exact_partner_set"],
                flush=True,
            )
        (output / "comparison.md").write_text("\n".join(table) + "\n", encoding="utf-8")
        (output / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
