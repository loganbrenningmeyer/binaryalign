"""Gold-supervised partner-count fine-tuning and evaluation utilities."""

from pathlib import Path

import torch
from omegaconf import OmegaConf
from torch.nn import functional as F
from torch.utils.data import DataLoader

from binaryalign.models.partner_count import PartnerCountStudent
from binaryalign.models.student import (
    WordPairStudent,
    checkpoint_backbone,
    encode_pairs,
)
from binaryalign.models.word_aware import WordAwareStudent
from binaryalign.tokenization import BinaryAlignTokenizer

from .student import gold_targets, save_epoch, train_batch, validate
from .sweep_eval import manifest_rows, pair_key


def annotated_rows(manifest, reverse):
    for shard, row in manifest_rows(manifest):
        if shard.get("supervision") != "gold":
            continue
        direction = f"{shard['src_lang']}-{shard['tgt_lang']}"
        yield dict(row, direction=direction)
        if reverse:
            yield {
                "src_words": row["tgt_words"],
                "tgt_words": row["src_words"],
                "alignment": [(j, i) for i, j in row["alignment"]],
                "possible_alignment": [
                    (j, i) for i, j in row.get("possible_alignment", [])
                ],
                "direction": f"{shard['tgt_lang']}-{shard['src_lang']}",
            }


def batch_inputs(tokenizer, rows, device):
    return encode_pairs(
        tokenizer,
        [r["src_words"] for r in rows],
        [r["tgt_words"] for r in rows],
        device,
    )


def ranking_loss(scores, labels, visible, temperature):
    """Pool negatives once per row, then compare each sure edge to that pool."""
    if temperature <= 0:
        raise ValueError("ranking temperature must be positive")
    negative = visible & (labels == 0)
    eligible = negative.any(-1)
    scaled = scores[eligible].float() / temperature
    sure = (visible & (labels == 1))[eligible]
    if not sure.any():
        return scores.sum() * 0
    pool = scaled.masked_fill(~negative[eligible], -torch.inf).logsumexp(
        -1, keepdim=True
    )
    return F.softplus((pool - scaled)[sure]).mean()


def count_targets(rows, labels, visible, partner_key):
    # A missing or ambiguous partner makes the full degree unknowable.
    lengths = labels.new_tensor([len(r[partner_key]) for r in rows])
    complete = (visible & (labels >= 0)).sum(-1) == lengths[:, None]
    return ((labels == 1) & visible).sum(-1), complete


def training_loss(model, tokenizer, rows, options):
    scores, visible, src, tgt = model.score_with_counts(
        *batch_inputs(tokenizer, rows, model.device)
    )
    labels = gold_targets(rows, scores.shape, "ignore", model.device)
    known = visible & (labels >= 0)
    if not known.any():
        return None
    loss = F.binary_cross_entropy_with_logits(scores[known], labels[known])
    for logits, gold, mask, counts, key in (
        (scores, labels, visible, src, "tgt_words"),
        (scores.mT, labels.mT, visible.mT, tgt, "src_words"),
    ):
        degree, complete = count_targets(rows, gold, mask, key)
        if complete.any():
            loss = loss + 0.5 * options.count_weight * F.cross_entropy(
                counts[complete], degree[complete].clamp_max(3)
            )
        loss = loss + 0.5 * options.rank_weight * ranking_loss(
            logits, gold, mask, options.temperature
        )
    return loss


def load_model(state, backbone_name, tokenizer, *, upgrade=False):
    backbone = checkpoint_backbone(backbone_name, tokenizer.vocab_size)
    width = state["projection_dim"]
    if state["architecture"] == "word_aware_student":
        model = WordAwareStudent(backbone, width, state["auxiliary_counts"])
        model.load_state_dict(state["model"])
    elif state["architecture"] == "partner_count_student":
        model = PartnerCountStudent(backbone, width)
        model.load_state_dict(state["model"])
    elif state["architecture"] == "word_pair_student":
        base = WordPairStudent(backbone, width)
        base.load_state_dict(state["model"])
        if not upgrade:
            return base
        model = PartnerCountStudent(backbone, width)
        model.head.load_state_dict(base.head.state_dict())
    else:
        raise ValueError("Expected a student checkpoint")
    return model


def train_partner_count(cfg, *, control=False):
    run, opts = cfg.run, cfg.train
    if min(opts.count_weight, opts.rank_weight) < 0 or opts.temperature <= 0:
        raise ValueError("Loss weights must be nonnegative and temperature positive")
    if min(opts.batch_size, opts.epochs) < 1 or not opts.thresholds:
        raise ValueError(
            "Supply a positive batch size, epoch count and validation cutoffs"
        )
    if not all(0 <= t <= 1 for t in opts.thresholds):
        raise ValueError("Validation cutoffs must be probabilities")
    torch.manual_seed(run.seed)
    device = run.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    folder = Path(run.runs_dir) / run.name / "training"
    checkpoints = folder / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    if opts.get("best_weights_only", False) and (checkpoints / "best.ckpt").exists():
        raise FileExistsError(
            "Choose a fresh output directory for best-weights training"
        )
    state = torch.load(
        run.resume or run.student_checkpoint,
        weights_only=True,
        map_location="cpu",
        mmap=True,
    )
    targeted = opts.get("targeted", False)
    architecture = (
        cfg.model.architecture
        if targeted
        else ("word_pair_student" if control else "partner_count_student")
    )
    expected = architecture if run.resume else "word_pair_student"
    if state["architecture"] != expected:
        raise ValueError(f"Expected {expected} checkpoint")
    first = state["epoch"] + 1 if run.resume else 1
    if any(
        int(p.stem.split("-")[-1]) >= first
        for p in checkpoints.glob("student-epoch-*.ckpt")
    ):
        raise FileExistsError("Resume the latest checkpoint or choose a new run name")
    tok = BinaryAlignTokenizer(cfg.model.backbone, cfg.model.max_length)
    model = load_model(
        state, cfg.model.backbone, tok, upgrade=not (control or targeted)
    ).to(device)
    if targeted and not run.resume and architecture == "word_aware_student":
        refined = WordAwareStudent(
            model.backbone, state["projection_dim"], opts.auxiliary_counts
        ).to(device)
        refined.head.load_state_dict(model.head.state_dict())
        model = refined
    reference = None
    if opts.get("preserve_weight", 0):
        if run.resume:
            initial = torch.load(
                run.student_checkpoint, weights_only=True, map_location="cpu", mmap=True
            )
        else:
            initial = state
        reference = (
            load_model(initial, cfg.model.backbone, tok)
            .requires_grad_(False)
            .to(device)
            .eval()
        )
        del initial
    frozen_base = opts.get("freeze_base", False)
    if frozen_base:
        if control:
            raise ValueError("Frozen-base training requires the partner-count head")
        model.backbone.requires_grad_(False)
        model.head.requires_grad_(False)
    head = [
        p
        for name, p in model.named_parameters()
        if p.requires_grad and not name.startswith("backbone.")
    ]
    groups = [{"params": head, "lr": opts.head_lr}]
    if not frozen_base:
        groups.insert(
            0, {"params": model.backbone.parameters(), "lr": opts.backbone_lr}
        )
    optimizer = torch.optim.AdamW(groups)
    if run.resume:
        optimizer.load_state_dict(state["optimizer"])
    width = state["projection_dim"]
    del state
    rows = list(annotated_rows(cfg.data.train_manifest, cfg.data.add_reverse))
    if cfg.data.get("extra_train_manifest"):
        rows.extend(annotated_rows(cfg.data.extra_train_manifest, cfg.data.add_reverse))
    seen = {pair_key(row) for row in rows}
    validation = [
        r
        for r in annotated_rows(cfg.data.valid_manifest, cfg.data.add_reverse)
        if pair_key(r) not in seen
    ]
    if not rows or not validation:
        raise ValueError(
            "Need gold training rows and non-overlapping gold validation rows"
        )
    kw = {"batch_size": opts.batch_size, "collate_fn": list}
    OmegaConf.save(cfg, folder / "config.yml")
    best_f1 = -1.0
    for epoch in range(first, opts.epochs + 1):
        torch.manual_seed(run.seed + epoch)
        model.train()
        if frozen_base:
            model.backbone.eval()
            model.head.eval()
        updates = 0
        epoch_rows = rows
        if targeted:
            from .targeted import targeted_epoch, targeted_loss

            epoch_rows = targeted_epoch(rows, run.seed + epoch)
        for batch in DataLoader(epoch_rows, shuffle=True, **kw):
            optimizer.zero_grad(set_to_none=True)
            if targeted:
                loss = targeted_loss(model, tok, batch, opts, reference)
            elif control:
                loss = train_batch(model, tok, batch, "ignore", None, 0)
            else:
                loss = training_loss(model, tok, batch, opts)
            if loss is None:
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            updates += 1
        if not updates:
            raise ValueError("No scorable training pairs")
        f1, cutoff = validate(
            model, tok, DataLoader(validation, **kw), "ignore", opts.thresholds
        )
        print(f"Epoch {epoch} | validation F1 {f1:.4f} | cutoff {cutoff}", flush=True)
        best_only = opts.get("best_weights_only", False)
        if best_only and f1 <= best_f1:
            continue
        best_f1 = max(best_f1, f1)
        save_epoch(
            checkpoints / ("best.ckpt" if best_only else f"student-epoch-{epoch}.ckpt"),
            {
                "architecture": architecture,
                "auxiliary_counts": opts.get("auxiliary_counts", False),
                "projection_dim": width,
                "epoch": epoch,
                "model": model.state_dict(),
                **({} if best_only else {"optimizer": optimizer.state_dict()}),
                "threshold": cutoff,
                "validation_f1": f1,
            },
        )
