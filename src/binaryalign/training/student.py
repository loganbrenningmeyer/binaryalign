"""Sentence-level supervised training with cached marked-word teacher targets."""

import hashlib
import json
import os
import sqlite3
import tempfile
from contextlib import closing, nullcontext
from copy import deepcopy
from pathlib import Path

import torch
from omegaconf import OmegaConf
from torch.nn import functional as F
from torch.utils.data import DataLoader

from binaryalign.models import (
    BinaryAlignClassifier,
    BinaryAlignModel,
    WordPairStudent,
    load_backbone,
)
from binaryalign.models.student import checkpoint_backbone, encode_pairs
from binaryalign.tokenization import BinaryAlignTokenizer
from binaryalign.training.teacher_scores import ScoreCache, cache_fingerprint


def sentence_pairs(manifest_path, add_reverse):
    manifest = Path(manifest_path)
    rows = []

    for entry in json.loads(manifest.read_text(encoding="utf-8"))["data"]:
        with (manifest.parent / entry["rel_path"]).open(encoding="utf8") as shard:
            for line in shard:
                row = json.loads(line)
                if not row["src_words"] or not row["tgt_words"]:
                    continue

                rows.append(row)

                # -- The reverse example swaps both the words and the gold link indices
                if add_reverse:
                    rows.append(
                        {
                            "src_words": row["tgt_words"],
                            "tgt_words": row["src_words"],
                            "alignment": [(j, i) for i, j in row["alignment"]],
                            "possible_alignment": [
                                (j, i) for i, j in row.get("possible_alignment", [])
                            ],
                        }
                    )

    if not rows:
        raise ValueError(f"No nonempty sentence pairs in {manifest}")
    return rows


def gold_targets(rows, shape, policy, device):
    labels = torch.zeros(shape)
    possible_value = {"ignore": -1, "positive": 1, "negative": 0}[policy]

    for b, row in enumerate(rows):
        src_width = min(shape[1], len(row["src_words"]))
        tgt_width = min(shape[2], len(row["tgt_words"]))

        # -- Write sure links last, since some corpora include them in both lists
        for key, value in (("possible_alignment", possible_value), ("alignment", 1)):
            for i, j in row.get(key, []):
                if 0 <= i < src_width and 0 <= j < tgt_width:
                    labels[b, i, j] = value

    return labels.to(device)


def score_batch(model, tokenizer, rows, policy):
    device = model.device
    inputs = encode_pairs(
        tokenizer,
        [r["src_words"] for r in rows],
        [r["tgt_words"] for r in rows],
        device,
    )
    logits, valid = model(*inputs)
    labels = gold_targets(rows, logits.shape, policy, device)
    return logits, labels, valid & (labels >= 0)


def train_batch(model, tokenizer, rows, policy, cache, weight):
    logits, labels, valid = score_batch(model, tokenizer, rows, policy)
    if not valid.any():
        return None

    # -- Train against the annotated word links even when a teacher row was truncated
    gold_loss = F.binary_cross_entropy_with_logits(logits[valid], labels[valid])
    if weight == 0:
        return gold_loss

    # ----------
    # Match teacher probabilities on word pairs visible to both models
    # ----------
    soft = torch.full(logits.shape, float("nan"))
    for b, row in enumerate(rows):
        scores = cache.get(row["src_words"], row["tgt_words"])[
            : logits.size(1), : logits.size(2)
        ]
        soft[b, : scores.shape[0], : scores.shape[1]] = torch.from_numpy(scores.copy())

    soft = soft.to(logits.device)
    observed = valid & soft.isfinite()
    if not observed.any():
        return gold_loss

    teacher_loss = F.binary_cross_entropy_with_logits(logits[observed], soft[observed])
    return (1 - weight) * gold_loss + weight * teacher_loss


@torch.inference_mode()
def validate(model, tokenizer, loader, policy, thresholds):
    model.eval()
    counts = torch.zeros(len(thresholds), 3, dtype=torch.long, device=model.device)

    for rows in loader:
        logits, labels, valid = score_batch(model, tokenizer, rows, policy)
        probs, gold = logits[valid].sigmoid(), labels[valid].bool()
        for idx, threshold in enumerate(thresholds):
            hits = probs >= threshold
            counts[idx] += torch.stack(((gold & hits).sum(), hits.sum(), gold.sum()))

    # -- Select the validation cutoff by micro word-link F1
    candidates = [
        (2 * tp / max(1, predicted + gold), cutoff)
        for (tp, predicted, gold), cutoff in zip(counts.tolist(), thresholds)
    ]
    return max(candidates)


def save_epoch(path, state):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        torch.save(state, temp_path)
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def train_student(config, *, evaluate_epoch=None, log_metrics=None):
    run, options = config.run, config.train
    tconfig = config.model
    sizes = (
        options.teacher_batch_size,
        options.batch_size,
        options.epochs,
        tconfig.projection_dim,
    )
    if min(sizes) < 1 or not 0 <= options.teacher_weight <= 1:
        raise ValueError("Invalid student training dimensions or teacher_weight")

    if not options.thresholds or any(not 0 <= t <= 1 for t in options.thresholds):
        raise ValueError("Supply validation thresholds between zero and one")
    if config.data.possible_links not in {"ignore", "positive", "negative"}:
        raise ValueError("Unknown possible_links policy")

    train_dir = Path(run.runs_dir) / run.name / "training"
    checkpoints = train_dir / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)

    device = run.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # ----------
    # Initialize the encoder from pretrained weights or the marked-word teacher
    # ----------
    torch.manual_seed(run.seed)
    tokenizer = BinaryAlignTokenizer(tconfig.backbone, tconfig.max_length)
    initialization = run.get("initialization", "teacher")
    teacher = None
    if initialization == "pretrained":
        if options.teacher_weight != 0:
            raise ValueError(
                "Direct pretrained initialization requires teacher_weight=0"
            )
        backbone = load_backbone(tconfig.backbone, tokenizer.vocab_size)
        # -- Identify the tokenizer and pretrained revision for epoch-boundary resume.
        identity = (
            tconfig.backbone,
            getattr(backbone.config, "_commit_hash", None),
            tokenizer.max_length,
            tokenizer.tokenizer.backend_tokenizer.to_str(),
        )
        cache_id = (
            "pretrained-" + hashlib.sha256(json.dumps(identity).encode()).hexdigest()
        )
    elif initialization == "teacher":
        backbone = checkpoint_backbone(tconfig.backbone, tokenizer.vocab_size)
        teacher = BinaryAlignModel(
            backbone, BinaryAlignClassifier(backbone.config.hidden_size)
        )
        teacher.load_state_dict(
            torch.load(run.teacher_checkpoint, map_location="cpu", weights_only=True)[
                "model"
            ]
        )
        cache_id = cache_fingerprint(run.teacher_checkpoint, tokenizer)
        if options.teacher_weight:
            teacher.requires_grad_(False).eval()
            backbone = deepcopy(backbone).requires_grad_(True)
            teacher.to(device)
        else:
            # -- Gold-only training needs only the checkpoint's backbone.
            teacher = None
    else:
        raise ValueError(f"Unknown student initialization: {initialization}")

    student = WordPairStudent(backbone, tconfig.projection_dim).to(device)

    # -- Give the newly initialized head its own learning rate
    optimizer = torch.optim.AdamW(
        [
            {"params": student.backbone.parameters(), "lr": options.backbone_lr},
            {"params": student.head.parameters(), "lr": options.head_lr},
        ]
    )

    # ----------
    # Restore the student and optimizer at an epoch boundary
    # ----------
    first_epoch = 1
    if run.resume:
        state = torch.load(run.resume, map_location="cpu", weights_only=True)
        if state["teacher_cache_id"] != cache_id:
            raise ValueError("Resume checkpoint uses a different teacher or tokenizer")
        student.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        first_epoch = state["epoch"] + 1
        del state

    if any(checkpoints.glob("student-epoch-*.ckpt")):
        existing = max(
            int(p.stem.split("-")[-1]) for p in checkpoints.glob("student-epoch-*.ckpt")
        )
        if existing >= first_epoch:
            raise FileExistsError("Resume the latest epoch or choose a new run name")

    OmegaConf.save(config, train_dir / "config.yml")

    # ----------
    # Load sentence pairs and open the matching teacher-score cache
    # ----------
    rows = sentence_pairs(config.data.train_manifest, config.data.add_reverse)
    loader_args = {"batch_size": options.batch_size, "collate_fn": list}
    if evaluate_epoch is None:
        validation = sentence_pairs(config.data.valid_manifest, config.data.add_reverse)
        valid_loader = DataLoader(validation, **loader_args)

    connection = nullcontext(None)
    if teacher is not None:
        cache_dir = Path(run.get("cache_dir", train_dir))
        cache_dir.mkdir(parents=True, exist_ok=True)
        connection = closing(sqlite3.connect(cache_dir / f"teacher-{cache_id}.sqlite"))

    with connection as db:
        cache = (
            ScoreCache(db, teacher, tokenizer, options.teacher_batch_size)
            if db is not None
            else None
        )

        for epoch in range(first_epoch, options.epochs + 1):
            torch.manual_seed(run.seed + epoch)
            student.train()
            loader = DataLoader(rows, shuffle=True, **loader_args)
            total_loss, updates = 0.0, 0
            epoch_start = (epoch - 1) * len(loader)

            # ----------
            # Fine-tune the backbone and word-pair head together
            # ----------
            for batch in loader:
                optimizer.zero_grad(set_to_none=True)
                with db if db is not None else nullcontext():
                    loss = train_batch(
                        student,
                        tokenizer,
                        batch,
                        config.data.possible_links,
                        cache,
                        options.teacher_weight,
                    )
                if loss is None:
                    continue

                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                optimizer.step()
                total_loss += loss.item()
                updates += 1

                if updates % 100 == 0:
                    if log_metrics:
                        log_metrics(
                            {"train/mean_loss": total_loss / updates},
                            epoch_start + updates,
                        )
                    print(
                        f"Epoch {epoch} | batch {updates}/{len(loader)} | mean loss {total_loss / updates:.4f}",
                        flush=True,
                    )

            if not updates:
                raise ValueError("Training split contains no scorable word pairs")

            # ----------
            # Calibrate the link threshold and save a resumable checkpoint
            # ----------
            evaluation = {}
            if evaluate_epoch:
                evaluation = evaluate_epoch(student, tokenizer)
                f1, threshold = evaluation["macro_f1"], evaluation["cutoff"]
            else:
                f1, threshold = validate(
                    student,
                    tokenizer,
                    valid_loader,
                    config.data.possible_links,
                    options.thresholds,
                )
            save_epoch(
                checkpoints / f"student-epoch-{epoch}.ckpt",
                {
                    "architecture": "word_pair_student",
                    "projection_dim": tconfig.projection_dim,
                    "model": student.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "epoch": epoch,
                    "teacher_cache_id": cache_id,
                    "initialization": initialization,
                    "threshold": threshold,
                    "validation_f1": f1,
                    "evaluation": evaluation,
                    "train_loss": total_loss / updates,
                },
            )
            if log_metrics:
                log_metrics(
                    {
                        "epoch": epoch,
                        "validation/f1": f1,
                        "validation/cutoff": threshold,
                        "train/epoch_loss": total_loss / updates,
                    },
                    epoch * len(loader),
                )
            print(
                f"Epoch {epoch} | loss {total_loss / updates:.4f} | validation link F1 {f1:.4f} "
                f"| threshold {threshold}",
                flush=True,
            )
