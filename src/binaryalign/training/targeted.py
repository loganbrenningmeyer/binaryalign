"""Matched-budget examples and gold-masked objectives for targeted fine-tuning."""

import random
from collections import Counter, defaultdict

import torch
from torch.nn import functional as F

from binaryalign.models.word_aware import WordAwareStudent

from .evaluate_partner_count import joined_rows
from .partner_count import batch_inputs, count_targets, ranking_loss
from .student import gold_targets


def targeted_epoch(rows, seed):
    rng = random.Random(seed)
    groups = defaultdict(list)
    for row in rows:
        groups[row["direction"]].append(row)
    mixed = []
    for group in groups.values():
        group = group.copy()
        rng.shuffle(group)
        joins = list(joined_rows(group))
        multi = [
            r
            for r in group
            if any(
                max(
                    Counter(e[axis] for e in set(map(tuple, r["alignment"]))).values(),
                    default=0,
                )
                > 1
                for axis in (0, 1)
            )
        ]
        nj = min(len(joins), len(group) // 4)
        nm = len(group) // 4 if multi else 0
        mixed.extend(group[: len(group) - nj - nm])
        mixed.extend(joins[:nj])
        mixed.extend(rng.choices(multi, k=nm) if nm else [])
    return mixed


def mined_loss(logits, mask, positive):
    # One hardest candidate per eligible endpoint keeps long rows from dominating.
    eligible = mask.any(-1)
    if not eligible.any():
        return logits.sum() * 0
    violation = -logits if positive else logits
    return F.softplus(
        violation.masked_fill(~mask, -torch.inf).amax(-1)[eligible]
    ).mean()


def targeted_loss(model, tok, batch, opts):
    inputs = batch_inputs(tok, batch, model.device)
    if isinstance(model, WordAwareStudent):
        z, visible, src, tgt = model.score_with_counts(*inputs)
    else:
        z, visible = model(*inputs)
        src = tgt = None
    labels = gold_targets(batch, z.shape, "ignore", model.device)
    known = visible & (labels >= 0)
    if not known.any():
        return None
    loss = F.binary_cross_entropy_with_logits(z[known], labels[known])
    for logits, gold, mask, bins, key in (
        (z, labels, visible, src, "tgt_words"),
        (z.mT, labels.mT, visible.mT, tgt, "src_words"),
    ):
        sure = mask & (gold == 1)
        negative = mask & (gold == 0)
        hard_positive = sure & (sure.sum(-1, keepdim=True) > 1)
        loss = loss + opts.mine_weight * 0.5 * (
            mined_loss(logits, hard_positive, True)
            + mined_loss(logits, negative, False)
        )
        if opts.rank_weight:
            loss = loss + 0.5 * opts.rank_weight * ranking_loss(
                logits, gold, mask, opts.temperature
            )
        if bins is not None:
            degree, complete = count_targets(batch, gold, mask, key)
            if complete.any():
                loss = loss + 0.5 * opts.count_weight * F.cross_entropy(
                    bins[complete], degree[complete].clamp_max(3)
                )
    return loss
