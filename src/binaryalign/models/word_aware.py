"""Refine all link logits using other plausible partners' contextual vectors."""

import torch
from torch import nn

from .student import WordPairStudent


def other_context(scores, visible, values):
    """Attention over the top four visible partners, excluding the current cell."""
    b, n, m = scores.shape
    if m == 0:
        return values.new_zeros(b, n, m, values.size(-1))
    logits, indices = scores.masked_fill(~visible, -torch.inf).topk(min(4, m), -1)
    vectors = values[torch.arange(b, device=scores.device)[:, None, None], indices]
    allowed = (
        indices.unsqueeze(2)
        != torch.arange(m, device=scores.device)[None, None, :, None]
    ) & logits.isfinite().unsqueeze(2)
    masked = logits.unsqueeze(2).expand_as(allowed).masked_fill(~allowed, -torch.inf)
    weights = (
        masked.masked_fill(~allowed.any(-1, keepdim=True), 0).softmax(-1) * allowed
    )
    return weights @ vectors


class WordAwareStudent(WordPairStudent):
    def __init__(self, backbone, projection_dim, auxiliary_counts=False):
        super().__init__(backbone, projection_dim)
        width = backbone.config.hidden_size
        self.source_features = nn.Linear(width, 16)
        self.target_features = nn.Linear(width, 16)
        self.refine = nn.Sequential(nn.Linear(65, 32), nn.ReLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)
        self.auxiliary_counts = auxiliary_counts
        if auxiliary_counts:
            self.source_count = nn.Linear(width, 4)
            self.target_count = nn.Linear(width, 4)

    def score_with_counts(self, *inputs):
        s, t, mask = self.word_vectors(*inputs)
        base = self.head(s, t)
        sv, tv = self.source_features(s), self.target_features(t)
        features = torch.cat(
            (
                base.unsqueeze(-1),
                sv.unsqueeze(2).expand(-1, -1, t.size(1), -1),
                tv.unsqueeze(1).expand(-1, s.size(1), -1, -1),
                other_context(base, mask, tv),
                other_context(base.mT, mask.mT, sv).transpose(1, 2),
            ),
            -1,
        )
        logits = base + self.refine(features).squeeze(-1)
        if self.auxiliary_counts and self.training:
            return logits, mask, self.source_count(s), self.target_count(t)
        return logits, mask, None, None

    def forward(self, *inputs):
        return self.score_with_counts(*inputs)[:2]
