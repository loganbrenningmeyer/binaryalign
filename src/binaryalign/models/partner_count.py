"""One-pass residual word-pair scorer with endpoint count distributions."""

import torch
from torch import nn

from .student import WordPairStudent


def competitor_gap(scores, visible):
    """Logit minus best other visible candidate on the last axis."""
    if scores.size(-1) < 2:
        return torch.zeros_like(scores)
    values, indices = scores.masked_fill(~visible, -torch.inf).topk(2, dim=-1)
    positions = torch.arange(scores.size(-1), device=scores.device)
    other = torch.where(positions == indices[..., :1], values[..., 1:], values[..., :1])
    return torch.where(visible & other.isfinite(), scores - other, 0.0)


class PartnerCountStudent(WordPairStudent):
    def __init__(self, backbone, projection_dim=128):
        super().__init__(backbone, projection_dim)
        width = backbone.config.hidden_size
        self.source_count = nn.Linear(width, 4)
        self.target_count = nn.Linear(width, 4)
        self.adjustment = nn.Sequential(nn.Linear(11, 16), nn.ReLU(), nn.Linear(16, 1))
        nn.init.zeros_(self.adjustment[-1].weight)
        nn.init.zeros_(self.adjustment[-1].bias)

    def score_components(self, *inputs, **kwargs):
        source, target, visible = self.word_vectors(*inputs, **kwargs)
        base = self.head(source, target)
        row_gap = competitor_gap(base, visible)
        col_gap = competitor_gap(base.mT, visible.mT).mT
        source_count = self.source_count(source)
        target_count = self.target_count(target)
        features = torch.cat(
            (
                torch.stack((base, row_gap, col_gap), dim=-1),
                source_count.softmax(-1)
                .unsqueeze(2)
                .expand(-1, -1, target.size(1), -1),
                target_count.softmax(-1)
                .unsqueeze(1)
                .expand(-1, source.size(1), -1, -1),
            ),
            dim=-1,
        )
        return (
            base + self.adjustment(features).squeeze(-1),
            visible,
            source_count,
            target_count,
            base,
        )

    def score_with_counts(self, *inputs, **kwargs):
        return self.score_components(*inputs, **kwargs)[:4]

    def forward(self, *inputs, **kwargs):
        scores, visible, _, _ = self.score_with_counts(*inputs, **kwargs)
        return scores, visible
