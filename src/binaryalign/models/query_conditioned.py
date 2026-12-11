"""Tied, bidirectional residuals on frozen contextual word vectors."""

import torch
from torch import nn

from .student import WordPairStudent


class QueryHead(nn.Module):
    def __init__(self, hidden=768, width=64, mode="attention"):
        super().__init__()
        if mode not in ("attention", "pair", "no_context"):
            raise ValueError(mode)
        self.mode = mode
        self.query = nn.Linear(hidden, width, bias=False)
        self.key = nn.Linear(hidden, width, bias=False)
        self.value = nn.Linear(hidden, width, bias=False)
        self.bias = nn.Parameter(torch.zeros(width))
        self.readout = nn.Linear(width, 1, bias=False)
        nn.init.zeros_(self.readout.weight)

    def direction(self, x, y, visible):
        q, k, v = self.query(x), self.key(y), self.value(y)
        features = q.unsqueeze(2) * v.unsqueeze(1)
        if self.mode == "attention":
            scores = (q @ k.mT) / q.size(-1) ** 0.5
            scores = scores.masked_fill(~visible, -torch.inf)
            # Fully padded queries have zero context, including after backprop.
            scores = scores.masked_fill(~visible.any(-1, keepdim=True), 0)
            context = (scores.softmax(-1) * visible) @ v
            features = features + context.unsqueeze(2)
        elif self.mode == "pair":
            # Same three projections, but no information from other candidates.
            features = features + k.unsqueeze(1)
        return self.readout(torch.tanh(features + self.bias)).squeeze(-1)

    def forward(self, source, target, visible):
        f = self.direction(source, target, visible)
        r = self.direction(target, source, visible.mT)
        return ((f + r.mT) * 0.5).masked_fill(~visible, 0)


class QueryStudent(WordPairStudent):
    """Use the student's tokenizer, word pooling and link extraction unchanged."""

    def __init__(self, base, correction):
        super().__init__(base.backbone, base.head.source_projection.out_features)
        self.head = base.head
        self.backbone.requires_grad_(False)
        self.head.requires_grad_(False)
        self.correction = correction
        self.train(False)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, *inputs):
        source, target, visible = self.word_vectors(*inputs)
        return self.head(source, target) + self.correction(
            source, target, visible
        ), visible


def restore_query_student(base, path):
    """Load a small correction checkpoint alongside its original base."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    head = QueryHead(base.backbone.config.hidden_size, state["width"], state["mode"])
    head.load_state_dict(state["head"])
    return QueryStudent(base, head.to(base.device)), state["cutoffs"]
