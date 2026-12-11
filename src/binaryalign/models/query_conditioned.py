"""Tied, bidirectional residuals on frozen contextual word vectors."""

import torch
from torch import nn

from .student import WordPairStudent

MODES = ("pair", "attention", "no_context", "pair_attention", "fusion")


class QueryHead(nn.Module):
    def __init__(self, hidden=768, width=64, mode="attention"):
        super().__init__()
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.query = nn.Linear(hidden, width, bias=False)
        self.key = nn.Linear(hidden, width, bias=False)
        self.value = nn.Linear(hidden, width, bias=False)
        self.bias = nn.Parameter(torch.zeros(width))
        if mode == "fusion":
            self.combine = nn.Linear(3 * width, 32)
            self.readout = nn.Linear(32, 1)
            nn.init.zeros_(self.readout.bias)
        else:
            self.readout = nn.Linear(width, 1, bias=False)
        nn.init.zeros_(self.readout.weight)

    def hidden(self, x, y, visible):
        q, k, v = self.query(x), self.key(y), self.value(y)
        features = q.unsqueeze(2) * v.unsqueeze(1)
        if self.mode in ("attention", "pair_attention", "fusion"):
            scores = (q @ k.mT) / q.size(-1) ** 0.5
            scores = scores.masked_fill(~visible, -torch.inf)
            # Fully padded queries have zero context, including after backprop.
            scores = scores.masked_fill(~visible.any(-1, keepdim=True), 0)
            context = (scores.softmax(-1) * visible) @ v
            features = features + context.unsqueeze(2)
        if self.mode in ("pair", "pair_attention"):
            # Add the candidate key directly, even when context is also used.
            features = features + k.unsqueeze(1)
        return torch.tanh(features + self.bias)

    def direction(self, x, y, visible):
        if self.mode == "fusion":
            raise ValueError("Fusion requires both directions. Use forward().")
        return self.readout(self.hidden(x, y, visible)).squeeze(-1)

    def forward(self, source, target, visible):
        if self.mode == "fusion":
            # Transpose word axes only. Each cell retains both hidden vectors.
            f = self.hidden(source, target, visible)
            r = self.hidden(target, source, visible.mT).transpose(1, 2)
            features = torch.cat(((f + r) * 0.5, (f - r).abs(), f * r), dim=-1)
            delta = self.readout(torch.relu(self.combine(features))).squeeze(-1)
            return delta.masked_fill(~visible, 0)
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
