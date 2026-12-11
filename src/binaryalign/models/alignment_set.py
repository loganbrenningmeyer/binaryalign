"""Structured alignment energy over selected edges and their endpoint neighborhoods."""

import torch
from torch import nn


class Neighborhood(nn.Module):
    def __init__(self, hidden, width):
        super().__init__()
        self.embed = nn.Linear(hidden, width)
        self.empty = nn.Parameter(torch.zeros(width))
        self.score = nn.Sequential(
            nn.Linear(hidden + width + 1, width), nn.Tanh(), nn.Linear(width, 1)
        )
        nn.init.zeros_(self.score[-1].weight)
        nn.init.zeros_(self.score[-1].bias)

    def forward(self, anchors, partners, graphs):
        degree = graphs.sum(-1, keepdim=True)
        pooled = graphs @ self.embed(partners).tanh()
        pooled = torch.where(degree > 0, pooled, self.empty)
        features = torch.cat((anchors.expand(len(graphs), -1, -1), pooled, degree), -1)
        return self.score(features).sum(dim=(-2, -1))


class AlignmentSetHead(nn.Module):
    def __init__(self, hidden, width=32):
        super().__init__()
        self.rows = Neighborhood(hidden, width)
        self.columns = Neighborhood(hidden, width)

    def forward(self, source, target, edges, graphs):
        graphs = graphs.to(edges.dtype)
        return (
            (graphs * edges).sum((-2, -1))
            + self.rows(source, target, graphs)
            + self.columns(target, source, graphs.mT)
        )

    @torch.no_grad()
    def decode(self, source, target, edges, visible, steps=8, shortlist=6):
        graph = (edges >= 0) & visible
        for _ in range(steps):
            # Shortlist the weakest accepted and strongest rejected base edges.
            choices = []
            for mask in (graph, visible & ~graph):
                ids = mask.flatten().nonzero().flatten()
                order = edges.flatten()[ids].abs().argsort()
                choices.append(ids[order[:shortlist]])
            ids = torch.cat(choices)
            if not len(ids):
                break
            pairs = torch.combinations(ids) if len(ids) > 1 else ids.new_empty((0, 2))
            edits = torch.cat((torch.stack((ids, ids), 1), pairs))
            best = graph
            best_score = self(source, target, edges, graph[None])[0]
            for chunk in edits.split(16):
                candidates = graph.flatten().repeat(len(chunk), 1)
                candidates.scatter_(1, chunk, ~candidates.gather(1, chunk))
                candidates = candidates.view(-1, *graph.shape)
                scores = self(source, target, edges, candidates)
                idx = scores.argmax()
                if scores[idx] > best_score + 1e-5:
                    best_score, best = scores[idx], candidates[idx]
            if best is graph:
                break
            graph = best
        return graph
