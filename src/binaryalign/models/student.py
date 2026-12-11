"""Single-pass, multilingual word-pair alignment."""

import torch
from torch import nn
from transformers import AutoConfig, AutoModel


def checkpoint_backbone(model_name, vocab_size):
    """A checkpoint supplies all weights, including the marker embeddings."""
    config = AutoConfig.from_pretrained(model_name)
    config.vocab_size = vocab_size
    return AutoModel.from_config(config)


def encode_pairs(tokenizer, sources, targets, device):
    encoding = tokenizer.encode_batch(sources, targets)

    # ----------
    # Map each subword to a sentence-local word index on each side
    # ----------
    word_maps = []
    widths = []
    for side in (0, 1):
        rows = [
            [
                word if sequence == side and word is not None else -1
                for word, sequence in zip(
                    encoding.word_ids(i), encoding.sequence_ids(i)
                )
            ]
            for i in range(len(sources))
        ]

        # -- Use the visible width after truncation, including gaps in word IDs
        widths.append(max(max(row) for row in rows) + 1)
        word_maps.append(torch.tensor(rows, device=device))

    return (
        encoding.input_ids.to(device),
        encoding.attention_mask.to(device),
        *word_maps,
        *widths,
    )


def pool_words(hidden, word_ids, width):
    # Slot zero absorbs padding, special tokens and the opposite sentence.
    slots = word_ids.unsqueeze(-1) + 1
    sums = hidden.new_zeros(hidden.size(0), width + 1, hidden.size(2))
    counts = hidden.new_zeros(hidden.size(0), width + 1, 1)

    sums.scatter_add_(1, slots.expand_as(hidden), hidden)
    counts.scatter_add_(1, slots, torch.ones_like(slots, dtype=hidden.dtype))

    pooled = sums[:, 1:] / counts[:, 1:].clamp_min(1)
    visible = counts[:, 1:, 0] > 0

    return pooled, visible


class WordPairHead(nn.Module):
    """Use the same source and target projections for every language pair."""

    def __init__(self, hidden_dim, projection_dim):
        super().__init__()
        self.source_projection = nn.Linear(hidden_dim, projection_dim, bias=False)
        self.target_projection = nn.Linear(hidden_dim, projection_dim, bias=False)
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(self, source, target):
        # -- (B, source words, D) x (B, D, target words)
        queries = self.source_projection(source)
        keys = self.target_projection(target)

        return queries @ keys.transpose(1, 2) + self.bias


class WordPairStudent(nn.Module):
    """Encode one unmarked sentence pair per example and score its word pairs."""

    def __init__(self, backbone, projection_dim=128):
        super().__init__()
        self.backbone = backbone
        self.head = WordPairHead(backbone.config.hidden_size, projection_dim)

    @property
    def device(self):
        return self.head.bias.device

    def word_vectors(self, ids, attention, src_ids, tgt_ids, src_width, tgt_width):
        outputs = self.backbone(input_ids=ids, attention_mask=attention)
        hidden = outputs.last_hidden_state  # (B, subword tokens, hidden size)

        # ----------
        # Mean-pool subwords into source and target word vectors
        # ----------
        source, src_valid = pool_words(hidden, src_ids, src_width)
        target, tgt_valid = pool_words(hidden, tgt_ids, tgt_width)

        return source, target, src_valid.unsqueeze(2) & tgt_valid.unsqueeze(1)

    def forward(self, *inputs, **kwargs):
        source, target, valid = self.word_vectors(*inputs, **kwargs)
        return self.head(source, target), valid

    @torch.inference_mode()
    def links(self, tokenizer, source, target, threshold):
        if not source or not target:
            return {}, {}

        self.eval()
        inputs = encode_pairs(tokenizer, [source], [target], self.device)
        logits, valid = self(*inputs)
        hits = valid[0] & (logits[0].sigmoid() >= threshold)

        # -- Each link contributes to both sentence-local lookup maps
        forward, inverse = {}, {}
        for i, j in hits.nonzero().tolist():
            forward.setdefault(i, []).append(j)
            inverse.setdefault(j, []).append(i)

        return forward, inverse
