import torch

from binaryalign.tokenization import BinaryAlignTokenizer


class BinaryAlignCollator:
    """Create token labels and the target mask used to grade those labels."""

    def __init__(self, tokenizer: BinaryAlignTokenizer, possible_links: str = "negative"):
        if possible_links not in ("positive", "ignore", "negative"):
            raise ValueError("possible_links must be positive, ignore, or negative")
        self.tokenizer = tokenizer
        self.possible_links = possible_links

    def __call__(self, batch: list[dict]):
        src_batch = [x["src_words"] for x in batch]
        tgt_batch = [x["tgt_words"] for x in batch]
        src_idxs = [x["src_word_idx"] for x in batch]

        # ----------
        # Encode marked source words / get target mask
        # ----------
        encoding = self.tokenizer.encode_marked_batch(src_batch, tgt_batch, src_idxs)
        tgt_mask = (encoding["token_type_ids"] == 1)

        input_ids = encoding["input_ids"] # (B, L)
        attention_mask = encoding["attention_mask"] # (B, L)
        B, L = input_ids.shape

        # ----------
        # Create alignment labels
        # ----------
        labels = torch.zeros((B, L), dtype=torch.float32)

        for b, example in enumerate(batch):
            sure = example["tgt_word_idxs"]
            possible_only = example.get("possible_only_tgt_word_idxs", ())
            for l, word_idx in enumerate(encoding.word_ids(b)):
                if word_idx is None or not tgt_mask[b, l]:
                    continue
                if word_idx in sure:
                    labels[b, l] = 1.0
                elif word_idx in possible_only:
                    if self.possible_links == "positive":
                        labels[b, l] = 1.0
                    elif self.possible_links == "ignore":
                        tgt_mask[b, l] = False

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "target_mask": tgt_mask,
            "labels": labels
        }
