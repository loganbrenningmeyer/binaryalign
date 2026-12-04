"""Cache frozen teacher predictions for word-pair distillation."""

import hashlib
import json

import numpy as np
import torch


@torch.no_grad()
def teacher_scores(teacher, tokenizer, source, target, chunk):
    # NaN distinguishes truncation/missing queries from actual zero probabilities.
    result = np.full((len(source), len(target)), np.nan, dtype=np.float32)

    for start in range(0, len(source), chunk):
        indices = list(range(start, min(start + chunk, len(source))))
        batch = tokenizer.encode_marked_batch(
            [source] * len(indices), [target] * len(indices), indices
        )
        input_ids = batch.input_ids.to(teacher.device)
        attention_mask = batch.attention_mask.to(teacher.device)
        logits = teacher(input_ids, attention_mask)
        scores = logits.sigmoid().cpu().numpy()

        # ----------
        # Reduce each marked row to its strongest subword score per target word
        # ----------
        for r, i in enumerate(indices):
            tokens = list(zip(batch.sequence_ids(r), batch.word_ids(r)))
            # Both markers and the queried word must survive truncation.
            if not all((0, word) in tokens for word in (i, i + 1, i + 2)):
                continue

            for t, (side, word) in enumerate(tokens):
                if side == 1 and word is not None:
                    result[i, word] = np.fmax(result[i, word], scores[r, t])

    return result


def cache_fingerprint(path, tokenizer):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    digest.update(tokenizer.tokenizer.backend_tokenizer.to_str().encode())
    digest.update(f"word-max-v1:{tokenizer.max_length}".encode())

    return digest.hexdigest()


class ScoreCache:
    """Persist one word-score matrix per ordered pair, scoped to a teacher and tokenizer."""

    def __init__(self, db, teacher, tokenizer, chunk):
        self.db = db
        self.teacher = teacher
        self.tokenizer = tokenizer
        self.chunk = chunk

        db.execute(
            "CREATE TABLE IF NOT EXISTS scores (pair BLOB PRIMARY KEY, scores BLOB NOT NULL)"
        )

    def get(self, source, target):
        key = hashlib.sha256(
            json.dumps([source, target], ensure_ascii=False).encode()
        ).digest()
        hit = self.db.execute(
            "SELECT scores FROM scores WHERE pair=?", (key,)
        ).fetchone()
        if hit:
            return np.frombuffer(hit[0], np.float32).reshape(len(source), len(target))

        # -- Only missing pairs need a marked-word backbone pass
        scores = teacher_scores(
            self.teacher, self.tokenizer, source, target, self.chunk
        )
        self.db.execute(
            "INSERT OR IGNORE INTO scores VALUES (?, ?)", (key, scores.tobytes())
        )
        return scores
