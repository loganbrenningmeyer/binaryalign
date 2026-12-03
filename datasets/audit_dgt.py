"""Compare semantic similarity on a repeatable sample from each DGT release.

Run after preparation. Pass a local model snapshot to --model for offline use.
"""

import argparse
import json
from itertools import combinations
from pathlib import Path

import duckdb
import numpy as np
import torch
from parallel import HERE, LANGS
from transformers import AutoModel, AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    args = parser.parse_args()
    revision = (
        None
        if Path(args.model).exists()
        else "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
    )
    model = AutoModel.from_pretrained(args.model, revision=revision).eval()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model.to(device)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=revision)
    cols = ", ".join(LANGS)
    where = " AND ".join(f"len(string_split({s}, ' ')) BETWEEN 5 AND 60" for s in LANGS)
    with duckdb.connect() as db:
        # Pre-sample by document and translation unit before ranking, keeping
        # memory bounded even when running against all 85 volumes.
        rows = db.execute(
            f"""
            SELECT release, {cols} FROM read_parquet(?)
            WHERE hash(document, unit) % 251 = 0 AND {where}
            QUALIFY row_number() OVER (PARTITION BY release ORDER BY hash(unit,document),document,unit) <= 100
            ORDER BY release, document, unit
        """,
            [str(HERE / "raw/.dgt-cache/*.parquet")],
        ).fetchall()
    texts = [s for row in rows for s in row[1:]]
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(texts), 32):
            batch = tokenizer(
                texts[start : start + 32],
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt",
            ).to(device)
            hidden = model(**batch).last_hidden_state
            mask = batch.attention_mask.unsqueeze(-1)
            pooled = (hidden * mask).sum(1) / mask.sum(1)
            chunks.append(torch.nn.functional.normalize(pooled, dim=1).cpu().numpy())
    vectors = np.concatenate(chunks).reshape(len(rows), len(LANGS), -1)
    # Compare actual translations with deliberately mismatched sentences
    # from the same release. This checks meaning beyond the language tags.
    result = {}
    for release in sorted({row[0] for row in rows}):
        v = vectors[[row[0] == release for row in rows]]
        actual, shuffled = [], []
        for i, j in combinations(range(len(LANGS)), 2):
            actual.extend((v[:, i] * v[:, j]).sum(1))
            shuffled.extend((v[:, i] * np.roll(v[:, j], 1, axis=0)).sum(1))
        result[release] = {
            "units": len(v),
            "mean_cosine": round(float(np.mean(actual)), 4),
            "low_similarity_fraction": round(float(np.mean(np.array(actual) < 0.5)), 4),
            "shuffled_mean_cosine": round(float(np.mean(shuffled)), 4),
        }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
