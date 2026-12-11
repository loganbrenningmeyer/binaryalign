"""Evaluate the January multilingual split and time warm alignment inference."""

import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from binaryalign.inference.align import BinaryAlign
from binaryalign.models import WordPairStudent
from binaryalign.models.student import encode_pairs
from binaryalign.training.student import gold_targets


def pair_key(row):
    # -- Sorting also catches a validation pair stored in reverse order.
    return tuple(
        sorted(" ".join(row[key]).casefold() for key in ("src_words", "tgt_words"))
    )


def manifest_rows(path):
    path = Path(path)
    for shard in json.loads(path.read_text(encoding="utf-8"))["data"]:
        with (path.parent / shard["rel_path"]).open(encoding="utf8") as stream:
            for line in stream:
                row = json.loads(line)
                if row["src_words"] and row["tgt_words"]:
                    yield shard, row


def validation_rows(train_manifest, valid_manifest, extra_train_manifests=()):
    seen = set()
    for path in (train_manifest, *extra_train_manifests):
        seen.update(pair_key(row) for _, row in manifest_rows(path))
    rows, totals, removed = [], Counter(), Counter()

    for shard, row in manifest_rows(valid_manifest):
        source, target = shard["src_lang"], shard["tgt_lang"]
        direction = f"{source}-{target}"
        totals[direction] += 1
        overlap = pair_key(row) in seen
        removed[direction] += int(overlap)

        # -- Count the overlap once in the audit, then evaluate both orientations.
        rows.append(dict(row, direction=direction, overlap=overlap))
        rows.append(
            {
                "src_words": row["tgt_words"],
                "tgt_words": row["src_words"],
                "alignment": [(j, i) for i, j in row["alignment"]],
                "possible_alignment": [
                    (j, i) for i, j in row.get("possible_alignment", [])
                ],
                "direction": f"{target}-{source}",
                "overlap": overlap,
            }
        )

    missing = [d for d in totals if totals[d] == removed[d]]
    if missing or not rows:
        raise ValueError(f"Empty filtered validation direction(s): {missing}")
    return rows, {
        d: {"original": n, "excluded": removed[d], "retained": n - removed[d]}
        for d, n in totals.items()
    }


@torch.inference_mode()
def probabilities(model, tokenizer, row):
    source, target = row["src_words"], row["tgt_words"]
    scores = np.full((len(source), len(target)), -np.inf, dtype=np.float32)
    if isinstance(model, WordPairStudent):
        logits, valid = model(
            *encode_pairs(tokenizer, [source], [target], model.device)
        )
        visible = logits[0].sigmoid().masked_fill(~valid[0], -torch.inf).cpu().numpy()
        scores[: visible.shape[0], : visible.shape[1]] = visible
    else:
        # -- Mirror the deployed marked-word decoder, including its truncation behavior.
        encoding, ids, attention, target_mask = BinaryAlign(
            model, tokenizer
        ).create_batch(source, target)
        # -- Cap the baseline evaluation batch on long sentences.
        for start in range(0, len(source), 16):
            chunk = slice(start, start + 16)
            _, probs, mask = model.predict(
                ids[chunk], attention[chunk], target_mask[chunk]
            )
            probs, mask = probs.cpu().numpy(), mask.cpu().numpy()
            for offset, valid in enumerate(mask):
                i = start + offset
                word_ids = encoding.word_ids(i)
                for pos in np.flatnonzero(valid):
                    j = word_ids[pos]
                    if j is not None:
                        scores[i, j] = max(scores[i, j], probs[offset, pos])
    return scores


def evaluate(model, tokenizer, rows, thresholds, policy):
    model.eval()
    cutoffs = np.asarray(thresholds, dtype=np.float32)
    counts = defaultdict(lambda: np.zeros((len(cutoffs), 3), dtype=np.int64))

    for row in rows:
        scores = probabilities(model, tokenizer, row)
        labels = gold_targets([row], (1, *scores.shape), policy, "cpu")[0].numpy()
        # -- Missing scores never make a prediction. Truncated gold links still count.
        gold = np.sort(scores[labels == 1])
        observed = np.sort(scores[labels >= 0])
        hits = len(gold) - gold.searchsorted(cutoffs)
        predicted = len(observed) - observed.searchsorted(cutoffs)
        counts_row = np.column_stack((hits, predicted, np.full_like(hits, len(gold))))
        counts["historical", row["direction"]] += counts_row
        if not row["overlap"]:
            counts["filtered", row["direction"]] += counts_row

    curves = {}
    for split in ("filtered", "historical"):
        per_direction = {}
        for (name, direction), values in sorted(counts.items()):
            if name == split:
                hits, predicted, gold = values.T
                per_direction[direction] = (
                    2 * hits / np.maximum(1, predicted + gold)
                ).tolist()
        curves[split] = per_direction

    macro = np.mean(list(curves["filtered"].values()), axis=0)
    # -- Prefer the higher cutoff when several have identical macro F1.
    best = max(range(len(cutoffs)), key=lambda i: (macro[i], thresholds[i]))
    return {
        "cutoff": float(thresholds[best]),
        "macro_f1": float(macro[best]),
        "cutoffs": list(thresholds),
        "macro_curve": macro.tolist(),
        "directions": curves,
    }


def benchmark_pages(rows, target_words=250, max_pages=4):
    # -- Assemble fixed workloads from retained EN→FR pairs in manifest order.
    pages, page, words = [], [], 0
    for row in rows:
        if row["overlap"] or row["direction"] != "en-fr":
            continue
        page.append(row)
        words += len(row["src_words"])
        if words >= target_words:
            pages.append(page)
            page, words = [], 0
            if len(pages) == max_pages:
                break
    if page and (not pages or words >= target_words // 2):
        pages.append(page)
    if not pages:
        raise ValueError("No retained English–French pairs for the benchmark")
    return pages


@torch.inference_mode()
def benchmark(model, tokenizer, pages, cutoff, device, repeats):
    model.to(device).eval()
    aligner = BinaryAlign(model, tokenizer)

    def synchronize():
        if device.startswith("cuda"):
            torch.cuda.synchronize(device)
        elif device == "mps":
            torch.mps.synchronize()

    def run_page(page):
        for row in page:
            aligner.align_sentence_pair(row["src_words"], row["tgt_words"], cutoff)

    run_page(pages[0])
    samples = []
    for _ in range(repeats):
        for page in pages:
            synchronize()
            start = time.perf_counter()
            run_page(page)
            synchronize()
            samples.append(time.perf_counter() - start)

    words = sum(len(row["src_words"]) for page in pages for row in page)
    return {
        "median_s": float(np.median(samples)),
        "p95_s": float(np.percentile(samples, 95)),
        "words_per_s": words * repeats / sum(samples),
        "samples_s": samples,
        "page_source_words": [sum(len(r["src_words"]) for r in p) for p in pages],
    }
