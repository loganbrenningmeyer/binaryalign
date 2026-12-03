"""Prepare word-labeled corpora while keeping reference token indices intact."""

import gzip
import hashlib
import json
import re
import tarfile
import zipfile
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
SPLITS = ("test", "valid", "train")


def record(source, target, links, **extra):
    return dict(
        src_words=source, tgt_words=target, alignment=sorted(set(links)), **extra
    )


def golden():
    """Keep all six language versions of a passage in the same January split."""
    valid = HERE / "processed/valid/en-fr/fr_golden.jsonl"
    held = {
        tuple(json.loads(line)["src_words"]) for line in valid.read_text(encoding="utf-8").splitlines()
    }
    with zipfile.ZipFile(RAW / "graca/golden_collection.zip") as z:
        texts = {}
        for lang in ("en", "es", "fr", "pt"):
            name = f"golden_collection/sentences/1-100-final.{lang}"
            texts[lang] = {
                int(i): s.split()
                for i, s in re.findall(
                    r"<s snum=(\d+)>(.*?)</s>", z.read(name).decode()
                )
            }
        for name in sorted(n for n in z.namelist() if n.endswith(".wa")):
            a, b = Path(name).stem.split("_")[0].split("-")
            links = defaultdict(lambda: defaultdict(set))
            for line in z.read(name).decode().splitlines():
                sid, i, j, kind = line.split()
                if kind not in ("S", "P"):
                    raise ValueError(line)
                if min(int(i), int(j)) > 0:
                    links[int(sid)][kind].add((int(i) - 1, int(j) - 1))
            for sid, words in texts[a].items():
                split = "valid" if tuple(texts["en"][sid]) in held else "train"
                annotations = links[sid]
                yield (
                    split,
                    a,
                    b,
                    "golden",
                    "gold",
                    record(
                        words,
                        texts[b][sid],
                        annotations["S"],
                        possible_alignment=sorted(annotations["S"] | annotations["P"]),
                        passage=sid,
                    ),
                )


def xlwa():
    for b in ("es", "it"):
        for original, split in [("test", "test"), ("dev", "valid"), ("train", "train")]:
            path = RAW / "xlwa" / b / (original + ".tsv")
            for line in path.read_text(encoding="utf-8").splitlines():
                src, tgt, labels = line.split("\t")
                links = [tuple(map(int, pair.split("-"))) for pair in labels.split()]
                yield (
                    split,
                    "en",
                    b,
                    "xlwa",
                    "silver" if split == "train" else "gold",
                    record(src.split(), tgt.split(), links),
                )


def pado():
    with gzip.open(RAW / "pado/corrected_alignment.gz", "rt", encoding="ascii") as f:
        for line in f:
            sid = line.strip()
            src, tgt, align = [s.strip() for s in islice(f, 3)]
            links = []
            for field in align.split("\t"):
                i, js = field.split(":")
                for j in map(int, js.split()):
                    if int(i) and j:  # BLINKER indices start at one. Zero marks NULL.
                        links.append((int(i) - 1, j - 1))
            bucket = int(hashlib.sha256(src.casefold().encode()).hexdigest(), 16) % 10
            split = "test" if bucket == 0 else "valid" if bucket == 1 else "train"
            yield (
                split,
                "en",
                "de",
                "pado",
                "gold",
                record(src.split(), tgt.split(), links, passage=sid),
            )


def kftt_words(text):
    # KFTT uses literal ASCII space delimiters. The ideographic space can
    # occupy an annotated token position, even though the reader cannot tap it.
    words = []
    indices = []
    for token in text.split(" "):
        if token.strip():
            indices.append(len(words))
            words.append(token)
        else:
            indices.append(None)
    return words, indices


def kftt():
    # The upstream dev and test files concatenate the 15 numbered articles.
    with tarfile.open(RAW / "kftt-alignments.tar.gz") as tar:
        for article in range(1, 16):
            columns = []
            for key in ("english", "japanese", "align"):
                name = f"kftt-alignments/data/{key}-{article:03}.txt"
                columns.append(tar.extractfile(name).read().decode().splitlines())
            split = "train" if article <= 7 else "valid" if article == 8 else "test"
            for en, ja, labels in zip(*columns, strict=True):
                source, en_indices = kftt_words(en)
                target, ja_indices = kftt_words(ja)
                links = []
                for label in labels.split():
                    j, i = map(int, label.split("-"))
                    if not (0 <= i < len(en_indices) and 0 <= j < len(ja_indices)):
                        raise ValueError(
                            f"KFTT article {article} has invalid link {label}"
                        )
                    src, tgt = en_indices[i], ja_indices[j]
                    if src is not None and tgt is not None:
                        links.append((src, tgt))
                yield (
                    split,
                    "en",
                    "ja",
                    "kftt",
                    "gold",
                    record(source, target, links, article=article),
                )


def legacy():
    for split in ("train", "valid"):
        base = HERE / "processed" / split
        for entry in json.loads((base / "manifest.json").read_text(encoding="utf-8"))["data"]:
            name = entry["name"]
            if name == "kftt" or name.endswith("_golden"):
                continue
            for line in (base / entry["rel_path"]).read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                if name == "hindi":
                    row["alignment"] = [p for p in row["alignment"] if -1 not in p]
                yield split, entry["src_lang"], entry["tgt_lang"], name, "gold", row


def prepare(out):
    buckets = defaultdict(list)
    rejected = Counter()
    for source in [legacy, kftt, golden, pado, xlwa]:
        for split, a, b, name, quality, row in source():
            labels = row.get("possible_alignment", row["alignment"])
            if any(
                not (0 <= i < len(row["src_words"]) and 0 <= j < len(row["tgt_words"]))
                for i, j in labels
            ):
                if name != "hindi":
                    raise ValueError(f"Unexpected out-of-bounds label: {name} {row}")
                rejected[f"{name}/invalid_indices"] += 1
                continue
            buckets[split, a, b, name, quality].append(row)
    seen = set()
    manifests = {s: [] for s in SPLITS}
    for (
        split
    ) in SPLITS:  # Reserve test, then validation before admitting training rows.
        for (section, a, b, name, quality), rows in sorted(buckets.items()):
            if split != section:
                continue
            path = Path(f"{a}-{b}", name + ".jsonl")
            dest = out / split / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            counts = Counter()
            with dest.open("w", encoding="utf8") as f:
                for row in rows:
                    pair = (
                        a,
                        b,
                        " ".join(row["src_words"]).casefold(),
                        " ".join(row["tgt_words"]).casefold(),
                    )
                    if pair in seen:
                        rejected[f"{name}/{split}_duplicate"] += 1
                        continue
                    seen.add(pair)
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    counts.update(
                        num_sentence_pairs=1,
                        num_alignments=len(row["alignment"]),
                        num_instances=len(row["src_words"]),
                        num_target_words=len(row["tgt_words"]),
                    )
            manifests[split].append(
                dict(
                    name=name,
                    rel_path=path.as_posix(),
                    src_lang=a,
                    tgt_lang=b,
                    supervision=quality,
                    **counts,
                )
            )
        entries = manifests[split]
        (out / split / "manifest.json").write_text(
            json.dumps({"data": entries}, indent=2) + "\n"
        )
        both = []
        for entry in entries:
            both.extend(
                [
                    entry,
                    dict(
                        entry,
                        src_lang=entry["tgt_lang"],
                        tgt_lang=entry["src_lang"],
                        reverse=True,
                        num_instances=entry["num_target_words"],
                        num_target_words=entry["num_instances"],
                    ),
                ]
            )
        (out / split / "bidirectional.json").write_text(
            json.dumps({"data": both}, indent=2) + "\n"
        )
    (out / "excluded.json").write_text(json.dumps(rejected, indent=2) + "\n")
