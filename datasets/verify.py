"""Validate every prepared shard and the indices exposed by the training loader."""

import json
from pathlib import Path

import pyarrow.parquet as pq

from binaryalign.data.dataset import LanguagePairDataset


def main():
    root = Path(__file__).resolve().parent / "prepared"
    seen = set()
    for split in ("test", "valid", "train"):
        folder = root / split
        entries = json.loads((folder / "manifest.json").read_text())["data"]
        directions = json.loads((folder / "bidirectional.json").read_text())["data"]
        assert len(directions) == 2 * len(entries)
        for pos, entry in enumerate(entries):
            forward, reverse = directions[2 * pos : 2 * pos + 2]
            assert forward == entry and reverse["reverse"]
            assert reverse["rel_path"] == entry["rel_path"]
            assert (reverse["src_lang"], reverse["tgt_lang"]) == (
                entry["tgt_lang"],
                entry["src_lang"],
            )
            path = folder / entry["rel_path"]
            dataset = LanguagePairDataset(path, reverse=True)
            assert len(dataset) == reverse["num_instances"]
            rows = links = instances = 0
            with path.open() as f:
                for row_index, line in enumerate(f):
                    row = json.loads(line)
                    src, tgt = row["src_words"], row["tgt_words"]
                    key = (
                        entry["src_lang"],
                        entry["tgt_lang"],
                        " ".join(src).casefold(),
                        " ".join(tgt).casefold(),
                    )
                    assert key not in seen, (path, row_index)
                    seen.add(key)
                    assert all(t.strip() for t in src + tgt)
                    sure = {tuple(link) for link in row["alignment"]}
                    possible = {
                        tuple(link)
                        for link in row.get("possible_alignment", row["alignment"])
                    }
                    assert sure <= possible and all(
                        0 <= i < len(src) and 0 <= j < len(tgt) for i, j in possible
                    )
                    assert (
                        dataset.src_sentences[row_index] == tgt
                        and dataset.tgt_sentences[row_index] == src
                    )
                    assert set(dataset.alignments[row_index]) == {
                        (j, i) for i, j in sure
                    }
                    reverse_possible_only = dataset.possible_only[row_index]
                    assert {(i, j) for i, js in reverse_possible_only.items() for j in js} == {
                        (j, i) for i, j in possible - sure
                    }
                    rows += 1
                    links += len(sure)
                    instances += len(src)
            assert (rows, links, instances) == tuple(
                entry[k]
                for k in ("num_sentence_pairs", "num_alignments", "num_instances")
            )
        print(f"{split}: validated {len(entries)} word-labeled shards")
    parallel = root / "parallel"
    for name in ("tatoeba", "dgt"):
        entries = json.loads((parallel / f"{name}.json").read_text())
        assert len({(e["src_lang"], e["tgt_lang"]) for e in entries}) == 10
        for entry in entries:
            file = pq.ParquetFile(parallel / entry["rel_path"])
            assert {"source", "target"} <= set(file.schema.names)
            assert file.metadata.num_rows == entry["num_sentence_pairs"]
            if name == "dgt":
                assert sum(entry["by_release"].values()) == file.metadata.num_rows
        print(f"{name}: verified row counts for all ten language pairs")


if __name__ == "__main__":
    main()
