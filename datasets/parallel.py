"""Build text-only parallel corpora for subsequent word annotation."""

import bz2
import io
import json
import os
import re
import shutil
import tempfile
import zipfile
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
from lxml import etree as ET

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
LANGS = {"en": "eng", "de": "deu", "it": "ita", "fr": "fra", "es": "spa"}
XML_LANG = "{http://www.w3.org/XML/1998/namespace}lang"
SCHEMA = pa.schema(
    [(col, pa.string()) for col in ["release", "document", *LANGS]]
    + [("unit", pa.int32())]
)


def archive_rows(archive):
    with zipfile.ZipFile(archive) as z:
        docs = [name for name in z.namelist() if name.lower().endswith(".tmx")]
        if not docs:
            raise ValueError(f"No TMX documents in {archive}")
        for name in docs:
            with z.open(name) as f:
                stream = f
                if archive.name.startswith("Volume_"):
                    # The 2007 XML includes C0 controls forbidden by XML 1.0.
                    # Replace only those code points; keep XML parsing strict.
                    xml = re.sub(
                        r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", f.read().decode("utf-16")
                    )
                    stream = io.BytesIO(xml.encode("utf-16"))
                units = ET.iterparse(
                    stream,
                    events=("end",),
                    tag="tu",
                    load_dtd=False,
                    no_network=True,
                    resolve_entities=False,
                )
                for pos, (_, unit) in enumerate(units):
                    parts = {}
                    for version in unit.iterchildren("tuv"):
                        language = (
                            (version.get(XML_LANG) or version.get("lang") or "")
                            .lower()
                            .split("-")[0]
                        )
                        if language not in LANGS:
                            continue
                        seg = version.find("seg")
                        if seg is not None:
                            txt = " ".join("".join(seg.itertext()).split())
                            parts[language] = txt
                    yield name, pos, parts
                    unit.clear()
                    while unit.getprevious() is not None:
                        del unit.getparent()[0]


def prepare_archive(task):
    name, release, path = task
    if path.exists():
        return
    temp = path.with_suffix(".part")
    rows = []
    with pq.ParquetWriter(temp, SCHEMA, compression="zstd") as writer:
        for document, pos, parts in archive_rows(RAW / "dgt" / name):
            if len(parts) < 2:
                continue
            rows.append(dict(parts, document=document, unit=pos, release=release))
            if len(rows) == 4096:
                writer.write_table(pa.Table.from_pylist(rows, schema=SCHEMA))
                rows.clear()
        if rows:
            writer.write_table(pa.Table.from_pylist(rows, schema=SCHEMA))
    os.replace(temp, path)


def cache_dgt(cache, workers=5):
    urls = json.loads((HERE / "source_urls.json").read_text())
    cache.mkdir(parents=True, exist_ok=True)
    tasks = []
    for name, url in urls.items():
        if name.startswith("dgt/"):
            release = re.search(r"DGT-TM-(\d{4})", url)[1]
            archive = RAW / name
            # Cache is disposable. Rebuild when the archive or the importer changes.
            path = cache / (archive.stem + ".parquet")
            if path.exists() and path.stat().st_mtime < max(
                archive.stat().st_mtime, Path(__file__).stat().st_mtime
            ):
                path.unlink()
            tasks.append((archive.name, release, path))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(prepare_archive, tasks, chunksize=1))
    return [str(t[2]) for t in tasks]


def dgt_quality(db):
    """Compare the releases on the same sample of sentence-like multilingual units."""
    from lingua import Language, LanguageDetectorBuilder

    languages = [
        Language.ENGLISH,
        Language.GERMAN,
        Language.ITALIAN,
        Language.FRENCH,
        Language.SPANISH,
    ]
    detector = LanguageDetectorBuilder.from_languages(*languages).build()
    cols = ", ".join(LANGS)
    conditions = " AND ".join(f"usable({lang})" for lang in LANGS)
    samples = db.execute(f"""
        SELECT release, {cols} FROM units WHERE {conditions}
        QUALIFY row_number() OVER (PARTITION BY release ORDER BY hash(document, unit), document, unit) <= 100
    """).fetchall()
    counts = {}
    for release, *texts in samples:
        correct, total = counts.get(release, (0, 0))
        for txt, lang in zip(texts, languages):
            correct += detector.detect_language_of(txt) == lang
            total += 1
        counts[release] = (correct, total)
    baseline = counts["2021"][0] / counts["2021"][1]
    releases = {
        r[0] for r in db.execute("SELECT DISTINCT release FROM units").fetchall()
    }
    report = {}
    for release in sorted(releases):
        correct, total = counts.get(release, (0, 0))
        report[release] = {
            "correct_language": correct,
            "sampled_segments": total,
            "eligible": total >= 250 and correct / total >= baseline - 0.05,
        }
    return report


def build_dgt(out, cache, workers):
    files = cache_dgt(cache, workers)
    with duckdb.connect() as db:
        db.execute("SET memory_limit='4GB'")
        db.execute("SET threads=4")
        db.execute("SET preserve_insertion_order=false")
        db.read_parquet(files).create_view("units")
        # Screen for prose that fits short reader examples, removing fragments,
        # tables and citations before they can dominate the historical pool.
        db.execute(r"""CREATE MACRO usable(s) AS (
            s IS NOT NULL AND len(string_split(s, ' ')) BETWEEN 5 AND 60
            AND len(regexp_replace(s, '[^\p{L}]', '', 'g')) >= length(s)*0.55
            AND NOT contains(s, '�') AND NOT regexp_matches(s, 'https?://|www[.]')
        )""")
        quality = dgt_quality(db)
        releases = [year for year, stats in quality.items() if stats["eligible"]]
        entries = []
        for a, b in combinations(LANGS, 2):
            path = out / f"{a}-{b}" / "dgt.parquet"
            path.parent.mkdir(exist_ok=True)
            sql = f"""
                SELECT {a} AS source, {b} AS target, release, document, unit
                FROM units WHERE release IN (SELECT unnest(?))
                AND usable({a}) AND usable({b}) AND lower({a}) <> lower({b})
                AND length({a})::DOUBLE / length({b}) BETWEEN 0.4 AND 2.5
                QUALIFY row_number() OVER (
                    PARTITION BY lower({a}), lower({b})
                    ORDER BY release DESC, document, unit
                ) = 1
            """
            db.sql(sql, params=[releases]).write_parquet(str(path), compression="zstd")
            counts = dict(
                db.execute(
                    "SELECT release,count(*) FROM read_parquet(?) GROUP BY release",
                    [str(path)],
                ).fetchall()
            )
            entries.append(
                {
                    "name": "dgt",
                    "src_lang": a,
                    "tgt_lang": b,
                    "rel_path": str(path.relative_to(out)),
                    "num_sentence_pairs": sum(counts.values()),
                    "by_release": counts,
                }
            )
            print(f"DGT {a}-{b}: {sum(counts.values()):,}", flush=True)
    (out / "dgt_quality.json").write_text(json.dumps(quality, indent=2) + "\n")
    return entries


def build_tatoeba(out):
    """Join direct links to licensed sentences and retain IDs and author attribution."""
    entries = []
    archive = RAW / "tatoeba"
    with (
        tempfile.TemporaryDirectory() as tmp,
        duckdb.connect(str(Path(tmp) / "sentences.db")) as db,
    ):
        for lang, code in LANGS.items():
            for suffix, table in [
                ("sentences_detailed", "words"),
                ("sentences_CC0", "cc0"),
            ]:
                name = f"{code}_{suffix}.tsv"
                extracted = Path(tmp) / name
                with (
                    bz2.open(archive / (name + ".bz2")) as inp,
                    extracted.open("wb") as dest,
                ):
                    shutil.copyfileobj(inp, dest)
                columns = {"id": "BIGINT", "lang": "VARCHAR", "txt": "VARCHAR"}
                if table == "cc0":
                    columns.update(modified="VARCHAR")
                if table == "words":
                    columns.update(
                        author="VARCHAR", created="VARCHAR", updated="VARCHAR"
                    )
                db.execute(
                    f"""CREATE TABLE {table}_{lang} AS SELECT * FROM
                    read_csv(?, delim='\t', columns={columns}, header=false, quote='', nullstr='\\N')""",
                    [str(extracted)],
                )
                extracted.unlink()
        for a, b in combinations(LANGS, 2):
            name = f"{LANGS[a]}-{LANGS[b]}_links.tsv"
            path = out / f"{a}-{b}" / "tatoeba.parquet"
            path.parent.mkdir(exist_ok=True)
            extracted = Path(tmp) / name
            with (
                bz2.open(archive / (name + ".bz2")) as inp,
                extracted.open("wb") as dest,
            ):
                shutil.copyfileobj(inp, dest)
            db.execute(
                """CREATE OR REPLACE TEMP TABLE links AS SELECT DISTINCT * FROM
                read_csv(?, delim='\t', columns={'i':'BIGINT','j':'BIGINT'}, header=false)""",
                [str(extracted)],
            )
            pairs = db.sql(f"""SELECT l.i AS src_id, l.j AS tgt_id, s.txt AS source, t.txt AS target,
                    s.author AS src_author, t.author AS tgt_author,
                    IF(cs.id IS NULL, 'CC BY 2.0 FR', 'CC0 1.0') AS src_license,
                    IF(ct.id IS NULL, 'CC BY 2.0 FR', 'CC0 1.0') AS tgt_license
                FROM links l JOIN words_{a} s ON s.id=l.i JOIN words_{b} t ON t.id=l.j
                LEFT JOIN cc0_{a} cs ON cs.id=s.id LEFT JOIN cc0_{b} ct ON ct.id=t.id""")
            pairs.write_parquet(str(path), compression="zstd")
            n = db.execute(
                "SELECT count(*) FROM read_parquet(?)", [str(path)]
            ).fetchone()[0]
            missing = db.execute("SELECT count(*) FROM links").fetchone()[0] - n
            entries.append(
                {
                    "name": "tatoeba",
                    "src_lang": a,
                    "tgt_lang": b,
                    "rel_path": str(path.relative_to(out)),
                    "num_sentence_pairs": n,
                    "unresolved_ids": missing,
                }
            )
            print(f"Tatoeba {a}-{b}: {n:,}", flush=True)
    return entries
