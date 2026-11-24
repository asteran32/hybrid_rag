"""A reproducible PostgreSQL BM25 index over a file-backed benchmark snapshot."""

import hashlib
import json
import logging
import re
import zlib
from array import array
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from psycopg import Connection

from enterprise_agent.ingestion.loader import SOURCES
from enterprise_agent.ingestion.normalize import normalize
from enterprise_agent.models import Document

BLOCK = 8192
FORMAT = "bm25-title3-v1"
WORDS = re.compile(r"[^\W_]+(?:[-_.][^\W_]+)*", re.UNICODE)
STOP = frozenset(
    ["a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by", "can", "could", "did", "do", "does", "for", "from", "had", "has", "have", "he", "her", "his", "how", "i", "if", "in", "into", "is", "it", "its", "of", "on", "or", "our", "she", "should", "so", "than", "that", "the", "their", "them", "there", "these", "they", "this", "those", "to", "was", "we", "were", "what", "when", "where", "which", "who", "why", "will", "with", "would", "you", "your"]
)
log = logging.getLogger(__name__)


def terms(text: str) -> Iterator[str]:
    for token in WORDS.findall(text.casefold()):
        if token not in STOP:
            yield term_key(token)
        if "-" in token or "_" in token or "." in token:
            yield from (term_key(p) for p in re.split(r"[-_.]", token) if p not in STOP)


def term_key(token: str) -> str:
    return (
        token if len(token) < 200 else "#" + hashlib.sha256(token.encode()).hexdigest()
    )


def read_source(root: Path, name: str, document_id: str) -> tuple[Document, bytes]:
    path = (root / name).resolve()
    if not path.is_relative_to(root) or name.split("/", 1)[0] not in SOURCES:
        raise ValueError("invalid corpus source path")
    data = path.read_bytes()
    doc = normalize(json.loads(data), name.split("/", 1)[0], name)
    if doc.document_id != document_id:
        raise ValueError(f"document ID mismatch in {name}")
    return doc, hashlib.sha256(data).digest()


def build_corpus(db: Connection, dataset: Path) -> dict:
    directory = dataset.resolve() / "generated_data"
    index = (directory / "uuid_index.json").read_bytes()
    entries = sorted(json.loads(index).items())
    stamp = hashlib.sha256(index).hexdigest()
    root = (directory / "sources").resolve()
    with db.transaction():
        db.execute(
            "CREATE TABLE IF NOT EXISTS corpus_build (singleton boolean PRIMARY KEY CHECK(singleton), manifest text NOT NULL, format text NOT NULL, size int NOT NULL, next_row int NOT NULL, complete boolean NOT NULL)"
        )
        db.execute(
            "CREATE TABLE IF NOT EXISTS corpus_docs (row_id int PRIMARY KEY, document_id text UNIQUE NOT NULL, source_type text NOT NULL, path text NOT NULL, sha256 bytea NOT NULL, length int NOT NULL, body_chars int NOT NULL)"
        )
        db.execute(
            "CREATE TABLE IF NOT EXISTS corpus_postings (term text NOT NULL, block int NOT NULL, df int NOT NULL, postings bytea NOT NULL, PRIMARY KEY(term,block))"
        )
        db.execute(
            "INSERT INTO corpus_build VALUES(true,%s,%s,%s,0,false) ON CONFLICT DO NOTHING",
            (stamp, FORMAT, len(entries)),
        )
    while True:
        with db.transaction():
            state = db.execute(
                "SELECT * FROM corpus_build WHERE singleton FOR UPDATE"
            ).fetchone()
            if (state["manifest"], state["format"], state["size"]) != (
                stamp,
                FORMAT,
                len(entries),
            ):
                raise ValueError(
                    "use a separate database for a different corpus snapshot"
                )
            start = state["next_row"]
            if state["complete"]:
                return corpus_stats(db)
            batch = entries[start : start + BLOCK]
            postings: dict[str, array] = defaultdict(lambda: array("I"))
            with db.cursor().copy("COPY corpus_docs FROM STDIN") as writer:
                for offset, (docid, name) in enumerate(batch):
                    doc, digest = read_source(root, name, docid)
                    counts = Counter(terms(doc.content))
                    counts.update(
                        {t: n * 3 for t, n in Counter(terms(doc.title or "")).items()}
                    )
                    writer.write_row(
                        (
                            start + offset,
                            docid,
                            doc.source_type,
                            name,
                            digest,
                            counts.total(),
                            len(doc.content),
                        )
                    )
                    for t, n in counts.items():
                        postings[t].append((offset << 12) | min(n, 4095))
            with db.cursor().copy("COPY corpus_postings FROM STDIN") as writer:
                for t, values in postings.items():
                    raw = np.asarray(values, dtype="<u4").tobytes()
                    packed = (
                        b"z" + zlib.compress(raw, 1) if len(raw) >= 96 else b"r" + raw
                    )
                    writer.write_row((t, start, len(values), packed))
            stop = start + len(batch)
            db.execute(
                "UPDATE corpus_build SET next_row=%s, complete=%s WHERE singleton",
                (stop, stop == len(entries)),
            )
        log.info("indexed %d/%d documents", stop, len(entries))


def corpus_stats(db: Connection) -> dict:
    return {
        "build": db.execute(
            "SELECT manifest,format,size,next_row,complete FROM corpus_build"
        ).fetchone(),
        "sources": db.execute(
            "SELECT source_type,count(*) AS documents,count(*) FILTER(WHERE body_chars=0) AS empty_bodies FROM corpus_docs GROUP BY source_type ORDER BY source_type"
        ).fetchall(),
        "bytes": db.execute(
            "SELECT pg_total_relation_size('corpus_docs')+pg_total_relation_size('corpus_postings') AS n"
        ).fetchone()["n"],
    }


def bm25_scores(db: Connection, query: str, lengths: np.ndarray) -> np.ndarray:
    """Okapi BM25 with title tokens weighted three times, k1=1.2 and b=.75."""
    tokens = sorted(set(terms(query)))
    scores = np.zeros(len(lengths), dtype=np.float32)
    if not tokens or not len(lengths):
        return scores
    rows = db.execute(
        "SELECT term,block,df,postings FROM corpus_postings WHERE term=ANY(%s)",
        [tokens],
    ).fetchall()
    frequencies = Counter()
    for row in rows:
        frequencies[row["term"]] += row["df"]
    normalization = 0.25 + 0.75 * lengths / max(float(lengths.mean()), 1)
    for row in rows:
        raw = bytes(row["postings"])
        values = np.frombuffer(
            zlib.decompress(raw[1:]) if raw[:1] == b"z" else raw[1:], dtype="<u4"
        )
        indices = row["block"] + (values >> 12)
        tf = (values & 4095).astype(np.float32)
        idf = np.log1p(
            (len(lengths) - frequencies[row["term"]] + 0.5)
            / (frequencies[row["term"]] + 0.5)
        )
        scores[indices] += idf * tf * 2.2 / (tf + 1.2 * normalization[indices])
    return scores
