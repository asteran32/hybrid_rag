"""Crash-resumable pgvector HNSW over binary-quantized, title-aware child embeddings."""

import hashlib
import logging
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from psycopg import Connection, sql

from enterprise_agent.embeddings import Embedder, ModelSpec
from enterprise_agent.ingestion.chunking import chunk_document
from enterprise_agent.models import ChunkSettings, SearchFilter
from enterprise_agent.storage.corpus import read_source
from enterprise_agent.storage.corpus_search import CorpusStore

log = logging.getLogger(__name__)


def profile_name(manifest: str, spec: ModelSpec, settings: ChunkSettings) -> str:
    stamp = f"binary-sign-v1\n{manifest}\n{spec.key}\n{settings.model_dump_json()}"
    return "corpus_vec_" + hashlib.sha256(stamp.encode()).hexdigest()[:24]


def vectors(provider: Embedder, inputs: list[str]) -> np.ndarray:
    if hasattr(provider, "embed_array"):
        result = provider.embed_array(inputs)
    else:
        result = np.asarray(provider.embed(inputs), dtype=np.float32)
    if (
        result.shape != (len(inputs), provider.spec.dimensions)
        or not np.isfinite(result).all()
        or not np.all(result.any(axis=1))
    ):
        raise ValueError("invalid dense corpus embeddings")
    return result


BITS = tuple(f"{i:08b}" for i in range(256))


def signatures(matrix: np.ndarray) -> Iterator[str]:
    for values in np.packbits(matrix > 0, axis=1):
        yield "".join(BITS[v] for v in values)[: matrix.shape[1]]


def build_vectors(
    db: Connection,
    dataset: Path,
    provider: Embedder,
    settings: ChunkSettings,
    *,
    batch_docs=256,
):
    if batch_docs < 1:
        raise ValueError("positive document batch required")
    root = (dataset / "generated_data/sources").resolve()
    state = db.execute("SELECT * FROM corpus_build WHERE singleton").fetchone()
    if not state or not state["complete"]:
        raise ValueError("complete the lexical snapshot first")
    name = profile_name(state["manifest"], provider.spec, settings)
    table = sql.Identifier(name)
    with db.transaction():
        db.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s,0))", [name])
        db.execute("CREATE EXTENSION IF NOT EXISTS vector")
        db.execute(
            "CREATE TABLE IF NOT EXISTS corpus_vector_build (profile text PRIMARY KEY, next_row int NOT NULL, children bigint NOT NULL, ready boolean NOT NULL)"
        )
        db.execute(
            sql.SQL(
                "CREATE TABLE IF NOT EXISTS {} (row_id int NOT NULL, position int NOT NULL, embedding bit({}) NOT NULL)"
            ).format(table, sql.Literal(provider.spec.dimensions))
        )
        db.execute(
            "INSERT INTO corpus_vector_build VALUES(%s,0,0,false) ON CONFLICT DO NOTHING",
            [name],
        )
    while True:
        with db.transaction():
            written = db.execute(
                "SELECT * FROM corpus_vector_build WHERE profile=%s FOR UPDATE", [name]
            ).fetchone()
            if written["ready"]:
                return written
            start = written["next_row"]
            if start == state["size"]:
                db.execute(
                    sql.SQL(
                        "CREATE INDEX IF NOT EXISTS {} ON {} USING hnsw (embedding bit_hamming_ops) WITH (m=12, ef_construction=48)"
                    ).format(sql.Identifier(name + "_hnsw"), table)
                )
                db.execute(sql.SQL("ANALYZE {}").format(table))
                db.execute(
                    "UPDATE corpus_vector_build SET ready=true WHERE profile=%s", [name]
                )
                continue
            rows = db.execute(
                "SELECT * FROM corpus_docs WHERE row_id>=%s ORDER BY row_id LIMIT %s",
                [start, batch_docs],
            ).fetchall()
            added = 0
            payload = []
            for row in rows:
                doc, digest = read_source(root, row["path"], row["document_id"])
                if digest != bytes(row["sha256"]):
                    raise ValueError("source differs from the indexed snapshot")
                for c in chunk_document(doc, settings):
                    payload.append(
                        (
                            row["row_id"],
                            c.position,
                            provider.spec.passage(doc.title, c.content),
                        )
                    )
            with db.cursor().copy(
                sql.SQL("COPY {} FROM STDIN").format(table)
            ) as writer:
                for offset in range(0, len(payload), 96):
                    group = payload[offset : offset + 96]
                    matrix = vectors(provider, [c[2] for c in group])
                    for (rid, pos, _), bits in zip(
                        group, signatures(matrix), strict=True
                    ):
                        writer.write_row((rid, pos, bits))
                    added += len(group)
            stop = rows[-1]["row_id"] + 1
            db.execute(
                "UPDATE corpus_vector_build SET next_row=%s,children=children+%s WHERE profile=%s",
                (stop, added, name),
            )
        if start // 8192 != stop // 8192 or stop == state["size"]:
            log.info("embedded %d/%d documents", stop, state["size"])


class CorpusDense:
    def __init__(self, store: CorpusStore, provider: Embedder):
        self.store = store
        self.provider = provider
        self.name = profile_name(store.manifest, provider.spec, store.settings)
        status = store.db.execute(
            "SELECT ready FROM corpus_vector_build WHERE profile=%s", [self.name]
        ).fetchone()
        if not status or not status["ready"]:
            raise ValueError("build the matching full-corpus vector profile first")

    def candidates(
        self, query: np.ndarray, k: int, filters: SearchFilter, *, exact=False
    ):
        condition, args = self.store.restriction(filters)
        if condition == "FALSE":
            return []
        restriction = (
            sql.SQL("")
            if condition == "TRUE"
            else sql.SQL(
                "WHERE row_id IN (SELECT row_id FROM corpus_docs WHERE {})"
            ).format(sql.SQL(condition))
        )
        qry = sql.SQL(
            "SELECT row_id,position,embedding <~> %s::bit({}) AS distance FROM {} {} ORDER BY {} LIMIT %s"
        ).format(
            sql.Literal(self.provider.spec.dimensions),
            sql.Identifier(self.name),
            restriction,
            sql.SQL("distance,row_id,position" if exact else "distance"),
        )
        with self.store.db.transaction():
            if exact:
                self.store.db.execute("SET LOCAL enable_indexscan=off")
                self.store.db.execute("SET LOCAL enable_bitmapscan=off")
            self.store.db.execute("SET LOCAL hnsw.iterative_scan = strict_order")
            self.store.db.execute(
                "SELECT set_config('hnsw.ef_search',%s,true)",
                [str(min(1000, max(100, k)))],
            )
            return self.store.db.execute(
                qry, [next(signatures(query)), *args, k]
            ).fetchall()
