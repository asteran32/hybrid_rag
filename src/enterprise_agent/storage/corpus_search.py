"""Authorized search and citation reads from an immutable, file-backed corpus snapshot."""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
from psycopg import Connection
from psycopg.types.json import Jsonb

from enterprise_agent.ingestion.chunking import chunk_document
from enterprise_agent.ingestion.loader import SOURCES
from enterprise_agent.models import ChunkSettings, Document, EvidenceChunk, SearchFilter
from enterprise_agent.retrieval.passages import EvidenceChangedDuringRanking
from enterprise_agent.storage.corpus import bm25_scores, read_source


class CorpusStore:
    def __init__(self, db: Connection, dataset: Path, settings: ChunkSettings):
        self.db = db
        self.root = (dataset / "generated_data/sources").resolve()
        self.settings = settings
        state = db.execute("SELECT * FROM corpus_build WHERE singleton").fetchone()
        if not state or not state["complete"]:
            raise ValueError("complete build-corpus before searching this snapshot")
        self.manifest = state["manifest"]
        self.lengths = np.fromiter(
            (
                r["length"]
                for r in db.execute("SELECT length FROM corpus_docs ORDER BY row_id")
            ),
            dtype=np.float32,
            count=state["size"],
        )

    def key_index_ready(self) -> bool:
        if (
            self.db.execute(
                "SELECT to_regclass('corpus_key_build') AS name"
            ).fetchone()["name"]
            is None
        ):
            return False
        row = self.db.execute(
            "SELECT ready FROM corpus_key_build WHERE manifest=%s", [self.manifest]
        ).fetchone()
        return bool(row and row["ready"])

    def restriction(self, filters: SearchFilter) -> tuple[str, list]:
        parts, args = [], []
        if filters.scope:
            if not filters.scope.allows_source(filters.source_type):
                return "FALSE", []
            if not set(SOURCES).issubset(filters.scope.source_types):
                parts.append("source_type=ANY(%s)")
                args.append(list(filters.scope.source_types))
            if filters.scope.document_ids is not None:
                parts.append("document_id=ANY(%s)")
                args.append(list(filters.scope.document_ids))
        if filters.source_type:
            parts.append("source_type=%s")
            args.append(filters.source_type)
        return " AND ".join(parts) or "TRUE", args

    def document(self, row, filters: SearchFilter) -> Document | None:
        scope = filters.scope
        if (filters.source_type and filters.source_type != row["source_type"]) or (
            scope
            and (
                not scope.allows_source(row["source_type"])
                or (
                    scope.document_ids is not None
                    and row["document_id"] not in scope.document_ids
                )
            )
        ):
            return None
        try:
            doc, digest = read_source(self.root, row["path"], row["document_id"])
        except (OSError, ValueError) as exc:
            raise EvidenceChangedDuringRanking from exc
        if doc.source_type != row["source_type"] or digest != bytes(row["sha256"]):
            raise EvidenceChangedDuringRanking
        doc.metadata.pop("dataset_noise_document", None)
        if (
            filters.metadata
            and not self.db.execute(
                "SELECT %s::jsonb @> %s::jsonb AS allowed",
                (Jsonb(doc.metadata), Jsonb(filters.metadata)),
            ).fetchone()["allowed"]
        ):
            return None
        return doc

    def rows(self, column: str, ids: list, filters: SearchFilter):
        if column not in {"row_id", "document_id"}:
            raise ValueError("invalid corpus key")
        condition, args = self.restriction(filters)
        return (
            self.db.execute(
                f"SELECT * FROM corpus_docs WHERE {column}=ANY(%s) AND {condition}",
                [ids, *args],
            ).fetchall()
            if ids
            else []
        )

    def lexical(
        self, query: str, k: int, filters: SearchFilter
    ) -> list[tuple[int, float]]:
        if k < 1 or not query.strip():
            raise ValueError("search needs a nonempty query and positive top-k")
        condition, args = self.restriction(filters)
        if condition == "FALSE":
            return []
        scores = bm25_scores(self.db, query, self.lengths)
        if condition != "TRUE":
            allowed = np.fromiter(
                (
                    r["row_id"]
                    for r in self.db.execute(
                        f"SELECT row_id FROM corpus_docs WHERE {condition}", args
                    )
                ),
                dtype=np.int32,
            )
        else:
            allowed = np.flatnonzero(scores)
        ordered = allowed[np.lexsort((allowed, -scores[allowed]))]
        ranked = []
        for offset in range(0, len(ordered), max(k, 64)):
            batch = [
                int(n) for n in ordered[offset : offset + max(k, 64)] if scores[n] > 0
            ]
            if not batch:
                break
            if filters.metadata:
                valid = {
                    r["row_id"]
                    for r in self.rows("row_id", batch, filters)
                    if self.document(r, filters)
                }
                batch = [n for n in batch if n in valid]
            ranked.extend((n, float(scores[n])) for n in batch)
            if len(ranked) >= k:
                break
        return ranked[:k]

    def children(self, doc: Document) -> Iterator[EvidenceChunk]:
        for c in chunk_document(doc, self.settings):
            yield EvidenceChunk(
                **c.model_dump(),
                source_type=doc.source_type,
                source_path=doc.source_path,
                title=doc.title,
            )

    def load_document_evidence(
        self, document_ids: list[str], filters: SearchFilter
    ) -> dict[str, EvidenceChunk]:
        result = {}
        for row in self.rows("document_id", document_ids, filters):
            doc = self.document(row, filters)
            if doc:
                result.update((c.chunk_id, c) for c in self.children(doc))
        return result

    def load_evidence(
        self, chunk_ids: list[str], filters: SearchFilter
    ) -> dict[str, EvidenceChunk]:
        docs = list(dict.fromkeys(k.partition(":")[0] for k in chunk_ids))
        chunks = self.load_document_evidence(docs, filters)
        return {k: chunks[k] for k in chunk_ids if k in chunks}
