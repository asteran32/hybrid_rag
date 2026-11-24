"""Measure chunk size and document candidate depth on the frozen 30-question pilot."""

import argparse
import json
from pathlib import Path
from statistics import mean

from psycopg import Connection

from enterprise_agent.embeddings import LocalEmbeddings, ModelSpec, checked_vectors
from enterprise_agent.evaluation.metrics import document_metrics
from enterprise_agent.evaluation.runner import question_file_sha256, write_report
from enterprise_agent.ingestion.chunking import chunk_document
from enterprise_agent.models import (
    AnswerScope,
    ChunkSettings,
    Document,
    SearchFilter,
    SearchHit,
)
from enterprise_agent.retrieval.service import (
    DenseRetriever,
    HybridRetriever,
    KeywordRetriever,
)
from enterprise_agent.storage.db import connect
from enterprise_agent.storage.documents import save_document
from enterprise_agent.storage.search import SearchStore
from enterprise_agent.storage.snapshot import corpus_snapshot

HERE = Path(__file__).resolve().parent
QUESTIONS = HERE.parent / "EnterpriseRAG-Bench/questions.jsonl"


def index_variant(
    db: Connection,
    documents: list[Document],
    embedder: LocalEmbeddings,
    settings: ChunkSettings,
    with_title: bool,
) -> int:
    db.execute("TRUNCATE pg_temp.chunk_embeddings, pg_temp.chunks, pg_temp.documents")
    chunks: list[tuple[str, str]] = []
    for doc in documents:
        children = chunk_document(doc, settings)
        save_document(db, doc, children, settings)
        for child in children:
            text = (
                f"{doc.title}\n{child.content}"
                if with_title and doc.title
                else child.content
            )
            chunks.append((child.chunk_id, text))
    with db.cursor() as cur:
        for i in range(0, len(chunks), 64):
            batch = chunks[i : i + 64]
            vectors = checked_vectors(embedder, [text for _, text in batch])
            cur.executemany(
                "INSERT INTO pg_temp.chunk_embeddings (model_key,chunk_id,dimensions,embedding) "
                "VALUES (%s,%s,%s,%s::vector)",
                [
                    (embedder.spec.key, key, len(v), str(v))
                    for (key, _), v in zip(batch, vectors, strict=True)
                ],
            )
    return len(chunks)


def summarize(
    rankings: dict[str, list[SearchHit]], gold: dict[str, set[str]], chunk_depth: int
) -> dict:
    rows = []
    for qid, hits in rankings.items():
        documents = (h.document_id for h in hits[:chunk_depth])
        metric = document_metrics(documents, gold[qid])
        if metric is not None:
            rows.append(metric)
    return {
        "questions_with_expected_documents": len(rows),
        "recall_pct": {
            str(k): round(100 * mean(r[f"recall@{k}"] for r in rows), 2)
            for k in (1, 5, 10)
        },
        "any_expected_document_at_10": sum(r["recall@10"] > 0 for r in rows),
        "all_expected_documents_at_10": sum(r["recall@10"] == 1 for r in rows),
    }


def run() -> dict:
    pilot = json.loads((HERE / "phase4-openai-pilot30-summary.json").read_text())
    if question_file_sha256(QUESTIONS) != pilot["questions_sha256"]:
        raise ValueError("Question snapshot differs from the pilot")
    records = {
        r["question_id"]: r for r in map(json.loads, QUESTIONS.read_text().splitlines())
    }
    qids = [r["question_id"] for r in pilot["questions"]]
    questions = {qid: records[qid]["question"] for qid in qids}
    gold = {qid: set(records[qid]["expected_doc_ids"]) for qid in qids}
    embedder = LocalEmbeddings(ModelSpec(**pilot["embedding"]))
    filters = SearchFilter(
        scope=AnswerScope(source_types=tuple(pilot["corpus"]["by_source"]))
    )
    report = {
        "dataset_revision": pilot["dataset_version"],
        "question_sha256": pilot["questions_sha256"],
        "corpus_sha256": pilot["corpus"]["sha256"],
        "embedding": pilot["embedding"],
        "question_ids": qids,
        "candidates_per_retriever": 50,
        "rrf_constant": 60,
        "variants": {},
    }
    with connect() as db, db.transaction():
        db.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
        if corpus_snapshot(db, embedder.spec.key) != pilot["corpus"]:
            raise ValueError("Use the frozen 180-document pilot database")
        documents = [
            Document(**r)
            for r in db.execute(
                "SELECT document_id, source_type, source_path, title, content, metadata "
                "FROM public.documents ORDER BY document_id"
            )
        ]
        report["document_text"] = {
            "documents": len(documents),
            "with_literal_backslash_n": sum(r"\n" in doc.content for doc in documents),
            "with_literal_backslash_n_and_no_line_break": sum(
                r"\n" in doc.content and "\n" not in doc.content for doc in documents
            ),
        }
        store = SearchStore(db)
        retriever = HybridRetriever(
            KeywordRetriever(store), DenseRetriever(store, embedder)
        )
        reference = {
            qid: [h.chunk_id for h in retriever.search(question, 50, filters)]
            for qid, question in questions.items()
        }
        # Only connection-local tables receive writes. The production search uses the same SQL.
        db.execute("CREATE TEMP TABLE documents (LIKE public.documents INCLUDING ALL)")
        db.execute("CREATE TEMP TABLE chunks (LIKE public.chunks INCLUDING ALL)")
        db.execute(
            "CREATE TEMP TABLE chunk_embeddings AS SELECT * FROM public.chunk_embeddings WITH NO DATA"
        )
        db.execute("SET LOCAL search_path TO pg_temp, public")
        for size, overlap, with_title in (
            (1200, 160, False),
            (600, 80, False),
            (2400, 320, False),
            (1200, 160, True),
        ):
            settings = ChunkSettings(size=size, overlap=overlap)
            count = index_variant(db, documents, embedder, settings, with_title)
            rankings = {
                qid: retriever.search(question, 50, filters)
                for qid, question in questions.items()
            }
            key = f"{size}/{overlap}" + (" with dense title" if with_title else "")
            if (size, overlap, with_title) == (1200, 160, False) and any(
                [h.chunk_id for h in hits] != reference[qid]
                for qid, hits in rankings.items()
            ):
                raise ValueError(
                    "Rebuilt baseline differs from stored top-50 chunk ranks"
                )
            report["variants"][key] = {
                "chunks": count,
                "first_10_chunks": summarize(rankings, gold, 10),
                "first_50_chunks": summarize(rankings, gold, 50),
            }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    write_report(parser.parse_args().output, run())
