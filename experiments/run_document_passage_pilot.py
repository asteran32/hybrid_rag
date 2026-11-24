"""Compare prefix allocation and top-three document passage ranking on a fixed C2 corpus."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from run_verifier_comparison import BENCH, HERE, PILOT, read, rows

from enterprise_agent.embeddings import configured_embedder
from enterprise_agent.evaluation.runner import question_file_sha256, write_report
from enterprise_agent.generation import chat
from enterprise_agent.generation.recovery import VerificationAudit
from enterprise_agent.generation.service import CONTEXT_CHARS, answer_from_passages
from enterprise_agent.models import AnswerScope, SearchFilter
from enterprise_agent.retrieval.passages import select_hybrid_passages
from enterprise_agent.retrieval.reranking import REVISION
from enterprise_agent.retrieval.service import (
    DenseRetriever,
    HybridRetriever,
    KeywordRetriever,
)
from enterprise_agent.storage.db import connect
from enterprise_agent.storage.search import SearchStore
from enterprise_agent.storage.snapshot import corpus_snapshot
from enterprise_agent.validation.citations import select_passages
from enterprise_agent.validation.entailment import classify_local

MODEL = "gpt-5.4-mini-2026-03-17"


def digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


def record_calls(directory: Path, replay: bool):
    from openai.types.chat import ChatCompletion

    request = chat.request_completion

    def send(model, payload, **options):
        name = payload["response_format"]["json_schema"]["name"]
        path = directory / f"{name}.json"
        fingerprint = digest([model, payload, options["limits"]])
        if path.exists():
            saved = read(path)
            if saved["request_sha256"] != fingerprint:
                raise ValueError(
                    f"Changed model request at {path}; use a fresh output directory"
                )
            return ChatCompletion.model_validate(saved["response"])
        if replay:
            raise ValueError(f"No saved call at {path}")
        response = request(model, payload, **options)
        if response.model != MODEL or response.usage is None:
            raise ValueError("Unexpected answer model snapshot or missing token usage")
        write_report(
            path, {"request_sha256": fingerprint, "response": response.model_dump()}
        )
        return response

    return patch.object(chat, "request_completion", send)


def run(arm: str, out: Path, replay: bool) -> None:
    pilot = read(PILOT)
    source = BENCH / "questions.jsonl"
    if question_file_sha256(source) != pilot["questions_sha256"]:
        raise ValueError("Question snapshot mismatch")
    questions = {r["question_id"]: r["question"] for r in rows(source)}
    os.environ.update(ANSWER_PROVIDER="openai", ANSWER_MODEL=MODEL)
    if replay:
        # The chat adapter validates configuration before the recorded-only transport.
        os.environ.setdefault("OPENAI_API_KEY", "unused-for-offline-replay")
    embedder = configured_embedder()
    if embedder.spec.model_dump() != pilot["embedding"]:
        raise ValueError("Embedding snapshot mismatch")
    with connect() as db, db.transaction():
        db.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        lock = db.execute(
            "SELECT pg_try_advisory_xact_lock(hashtextextended(%s, 0)) AS acquired",
            [f"document-passage-pilot/{out.resolve()}/{arm}"],
        ).fetchone()
        if not lock["acquired"]:
            raise RuntimeError(f"Another run is using {out / arm}")
        if corpus_snapshot(db, embedder.spec.key) != pilot["corpus"]:
            raise ValueError("Corpus snapshot mismatch")
        store = SearchStore(db)
        retriever = HybridRetriever(
            KeywordRetriever(store), DenseRetriever(store, embedder)
        )
        filters = SearchFilter(
            scope=AnswerScope(source_types=tuple(pilot["corpus"]["by_source"]))
        )
        for case in pilot["questions"]:
            qid = case["question_id"]
            question = questions[qid]
            destination = out / arm / f"{qid}.json"
            t0 = perf_counter()
            hits = retriever.search(question, 10, filters)
            t1 = perf_counter()
            chunk_ids = [h.chunk_id for h in hits]
            doc_ids = list(dict.fromkeys(h.document_id for h in hits))
            if arm == "reranked":
                ranked = select_hybrid_passages(
                    question, hits, store, filters, CONTEXT_CHARS
                )
                passages = ranked.passages
                selection = {
                    "expanded_document_ids": ranked.expanded_document_ids,
                    "candidate_windows": ranked.candidate_windows,
                    "reranker_revision": REVISION,
                }
            else:
                passages = select_passages(
                    hits, store.load_evidence(chunk_ids, filters), CONTEXT_CHARS
                )
                selection = {}
            t2 = perf_counter()
            evidence = {
                label: {
                    "document_id": p.chunk.document_id,
                    "chunk_id": p.chunk.chunk_id,
                    "start_offset": p.chunk.start_offset + p.chunk_offset,
                    "end_offset": p.chunk.start_offset + p.chunk_offset + len(p.text),
                    "title": p.chunk.title,
                    "text": p.text,
                }
                for label, p in passages.items()
            }
            fingerprint = digest([question, chunk_ids, list(evidence.items()), MODEL])
            saved = read(destination) if destination.exists() else None
            if saved is not None:
                if saved["input_sha256"] != fingerprint:
                    raise ValueError(f"Input changed for {qid}")
                if not replay:
                    continue
            elif replay:
                raise ValueError(f"No saved answer for {qid}")
            audit = VerificationAudit()
            with record_calls(out / "calls" / arm / qid, replay):
                answer = answer_from_passages(
                    question,
                    passages,
                    filters,
                    store,
                    chat.generate,
                    classify_local,
                    repair=chat.repair_claims,
                    audit=audit,
                )
            t3 = perf_counter()
            if audit.repair_error:
                raise RuntimeError(
                    f"Optional repair failed for {qid}; rerun using the saved draft"
                )
            response = answer.model_dump()
            if replay:
                if response != saved["response"]:
                    raise ValueError(f"Answer changed on replay for {qid}")
            else:
                write_report(
                    destination,
                    {
                        "question_id": qid,
                        "input_sha256": fingerprint,
                        "document_ids": doc_ids,
                        "chunk_ids": chunk_ids,
                        "selected_passages": evidence,
                        **selection,
                        "response": response,
                        "audit": audit.model_dump(),
                        "seconds": {
                            "retrieval": t1 - t0,
                            "selection": t2 - t1,
                            "answer": t3 - t2,
                            "total": t3 - t0,
                        },
                    },
                )
            print(arm, qid, answer.status, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["prefix", "reranked"])
    parser.add_argument(
        "--output", type=Path, default=HERE / "results/document-passages30"
    )
    parser.add_argument(
        "--replay",
        action="store_true",
        help="Reuse recorded calls and verify all final responses",
    )
    args = parser.parse_args()
    run(args.arm, args.output.resolve(), args.replay)
