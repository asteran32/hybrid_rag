"""Reproduce the 30-question Phase 4 pilot (Claude agentic vs hybrid) on the 180-document snapshot."""

import argparse
import fcntl
import json
import os
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from random import Random
from time import perf_counter
from typing import TypedDict

from dotenv import load_dotenv
from psycopg import Connection

from enterprise_agent.agent.contracts import DEFAULT_MODEL, AgentSettings
from enterprise_agent.agent.runtime import run_agent
from enterprise_agent.embeddings import Embedder, configured_embedder
from enterprise_agent.evaluation.runner import (
    Question,
    question_file_sha256,
    write_report,
)
from enterprise_agent.generation import chat
from enterprise_agent.generation.contracts import AnswerRequest
from enterprise_agent.models import AnswerScope, SearchFilter, SearchHit
from enterprise_agent.retrieval.service import (
    DenseRetriever,
    HybridRetriever,
    KeywordRetriever,
)
from enterprise_agent.storage.db import connect
from enterprise_agent.storage.search import SearchStore
from enterprise_agent.storage.snapshot import corpus_snapshot

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = ROOT / "EnterpriseRAG-Bench/questions.jsonl"
QUESTION_SHA = "f9524b9157cd43aae36b99333a124738804306ea6d07f332d49faa6d3d147905"
CORPUS_SHA = "8d8280874bc9b164b20acbd423b3a0d27a379818e9191c8afda2395601e7a7b3"


class PilotQuestion(Question):
    question_type: str


class PilotCase(TypedDict):
    position: int
    question_id: str
    group: str


def select_cases(
    questions: dict[str, PilotQuestion], present: set[str]
) -> list[PilotCase]:
    groups = defaultdict(list)
    kinds = {}
    for qid, q in questions.items():
        gold = q.expected_doc_ids
        common = gold & present
        if common:
            kind = "full" if common == gold else "partial"
        else:
            kind = "outside" if gold else q.question_type
        groups[kind].append(qid)
        kinds[qid] = kind
    rng = Random(42)
    for kind in sorted(groups):
        groups[kind].sort()
        rng.shuffle(groups[kind])
    full, partial = groups["full"], groups["partial"]
    outside, missing = groups["outside"][:3], groups["info_not_found"][:3]
    assert len(full) == 20 and len(partial) == 4
    first = full[:3] + partial[:1] + missing[:1]
    ordered = first + [q for q in full + partial + outside + missing if q not in first]
    assert len(ordered) == len(set(ordered)) == 30
    return [
        {"position": i, "question_id": qid, "group": kinds[qid]}
        for i, qid in enumerate(ordered, 1)
    ]


def rankings(hits: list[SearchHit]) -> list[dict]:
    fields = {"chunk_id", "document_id", "rank", "score", "component_ranks"}
    return [hit.model_dump(include=fields) for hit in hits]


def run_baseline(
    db: Connection,
    embedder: Embedder,
    scope: AnswerScope,
    cases: list[PilotCase],
    questions: dict[str, PilotQuestion],
) -> list[dict]:
    store = SearchStore(db)
    retriever = HybridRetriever(
        KeywordRetriever(store), DenseRetriever(store, embedder)
    )
    filters = SearchFilter(scope=scope)
    rows = []
    for case in cases:
        qid = case["question_id"]
        started = perf_counter()
        hits = retriever.search(questions[qid].question, 10, filters)
        elapsed = (perf_counter() - started) * 1000
        rows.append({"question_id": qid, "hits": rankings(hits), "elapsed_ms": elapsed})
    return rows


def run_question(
    db: Connection, case: PilotCase, question: str, scope: AnswerScope, directory: Path
) -> None:
    prefix = f"{case['position']:02d}"
    output = directory / f"{prefix}.json"
    journal = directory / f"{prefix}-calls.jsonl"
    error_path = directory / f"{prefix}-error.json"
    send = chat.request_message
    with journal.open("a+", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if output.exists():
            return
        if journal.stat().st_size:
            raise RuntimeError(
                f"inspect {journal.name} before repeating a paid request"
            )
        if error_path.exists() and json.loads(error_path.read_text())["status"] != 401:
            raise RuntimeError(f"inspect {error_path.name} before retrying")
        started_at = datetime.now(UTC).isoformat()

        def observed_request(model, payload, **options):
            stage = payload["response_format"]["json_schema"]["name"]
            started = perf_counter()
            response = send(model, payload, **options)
            usage = response.usage
            entry = {
                "stage": stage,
                "id": response.id,
                "requested_model": model,
                "model": response.model,
                "tier": usage.service_tier if usage else None,
                "stop_reason": response.stop_reason,
                "usage": usage.model_dump(mode="json") if usage else None,
                "content": "".join(
                    b.text for b in response.content if b.type == "text"
                ),
                "elapsed_ms": (perf_counter() - started) * 1000,
            }
            # A timed-out worker may receive usage after the graph has returned.
            with journal.open("a", encoding="utf-8") as log:
                print(json.dumps(entry, ensure_ascii=False), file=log)
            return response

        chat.request_message = observed_request
        try:
            result = run_agent(
                db,
                AnswerRequest(question=question, method="agentic", top_k=10),
                scope,
                want_answer=True,
            )
        except chat.GenerationUnavailable as exc:
            cause = exc.__context__
            # Provider error messages can echo credentials. Retain only safe codes.
            error = {
                "exception": type(exc).__name__,
                "started_at": started_at,
                "cause": type(cause).__name__,
                "status": getattr(cause, "status_code", None),
                "code": getattr(cause, "code", None),
                "parameter": getattr(cause, "param", None),
            }
            write_report(error_path, error)
            raise RuntimeError(str(error)) from None
        finally:
            chat.request_message = send
        row = {
            **case,
            "started_at": started_at,
            "hits": rankings(result.hits),
            "trace": result.trace.model_dump(mode="json"),
            "answer": result.answer.model_dump(mode="json"),
        }
        write_report(output, row)
    print(
        prefix,
        case["question_id"],
        result.answer.status,
        result.trace.stop_reason,
        len(result.trace.model_calls),
        result.trace.estimated_cost_usd,
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["baseline", "first5", "remaining25"])
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "experiments/results/phase4-anthropic-pilot30" / DEFAULT_MODEL,
    )
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    args.output.mkdir(parents=True, exist_ok=True)
    if question_file_sha256(QUESTIONS) != QUESTION_SHA:
        raise ValueError("benchmark question revision differs")
    with QUESTIONS.open(encoding="utf-8") as lines:
        questions = {
            q.question_id: q for q in map(PilotQuestion.model_validate_json, lines)
        }
    if os.getenv("EMBEDDING_PROVIDER", "qwen3") not in {"qwen3", "model2vec"}:
        raise ValueError("this experiment uses local embeddings")
    if AgentSettings.from_env() != AgentSettings():
        raise ValueError("this experiment uses the published Phase 4 defaults")
    embedder = configured_embedder()
    with connect() as db, db.transaction():
        db.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        snapshot = corpus_snapshot(db, embedder.spec.key)
        if snapshot["sha256"] != CORPUS_SHA:
            raise ValueError("benchmark corpus revision differs")
        scope = AnswerScope(source_types=tuple(snapshot["by_source"]))
        present = {
            r["document_id"] for r in db.execute("SELECT document_id FROM documents")
        }
        cases = select_cases(questions, present)
        manifest = {
            "dataset_version": "d36685e273713975ee20299bbf1ab64165575b3c",
            "questions_sha256": QUESTION_SHA,
            "snapshot": snapshot,
            "seed": 42,
            "embedding": embedder.spec.model_dump(),
            "scope": scope.model_dump(mode="json"),
            "settings": AgentSettings().model_dump(mode="json"),
            "top_k_chunks": 10,
            "candidates": 50,
            "rrf_constant": 60,
            "cases": cases,
        }
        if args.stage == "baseline":
            write_report(args.output / "manifest.json", manifest)
            rows = run_baseline(db, embedder, scope, cases, questions)
            write_report(
                args.output / "baseline.json",
                {
                    "created_at": datetime.now(UTC).isoformat(),
                    "rows": rows,
                },
            )
            print(f"C2 baseline completed for {len(rows)} questions", flush=True)
            return
        if json.loads((args.output / "manifest.json").read_text()) != manifest:
            raise ValueError("sample or settings differ from the baseline")
        if args.stage == "remaining25" and not all(
            (args.output / f"{i:02d}.json").exists() for i in range(1, 6)
        ):
            raise ValueError("complete the first five before the remaining questions")
        for case in cases[:5] if args.stage == "first5" else cases[5:]:
            run_question(
                db, case, questions[case["question_id"]].question, scope, args.output
            )


if __name__ == "__main__":
    main()
