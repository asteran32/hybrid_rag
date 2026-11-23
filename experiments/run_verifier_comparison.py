"""Freeze one hybrid draft per question, then compare verifiers on the same evidence."""

import argparse
import hashlib
import json
import os
from inspect import signature
from pathlib import Path
from time import perf_counter

from enterprise_agent.embeddings import configured_embedder
from enterprise_agent.evaluation.runner import question_file_sha256, write_report
from enterprise_agent.generation import chat
from enterprise_agent.generation.contracts import Generation
from enterprise_agent.generation.service import CONTEXT_CHARS, answer_from_passages
from enterprise_agent.models import AnswerScope, SearchFilter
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

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent / "EnterpriseRAG-Bench"
PILOT = HERE / "phase4-openai-pilot30-summary.json"
PREVIOUS = HERE / "results/hybrid-leaderboard-pilot30"
ABSTENTION = "Insufficient evidence to answer."


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def replay_repair(saved: dict):
    from enterprise_agent.generation.contracts import RepairGeneration

    def repair(_question, parents, _passages):
        previous = {
            c["index"]: c["claim"]
            for c in saved["checks"]
            if c["reason"] in {"low_support", "numeric_mismatch", "acronym_mismatch"}
        }
        if previous != {i: p.model_dump() for i, p in parents.items()}:
            raise ValueError("Repair input changed since capture")
        if saved["repair_error"]:
            raise chat.GenerationUnavailable("replayed optional provider failure")
        if saved["repair"] is None:
            raise ValueError("No recorded model reply for this repair")
        return RepairGeneration.model_validate(saved["repair"])

    return repair


def run_answers(out: Path, stage: str) -> None:
    if stage == "freeze" and "repair" in signature(answer_from_passages).parameters:
        raise ValueError(
            "Freeze with the reference checkout on PYTHONPATH as documented in verifier-paired30.md"
        )
    pilot = read(PILOT)
    questions_path = BENCH / "questions.jsonl"
    if question_file_sha256(questions_path) != pilot["questions_sha256"]:
        raise ValueError("Questions differ from the pilot")
    questions = {r["question_id"]: r["question"] for r in rows(questions_path)}
    os.environ.update(ANSWER_PROVIDER="openai", ANSWER_MODEL="gpt-5.4-mini")
    embedder = configured_embedder()
    if embedder.spec.model_dump() != pilot["embedding"]:
        raise ValueError("Embedding model differs from the pilot")
    with connect() as db, db.transaction():
        db.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        if corpus_snapshot(db, embedder.spec.key) != pilot["corpus"]:
            raise ValueError("Corpus differs from the pilot")
        store = SearchStore(db)
        filters = SearchFilter(
            scope=AnswerScope(source_types=tuple(pilot["corpus"]["by_source"]))
        )
        retriever = HybridRetriever(
            KeywordRetriever(store), DenseRetriever(store, embedder)
        )
        for case in pilot["questions"]:
            qid = case["question_id"]
            destination = out / stage / f"{qid}.json"
            question = questions[qid]
            hits = retriever.search(question, 10, filters)
            chunk_ids = [h.chunk_id for h in hits]
            doc_ids = list(dict.fromkeys(h.document_id for h in hits))
            passages = select_passages(
                hits, store.load_evidence(chunk_ids, filters), CONTEXT_CHARS
            )
            texts = {label: p.text for label, p in passages.items()}
            fingerprint = hashlib.sha256(
                json.dumps(
                    [question, chunk_ids, texts], ensure_ascii=False, sort_keys=True
                ).encode()
            ).hexdigest()
            draft_file = out / "drafts" / f"{qid}.json"
            if stage == "freeze" and not draft_file.exists():
                generation = chat.generate(question, texts)
                write_report(
                    draft_file,
                    {
                        "question_id": qid,
                        "question": question,
                        "fingerprint": fingerprint,
                        "document_ids": doc_ids,
                        "chunk_ids": chunk_ids,
                        "passages": texts,
                        "generation": generation.model_dump(),
                    },
                )
            frozen = read(draft_file)
            if (
                frozen["fingerprint"] != fingerprint
                or frozen["document_ids"] != doc_ids
            ):
                raise ValueError(f"Evidence changed for {qid}")
            draft_sha = hashlib.sha256(
                json.dumps(frozen["generation"], sort_keys=True).encode()
            ).hexdigest()
            if destination.exists() and stage != "replay":
                saved = read(destination)
                if (
                    saved["fingerprint"] != fingerprint
                    or saved.get("draft_sha256", draft_sha) != draft_sha
                ):
                    raise ValueError(
                        f"Saved output does not match frozen inputs for {qid}"
                    )
                continue
            generation = Generation.model_validate(frozen["generation"])
            options = {}
            if stage != "freeze":
                from enterprise_agent.generation.recovery import VerificationAudit

                audit = VerificationAudit()
                options["audit"] = audit
                if stage == "replay":
                    recorded = read(out / "candidate" / f"{qid}.json")
                    options["repair"] = replay_repair(recorded["verification"])
                elif stage == "candidate":
                    options["repair"] = chat.repair_claims
            started = perf_counter()
            response = answer_from_passages(
                question,
                passages,
                filters,
                store,
                lambda *_args, frozen_generation=generation: frozen_generation,
                classify_local,
                **options,
            )
            if stage == "replay" and response.model_dump() != recorded["response"]:
                raise ValueError(f"Final response changed while replaying {qid}")
            write_report(
                destination,
                {
                    "question_id": qid,
                    "fingerprint": fingerprint,
                    "draft_sha256": draft_sha,
                    "document_ids": frozen["document_ids"],
                    "response": response.model_dump(),
                    "verification_seconds": perf_counter() - started,
                    **(
                        {
                            "verification": audit.model_dump(),
                            "evidence": {
                                label: {
                                    "document_id": p.chunk.document_id,
                                    "chunk_id": p.chunk.chunk_id,
                                    "title": p.chunk.title,
                                    "start_offset": p.chunk.start_offset
                                    + p.chunk_offset,
                                    "end_offset": p.chunk.start_offset
                                    + p.chunk_offset
                                    + len(p.text),
                                }
                                for label, p in passages.items()
                            },
                        }
                        if stage != "freeze"
                        else {}
                    ),
                },
            )
            print(stage, qid, response.status, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["freeze", "fp32_only", "candidate", "replay"])
    parser.add_argument(
        "--output", type=Path, default=HERE / "results/verifier-paired30"
    )
    args = parser.parse_args()
    run_answers(args.output.resolve(), args.stage)
