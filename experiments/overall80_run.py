"""Run frozen full-corpus answer configurations, saving each response and exact citations."""

import argparse
import os
from pathlib import Path
from time import perf_counter

from overall80_calls import ModelResponseMissing, cached_chat
from overall80_development import BENCH, HERE, MODEL, OUT, dev_questions, read

from enterprise_agent.evaluation.runner import write_report
from enterprise_agent.generation.contracts import AnswerRequest
from enterprise_agent.generation.corpus import answer_corpus, configured_corpus
from enterprise_agent.ingestion.loader import SOURCES
from enterprise_agent.models import AnswerScope, SearchFilter
from enterprise_agent.storage.db import connect


def ids_for(split):
    import json

    if split == "dev":
        return [r["question_id"] for r in dev_questions()]
    if split == "holdout":
        return read(HERE / "overall80-holdout100.json")
    return [
        json.loads(line)["question_id"]
        for line in (BENCH / "questions.jsonl").read_text().splitlines()
    ]


def run(arm, split, workers=1, *, cached_only=False, subset=None):
    import json
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import ExitStack
    from functools import partial
    from threading import Lock, local
    from unittest.mock import patch

    from enterprise_agent.generation import corpus as runtime
    from enterprise_agent.retrieval import reranking
    from enterprise_agent.validation import entailment

    # The native sessions share RAM. Use one native call per model and overlap independent stages.
    native = {entailment.classify_local: Lock(), reranking.score_passages: Lock()}

    def serial(fn, *args):
        with native[fn]:
            return fn(*args)

    filters = SearchFilter(scope=AnswerScope(source_types=SOURCES))
    texts = {
        r["question_id"]: r["question"]
        for r in map(json.loads, (BENCH / "questions.jsonl").read_text().splitlines())
    }
    ids = ids_for(split)
    if subset is not None:
        if not subset or len(set(subset)) != len(subset) or not set(subset) <= set(ids):
            raise ValueError(
                "select distinct question IDs belonging to the requested split"
            )
        ids = subset
    os.environ.update(ANSWER_PROVIDER="openai", ANSWER_MODEL=MODEL)
    keyword = arm == "full-bm25"
    enhanced = arm.startswith(("linked-", "mapped-"))
    method = (
        "linked-phrase"
        if arm in {"linked-phrase", "linked-reread", "linked-reread-verified"}
        else "linked-mapped"
        if arm.startswith("mapped-")
        else "linked"
        if enhanced
        else "corpus-keyword"
        if keyword
        else "corpus-hybrid"
    )
    policy = {
        "arm": arm,
        "method": method,
        "representative": "integer-overlap-v2",
        "depth": 20 if arm == "linked-20" else 10,
        "budget": 6000 if arm == "linked-6k" or not enhanced else 12000,
        "model": MODEL,
        "submission": "cited-with-counterevidence" if enhanced else "initial-top10",
        "passages": "linked-v1" if enhanced else "top-three-v1",
    }
    if enhanced:
        from enterprise_agent.retrieval.corpus import fusion_options

        policy["verifier"] = "counterexample-compatibility-v2"
        policy["fusion"] = fusion_options(True)
    if method == "linked-phrase":
        policy["phrase_candidates"] = 500
    if arm in {"linked-reread", "linked-reread-verified"}:
        policy["passages"] = "linked-subject-reread-v1"
    if arm == "linked-reread-verified":
        policy["verifier"] = "unit-cited-facts-v1"
    dest = OUT / arm
    dest.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        if cached_only:
            stack.enter_context(
                patch.dict(os.environ, {"OPENAI_API_KEY": "offline-replay"})
            )
        db = stack.enter_context(connect())
        store, dense = configured_corpus(db, keyword_only=keyword)
        if cached_only and dense and dense.provider.spec.provider == "openai":
            raise ValueError("offline evaluation requires a local embedding provider")
        policy.update(
            manifest=store.manifest,
            chunking=store.settings.model_dump(),
            embedding=dense.provider.spec.model_dump() if dense else None,
        )
        config = dest / "config.json"
        if config.exists() and read(config) != policy:
            raise ValueError("stored results have a different configuration")
        write_report(config, policy)
        # Per-worker connections avoid overlapping DB transactions on one connection.
        tls = local()

        def resources():
            import copy

            if not hasattr(tls, "store"):
                conn = stack.enter_context(connect())
                tls.store = copy.copy(store)
                tls.store.db = conn
                tls.dense = copy.copy(dense) if dense else None
                if dense:
                    tls.dense.store = tls.store
            return tls.store, tls.dense

        def one(qid):
            path = dest / f"{qid}.json"
            if path.exists():
                return
            start = perf_counter()
            req = AnswerRequest(
                question=texts[qid],
                method=method,
                top_k=10,
                reread=arm in {"linked-reread", "linked-reread-verified"},
                preserve_facts=arm == "linked-reread-verified",
            )
            local_store, local_dense = resources()
            try:
                result = answer_corpus(
                    req,
                    filters,
                    local_store,
                    local_dense,
                    depth=policy["depth"],
                    char_budget=policy["budget"],
                )
            except ModelResponseMissing as exc:
                if not cached_only:
                    raise
                write_report(
                    OUT / "missing-requests" / arm / f"{qid}.json",
                    {"question_id": qid, "request_sha256": str(exc)},
                )
                return
            answer = result.response
            citations = [c for claim in answer.claims for c in claim.citations]
            citations.extend(
                side
                for dispute in answer.conflicts
                for side in (dispute.left, dispute.right)
            )
            if (
                "evidence_changed" in answer.limitations
                or result.audit.repair_error
                or result.audit.scope_error
            ):
                raise RuntimeError(f"incomplete run at {qid}")
            if answer.generation and answer.generation.model != MODEL:
                raise RuntimeError("unexpected model snapshot")
            for c in citations:
                assert c.end_offset - c.start_offset == len(c.quote)
            record = {
                "question_id": qid,
                "response": answer.model_dump(),
                "audit": result.audit.model_dump(),
                "document_ids": list(dict.fromkeys(c.document_id for c in citations))
                if enhanced
                else result.candidate_ids,
                "candidate_ids": result.candidate_ids,
                "expanded_ids": result.context.expanded_document_ids,
                "candidate_windows": result.context.candidate_windows,
                "seconds": perf_counter() - start,
                "stage_seconds": result.seconds,
                "workers": workers,
                "cached_only": cached_only,
                "additional_queries": result.additional_queries,
                "selected_passages": {
                    label: {
                        "document_id": p.chunk.document_id,
                        "chunk_id": p.chunk.chunk_id,
                        "start_offset": p.chunk.start_offset + p.chunk_offset,
                        "text": p.text,
                    }
                    for label, p in result.context.passages.items()
                },
            }
            if req.reread:
                record["reread_facets"] = result.context.reread_facets
                record["reread_candidates"] = result.context.reread_candidates
            write_report(path, record)
            print(qid, answer.status, round(record["seconds"], 2), flush=True)

        stack.enter_context(
            cached_chat(OUT / "answer-calls", allow_new=not cached_only)
        )
        # These optional score arguments inject the same native model under a shared lock.
        stack.enter_context(
            patch.object(
                runtime, "classify_local", partial(serial, entailment.classify_local)
            )
        )
        for name in (
            "select_hybrid_passages",
            "select_linked_passages",
            "rerank_documents",
            "add_missing_context",
        ):
            fn = getattr(runtime, name)
            stack.enter_context(
                patch.object(
                    runtime,
                    name,
                    partial(fn, score=partial(serial, reranking.score_passages)),
                )
            )
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(one, ids))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "arm",
        choices=(
            "full-bm25",
            "full-control",
            "linked-10",
            "linked-20",
            "linked-phrase",
            "linked-reread",
            "linked-reread-verified",
            "linked-6k",
            "mapped-10",
        ),
    )
    parser.add_argument("--split", choices=("dev", "holdout", "all"), default="dev")
    parser.add_argument(
        "--ids", type=Path, help="JSON list of question IDs within the chosen split"
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--cached-only",
        action="store_true",
        help="allow only previously saved model responses and skip missing ones",
    )
    args = parser.parse_args()
    if not 1 <= args.workers <= 4:
        parser.error("use 1–4 workers")
    from fcntl import LOCK_EX, flock

    dest = OUT / args.arm
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / ".run.lock").open("a") as lock:
        flock(lock, LOCK_EX)
        run(
            args.arm,
            args.split,
            args.workers,
            cached_only=args.cached_only,
            subset=read(args.ids) if args.ids else None,
        )
