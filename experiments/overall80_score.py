"""Apply the official Onyx document correction and scoring to a frozen set of submissions."""

import argparse
import fcntl
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from pathlib import Path
from unittest.mock import patch

from overall80_development import BENCH, HERE, OUT, read

from enterprise_agent.evaluation.runner import write_report

JUDGE = "gpt-5.4-2026-03-05"
ABSTENTION = "Insufficient evidence to answer."
QUESTION = ContextVar("judge_question", default=None)
STAGE = ContextVar("judge_stage", default=None)


def digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def reference_cache(original, ids):
    return (
        OUT / "judge-references" / (digest([JUDGE, "medium", original, ids]) + ".json")
    )


def verdict_cache(original, effective, submission):
    return (
        OUT
        / "judge-answers"
        / (digest([JUDGE, "medium", original, effective, submission]) + ".json")
    )


def cached_verdict(original, ids, answer):
    reference = reference_cache(original, ids)
    if not reference.exists():
        return None
    sub = {
        "question_id": original["question_id"],
        "document_ids": ids,
        "answer": answer or ABSTENTION,
    }
    verdict = verdict_cache(original, read(reference), sub)
    return read(verdict) if verdict.exists() else None


@contextmanager
def locked(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


class CheckedJudgePool(ThreadPoolExecutor):
    """Upstream assigns zero on a failed fact request. Keep that question retryable."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.requests = []

    def submit(self, fn, *args, **kwargs):
        future = super().submit(copy_context().run, fn, *args, **kwargs)
        self.requests.append(future)
        return future

    def __exit__(self, *exc):
        super().__exit__(*exc)
        if exc[0] is None:
            for future in self.requests:
                future.result()


def score(
    arm: str,
    ids: list[str],
    workers: int,
    drafts: bool,
    *,
    wait_minutes=0,
    document_policy="reported",
) -> None:
    from threading import Event

    import openai
    from openai.resources.responses.responses import Responses
    from overall80_calls import BILLING_CODES

    os.environ.update(
        LLM_PROVIDER="openai",
        LLM_MODEL_NAME=JUDGE,
        LLM_API_KEY=os.environ["OPENAI_API_KEY"],
    )
    sys.path.insert(0, str(BENCH))
    os.chdir(BENCH)
    from src.scripts.answer_evaluation.metrics_based_eval import (
        compute_stats_for_group,
        process_question_docs,
        score_answer,
    )
    from src.utils.eval_utils import strip_answer_citations

    upstream = {
        r["question_id"]: r
        for r in map(json.loads, (BENCH / "questions.jsonl").read_text().splitlines())
    }
    names = read(BENCH / "generated_data/uuid_index.json")
    old = HERE / "results/document-passages30"
    old_results = (
        {r["question_id"]: r for r in read(old / "reranked-scores.json")["questions"]}
        if (old / "reranked-scores.json").exists()
        else {}
    )
    before = openai.Stream.__iter__
    create_response = Responses.create
    exhausted = Event()

    def require_credit():
        if exhausted.is_set():
            raise RuntimeError(
                "OpenAI judge credit unavailable; this question remains retryable"
            )

    def guarded_create(client, *args, **kwargs):
        require_credit()
        try:
            return create_response(client, *args, **kwargs)
        except openai.APIStatusError as exc:
            if exc.code in BILLING_CODES:
                exhausted.set()
            raise

    def record_usage(stream):
        for event in before(stream):
            if event.type == "response.completed":
                resp = event.response
                write_report(
                    OUT / "usage-judge" / f"{resp.id}.json",
                    {
                        "model": resp.model,
                        "arm": arm,
                        "question_id": QUESTION.get(),
                        "stage": STAGE.get(),
                        "effort": resp.reasoning.effort,
                        "usage": resp.usage.model_dump(),
                    },
                )
            yield event

    def one(qid):
        from time import monotonic, sleep

        QUESTION.set(qid)
        STAGE.set("reference")
        path = OUT / arm / f"{qid}.json"
        deadline = monotonic() + wait_minutes * 60
        while not path.exists() and monotonic() < deadline:
            sleep(3)
        case = read(path)
        original = upstream[qid]
        ids = (
            case["document_ids"]
            if document_policy == "reported"
            else case["candidate_ids"][:10]
        )
        text = case["response"]["answer"]
        if drafts:
            draft = case["audit"]["generation"]["outcome"]
            text = (
                "\n".join(c["text"] for c in draft["claims"])
                if isinstance(draft, dict)
                else None
            )
        sub = {"question_id": qid, "document_ids": ids, "answer": text or ABSTENTION}
        cached_ref = reference_cache(original, ids)
        with locked(cached_ref):
            if cached_ref.exists():
                effective = read(cached_ref)
            else:
                effective = original
                previous = old / "references" / f"{qid}.json"
                prior = read(previous) if previous.exists() else {}
                if ids == prior.get("document_ids"):
                    effective = prior["question"]
                elif (
                    ids
                    and original.get("expected_doc_ids")
                    and set(ids) != set(original["expected_doc_ids"])
                ):
                    status, changed = process_question_docs(sub, {qid: original}, names)
                    require_credit()
                    if "unusable output" in status or "regeneration failed" in status:
                        raise RuntimeError(f"incomplete official correction for {qid}")
                    effective = changed or original
                write_report(cached_ref, effective)
        path = verdict_cache(original, effective, sub)
        STAGE.set("answer")
        with locked(path):
            if path.exists():
                return read(path)
            previous = old / "reranked" / f"{qid}.json"
            prior = read(previous) if previous.exists() else {}
            reference = old / "references" / f"{qid}.json"
            if (
                qid in old_results
                and ids == prior.get("document_ids")
                and sub["answer"] == (prior["response"]["answer"] or ABSTENTION)
                and reference.exists()
                and read(reference)["question"] == effective
            ):
                result = old_results[qid]
            else:
                result = score_answer(
                    {**sub, "answer": strip_answer_citations(sub["answer"])},
                    effective,
                    original,
                )
                require_credit()
                if not result["correctness_reasoning"]:
                    raise RuntimeError(f"incomplete official score for {qid}")
            write_report(path, result)
            return result

    with (
        patch.object(openai.Stream, "__iter__", record_usage),
        patch.object(Responses, "create", guarded_create),
        patch(
            "src.scripts.answer_evaluation.metrics_based_eval.ThreadPoolExecutor",
            CheckedJudgePool,
        ),
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        results = list(pool.map(one, ids))
    tag = (
        arm
        + ("" if document_policy == "reported" else "-" + document_policy)
        + ("-draft" if drafts else "")
    )
    report = {
        "judge": JUDGE,
        "effort": "medium",
        "summary": compute_stats_for_group(results),
        "questions": results,
    }
    write_report(OUT / f"{tag}-{len(ids)}-scores.json", report)
    print(tag, report["summary"], flush=True)


def score_offline(arm, ids):
    originals = {
        q["question_id"]: q
        for q in map(json.loads, (BENCH / "questions.jsonl").read_text().splitlines())
    }
    results = []
    for qid in ids:
        path = OUT / arm / (qid + ".json")
        if path.exists():
            case = read(path)
            verdict = cached_verdict(
                originals[qid], case["document_ids"], case["response"]["answer"]
            )
            if verdict is not None:
                results.append(verdict)
    if len(results) == len(ids):
        sys.path.insert(0, str(BENCH))
        from src.scripts.answer_evaluation.metrics_based_eval import (
            compute_stats_for_group,
        )

        result = {
            "judge": JUDGE,
            "effort": "medium",
            "questions": results,
            "summary": compute_stats_for_group(results),
        }
        write_report(OUT / f"{arm}-{len(ids)}-scores.json", result)
    print(f"{arm}: {len(results)}/{len(ids)} matching completed verdicts", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm")
    p.add_argument("--ids", type=Path)
    p.add_argument("--split", choices=("dev", "holdout", "all"), default="dev")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--draft", action="store_true")
    p.add_argument(
        "--cached-only",
        action="store_true",
        help="use only previously completed official verdicts for final reported submissions",
    )
    p.add_argument(
        "--document-policy", choices=("reported", "initial10"), default="reported"
    )
    p.add_argument(
        "--wait-minutes",
        type=int,
        default=0,
        help="wait for a concurrently generated submission",
    )
    args = p.parse_args()
    from overall80_run import ids_for

    ids = read(args.ids) if args.ids else ids_for(args.split)
    if args.cached_only:
        if args.draft or args.document_policy != "reported":
            p.error("offline scoring currently supports final reported submissions")
        score_offline(args.arm, ids)
        sys.exit(0)
    score(
        args.arm,
        ids,
        args.workers,
        args.draft,
        wait_minutes=args.wait_minutes,
        document_policy=args.document_policy,
    )
