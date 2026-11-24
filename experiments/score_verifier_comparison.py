"""Score paired hybrid answers with Onyx using shared document judgments."""

import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from unittest.mock import patch

from run_verifier_comparison import ABSTENTION, BENCH, HERE, PILOT, PREVIOUS, read, rows

from enterprise_agent.evaluation.runner import question_file_sha256, write_report

JUDGE_MODEL = "gpt-5.4-2026-03-05"


def score_arm(out: Path, arm: str, prior: Path) -> None:
    import openai

    os.environ.update(
        LLM_MODEL_NAME=JUDGE_MODEL,
        LLM_PROVIDER="openai",
        LLM_API_KEY=os.environ["OPENAI_API_KEY"],
    )
    sys.path.insert(0, str(BENCH))
    from src.scripts.answer_evaluation.metrics_based_eval import (
        compute_stats_for_group,
        process_question_docs,
        score_answer,
    )
    from src.utils.eval_utils import resolve_document_path_map, strip_answer_citations

    def by_id(items: list[dict]) -> dict[str, dict]:
        return {r["question_id"]: r for r in items}

    pilot = read(PILOT)
    if question_file_sha256(BENCH / "questions.jsonl") != pilot["questions_sha256"]:
        raise ValueError("Question file differs from the frozen benchmark version")
    cases = [r["question_id"] for r in pilot["questions"]]
    original = {
        qid: row
        for qid, row in by_id(rows(BENCH / "questions.jsonl")).items()
        if qid in cases
    }
    submissions = {}
    for qid in cases:
        system = read(out / arm / f"{qid}.json")
        submissions[qid] = {
            "question_id": qid,
            "document_ids": system["document_ids"],
            "answer": system["response"]["answer"] or ABSTENTION,
        }
    effective, previous_answers, previous_scores = {}, {}, {}
    prior_files = [
        prior / name
        for name in (
            "questions-updated.jsonl",
            "answers.jsonl",
            "official-results.json",
            "judge-usage.jsonl",
        )
    ]
    if all(path.is_file() for path in prior_files):
        usages = rows(prior_files[3])
        if not usages or any(
            r["model"] != JUDGE_MODEL or r["reasoning_effort"] != "medium"
            for r in usages
        ):
            raise ValueError("Prior judgments have a different model or effort")
        effective = by_id(rows(prior_files[0]))
        previous_answers = by_id(rows(prior_files[1]))
        previous_scores = by_id(read(prior_files[2])["questions"])
        if (
            not set(cases)
            <= effective.keys() & previous_answers.keys() & previous_scores.keys()
        ):
            raise ValueError("Prior evaluation is missing a pilot question")

    # The official document index stores paths relative to its checkout.
    os.chdir(BENCH)
    document_paths = {}
    if not previous_answers and any(
        not (out / "references" / f"{qid}.json").exists() for qid in cases
    ):
        document_paths = resolve_document_path_map(
            original,
            [list(submissions.values())],
            {},
            str(BENCH / "generated_data/uuid_index.json"),
        )
    before = openai.Stream.__iter__
    lock = Lock()

    def metered(stream):
        for event in before(stream):
            if event.type == "response.completed":
                response = event.response
                with lock, (out / "judge-usage.jsonl").open("a") as log:
                    print(
                        json.dumps(
                            {
                                "id": response.id,
                                "model": response.model,
                                "effort": response.reasoning.effort,
                                "usage": response.usage.model_dump(),
                            }
                        ),
                        file=log,
                    )
            yield event

    def score(qid: str) -> dict:
        submission = submissions[qid]
        doc_ids = submission["document_ids"]
        ref_file = out / "references" / f"{qid}.json"
        if ref_file.exists():
            reference = read(ref_file)
            if reference["document_ids"] != doc_ids:
                raise ValueError(f"Frozen document set changed for {qid}")
            question = reference["question"]
        else:
            if qid in previous_answers:
                if previous_answers[qid]["document_ids"] != doc_ids:
                    raise ValueError(f"Prior document set differs for {qid}")
                question = effective[qid]
            else:
                question = original[qid]
                if doc_ids and question.get("expected_doc_ids"):
                    status, updated = process_question_docs(
                        submission, original, document_paths
                    )
                    if "[WARN]" in status:
                        raise RuntimeError(
                            f"Document correction failed for {qid}: {status}"
                        )
                    question = updated or question
            write_report(ref_file, {"document_ids": doc_ids, "question": question})
        digest = hashlib.sha256(
            json.dumps(
                [submission, question, JUDGE_MODEL, "medium"], sort_keys=True
            ).encode()
        ).hexdigest()
        cache = out / "judgments" / f"{qid}-{digest}.json"
        if cache.exists():
            return read(cache)
        if submission == previous_answers.get(qid) and question == effective.get(qid):
            result = previous_scores[qid]
            source = "prior identical submission"
        else:
            stripped = {
                **submission,
                "answer": strip_answer_citations(submission["answer"]),
            }
            result = score_answer(stripped, question, original[qid])
            if not result["correctness_reasoning"]:
                raise RuntimeError(f"Missing correctness judgment for {qid}")
            source = "new Onyx judgment"
        if question == effective.get(qid) and any(
            result[k] != previous_scores[qid][k]
            for k in ("document_recall_pct", "invalid_extra_docs")
        ):
            raise ValueError(f"Document scores changed for {qid}")
        record = {**result, "source": source, "submission_sha256": digest}
        write_report(cache, record)
        return record

    with (
        patch.object(openai.Stream, "__iter__", metered),
        ThreadPoolExecutor(max_workers=3) as pool,
    ):
        records = list(pool.map(score, cases))
    stats = compute_stats_for_group(records)
    write_report(out / f"{arm}-scores.json", {"summary": stats, "questions": records})
    print(arm, stats, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "arm", choices=["freeze", "fp32_only", "candidate", "prefix", "reranked"]
    )
    parser.add_argument(
        "--output", type=Path, default=HERE / "results/verifier-paired30"
    )
    parser.add_argument(
        "--prior",
        type=Path,
        default=PREVIOUS,
        help="Optional directory containing the previous official pilot",
    )
    args = parser.parse_args()
    score_arm(args.output.resolve(), args.arm, args.prior.resolve())
