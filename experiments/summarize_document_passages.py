"""Verify paired evidence, source offsets and judgments, then export a portable summary."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from run_document_passage_pilot import MODEL, digest
from run_verifier_comparison import BENCH, HERE, PILOT, read, rows

from enterprise_agent.embeddings import ModelSpec
from enterprise_agent.evaluation.runner import question_file_sha256
from enterprise_agent.generation.service import CONTEXT_CHARS
from enterprise_agent.models import AnswerScope, SearchFilter
from enterprise_agent.retrieval.passages import (
    EXPANDED_DOCUMENTS,
    WINDOW_CHARS,
    WINDOW_UNITS,
)
from enterprise_agent.retrieval.reranking import MODEL as RERANKER
from enterprise_agent.retrieval.reranking import REVISION
from enterprise_agent.storage.db import connect
from enterprise_agent.storage.search import SearchStore
from enterprise_agent.storage.snapshot import corpus_snapshot

ARMS = ("prefix", "reranked")
# The earlier exploratory context probe examined these eight questions.
PROBED = {
    "qst_0051",
    "qst_0054",
    "qst_0064",
    "qst_0026",
    "qst_0169",
    "qst_0033",
    "qst_0280",
    "qst_0173",
}


def outside(document: str, start: int, end: int, ranges: dict) -> int:
    """Count characters outside the union of this document's original intervals."""
    cursor, unseen = start, 0
    for left, right in sorted(ranges.get(document, [])):
        if left >= end:
            break
        if right <= cursor:
            continue
        unseen += max(0, left - cursor)
        cursor = min(end, right)
    return unseen + end - cursor


def verify_arm(data: dict, store: SearchStore, filters: SearchFilter, arm: str) -> dict:
    selected = list(data["selected_passages"].values())
    ids = data["chunk_ids"]
    current = store.load_evidence(
        list(dict.fromkeys([*ids, *(p["chunk_id"] for p in selected)])), filters
    )
    original, displayed = defaultdict(list), defaultdict(list)
    for cid in ids:
        c = current[cid]
        original[c.document_id].append((c.start_offset, c.end_offset))
    assert list(original) == data["document_ids"]
    if arm == "reranked":
        assert data["expanded_document_ids"] == data["document_ids"][:3]
        leaders = set(data["expanded_document_ids"])
    choices = set()
    added = 0
    for p in selected:
        doc, cid, a, b = (
            p["document_id"],
            p["chunk_id"],
            p["start_offset"],
            p["end_offset"],
        )
        c = current[cid]
        assert doc == c.document_id and c.start_offset <= a < b <= c.end_offset
        assert c.content[a - c.start_offset : b - c.start_offset] == p["text"]
        choices.add((doc, cid, a, b, p["text"]))
        if arm == "reranked":
            assert doc in leaders or cid in ids
            assert not any(x < b and a < y for x, y in displayed[doc])
        displayed[doc].append((a, b))
        added += outside(doc, a, b, original)
    answer = data["response"]
    citations = [c for claim in answer["claims"] for c in claim["citations"]]
    conflicting = [
        c for pair in answer["conflicts"] for c in (pair["left"], pair["right"])
    ]
    for c in [*citations, *conflicting]:
        assert (
            c["document_id"],
            c["chunk_id"],
            c["start_offset"],
            c["end_offset"],
            c["quote"],
        ) in choices
    assert not data["audit"]["repair_error"]
    chars = sum(len(p["text"]) for p in selected)
    assert chars <= 6000
    return {
        "status": answer["status"],
        "claims": len(answer["claims"]),
        "citations": len(citations),
        "context_chars": chars,
        "chars_outside_initial_hits": added,
        "citations_outside_initial_hits": sum(
            outside(c["document_id"], c["start_offset"], c["end_offset"], original) > 0
            for c in citations
        ),
        "expanded_documents": len(data.get("expanded_document_ids", [])),
        "candidate_windows": data.get("candidate_windows"),
        "seconds": data["seconds"],
    }


def usage(root: Path) -> dict:
    amounts = {}
    for arm in ARMS:
        grouped = defaultdict(list)
        for path in (root / "calls" / arm).glob("*/*.json"):
            r = read(path)["response"]
            assert r["model"] == MODEL
            u = r["usage"]
            grouped[path.stem].append(
                (
                    u["prompt_tokens"],
                    (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0,
                    u["completion_tokens"],
                )
            )
        for name, values in grouped.items():
            amounts[f"{arm}_{name}"] = price(values, 0.75, 0.075, 4.5)
    judge_log = root / "judge-usage.jsonl"
    judges = rows(judge_log) if judge_log.exists() else []
    assert len({r["id"] for r in judges}) == len(judges)
    assert all(
        r["model"] == "gpt-5.4-2026-03-05" and r["effort"] == "medium" for r in judges
    )
    amounts["official_judges"] = price(
        [
            (
                r["usage"]["input_tokens"],
                r["usage"]["input_tokens_details"]["cached_tokens"],
                r["usage"]["output_tokens"],
            )
            for r in judges
        ],
        2.5,
        0.25,
        15,
    )
    return amounts


def price(
    values: list[tuple[int, int, int]],
    input_rate: float,
    cache_rate: float,
    output_rate: float,
) -> dict:
    inputs = sum(v[0] for v in values)
    cached = sum(v[1] for v in values)
    outputs = sum(v[2] for v in values)
    return {
        "calls": len(values),
        "input_tokens": inputs,
        "cached_input_tokens": cached,
        "output_tokens": outputs,
        "standard_usd": round(
            (
                (inputs - cached) * input_rate
                + cached * cache_rate
                + outputs * output_rate
            )
            / 1e6,
            7,
        ),
    }


def previous_marker_check(root: Path, questions: dict) -> dict | None:
    """Score previously identified phrases after generation, when the probe is available."""
    probe = HERE / "results/hybrid-overall-research/context-probe.json"
    if not probe.exists():
        return None
    cases = {}
    for qid, item in read(probe)["cases"].items():
        gold_ids = questions[qid]["expected_doc_ids"]
        cases[qid] = {}
        for arm in ARMS:
            selected = read(root / arm / f"{qid}.json")["selected_passages"]
            texts = [
                p["text"].casefold()
                for p in selected.values()
                if p["document_id"] in gold_ids
            ]
            cases[qid][arm] = all(
                any(anchor.casefold() in text for text in texts)
                for anchor in item["anchors"]
            )
    return {
        "questions": cases,
        "all_markers_visible": {a: sum(r[a] for r in cases.values()) for a in ARMS},
    }


def summarize(root: Path) -> dict:
    pilot = read(PILOT)
    prior = read(HERE / "verifier-paired30-summary.json")
    questions_path = BENCH / "questions.jsonl"
    assert question_file_sha256(questions_path) == pilot["questions_sha256"]
    questions = {r["question_id"]: r for r in rows(questions_path)}
    historical = {r["question_id"]: r for r in prior["questions"]}
    cases = [r["question_id"] for r in pilot["questions"]]
    scores = {arm: read(root / f"{arm}-scores.json") for arm in ARMS}
    by_id = {
        arm: {r["question_id"]: r for r in result["questions"]}
        for arm, result in scores.items()
    }
    assert all(set(records) == set(cases) for records in by_id.values())
    per_case = []
    with connect() as db, db.transaction():
        db.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        assert (
            corpus_snapshot(db, ModelSpec(**pilot["embedding"]).key) == pilot["corpus"]
        )
        store = SearchStore(db)
        filters = SearchFilter(
            scope=AnswerScope(source_types=tuple(pilot["corpus"]["by_source"]))
        )
        for q in cases:
            prefix, ranked = (read(root / arm / f"{q}.json") for arm in ARMS)
            assert (
                prefix["chunk_ids"] == ranked["chunk_ids"]
                and prefix["document_ids"] == ranked["document_ids"]
            )
            texts = {
                label: p["text"] for label, p in prefix["selected_passages"].items()
            }
            assert (
                digest([questions[q]["question"], prefix["chunk_ids"], texts])
                == historical[q]["input_sha256"]
            )
            result = {
                "question_id": q,
                "initial_documents": len(ranked["document_ids"]),
            }
            for arm, data in zip(ARMS, (prefix, ranked), strict=True):
                score = by_id[arm][q]
                result[arm] = {
                    **verify_arm(data, store, filters, arm),
                    "correct": score["answer_correct"],
                    "completeness_pct": score["completeness_pct"],
                    "overall": score["completeness_pct"]
                    if score["answer_correct"]
                    else 0,
                }
            for key in ("document_recall_pct", "invalid_extra_docs"):
                assert by_id["prefix"][q][key] == by_id["reranked"][q][key]
                result[key] = by_id["prefix"][q][key]
            per_case.append(result)
    arms = {}
    for arm in ARMS:
        data = [r[arm] for r in per_case]
        arms[arm] = {
            **scores[arm]["summary"],
            "status_counts": dict(Counter(r["status"] for r in data)),
            "correct_substantive_answers": sum(
                r["correct"] and r["status"] != "abstained" for r in data
            ),
            "incorrect_substantive_answers": sum(
                not r["correct"] and r["status"] != "abstained" for r in data
            ),
            "questions_with_context_outside_initial_hits": sum(
                r["chars_outside_initial_hits"] > 0 for r in data
            ),
            "questions_citing_outside_initial_hits": sum(
                r["citations_outside_initial_hits"] > 0 for r in data
            ),
            "median_seconds": {
                k: round(median(r["seconds"][k] for r in data), 3)
                for k in ("retrieval", "selection", "answer", "total")
            },
        }
        assert (
            round(sum(r["overall"] for r in data) / len(data), 2)
            == arms[arm]["combined_correctness_completeness_score"]
        )
    return {
        "dataset_commit": pilot["dataset_version"],
        "corpus": pilot["corpus"],
        "question_sha256": pilot["questions_sha256"],
        "answer_model": MODEL,
        "reranker": RERANKER,
        "reranker_revision": REVISION,
        "judge": "gpt-5.4-2026-03-05 medium",
        "passage_settings": {
            "initial_chunks": 10,
            "candidates_per_retriever": 50,
            "rrf_constant": 60,
            "expanded_documents": EXPANDED_DOCUMENTS,
            "window_chars": WINDOW_CHARS,
            "window_units": WINDOW_UNITS,
            "context_chars": CONTEXT_CHARS,
        },
        "previous_pilot_overall": prior["metrics"]["candidate"][
            "combined_correctness_completeness_score"
        ],
        "arms": arms,
        "overall_by_prior_probe": {
            group: {
                "questions": len(subset),
                **{
                    arm: round(sum(r[arm]["overall"] for r in subset) / len(subset), 2)
                    for arm in ARMS
                },
            }
            for group, subset in (
                (
                    "previously_probed",
                    [r for r in per_case if r["question_id"] in PROBED],
                ),
                (
                    "other_pilot_questions",
                    [r for r in per_case if r["question_id"] not in PROBED],
                ),
            )
        },
        "usage": usage(root),
        "previous_marker_check": previous_marker_check(root, questions),
        "questions": per_case,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results", type=Path, default=HERE / "results/document-passages30"
    )
    parser.add_argument(
        "--output", type=Path, default=HERE / "document-passages30-summary.json"
    )
    args = parser.parse_args()
    summary = summarize(args.results)
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in ("arms", "usage")}, indent=2))
