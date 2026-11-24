"""Summarize actual rollout artifacts, with paired uncertainty and completed-call costs."""

import json
from collections import Counter
from functools import lru_cache
from statistics import mean

import numpy as np
from overall80_development import BENCH, HERE, OUT, dev_questions, read

from enterprise_agent.evaluation.runner import write_report


def metric(row):
    return row["completeness_pct"] if row["answer_correct"] else 0.0


def paired(a, b):
    by_id = {r["question_id"]: metric(r) for r in a}
    diffs = np.asarray([metric(r) - by_id[r["question_id"]] for r in b], dtype=float)
    draws = np.random.default_rng(812).choice(diffs, (10000, len(diffs))).mean(axis=1)
    return {
        "difference": round(float(diffs.mean()), 2),
        "paired_95": [round(float(n), 2) for n in np.quantile(draws, [0.025, 0.975])],
    }


@lru_cache(maxsize=256)
def original_chunks(did, path):
    from enterprise_agent.ingestion.chunking import chunk_document
    from enterprise_agent.models import ChunkSettings
    from enterprise_agent.storage.corpus import read_source

    doc, _ = read_source((BENCH / "generated_data/sources").resolve(), path, did)
    return doc.content, {
        c.chunk_id: c for c in chunk_document(doc, ChunkSettings(strategy="structure"))
    }


def exact_citation(c):
    text, chunks = original_chunks(c["document_id"], c["source_path"])
    chunk = chunks.get(c["chunk_id"])
    start, end = c["start_offset"], c["end_offset"]
    return bool(
        chunk
        and chunk.start_offset <= start < end <= chunk.end_offset
        and text[start:end] == c["quote"]
    )


def costs():
    rows = Counter()
    for path in (OUT / "answer-calls").glob("*.json"):
        u = read(path)["usage"]
        rows["answer_calls"] += 1
        rows["answer_input"] += u["prompt_tokens"]
        rows["answer_cached"] += (u.get("prompt_tokens_details") or {}).get(
            "cached_tokens", 0
        ) or 0
        rows["answer_output"] += u["completion_tokens"]
    for path in (OUT / "usage-judge").glob("*.json"):
        u = read(path)["usage"]
        rows["judge_calls"] += 1
        rows["judge_input"] += u["input_tokens"]
        rows["judge_cached"] += (u.get("input_tokens_details") or {}).get(
            "cached_tokens", 0
        ) or 0
        rows["judge_output"] += u["output_tokens"]
    rows["embedding_tokens"] = sum(
        read(f)["embedding_input_tokens"]
        for f in (OUT / "embeddings").glob("openai-*.json")
    )
    rate = lambda name, i, c, o: (
        (
            (rows[name + "_input"] - rows[name + "_cached"]) * i
            + rows[name + "_cached"] * c
            + rows[name + "_output"] * o
        )
        / 1e6
    )
    return {
        **rows,
        "answer_usd": round(rate("answer", 0.75, 0.075, 4.50), 5),
        "judge_usd": round(rate("judge", 2.50, 0.25, 15), 5),
        "embedding_usd": round(rows["embedding_tokens"] * 0.02 / 1e6, 5),
    }


def summarize():
    scores = {}
    details = {}
    development = {q["question_id"] for q in dev_questions()}
    holdout = set(read(HERE / "overall80-holdout100.json"))
    for f in sorted(OUT.glob("*-scores.json")):
        data = read(f)
        key = f.stem.removesuffix("-scores")
        qs = data["questions"]
        summary = data["summary"]
        scores[key] = {
            **summary,
            "correct_conditional_completeness": round(
                mean([r["completeness_pct"] for r in qs if r["answer_correct"]] or [0]),
                2,
            ),
        }
        details[key] = qs
        if len(qs) >= 100:
            scores[key]["by_type"] = {
                t: round(mean(metric(r) for r in qs if r["question_type"] == t), 2)
                for t in sorted({r["question_type"] for r in qs})
            }
            remaining = [metric(r) for r in qs if r["question_id"] not in development]
            scores[key]["excluding_development"] = round(mean(remaining), 2)
            unseen = [
                metric(r) for r in qs if r["question_id"] not in development | holdout
            ]
            if unseen:
                scores[key]["excluding_development_and_holdout"] = {
                    "count": len(unseen),
                    "overall": round(mean(unseen), 2),
                }
            scores[key]["type_counts"] = dict(Counter(r["question_type"] for r in qs))
    embeddings = {
        f.stem: {k: v for k, v in read(f).items() if k not in {"questions"}}
        for f in sorted((OUT / "embeddings").glob("*.json"))
    }
    lexical = read(OUT / "bm25-dev.json")
    latency = [r["seconds"] for r in lexical["questions"]]
    pairs = {}
    for control, arm in (
        ("current-30", "current-draft-30"),
        ("spans-draft-30", "facets-spans-draft-30"),
        ("full-control-100", "linked-10-100"),
        ("full-control-100", "linked-20-100"),
        ("full-control-100", "linked-6k-100"),
        ("full-control-100", "mapped-10-100"),
    ):
        if control in details and arm in details:
            pairs[arm + " minus " + control] = paired(details[control], details[arm])
    operations = {}
    for key, qs in details.items():
        arm = key.rsplit("-", 1)[0]
        if arm not in {
            "linked-10",
            "linked-20",
            "linked-6k",
            "mapped-10",
            "full-control",
            "full-bm25",
        }:
            continue
        cases = [read(OUT / arm / (r["question_id"] + ".json")) for r in qs]
        times = [r["seconds"] for r in cases]
        citations = [
            c
            for case in cases
            for claim in case["response"]["claims"]
            for c in claim["citations"]
        ]
        citations += [
            side
            for case in cases
            for dispute in case["response"]["conflicts"]
            for side in (dispute["left"], dispute["right"])
        ]
        exact = sum(exact_citation(c) for c in citations)
        if exact != len(citations):
            raise ValueError(
                f"citation no longer agrees with immutable original source in {key}"
            )
        unknown = [
            (r, c)
            for r, c in zip(qs, cases, strict=True)
            if r["question_type"] == "info_not_found"
        ]
        operations[key] = {
            "p50_seconds": round(float(np.median(times)), 2),
            "p95_seconds": round(float(np.percentile(times, 95)), 2),
            "answer_status": dict(Counter(r["response"]["status"] for r in cases)),
            "citations_including_disputes": len(citations),
            "exact_citations": exact,
            "correct_info_not_found": sum(r["answer_correct"] for r, c in unknown),
            "info_not_found_total": len(unknown),
            "mean_additional_queries": round(
                mean(c.get("additional_queries", 0) for c in cases), 2
            ),
            "mean_submitted_documents": round(
                mean(len(r["document_ids"]) for r in cases), 2
            ),
        }
    return {
        "corpus": read(OUT / "full-lexical.json"),
        "bm25_dev": {
            **{k: v for k, v in lexical.items() if k != "questions"},
            "p95_seconds": round(float(np.percentile(latency, 95)), 3),
        },
        "embeddings": embeddings,
        "official": scores,
        "paired": pairs,
        "operations": operations,
        "completed_usage": costs(),
        "evidence_coverage": {
            f.stem.removeprefix("source-coverage-"): {
                k: v for k, v in read(f).items() if k != "cases"
            }
            for f in sorted(OUT.glob("source-coverage-*.json"))
        },
        "full_hybrid": {
            k: v
            for k, v in read(OUT / "full-hybrid-dev.json").items()
            if k not in ("cases", "explain")
        }
        if (OUT / "full-hybrid-dev.json").exists()
        else None,
        "full_retrieval": read(OUT / "retrieval-dev.json")["summary"]
        if (OUT / "retrieval-dev.json").exists()
        else None,
    }


if __name__ == "__main__":
    result = summarize()
    write_report(HERE / "overall80-rollout-summary.json", result)
    print(json.dumps(result["completed_usage"]))
