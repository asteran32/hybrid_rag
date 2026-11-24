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
        ("full-control-100", "linked-phrase-100"),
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
            "linked-phrase",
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
        calls = []
        for case in cases:
            log = case["audit"]
            calls.extend(
                record["info"]
                for record in (log["generation"], log["repair"])
                if record
            )
            calls.extend(
                record
                for record in (log["scope_generation"], log["map_generation"])
                if record
            )
        operations[key] = {
            "mean_answer_model_calls": round(len(calls) / len(cases), 2),
            "mean_answer_input_tokens": round(
                sum(r["input_tokens"] or 0 for r in calls) / len(cases)
            ),
            "mean_answer_output_tokens": round(
                sum(r["output_tokens"] or 0 for r in calls) / len(cases)
            ),
            "mean_reranked_windows": round(
                mean(r["candidate_windows"] for r in cases), 1
            ),
            "workers": dict(
                Counter(str(r.get("workers", "unrecorded")) for r in cases)
            ),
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
        "fusion_settings": read(OUT / "fusion-dev.json")["settings"],
        "phrase_settings": read(OUT / "phrase-dev.json")["summary"],
        "reranker_comparison": {
            k: v for k, v in read(OUT / "rerankers-dev.json").items() if k != "cases"
        }
        if (OUT / "rerankers-dev.json").exists()
        else None,
        "full_retrieval": read(OUT / "retrieval-dev.json")["summary"]
        if (OUT / "retrieval-dev.json").exists()
        else None,
    }


def render_results(report):
    labels = {
        "full-bm25": "전체 BM25 + 기존 답변",
        "full-control": "전체 하이브리드 + 기존 답변",
        "linked-10": "개선형 10문서 · 12,000자",
        "linked-20": "개선형 20문서 · 12,000자",
        "linked-phrase": "구문 일치 보강 10문서 · 12,000자",
        "linked-6k": "개선형 10문서 · 6,000자",
        "mapped-10": "항목별 근거 추출·추가 검색",
    }
    out = [
        "## 공식 점수와 인용 검산",
        "",
        "| 질문 | 검색·답변 구성 | Overall | 정답률 | 완전성 | 문서 Recall | 불필요 문서 평균 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    included = []
    for n, cohort in ((30, "개발 30"), (100, "사전 고정 100"), (500, "전체 500")):
        for name, label in labels.items():
            key = f"{name}-{n}"
            if key not in report["official"]:
                continue
            r = report["official"][key]
            out.append(
                f"| {cohort} | {label} | {r['combined_correctness_completeness_score']:.2f} | {r['average_correctness_pct']:.2f}% | {r['average_completeness_pct']:.2f}% | {r['average_recall_pct']:.2f}% | {r['average_invalid_extra_docs']:.2f} |"
            )
            included.append(key)
    if included:
        out.extend(
            [
                "",
                "완전성은 오답을 포함한 전체 문항 평균이다. 문서 Recall과 불필요 문서 수는 공식 평가기가 정답 문서를 정의한 문항에 대해 집계했다. 대조군은 처음 찾은 상위 문서, 개선형은 최종 답변에 실제로 인용된 지지·반박 문서를 제출했다. [공식 문서 보정 및 채점](overall80_score.py)",
                "",
            ]
        )
        for key in included:
            n = key.rsplit("-", 1)[-1]
            if n not in {"100", "500"}:
                continue
            x = report["operations"][key]
            out.append(
                f"- {labels[key.rsplit('-', 1)[0]]} {n}문항에서 원본과 일치한 인용은 {x['exact_citations']}/{x['citations_including_disputes']}개였다. 전체 응답 지연 중앙값은 {x['p50_seconds']:.2f}초, p95는 {x['p95_seconds']:.2f}초였다. 정보 없음 문항은 {x['info_not_found_total']}개 중 {x['correct_info_not_found']}개가 정답이었다. 문항당 답변 모델 호출은 {x['mean_answer_model_calls']:.2f}회, 입력·출력 토큰은 각각 {x['mean_answer_input_tokens']:,}개와 {x['mean_answer_output_tokens']:,}개였다."
            )
        for key, stat in report["paired"].items():
            if "full-control-100" in key:
                lo, hi = stat["paired_95"]
                out.extend(
                    [
                        "",
                        f"동일한 검증 100문항에서 대조군 대비 Overall 차이는 **{stat['difference']:+.2f}점**이었다. 문항 쌍을 10,000회 재표집한 95% 구간은 **[{lo:+.2f}, {hi:+.2f}]점**이다.",
                    ]
                )
        for key in included:
            if key.endswith("-500"):
                r = report["official"][key]
                unseen = r["excluding_development_and_holdout"]
                out.extend(
                    [
                        "",
                        f"전체 500문항 중 개발 30개를 제외한 470문항의 Overall은 **{r['excluding_development']:.2f}**였다. 검증에 쓴 100개까지 제외한 {unseen['count']}문항은 **{unseen['overall']:.2f}**였다.",
                        "",
                        "| 공식 질문 유형 | 문항 | Overall |",
                        "|---|---:|---:|",
                    ]
                )
                out.extend(
                    f"| {t} | {r['type_counts'][t]} | {v:.2f} |"
                    for t, v in r["by_type"].items()
                )
    u = report["completed_usage"]
    out.extend(
        [
            "",
            "### 실행 비용",
            "",
            f"이번 롤아웃에서 새로 기록한 GPT-5.4 mini 응답(답변·검증·근거 진단)은 {u['answer_calls']:,}회로 US${u['answer_usd']:.4f}, 공식 GPT-5.4 심사는 {u['judge_calls']:,}회로 US${u['judge_usd']:.4f}, OpenAI 표본 임베딩은 US${u['embedding_usd']:.4f}였다. 저장된 실제 토큰 사용량을 표준 단가로 환산한 합계는 **US${u['answer_usd'] + u['judge_usd'] + u['embedding_usd']:.4f}**다. 이전 실험에서 재사용한 응답은 합계에서 제외했다. [전체 집계](overall80-rollout-summary.json)",
        ]
    )
    file = HERE / "overall80-rollout.md"
    marker = "<!-- rollout-measured -->"
    original = file.read_text().split(marker, 1)[0].rstrip()
    file.write_text(original + "\n\n" + marker + "\n\n" + "\n".join(out).strip() + "\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--markdown", action="store_true")
    args = parser.parse_args()
    result = summarize()
    write_report(HERE / "overall80-rollout-summary.json", result)
    if args.markdown:
        render_results(result)
    print(json.dumps(result["completed_usage"]))
