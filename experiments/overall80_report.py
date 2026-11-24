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


def partial_development(base=OUT):
    from overall80_score import cached_verdict

    partial = {}
    questions = dev_questions()
    for arm in (
        "full-bm25",
        "full-control",
        "linked-10",
        "mapped-10",
        "linked-20",
        "linked-phrase",
    ):
        if (base / f"{arm}-30-scores.json").exists():
            continue
        answered = []
        scored = []
        for q in questions:
            qid = q["question_id"]
            path = base / arm / (qid + ".json")
            if not path.exists():
                continue
            case = read(path)
            answered.append(qid)
            if (
                cached_verdict(q, case["document_ids"], case["response"]["answer"])
                is not None
            ):
                scored.append(qid)
        missing = sorted(
            f.stem
            for f in (base / "missing-requests" / arm).glob("qst_*.json")
            if f.stem not in answered
        )
        if answered or missing:
            partial[arm] = {
                "offline_missing": len(missing),
                "target": len(questions),
                "generated": len(answered),
                "judged": len(scored),
                "generated_ids": answered,
                "judged_ids": scored,
            }
    return partial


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
            "full-bm25-legacy",
        }:
            continue
        cases = [read(OUT / arm / (r["question_id"] + ".json")) for r in qs]
        times = [r["seconds"] for r in cases if not r.get("cached_only", False)]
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
            "live_timing_count": len(times),
            "offline_replays": len(cases) - len(times),
            "p50_seconds": round(float(np.median(times)), 2) if times else None,
            "p95_seconds": round(float(np.percentile(times, 95)), 2) if times else None,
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
        "partial_development": partial_development(),
        "development_before_stable_ties": partial_development(OUT / "pre-stable-ties"),
        "phrase_context": read(OUT / "phrase-retrieval-dev.json")["summary"]
        if (OUT / "phrase-retrieval-dev.json").exists()
        else None,
        "ann_document_comparison": read(OUT / "ann-quality-dev.json")["summary"]
        if (OUT / "ann-quality-dev.json").exists()
        else None,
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
            k: v
            for k, v in read(OUT / "rerankers-paired-dev.json").items()
            if k != "cases"
        }
        if (OUT / "rerankers-paired-dev.json").exists()
        else None,
        "full_retrieval": read(OUT / "retrieval-dev.json")["summary"]
        if (OUT / "retrieval-dev.json").exists()
        else None,
    }


def render_results(report):
    labels = {
        "full-bm25-legacy": "전체 BM25 + 기존 답변 (초기 실행)",
        "full-bm25": "전체 BM25 + 기존 답변 (동점 순위 고정)",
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
    comparison = report.get("reranker_comparison")
    phrase = report.get("phrase_context")
    exact = report.get("ann_document_comparison")
    search_lines = []
    if comparison and phrase:
        mm, bge = comparison["summary"]["minilm"], comparison["summary"]["bge"]
        search_lines.extend(
            [
                "## 본문을 읽기 직전의 재정렬 결과",
                "",
                f"모델 비교에는 개발 30문항의 질문·대표 구간 {comparison['same_query_passage_pairs']:,}쌍을 사용했다. 두 재정렬기의 입력과 순서가 일치하는지 문항별로 검사하고, 같은 후보에 적용했다. MiniLM과 BGE는 CPU 스레드를 2개씩 사용했다. 27개 정답 보유 문항의 문서 Recall은 아래와 같다. [동일 입력 대조 코드](overall80_rerankers.py) · [BGE 원 모델](https://huggingface.co/BAAI/bge-reranker-v2-m3) · [측정한 INT8 변환본](https://huggingface.co/onnx-community/bge-reranker-v2-m3-ONNX/tree/6f5ff65298512715a1e669753bc754d2bc8f367b)",
                "",
                "| 검색 후보와 재정렬기 | Recall@1 | @5 | @10 | @20 |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for label, row in (
            ("가중 하이브리드 + MiniLM", mm),
            ("같은 후보 + BGE", bge),
            ("구문 보강 하이브리드 + MiniLM", phrase["ranked"]),
        ):
            search_lines.append(
                f"| {label} | {row['1']:.2f}% | {row['5']:.2f}% | {row['10']:.2f}% | {row['20']:.2f}% |"
            )
        narrow, wide = phrase["10/12000/1"], phrase["20/12000/1"]
        search_lines.extend(
            [
                "",
                f"후보 문서 대표 구간의 순위를 매기는 데 문항당 평균 MiniLM은 {comparison['mean_minilm_seconds']:.2f}초, BGE는 {comparison['mean_bge_seconds']:.2f}초가 걸렸다. 구문 보강 후보에서 12,000자 예산으로 10문서와 20문서를 읽었을 때, 최종 구간에 포함된 정답 문서 비율은 각각 {narrow['document_recall']:.2f}%, {wide['document_recall']:.2f}%였다. 개발용 정답 근거 구간과의 중복은 각각 {narrow['reference_span_overlap_pct']:.2f}%, {wide['reference_span_overlap_pct']:.2f}%였다. [구문 보강 후 전체 검색 측정](results/overall80-rollout/phrase-retrieval-dev.json)",
                "",
            ]
        )
    if exact:
        a, b = exact["hnsw"], exact["exact"]
        search_lines.extend(
            [
                f"벡터 후보를 전체 273만 청크에서 전수 해밍 거리로 찾아도, BM25와 결합한 상위 1·5·10·20·50문서의 정답 적중 집합은 개발 27문항 모두에서 같았다. 상위 20문서 ID 자체의 평균 일치율은 {exact['cross_method']['20']['mean_candidate_id_overlap_pct']:.2f}%였다. 캐시가 준비된 같은 로컬 환경에서 전체 초기 검색의 지연 중앙값/p95는 HNSW {a['median_seconds']:.3f}/{a['p95_seconds']:.3f}초, 전수 해밍 검색 {b['median_seconds']:.3f}/{b['p95_seconds']:.3f}초였다. [원문 후보·질문 순서·지연 측정](overall80_ann.py)",
                "",
            ]
        )
    out = search_lines + out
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
        if "full-bm25-30" in included and "full-bm25-legacy-30" in included:
            x = report["operations"]["full-bm25-30"]
            out.extend(
                [
                    f"BM25 기준선의 현재 구현을 재실행해 전체 30문항의 공식 점수를 검산했다. 원본에서 다시 확인한 인용은 {x['exact_citations']}/{x['citations_including_disputes']}개였다. 정보 없음 문항은 {x['info_not_found_total']}개 중 {x['correct_info_not_found']}개가 정답이었다.",
                    "",
                ]
            )
        for key in included:
            n = key.rsplit("-", 1)[-1]
            if n not in {"100", "500"}:
                continue
            x = report["operations"][key]
            latency = (
                f"온라인으로 실행한 {x['live_timing_count']}문항의 응답 지연 중앙값은 {x['p50_seconds']:.2f}초, p95는 {x['p95_seconds']:.2f}초였다."
                if x["live_timing_count"]
                else "모든 답변을 오프라인 재생하여 온라인 지연 측정값은 없다."
            )
            out.append(
                f"- {labels[key.rsplit('-', 1)[0]]} {n}문항에서 원본과 일치한 인용은 {x['exact_citations']}/{x['citations_including_disputes']}개였다. {latency} 정보 없음 문항은 {x['info_not_found_total']}개 중 {x['correct_info_not_found']}개가 정답이었다. 문항당 답변 모델 호출은 {x['mean_answer_model_calls']:.2f}회, 입력·출력 토큰은 각각 {x['mean_answer_input_tokens']:,}개와 {x['mean_answer_output_tokens']:,}개였다."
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
    if report["partial_development"]:
        out.extend(
            [
                "",
                "동점 처리 수정 후, 저장한 모델 응답만 허용해 각 조건을 재실행했다. 질문·모델·프롬프트·원문·순서가 모두 일치하는 응답만 재사용했다. 공식 심사를 재사용하려면 최종 답변과 제출 문서도 같아야 한다. 미완료 구성에는 개발 전체 Overall을 부여하지 않았다.",
                "",
                "| 현재 구성 (각 30문항) | 검증 완료 답변 | 동일 제출에 대한 공식 채점 | 추가 모델 응답 필요 확인 |",
                "|---|---:|---:|---:|",
            ]
        )
        for name, progress in report["partial_development"].items():
            out.append(
                f"| {labels[name]} | {progress['generated']} | {progress['judged']} | {progress['offline_missing']} |"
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
