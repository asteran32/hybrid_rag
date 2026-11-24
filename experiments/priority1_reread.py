"""Paired evaluation of local rereading on identical whole-corpus search results."""

import argparse
import json
import os
from collections import Counter
from functools import partial
from statistics import mean, median
from time import perf_counter

from overall80_calls import ModelResponseMissing, cached_chat
from overall80_development import BENCH, HERE, MODEL, OUT, prepare, read
from overall80_retrieval import reference_hits
from overall80_run import ids_for
from overall80_score import cached_verdict

from enterprise_agent.evaluation.runner import write_report
from enterprise_agent.generation import chat
from enterprise_agent.generation.corpus import configured_corpus
from enterprise_agent.generation.scope_review import compatibility_judge
from enterprise_agent.generation.service import answer_from_passages
from enterprise_agent.ingestion.loader import SOURCES
from enterprise_agent.models import AnswerScope, SearchFilter
from enterprise_agent.retrieval.corpus import CorpusRetriever, fusion_options
from enterprise_agent.retrieval.linked import (
    rerank_documents,
    resolve_reference,
    select_linked_passages,
)
from enterprise_agent.retrieval.reranking import score_passages
from enterprise_agent.storage.db import connect
from enterprise_agent.validation.entailment import classify_local


def cached_answer(row, context, store, filters, *, preserve_facts=False):
    try:
        response = answer_from_passages(
            row["question"],
            context.passages,
            filters,
            store,
            chat.generate_detailed,
            classify_local,
            repair=chat.repair_claims,
            judge_scope=compatibility_judge,
            include_titles=True,
            preserve_facts=preserve_facts,
        )
    except ModelResponseMissing:
        return {"status": "answer_cache_miss"}
    ids = [c.document_id for claim in response.claims for c in claim.citations]
    ids.extend(
        c.document_id for pair in response.conflicts for c in (pair.left, pair.right)
    )
    verdict = cached_verdict(row, list(dict.fromkeys(ids)), response.answer)
    if verdict is None:
        return {"status": "judge_cache_miss"}
    return {
        "status": "scored",
        "correct": verdict["answer_correct"],
        "completeness_pct": verdict["completeness_pct"],
    }


def measure(context, refs, gold):
    passages = list(context.passages.values())
    selected = {p.chunk.document_id for p in passages}
    length = sum(len(p.text) for p in passages)
    assert length <= 12000
    assert all(
        p.text == p.chunk.content[p.chunk_offset : p.chunk_offset + len(p.text)]
        for p in passages
    )
    matched = reference_hits(context.passages, refs)
    return {
        "span_hits": matched,
        "gold_docs_in_context": len(gold & selected),
        "chars": length,
        "quotes": len(passages),
    }


def summarize(rows, arm):
    positive = [r for r in rows if r["span_count"]]
    scored = [r[arm]["answer"] for r in rows if r[arm]["answer"]["status"] == "scored"]
    return {
        "questions": len(rows),
        "positive": len(positive),
        "reference_span_macro_pct": round(
            100 * mean(r[arm]["span_hits"] / r["span_count"] for r in positive), 2
        ),
        "reference_spans_matched": sum(r[arm]["span_hits"] for r in positive),
        "reference_spans": sum(r["span_count"] for r in positive),
        "context_document_recall_pct": round(
            100
            * mean(r[arm]["gold_docs_in_context"] / r["gold_docs"] for r in positive),
            2,
        ),
        "mean_chars": round(mean(r[arm]["chars"] for r in rows), 1),
        "quotes_checked": sum(r[arm]["quotes"] for r in rows),
        "answer_statuses": dict(Counter(r[arm]["answer"]["status"] for r in rows)),
        "official_overall": round(
            mean(s["correct"] * s["completeness_pct"] for s in scored), 2
        )
        if len(scored) == len(rows)
        else None,
    }


def run(split: str, *, preserve_facts: bool = False):
    ids = set(ids_for(split))
    questions = [
        q
        for q in map(json.loads, (BENCH / "questions.jsonl").read_text().splitlines())
        if q["question_id"] in ids
    ]
    ref_dir = (
        OUT / "dev-contexts"
        if split == "dev"
        else HERE / "results/priority1-reread/holdout-references"
    )
    names = read(BENCH / "generated_data/uuid_index.json")
    filters = SearchFilter(scope=AnswerScope(source_types=SOURCES))
    rows = []
    os.environ.update(
        ANSWER_PROVIDER="openai", ANSWER_MODEL=MODEL, OPENAI_API_KEY="offline-replay"
    )
    with connect() as db, cached_chat(OUT / "answer-calls", allow_new=False):
        store, dense = configured_corpus(db)
        if dense.provider.spec.provider != "model2vec":
            raise ValueError("use the local Model2Vec corpus")
        retriever = CorpusRetriever(
            store, dense, match_phrases=True, **fusion_options(True)
        )
        for q in questions:
            question, qid = q["question"], q["question_id"]
            hits, used = rerank_documents(
                question, retriever.search(question, 50, filters), store, filters
            )
            cache = {}
            inference_seconds = 0.0

            def score(query, texts, cache=cache):
                nonlocal inference_seconds
                missing = list(dict.fromkeys(t for t in texts if t not in cache))
                start = perf_counter()
                cache.update(zip(missing, score_passages(query, missing), strict=True))
                inference_seconds += perf_counter() - start
                return [cache[t] for t in texts]

            select = partial(
                select_linked_passages,
                question,
                hits,
                store,
                filters,
                12000,
                depth=10,
                follow=partial(resolve_reference, store),
                link_limit=2 - used,
                score=score,
            )
            base = select()
            inference_seconds = 0.0
            improved = select(reread=True)
            assert base.expanded_document_ids == improved.expanded_document_ids
            assert base.link_queries == improved.link_queries
            # Read evaluation labels only after freezing both contexts.
            gold = set(q["expected_doc_ids"])
            ref_file = ref_dir / f"{qid}.json"
            if gold and not ref_file.exists():
                prepare(q, names, ref_dir)
            refs = list(read(ref_file)["spans"].values()) if gold else []
            if gold and not refs:
                raise ValueError(f"No reference passages for {qid}")
            before, after = measure(base, refs, gold), measure(improved, refs, gold)
            before["answer"] = cached_answer(q, base, store, filters)
            changed = base.passages != improved.passages
            after["answer"] = (
                cached_answer(
                    q, improved, store, filters, preserve_facts=preserve_facts
                )
                if changed or preserve_facts
                else before["answer"]
            )
            additions = [
                {
                    "document_id": p.chunk.document_id,
                    "start": p.chunk.start_offset + p.chunk_offset,
                    "end": p.chunk.start_offset + p.chunk_offset + len(p.text),
                }
                for k, p in improved.passages.items()
                if k not in base.passages
            ]
            rows.append(
                {
                    "id": qid,
                    "gold_docs": len(gold),
                    "span_count": len(refs),
                    "initial_gold_top10": len(
                        gold & {h.document_id for h in hits[:10]}
                    ),
                    "reread_candidates": improved.reread_candidates,
                    "added_facets": improved.reread_facets,
                    "added_spans": additions,
                    "extra_model_seconds": round(inference_seconds, 3),
                    "baseline": before,
                    "reread": after,
                }
            )
            print(
                qid,
                before["span_hits"],
                after["span_hits"],
                improved.reread_facets,
                flush=True,
            )
    changes = [
        r["reread"]["span_hits"] - r["baseline"]["span_hits"]
        for r in rows
        if r["gold_docs"]
    ]
    scored_cases = [r for r in rows if r["reread_candidates"]]
    result = {
        "split": split,
        "corpus_manifest": store.manifest,
        "method": "linked-phrase",
        "depth": 10,
        "context_chars": 12000,
        "baseline": summarize(rows, "baseline"),
        "reread": summarize(rows, "reread"),
        "changed_contexts": sum(bool(r["added_facets"]) for r in rows),
        "improved": sum(n > 0 for n in changes),
        "regressed": sum(n < 0 for n in changes),
        "equal": sum(n == 0 for n in changes),
        "reranked_questions": len(scored_cases),
        "median_extra_model_seconds_when_run": round(
            median(r["extra_model_seconds"] for r in scored_cases), 3
        )
        if scored_cases
        else None,
        "results": rows,
    }
    name = "priority1-2" if preserve_facts else "priority1-reread"
    result["preserve_facts"] = preserve_facts
    write_report(HERE / f"{name}-{split}.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "holdout"), default="dev")
    parser.add_argument("--preserve-facts", action="store_true")
    args = parser.parse_args()
    run(args.split, preserve_facts=args.preserve_facts)
