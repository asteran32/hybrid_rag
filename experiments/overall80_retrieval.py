"""Compare candidate depth, quantization and context recall on development questions only."""

from statistics import mean
from time import perf_counter

from overall80_development import OUT, dev_questions, read

from enterprise_agent.evaluation.runner import write_report
from enterprise_agent.generation.corpus import configured_corpus
from enterprise_agent.ingestion.loader import SOURCES
from enterprise_agent.models import AnswerScope, SearchFilter
from enterprise_agent.retrieval.corpus import CorpusRetriever, dense_pool
from enterprise_agent.retrieval.linked import (
    rerank_documents,
    resolve_reference,
    select_linked_passages,
)
from enterprise_agent.storage.corpus_vectors import vectors
from enterprise_agent.storage.db import connect


def evaluate():
    from functools import partial

    from enterprise_agent.retrieval.reranking import score_passages

    filters = SearchFilter(scope=AnswerScope(source_types=SOURCES))
    rows = []
    with connect() as db:
        store, dense = configured_corpus(db)
        retriever = CorpusRetriever(store, dense)
        for q in dev_questions():
            qid = q["question_id"]
            path = OUT / "retrieval-dev" / f"{qid}.json"
            if path.exists():
                rows.append(read(path))
                continue
            start = perf_counter()
            text = q["question"]
            hits = retriever.search(text, 50, filters)
            ranked, used = rerank_documents(text, hits, store, filters)
            # Reuse exact MiniLM logits when the depth or character budget changes.
            cache = {}

            def score(question, choices, cache=cache):
                missing = list(dict.fromkeys(v for v in choices if v not in cache))
                cache.update(
                    zip(missing, score_passages(question, missing), strict=True)
                )
                return [cache[v] for v in choices]

            variants = {}
            raw_context = (
                read(OUT / "dev-contexts" / f"{qid}.json")["spans"]
                if q["expected_doc_ids"]
                else {}
            )
            for depth, budget, links in (
                (10, 6000, False),
                (10, 12000, False),
                (10, 12000, True),
                (20, 12000, True),
            ):
                ranked_context = select_linked_passages(
                    text,
                    ranked,
                    store,
                    filters,
                    budget,
                    depth=depth,
                    score=score,
                    follow=partial(resolve_reference, store) if links else None,
                    link_limit=2 - used,
                )
                # Measure overlap with development reference-fact-selected source spans, with exact coordinates.
                chosen = ranked_context.passages.values()
                covered = sum(
                    any(
                        p.chunk.document_id == span["document_id"]
                        and min(
                            p.chunk.start_offset + p.chunk_offset + len(p.text),
                            span["end_offset"],
                        )
                        - max(
                            p.chunk.start_offset + p.chunk_offset, span["start_offset"]
                        )
                        >= min(60, len(span["text"]))
                        for p in chosen
                    )
                    for span in raw_context.values()
                )
                variants[f"{depth}/{budget}/{int(links)}"] = {
                    "docs": ranked_context.expanded_document_ids,
                    "selected": list(
                        dict.fromkeys(p.chunk.document_id for p in chosen)
                    ),
                    "span_hits": covered,
                    "spans": len(raw_context),
                    "reranked_windows": ranked_context.candidate_windows,
                }
            query = vectors(dense.provider, [text])
            # HNSW candidate recall at identical Hamming distance: include all ties at the exact cutoff.
            approx = dense.candidates(query, dense_pool(50), filters)
            exact = dense.candidates(query, dense_pool(50), filters, exact=True)
            cutoff = exact[-1]["distance"] if exact else 0
            row = {
                "id": qid,
                "initial": [h.document_id for h in hits],
                "ranked": [h.document_id for h in ranked],
                "variants": variants,
                "ann_within_exact_cutoff": mean(r["distance"] <= cutoff for r in approx)
                if approx
                else 0,
                "seconds": perf_counter() - start,
            }
            write_report(path, row)
            rows.append(row)
    labels = {q["question_id"]: set(q["expected_doc_ids"]) for q in dev_questions()}
    pos = [r for r in rows if labels[r["id"]]]
    summary = {}
    for stage in ("initial", "ranked"):
        summary[stage] = {
            str(k): round(
                100
                * mean(
                    len(labels[r["id"]].intersection(r[stage][:k]))
                    / len(labels[r["id"]])
                    for r in pos
                ),
                2,
            )
            for k in (1, 5, 10, 20, 50)
        }
    for arm in rows[0]["variants"]:
        summary[arm] = {
            "document_recall": round(
                100
                * mean(
                    len(labels[r["id"]].intersection(r["variants"][arm]["selected"]))
                    / len(labels[r["id"]])
                    for r in pos
                ),
                2,
            ),
            "reference_span_overlap_pct": round(
                100
                * mean(
                    r["variants"][arm]["span_hits"] / r["variants"][arm]["spans"]
                    for r in pos
                ),
                2,
            ),
        }
    summary["hnsw_candidates_within_exact_hamming_cutoff_pct"] = round(
        100 * mean(r["ann_within_exact_cutoff"] for r in rows), 2
    )
    write_report(OUT / "retrieval-dev.json", {"summary": summary, "cases": rows})
    print(summary, flush=True)


if __name__ == "__main__":
    evaluate()
