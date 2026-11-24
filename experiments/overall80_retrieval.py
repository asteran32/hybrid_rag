"""Compare candidate depth, quantization and context recall on development questions only."""

from statistics import mean
from time import perf_counter

from overall80_development import OUT, dev_questions, read

from enterprise_agent.evaluation.runner import write_report
from enterprise_agent.generation.corpus import configured_corpus
from enterprise_agent.ingestion.loader import SOURCES
from enterprise_agent.models import AnswerScope, SearchFilter
from enterprise_agent.retrieval.corpus import (
    CorpusRetriever,
    dense_pool,
    fusion_options,
)
from enterprise_agent.retrieval.linked import (
    rerank_documents,
    resolve_reference,
    select_linked_passages,
)
from enterprise_agent.storage.corpus_vectors import vectors
from enterprise_agent.storage.db import connect


def evaluate(*, phrases=False):
    from functools import partial

    from enterprise_agent.retrieval.reranking import score_passages

    filters = SearchFilter(scope=AnswerScope(source_types=SOURCES))
    rows = []
    condition = "phrase-retrieval-dev" if phrases else "retrieval-dev"
    with connect() as db:
        store, dense = configured_corpus(db)
        retriever = CorpusRetriever(
            store, dense, match_phrases=phrases, **fusion_options(True)
        )
        for q in dev_questions():
            qid = q["question_id"]
            path = OUT / condition / f"{qid}.json"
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
                "ann_exact_ids": (
                    len(
                        {(r["row_id"], r["position"]) for r in exact}.intersection(
                            (r["row_id"], r["position"]) for r in approx
                        )
                    )
                    / len(exact)
                    if exact
                    else 0
                ),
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
    summary["hnsw_exact_hamming_id_overlap_pct"] = round(
        100 * mean(r["ann_exact_ids"] for r in rows), 2
    )
    write_report(OUT / (condition + ".json"), {"summary": summary, "cases": rows})
    print(summary, flush=True)


def initial_only():
    from psycopg import sql

    from enterprise_agent.storage.corpus_vectors import signatures

    filters = SearchFilter(scope=AnswerScope(source_types=SOURCES))
    cases = []
    with connect() as db:
        store, dense = configured_corpus(db)
        retriever = CorpusRetriever(store, dense)
        table = sql.Identifier(dense.name)
        counts = db.execute(
            sql.SQL(
                "SELECT count(*) AS children,count(DISTINCT row_id) AS documents,count(*) FILTER(WHERE position=0) AS first_children FROM {}"
            ).format(table)
        ).fetchone()
        size = db.execute(
            "SELECT pg_relation_size(%s) AS table_bytes,pg_indexes_size(%s) AS hnsw_bytes",
            (dense.name, dense.name),
        ).fetchone()
        q = next(signatures(vectors(dense.provider, ["recovery procedure"])))
        explain = db.execute(
            sql.SQL(
                "EXPLAIN (FORMAT JSON) SELECT row_id,position FROM {} ORDER BY embedding <~> %s::bit({}) LIMIT 800"
            ).format(table, sql.Literal(dense.provider.spec.dimensions)),
            [q],
        ).fetchone()["QUERY PLAN"]
        for row in dev_questions():
            start = perf_counter()
            hits = retriever.search(row["question"], 50, filters)
            docs = [h.document_id for h in hits]
            gold = set(row["expected_doc_ids"])
            recall = (
                {
                    str(k): len(gold.intersection(docs[:k])) / len(gold)
                    for k in (1, 5, 10, 20, 50)
                }
                if gold
                else {}
            )
            cases.append(
                {
                    "id": row["question_id"],
                    "ranked": docs,
                    "recall": recall,
                    "seconds": perf_counter() - start,
                }
            )
    positive = [r for r in cases if r["recall"]]
    report = {
        "embedding": dense.provider.spec.model_dump(),
        "manifest": store.manifest,
        "profile": dense.name,
        **counts,
        **size,
        "explain": explain,
        "recall": {
            k: round(100 * mean(r["recall"][k] for r in positive), 2)
            for k in positive[0]["recall"]
        },
        "cases": cases,
    }
    write_report(OUT / "full-hybrid-dev.json", report)
    print(report["recall"], counts, size, flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--initial-only", action="store_true")
    group.add_argument("--phrases", action="store_true")
    args = parser.parse_args()
    if args.initial_only:
        initial_only()
    else:
        evaluate(phrases=args.phrases)
