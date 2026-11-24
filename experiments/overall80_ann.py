"""Compare the document rankings from graph and exhaustive binary-vector candidates."""

from copy import copy
from functools import partial
from statistics import mean, median
from time import perf_counter

import numpy as np
from overall80_development import OUT, dev_questions, read

from enterprise_agent.evaluation.runner import write_report
from enterprise_agent.generation.corpus import configured_corpus
from enterprise_agent.ingestion.loader import SOURCES
from enterprise_agent.models import AnswerScope, SearchFilter
from enterprise_agent.retrieval.corpus import CorpusRetriever, fusion_options
from enterprise_agent.storage.db import connect


def evaluate():
    filters = SearchFilter(scope=AnswerScope(source_types=SOURCES))
    rows = []
    with connect() as db:
        store, dense = configured_corpus(db)
        exact = copy(dense)
        exact.candidates = partial(dense.candidates, exact=True)
        search = {
            k: CorpusRetriever(store, generator, **fusion_options(True))
            for k, generator in [("hnsw", dense), ("exact", exact)]
        }
        for i, question in enumerate(dev_questions()):
            path = OUT / "ann-quality-dev" / (question["question_id"] + ".json")
            if path.exists():
                rows.append(read(path))
                continue
            result = {"id": question["question_id"]}
            for name in ("hnsw", "exact") if i % 2 == 0 else ("exact", "hnsw"):
                start = perf_counter()
                hits = search[name].search(question["question"], 50, filters)
                result[name] = {
                    "seconds": perf_counter() - start,
                    "ids": [h.document_id for h in hits],
                }
            write_report(path, result)
            rows.append(result)
    truth = {q["question_id"]: set(q["expected_doc_ids"]) for q in dev_questions()}
    positive = [r for r in rows if truth[r["id"]]]
    summary = {}
    for name in search:
        times = [r[name]["seconds"] for r in rows]
        summary[name] = {
            "recall": {
                str(k): round(
                    100
                    * mean(
                        len(truth[r["id"]].intersection(r[name]["ids"][:k]))
                        / len(truth[r["id"]])
                        for r in positive
                    ),
                    2,
                )
                for k in (1, 5, 10, 20, 50)
            },
            "median_seconds": round(median(times), 3),
            "p95_seconds": round(float(np.percentile(times, 95)), 3),
        }
    summary["cross_method"] = {
        str(k): {
            "mean_candidate_id_overlap_pct": round(
                100
                * mean(
                    len(set(r["exact"]["ids"][:k]) & set(r["hnsw"]["ids"][:k])) / k
                    for r in rows
                ),
                2,
            ),
            "questions_with_different_gold_hits": sum(
                (truth[r["id"]] & set(r["exact"]["ids"][:k]))
                != (truth[r["id"]] & set(r["hnsw"]["ids"][:k]))
                for r in positive
            ),
        }
        for k in (1, 5, 10, 20, 50)
    }
    write_report(OUT / "ann-quality-dev.json", {"summary": summary, "cases": rows})
    print(summary, flush=True)


if __name__ == "__main__":
    evaluate()
