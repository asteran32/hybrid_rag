"""Test whether matching query phrases can promote documents from a deep BM25 shortlist."""

from statistics import mean
from time import perf_counter

from overall80_development import OUT, dev_questions

from enterprise_agent.evaluation.runner import write_report
from enterprise_agent.generation.corpus import configured_corpus
from enterprise_agent.models import SearchFilter
from enterprise_agent.retrieval.phrases import phrase_candidates
from enterprise_agent.storage.db import connect


def evaluate():
    filters = SearchFilter()
    controls = (0, 0.5, 1, 2)
    rows = []
    with connect() as db:
        store, _ = configured_corpus(db, keyword_only=True)
        for question in dev_questions():
            qid, query = question["question_id"], question["question"]
            started = perf_counter()
            matches = phrase_candidates(store, query, 500, filters)
            variants = {
                str(w): [
                    m.document_id
                    for m in sorted(matches, key=lambda m, w=w: -(m.bm25 + w * m.bonus))
                ]
                for w in controls
            }
            rows.append(
                {"id": qid, "seconds": perf_counter() - started, "variants": variants}
            )
    truth = {q["question_id"]: set(q["expected_doc_ids"]) for q in dev_questions()}
    positives = [r for r in rows if truth[r["id"]]]
    summary = {
        str(w): {
            str(k): round(
                100
                * mean(
                    len(truth[r["id"]].intersection(r["variants"][str(w)][:k]))
                    / len(truth[r["id"]])
                    for r in positives
                ),
                2,
            )
            for k in (1, 5, 10, 20, 50)
        }
        for w in controls
    }
    write_report(OUT / "phrase-dev.json", {"summary": summary, "cases": rows})
    print(summary, flush=True)


if __name__ == "__main__":
    evaluate()
