"""Isolate document rank fusion on frozen full-corpus development candidates."""

from statistics import mean

from overall80_development import OUT, dev_questions, read

from enterprise_agent.evaluation.runner import write_report
from enterprise_agent.generation.corpus import configured_corpus
from enterprise_agent.ingestion.loader import SOURCES
from enterprise_agent.models import AnswerScope, SearchFilter
from enterprise_agent.retrieval.corpus import CorpusRetriever
from enterprise_agent.storage.db import connect


def evaluate(replay=False):
    settings = [(w, c, 0) for c in (10, 20, 60) for w in (1, 1.5, 2, 3, 4)] + [
        (4, 10, n) for n in (1, 3, 5)
    ]
    traces = []
    if replay:
        traces = read(OUT / "fusion-dev.json")["questions"]
        if {r["id"] for r in traces} != {q["question_id"] for q in dev_questions()}:
            raise ValueError("component replay does not match the development split")
    else:
        with connect() as db:
            store, dense = configured_corpus(db)
            retriever = CorpusRetriever(store, dense)
            filters = SearchFilter(scope=AnswerScope(source_types=SOURCES))
            for q in dev_questions():
                hits = retriever.ranked_union(q["question"], 50, filters)
                traces.append(
                    {
                        "id": q["question_id"],
                        "candidates": {h.document_id: h.component_ranks for h in hits},
                    }
                )
    truth = {q["question_id"]: set(q["expected_doc_ids"]) for q in dev_questions()}
    positive = [r for r in traces if truth[r["id"]]]
    summaries = {}
    for weight, constant, prefix in settings:
        cases = []
        for row in positive:
            ranks = row["candidates"]
            scores = {
                doc: sum(
                    (weight if source == "keyword" else 1) / (constant + rank)
                    for source, rank in components.items()
                )
                for doc, components in ranks.items()
            }
            order = sorted(
                ranks,
                key=lambda d, scores=scores, ranks=ranks: (
                    -scores[d],
                    min(ranks[d].values()),
                    d,
                ),
            )
            if prefix:
                lexical = sorted(
                    (d for d in ranks if "keyword" in ranks[d]),
                    key=lambda d, ranks=ranks: ranks[d]["keyword"],
                )
                order = list(dict.fromkeys(lexical[:prefix] + order))
            gold = truth[row["id"]]
            cases.append(
                {
                    str(k): len(gold.intersection(order[:k])) / len(gold)
                    for k in (1, 5, 10, 20, 50)
                }
            )
        summaries[f"{weight}/{constant}/{prefix}"] = {
            k: round(100 * mean(r[k] for r in cases), 2) for k in cases[0]
        }
    write_report(OUT / "fusion-dev.json", {"settings": summaries, "questions": traces})
    print(summaries, flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    evaluate(parser.parse_args().replay)
