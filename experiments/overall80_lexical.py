"""Measure whole-corpus development document recall, with labels read only for scoring."""

from collections import Counter
from statistics import mean
from time import perf_counter

from overall80_development import BENCH, OUT, dev_questions, read

from enterprise_agent.evaluation.runner import write_report
from enterprise_agent.models import ChunkSettings, SearchFilter
from enterprise_agent.storage.corpus import corpus_stats
from enterprise_agent.storage.corpus_search import CorpusStore
from enterprise_agent.storage.db import connect

if __name__ == "__main__":
    with connect() as db:
        store = CorpusStore(db, BENCH, ChunkSettings())
        stats = corpus_stats(db)
        manifest = read(BENCH / "generated_data/uuid_index.json")
        expected = Counter(p.split("/", 1)[0] for p in manifest.values())
        assert {r["source_type"]: r["documents"] for r in stats["sources"]} == expected
        for row in db.execute("SELECT document_id,path FROM corpus_docs"):
            assert manifest.pop(row["document_id"]) == row["path"]
        assert not manifest
        stats["manifest_ids_and_paths_verified"] = True
        write_report(OUT / "full-lexical.json", stats)
        cases = []
        for q in dev_questions():
            start = perf_counter()
            hits = store.lexical(q["question"], 500, SearchFilter())
            docs = {
                r["row_id"]: r["document_id"]
                for r in store.rows("row_id", [n for n, _ in hits], SearchFilter())
            }
            ids = [docs[n] for n, _ in hits]
            gold = set(q["expected_doc_ids"])
            recall = (
                {
                    str(k): len(gold.intersection(ids[:k])) / len(gold)
                    for k in (1, 5, 10, 20, 50, 100, 200, 500)
                }
                if gold
                else {}
            )
            cases.append(
                {
                    "id": q["question_id"],
                    "ranked": ids,
                    "recall": recall,
                    "seconds": perf_counter() - start,
                }
            )
        positives = [r for r in cases if r["recall"]]
        result = {
            "recall": {
                k: 100 * mean(r["recall"][k] for r in positives)
                for k in positives[0]["recall"]
            },
            "all_at_20": sum(r["recall"]["20"] == 1 for r in positives),
            "positive": len(positives),
            "questions": cases,
        }
        write_report(OUT / "bm25-dev.json", result)
        print(result["recall"], flush=True)
