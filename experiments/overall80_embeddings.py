"""Compare dense models on the same development corpus with identical lexical candidates."""

import argparse
import hashlib
import json
from statistics import mean
from time import perf_counter

import numpy as np
from overall80_development import OUT, dev_questions

from enterprise_agent.embeddings import checked_vectors, configured_embedder
from enterprise_agent.evaluation.runner import write_report
from enterprise_agent.ingestion.chunking import chunk_document
from enterprise_agent.models import ChunkSettings, Document
from enterprise_agent.storage.db import connect
from enterprise_agent.storage.documents import save_document
from enterprise_agent.storage.search import SearchStore


def run(strategy: str, headings=False) -> None:
    model = configured_embedder()
    cases = dev_questions()
    queries = [r["question"] for r in cases]
    settings = ChunkSettings(strategy=strategy)
    with connect() as db, db.transaction():
        docs = [
            Document(**r)
            for r in db.execute("SELECT * FROM documents ORDER BY document_id")
        ]
        if len(docs) != 180:
            raise ValueError("use the frozen 180-document development database")
        for table in ("documents", "chunks", "chunk_embeddings"):
            from psycopg import sql

            db.execute(
                sql.SQL("CREATE TEMP TABLE {} (LIKE public.{} INCLUDING ALL)").format(
                    sql.Identifier(table), sql.Identifier(table)
                )
            )
        db.execute("SET LOCAL search_path TO pg_temp,public")
        chunks = []
        for doc in docs:
            children = chunk_document(doc, settings)
            save_document(db, doc, children, settings)
            from enterprise_agent.ingestion.structure import sections

            parents = list(sections(doc.content, doc.source_type)) if headings else []
            for c in children:
                heading = next(
                    (p.heading for p in parents if p.start <= c.start_offset < p.end),
                    "",
                )
                title = (
                    " / ".join(t for t in (doc.title, heading) if t)
                    if heading
                    else doc.title
                )
                chunks.append(
                    (c.chunk_id, doc.document_id, model.spec.passage(title, c.content))
                )
        store = SearchStore(db)
        lex = [[h.chunk_id for h in store.keyword(q, 50, None)] for q in queries]
    texts = [model.spec.query(q) for q in queries] + [v[2] for v in chunks]
    key = hashlib.sha256(
        json.dumps([model.spec.key, settings.model_dump(), texts]).encode()
    ).hexdigest()
    folder = OUT / "embedding-cache" / key
    folder.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    batches = []
    usage = 0
    for start in range(0, len(texts), 48):
        path = folder / f"{start}.npz"
        if not path.exists():
            part = texts[start : start + 48]
            if model.spec.provider == "openai":
                vectors, tokens = model.embed_with_usage(part)
            else:
                vectors, tokens = checked_vectors(model, part), 0
            temp = path.with_suffix(".tmp")
            with temp.open("wb") as f:
                np.savez_compressed(
                    f, vectors=np.asarray(vectors, dtype=np.float32), tokens=tokens or 0
                )
            temp.replace(path)
        with np.load(path) as data:
            batches.append(data["vectors"])
            usage += int(data["tokens"])
    vec = np.concatenate(batches)
    vec /= np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-12)
    similarities = vec[: len(queries)] @ vec[len(queries) :].T
    mapping = {cid: did for cid, did, _ in chunks}
    cases_out = []
    for i, r in enumerate(cases):
        dense = [chunks[n][0] for n in np.argsort(-similarities[i], kind="stable")[:50]]
        scores = {}
        for ranking in (lex[i], dense):
            for pos, cid in enumerate(ranking, 1):
                scores[cid] = scores.get(cid, 0) + 1 / (60 + pos)
        hybrid = sorted(scores, key=lambda k: (-scores[k], k))[:50]
        truth = set(r["expected_doc_ids"])
        if truth:
            metrics = {}
            for name, ranking in (
                ("lexical", lex[i]),
                ("dense", dense),
                ("hybrid", hybrid),
            ):
                unique = list(dict.fromkeys(mapping[c] for c in ranking))
                metrics[name] = {
                    str(k): len(truth.intersection(unique[:k])) / len(truth)
                    for k in (1, 5, 10, 20)
                }
            cases_out.append({"question_id": r["question_id"], **metrics})
    summary = {
        a: {
            k: round(100 * mean(row[a][k] for row in cases_out), 2)
            for k in ("1", "5", "10", "20")
        }
        for a in ("lexical", "dense", "hybrid")
    }
    signs = vec > 0
    recalled = {n: [] for n in (200, 400, 800)}
    for i in range(len(queries)):
        dist = np.count_nonzero(signs[len(queries) :] != signs[i], axis=1)
        ordered = np.argsort(dist, kind="stable")
        correct = set(np.argsort(-similarities[i], kind="stable")[:50])
        for n, values in recalled.items():
            values.append(len(correct.intersection(ordered[:n])) / len(correct))
    report = {
        "heading_input": headings,
        "exact_cosine_top50_in_hamming_pool_pct": {
            n: round(100 * mean(v), 2) for n, v in recalled.items()
        },
        "exact_cosine_top50_in_hamming_top200_pct": round(100 * mean(recalled[200]), 2),
        "strategy": strategy,
        "embedding": model.spec.model_dump(),
        "chunks": len(chunks),
        "questions": cases_out,
        "summary": summary,
        "embedding_input_tokens": usage,
        "seconds": perf_counter() - started,
    }
    path = (
        OUT
        / "embeddings"
        / f"{model.spec.provider}-{model.spec.passage_input}-{strategy}{'-headings' if headings else ''}.json"
    )
    write_report(path, report)
    print(path.name, summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("strategy", choices=("fixed", "structure"))
    parser.add_argument("--headings", action="store_true")
    args = parser.parse_args()
    run(args.strategy, args.headings)
