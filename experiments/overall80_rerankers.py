"""Compare local BGE and MiniLM on the same document representatives before reading context."""

import hashlib
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from huggingface_hub import snapshot_download
from overall80_development import OUT, dev_questions, read

from enterprise_agent.evaluation.runner import write_report
from enterprise_agent.generation.corpus import configured_corpus
from enterprise_agent.ingestion.loader import SOURCES
from enterprise_agent.models import AnswerScope, SearchFilter
from enterprise_agent.retrieval.corpus import CorpusRetriever, fusion_options
from enterprise_agent.retrieval.linked import rerank_documents
from enterprise_agent.storage.db import connect

MODEL = "onnx-community/bge-reranker-v2-m3-ONNX"
REVISION = "6f5ff65298512715a1e669753bc754d2bc8f367b"


class BGEReranker:
    def __init__(self):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        root = Path(
            snapshot_download(
                MODEL,
                revision=REVISION,
                allow_patterns=["tokenizer.json", "onnx/model_int8.onnx"],
            )
        )
        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=512)
        self.tokenizer.enable_padding(
            pad_id=self.tokenizer.token_to_id("<pad>"), pad_token="<pad>"
        )
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            str(root / "onnx/model_int8.onnx"),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

    def __call__(self, query, passages):
        scores = [0.0] * len(passages)
        indices = sorted(range(len(passages)), key=lambda i: len(passages[i]))
        for start in range(0, len(indices), 4):
            group = indices[start : start + 4]
            encoded = self.tokenizer.encode_batch([(query, passages[i]) for i in group])
            batch = {
                "input_ids": np.array([item.ids for item in encoded], dtype=np.int64),
                "attention_mask": np.array(
                    [item.attention_mask for item in encoded], dtype=np.int64
                ),
            }
            logits = self.session.run(None, batch)[0].reshape(-1)
            if not np.isfinite(logits).all():
                raise ValueError("nonfinite BGE passage score")
            for i, logit in zip(group, logits, strict=True):
                scores[i] = float(logit)
        return scores


def compare(qid, query, hits, store, filters, bge):
    from enterprise_agent.retrieval import reranking

    measured = {}
    inputs = []

    def mini_score(question, passages):
        inputs.extend(passages)
        start = perf_counter()
        logits = reranking.score_passages(question, passages)
        measured["minilm_seconds"] = perf_counter() - start
        return logits

    def bge_score(question, passages):
        if question != query or inputs != passages:
            raise RuntimeError("reranker input passages differ")
        start = perf_counter()
        logits = bge(question, passages)
        measured["seconds"] = perf_counter() - start
        return logits

    mini_rank, _ = rerank_documents(query, hits, store, filters, score=mini_score)
    bge_rank, _ = rerank_documents(query, hits, store, filters, score=bge_score)
    return {
        "id": qid,
        "bge": [h.document_id for h in bge_rank],
        "minilm": [h.document_id for h in mini_rank],
        "pairs": len(inputs),
        "input_sha256": hashlib.sha256(
            json.dumps([query, inputs], ensure_ascii=False).encode()
        ).hexdigest(),
        **measured,
    }


def evaluate():
    filters = SearchFilter(scope=AnswerScope(source_types=SOURCES))
    from enterprise_agent.retrieval import reranking

    bge = None
    rows = []
    with connect() as db:
        store, dense = configured_corpus(db)
        retriever = CorpusRetriever(store, dense, **fusion_options(True))
        for q in dev_questions():
            qid, query = q["question_id"], q["question"]
            dest = OUT / "reranker-paired-dev" / (qid + ".json")
            if dest.exists():
                rows.append(read(dest))
                continue
            hits = retriever.search(query, 50, filters)
            if bge is None:
                bge = BGEReranker()
                reranking._load()
            result = compare(qid, query, hits, store, filters, bge)
            write_report(dest, result)
            rows.append(result)
    truth = {q["question_id"]: set(q["expected_doc_ids"]) for q in dev_questions()}
    positives = [r for r in rows if truth[r["id"]]]
    summary = {
        model: {
            str(k): round(
                100
                * mean(
                    len(truth[r["id"]].intersection(r[model][:k])) / len(truth[r["id"]])
                    for r in positives
                ),
                2,
            )
            for k in (1, 5, 10, 20, 50)
        }
        for model in ("minilm", "bge")
    }
    write_report(
        OUT / "rerankers-paired-dev.json",
        {
            "model": MODEL,
            "threads_per_model": 2,
            "same_query_passage_pairs": sum(r["pairs"] for r in rows),
            "revision": REVISION,
            "mean_bge_seconds": mean(r["seconds"] for r in rows),
            "mean_minilm_seconds": mean(r["minilm_seconds"] for r in rows),
            "summary": summary,
            "cases": rows,
        },
    )
    print(summary, flush=True)


if __name__ == "__main__":
    evaluate()
