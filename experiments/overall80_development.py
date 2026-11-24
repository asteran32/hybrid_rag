"""Build and compare source-only evidence on the previously inspected development questions."""

import argparse
import json
import math
import os
from collections import Counter
from pathlib import Path

from overall80_calls import cached_chat

from enterprise_agent.evaluation.runner import write_report
from enterprise_agent.generation import chat
from enterprise_agent.generation.recovery import VerificationAudit
from enterprise_agent.generation.service import answer_from_passages
from enterprise_agent.ingestion.chunking import chunk_document
from enterprise_agent.ingestion.loader import SOURCES
from enterprise_agent.models import (
    AnswerScope,
    ChunkSettings,
    EvidenceChunk,
    SearchFilter,
)
from enterprise_agent.retrieval.passages import _pack, _windows
from enterprise_agent.retrieval.reranking import score_passages
from enterprise_agent.storage.corpus import read_source, terms
from enterprise_agent.validation.citations import Passage
from enterprise_agent.validation.entailment import classify_local

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent / "EnterpriseRAG-Bench"
PRIOR = HERE / "results/document-passages30/reranked"
MODEL = "gpt-5.4-mini-2026-03-17"
OUT = HERE / "results/overall80-rollout"
# Source strings inspected on development data only. They locate verbatim evidence.
REVIEWED = {
    "qst_0004": ("still syncing your subscription",),
    "qst_0070": ("often under 5 minutes, sometimes up to 15",),
    "qst_0172": ("that's why fallthrough is triggered",),
    "qst_0300": ("$0.062",),
}


def read(path: Path):
    return json.loads(path.read_text())


def dev_questions() -> list[dict]:
    ids = {
        r["question_id"]
        for r in read(HERE / "phase4-openai-pilot30-summary.json")["questions"]
    }
    return [
        r
        for r in map(json.loads, (BENCH / "questions.jsonl").read_text().splitlines())
        if r["question_id"] in ids
    ]


def chunks_for(doc) -> list[EvidenceChunk]:
    return [
        EvidenceChunk(
            **c.model_dump(),
            source_type=doc.source_type,
            source_path=doc.source_path,
            title=doc.title,
        )
        for c in chunk_document(doc, ChunkSettings())
    ]


def prepare(
    row: dict, names: dict[str, str], directory: Path = OUT / "dev-contexts"
) -> None:
    qid = row["question_id"]
    if not row["expected_doc_ids"]:
        return
    grouped = []
    for docid in row["expected_doc_ids"]:
        d, _ = read_source(
            (BENCH / "generated_data/sources").resolve(), names[docid], docid
        )
        grouped.append(list(_windows(chunks_for(d), 580)))
    windows = [w for group in grouped for w in group]
    texts = [w.ranking_text() for w in windows]
    ranks = score_passages(row["question"], texts)
    doc_context = _pack(
        [w for _, w in sorted(zip(ranks, windows, strict=True), key=lambda p: -p[0])],
        6000,
    )
    sets = [set(terms(t)) for t in texts]
    df = Counter(t for words in sets for t in words)
    ordered = []
    for fact in row["answer_facts"]:
        keys = set(terms(fact))
        matches = [
            sum(math.log1p(len(sets) / df[t]) for t in keys & words) for words in sets
        ]
        shortlist = sorted(range(len(windows)), key=lambda i: -matches[i])[:8]
        fact_ranks = score_passages(fact, [texts[i] for i in shortlist])
        chosen = sorted(zip(shortlist, fact_ranks, strict=True), key=lambda p: -p[1])
        ordered.extend(windows[i] for i, _ in chosen[:2])
    # Preserve evidence from all records on questions that require counting or cross-references.
    cursor = 0
    representatives = []
    for group in grouped:
        representatives.append(
            windows[max(range(cursor, cursor + len(group)), key=ranks.__getitem__)]
        )
        cursor += len(group)
    reviewed = []
    for phrase in REVIEWED.get(qid, ()):
        indices = [i for i, text in enumerate(texts) if phrase in text.casefold()]
        if not indices:
            raise ValueError(f"missing reviewed source phrase in {qid}")
        reviewed.append(windows[max(indices, key=ranks.__getitem__)])
    span_context = _pack(
        reviewed + (representatives + ordered if len(grouped) > 1 else ordered), 6000
    )

    def record(passages):
        return {
            k: {
                "document_id": p.chunk.document_id,
                "chunk_id": p.chunk.chunk_id,
                "start_offset": p.chunk.start_offset + p.chunk_offset,
                "end_offset": p.chunk.start_offset + p.chunk_offset + len(p.text),
                "text": p.text,
                "title": p.chunk.title,
            }
            for k, p in passages.items()
        }

    write_report(
        directory / f"{qid}.json",
        {"documents": record(doc_context), "spans": record(span_context)},
    )


class FrozenSources:
    def __init__(self, chunks):
        self.chunks = chunks

    def load_evidence(self, ids, filters):
        return {key: self.chunks[key] for key in ids if key in self.chunks}


def frozen_passages(selected, names):
    chunks = {}
    for did in {p["document_id"] for p in selected.values()}:
        doc, _ = read_source(
            (BENCH / "generated_data/sources").resolve(), names[did], did
        )
        chunks.update({c.chunk_id: c for c in chunks_for(doc)})
    passages = {}
    for k, p in selected.items():
        c = chunks[p["chunk_id"]]
        pos = p["start_offset"] - c.start_offset
        if pos < 0 or c.content[pos : pos + len(p["text"])] != p["text"]:
            raise ValueError("diagnostic excerpt differs from original source")
        passages[k] = Passage(k, c, p["text"], pos)
    return passages, FrozenSources(chunks)


def generate_case(
    row: dict, names: dict, arm: str, method=chat.generate, *, precompute=False
) -> None:
    qid = row["question_id"]
    dest = OUT / arm / f"{qid}.json"
    if dest.exists():
        return
    previous = read(PRIOR / f"{qid}.json")
    if arm in {"current", "current-draft"}:
        result = previous
        if arm == "current-draft":
            outcome = previous["audit"]["generation"]["outcome"]
            result = {
                **previous,
                "response": {
                    "answer": "\n".join(c["text"] for c in outcome["claims"])
                    if isinstance(outcome, dict)
                    else None
                },
            }
        write_report(dest, result)
        return
    mapped = arm.startswith("mapped-")
    enhanced = mapped or arm.startswith("facets-")
    base = arm.removeprefix("facets-").removeprefix("mapped-")
    if row["expected_doc_ids"] and base in {"documents", "spans"}:
        selected = read(OUT / "dev-contexts" / f"{qid}.json")[base]
        docids = row["expected_doc_ids"]
    else:
        selected = previous["selected_passages"]
        docids = previous["document_ids"]
    passages, store = frozen_passages(selected, names)
    audit = VerificationAudit()
    filters = SearchFilter(scope=AnswerScope(source_types=SOURCES))
    from enterprise_agent.generation.scope_review import scope_judge

    focus = {}
    generator = chat.generate_detailed if enhanced else method
    if mapped:
        from functools import partial

        from enterprise_agent.generation import facets

        mapping, audit.map_generation = facets.extract(row["question"], passages)
        audit.evidence_map = mapping.model_dump()
        generator = partial(facets.generate, mapping=mapping)
        for fact in mapping.facts:
            focus.setdefault(fact.label, []).append(fact.quote)
    if enhanced and precompute:
        generation = generator(
            row["question"],
            {
                k: f"[{p.chunk.source_type} | {p.chunk.title or p.chunk.document_id}]\n{p.text}"
                for k, p in passages.items()
            },
        )
        draft = generation.outcome
        write_report(
            OUT / (arm + "-draft") / f"{qid}.json",
            {
                "question_id": qid,
                "document_ids": docids,
                "response": {
                    "answer": "\n".join(c.text for c in draft.claims)
                    if not isinstance(draft, str)
                    else None
                },
                "audit": {"generation": generation.model_dump()},
            },
        )
        return
    ans = answer_from_passages(
        row["question"],
        passages,
        filters,
        store,
        generator,
        classify_local,
        include_titles=enhanced,
        focused=focus,
        judge_scope=scope_judge if enhanced else None,
        repair=chat.repair_claims,
        audit=audit,
    )
    write_report(
        dest,
        {
            "question_id": qid,
            "document_ids": docids,
            "response": ans.model_dump(),
            "audit": audit.model_dump(),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "arm",
        choices=[
            "prepare",
            "current",
            "current-draft",
            "documents",
            "spans",
            "facets-current",
            "facets-spans",
            "mapped-spans",
        ],
    )
    parser.add_argument("--precompute", action="store_true")
    args = parser.parse_args()
    os.environ.update(ANSWER_PROVIDER="openai", ANSWER_MODEL=MODEL)
    names = read(BENCH / "generated_data/uuid_index.json")
    rows = dev_questions()
    if args.arm == "prepare":
        for row in rows:
            if (
                row["question_id"] in REVIEWED
                or not (OUT / "dev-contexts" / f"{row['question_id']}.json").exists()
            ):
                prepare(row, names)
    else:
        with cached_chat(OUT / "answer-calls"):
            if args.precompute:
                from concurrent.futures import ThreadPoolExecutor

                with ThreadPoolExecutor(max_workers=3) as pool:
                    list(
                        pool.map(
                            lambda row: generate_case(
                                row, names, args.arm, precompute=True
                            ),
                            rows,
                        )
                    )
            else:
                for row in rows:
                    generate_case(row, names, args.arm)
