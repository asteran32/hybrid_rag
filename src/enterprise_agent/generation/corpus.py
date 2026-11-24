"""Full-corpus hybrid search and source-grounded answering used by CLI, API and evaluation."""

import os
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from time import perf_counter

from enterprise_agent.embeddings import configured_embedder
from enterprise_agent.generation import chat, facets
from enterprise_agent.generation.contracts import AnswerRequest, GroundedAnswer
from enterprise_agent.generation.recovery import VerificationAudit
from enterprise_agent.generation.scope_review import compatibility_judge
from enterprise_agent.generation.service import answer_from_passages
from enterprise_agent.models import ChunkSettings, SearchFilter
from enterprise_agent.retrieval.corpus import (
    CorpusKeyword,
    CorpusRetriever,
    fusion_options,
)
from enterprise_agent.retrieval.linked import (
    add_missing_context,
    rerank_documents,
    resolve_reference,
    select_linked_passages,
)
from enterprise_agent.retrieval.passages import (
    EvidenceChangedDuringRanking,
    RankedContext,
    select_hybrid_passages,
)
from enterprise_agent.storage.corpus_search import CorpusStore
from enterprise_agent.storage.corpus_vectors import CorpusDense
from enterprise_agent.validation.entailment import classify_local


def configured_corpus(db, *, keyword_only=False):
    path = Path(os.environ.get("CORPUS_DATASET", "EnterpriseRAG-Bench"))
    settings = ChunkSettings(
        strategy=os.environ.get("CORPUS_CHUNK_STRATEGY", "structure")
    )
    store = CorpusStore(db, path, settings)
    return store, None if keyword_only else CorpusDense(
        store, configured_embedder(default_input="title_body")
    )


@dataclass
class CorpusAnswer:
    response: GroundedAnswer
    candidate_ids: list[str]
    context: RankedContext
    audit: VerificationAudit
    seconds: dict[str, float]
    additional_queries: int


def answer_corpus(
    request: AnswerRequest,
    filters: SearchFilter,
    store: CorpusStore,
    dense: CorpusDense | None,
    *,
    depth=None,
    char_budget=None,
    follow_links=True,
    detailed=True,
    adjudicate=True,
    rerank=True,
) -> CorpusAnswer:
    depth = request.document_depth if depth is None else depth
    char_budget = request.context_chars if char_budget is None else char_budget
    audit = VerificationAudit()
    ids = []
    context = RankedContext({}, [], 0)
    mapped = request.method == "linked-mapped"
    enhanced = request.method in {"linked", "linked-mapped", "linked-phrase"}
    started = perf_counter()
    timing = {}
    used = 0
    focus = {}
    generator = chat.generate_detailed if enhanced and detailed else chat.generate
    try:
        retriever = (
            CorpusKeyword(store)
            if dense is None
            else CorpusRetriever(
                store,
                dense,
                candidates=request.candidates,
                match_phrases=request.method == "linked-phrase",
                **fusion_options(
                    enhanced,
                    request.rrf_constant
                    if "rrf_constant" in request.model_fields_set
                    else None,
                ),
            )
        )
        hits = retriever.search(
            request.question,
            max(request.top_k, depth, request.candidates if rerank else depth)
            if enhanced
            else request.top_k,
            filters,
        )
        ids = [h.document_id for h in hits]
        timing["initial_retrieval"] = perf_counter() - started
        if enhanced:
            used = 0
            if rerank:
                hits, used = rerank_documents(request.question, hits, store, filters)
            context = select_linked_passages(
                request.question,
                hits,
                store,
                filters,
                char_budget,
                depth=depth,
                link_limit=(1 if mapped else 2) - used,
                follow=partial(resolve_reference, store) if follow_links else None,
                reread=request.reread,
            )
        else:
            context = select_hybrid_passages(
                request.question, hits, store, filters, 6000
            )
        used += context.link_queries
        timing["context_selection"] = (
            perf_counter() - started - timing["initial_retrieval"]
        )
        if mapped and context.passages:
            mapping, audit.map_generation = facets.extract(
                request.question, context.passages
            )
            audit.evidence_map = mapping.model_dump()
            original = store.load_evidence(
                list({p.chunk.chunk_id for p in context.passages.values()}), filters
            )
            if any(
                original.get(p.chunk.chunk_id) != p.chunk
                for p in context.passages.values()
            ):
                raise EvidenceChangedDuringRanking
            if mapping.missing and used < 2:
                context, extra = add_missing_context(
                    request.question, mapping, context, store, filters, char_budget
                )
                used += extra
            fresh = store.load_evidence(
                list({p.chunk.chunk_id for p in context.passages.values()}), filters
            )
            if any(
                fresh.get(p.chunk.chunk_id) != p.chunk
                for p in context.passages.values()
            ):
                raise EvidenceChangedDuringRanking
            for fact in mapping.facts:
                if fact.label in context.passages:
                    focus.setdefault(fact.label, []).append(fact.quote)
            generator = partial(facets.generate, mapping=mapping)
        response = answer_from_passages(
            request.question,
            context.passages,
            filters,
            store,
            generator,
            classify_local,
            repair=chat.repair_claims,
            judge_scope=compatibility_judge if enhanced and adjudicate else None,
            include_titles=enhanced and detailed,
            focused=focus,
            audit=audit,
            preserve_facts=request.preserve_facts,
        )
    except EvidenceChangedDuringRanking:
        response = GroundedAnswer(status="abstained", limitations=["evidence_changed"])
    timing["total"] = perf_counter() - started
    return CorpusAnswer(response, ids, context, audit, timing, used)
