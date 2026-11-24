"""Full-corpus hybrid search and source-grounded answering used by CLI, API and evaluation."""

import os
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from enterprise_agent.embeddings import configured_embedder
from enterprise_agent.generation import chat
from enterprise_agent.generation.contracts import AnswerRequest, GroundedAnswer
from enterprise_agent.generation.recovery import VerificationAudit
from enterprise_agent.generation.scope_review import scope_judge
from enterprise_agent.generation.service import answer_from_passages
from enterprise_agent.models import ChunkSettings, SearchFilter
from enterprise_agent.retrieval.corpus import CorpusKeyword, CorpusRetriever
from enterprise_agent.retrieval.linked import (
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


def answer_corpus(
    request: AnswerRequest,
    filters: SearchFilter,
    store: CorpusStore,
    dense: CorpusDense | None,
    *,
    depth=10,
    char_budget=12000,
    follow_links=True,
    detailed=True,
    adjudicate=True,
    rerank=True,
) -> CorpusAnswer:
    audit = VerificationAudit()
    ids = []
    context = RankedContext({}, [], 0)
    enhanced = request.method == "linked"
    try:
        retriever = (
            CorpusKeyword(store)
            if dense is None
            else CorpusRetriever(
                store,
                dense,
                candidates=request.candidates,
                constant=request.rrf_constant,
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
                link_limit=2 - used,
                follow=partial(resolve_reference, store) if follow_links else None,
            )
        else:
            context = select_hybrid_passages(
                request.question, hits, store, filters, 6000
            )
        response = answer_from_passages(
            request.question,
            context.passages,
            filters,
            store,
            chat.generate_detailed if enhanced and detailed else chat.generate,
            classify_local,
            repair=chat.repair_claims,
            judge_scope=scope_judge if enhanced and adjudicate else None,
            include_titles=enhanced and detailed,
            audit=audit,
        )
    except EvidenceChangedDuringRanking:
        response = GroundedAnswer(status="abstained", limitations=["evidence_changed"])
    return CorpusAnswer(response, ids, context, audit)
