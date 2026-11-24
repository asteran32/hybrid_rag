import os

from psycopg import Connection
from pydantic import ValidationError

from enterprise_agent.agent.runtime import run_agent
from enterprise_agent.generation.chat import generate, repair_claims
from enterprise_agent.generation.contracts import (
    AgenticAnswer,
    AnswerRequest,
    GroundedAnswer,
)
from enterprise_agent.generation.service import answer_question
from enterprise_agent.models import AnswerScope, SearchFilter
from enterprise_agent.retrieval.service import build_retriever
from enterprise_agent.storage.search import SearchStore
from enterprise_agent.validation.entailment import classify_local


def configured_scope() -> AnswerScope:
    raw_scope = os.getenv("ANSWER_ACCESS_SCOPE") or '{"source_types":[]}'
    try:
        return AnswerScope.model_validate_json(raw_scope)
    except ValidationError:
        raise ValueError(
            "ANSWER_ACCESS_SCOPE must specify a valid source and optional document allowlist"
        ) from None


def run_answer(db: Connection, request: AnswerRequest) -> GroundedAnswer:
    scope = configured_scope()
    if request.method == "agentic":
        result = run_agent(db, request, scope, want_answer=True)
        assert result.answer is not None
        return AgenticAnswer(
            **result.answer.model_dump(exclude={"answer"}), trace=result.trace
        )
    if not scope.allows_source(request.source_type):
        return GroundedAnswer(status="abstained", limitations=["insufficient_evidence"])
    if request.method in {
        "corpus-keyword",
        "corpus-hybrid",
        "linked",
        "linked-mapped",
        "linked-phrase",
    }:
        from enterprise_agent.generation.corpus import answer_corpus, configured_corpus

        filters = SearchFilter(
            scope=scope, source_type=request.source_type, metadata=request.metadata
        )
        return answer_corpus(
            request,
            filters,
            *configured_corpus(db, keyword_only=request.method == "corpus-keyword"),
        ).response
    store = SearchStore(db)
    retriever = build_retriever(
        store,
        request.method,
        candidates=request.candidates,
        constant=request.rrf_constant,
    )
    return answer_question(
        request,
        scope=scope,
        retriever=retriever,
        store=store,
        generate=generate,
        classify=classify_local,
        repair=repair_claims,
    )
