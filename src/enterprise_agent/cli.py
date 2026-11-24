import argparse
import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import TypeVar

import psycopg
from dotenv import load_dotenv

from enterprise_agent.agent.runtime import run_agent
from enterprise_agent.embeddings import configured_embedder
from enterprise_agent.generation.chat import GenerationUnavailable
from enterprise_agent.generation.contracts import AnswerRequest, SearchRequest
from enterprise_agent.generation.runtime import configured_scope, run_answer
from enterprise_agent.ingestion.loader import SOURCES, load_documents
from enterprise_agent.ingestion.pipeline import ingest
from enterprise_agent.models import ChunkSettings, SearchFilter
from enterprise_agent.retrieval.reranking import RerankingUnavailable
from enterprise_agent.retrieval.service import (
    DenseRetriever,
    HybridRetriever,
    KeywordRetriever,
    build_retriever,
)
from enterprise_agent.storage.db import build_lexical_index, connect, initialize
from enterprise_agent.storage.embeddings import index_embeddings
from enterprise_agent.storage.search import SearchStore
from enterprise_agent.validation.entailment import VerificationUnavailable


def positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="enterprise-agent")
    commands = p.add_subparsers(dest="command", required=True)
    commands.add_parser("init-db")
    corpus = commands.add_parser(
        "build-corpus",
        help="index a complete benchmark checkout by title and body with BM25",
    )
    corpus.add_argument("--input", type=Path, required=True)
    keys = commands.add_parser(
        "build-corpus-links",
        help="index explicit issue, thread and document identifiers",
    )
    keys.add_argument("--input", type=Path, required=True)
    dense_corpus = commands.add_parser(
        "build-corpus-vectors",
        help="embed every source child and build its Hamming HNSW index",
    )
    dense_corpus.add_argument("--input", type=Path, required=True)
    dense_corpus.add_argument(
        "--chunk-strategy", choices=("fixed", "structure"), default="structure"
    )
    load = commands.add_parser("ingest")
    load.add_argument("--input", required=True, type=Path)
    load.add_argument("--source-type", choices=SOURCES)
    scope = load.add_mutually_exclusive_group()
    scope.add_argument("--limit", type=positive, default=100)
    scope.add_argument("--all-documents", action="store_true")
    load.add_argument("--chunk-size", type=positive, default=1200)
    load.add_argument(
        "--chunk-strategy", choices=("fixed", "structure"), default="fixed"
    )
    load.add_argument("--overlap", type=int, default=160)
    load.add_argument("--batch-size", type=positive, default=32)
    load.add_argument("--lexical-index", action="store_true")
    index = commands.add_parser("build-index")
    index.add_argument(
        "--kind", choices=("keyword", "dense", "both"), default="keyword"
    )
    index.add_argument("--max-chunks", type=positive, default=100)
    index.add_argument("--batch-size", type=positive, default=32)
    search = commands.add_parser("search")
    answer = commands.add_parser(
        "answer", help="generate an answer with verified source citations"
    )
    answer.add_argument(
        "--preserve-facts",
        action="store_true",
        help="verify number-unit pairs and recover independently supported facts from rejected claims",
    )
    answer.add_argument(
        "--reread",
        action="store_true",
        help="look for missing durations, decision conditions and table values in the opened documents",
    )
    answer.add_argument(
        "--document-depth",
        type=positive,
        default=10,
        help="parent documents to read with linked search (max 20)",
    )
    answer.add_argument(
        "--context-chars",
        type=positive,
        default=12000,
        help="source character budget for linked search (max 12000)",
    )
    for command, method, top_k in ((search, "keyword", 10), (answer, "hybrid", 5)):
        command.add_argument("query")
        command.add_argument(
            "--method",
            choices=(
                "keyword",
                "dense",
                "hybrid",
                "agentic",
                "corpus-keyword",
                "corpus-hybrid",
                "linked",
                "linked-mapped",
                "linked-phrase",
            ),
            default=method,
        )
        command.add_argument("--top-k", type=positive, default=top_k)
        command.add_argument("--source-type", choices=SOURCES)
        command.add_argument(
            "--metadata", default="{}", help="JSONB containment filter"
        )
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--questions", required=True, type=Path)
    evaluation.add_argument("--limit", type=positive, default=20)
    evaluation.add_argument("--chunk-depth", type=positive, default=50)
    evaluation.add_argument("--dataset-version", required=True)
    evaluation.add_argument("--output", required=True, type=Path)
    for command in (search, answer, evaluation):
        command.add_argument(
            "--rrf-constant", type=int, default=60 if command is evaluation else None
        )
        command.add_argument("--candidates", type=positive, default=50)
    return p


def run_evaluation(db: psycopg.Connection, args: argparse.Namespace) -> None:
    # Only the evaluation command imports or reads questions and relevance labels.
    from enterprise_agent.evaluation.runner import (
        evaluate,
        load_questions,
        question_file_sha256,
        write_report,
    )
    from enterprise_agent.storage.snapshot import corpus_snapshot

    if args.output.resolve() == args.questions.resolve():
        raise ValueError(
            "evaluation output must be a separate file from the benchmark questions"
        )
    questions = load_questions(args.questions, args.limit)
    provider = configured_embedder()
    with db.transaction():
        db.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        snapshot = corpus_snapshot(db, provider.spec.key)
        gold = set().union(*(q.expected_doc_ids for q in questions))
        present = {
            r["document_id"]
            for r in db.execute(
                "SELECT document_id FROM documents WHERE document_id = ANY(%s::text[])",
                (list(gold),),
            )
        }
        store = SearchStore(db)
        keyword = KeywordRetriever(store)
        dense = DenseRetriever(store, provider)
        hybrid = HybridRetriever(
            keyword, dense, candidates=args.candidates, constant=args.rrf_constant
        )
        results = evaluate(
            {"C0": keyword, "C1": dense, "C2": hybrid},
            questions,
            chunk_depth=args.chunk_depth,
        )
    config = {
        "dataset_version": args.dataset_version,
        "snapshot": snapshot,
        "embedding": provider.spec.model_dump(),
        "questions_file": args.questions.name,
        "questions_sha256": question_file_sha256(args.questions),
        "question_limit": args.limit,
        "question_count": len(questions),
        "chunk_depth": args.chunk_depth,
        "rrf_constant": args.rrf_constant,
        "hybrid_candidate_depth": max(args.candidates, args.chunk_depth),
        "methods": {
            "C0": "english FTS, OR, ts_rank_cd",
            "C1": "exact cosine",
            "C2": "RRF(C0,C1)",
        },
        "questions_with_any_gold_in_corpus": sum(
            bool(q.expected_doc_ids & present) for q in questions
        ),
        "gold_document_ids_in_corpus": len(present),
        "distinct_gold_document_ids": len(gold),
    }
    write_report(
        args.output,
        {
            "created_at": datetime.now(UTC).isoformat(),
            "configuration": config,
            "results": results,
        },
    )
    print(
        json.dumps(
            {name: result["summary"] for name, result in results.items()}, indent=2
        )
    )


def search(db: psycopg.Connection, args: argparse.Namespace) -> None:
    if args.method == "agentic":
        request = read_query(args, SearchRequest)
        result = run_agent(db, request, configured_scope(), want_answer=False)
        print(
            json.dumps(
                {
                    "hits": [hit.model_dump(mode="json") for hit in result.hits],
                    "trace": result.trace.model_dump(mode="json"),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    filters = SearchFilter(
        source_type=args.source_type, metadata=json.loads(args.metadata)
    )
    if args.method in {
        "corpus-keyword",
        "corpus-hybrid",
        "linked",
        "linked-mapped",
        "linked-phrase",
    }:
        from enterprise_agent.generation.corpus import configured_corpus
        from enterprise_agent.retrieval.corpus import (
            CorpusKeyword,
            CorpusRetriever,
            fusion_options,
        )

        filters.scope = configured_scope()
        if not filters.scope.allows_source(filters.source_type):
            print("[]")
            return
        store, dense = configured_corpus(
            db, keyword_only=args.method == "corpus-keyword"
        )
        retriever = (
            CorpusKeyword(store)
            if dense is None
            else CorpusRetriever(
                store,
                dense,
                candidates=args.candidates,
                match_phrases=args.method == "linked-phrase",
                **fusion_options(
                    args.method in {"linked", "linked-mapped", "linked-phrase"},
                    args.rrf_constant,
                ),
            )
        )
        if args.method in {"linked", "linked-mapped", "linked-phrase"}:
            from enterprise_agent.retrieval.linked import rerank_documents

            initial = retriever.search(
                args.query, max(args.candidates, args.top_k), filters
            )
            ranked, _ = rerank_documents(args.query, initial, store, filters)
            hits = ranked[: args.top_k]
        else:
            hits = retriever.search(args.query, args.top_k, filters)
        print(json.dumps([h.model_dump() for h in hits], ensure_ascii=False, indent=2))
        return
    retriever = build_retriever(
        SearchStore(db),
        args.method,
        candidates=args.candidates,
        constant=args.rrf_constant,
    )
    hits = retriever.search(args.query, args.top_k, filters)
    print(json.dumps([hit.model_dump() for hit in hits], ensure_ascii=False, indent=2))


Query = TypeVar("Query", bound=SearchRequest)


def read_query(args: argparse.Namespace, schema: type[Query]) -> Query:
    return schema(
        **(
            {
                "document_depth": args.document_depth,
                "context_chars": args.context_chars,
                "reread": args.reread,
                "preserve_facts": args.preserve_facts,
            }
            if schema is AnswerRequest
            else {}
        ),
        question=args.query,
        method=args.method,
        top_k=args.top_k,
        source_type=args.source_type,
        metadata=json.loads(args.metadata),
        candidates=args.candidates,
        rrf_constant=args.rrf_constant,
    )


def main() -> int:
    load_dotenv(Path.cwd() / ".env")
    args = parser().parse_args()
    if hasattr(args, "rrf_constant") and args.rrf_constant is None:
        from enterprise_agent.retrieval.corpus import fusion_options

        args.rrf_constant = fusion_options(
            args.method in {"linked", "linked-mapped", "linked-phrase"}
        )["constant"]
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        with connect() as db:
            if args.command == "init-db":
                initialize(db)
            elif args.command == "build-corpus":
                from enterprise_agent.storage.corpus import build_corpus

                print(json.dumps(build_corpus(db, args.input), indent=2))
            elif args.command == "build-corpus-links":
                from enterprise_agent.storage.corpus_links import build_links

                print(json.dumps(build_links(db, args.input), indent=2))
            elif args.command == "build-corpus-vectors":
                from enterprise_agent.storage.corpus_vectors import build_vectors

                print(
                    json.dumps(
                        build_vectors(
                            db,
                            args.input,
                            configured_embedder(default_input="title_body"),
                            ChunkSettings(strategy=args.chunk_strategy),
                        ),
                        indent=2,
                    )
                )
            elif args.command == "ingest":
                settings = ChunkSettings(
                    size=args.chunk_size,
                    overlap=args.overlap,
                    strategy=args.chunk_strategy,
                )
                stats = ingest(
                    db,
                    load_documents(args.input, args.source_type),
                    settings,
                    limit=None if args.all_documents else args.limit,
                    batch_size=args.batch_size,
                )
                if args.lexical_index:
                    build_lexical_index(db)
                print(stats.model_dump_json())
                return int(stats.errors > 0)
            elif args.command == "build-index":
                if args.kind in ("keyword", "both"):
                    build_lexical_index(db)
                if args.kind in ("dense", "both"):
                    count = index_embeddings(
                        db,
                        configured_embedder(),
                        max_chunks=args.max_chunks,
                        batch_size=args.batch_size,
                    )
                    print(json.dumps({"embeddings_written": count}))
            elif args.command == "search":
                search(db, args)
            elif args.command == "answer":
                request = read_query(args, AnswerRequest)
                print(run_answer(db, request).model_dump_json(indent=2))
            elif args.command == "evaluate":
                run_evaluation(db, args)
        return 0
    except (
        ValueError,
        OSError,
        psycopg.Error,
        GenerationUnavailable,
        RerankingUnavailable,
        VerificationUnavailable,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
