"""Fuse whole-snapshot document BM25 with exact rescoring of ANN child candidates."""

from collections import Counter
from collections.abc import Iterable

import numpy as np

from enterprise_agent.models import SearchFilter, SearchHit
from enterprise_agent.retrieval.phrases import phrase_ranking
from enterprise_agent.storage.corpus import terms
from enterprise_agent.storage.corpus_search import CorpusStore
from enterprise_agent.storage.corpus_vectors import CorpusDense, vectors


def fusion_options(enhanced: bool, constant: int | None = None) -> dict:
    return {
        "constant": (10 if enhanced else 60) if constant is None else constant,
        "keyword_weight": 4 if enhanced else 1,
        "keyword_prefix": 5 if enhanced else 0,
    }


def dense_pool(depth: int) -> int:
    return min(depth * 16, 1000)


def overlap(tokens: set[str], content: str) -> float:
    found = Counter(terms(content))
    # The same term counts must tie exactly, independent of the set iteration order.
    return (
        sum(100 + 12 * min(found[t] - 1, 3) for t in tokens.intersection(found)) / 100
    )


class CorpusKeyword:
    def __init__(self, store: CorpusStore):
        self.store = store

    def search(
        self, query: str, k: int = 10, filters: SearchFilter | None = None
    ) -> list[SearchHit]:
        filters = filters or SearchFilter()
        words = set(terms(query))
        ranked = self.store.lexical(query, k, filters)
        rows = {
            r["row_id"]: r
            for r in self.store.rows("row_id", [n for n, _ in ranked], filters)
        }
        hits = []
        for n, score in ranked:
            doc = self.store.document(rows[n], filters)
            if doc:
                best = max(
                    self.store.children(doc),
                    key=lambda c: overlap(words, c.content),
                    default=None,
                )
                if best:
                    rank = len(hits) + 1
                    hits.append(
                        SearchHit(
                            **best.model_dump(),
                            metadata=doc.metadata,
                            rank=rank,
                            score=score,
                            component_ranks={"keyword": rank},
                        )
                    )
        return hits


def document_score(
    ranks: dict[str, int], constant: int, keyword_weight: float, keyword_prefix: int
) -> float:
    lead = ranks.get("keyword")
    if lead is not None and lead <= keyword_prefix:
        # The largest unprotected score includes both components at rank one.
        return (keyword_weight + 1 + keyword_prefix + 1 - lead) / (constant + 1)
    return sum(
        (keyword_weight if name == "keyword" else 1) / (constant + rank)
        for name, rank in ranks.items()
    )


class CorpusRetriever:
    def __init__(
        self,
        store: CorpusStore,
        dense: CorpusDense,
        *,
        candidates=50,
        constant=60,
        keyword_weight=1,
        keyword_prefix=0,
        match_phrases=False,
    ):
        self.store, self.dense = store, dense
        if keyword_weight <= 0:
            raise ValueError("keyword fusion weight must be positive")
        if min(constant, keyword_prefix) < 0 or candidates < 1:
            raise ValueError("invalid fusion depth, constant or prefix")
        self.match_phrases = match_phrases
        self.keyword_prefix = keyword_prefix
        self.keyword_weight = keyword_weight
        self.candidates, self.constant = candidates, constant

    def search(
        self, query: str, k: int = 10, filters: SearchFilter | None = None
    ) -> list[SearchHit]:
        return self.ranked_union(query, k, filters)[:k]

    def ranked_union(
        self, query: str, k: int, filters: SearchFilter | None = None
    ) -> list[SearchHit]:
        filters = filters or SearchFilter()
        if k < 1 or not query.strip():
            raise ValueError("search needs a nonempty query and positive top-k")
        if self.store.restriction(filters)[0] == "FALSE":
            return []
        depth = max(k, self.candidates)
        words = set(terms(query))
        lex = (
            phrase_ranking(self.store, query, depth, filters)
            if self.match_phrases
            else self.store.lexical(query, depth, filters)
        )
        provider = self.dense.provider
        question = vectors(provider, [provider.spec.query(query)])
        ann = self.dense.candidates(question, dense_pool(depth), filters)
        ids = list(dict.fromkeys([n for n, _ in lex] + [r["row_id"] for r in ann]))
        docs = {}
        children = {}
        for row in self.store.rows("row_id", ids, filters):
            doc = self.store.document(row, filters)
            if doc:
                n = row["row_id"]
                docs[n] = doc
                children[n] = list(self.store.children(doc))
        pairs = [(r["row_id"], r["position"]) for r in ann if r["row_id"] in docs]
        if pairs:
            inputs = [
                provider.spec.passage(docs[n].title, children[n][j].content)
                for n, j in pairs
            ]
            matrix = np.concatenate(
                [
                    vectors(provider, inputs[i : i + 96])
                    for i in range(0, len(inputs), 96)
                ]
            )
            sim = (matrix @ question[0]) / (
                np.maximum(np.linalg.norm(matrix, axis=1), 1e-12)
                * np.linalg.norm(question[0])
            )
            pairs = [pairs[i] for i in np.argsort(-sim, kind="stable")]
        ranked = {}
        representatives = {}

        def add(component: str, stream: Iterable[tuple[int, int]]):
            seen = set()
            for n, j in stream:
                if n in seen:
                    continue
                seen.add(n)
                ranked.setdefault(n, {})[component] = len(seen)
                if component == "dense" or n not in representatives:
                    representatives[n] = children[n][j]
                if len(seen) == depth:
                    break

        add(
            "keyword",
            (
                (
                    n,
                    max(
                        range(len(children[n])),
                        key=lambda j: overlap(words, children[n][j].content),
                    ),
                )
                for n, _ in lex
                if children.get(n)
            ),
        )
        add("dense", pairs)
        scores = {
            n: document_score(
                ranks, self.constant, self.keyword_weight, self.keyword_prefix
            )
            for n, ranks in ranked.items()
        }
        ordered = sorted(
            ranked,
            key=lambda n: (-scores[n], min(ranked[n].values()), docs[n].document_id),
        )
        return [
            SearchHit(
                **representatives[n].model_dump(),
                metadata=docs[n].metadata,
                score=scores[n],
                rank=i,
                component_ranks=ranked[n],
            )
            for i, n in enumerate(ordered, 1)
        ]
