"""Read same-section neighbors and follow at most two explicit record references."""

import re
from collections import Counter, defaultdict
from collections.abc import Callable
from math import log1p

from enterprise_agent.ingestion.structure import sections
from enterprise_agent.models import EvidenceChunk, SearchFilter, SearchHit
from enterprise_agent.retrieval.passages import (
    DocumentEvidenceStore,
    EvidenceChangedDuringRanking,
    RankedContext,
    _pack,
    _sections,
    _windows,
)
from enterprise_agent.retrieval.reranking import ScorePassages, score_passages
from enterprise_agent.storage.corpus import terms
from enterprise_agent.storage.corpus_search import CorpusStore

REFERENCE = re.compile(
    r"\bdsid_[A-Za-z0-9_-]+|https?://[^\s<>()\]\\]+|\b[A-Z][A-Z0-9]{1,9}-\d+\b"
)


def resolve_reference(
    store: CorpusStore, ref: str, filters: SearchFilter
) -> str | None:
    if ref.startswith("dsid_"):
        rows = store.rows("document_id", [ref], filters)
    else:
        rows = store.rows(
            "row_id", [n for n, _ in store.lexical(ref, 8, filters)], filters
        )
    matches = []
    for row in rows:
        doc = store.document(row, filters)
        if not doc:
            continue
        identities = {
            str(doc.metadata.get(key, "")).strip().rstrip("/").casefold()
            for key in (
                "url",
                "html_url",
                "web_url",
                "permalink",
                "issue_key",
                "key",
                "identifier",
            )
        }
        if (
            doc.document_id == ref
            or ref.rstrip("/").casefold() in identities
            or (
                not ref.startswith("http")
                and re.search(
                    r"(?<![\w-])" + re.escape(ref) + r"(?![\w-])",
                    doc.title or "",
                    re.IGNORECASE,
                )
            )
        ):
            matches.append(doc.document_id)
    return matches[0] if len(matches) == 1 else None


def select_linked_passages(
    question: str,
    hits: list[SearchHit],
    store: DocumentEvidenceStore,
    filters: SearchFilter,
    char_budget: int,
    *,
    depth=10,
    follow: Callable | None = None,
    link_limit: int = 2,
    score: ScorePassages = score_passages,
) -> RankedContext:
    if min(depth, char_budget) < 1:
        raise ValueError("positive context and document depth required")
    seeds = {h.document_id: h for h in reversed(hits)}
    leaders = list(dict.fromkeys(h.document_id for h in hits))[:depth]
    docs = store.load_document_evidence(leaders, filters)
    if any(
        docs.get(seeds[d].chunk_id) != EvidenceChunk(**seeds[d].model_dump())
        for d in leaders
    ):
        raise EvidenceChangedDuringRanking
    query_terms = set(terms(question))
    if follow and leaders:
        refs = []
        for did in leaders[:3]:
            for ref in REFERENCE.findall(seeds[did].content):
                ref = ref.rstrip(".,:;")
                if ref != did and ref not in refs:
                    refs.append(ref)
        refs.sort(key=lambda ref: ref not in question)
        for ref in refs[: max(0, min(link_limit, 2))]:
            did = follow(ref, filters)
            if did and did not in leaders:
                linked = store.load_document_evidence([did], filters)
                if linked:
                    leaders.append(did)
                    docs.update(linked)
    by_doc = defaultdict(list)
    for c in docs.values():
        by_doc[c.document_id].append(c)
    per_doc = {}
    for did in leaders:
        # Evaluate source-aligned windows around seeds within the same structural parent.
        options = []
        for continuous in _sections(by_doc[did]):
            parents = sections(continuous.text, continuous.chunks[0].source_type)
            for parent in parents:
                children = [
                    c
                    for c in continuous.chunks
                    if parent.start + continuous.origin
                    <= c.start_offset
                    < parent.end + continuous.origin
                ]
                if not children:
                    continue
                key = lambda c: len(query_terms.intersection(terms(c.content)))
                anchor = max(range(len(children)), key=lambda i: key(children[i]))
                centers = {anchor}
                if did in seeds:
                    centers.update(
                        i
                        for i, c in enumerate(children)
                        if c.chunk_id == seeds[did].chunk_id
                    )
                neighbors = sorted(
                    {
                        i
                        for center in centers
                        for i in (center - 1, center, center + 1)
                        if 0 <= i < len(children)
                    }
                )
                for w in _windows(
                    [children[i] for i in neighbors], min(char_budget, 700)
                ):
                    feature = set(terms(w.section.text[w.start : w.end]))
                    options.append((w, parent.heading, feature))
        per_doc[did] = options
    all_features = [s for windows in per_doc.values() for _, _, s in windows]
    freq = Counter(t for s in all_features for t in query_terms.intersection(s))
    weights = {t: log1p(len(all_features) / (n + 0.5)) for t, n in freq.items()}
    candidates = []
    for options in per_doc.values():

        def local_score(item):
            _, heading, features = item
            return sum(
                weights[t] for t in query_terms.intersection(features)
            ) + 0.25 * len(query_terms.intersection(terms(heading)))

        selected = []
        for item in sorted(options, key=local_score, reverse=True):
            w = item[0]
            start, end = w.section.origin + w.start, w.section.origin + w.end
            if any(
                max(0, min(b, end) - max(a, start)) > 0.65 * (end - start)
                for a, b in selected
            ):
                continue
            selected.append((start, end))
            candidates.append(item)
            if len(selected) == 5:
                break
    if not candidates:
        return RankedContext({}, leaders, 0)
    relevance = score(
        question,
        [
            w.ranking_text() + "\n" + heading if heading else w.ranking_text()
            for w, heading, _ in candidates
        ],
    )
    ranked = sorted(zip(relevance, candidates, strict=True), key=lambda r: -r[0])
    # Keep a relevant representative for different requested facets, followed by the rest.
    ordered = []
    covered = set()
    for value, (w, _, features) in ranked:
        if value < ranked[0][0] - 4:
            break
        found = query_terms.intersection(features)
        if found - covered:
            ordered.append(w)
            covered.update(found)
    passages = _pack(ordered + [item[0] for _, item in ranked], char_budget)
    current = store.load_evidence(
        list({p.chunk.chunk_id for p in passages.values()}), filters
    )
    if any(current.get(p.chunk.chunk_id) != p.chunk for p in passages.values()):
        raise EvidenceChangedDuringRanking
    return RankedContext(passages, leaders, len(candidates))


def hinted_source(question: str, filters: SearchFilter) -> str | None:
    if filters.source_type:
        return None
    patterns = (
        (
            "fireflies",
            r"\b(?:fireflies|meeting|sales[ -]call|intro call|discovery call|transcript|customer call|deep dive)\b",
        ),
        ("gmail", r"\b(?:gmail|email|e-mail)\b"),
        ("slack", r"\bslack\b"),
        ("jira", r"\bjira\b"),
        ("confluence", r"\bconfluence\b"),
        ("github", r"\b(?:github|pull request)\b"),
        ("linear", r"\blinear (?:issue|ticket)\b"),
        ("google_drive", r"\bgoogle (?:docs?|drive)\b"),
        ("hubspot", r"\bhubspot\b"),
    )
    for source, pattern in patterns:
        if re.search(pattern, question, re.IGNORECASE) and (
            not filters.scope or filters.scope.allows_source(source)
        ):
            return source
    return None


def rerank_documents(
    question: str,
    hits: list[SearchHit],
    store: CorpusStore,
    filters: SearchFilter,
    *,
    score: ScorePassages = score_passages,
):
    from enterprise_agent.retrieval.corpus import CorpusKeyword

    source = hinted_source(question, filters)
    combined = {h.document_id: h for h in hits}
    if source:
        subset = filters.model_copy(update={"source_type": source})
        for hit in CorpusKeyword(store).search(question, 12, subset):
            combined.setdefault(hit.document_id, hit)
    candidates = list(combined.values())
    if not candidates:
        return [], 0
    words = set(terms(question))
    samples = []
    for hit in candidates:
        # Score the best local sentence span instead of truncating away a late match.
        windows = list(_windows([hit], 490))
        best = max(
            windows,
            key=lambda w: len(
                words.intersection(terms(w.section.text[w.start : w.end]))
            ),
        )
        samples.append(best.ranking_text())
    relevance = score(question, samples)
    order = sorted(range(len(candidates)), key=lambda i: -relevance[i])
    semantic = {i: rank for rank, i in enumerate(order, 1)}
    ranked = sorted(
        range(len(candidates)),
        key=lambda i: (
            -(
                1 / (15 + i + 1)
                + 1.5 / (15 + semantic[i])
                + (0.025 if source and candidates[i].source_type == source else 0)
            )
        ),
    )
    return [candidates[i] for i in ranked], int(bool(source))
