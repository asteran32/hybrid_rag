"""Read same-section neighbors and follow at most two explicit record references."""

import re
from collections import Counter, defaultdict
from collections.abc import Callable
from math import log1p

from enterprise_agent.ingestion.structure import sections, source_lines
from enterprise_agent.models import EvidenceChunk, SearchFilter, SearchHit
from enterprise_agent.retrieval.passages import (
    DocumentEvidenceStore,
    EvidenceChangedDuringRanking,
    RankedContext,
    _pack,
    _sections,
    _Window,
    _windows,
)
from enterprise_agent.retrieval.reranking import ScorePassages, score_passages
from enterprise_agent.retrieval.reread import reread_passages
from enterprise_agent.storage.corpus import terms
from enterprise_agent.storage.corpus_links import key, references
from enterprise_agent.storage.corpus_search import CorpusStore


def resolve_reference(
    store: CorpusStore, ref: str, filters: SearchFilter
) -> str | None:
    if ref.startswith("dsid_"):
        rows = store.rows("document_id", [ref], filters)
    elif store.key_index_ready():
        matches = store.db.execute(
            "SELECT row_id FROM corpus_keys WHERE ref=%s", [key(ref)]
        ).fetchall()
        rows = store.rows("row_id", [r["row_id"] for r in matches], filters)
        permitted = [r["document_id"] for r in rows if store.document(r, filters)]
        return permitted[0] if len(permitted) == 1 else None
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


def table_headers(section):
    """Map Markdown data rows to a verbatim column header in the same table."""
    previous = None
    header = None
    for start, end, after in source_lines(section.text):
        line = section.text[start:end]
        if "|" not in line:
            header = previous = None
            continue
        if previous and re.fullmatch(r"[|:\s-]+", line) and "-" in line:
            header = _Window(section, *previous)
        elif header:
            yield section.origin + start, section.origin + after, header
        previous = (start, end)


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
    reread: bool = False,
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
    link_queries = 0
    if follow and leaders:
        refs = []
        for did in leaders[:3]:
            for ref in references(seeds[did].content, seeds[did].metadata):
                ref = ref.rstrip(".,:;")
                if ref != did and ref not in refs:
                    refs.append(ref)
        refs.sort(key=lambda ref: ref not in question)
        for ref in refs[: max(0, min(link_limit, 2))]:
            link_queries += 1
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
    opened = {}
    table_rows = defaultdict(list)
    for did in leaders:
        # Evaluate source-aligned windows around seeds within the same structural parent.
        options = []
        sections_for_doc = list(_sections(by_doc[did]))
        if reread:
            opened[did] = sections_for_doc
        for continuous in sections_for_doc:
            if "|" in continuous.text:
                table_rows[did].extend(table_headers(continuous))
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
    with_headers = []
    for w in ordered + [item[0] for _, item in ranked]:
        start, end = w.section.origin + w.start, w.section.origin + w.end
        did = w.section.chunks[0].document_id
        headers = [h for a, b, h in table_rows[did] if start < b and a < end]
        with_headers.extend(headers[:1])
        with_headers.append(w)
    passages = _pack(with_headers, char_budget)
    added_facets, reread_candidates = (), 0
    if reread:
        passages, added_facets, reread_candidates = reread_passages(
            question, passages, opened, table_rows, char_budget, score
        )
    current = store.load_evidence(
        list({p.chunk.chunk_id for p in passages.values()}), filters
    )
    if any(current.get(p.chunk.chunk_id) != p.chunk for p in passages.values()):
        raise EvidenceChangedDuringRanking
    return RankedContext(
        passages,
        leaders,
        len(candidates),
        link_queries,
        added_facets,
        reread_candidates,
    )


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

    def fused(i):
        return (
            1 / (15 + i + 1)
            + 1.5 / (15 + semantic[i])
            + (0.025 if source and candidates[i].source_type == source else 0)
        )

    ranked = sorted(range(len(candidates)), key=lambda i: -fused(i))
    return [
        candidates[i].model_copy(
            update={
                "rank": r,
                "score": fused(i),
                "component_ranks": {
                    **candidates[i].component_ranks,
                    "candidate": i + 1,
                    "cross_encoder": semantic[i],
                },
            }
        )
        for r, i in enumerate(ranked, 1)
    ], int(bool(source))


def add_missing_context(
    question, mapping, initial, store, filters, budget, *, score=score_passages
):
    """Spend one remaining lookup on missing facets, retaining the original leading evidence."""
    allowed = set(terms(question))
    for fact in mapping.facts:
        allowed.update(terms(fact.quote))
    pieces = []
    for facet in mapping.missing:
        pieces.extend(t for t in terms(facet) if t in allowed)
    if not pieces:
        return initial, 0
    import re

    from enterprise_agent.retrieval.corpus import CorpusKeyword
    from enterprise_agent.validation.citations import Passage

    entities = re.findall(r"\b(?:[A-Z][\w-]*\s+){0,2}[A-Z][\w-]*\b", question)
    query = " ".join(dict.fromkeys(pieces + entities))
    hits = CorpusKeyword(store).search(query, 8, filters)
    extra = select_linked_passages(
        question, hits, store, filters, min(3000, budget // 4), depth=3, score=score
    )

    def interval(p):
        left = p.chunk.start_offset + p.chunk_offset
        return p.chunk.document_id, left, left + len(p.text)

    previous = [interval(p) for p in initial.passages.values()]
    additions = []
    for p in extra.passages.values():
        doc, left, right = interval(p)
        if not any(doc == d and left < b and a < right for d, a, b in previous):
            additions.append(p)
    if not additions:
        return initial, 1
    protected = {
        f.label
        for f in mapping.facts
        if initial.reread_facets
        and f.label in initial.passages
        and f.quote in initial.passages[f.label].text
    }
    available = budget - sum(len(initial.passages[k].text) for k in protected)
    fitting = []
    for p in additions:
        if len(p.text) <= available:
            fitting.append(p)
            available -= len(p.text)
    additions = fitting
    if not additions:
        return initial, 1
    reserve = sum(len(p.text) for p in additions)
    selected = {}
    used = sum(len(initial.passages[k].text) for k in protected)
    for label, p in initial.passages.items():
        if label in protected:
            selected[label] = p
        elif used + len(p.text) <= budget - reserve:
            selected[label] = p
            used += len(p.text)
    number = max(
        (int(label.split(".")[0][1:]) for label in initial.passages), default=0
    )
    for i, p in enumerate(additions, 1):
        label = f"E{number + i}.1"
        selected[label] = Passage(label, p.chunk, p.text, p.chunk_offset)
    expanded = list(
        dict.fromkeys(initial.expanded_document_ids + extra.expanded_document_ids)
    )
    return RankedContext(
        selected,
        expanded,
        initial.candidate_windows + extra.candidate_windows,
        initial.link_queries,
        initial.reread_facets,
        initial.reread_candidates,
    ), 1
