"""Choose citable passages from the first three hybrid documents and remaining hits."""

import re
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import pairwise
from typing import Protocol

from enterprise_agent.models import EvidenceChunk, SearchFilter, SearchHit
from enterprise_agent.retrieval.reranking import ScorePassages, score_passages
from enterprise_agent.validation.citations import Passage

EXPANDED_DOCUMENTS = 3
WINDOW_CHARS = 600
WINDOW_UNITS = 3


class DocumentEvidenceStore(Protocol):
    def load_evidence(
        self, chunk_ids: list[str], filters: SearchFilter
    ) -> dict[str, EvidenceChunk]: ...
    def load_document_evidence(
        self, document_ids: list[str], filters: SearchFilter
    ) -> dict[str, EvidenceChunk]: ...


class EvidenceChangedDuringRanking(RuntimeError):
    pass


@dataclass
class RankedContext:
    passages: dict[str, Passage]
    expanded_document_ids: list[str]
    candidate_windows: int
    link_queries: int = 0
    reread_facets: tuple[str, ...] = ()
    reread_candidates: int = 0


@dataclass
class _Section:
    """A continuous source interval covered by canonical chunks of one document."""

    text: str
    chunks: list[EvidenceChunk]

    @property
    def origin(self) -> int:
        return self.chunks[0].start_offset


def _sections(chunks: list[EvidenceChunk]) -> Iterator[_Section]:
    group: list[EvidenceChunk] = []
    pieces: list[str] = []
    end = 0
    for chunk in sorted(
        chunks, key=lambda c: (c.start_offset, c.end_offset, c.chunk_id)
    ):
        if group and chunk.start_offset > end:
            yield _Section("".join(pieces), group)
            group, pieces = [], []
        if not group:
            end = chunk.start_offset
        if chunk.end_offset > end:
            pieces.append(chunk.content[end - chunk.start_offset :])
            end = chunk.end_offset
        group.append(chunk)
    if group:
        yield _Section("".join(pieces), group)


def _units(text: str, limit: int) -> list[tuple[int, int]]:
    boundaries = [
        0,
        *(m.end() for m in re.finditer(r"(?<=[.!?。！？])[^\S\n]+|\n+", text)),
        len(text),
    ]
    units = []
    for start, end in pairwise(boundaries):
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        while end - start > limit:
            space = text.rfind(" ", start + 1, start + limit + 1)
            cut = space if space > start else start + limit
            units.append((start, cut))
            start = cut
            while start < end and text[start].isspace():
                start += 1
        if start < end:
            units.append((start, end))
    return units


@dataclass
class _Window:
    section: _Section
    start: int
    end: int

    def ranking_text(self) -> str:
        title = self.section.chunks[0].title or ""
        return f"{title[:200]}\n{self.section.text[self.start : self.end]}"

    def citations(self) -> Iterator[tuple[EvidenceChunk, str, int]]:
        """Split a selected cross-boundary window into exact, disjoint source quotes."""
        chunks = self.section.chunks
        cursor, end = self.section.origin + self.start, self.section.origin + self.end
        while cursor < end:
            chunk = max(
                (c for c in chunks if c.start_offset <= cursor < c.end_offset),
                key=lambda c: c.end_offset,
            )
            stop = min(end, chunk.end_offset)
            if stop < end:
                # Split at a word boundary in the overlap when one is available.
                next_start = min(
                    c.start_offset
                    for c in chunks
                    if c.start_offset <= stop < c.end_offset
                )
                overlap = max(cursor + 1, next_start) - self.section.origin
                space = self.section.text.rfind(
                    " ", overlap, stop - self.section.origin + 1
                )
                if space >= overlap:
                    stop = self.section.origin + space
            offset = cursor - chunk.start_offset
            fragment = chunk.content[offset : stop - chunk.start_offset]
            if fragment.strip():
                yield (
                    chunk,
                    fragment.strip(),
                    offset + len(fragment) - len(fragment.lstrip()),
                )
            cursor = stop


def _windows(chunks: list[EvidenceChunk], limit: int) -> Iterator[_Window]:
    for section in _sections(chunks):
        units = _units(section.text, limit)
        for i, (start, end) in enumerate(units):
            for _, neighbor_end in units[i + 1 : i + WINDOW_UNITS]:
                if neighbor_end - start > limit:
                    break
                end = neighbor_end
            yield _Window(section, start, end)


def _pack(windows: list[_Window], char_budget: int) -> dict[str, Passage]:
    remaining = char_budget
    intervals: dict[str, list[tuple[int, int]]] = {}
    prefixes: dict[str, int] = {}
    counts: Counter[str] = Counter()
    passages = {}
    for w in windows:
        if w.end - w.start > remaining:
            continue
        doc_id = w.section.chunks[0].document_id
        start, end = w.section.origin + w.start, w.section.origin + w.end
        occupied = intervals.setdefault(doc_id, [])
        if any(a < end and start < b for a, b in occupied):
            continue
        occupied.append((start, end))
        remaining -= end - start
        for chunk, quote, offset in w.citations():
            prefix = prefixes.setdefault(chunk.chunk_id, len(prefixes) + 1)
            counts[chunk.chunk_id] += 1
            label = f"E{prefix}.{counts[chunk.chunk_id]}"
            passages[label] = Passage(label, chunk, quote, offset)
        if not remaining:
            break
    return passages


def select_hybrid_passages(
    question: str,
    hits: list[SearchHit],
    store: DocumentEvidenceStore,
    filters: SearchFilter,
    char_budget: int,
    *,
    score: ScorePassages = score_passages,
) -> RankedContext:
    if char_budget < 1:
        raise ValueError("context character budget must be positive")
    stored = store.load_evidence([h.chunk_id for h in hits], filters)
    by_doc: dict[str, list[EvidenceChunk]] = {}
    for hit in hits:
        chunk = stored.get(hit.chunk_id)
        if chunk is not None and chunk.document_id == hit.document_id:
            by_doc.setdefault(chunk.document_id, []).append(chunk)
    leaders = list(by_doc)[:EXPANDED_DOCUMENTS]
    if not leaders:
        return RankedContext({}, [], 0)
    expanded = store.load_document_evidence(leaders, filters)
    for doc in leaders:
        if any(expanded.get(c.chunk_id) != c for c in by_doc[doc]):
            raise EvidenceChangedDuringRanking
        by_doc[doc] = [c for c in expanded.values() if c.document_id == doc]

    limit = min(char_budget, WINDOW_CHARS)
    windows = [w for chunks in by_doc.values() for w in _windows(chunks, limit)]
    if len(windows) > 1:
        scores = score(question, [w.ranking_text() for w in windows])
        windows = [
            w
            for _, w in sorted(
                zip(scores, windows, strict=True), key=lambda pair: -pair[0]
            )
        ]

    passages = _pack(windows, char_budget)
    # Ranking may outlive an edit or a change of access. Recheck before disclosure.
    chosen_ids = list(dict.fromkeys(p.chunk.chunk_id for p in passages.values()))
    current = store.load_evidence(chosen_ids, filters)
    if any(current.get(p.chunk.chunk_id) != p.chunk for p in passages.values()):
        raise EvidenceChangedDuringRanking
    return RankedContext(passages, leaders, len(windows))
