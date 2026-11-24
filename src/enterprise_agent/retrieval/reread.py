"""Look for requested durations, decision conditions and table values in opened records."""

import re
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass

from enterprise_agent.ingestion.structure import source_lines
from enterprise_agent.retrieval.passages import _pack, _Section, _Window
from enterprise_agent.retrieval.reranking import ScorePassages
from enterprise_agent.storage.corpus import terms
from enterprise_agent.validation.citations import Passage

REQUESTS = {
    "duration": re.compile(
        r"\b(?:how (?:long|soon|quickly|often)|how (?:many|much) (?:seconds?|minutes?|hours?|days?|time)"
        r"|(?:restore|recovery|response|wait|turnaround|retention) (?:time|period)"
        r"|time (?:window|limit)|(?:what|which|give|specify|report)\s+(?:[\w-]+\s+){0,6}"
        r"(?:duration|latency|frequency))\b",
        re.IGNORECASE,
    ),
    "condition": re.compile(
        r"\b(?:conditions?|criteria|prerequisites?|under what circumstances|"
        r"what (?:would |must )?(?:allow|trigger|qualify)|when (?:can|could|may|should))\b",
        re.IGNORECASE,
    ),
    "table": re.compile(
        r"\b(?:table|matrix|spreadsheet|columns?|rows?|tiers?|limits?|quotas?|thresholds?|rates?|values?)\b",
        re.IGNORECASE,
    ),
}
MARKERS = {
    "duration": re.compile(
        r"\b(?:milliseconds?|seconds?|secs?|minutes?|mins?|hours?|hrs?|days?|weeks?|months?|years?)\b"
        r"|\b\d+(?:\.\d+)?\s*(?:ms|s|m|h|d)\b",
        re.IGNORECASE,
    ),
    "condition": re.compile(
        r"\b(?:if|unless|once|only (?:when|after)|provided that|as long as|must|requires?|subject to)\b",
        re.IGNORECASE,
    ),
}
ACTION = re.compile(
    r"\b(?:decid\w*|decision|approv\w*|deploy\w*|expand\w*|promot\w*|rollout|roll out|proceed)\b",
    re.IGNORECASE,
)
WINDOW_CHARS = 640
PER_DOCUMENT = 24
MEASURE = re.compile(r"\b(?:retention|latency|duration|frequency)\b", re.IGNORECASE)
MODIFIERS = frozenset(
    [
        "minimum",
        "maximum",
        "typical",
        "usual",
        "normal",
        "average",
        "expected",
        "estimated",
        "required",
        "stated",
        "target",
        "recommended",
    ]
)


def _duration_subject(question: str) -> set[str]:
    """Keep an explicit measurement subject such as 'audit log' in 'audit log retention'."""
    measures = list(MEASURE.finditer(question))
    if len(measures) != 1:
        return set()
    before = re.search(r"(?:\b[\w-]+\s+){1,2}$", question[: measures[0].start()])
    result = set()
    for word in reversed(before.group().lower().split() if before else []):
        if word in MODIFIERS or not list(terms(word)):
            break
        result.update(t.removesuffix("s") for t in terms(word))
    return result


@dataclass(frozen=True)
class Choice:
    row: _Window
    header: _Window | None = None

    def windows(self) -> tuple[_Window, ...]:
        return (self.header, self.row) if self.header else (self.row,)

    def ranking_text(self) -> str:
        if self.header:
            return (
                self.header.ranking_text()
                + "\n"
                + self.row.section.text[self.row.start : self.row.end]
            )
        return self.row.ranking_text()


def _lines(section: _Section, facet: str, limit: int) -> Iterator[Choice]:
    lines = list(source_lines(section.text))
    for i, (left, right, _) in enumerate(lines):
        line = section.text[left:right]
        matches = MARKERS[facet].finditer(line)
        for match in matches:
            if len(line) > limit:
                start = left + max(
                    0, min(match.start() - limit // 2, len(line) - limit)
                )
                yield Choice(_Window(section, start, start + limit))
                continue
            start, end = left, right
            if facet == "condition":
                for j in (i - 1, i + 1):
                    if 0 <= j < len(lines):
                        a, b, _ = lines[j]
                        if max(right, b) - min(left, a) <= limit and ACTION.search(
                            section.text[a:b]
                        ):
                            start, end = min(left, a), max(right, b)
                            break
            yield Choice(_Window(section, start, end))
            break


def _table_choices(
    rows: list[tuple[int, int, _Window]], limit: int
) -> Iterator[Choice]:
    for left, right, header in rows:
        section = header.section
        start, end = left - section.origin, right - section.origin
        line = section.text[start:end].rstrip().removesuffix(r"\n").rstrip()
        if line and len(line) + header.end - header.start <= limit:
            yield Choice(_Window(section, start, start + len(line)), header)


def _uncovered(window: _Window, occupied: list[tuple[int, int]]) -> Iterator[_Window]:
    """Yield only source text missing from previously selected passages in this document."""
    origin = window.section.origin
    start, end = window.start + origin, window.end + origin
    for left, right in sorted(occupied):
        if right <= start:
            continue
        if left >= end:
            break
        if left > start:
            yield _Window(window.section, start - origin, left - origin)
        start = max(start, right)
        if start >= end:
            return
    if start < end:
        yield _Window(window.section, start - origin, end - origin)


def reread_passages(
    question: str,
    passages: dict[str, Passage],
    documents: dict[str, list[_Section]],
    tables: dict[str, list[tuple[int, int, _Window]]],
    budget: int,
    score: ScorePassages,
) -> tuple[dict[str, Passage], tuple[str, ...], int]:
    """Keep the best relevant, newly observed evidence for each requested aspect."""
    reserve = min(2000, budget // 4)
    limit = min(WINDOW_CHARS, reserve)
    facets = [name for name, pattern in REQUESTS.items() if pattern.search(question)]
    if not facets or not limit:
        return passages, (), 0

    query = set(terms(question))
    subject = _duration_subject(question) if "duration" in facets else set()
    choices = []
    for facet in facets:
        for doc_id, sections in documents.items():
            options = (
                _table_choices(tables.get(doc_id, []), limit)
                if facet == "table"
                else (
                    item
                    for section in sections
                    for item in _lines(section, facet, limit)
                )
            )
            # Avoid scoring identical windows from repeated units or matching markers.
            distinct = {
                (
                    c.row.section.origin + c.row.start,
                    c.row.section.origin + c.row.end,
                ): c
                for c in options
                if facet != "duration"
                or not subject
                or subject.issubset(
                    t.removesuffix("s")
                    for t in terms(c.row.section.text[c.row.start : c.row.end])
                )
            }
            ranked = sorted(
                distinct.values(),
                key=lambda c: -len(query.intersection(terms(c.ranking_text()))),
            )
            choices.extend((facet, doc_id, c) for c in ranked[:PER_DOCUMENT])
    if not choices:
        return passages, (), 0
    scores = score(question, [c.ranking_text() for _, _, c in choices])
    best = {}
    for (facet, doc_id, c), relevance in zip(choices, scores, strict=True):
        if relevance > 0 and (facet not in best or relevance > best[facet][0]):
            best[facet] = relevance, doc_id, c

    occupied = defaultdict(list)
    original = {}
    for label, p in passages.items():
        left = p.chunk.start_offset + p.chunk_offset
        interval = (left, left + len(p.text))
        occupied[p.chunk.document_id].append(interval)
        original[label] = interval
    # A second requested aspect must not evict coverage already present for the first.
    protected = {
        label
        for _, doc_id, choice in best.values()
        for w in choice.windows()
        for label, p in passages.items()
        if p.chunk.document_id == doc_id
        and original[label][0] < w.section.origin + w.end
        and w.section.origin + w.start < original[label][1]
    }
    protected_chars = sum(len(passages[k].text) for k in protected)
    reserve = min(reserve, budget - protected_chars)
    extra = []
    added = []
    used = 0
    for facet, (_, doc_id, choice) in best.items():
        required = choice.windows()
        missing = [
            part
            for w in required
            for part in _uncovered(w, occupied[doc_id])
            if part.section.text[part.start : part.end].strip()
        ]
        size = sum(w.end - w.start for w in missing)
        if not size or used + size > reserve:
            continue
        extra.extend(missing)
        occupied[doc_id].extend(
            (w.section.origin + w.start, w.section.origin + w.end) for w in missing
        )
        used += size
        added.append(facet)
    if not extra:
        return passages, (), len(choices)

    additions = _pack(extra, used)
    remaining = budget - sum(len(p.text) for p in additions.values()) - protected_chars
    selected = {}
    for label, p in passages.items():
        if label in protected:
            selected[label] = p
        elif len(p.text) <= remaining:
            selected[label] = p
            remaining -= len(p.text)
    number = max((int(k.split(".")[0][1:]) for k in passages), default=0)
    for i, p in enumerate(additions.values(), 1):
        label = f"E{number + i}.1"
        selected[label] = Passage(label, p.chunk, p.text, p.chunk_offset)
    return selected, tuple(added), len(choices)
