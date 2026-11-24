"""Rank a permitted BM25 shortlist by adjacent content words and literal identifiers."""

import math
import re
from dataclasses import dataclass
from itertools import pairwise

from enterprise_agent.models import SearchFilter
from enterprise_agent.storage.corpus import STOP, WORDS, term_key
from enterprise_agent.storage.corpus_search import CorpusStore


@dataclass(frozen=True)
class PhraseMatch:
    row_id: int
    document_id: str
    bm25: float
    bonus: float


def tokens(text: str) -> list[str]:
    return [term_key(t) for t in WORDS.findall(text.casefold()) if t not in STOP]


def match_bonus(title: str, body: str, pairs: dict, literals: list[str]) -> float:
    def strength(text):
        found = set(pairwise(tokens(text)))
        return sum(weight for pair, weight in pairs.items() if pair in found)

    bonus = strength(body) + 2 * strength(title)
    if literals:
        source = (title + "\n" + body).casefold()
        bonus += sum(8 for phrase in literals if phrase in source)
    return bonus


def phrase_candidates(store: CorpusStore, query: str, k: int, filters: SearchFilter):
    initial = store.lexical(query, k, filters)
    if not initial:
        return []
    words = tokens(query)
    freq = store.db.execute(
        "SELECT term,SUM(df) AS df FROM corpus_postings WHERE term=ANY(%s) GROUP BY term",
        [list(set(words))],
    ).fetchall()
    idf = {
        r["term"]: math.log((len(store.lengths) + 1) / (r["df"] + 0.5)) for r in freq
    }
    pairs = {
        (a, b): (idf.get(a, 0) + idf.get(b, 0)) / 2
        for a, b in pairwise(words)
        if a != b
    }
    literals = [
        s.casefold().strip()
        for s in re.findall(r'[`“"]([^`”"\n]{2,100})[`”"]', query)
        if s.strip()
    ]
    by_id = {
        r["row_id"]: r for r in store.rows("row_id", [n for n, _ in initial], filters)
    }
    matches = []
    for n, score in initial:
        doc = store.document(by_id[n], filters) if n in by_id else None
        if doc and doc.content:
            matches.append(
                PhraseMatch(
                    n,
                    doc.document_id,
                    score,
                    match_bonus(doc.title or "", doc.content, pairs, literals),
                )
            )
    return matches


def phrase_ranking(store: CorpusStore, query: str, k: int, filters: SearchFilter):
    matches = phrase_candidates(store, query, max(500, k), filters)
    return [
        (m.row_id, m.bm25 + m.bonus)
        for m in sorted(matches, key=lambda m: -(m.bm25 + m.bonus))[:k]
    ]
