import re
from collections.abc import Callable

from pydantic import BaseModel, Field

from enterprise_agent.generation.contracts import (
    AnswerDraft,
    DraftClaim,
    Generation,
    GenerationInfo,
    RepairDraft,
    RepairGeneration,
)
from enterprise_agent.validation.citations import Passage
from enterprise_agent.validation.entailment import Classifier, Relation
from enterprise_agent.validation.quantities import measurements
from enterprise_agent.validation.support import (
    ENTAILMENT,
    ClaimCheck,
    _numbers,
    anchor_issue,
    review_support,
)

Repair = Callable[[str, dict[int, DraftClaim], dict[str, str]], RepairGeneration | None]


class VerificationAudit(BaseModel):
    """Private evaluation data. The public answer contains only verified citations."""

    generation: Generation | None = None
    checks: list[ClaimCheck] = Field(default_factory=list)
    repair: RepairGeneration | None = None
    repair_error: str | None = None
    scope_generation: GenerationInfo | None = None
    scope_error: str | None = None
    resolved_pairs: list[int] = Field(default_factory=list)
    map_generation: GenerationInfo | None = None
    evidence_map: dict | None = None
    parent_scores: dict[int, Relation] = Field(default_factory=dict)
    skipped_proposals: dict[int, str] = Field(default_factory=dict)
    # Maps a second-pass check's index back to the model's original proposal.
    proposal_indices: list[int] = Field(default_factory=list)
    repair_checks: list[ClaimCheck] = Field(default_factory=list)
    local_checks: list[ClaimCheck] = Field(default_factory=list)
    locally_recovered: list[int] = Field(default_factory=list)


_WORDS = re.compile(r"[a-z]{3,}")
_COMMON = frozenset(
    {
        "the",
        "and",
        "was",
        "were",
        "with",
        "that",
        "this",
        "from",
        "for",
        "about",
        "used",
        "use",
        "estimated",
        "means",
        "would",
        "value",
    }
)
_DEPENDENT = re.compile(
    r"\b(?:if|unless|except|otherwise|however|provided|subject to|only|not|never|but|until|although)\b",
    re.IGNORECASE,
)


def recover_cited_facts(
    draft: AnswerDraft,
    parents: dict[int, DraftClaim],
    passages: dict[str, Passage],
    classify: Classifier,
    audit: VerificationAudit,
) -> AnswerDraft:
    """Verify independent draft sentences and short, verbatim quantitative source paragraphs."""
    proposed = {}
    focus: dict[str, list[str]] = {}
    existing = {c.text for c in draft.claims}
    reasons = {c.index: c.reason for c in audit.checks}
    for index, parent in parents.items():
        if parent.kind != "fact":
            continue
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])", parent.text.strip())
        # Do not detach an exception, negation or condition spanning sentences.
        if len(sentences) > 1 and not _DEPENDENT.search(parent.text):
            for sentence in sentences[:3]:
                if (
                    len(sentence.split()) >= 3
                    and sentence not in existing
                    and not re.match(
                        r"^(?:it|this|they|those|that)\b", sentence, re.IGNORECASE
                    )
                ):
                    proposed.setdefault(
                        (index, sentence), parent.model_copy(update={"text": sentence})
                    )
        if reasons[index] == "numeric_mismatch" or len(parent.citations) != 1:
            continue
        label = parent.citations[0].root
        quantities, _ = measurements(parent.text)
        if not quantities or label not in passages:
            continue
        words = set(_WORDS.findall(parent.text.casefold())) - _COMMON
        passage = passages[label]
        for part in re.split(r"\n\s*\n", passage.text):
            quote = part.strip()
            if (
                not 12 <= len(quote) <= 420
                or not quote.endswith((".", "!"))
                or "?" in quote
            ):
                continue
            if (
                quote in existing
                or quote == parent.text
                or measurements(quote)[0] != quantities
            ):
                continue
            if not _numbers(quote) <= _numbers(parent.text):
                continue
            if len(words.intersection(_WORDS.findall(quote.casefold()))) < 2:
                continue
            # The selected passage can begin in the middle of a sentence. Keep a whole source unit.
            at = passage.chunk_offset + passage.text.index(quote)
            before = passage.chunk.content[:at].rstrip(" \t")
            if before and before[-1] not in ".!?\n":
                continue
            proposed.setdefault(
                (index, quote), parent.model_copy(update={"text": quote})
            )
            focus.setdefault(label, []).append(quote)
            break
    if not proposed:
        return draft
    recovered = []
    conflicts = list(draft.conflicts)
    items = list(proposed.items())
    for start in range(0, len(items), 8):
        batch = items[start : start + 8]
        checks = []
        reviewed, _ = review_support(
            AnswerDraft(coverage="partial", claims=[c for _, c in batch], conflicts=[]),
            passages,
            classify,
            checks=checks,
            focused=focus,
            verify_units=True,
        )
        audit.local_checks.extend(checks)
        conflicts.extend(p for p in reviewed.conflicts if p not in conflicts)
        for check, ((index, text), candidate) in zip(checks, batch, strict=True):
            if (
                check.reason == "supported"
                and text not in existing
                and len(draft.claims) + len(recovered) < 8
            ):
                recovered.append(
                    candidate.model_copy(
                        update={
                            "citations": [
                                r
                                for r in candidate.citations
                                if r.root in check.support
                            ]
                        }
                    )
                )
                existing.add(text)
                if index not in audit.locally_recovered:
                    audit.locally_recovered.append(index)
    if not recovered and conflicts == draft.conflicts:
        return draft
    return draft.model_copy(
        update={
            "coverage": "partial",
            "claims": [*draft.claims, *recovered],
            "conflicts": conflicts,
        }
    )


def recover_parts(
    reviewed: AnswerDraft,
    proposals: RepairDraft,
    parents: dict[int, DraftClaim],
    passages: dict[str, Passage],
    classify: Classifier,
    audit: VerificationAudit,
    *,
    verify_units: bool = False,
) -> AnswerDraft:
    """Keep only narrower facts entailed by both their parent and its original citations."""
    accepted = {
        c.text.strip()
        for c in reviewed.claims
        if c.citations and all(ref.root in passages for ref in c.citations)
    }
    proposed: set[tuple[int, str]] = set()
    children = []
    comparisons = []
    indices = []
    for index, part in enumerate(proposals.parts):
        parent = parents.get(part.parent)
        text = part.text.strip()
        key = (part.parent, text)
        if parent is None:
            audit.skipped_proposals[index] = "unknown_parent"
            continue
        if not text or text == parent.text.strip():
            audit.skipped_proposals[index] = "no_revision"
            continue
        if text in accepted or key in proposed:
            audit.skipped_proposals[index] = "duplicate"
            continue
        proposed.add(key)
        children.append(parent.model_copy(update={"text": text}))
        comparisons.append((parent.text, text))
        indices.append(index)
    if not children:
        return reviewed
    scores = classify(comparisons)
    audit.parent_scores = dict(zip(indices, scores, strict=True))
    narrowed = []
    for index, child, score in zip(indices, children, scores, strict=True):
        parent = parents[proposals.parts[index].parent]
        issue = anchor_issue(child.text, parent.text, verify_units=verify_units)
        if issue or score.entailment <= ENTAILMENT:
            audit.skipped_proposals[index] = issue or "low_parent_support"
            continue
        audit.proposal_indices.append(index)
        narrowed.append(child)
    if not narrowed:
        return reviewed
    repaired, _ = review_support(
        AnswerDraft(coverage="partial", claims=narrowed, conflicts=[]),
        passages,
        classify,
        checks=audit.repair_checks,
        verify_units=verify_units,
    )
    recovered = []
    for claim in repaired.claims:
        if claim.text not in accepted:
            accepted.add(claim.text)
            recovered.append(claim)
    if not recovered and not repaired.conflicts:
        return reviewed
    return reviewed.model_copy(
        update={
            "coverage": "partial",
            "claims": [*reviewed.claims, *recovered][:8],
            "conflicts": [*reviewed.conflicts, *repaired.conflicts],
        }
    )
