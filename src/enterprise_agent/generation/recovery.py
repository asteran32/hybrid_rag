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
from enterprise_agent.validation.support import (
    ENTAILMENT,
    ClaimCheck,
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


def recover_parts(
    reviewed: AnswerDraft,
    proposals: RepairDraft,
    parents: dict[int, DraftClaim],
    passages: dict[str, Passage],
    classify: Classifier,
    audit: VerificationAudit,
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
        issue = anchor_issue(child.text, parent.text)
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
