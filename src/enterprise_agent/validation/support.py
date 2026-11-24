import re
from decimal import Decimal
from typing import Literal
from unicodedata import normalize

from pydantic import BaseModel, Field

from enterprise_agent.generation.contracts import (
    AnswerDraft,
    DraftClaim,
    DraftConflict,
    Limitation,
)
from enterprise_agent.validation.citations import Passage
from enterprise_agent.validation.entailment import Classifier, Relation
from enterprise_agent.validation.quantities import measurements

# Accept support only when it outweighs the other two NLI classes combined.
ENTAILMENT = 0.50
CONTRADICTION = 0.90


class ClaimCheck(BaseModel):
    """Evaluation-only record; passage labels resolve against the frozen source map."""

    index: int
    claim: DraftClaim
    reason: Literal[
        "supported",
        "numeric_mismatch",
        "acronym_mismatch",
        "low_support",
        "contradicted",
        "invalid_citation",
        "unverified_conflict",
        "insufficient_coverage",
    ]
    cited_scores: dict[str, Relation] = Field(default_factory=dict)
    joint_score: Relation | None = None
    support: list[str] = Field(default_factory=list)
    counterevidence: list[str] = Field(default_factory=list)
    counterevidence_scores: dict[str, Relation] = Field(default_factory=dict)


def _numeric_text(text: str) -> str:
    return re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", normalize("NFKC", text)).replace(
        "−", "-"
    )


def _numbers(text: str) -> set[Decimal]:
    return {
        Decimal(value)
        for value in re.findall(
            r"(?<!\w)[+-]?\d+(?:\.\d+)?|\d+(?:\.\d+)?", _numeric_text(text)
        )
    }


def anchor_issue(
    statement: str, evidence: str, *, verify_units: bool = False
) -> Literal["numeric_mismatch", "acronym_mismatch"] | None:
    # NLI can overlook a changed number or an invented acronym in translated prose.
    if verify_units:
        required, statement = measurements(statement)
        observed, evidence = measurements(evidence)
        if not required <= observed:
            return "numeric_mismatch"
    acronyms = re.findall(
        r"\b[A-Z][A-Z0-9]{1,}\b", normalize("NFKC", statement), re.ASCII
    )
    words = set(re.findall(r"[a-z0-9]+", normalize("NFKC", evidence).casefold()))
    if not _numbers(statement) <= _numbers(evidence):
        return "numeric_mismatch"
    if any(a.casefold() not in words for a in acronyms):
        return "acronym_mismatch"
    return None


def _numeric_assertion(
    text: str, *, verify_units: bool = False
) -> tuple[str, Decimal] | None:
    # Require identical wording, units and qualifiers around an explicit numeric value.
    quantities, text = measurements(text) if verify_units else (set(), text)
    normalized = " ".join(_numeric_text(text).casefold().split())
    matches = list(
        re.finditer(
            r"(?:\b(?:is|are|was|were|equals)\s+|[:=]\s*)[$€£]?(-?\d+(?:\.\d+)?)",
            normalized,
        )
    )
    if len(matches) != 1:
        return None
    match = matches[0]
    value = Decimal(match[1])
    key = normalized[: match.start(1)] + "#" + normalized[match.end(1) :]
    # Byte and bit symbols differ only in case in the source.
    units = sorted(unit for number, unit in quantities if number == value)
    return key + "|".join(units), value


def numeric_conflict(first: str, second: str) -> bool:
    a, b = _numeric_assertion(first), _numeric_assertion(second)
    return bool(a and b and a[0] == b[0] and a[1] != b[1])


def review_support(
    draft: AnswerDraft,
    passages: dict[str, Passage],
    classify: Classifier,
    *,
    checks: list[ClaimCheck] | None = None,
    title_anchors: bool = False,
    focused: dict[str, list[str]] | None = None,
    verify_units: bool = False,
) -> tuple[AnswerDraft, list[Limitation]]:
    """Check entailment of cited evidence and search the same context for counterevidence."""
    quotes = {key: passage.text for key, passage in passages.items()}
    premises = {
        key: f"{p.chunk.title}. {p.text}" if p.chunk.title else p.text
        for key, p in passages.items()
    }
    assertions = {
        key: _numeric_assertion(quote, verify_units=verify_units)
        for key, quote in quotes.items()
    }

    def anchors(statement, labels):
        body = "\n".join(quotes[k] for k in labels)
        reason = anchor_issue(statement, body, verify_units=verify_units)
        if title_anchors and reason == "acronym_mismatch":
            return anchor_issue(
                statement,
                body + "\n" + "\n".join(passages[k].chunk.title or "" for k in labels),
                verify_units=verify_units,
            )
        return reason

    # Restore the entire source sentence around a copied quote to retain negation and conditions.
    focused_premises = {}
    for label, fragments in (focused or {}).items():
        if label not in passages:
            continue
        source = quotes[label]
        boundaries = [
            0,
            *(m.end() for m in re.finditer(r"(?<=[.!?])\s+|\n+", source)),
            len(source),
        ]
        for fragment in fragments:
            at = source.find(fragment)
            if len(fragment.strip()) < 8 or at < 0:
                continue
            left = max(b for b in boundaries if b <= at)
            right = min(b for b in boundaries if b >= at + len(fragment))
            sentence = source[left:right].strip()
            if sentence and sentence != source:
                premise = f"{passages[label].chunk.title or ''}. {sentence}"
                focused_premises.setdefault(label, []).append(premise)

    def conflicting_values(first: str, second: str) -> bool:
        a, b = assertions[first], assertions[second]
        return bool(a and b and a[0] == b[0] and a[1] != b[1])

    pairs: dict[tuple[str, str], None] = {}
    candidates = []
    kept = []
    conflicts = []
    issues: list[Limitation] = []
    for index, claim in enumerate(draft.claims):
        check = ClaimCheck(index=index, claim=claim, reason="insufficient_coverage")
        if checks is not None:
            checks.append(check)
        if draft.coverage == "insufficient":
            continue
        labels = list(dict.fromkeys(ref.root for ref in claim.citations))
        if not labels or any(label not in passages for label in labels):
            check.reason = "invalid_citation"
            kept.append(claim)  # The citation validator records invalid references.
            continue
        joined = "\n".join(premises[label] for label in labels)
        issue = anchors(claim.text, labels)
        if issue:
            check.reason = issue
            issues.append("unsupported_claim")
            continue
        candidates.append((check, labels, joined))
        pairs.update(((premises[label], claim.text), None) for label in labels)
        for label in labels:
            pairs.update(
                ((p, claim.text), None) for p in focused_premises.get(label, ())
            )
        if len(labels) > 1:
            pairs[joined, claim.text] = None
    for pair in draft.conflicts:
        left, right = quotes.get(pair.left.root), quotes.get(pair.right.root)
        if left is not None and right is not None:
            pairs[left, right] = pairs[right, left] = None

    scores = dict(zip(pairs, classify(list(pairs)), strict=True)) if pairs else {}
    uncertain = set()
    for pair in draft.conflicts:
        left, right = quotes.get(pair.left.root), quotes.get(pair.right.root)
        if left is None or right is None or left == right:
            conflicts.append(pair)  # Let the exact reference checks handle it.
        elif (
            conflicting_values(pair.left.root, pair.right.root)
            or max(scores[left, right].contradiction, scores[right, left].contradiction)
            >= CONTRADICTION
        ):
            conflicts.append(pair)
        else:
            uncertain.update([pair.left.root, pair.right.root])
            issues.append("unverified_conflict")

    pending = []
    for check, labels, joined in candidates:
        claim = check.claim
        check.cited_scores = {
            label: scores[premises[label], claim.text] for label in labels
        }
        if len(labels) > 1:
            check.joint_score = scores[joined, claim.text]
        support = [
            label
            for label in labels
            if not anchors(claim.text, [label])
            and (
                scores[premises[label], claim.text].entailment > ENTAILMENT
                or (
                    scores[premises[label], claim.text].contradiction < CONTRADICTION
                    and any(
                        scores[p, claim.text].entailment > ENTAILMENT
                        for p in focused_premises.get(label, ())
                    )
                )
            )
        ]
        if (
            not support
            and len(labels) > 1
            and scores[joined, claim.text].entailment > ENTAILMENT
        ):
            support = labels
        if not support:
            check.reason = (
                "contradicted"
                if any(
                    r.contradiction >= CONTRADICTION
                    for r in check.cited_scores.values()
                )
                else "low_support"
            )
            issues.append("unsupported_claim")
            continue
        check.support = support
        if uncertain.intersection(support):
            check.reason = "unverified_conflict"
            continue
        check.reason = "supported"
        kept.append(
            claim.model_copy(
                update={
                    "citations": [ref for ref in claim.citations if ref.root in support]
                }
            )
        )
        pending.append(check)

    # Only supported claims can be submitted or acquire counterevidence. Keep every
    # other passage eligible, and reuse pairs already scored for a cited passage.
    additional = list(
        dict.fromkeys(
            (text, check.claim.text)
            for check in pending
            for label, text in premises.items()
            if label not in check.support and (text, check.claim.text) not in scores
        )
    )
    if additional:
        scores.update(zip(additional, classify(additional), strict=True))
    seen = {frozenset((pair.left.root, pair.right.root)) for pair in conflicts}
    for check in pending:
        claim, support = check.claim, check.support
        for label, text in premises.items():
            if label in support:
                continue
            opposing = next(
                (ref for ref in support if conflicting_values(ref, label)), None
            )
            if (
                opposing is None
                and scores[text, claim.text].contradiction < CONTRADICTION
            ):
                continue
            source = opposing or support[0]
            check.reason = "contradicted"
            check.counterevidence.append(label)
            check.counterevidence_scores[label] = scores[text, claim.text]
            key = frozenset((source, label))
            if key not in seen:
                conflicts.append(DraftConflict(left=source, right=label))
                seen.add(key)
    return draft.model_copy(update={"claims": kept, "conflicts": conflicts}), list(
        dict.fromkeys(issues)
    )
