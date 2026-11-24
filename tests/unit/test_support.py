import pytest

from enterprise_agent.generation.contracts import AnswerDraft
from enterprise_agent.models import EvidenceChunk
from enterprise_agent.validation.citations import Passage
from enterprise_agent.validation.entailment import Relation
from enterprise_agent.validation.support import review_support

YES, NO, UNKNOWN = Relation(0.99, 0.0), Relation(0.01, 0.96), Relation(0.1, 0.1)


@pytest.mark.parametrize(
    ("claim", "source", "issue"),
    [
        ("Cache uses 4 GB.", "Cache uses ~4GB.", None),
        ("Cache uses 4 gigabytes.", "Cache uses 4 GB.", None),
        ("Elapsed time was 50 ms.", "Elapsed time was 50 milliseconds.", None),
        ("Rate is 4 GB/s.", "Rate is 4GB/s.", None),
        ("Rate is 4 Gb/s.", "Rate is 4Gbps.", None),
        ("Retention is 30 days.", "Policy applies after 30d.", None),
        ("Elapsed time is 0.5 seconds.", "Elapsed time is .5s.", None),
        (
            "Wait up to 15 minutes, escalate after 30 minutes.",
            "Often under 5 minutes, sometimes up to 15.” And then a “If longer than 30, contact support.”",
            None,
        ),
        (
            "Wait up to 15 minutes.",
            "Wait 5 minutes, sometimes up to 15 seconds.",
            "numeric_mismatch",
        ),
        (
            "Wait up to 15 minutes.",
            "Wait 5 minutes. The worker count is sometimes up to 15.",
            "numeric_mismatch",
        ),
        (
            "Wait up to 15 minutes.",
            "Wait 5 minutes.\nIf longer than 15, report it.",
            "numeric_mismatch",
        ),
        ("Size is 4GB.", "Size is 4MB; another process uses 8GB.", "numeric_mismatch"),
        ("Size is 4Gb.", "Size is 4GB.", "numeric_mismatch"),
        ("Size is 4GiB.", "Size is 4GB.", "numeric_mismatch"),
        ("Size is 8GB.", "Size is 4GB.", "numeric_mismatch"),
        ("Rate is 4GB/s.", "Size is 4GB.", "numeric_mismatch"),
        ("Latency is 50 seconds.", "Latency is 50ms.", "numeric_mismatch"),
        ("GPU uses 4 GB.", "Cache uses 4GB.", "acronym_mismatch"),
    ],
)
def test_quantity_anchors_bind_value_to_unit(claim, source, issue):
    from enterprise_agent.validation.support import anchor_issue

    assert anchor_issue(claim, source, verify_units=True) == issue


def review(texts, claims, scores, conflicts=(), *, checks=None):
    passages = {}
    for label, text in texts.items():
        chunk = EvidenceChunk(
            document_id="dsid_" + label,
            chunk_id=label,
            content=text,
            start_offset=0,
            end_offset=len(text),
            position=0,
            title=None,
            source_type="linear",
            source_path=label,
        )
        passages[label] = Passage(label, chunk, text, 0)
    draft = AnswerDraft(coverage="complete", claims=claims, conflicts=list(conflicts))

    def classify(pairs):
        assert len(set(pairs)) == len(pairs)
        return [scores.get(pair, UNKNOWN) for pair in pairs]

    return review_support(draft, passages, classify, checks=checks)


def fact(text, *labels):
    return {"kind": "fact", "text": text, "citations": list(labels)}


def test_real_quote_does_not_support_fabricated_price_or_unrelated_owner():
    quote = "Archive policy handbook."
    false_price = "The renewal fee is $100."
    invented_owner = "Lee owns archiving."
    output, issues = review(
        {"A": quote},
        [fact(false_price, "A"), fact(invented_owner, "A")],
        {(quote, false_price): YES},
    )
    assert output.claims == [] and issues == ["unsupported_claim"]


def test_only_entailing_citations_survive_and_uncited_contradiction_is_retained():
    texts = {
        "A": "Policy owner is Jo.",
        "B": "The café serves fruit.",
        "C": "Lee is the sole policy owner.",
    }
    text = "Jo owns the policy."
    output, issues = review(
        texts, [fact(text, "A", "B")], {(texts["A"], text): YES, (texts["C"], text): NO}
    )
    assert not issues
    assert [ref.root for ref in output.claims[0].citations] == ["A"]
    assert [(pair.left.root, pair.right.root) for pair in output.conflicts] == [
        ("A", "C")
    ]


def test_unseen_acronym_in_translated_fact_is_rejected_even_with_high_nli_score():
    quote = "오리온 자료실의 담당자는 김지수입니다."
    invented = "김지수 is the manager of OIC."
    out, issues = review({"A": quote}, [fact(invented, "A")], {(quote, invented): YES})
    assert not out.claims and issues == ["unsupported_claim"]


def test_joint_support_and_uncertain_model_reported_disagreement():
    texts = {
        "A": "Parcel B moves on Monday.",
        "B": "Jo receives parcel B.",
        "C": "There are seats.",
    }
    claim = "Jo can expect parcel B on Monday."
    joint = "\n".join([texts["A"], texts["B"]])
    output, issues = review(
        texts,
        [{"kind": "inference", "text": claim, "citations": ["A", "B"]}],
        {(joint, claim): YES},
    )
    assert not issues and [ref.root for ref in output.claims[0].citations] == ["A", "B"]
    output, issues = review(
        texts,
        [fact(claim, "A")],
        {(texts["A"], claim): YES},
        [{"left": "A", "right": "C"}],
    )
    assert (
        not output.claims and not output.conflicts and issues == ["unverified_conflict"]
    )


@pytest.mark.parametrize(
    ("other", "conflict"),
    [
        ("Room capacity is 20 people.", True),
        ("Room capacity was 20 people.", False),
        ("In 2024 room capacity is 20 people.", False),
        ("Room capacity is 12 people.", False),
        ("Room capacity is 12.0 people.", False),
    ],
)
def test_numeric_conflicts_require_matching_subject_units_and_qualifiers(
    other, conflict
):
    original = "Room capacity is 12 people."
    out, _ = review(
        {"A": original, "B": other}, [fact(original, "A")], {(original, original): YES}
    )
    assert bool(out.conflicts) is conflict


def test_claim_audit_records_distinct_rejection_reasons_and_source_scores():
    checks = []
    source = "The room holds 12 people."
    claims = [
        fact("The room holds 20 people.", "A"),
        fact("ABC owns the room.", "A"),
        fact("The room is underground.", "A"),
        fact("There is no room.", "A"),
        fact(source, "A"),
        fact(source, "missing"),
    ]
    scores = {(source, claims[3]["text"]): NO, (source, source): YES}
    review({"A": source}, claims, scores, checks=checks)
    assert [row.reason for row in checks] == [
        "numeric_mismatch",
        "acronym_mismatch",
        "low_support",
        "contradicted",
        "supported",
        "invalid_citation",
    ]
    assert checks[0].cited_scores == {}
    assert checks[2].cited_scores == {"A": UNKNOWN}
    assert checks[4].support == ["A"]


def test_scope_review_requires_two_verbatim_scopes_and_preserves_real_disputes():
    from enterprise_agent.generation.scope_review import Votes, accept_votes, candidates
    from enterprise_agent.models import EvidenceChunk
    from enterprise_agent.validation.support import ClaimCheck

    a, b = "The router records telemetry.", "The scheduler records node load."

    def passage(label, text, title):
        c = EvidenceChunk(
            chunk_id=label,
            document_id="dsid_" + label,
            position=0,
            start_offset=0,
            end_offset=len(text),
            source_type="jira",
            source_path=label,
            title=title,
            content=text,
        )
        return Passage(label, c, text, 0)

    p = {"A": passage("A", a, "Router spec"), "B": passage("B", b, "Scheduler spec")}
    draft = AnswerDraft(coverage="complete", claims=[fact(a, "A")], conflicts=[])
    review = draft.model_copy(
        update={
            "conflicts": AnswerDraft(
                coverage="partial", claims=[], conflicts=[{"left": "A", "right": "B"}]
            ).conflicts
        }
    )
    checks = [
        ClaimCheck(
            index=0,
            claim=draft.claims[0],
            reason="contradicted",
            support=["A"],
            counterevidence=["B"],
        )
    ]
    cases = candidates(review, draft, p, checks)
    assert len(cases) == 1

    def vote(left, right):
        return Votes(
            decisions=[
                {
                    "pair": 0,
                    "relation": "different_scope",
                    "left_scope": left,
                    "right_scope": right,
                }
            ]
        )

    assert accept_votes(review, cases, vote("router", "scheduler"))[1] == [0]
    assert accept_votes(review, cases, vote("router", "invented scope"))[0].conflicts
    assert not candidates(review, review, p, checks)
    p = {
        "A": passage("A", "The fee is $12.", "Fee"),
        "B": passage("B", "The fee is $13.", "Fee"),
    }
    assert not candidates(review, draft, p, checks)


def test_title_can_identify_acronym_but_cannot_supply_a_missing_quantity():
    source = "Set export retention to 90 days."
    chunk = EvidenceChunk(
        chunk_id="A",
        document_id="dsid_a",
        position=0,
        start_offset=0,
        end_offset=len(source),
        source_type="jira",
        source_path="jira/a",
        title="GPU quota 25",
        content=source,
    )
    passages = {"A": Passage("A", chunk, source, 0)}
    draft = AnswerDraft(
        coverage="complete",
        claims=[
            fact("GPU export retention is 90 days.", "A"),
            fact("GPU export retention is 25 days.", "A"),
        ],
        conflicts=[],
    )
    check = []
    result, _ = review_support(
        draft,
        passages,
        lambda pairs: [YES for _ in pairs],
        checks=check,
        title_anchors=True,
    )
    assert [c.text for c in result.claims] == ["GPU export retention is 90 days."]
    assert [c.reason for c in check] == ["supported", "numeric_mismatch"]


def test_mapped_quote_preserves_sentence_negation_during_verification():
    source = (
        "Usage is stable. It is false that the vault is open. The control is active."
    )
    chunk = EvidenceChunk(
        chunk_id="A",
        document_id="dsid_a",
        position=0,
        start_offset=0,
        end_offset=len(source),
        source_type="jira",
        source_path="jira/a",
        title="Vault",
        content=source,
    )
    passages = {"A": Passage("A", chunk, source, 0)}
    draft = AnswerDraft(
        coverage="complete", claims=[fact("The vault is open.", "A")], conflicts=[]
    )
    pairs_seen = []

    def classifier(pairs):
        pairs_seen.extend(pairs)
        return [YES if p == "the vault is open" else UNKNOWN for p, _ in pairs]

    result, _ = review_support(
        draft, passages, classifier, focused={"A": ["the vault is open"]}
    )
    assert not result.claims
    assert any("It is false that the vault is open." in p for p, _ in pairs_seen)


def test_current_version_question_keeps_temporal_disagreement():
    from enterprise_agent.generation.contracts import DisputedAnswer
    from enterprise_agent.generation.scope_review import Votes, accept_votes

    draft = AnswerDraft(
        coverage="partial", claims=[], conflicts=[{"left": "A", "right": "B"}]
    )
    cases = [
        {
            "pair": 0,
            "left": "2025 baseline",
            "right": "2026 revision",
            "requires_current": True,
        }
    ]
    votes = Votes(
        decisions=[
            {
                "pair": 0,
                "relation": "different_scope",
                "left_scope": "2025 baseline",
                "right_scope": "2026 revision",
            }
        ]
    )
    assert accept_votes(draft, cases, votes)[0].conflicts

    def citation(d, title, quote):
        return {
            "document_id": d,
            "chunk_id": d + ":0",
            "source_path": d,
            "source_type": "jira",
            "title": title,
            "start_offset": 0,
            "end_offset": len(quote),
            "quote": quote,
        }

    grounded = DisputedAnswer(
        status="partial",
        conflicts=[
            {
                "left": citation("dsid_a", "Old", "Limit 3"),
                "right": citation("dsid_b", "New", "Limit 7"),
            }
        ],
    )
    assert "Limit 3" in grounded.answer and "Limit 7" in grounded.model_dump()["answer"]


def test_source_comparisons_continue_only_for_supported_claims():
    checked = []

    class Scores(dict):
        def get(self, pair, default=None):
            checked.append(pair)
            return super().get(pair, default)

    texts = {"A": "Jo owns the policy.", "B": "The café serves fruit."}
    valid, invalid = "The policy belongs to Jo.", "Lee owns the policy."
    result, _ = review(
        texts,
        [fact(valid, "A"), fact(invalid, "A")],
        Scores({(texts["A"], valid): YES}),
    )
    assert [claim.text for claim in result.claims] == [valid]
    assert (texts["B"], valid) in checked
    assert (texts["B"], invalid) not in checked
    assert len(checked) == len(set(checked))
