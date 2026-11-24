from unittest.mock import Mock

import pytest

from enterprise_agent.generation.chat import GenerationUnavailable
from enterprise_agent.generation.contracts import (
    AnswerDraft,
    DraftClaim,
    Generation,
    RepairDraft,
    RepairGeneration,
)
from enterprise_agent.generation.recovery import VerificationAudit, recover_parts
from enterprise_agent.generation.service import answer_from_passages
from enterprise_agent.models import EvidenceChunk, SearchFilter
from enterprise_agent.validation.citations import Passage
from enterprise_agent.validation.entailment import Relation

OWNER = "Ari owns nightly snapshots."
COMPOUND = "Ari owns nightly snapshots and approves invoice payments."
EXTRA = "Ari approves invoice payments."
INFO = {"provider": "test", "model": "fixture", "prompt_version": "fixture"}


def test_preserve_facts_recovers_only_the_cited_quantitative_paragraph():
    quote = "A single 8192-token sequence uses about 4GB of cache at batch 1."
    raw = quote + "\n\nA separate record concerns network costs."
    parent = "A single 8192-token sequence uses about 4 GB of GPU cache at batch 1."
    chunk = EvidenceChunk(
        document_id="dsid_cache",
        chunk_id="C",
        position=0,
        start_offset=0,
        end_offset=len(raw),
        content=raw,
        source_type="slack",
        source_path="cache",
        title=None,
    )
    passages = {"C": Passage("C", chunk, raw, 0)}
    store = Mock()
    store.load_evidence.return_value = {"C": chunk}

    def answer(text, *, changed=False):
        if changed:
            store.load_evidence.return_value = {}
        generated = Generation(
            outcome=AnswerDraft(
                coverage="complete",
                claims=[DraftClaim(kind="fact", text=text, citations=["C"])],
                conflicts=[],
            ),
            info=INFO,
        )
        audit = VerificationAudit()
        result = answer_from_passages(
            "What is the estimated cache size?",
            passages,
            SearchFilter(),
            store,
            lambda *_: generated,
            lambda pairs: [
                Relation(float(claim in premise), 0) for premise, claim in pairs
            ],
            preserve_facts=True,
            audit=audit,
        )
        return result, audit

    out, audit = answer(parent)
    assert [c.text for c in out.claims] == [quote]
    assert (
        out.status == "partial"
        and out.claims[0].citations[0].document_id == "dsid_cache"
    )
    assert (
        audit.locally_recovered == [0] and audit.checks[0].reason == "acronym_mismatch"
    )
    assert not answer(parent.replace("4 GB", "8 GB"))[0].claims
    assert not answer(parent.replace("4 GB", "4 MB"))[0].claims
    assert answer(parent, changed=True)[0].limitations == ["evidence_changed"]


def test_independent_verified_sentence_survives_unsupported_companion():
    quote = "The limit is 4GB."
    extra = "Background exports use 8GB."
    raw = "The limit is 4GB. Consult the service owner."
    chunk = EvidenceChunk(
        document_id="dsid_limit",
        chunk_id="C",
        position=0,
        start_offset=0,
        end_offset=len(raw),
        content=raw,
        source_type="slack",
        source_path="limit",
        title=None,
    )
    passages = {"C": Passage("C", chunk, raw, 0)}
    store = Mock()
    store.load_evidence.return_value = {"C": chunk}

    def verify(parent):
        draft = Generation(
            outcome={
                "coverage": "complete",
                "claims": [{"kind": "fact", "text": parent, "citations": ["C"]}],
                "conflicts": [],
            },
            info=INFO,
        )
        return answer_from_passages(
            "What is the limit?",
            passages,
            SearchFilter(),
            store,
            lambda *_: draft,
            lambda pairs: [Relation(float(claim == quote), 0) for _, claim in pairs],
            preserve_facts=True,
        )

    assert [c.text for c in verify(quote + " " + extra).claims] == [quote]
    assert not verify(quote + " Only if background exports use 8GB.").claims


def scenario(*, reads=None, repair_error=False):
    texts = {"A": OWNER, "B": "The clinic is closed on Monday."}
    passages = {}
    for label, text in texts.items():
        chunk = EvidenceChunk(
            document_id=f"dsid_{label}",
            chunk_id=label,
            position=0,
            start_offset=0,
            end_offset=len(text),
            content=text,
            source_type="slack",
            source_path=label,
            title=None,
        )
        passages[label] = Passage(label, chunk, text, 0)
    canonical = {k: p.chunk for k, p in passages.items()}
    store = Mock()
    store.load_evidence.side_effect = (
        [canonical if valid else {} for valid in reads] if reads is not None else None
    )
    store.load_evidence.return_value = canonical
    draft = Generation(
        outcome={
            "coverage": "complete",
            "conflicts": [],
            "claims": [
                {"kind": "fact", "text": COMPOUND, "citations": ["A"]},
                {"kind": "fact", "text": texts["B"], "citations": ["B"]},
            ],
        },
        info=INFO,
    )
    supported = {
        (COMPOUND, OWNER),
        (COMPOUND, EXTRA),
        (OWNER, OWNER),
        (texts["B"], texts["B"]),
    }

    def classify(pairs):
        return [Relation(0.99 if pair in supported else 0.01, 0.0) for pair in pairs]

    def repair(question, parents, sources):
        assert question == "Who is responsible?"
        assert list(parents) == [0]
        assert sources == {"A": OWNER}
        if repair_error:
            raise GenerationUnavailable("service unavailable")
        return RepairGeneration(
            outcome={
                "parts": [
                    {"parent": 0, "text": OWNER},
                    {"parent": 0, "text": EXTRA},
                    {"parent": 0, "text": "An unrelated fact."},
                    {"parent": 7, "text": "An unknown parent."},
                ]
            },
            info=INFO,
        )

    audit = VerificationAudit()
    callback = Mock(side_effect=repair)
    answer = answer_from_passages(
        "Who is responsible?",
        passages,
        SearchFilter(),
        store,
        lambda *_: draft,
        classify,
        repair=callback,
        audit=audit,
    )
    return answer, callback, audit


def test_one_repair_preserves_accepted_claim_and_checks_both_parent_and_source():
    result, callback, audit = scenario()
    assert callback.call_count == 1 and result.status == "partial"
    assert [c.text for c in result.claims] == ["The clinic is closed on Monday.", OWNER]
    assert result.claims[-1].citations[0].quote == OWNER
    assert result.repair_generation and audit.generation
    assert [r.reason for r in audit.checks] == ["low_support", "supported"]
    assert audit.parent_scores[2].entailment < 0.5
    assert [r.reason for r in audit.repair_checks] == ["supported", "low_support"]


@pytest.mark.parametrize(("reads", "calls"), [([False], 0), ([True, False], 1)])
def test_changed_evidence_before_or_after_repair_fails_closed(reads, calls):
    answer, callback, _ = scenario(reads=reads)
    assert callback.call_count == calls
    assert answer.status == "abstained" and answer.claims == []
    assert answer.limitations == ["evidence_changed"]


def test_optional_repair_transport_failure_preserves_independently_verified_claims():
    answer, callback, audit = scenario(repair_error=True)
    assert callback.call_count == 1 and answer.status == "partial"
    assert [claim.text for claim in answer.claims] == [
        "The clinic is closed on Monday."
    ]
    assert audit.repair_error == "GenerationUnavailable"


def test_identical_proposal_can_be_verified_against_a_different_parent():
    sources = ["The visitor signs in.", OWNER]
    passages = {}
    parents = {}
    for i, text in enumerate(sources):
        label = f"E{i + 1}.1"
        chunk = EvidenceChunk(
            document_id=f"dsid_{i}",
            chunk_id=label,
            position=i,
            start_offset=0,
            end_offset=len(text),
            content=text,
            source_type="slack",
            source_path=label,
            title=None,
        )
        passages[label] = Passage(label, chunk, text, 0)
        parents[i] = DraftClaim(kind="fact", text=COMPOUND, citations=[label])
    empty = AnswerDraft(coverage="complete", claims=[], conflicts=[])
    proposals = RepairDraft(parts=[{"parent": i, "text": OWNER} for i in [0, 1, 1]])
    audit = VerificationAudit()

    def classify(pairs):
        return [
            Relation(0.99 if premise in (COMPOUND, OWNER) else 0.1, 0.0)
            for premise, _ in pairs
        ]

    result = recover_parts(empty, proposals, parents, passages, classify, audit)
    assert [(c.text, [ref.root for ref in c.citations]) for c in result.claims] == [
        (OWNER, ["E2.1"])
    ]
    assert audit.proposal_indices == [0, 1]
    assert [c.reason for c in audit.repair_checks] == ["low_support", "supported"]


def test_reported_conflict_skips_the_optional_rewrite():
    labels = ["E1.1", "E2.1"]
    passages = {}
    for label, text in zip(labels, [OWNER, EXTRA], strict=True):
        chunk = EvidenceChunk(
            document_id=f"dsid_{label[1]}",
            chunk_id=label,
            position=0,
            start_offset=0,
            end_offset=len(text),
            content=text,
            source_type="slack",
            source_path=label,
            title=None,
        )
        passages[label] = Passage(label, chunk, text, 0)
    store = Mock()
    store.load_evidence.return_value = {k: p.chunk for k, p in passages.items()}
    draft = Generation(
        info=INFO,
        outcome={
            "coverage": "partial",
            "claims": [{"kind": "fact", "text": COMPOUND, "citations": [labels[0]]}],
            "conflicts": [{"left": labels[0], "right": labels[1]}],
        },
    )
    repair = Mock()
    answer = answer_from_passages(
        "Who is responsible?",
        passages,
        SearchFilter(),
        store,
        lambda *_: draft,
        lambda pairs: [Relation(0.1, 0.1) for _ in pairs],
        repair=repair,
    )
    assert answer.status == "abstained"
    assert "unverified_conflict" in answer.limitations
    repair.assert_not_called()


def test_repair_cannot_introduce_a_new_number_even_if_nli_would_accept_it():
    parent = DraftClaim(
        kind="fact", text="The room has 10 seats and a desk.", citations=["A"]
    )
    proposals = RepairDraft(parts=[{"parent": 0, "text": "The room has 20 seats."}])
    empty = AnswerDraft(coverage="complete", claims=[], conflicts=[])
    classify = Mock(return_value=[Relation(0.99, 0)])
    audit = VerificationAudit()
    assert recover_parts(empty, proposals, {0: parent}, {}, classify, audit) == empty
    assert (
        audit.skipped_proposals == {0: "numeric_mismatch"} and not audit.repair_checks
    )


def test_unavailable_scope_check_preserves_conflict_and_marks_audit_incomplete():
    texts = {"A": "Ari owns nightly snapshots.", "B": "Jo is the sole snapshot owner."}
    passages = {}
    for label, text in texts.items():
        chunk = EvidenceChunk(
            document_id="dsid_" + label,
            chunk_id=label,
            position=0,
            start_offset=0,
            end_offset=len(text),
            content=text,
            source_type="slack",
            source_path=label,
            title=None,
        )
        passages[label] = Passage(label, chunk, text, 0)
    store = Mock()
    store.load_evidence.return_value = {k: p.chunk for k, p in passages.items()}
    generation = Generation(
        outcome=AnswerDraft(
            coverage="complete",
            claims=[DraftClaim(kind="fact", text=texts["A"], citations=["A"])],
            conflicts=[],
        ),
        info=INFO,
    )
    audit = VerificationAudit()
    judge = Mock(side_effect=GenerationUnavailable("service unavailable"))
    result = answer_from_passages(
        "Who owns nightly snapshots?",
        passages,
        SearchFilter(),
        store,
        lambda *_: generation,
        lambda pairs: [
            Relation(0.98, 0.01) if src == texts["A"] else Relation(0.01, 0.98)
            for src, _ in pairs
        ],
        judge_scope=judge,
        audit=audit,
    )
    judge.assert_called_once()
    assert (
        audit.scope_error == "GenerationUnavailable" and audit.scope_generation is None
    )
    assert result.conflicts and result.conflicts[0].right.quote == texts["B"]
