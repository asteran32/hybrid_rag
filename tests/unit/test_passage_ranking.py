import os
from types import SimpleNamespace

import numpy as np
import pytest

from enterprise_agent.ingestion.chunking import chunk_document
from enterprise_agent.models import (
    AnswerScope,
    ChunkSettings,
    Document,
    EvidenceChunk,
    SearchFilter,
    SearchHit,
)
from enterprise_agent.retrieval import reranking
from enterprise_agent.retrieval.passages import (
    EvidenceChangedDuringRanking,
    select_hybrid_passages,
)
from enterprise_agent.validation.citations import PassageRef, resolve_citation

FILTERS = SearchFilter(scope=AnswerScope(source_types=("slack",)))


def chunks(name, text, size=80, overlap=15):
    doc = Document(
        document_id=f"dsid_{name}",
        source_type="slack",
        source_path=name,
        title=f"Title {name}",
        content=text,
    )
    return [
        EvidenceChunk(
            **c.model_dump(),
            title=doc.title,
            source_type=doc.source_type,
            source_path=doc.source_path,
        )
        for c in chunk_document(doc, ChunkSettings(size=size, overlap=overlap))
    ]


def hit(chunk):
    return SearchHit(
        **chunk.model_dump(), score=1, rank=1, component_ranks={}, metadata={}
    )


class Store:
    def __init__(self, data):
        self.data = {c.chunk_id: c for group in data for c in group}
        self.expanded = []

    def load_evidence(self, ids, filters):
        assert filters is FILTERS
        return {key: self.data[key] for key in ids if key in self.data}

    def load_document_evidence(self, ids, filters):
        assert filters is FILTERS
        self.expanded.append(ids)
        return {k: c for k, c in self.data.items() if c.document_id in ids}


def test_first_three_distinct_authorized_parents_expand_and_lower_hits_compete():
    intro = "Archive index. " * 16
    a, b, c, d = [
        chunks(name, intro + ending)
        for name, ending in (
            ("a", "Route the ferry to the eastern dock."),
            ("b", "Backup retention is seven days."),
            ("c", "Sign each entry before leaving."),
            ("d", "An unreturned fourth-document secret."),
        )
    ]
    store = Store([a, b, c, d])
    forged = hit(a[0]).model_copy(update={"document_id": "dsid_forged"})
    hits = [forged, hit(a[0]), hit(a[1]), hit(b[0]), hit(c[0]), hit(d[0])]

    def relevance(q, texts):
        assert q == "What is the retention period?"
        assert any("Title d" in s for s in texts)
        assert not any("fourth-document secret" in s or "forged" in s for s in texts)
        return [float("seven days" in s) for s in texts]

    result = select_hybrid_passages(
        "What is the retention period?", hits, store, FILTERS, 44, score=relevance
    )
    assert (
        store.expanded
        == [result.expanded_document_ids]
        == [["dsid_a", "dsid_b", "dsid_c"]]
    )
    passages = result.passages
    assert "seven days" in next(iter(passages.values())).text
    assert sum(len(p.text) for p in passages.values()) <= 44
    assert next(iter(passages.values())).chunk.chunk_id not in {
        h.chunk_id for h in hits
    }


@pytest.mark.parametrize("overlap", [0, 9])
def test_selected_window_across_chunks_maps_to_exact_unicode_offsets(overlap):
    text = "서문 🌿 each backup must be verified before restarting the node."
    all_chunks = chunks("source", text, size=21, overlap=overlap)
    store = Store([all_chunks])
    result = select_hybrid_passages(
        "Which step?", [hit(all_chunks[0])], store, FILTERS, 100
    )
    assert result.candidate_windows == 1
    positions = []
    for label in result.passages:
        citation = resolve_citation(PassageRef(label), result.passages, store.data)
        assert (
            citation
            and text[citation.start_offset : citation.end_offset] == citation.quote
        )
        positions.extend(range(citation.start_offset, citation.end_offset))
    assert positions == sorted(set(positions))
    assert all(i in positions for i, char in enumerate(text) if not char.isspace())


def test_disjoint_lower_ranked_chunks_cannot_create_a_window_across_a_gap():
    leaders = [chunks(name, "Notes.") for name in ["a", "b", "c"]]
    lower = chunks(
        "lower",
        "First block. " + "private middle. " * 25 + "Last block.",
        size=24,
        overlap=0,
    )
    observed = []

    def score(_q, texts):
        observed.extend(texts)
        return [0.0] * len(texts)

    store = Store([*leaders, lower])
    seeds = [*(hit(group[0]) for group in leaders), hit(lower[0]), hit(lower[-1])]
    select_hybrid_passages("Blocks?", seeds, store, FILTERS, 6000, score=score)
    assert not any("First block" in s and "Last block" in s for s in observed)
    assert any("First block" in s for s in observed) and any(
        "Last block" in s for s in observed
    )


def test_reauthorizes_selected_parent_text_after_reranking():
    source = chunks(
        "late",
        "Public introduction.\n" + "Meeting notes. " * 12 + "Decision goes here.",
    )
    store = Store([source])

    def revoke(_q, texts):
        store.data.clear()
        return [1.0] * len(texts)

    with pytest.raises(EvidenceChangedDuringRanking):
        select_hybrid_passages(
            "Decision?", [hit(source[0])], store, FILTERS, 6000, score=revoke
        )


def test_cross_encoder_restores_input_order_after_length_batching(monkeypatch):
    batches = []

    class Tokenizer:
        def encode_batch(self, pairs):
            batches.append(pairs)
            return [SimpleNamespace(ids=[len(s)]) for _, s in pairs]

    class Session:
        def get_inputs(self):
            return [SimpleNamespace(name="input_ids")]

        def run(self, _outputs, inputs):
            return [inputs["input_ids"].astype(np.float32)]

    monkeypatch.setattr(reranking, "_load", lambda: (Tokenizer(), Session()))
    texts = ["x" * n for n in range(19, 0, -1)]
    assert reranking.score_passages("question", texts) == [len(s) for s in texts]
    assert [len(b) for b in batches] == [16, 3] and all(
        q == "question" for b in batches for q, _ in b
    )


@pytest.mark.skipif(
    os.getenv("RAG_TEST_REAL_RERANKER") != "1", reason="requires cached cross-encoder"
)
def test_real_reranker_places_relevant_policy_before_unrelated_passage():
    scores = reranking.score_passages(
        "How long must we keep expense receipts?",
        [
            "The ferry to the eastern dock leaves at sunrise.",
            "The expense policy requires retaining all receipts for seven years.",
        ],
    )
    assert scores[1] > scores[0]


def test_model_cache_error_is_safe_to_report_and_empty_candidates_need_no_model(
    monkeypatch,
):
    def missing():
        raise OSError("private path")

    monkeypatch.setattr(reranking, "_load", missing)
    assert reranking.score_passages("Question", []) == []
    with pytest.raises(reranking.RerankingUnavailable, match="cache") as exc:
        reranking.score_passages("Question", ["A.", "B."])
    assert "private path" not in str(exc.value)


def test_linked_context_reads_neighbor_and_exact_reference_once():
    from enterprise_agent.ingestion.chunking import chunk_document
    from enterprise_agent.models import (
        ChunkSettings,
        Document,
        EvidenceChunk,
        SearchFilter,
        SearchHit,
    )
    from enterprise_agent.retrieval.linked import select_linked_passages

    docs = {}
    for did, text in (
        (
            "dsid_a",
            "# Recovery\nStart recovery using OPS-123.\nThe deadline is Friday.",
        ),
        (
            "dsid_b",
            "# Procedure\nFriday recovery requires approval from the service owner.",
        ),
    ):
        doc = Document(
            document_id=did,
            source_type="jira",
            source_path=did,
            title=did,
            content=text,
        )
        for c in chunk_document(
            doc, ChunkSettings(size=42, overlap=4, strategy="structure")
        ):
            docs[c.chunk_id] = EvidenceChunk(
                **c.model_dump(), source_type="jira", source_path=did, title=did
            )

    class Store:
        def load_document_evidence(self, ids, filters):
            return {k: v for k, v in docs.items() if v.document_id in ids}

        def load_evidence(self, ids, filters):
            return {k: docs[k] for k in ids}

    first = next(c for c in docs.values() if "OPS-123" in c.content)
    hit = SearchHit(
        **first.model_dump(),
        metadata={},
        rank=1,
        score=1,
        component_ranks={"keyword": 1},
    )
    calls = []

    def follow(ref, filters):
        calls.append(ref)
        return "dsid_b"

    result = select_linked_passages(
        "When and who approves recovery?",
        [hit],
        Store(),
        SearchFilter(),
        1000,
        follow=follow,
        score=lambda q, spans: [1.0] * len(spans),
    )
    assert calls == ["OPS-123"] and result.expanded_document_ids == ["dsid_a", "dsid_b"]
    assert any("approval" in p.text for p in result.passages.values())
    assert all(
        p.chunk.content[p.chunk_offset : p.chunk_offset + len(p.text)] == p.text
        for p in result.passages.values()
    )


def test_table_column_labels_share_the_original_source_coordinates():
    from enterprise_agent.retrieval.linked import table_headers
    from enterprise_agent.retrieval.passages import _sections

    for sep in ("\n", r"\n"):
        text = sep.join(
            [
                "# Fees",
                "| Product | Price |",
                "| --- | --- |",
                "| Pro | 35 |",
                "",
                "Unrelated | prose",
            ]
        )
        section = next(_sections(chunks("fees", text, size=43, overlap=5)))
        [(start, end, header)] = list(table_headers(section))
        assert text[start:end].startswith("| Pro | 35 |")
        assert section.text[header.start : header.end] == "| Product | Price |"


def test_reread_finds_duration_outside_the_seed_and_rechecks_access():
    from enterprise_agent.retrieval.linked import select_linked_passages

    intro = "For the snapshot restore time, consult the restoration procedure.\n" * 15
    source = intro + "Service is typically restored within 40 minutes."
    allowed = chunks("allowed", source, size=100, overlap=12)
    hidden = chunks("hidden", "Secret record: restoration takes 5 minutes.")
    store = Store([allowed, hidden])
    question = "What is the typical restore time for a snapshot?"

    def score(q, texts):
        assert q == question and all("Secret record" not in t for t in texts)
        return [4.0 if "40 minutes" in t else 1.0 for t in texts]

    def select(reread):
        return select_linked_passages(
            question,
            [hit(allowed[0])],
            store,
            FILTERS,
            1600,
            reread=reread,
            score=score,
        )

    baseline, after = select(False), select(True)
    assert "40 minutes" not in " ".join(p.text for p in baseline.passages.values())
    assert any("40 minutes" in p.text for p in after.passages.values())
    assert after.reread_facets == ("duration",)
    assert (
        after.expanded_document_ids
        == baseline.expanded_document_ids
        == ["dsid_allowed"]
    )
    assert after.link_queries == baseline.link_queries == 0
    for label in after.passages:
        citation = resolve_citation(PassageRef(label), after.passages, store.data)
        assert source[citation.start_offset : citation.end_offset] == citation.quote
    actual = store.load_evidence
    store.load_evidence = lambda ids, filters: {
        k: v for k, v in actual(ids, filters).items() if "40 minutes" not in v.content
    }
    with pytest.raises(EvidenceChangedDuringRanking):
        select(True)


@pytest.mark.parametrize("sep", ["\n", r"\n"])
def test_reread_returns_a_table_row_and_its_header_once(sep):
    from enterprise_agent.retrieval.linked import table_headers
    from enterprise_agent.retrieval.passages import _sections
    from enterprise_agent.retrieval.reread import reread_passages
    from enterprise_agent.validation.citations import Passage

    header, row = "| Plan | Limit |", "| Premium | 72 |"
    text = sep.join([header, "| --- | --- |", "| Basic | 12 |", row])
    group = chunks("price", text, size=200)
    doc = group[0].document_id
    section = next(_sections(group))
    original = {"E1.1": Passage("E1.1", group[0], header, 0)}

    def select(initial, budget):
        return reread_passages(
            "Which value is in the Premium row of the table?",
            initial,
            {doc: [section]},
            {doc: list(table_headers(section))},
            budget,
            lambda q, texts: [3.0 if "Premium" in t else -1.0 for t in texts],
        )

    result, facets, count = select(original, 400)
    assert count == 2 and facets == ("table",)
    assert [p.text for p in result.values()] == [header, row]
    assert select(result, 400)[:2] == (result, ())
    assert select(original, 20)[:2] == (original, ())


def test_reread_keeps_covered_duration_and_adjacent_decision_with_exact_offsets():
    from enterprise_agent.retrieval.passages import _sections
    from enterprise_agent.retrieval.reread import reread_passages
    from enterprise_agent.validation.citations import Passage

    time = "Wait for 10 minutes."
    action = "We will expand the pilot."
    condition = "Only when errors remain below the limit."
    text = f"{time}\n\n{action}\n{condition}"
    group = chunks("plan", text, size=200)
    doc = group[0].document_id
    base = {"E1.1": Passage("E1.1", group[0], time, 0)}
    sections = {doc: list(_sections(group))}
    result, facets, _ = reread_passages(
        "How long do we wait and under what condition do we expand?",
        base,
        sections,
        {},
        400,
        lambda q, texts: [2.0] * len(texts),
    )
    assert facets == ("condition",)
    assert result["E1.1"] == base["E1.1"]
    assert [p.text for p in result.values()] == [time, action + "\n" + condition]
    assert sum(len(p.text) for p in result.values()) <= 400
    assert reread_passages(
        "Who owns this project?",
        base,
        sections,
        {},
        400,
        lambda *_: pytest.fail("unrequested reranking"),
    ) == (base, (), 0)


def test_reread_flag_is_available_through_the_answer_contract_and_cli():
    from pydantic import ValidationError

    from enterprise_agent.cli import parser, read_query
    from enterprise_agent.generation.contracts import AnswerRequest

    args = parser().parse_args(
        [
            "answer",
            "What time window?",
            "--method",
            "linked-phrase",
            "--rrf-constant",
            "10",
            "--reread",
        ]
    )
    assert read_query(args, AnswerRequest).reread
    assert not AnswerRequest(question="Who owns it?", method="linked-phrase").reread
    with pytest.raises(ValidationError, match="linked retrieval method"):
        AnswerRequest(question="Who owns it?", method="keyword", reread=True)


def test_global_followup_preserves_a_confirmed_local_quote(monkeypatch):
    from enterprise_agent.generation.facets import Fact, FactMap
    from enterprise_agent.retrieval import linked
    from enterprise_agent.retrieval.corpus import CorpusKeyword
    from enterprise_agent.retrieval.passages import RankedContext
    from enterprise_agent.validation.citations import Passage

    def record(label, doc, text):
        return Passage(label, chunks(doc, text)[0], text, 0)

    other = record("E1.1", "early", "Prior background record.")
    local = record("E2.1", "time", "Restore within 15 minutes.")
    new = record("E1.1", "ticket", "Only after approval.")
    initial = RankedContext(
        {p.label: p for p in [other, local]},
        ["dsid_early", "dsid_time"],
        2,
        reread_facets=("duration",),
        reread_candidates=3,
    )
    mapping = FactMap(
        facts=[Fact(aspect="duration", label=local.label, quote=local.text)],
        missing=["approval"],
    )
    monkeypatch.setattr(CorpusKeyword, "search", lambda *args: [])
    monkeypatch.setattr(
        linked,
        "select_linked_passages",
        lambda *args, **kwargs: RankedContext({new.label: new}, ["dsid_ticket"], 1),
    )
    result, queries = linked.add_missing_context(
        "How long, and whose approval?", mapping, initial, None, FILTERS, 50
    )
    assert queries == 1 and result.reread_facets == ("duration",)
    assert [p.text for p in result.passages.values()] == [local.text, new.text]


def test_duration_reread_checks_the_requested_subject_and_skips_owner_questions():
    from enterprise_agent.retrieval.passages import _sections
    from enterprise_agent.retrieval.reread import reread_passages

    text = "Backups are retained for 7 days.\nAudit logs are kept for 90 days."
    mixed = [
        c.model_copy(
            update={"title": "Security review of audit logs and backup storage"}
        )
        for c in chunks("terms", text, size=200)
    ]
    documents = {"dsid_terms": list(_sections(mixed))}

    def score(question, texts):
        assert len(texts) == 1 and "Audit logs" in texts[0]
        return [2.0]

    result, facets, _ = reread_passages(
        "What is the minimum audit log retention period?",
        {},
        documents,
        {},
        1000,
        score,
    )
    assert [p.text for p in result.values()] == ["Audit logs are kept for 90 days."]
    assert facets == ("duration",)
    assert reread_passages(
        "Who signs off on latency regressions?",
        {},
        documents,
        {},
        1000,
        lambda *_: pytest.fail("question asks for an owner"),
    ) == ({}, (), 0)
