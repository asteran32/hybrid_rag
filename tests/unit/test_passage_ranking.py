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
