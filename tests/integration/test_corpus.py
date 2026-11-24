import json

import numpy as np
import pytest

from enterprise_agent.storage.corpus import (
    bm25_scores,
    build_corpus,
    read_source,
    terms,
)

pytestmark = pytest.mark.integration


def test_snapshot_indexes_all_sources_and_resumes(db, tmp_path, monkeypatch):
    from enterprise_agent.storage import corpus

    monkeypatch.setattr(corpus, "BLOCK", 1)
    base = tmp_path / "generated_data"
    root = base / "sources"
    (root / "slack").mkdir(parents=True)
    (root / "gmail").mkdir()
    manifest = {"dsid_a": "slack/a.json", "dsid_b": "gmail/b.json"}
    (base / "uuid_index.json").write_text(json.dumps(manifest))
    record = {
        "dataset_doc_uuid": "dsid_a",
        "title": "PLAT-123 service",
        "body": "Restoration needs a snapshot.",
    }
    (root / "slack/a.json").write_text(json.dumps(record))
    with pytest.raises(FileNotFoundError):
        build_corpus(db, tmp_path)
    assert db.execute("SELECT next_row FROM corpus_build").fetchone()["next_row"] == 1
    (root / "gmail/b.json").write_text(
        json.dumps(
            {
                **record,
                "dataset_doc_uuid": "dsid_b",
                "title": "Operations",
                "body": "Lunch orders",
            }
        )
    )
    stats = build_corpus(db, tmp_path)
    assert stats["build"]["complete"] and stats["build"]["size"] == 2
    assert build_corpus(db, tmp_path) == stats
    lengths = np.array(
        [
            r["length"]
            for r in db.execute("SELECT length FROM corpus_docs ORDER BY row_id")
        ]
    )
    scores = bm25_scores(db, "PLAT-123 restoration", lengths)
    assert scores[0] > 0 and scores[1] == 0
    assert set(terms("PLAT-123")) == {"plat-123", "plat", "123"}
    with pytest.raises(ValueError):
        read_source(root, "../secret", "dsid_a")


def test_dense_snapshot_and_authorized_source_recheck(db, tmp_path, embedder):
    from enterprise_agent.models import AnswerScope, ChunkSettings, SearchFilter
    from enterprise_agent.retrieval.passages import EvidenceChangedDuringRanking
    from enterprise_agent.storage.corpus_search import CorpusStore
    from enterprise_agent.storage.corpus_vectors import (
        CorpusDense,
        build_vectors,
        vectors,
    )

    root = tmp_path / "generated_data"
    ids = {}
    for name, body in (
        ("slack", "recovery costs 10 dollars"),
        ("jira", "recovery costs 50 dollars"),
    ):
        did = "dsid_" + name
        rel = name + "/record.json"
        f = root / "sources" / rel
        f.parent.mkdir(parents=True)
        f.write_text(
            json.dumps(
                {
                    "dataset_doc_uuid": did,
                    "title": "Recovery",
                    "body": body,
                    "team": "ops",
                }
            )
        )
        ids[did] = rel
    (root / "uuid_index.json").write_text(json.dumps(ids))
    build_corpus(db, tmp_path)
    settings = ChunkSettings(strategy="structure")
    state = build_vectors(db, tmp_path, embedder, settings, batch_docs=1)
    assert state["ready"] and state["children"] == 2
    assert build_vectors(db, tmp_path, embedder, settings) == state
    store = CorpusStore(db, tmp_path, settings)
    scope = SearchFilter(
        scope=AnswerScope(source_types=("jira",)), metadata={"team": "ops"}
    )
    assert len(store.lexical("recovery", 10, scope)) == 1
    assert not store.lexical(
        "recovery", 5, SearchFilter(scope=AnswerScope(source_types=()))
    )
    assert not store.lexical(
        "recovery", 5, scope.model_copy(update={"metadata": {"team": "sales"}})
    )
    dense = CorpusDense(store, embedder)
    hits = dense.candidates(vectors(embedder, ["recovery"]), 10, scope)
    assert len(hits) == 1 and hits[0]["position"] == 0
    chunks = store.load_document_evidence(list(ids), scope)
    assert {c.document_id for c in chunks.values()} == {"dsid_jira"}
    path = root / "sources" / ids["dsid_jira"]
    path.write_text(path.read_text().replace("50 dollars", "99 dollars"))
    with pytest.raises(EvidenceChangedDuringRanking):
        store.load_evidence(list(chunks), scope)


def test_record_keys_and_source_links_are_scoped_and_unambiguous(db, tmp_path):
    from enterprise_agent.models import AnswerScope, ChunkSettings, SearchFilter
    from enterprise_agent.retrieval.linked import resolve_reference
    from enterprise_agent.storage.corpus_links import build_links, references
    from enterprise_agent.storage.corpus_search import CorpusStore

    root = tmp_path / "generated_data"
    docs = {}
    for s, name, ref in (
        ("jira", "a", "INC-27"),
        ("jira", "b", "INC-29"),
        ("linear", "c", "INC-29"),
    ):
        did = "dsid_" + name
        docs[did] = s + "/" + name + ".json"
        path = root / "sources" / docs[did]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "dataset_doc_uuid": did,
                    "title": "Restore backups",
                    "key": ref,
                    "body": "A restore needs two copies.",
                    "dataset_noise_document": True,
                }
            )
        )
    (root / "uuid_index.json").write_text(json.dumps(docs))
    build_corpus(db, tmp_path)
    assert build_links(db, tmp_path)["ready"]
    store = CorpusStore(db, tmp_path, ChunkSettings())
    filters = SearchFilter(scope=AnswerScope(source_types=("jira", "linear")))
    assert resolve_reference(store, "INC-27", filters) == "dsid_a"
    assert resolve_reference(store, "INC-29", filters) is None
    assert (
        resolve_reference(store, "INC-27", SearchFilter(source_type="linear")) is None
    )
    assert (
        resolve_reference(store, "INC-29", SearchFilter(source_type="linear"))
        == "dsid_c"
    )
    assert "INC-27" in list(references("see the case", {"linked_jira": ["INC-27"]}))
    denied = filters.model_copy(update={"metadata": {"dataset_noise_document": True}})
    assert not store.lexical("restore", 20, denied)
