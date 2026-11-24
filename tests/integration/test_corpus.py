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
