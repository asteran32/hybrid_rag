import os
from types import SimpleNamespace

import numpy as np
import pytest

from enterprise_agent import embeddings
from enterprise_agent.embeddings import (
    DEFAULT_DIMENSIONS,
    DEFAULT_MODEL,
    DEFAULT_PROVIDER,
    DEFAULT_REVISION,
    MODEL2VEC_MODEL,
    MODEL2VEC_REVISION,
    QWEN3_MODEL,
    QWEN3_REVISION,
    ModelSpec,
    OpenAIEmbeddings,
    Qwen3Embeddings,
    checked_vectors,
    configured_embedder,
)
from enterprise_agent.models import SearchHit
from enterprise_agent.retrieval.fusion import reciprocal_rank_fusion
from enterprise_agent.retrieval.service import DenseRetriever


def hit(cid: str, doc: str = "dsid_x") -> SearchHit:
    return SearchHit(
        chunk_id=cid,
        document_id=doc,
        start_offset=0,
        end_offset=4,
        position=0,
        title=None,
        metadata={},
        content="test",
        source_type="gmail",
        source_path="gmail/test",
        rank=1,
        score=1,
        component_ranks={},
    )


def test_rrf_independent_ranks_deduplicated_and_ties():
    a, b, c = hit("a"), hit("b"), hit("c")
    ranked = reciprocal_rank_fusion(
        {"keyword": [a, b, b], "dense": [c, b]}, k=3, constant=6
    )
    assert [h.chunk_id for h in ranked] == ["b", "a", "c"]
    assert ranked[0].score == pytest.approx(2 / 8)
    assert ranked[0].component_ranks == {"keyword": 2, "dense": 2}
    assert a.rank == 1 and a.component_ranks == {}
    assert all(h.document_id == "dsid_x" for h in ranked)
    assert reciprocal_rank_fusion({}, 1) == []
    with pytest.raises(ValueError):
        reciprocal_rank_fusion({}, 1, -1)


@pytest.mark.parametrize("invalid", [[], [[0.1]], [[0, 0]], [[float("inf"), 1]]])
def test_invalid_embeddings(embedder, invalid):
    embedder.embed = lambda _: invalid
    with pytest.raises(ValueError):
        checked_vectors(embedder, ["a"])


def test_openai_adapter_orders_by_input_index(monkeypatch):
    pytest.importorskip("openai")
    monkeypatch.setenv("OPENAI_API_KEY", "unused-test-value")
    spec = ModelSpec(provider="openai", model="text-embedding-3-small", dimensions=2)
    adapter = OpenAIEmbeddings(spec)

    def create(**kwargs):
        assert kwargs == {"model": spec.model, "dimensions": 2, "input": ["a", "b"]}
        return SimpleNamespace(
            data=[
                SimpleNamespace(index=1, embedding=[1, 0]),
                SimpleNamespace(index=0, embedding=[0, 1]),
            ]
        )

    monkeypatch.setattr(adapter.client.embeddings, "create", create)
    assert checked_vectors(adapter, ["a", "b"]) == [[0, 1], [1, 0]]
    with pytest.raises(ValueError):
        ModelSpec(provider="openai", model=spec.model, dimensions=2000)


def test_corpus_fusion_preserves_lexical_prefix_and_default_equal_weights():
    from enterprise_agent.retrieval.corpus import document_score, fusion_options

    both = {"keyword": 8, "dense": 1}
    sparse = {"keyword": 1}
    dense = {"dense": 1}
    baseline = fusion_options(False)
    enhanced = fusion_options(True)
    assert document_score(sparse, **baseline) == document_score(dense, **baseline)
    assert document_score(both, **baseline) > document_score(sparse, **baseline)
    assert (
        document_score(sparse, **enhanced)
        > document_score({"keyword": 5}, **enhanced)
        > document_score(both, **enhanced)
        > document_score(dense, **enhanced)
    )


def test_phrase_evidence_uses_word_order_title_and_literal_identifiers():
    from enterprise_agent.retrieval.phrases import match_bonus

    weights = {("private", "deployment"): 3.5}
    assert match_bonus("", "deployment is private", weights, []) == 0
    assert match_bonus("", "a private deployment", weights, []) == 3.5
    assert match_bonus("Private Deployment", "", weights, []) == 7
    assert (
        match_bonus("", "Look for profiling.signals", weights, ["profiling.signals"])
        == 8
    )


def test_lexical_seed_score_does_not_depend_on_order_of_repetitions():
    from enterprise_agent.retrieval.corpus import overlap

    words = {"alpha", "beta", "gamma", "delta", "theta", "omega"}
    first = "alpha beta gamma delta theta omega alpha alpha alpha beta beta gamma"
    other = "omega theta delta gamma beta alpha omega omega omega theta theta delta"
    assert overlap(words, first) == overlap(words, other) == 6.72


def test_qwen3_spec_validation_and_query_instruction():
    spec = ModelSpec(
        provider="qwen3",
        model=QWEN3_MODEL,
        revision=QWEN3_REVISION,
        dimensions=512,
        passage_input="title_body",
    )
    assert spec.query("What is the retention window?").startswith("Instruct: ")
    assert spec.query("What is the retention window?").endswith(
        "\nQuery:What is the retention window?"
    )
    assert (
        ModelSpec(
            provider="model2vec",
            model=MODEL2VEC_MODEL,
            revision=MODEL2VEC_REVISION,
            dimensions=256,
        ).query("What is the retention window?")
        == "What is the retention window?"
    )
    with pytest.raises(ValueError, match="EMBEDDING_REVISION"):
        ModelSpec(provider="qwen3", model=QWEN3_MODEL, dimensions=1024)
    with pytest.raises(ValueError, match="at most 1024"):
        ModelSpec(
            provider="qwen3",
            model=QWEN3_MODEL,
            revision=QWEN3_REVISION,
            dimensions=2048,
        )


def test_configured_embedder_defaults_to_qwen3_and_keeps_model2vec(monkeypatch):
    for var in (
        "EMBEDDING_PROVIDER",
        "EMBEDDING_MODEL",
        "EMBEDDING_REVISION",
        "EMBEDDING_DIMENSIONS",
        "EMBEDDING_INPUT",
    ):
        monkeypatch.delenv(var, raising=False)
    seen = []

    def fake_qwen3(spec):
        seen.append(("qwen3", spec))
        return SimpleNamespace(spec=spec)

    def fake_local(spec):
        seen.append(("model2vec", spec))
        return SimpleNamespace(spec=spec)

    monkeypatch.setattr(embeddings, "Qwen3Embeddings", fake_qwen3)
    monkeypatch.setattr(embeddings, "LocalEmbeddings", fake_local)

    default_provider = configured_embedder(default_input="title_body")
    assert default_provider.spec == ModelSpec(
        provider=DEFAULT_PROVIDER,
        model=DEFAULT_MODEL,
        revision=DEFAULT_REVISION,
        dimensions=DEFAULT_DIMENSIONS,
        passage_input="title_body",
    )

    monkeypatch.setenv("EMBEDDING_DIMENSIONS", "512")
    mrl_provider = configured_embedder()
    assert mrl_provider.spec.provider == "qwen3"
    assert mrl_provider.spec.dimensions == 512

    monkeypatch.setenv("EMBEDDING_PROVIDER", "model2vec")
    monkeypatch.delenv("EMBEDDING_DIMENSIONS", raising=False)
    legacy_provider = configured_embedder()
    assert legacy_provider.spec == ModelSpec(
        provider="model2vec",
        model=MODEL2VEC_MODEL,
        revision=MODEL2VEC_REVISION,
        dimensions=256,
        passage_input="body",
    )


def test_qwen3_adapter_pools_last_token_truncates_mrl_and_normalizes(
    monkeypatch, tmp_path
):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("tokenizers")
    import onnxruntime as ort
    import tokenizers

    (tmp_path / "tokenizer.json").write_text("{}")
    (tmp_path / "model_int8.onnx").write_bytes(b"")
    monkeypatch.setenv("QWEN3_MODEL_DIR", str(tmp_path))

    class FakeTokenizer:
        def enable_truncation(self, max_length):
            self.max_length = max_length

        def encode(self, text):
            ids = [ord(ch) for ch in text] + [151643]
            return SimpleNamespace(ids=ids, attention_mask=[1] * len(ids))

    class FakeSession:
        def __init__(self, path, options, providers):
            self.calls = []

        def get_inputs(self):
            return [
                SimpleNamespace(
                    name="input_ids", shape=["b", "s"], type="tensor(int64)"
                ),
                SimpleNamespace(
                    name="attention_mask", shape=["b", "s"], type="tensor(int64)"
                ),
                SimpleNamespace(
                    name="position_ids", shape=["b", "s"], type="tensor(int64)"
                ),
                SimpleNamespace(
                    name="past_key_values.0.key",
                    shape=["b", 8, "p", 128],
                    type="tensor(float)",
                ),
                SimpleNamespace(
                    name="past_key_values.0.value",
                    shape=["b", 8, "p", 128],
                    type="tensor(float)",
                ),
            ]

        def get_outputs(self):
            return [
                SimpleNamespace(name="last_hidden_state", shape=["b", "s", 4]),
                SimpleNamespace(name="present.0.key", shape=["b", 8, "s", 128]),
            ]

        def run(self, output_names, inputs):
            assert output_names == ["last_hidden_state"]
            assert inputs["past_key_values.0.key"].shape == (1, 8, 0, 128)
            assert inputs["position_ids"].tolist() == [
                list(range(inputs["input_ids"].shape[1]))
            ]
            self.calls.append(inputs["input_ids"].tolist()[0])
            seq = inputs["input_ids"].shape[1]
            hidden = np.zeros((1, seq, 4), dtype=np.float32)
            # Last token carries [3, 4, 100, 200]; truncating to 2 dims yields [0.6, 0.8].
            hidden[0, -1, :] = [3.0, 4.0, 100.0, 200.0]
            return [hidden]

    monkeypatch.setattr(
        tokenizers.Tokenizer, "from_file", staticmethod(lambda _: FakeTokenizer())
    )
    monkeypatch.setattr(ort, "InferenceSession", FakeSession)

    spec = ModelSpec(
        provider="qwen3",
        model=QWEN3_MODEL,
        revision=QWEN3_REVISION,
        dimensions=2,
    )
    adapter = Qwen3Embeddings(spec)
    assert adapter.embed([]) == []
    vectors = checked_vectors(adapter, ["hi", "hello"])
    assert len(vectors) == 2
    assert vectors[0] == pytest.approx([0.6, 0.8])
    assert vectors[1] == pytest.approx([0.6, 0.8])


def test_dense_retriever_applies_qwen3_query_instruction():
    recorded = []

    class FakeQwen3:
        spec = ModelSpec(
            provider="qwen3",
            model=QWEN3_MODEL,
            revision=QWEN3_REVISION,
            dimensions=2,
        )

        def embed(self, texts: list[str]) -> list[list[float]]:
            recorded.extend(texts)
            return [[1.0, 0.0] for _ in texts]

    class FakeStore:
        def require_embeddings(self, key: str) -> None:
            pass

        def vector(self, vector, key, k, filters):
            return []

    DenseRetriever(FakeStore(), FakeQwen3()).search("rollback restore time", k=3)
    assert len(recorded) == 1
    assert recorded[0].startswith("Instruct: ")
    assert recorded[0].endswith("\nQuery:rollback restore time")


@pytest.mark.skipif(
    os.getenv("RAG_TEST_REAL_EMBEDDER") != "1",
    reason="set RAG_TEST_REAL_EMBEDDER=1 with cached Qwen3-Embedding ONNX weights",
)
def test_real_qwen3_embeddings_mrl_and_order_invariance():
    for dims in (1024, 512):
        spec = ModelSpec(
            provider="qwen3",
            model=QWEN3_MODEL,
            revision=QWEN3_REVISION,
            dimensions=dims,
        )
        adapter = Qwen3Embeddings(spec)
        queries = [
            spec.query("What is the capital of China?"),
            spec.query("Explain gravity"),
        ]
        docs = [
            "The capital of China is Beijing.",
            "Gravity is a force that attracts two bodies towards each other.",
        ]
        forward = np.asarray(checked_vectors(adapter, queries + docs))
        reversed_vecs = np.asarray(
            checked_vectors(adapter, list(reversed(queries + docs)))
        )[::-1]
        assert np.max(np.abs(forward - reversed_vecs)) == 0.0
        sims = forward[:2] @ forward[2:].T
        assert sims[0, 0] > sims[0, 1] + 0.25
        assert sims[1, 1] > sims[1, 0] + 0.25
