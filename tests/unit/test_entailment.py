import os
from types import SimpleNamespace

import numpy as np
import pytest

from enterprise_agent.validation import entailment


def test_local_verifier_batches_pairs_and_reads_labels_from_model_configuration(
    monkeypatch,
):
    batches = []

    class Tokenizer:
        def encode_batch(self, pairs):
            batches.append(pairs)
            return [
                SimpleNamespace(ids=[1, 2, 3], attention_mask=[1, 1, 1]) for _ in pairs
            ]

    class Session:
        def get_inputs(self):
            return [
                SimpleNamespace(name="input_ids"),
                SimpleNamespace(name="attention_mask"),
            ]

        def run(self, outputs, inputs):
            assert set(inputs) == {"input_ids", "attention_mask"}
            assert inputs["input_ids"].dtype == np.int64
            return [np.tile([0.0, 3.0, -2.0], (len(inputs["input_ids"]), 1))]

    monkeypatch.setattr(
        entailment,
        "_load",
        lambda: (Tokenizer(), Session(), {"entailment": 1, "contradiction": 2}),
    )
    pairs = [(f"source {n}", f"claim {n}") for n in range(9)]
    results = entailment.classify_local(pairs)
    assert batches == [pairs[:8], pairs[8:]]
    assert len(results) == 9 and all(
        r.entailment > 0.94 and r.contradiction < 0.01 for r in results
    )


def test_unavailable_verifier_surfaces_an_operational_error(monkeypatch):
    def missing():
        raise OSError("private filesystem detail")

    monkeypatch.setattr(entailment, "_load", missing)
    with pytest.raises(entailment.VerificationUnavailable, match="cache") as exc:
        entailment.classify_local([("a", "b")])
    assert "private filesystem detail" not in str(exc.value)


@pytest.mark.skipif(
    os.getenv("RAG_TEST_REAL_VERIFIER") != "1", reason="requires cached NLI weights"
)
def test_real_verifier_keeps_conditional_duration_in_mixed_batches():
    source = (
        "Escalation: Rollback guarantees + upgrade support coverage for Redwood Private "
        "(Cascade Financial Group). - With pre-upgrade snapshots in place, service "
        "restoration is typically on the order of tens of minutes."
    )
    truth = source.split(". - ")[1]
    statements = [
        truth,
        truth.replace("tens of minutes", "several days"),
        "Restoration is guaranteed in tens of minutes even without pre-upgrade snapshots.",
    ]
    targets = [(source, s) for s in statements]
    for neighbors in (
        [],
        [("The ferry arrives at noon.", "The ferry arrives.")] * 6,
        [(source * 3, statements[1])] * 3,
    ):
        scores = entailment.classify_local(neighbors + targets)[-3:]
        assert [s.entailment > 0.50 for s in scores] == [True, False, False]


def test_variable_length_pairs_return_scores_in_original_order(monkeypatch):
    class Tokenizer:
        def encode_batch(self, pairs):
            return [
                SimpleNamespace(ids=[int(idx)], attention_mask=[1]) for _, idx in pairs
            ]

    class Session:
        def get_inputs(self):
            return [SimpleNamespace(name="input_ids")]

        def run(self, outputs, inputs):
            value = inputs["input_ids"][:, 0]
            return [np.stack([value, value * 0, value * 0], axis=1)]

    monkeypatch.setattr(
        entailment,
        "_load",
        lambda: (Tokenizer(), Session(), {"entailment": 0, "contradiction": 1}),
    )
    pairs = [("long " * 100, "1"), ("tiny", "3"), ("medium sized", "2")]
    probabilities = [s.entailment for s in entailment.classify_local(pairs)]
    assert probabilities[0] < probabilities[2] < probabilities[1]
