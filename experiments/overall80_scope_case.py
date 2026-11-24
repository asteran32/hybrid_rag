"""Replay the historically rejected routing-fields claim without changing its wording."""

import os

from overall80_calls import cached_chat
from overall80_development import BENCH, MODEL, OUT, chunks_for, dev_questions, read

from enterprise_agent.evaluation.runner import write_report
from enterprise_agent.generation.contracts import AnswerDraft, DraftConflict
from enterprise_agent.generation.scope_review import (
    Votes,
    accept_votes,
    candidates,
    compatibility_judge,
)
from enterprise_agent.storage.corpus import read_source
from enterprise_agent.validation.citations import Passage
from enterprise_agent.validation.support import ClaimCheck


def run():
    os.environ.update(ANSWER_PROVIDER="openai", ANSWER_MODEL=MODEL)
    qid = "qst_0051"
    row = read(OUT / "current" / f"{qid}.json")
    question = next(q["question"] for q in dev_questions() if q["question_id"] == qid)
    names = read(BENCH / "generated_data/uuid_index.json")
    sources = {}
    for did in {r["document_id"] for r in row["selected_passages"].values()}:
        doc, _ = read_source(
            (BENCH / "generated_data/sources").resolve(), names[did], did
        )
        sources.update((c.chunk_id, c) for c in chunks_for(doc))
    passages = {}
    for label, p in row["selected_passages"].items():
        chunk = sources[p["chunk_id"]]
        offset = p["start_offset"] - chunk.start_offset
        assert chunk.content[offset : offset + len(p["text"])] == p["text"]
        passages[label] = Passage(label, chunk, p["text"], offset)
    original = AnswerDraft.model_validate(row["audit"]["generation"]["outcome"])
    checks = list(map(ClaimCheck.model_validate, row["audit"]["checks"]))
    pairs = [
        DraftConflict(left=c.support[0], right=r)
        for c in checks
        for r in c.counterevidence
    ]
    reviewed = original.model_copy(update={"conflicts": pairs})
    cases = candidates(reviewed, original, passages, checks, question)
    with cached_chat(OUT / "answer-calls"):
        votes, info = compatibility_judge(question, cases)
    if not isinstance(votes, Votes):
        raise TypeError("scope adjudication failed")
    revised, resolved = accept_votes(reviewed, cases, votes)
    result = {
        "id": qid,
        "model": info.model,
        "initial_conflicts": len(pairs),
        "remaining_conflicts": len(revised.conflicts),
        "resolved": resolved,
        "verdicts": votes.model_dump(),
        "initial_status": row["response"]["status"],
    }
    controls = [
        {
            "pair": 0,
            "claims": ["Ada is the sole Q4 payroll signer."],
            "left": "Payroll policy. The sole Q4 payroll signer is Ada.",
            "right": "Payroll policy. The sole Q4 payroll signer is Ben.",
        },
        {
            "pair": 1,
            "claims": ["The current vault retention is 30 days."],
            "left": "Prior version. Vault retention is 30 days in 2024.",
            "right": "Current version. Vault retention is 90 days in 2026.",
            "requires_current": True,
        },
        {
            "pair": 2,
            "claims": ["The invoice exporter emits the account ID."],
            "left": "Billing exporter. The exporter emits the account ID.",
            "right": "Payroll reader. The reader takes the employee ID as input.",
        },
    ]
    with cached_chat(OUT / "answer-calls"):
        control_votes, _ = compatibility_judge(
            "What are the current operating requirements?", controls
        )
    controls_draft = original.model_copy(
        update={
            "conflicts": [
                DraftConflict(left=f"E{i + 1}.1", right=f"E{i + 4}.1") for i in range(3)
            ]
        }
    )
    if not isinstance(control_votes, Votes):
        raise TypeError("scope control adjudication failed")
    _, removed = accept_votes(controls_draft, controls, control_votes)
    result["controls"] = {
        "resolved": removed,
        "expected_resolved": [2],
        "verdicts": control_votes.model_dump(),
    }
    write_report(OUT / "scope-routing-replay.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    run()
