"""Compare the two local verifiers on identical saved model drafts and source text."""

from collections import Counter
from statistics import mean

from overall80_development import (
    BENCH,
    HERE,
    OUT,
    PRIOR,
    dev_questions,
    frozen_passages,
    read,
)
from overall80_score import cached_verdict

from enterprise_agent.evaluation.runner import write_report
from enterprise_agent.generation.contracts import Generation
from enterprise_agent.generation.recovery import VerificationAudit
from enterprise_agent.generation.service import answer_from_passages
from enterprise_agent.models import SearchFilter
from enterprise_agent.validation.entailment import classify_local


def compare(row, names, arm):
    qid = row["question_id"]
    frozen = read(OUT / arm / f"{qid}.json")
    selected = (
        read(OUT / "dev-contexts" / f"{qid}.json")["spans"]
        if arm == "facets-spans" and row["expected_doc_ids"]
        else read(PRIOR / f"{qid}.json")["selected_passages"]
    )
    passages, store = frozen_passages(selected, names)
    generation = Generation.model_validate(frozen["audit"]["generation"])
    scores = {}

    def classify(pairs):
        missing = list(dict.fromkeys(pair for pair in pairs if pair not in scores))
        if missing:
            scores.update(zip(missing, classify_local(missing), strict=True))
        return [scores[p] for p in pairs]

    result = {"id": qid}
    answers = []
    for label, improved in (("baseline", False), ("preserve_facts", True)):
        audit = VerificationAudit()
        answer = answer_from_passages(
            row["question"],
            passages,
            SearchFilter(),
            store,
            lambda *_: generation,
            classify,
            audit=audit,
            include_titles=True,
            preserve_facts=improved,
        )
        verdict = cached_verdict(row, frozen["document_ids"], answer.answer)
        result[label] = {
            "claims": len(answer.claims),
            "status": answer.status,
            "recovered_parents": audit.locally_recovered,
            "conflicts": len(answer.conflicts),
            "official": None
            if verdict is None
            else {
                "correct": verdict["answer_correct"],
                "completeness_pct": verdict["completeness_pct"],
            },
        }
        answers.append(answer.answer)
    result["changed"] = answers[0] != answers[1]
    if result["changed"]:
        result["answers"] = {"baseline": answers[0], "preserve_facts": answers[1]}
    return result


def summarize(rows, label):
    records = [r[label] for r in rows]
    judged = [r["official"] for r in records if r["official"] is not None]
    return {
        "statuses": dict(Counter(r["status"] for r in records)),
        "claims": sum(r["claims"] for r in records),
        "recovered_parents": sum(len(r["recovered_parents"]) for r in records),
        "official_cache_hits": len(judged),
        "official_overall": round(
            mean(r["correct"] * r["completeness_pct"] for r in judged), 2
        )
        if len(judged) == len(records)
        else None,
    }


if __name__ == "__main__":
    names = read(BENCH / "generated_data/uuid_index.json")
    output = {}
    for arm in ("facets-spans", "facets-current"):
        rows = []
        for row in dev_questions():
            result = compare(row, names, arm)
            rows.append(result)
            print(arm, result["id"], result["changed"], flush=True)
        output[arm] = {
            "baseline": summarize(rows, "baseline"),
            "preserve_facts": summarize(rows, "preserve_facts"),
            "changed": sum(r["changed"] for r in rows),
            "cases": rows,
        }
    write_report(HERE / "priority2-verifier-dev.json", output)
