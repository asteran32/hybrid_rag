"""Freeze proportional, reproducible question IDs using only IDs and strata."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def split(cases, development, size=100):
    groups = defaultdict(list)
    for q in cases:
        if q["question_id"] not in development:
            groups[q["question_type"]].append(q["question_id"])
    total = sum(map(len, groups.values()))
    counts = {k: len(v) * size // total for k, v in groups.items()}
    rest = sorted(groups, key=lambda k: (-(len(groups[k]) * size % total), k))
    for k in rest[: size - sum(counts.values())]:
        counts[k] += 1

    def seeded(qid):
        return hashlib.sha256(("overall80-holdout-v1/" + qid).encode()).digest()

    return sorted(
        qid
        for k, group in groups.items()
        for qid in sorted(group, key=seeded)[: counts[k]]
    )


if __name__ == "__main__":
    cases = map(
        json.loads,
        (HERE.parent / "EnterpriseRAG-Bench/questions.jsonl").read_text().splitlines(),
    )
    development = {
        r["question_id"]
        for r in json.loads((HERE / "phase4-openai-pilot30-summary.json").read_text())[
            "questions"
        ]
    }
    ids = split(cases, development)
    assert len(ids) == len(set(ids)) == 100 and development.isdisjoint(ids)
    path = HERE / "overall80-holdout100.json"
    encoded = json.dumps(ids, indent=2) + "\n"
    if path.exists() and path.read_text() != encoded:
        raise ValueError("existing holdout differs from this dataset or pilot")
    path.write_text(encoded)
