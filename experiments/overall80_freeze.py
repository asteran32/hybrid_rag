"""Record a configuration chosen exclusively on the development questions."""

import argparse
import hashlib
import subprocess
from statistics import mean

from overall80_development import HERE, OUT, dev_questions, read

from enterprise_agent.evaluation.runner import write_report


def choose(arms):
    eligible = {r["question_id"] for r in dev_questions()}
    holdout = HERE / "overall80-holdout100.json"
    if eligible.intersection(read(holdout)):
        raise ValueError("development and holdout sets overlap")
    metrics = {}
    for arm in arms:
        scored = read(OUT / f"{arm}-30-scores.json")
        if {r["question_id"] for r in scored["questions"]} != eligible:
            raise ValueError("selection expects only the fixed development cases")
        summary = scored["summary"]
        cases = [read(OUT / arm / f"{qid}.json") for qid in eligible]
        live_times = [
            case["seconds"] for case in cases if not case.get("cached_only", False)
        ]
        metrics[arm] = {
            "overall": summary["combined_correctness_completeness_score"],
            "correctness": summary["average_correctness_pct"],
            "completeness": summary["average_completeness_pct"],
            "document_recall": summary["average_recall_pct"],
            "invalid_extra_docs": summary["average_invalid_extra_docs"],
            "mean_seconds": round(mean(live_times), 2) if live_times else None,
            "live_timing_count": len(live_times),
        }
    winner = min(
        arms,
        key=lambda arm: (
            -metrics[arm]["overall"],
            metrics[arm]["invalid_extra_docs"],
            metrics[arm]["mean_seconds"]
            if metrics[arm]["mean_seconds"] is not None
            else float("inf"),
            arm,
        ),
    )
    root = HERE.parent
    pipeline_files = sorted((root / "src/enterprise_agent").rglob("*.py")) + [
        HERE / "overall80_run.py"
    ]
    digest = hashlib.sha256()
    for path in pipeline_files:
        digest.update(
            str(path.relative_to(root)).encode() + b"\0" + path.read_bytes() + b"\0"
        )
    path = HERE / "overall80-selection.json"
    freeze = {
        "candidate": winner,
        "control": "full-control",
        "configuration": read(OUT / winner / "config.json"),
        "development_metrics": metrics,
        "development_question_count": len(eligible),
        "holdout_count": len(read(holdout)),
        "holdout_sha256": hashlib.sha256(holdout.read_bytes()).hexdigest(),
        "pipeline_sha256": digest.hexdigest(),
        "code_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip(),
    }
    if path.exists():
        old = read(path)
        if any(
            old[k] != freeze[k]
            for k in (
                "candidate",
                "configuration",
                "holdout_sha256",
                "pipeline_sha256",
                "development_metrics",
            )
        ):
            raise ValueError(
                "an existing freeze describes a different pipeline or development result"
            )
    else:
        write_report(path, freeze)
    print(winner, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "arms",
        nargs="+",
        choices=("linked-10", "mapped-10", "linked-20", "linked-6k", "linked-phrase"),
    )
    choose(parser.parse_args().arms)
