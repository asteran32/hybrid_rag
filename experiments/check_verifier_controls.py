"""Measure support, false accepts and batch sensitivity on labeled source/claim pairs."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from enterprise_agent.evaluation.runner import write_report
from enterprise_agent.validation import entailment
from enterprise_agent.validation.support import _anchors_match

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["development", "held_out"])
    parser.add_argument("graph", choices=["model", "model_quantized"])
    parser.add_argument("--fixed-padding", action="store_true")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases = json.loads((HERE / "verifier-controls.json").read_text())[args.split]
    runtime = entailment._load(f"onnx/{args.graph}.onnx")
    if args.fixed_padding:
        runtime[0].enable_padding(length=128, pad_id=runtime[0].token_to_id("[PAD]"))
    pairs = [
        (title + ". " + quote, text) for title, quote, *texts in cases for text in texts
    ]
    # Same pair in singleton, natural batches and a differently ordered/padded batch.
    filler = (
        "The visiting researcher " + "filed a detailed report " * 12,
        "A report was filed.",
    )
    with patch.object(entailment, "_load", return_value=runtime):
        started = perf_counter()
        natural = entailment.classify_local(pairs)
        singles = [entailment.classify_local([pair])[0] for pair in pairs]
        mixed = entailment.classify_local([filler, *reversed(pairs)])[1:][::-1]
        seconds = perf_counter() - started
    items = []
    for i, (_, text) in enumerate(pairs):
        anchor = _anchors_match(text, cases[i // 4][1])
        values = [run[i].entailment for run in (natural, singles, mixed)]
        decisions = [anchor and value > args.threshold for value in values]
        items.append(
            {
                "claim": text,
                "label": i % 4 < 2,
                "accepted": decisions[0],
                "scores": values,
                "anchors": anchor,
                "flip": len(set(decisions)) > 1,
            }
        )
    summary = {
        "split": args.split,
        "graph": args.graph,
        "fixed_padding": args.fixed_padding,
        "threshold": args.threshold,
        "pairs": len(items),
        "false_rejects": sum(i["label"] and not i["accepted"] for i in items),
        "false_accepts": sum(not i["label"] and i["accepted"] for i in items),
        "decision_flips": sum(i["flip"] for i in items),
        "seconds": seconds,
    }
    write_report(args.output, {**summary, "items": items})
    print(summary)
