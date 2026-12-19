"""Evaluate constrained intent predictions before and after LoRA with one shared base."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path

from .data import HOLDOUT, LABELS, read_rows


def metrics(expected, predicted):
    if not expected or len(expected) != len(predicted):
        raise ValueError("Expected nonempty labels of equal length")
    gold, guesses = Counter(expected), Counter(predicted)
    true = Counter(a for a, b in zip(expected, predicted) if a == b)
    scores = {}
    for label in LABELS:
        denom = gold[label] + guesses[label]
        if denom:
            scores[label] = round(2 * true[label] / denom, 6)
    return {
        "count": len(expected), "correct": sum(true.values()),
        "accuracy": round(sum(true.values()) / len(expected), 6),
        "macro_f1": round(sum(scores.values()) / len(scores), 6),
        "f1_by_intent": scores,
        "refund_false_positives": guesses["refund"] - true["refund"],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, help="Separate labelled JSONL for evaluation")
    p.add_argument("--train", type=Path, help="Training JSONL used to detect overlap")
    p.add_argument("--output", type=Path, default=Path("runtime/evaluation.json"))
    args = p.parse_args()
    model, adapter = os.getenv("QWEN_MODEL"), os.getenv("QWEN_ADAPTER")
    if not model or not adapter:
        p.error("Set QWEN_MODEL and QWEN_ADAPTER for paired evaluation")
    rows = read_rows(args.data) if args.data else [
        {"message": msg, "intent": intent} for intent, msg in HOLDOUT.items()
    ]
    seen = {r["message"][:256].strip() for r in read_rows(args.train)}
    if any(r["message"][:256].strip() in seen for r in rows):
        p.error("Evaluation text found in the training file")
    from .api import get_planner
    planner = get_planner()
    labels = [r["intent"] for r in rows]

    def score():
        return metrics(labels, [planner.predict(r["message"])["intent"] for r in rows])

    with planner.net.disable_adapter():
        baseline = score()
    results = {"base": baseline, "lora": score()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(results, ensure_ascii=False, indent=2)
    args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
