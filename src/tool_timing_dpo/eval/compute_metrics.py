"""Computes timing precision/recall metrics from eval_results.jsonl,
comparing base vs. DPO model against the expected action per label
category — see docs/project-doc.md Section 5 (primary eval).

Usage:
    python -m tool_timing_dpo.eval.compute_metrics
"""

import json
from collections import defaultdict

RESULTS_PATH = "data/generated/eval_results.jsonl"

# chosen_label -> expected action. Only these five labels ever appear as
# chosen_label (late_miss, correct_wait_grace_period, wrong_tool only ever
# appear as rejected_label — see project history).
_EXPECTED_ACTION = {
    "correct": "call",
    "late_call": "call",
    "should_call": "call",
    "correct_wait_incomplete": "wait",
    "should_wait": "wait",
}


def load_results(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def compute_confusion(records: list[dict], model_prefix: str) -> dict:
    """Per-category and overall accuracy, plus a call/wait/malformed
    breakdown, for one model's predicted actions."""
    action_key = f"{model_prefix}_action"

    per_category = defaultdict(lambda: {"correct": 0, "total": 0})
    overall = {"correct": 0, "total": 0, "malformed": 0}

    # For precision/recall on "call" as the positive class
    tp = fp = fn = tn = 0

    for r in records:
        label = r["chosen_label"]
        expected = _EXPECTED_ACTION.get(label)
        if expected is None:
            continue  # shouldn't happen given the five labels above, but skip safely

        predicted = r[action_key]
        overall["total"] += 1
        per_category[label]["total"] += 1

        if predicted == "malformed":
            overall["malformed"] += 1
            continue  # excluded from correct/incorrect and from precision/recall

        is_correct = predicted == expected
        if is_correct:
            overall["correct"] += 1
            per_category[label]["correct"] += 1

        if expected == "call" and predicted == "call":
            tp += 1
        elif expected == "wait" and predicted == "call":
            fp += 1
        elif expected == "call" and predicted == "wait":
            fn += 1
        elif expected == "wait" and predicted == "wait":
            tn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    recall = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0 and not (precision != precision)  # nan check
        else float("nan")
    )

    return {
        "overall_accuracy": overall["correct"] / overall["total"]
        if overall["total"]
        else float("nan"),
        "malformed_rate": overall["malformed"] / overall["total"]
        if overall["total"]
        else float("nan"),
        "precision_call": precision,
        "recall_call": recall,
        "f1_call": f1,
        "per_category_accuracy": {
            label: stats["correct"] / stats["total"] if stats["total"] else float("nan")
            for label, stats in per_category.items()
        },
        "per_category_counts": dict(per_category),
    }


def main():
    records = load_results(RESULTS_PATH)
    print(f"Loaded {len(records)} eval results\n")

    for model_prefix, model_name in [
        ("base", "Base Model"),
        ("dpo", "DPO-Tuned Model"),
    ]:
        metrics = compute_confusion(records, model_prefix)
        print(f"=== {model_name} ===")
        print(f"Overall accuracy: {metrics['overall_accuracy']:.4f}")
        print(f"Malformed output rate: {metrics['malformed_rate']:.4f}")
        print(f"Precision (call): {metrics['precision_call']:.4f}")
        print(f"Recall (call): {metrics['recall_call']:.4f}")
        print(f"F1 (call): {metrics['f1_call']:.4f}")
        print("Per-category accuracy:")
        for label, acc in sorted(metrics["per_category_accuracy"].items()):
            counts = metrics["per_category_counts"][label]
            print(f"  {label}: {acc:.4f} ({counts['correct']}/{counts['total']})")
        print()


if __name__ == "__main__":
    main()
