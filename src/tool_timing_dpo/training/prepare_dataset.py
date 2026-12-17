"""Converts the raw preference_pairs.jsonl into a TRL-ready DPO dataset,
with a stratified train/eval split by chosen_label so rare categories
(wrong_tool, should_call) are proportionally represented in both splits.

Usage:
    python -m tool_timing_dpo.training.prepare_dataset
"""

import json
import random
from collections import defaultdict
from pathlib import Path


class _PairRecord:
    def __init__(self, d):
        self.__dict__.update(d)


def load_pairs(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def stratified_split(
    records: list[dict], eval_fraction: float, seed: int
) -> tuple[list[dict], list[dict]]:
    """Split records into train/eval, preserving each chosen_label's
    proportion in both splits."""
    by_label: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_label[r["chosen_label"]].append(r)

    rng = random.Random(seed)
    train, eval_ = [], []

    for label, group in by_label.items():
        rng.shuffle(group)
        n_eval = max(1, round(len(group) * eval_fraction))
        eval_.extend(group[:n_eval])
        train.extend(group[n_eval:])

    rng.shuffle(train)
    rng.shuffle(eval_)
    return train, eval_


def main():
    from transformers import AutoTokenizer
    from tool_timing_dpo.generation.tool_registry import load_tool_schemas
    from tool_timing_dpo.training.format_pairs import format_pair

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
    tools = load_tool_schemas()

    raw_records = load_pairs("data/generated/preference_pairs.jsonl")
    train_raw, eval_raw = stratified_split(raw_records, eval_fraction=0.15, seed=42)

    output_dir = Path("data/generated")

    for split_name, split_raw in [("train", train_raw), ("eval", eval_raw)]:
        out_path = output_dir / f"dpo_{split_name}.jsonl"
        with open(out_path, "w") as f:
            for raw in split_raw:
                pair = _PairRecord(raw)
                formatted = format_pair(pair, tokenizer, tools, seed=42)
                f.write(json.dumps(formatted) + "\n")
        print(f"{split_name}: {len(split_raw)} records -> {out_path}")

    for split_name, split_raw in [("train", train_raw), ("eval", eval_raw)]:
        counts = defaultdict(int)
        for r in split_raw:
            counts[r["chosen_label"]] += 1
        print(f"{split_name} label distribution: {dict(counts)}")


if __name__ == "__main__":
    main()
