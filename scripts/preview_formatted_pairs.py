"""Preview a small sample of formatted (prompt, chosen, rejected) triples
before converting the full dataset — sanity check the tool-call rendering
and wait-response variety look right.

Usage:
    python scripts/preview_formatted_pairs.py
"""

import json
import random

from tool_timing_dpo.training.format_pairs import format_pair


class _PairRecord:
    """Lightweight stand-in so we can load raw JSONL dicts as pair-like
    objects without importing the dataclass (avoids a circular import
    concern — remove this if PreferencePair is easy to import directly)."""

    def __init__(self, d):
        self.__dict__.update(d)


def main():
    with open("data/generated/preference_pairs.jsonl") as f:
        lines = f.readlines()

    rng = random.Random(0)
    sample = rng.sample(lines, 10)

    for line in sample:
        raw = json.loads(line)
        pair = _PairRecord(raw)
        formatted = format_pair(pair)

        print(
            f"scenario={raw['scenario_id']} turn={raw['turn']} "
            f"labeler={raw['labeler_type']} "
            f"chosen_label={raw['chosen_label']} rejected_label={raw['rejected_label']}"
        )
        print(f"  prompt:   {formatted['prompt']!r}")
        print(f"  chosen:   {formatted['chosen']!r}")
        print(f"  rejected: {formatted['rejected']!r}")
        print()


if __name__ == "__main__":
    main()
