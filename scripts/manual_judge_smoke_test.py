"""One-off manual smoke test — makes a REAL API call, costs real money.

Run this once to confirm litellm.completion + forced tool call actually
works against your LiteLLM proxy setup, before trusting it in the full
data generation pipeline. Not part of the pytest suite.

Usage:
    python scripts/manual_judge_smoke_test.py
"""

from dotenv import load_dotenv
from tool_timing_dpo.labeling.llm_judge import judge_sufficiency

load_dotenv()


if __name__ == "__main__":
    result = judge_sufficiency(
        transcript=("User: I need a flight.\n"),
        tool_name="book_flight",
        known_slots={"destination": "Chicago"},
        missing_required_slots=["date"],
    )
    print(f"Label: {result.label}")
    print(f"Rationale: {result.rationale}")
