"""One-off manual smoke test for the full orchestrator — makes a REAL
API call for the ambiguous scenario (via the LLM judge + surface realism).

Usage:
    python scripts/manual_orchestrator_smoke_test.py
"""

from dotenv import load_dotenv

from tool_timing_dpo.generation.orchestrator import generate_pairs_for_scenario
from tool_timing_dpo.generation.scenario_template import ScenarioTemplate, TurnSpec

load_dotenv()


REQUIRED_SLOTS = {
    "book_flight": ["destination", "date"],
}
LATE_THRESHOLD = 2

# --- Scenario 1: fully structural, no ambiguity ---
# Turn 1: nothing revealed yet -> early
# Turn 2: destination revealed -> still early (date missing)
# Turn 3: date revealed -> correct
# Turn 5: nothing new, 2 turns since complete -> late
structural_scenario = ScenarioTemplate(
    scenario_id="structural_001",
    tool_name="book_flight",
    intent_established_at_turn=1,
    turns=[
        TurnSpec(turn=1, slot_reveals={}),
        TurnSpec(turn=2, slot_reveals={"destination": "Chicago"}),
        TurnSpec(turn=3, slot_reveals={"date": "next Friday"}),
        TurnSpec(turn=5, slot_reveals={}),
    ],
)

# --- Scenario 2: one ambiguous turn ("this weekend" implies sufficiency) ---
ambiguous_scenario = ScenarioTemplate(
    scenario_id="ambiguous_001",
    tool_name="book_flight",
    intent_established_at_turn=1,
    turns=[
        TurnSpec(turn=1, slot_reveals={"destination": "Chicago"}),
        TurnSpec(
            turn=2,
            slot_reveals={"date": "this weekend"},
            ambiguous=True,
        ),
    ],
)

if __name__ == "__main__":
    for scenario in [structural_scenario, ambiguous_scenario]:
        print(f"=== {scenario.scenario_id} ===")
        pairs = generate_pairs_for_scenario(
            scenario, required_slots=REQUIRED_SLOTS, late_threshold=LATE_THRESHOLD
        )
        for pair in pairs:
            print(
                f"turn={pair.turn} labeler={pair.labeler_type} "
                f"chosen={pair.chosen_action}({pair.chosen_label}) "
                f"rejected={pair.rejected_action}({pair.rejected_label}) "
                f"transcript={pair.transcript!r}",
                f"rationale={pair.rationale!r}",
            )
        print()
