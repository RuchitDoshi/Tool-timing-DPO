"""One-off manual smoke test — makes REAL API calls, costs real money.

Confirms generate_turn_text() phrases naturally WITHOUT leaking or
omitting information beyond what's given. Manually inspect each output
against its slot_reveals — this is a guardrail check, not just a
functionality check.

Usage:
    python scripts/manual_surface_realism_smoke_test.py
"""

from dotenv import load_dotenv
from tool_timing_dpo.generation.surface_realism import generate_turn_text

load_dotenv()


CASES = [
    # (slot_reveals, tool_context) — inspect: does output add/omit anything?
    ({"destination": "Chicago"}, "book flight"),
    ({"destination": "Chicago", "date": "next Friday"}, "book flight"),
    ({"cuisine": "Italian", "location": "downtown"}, "search restaurant"),
    ({"order_id": "48213"}, "check order status"),
]

if __name__ == "__main__":
    for slot_reveals, tool_context in CASES:
        text = generate_turn_text(slot_reveals=slot_reveals, tool_context=tool_context)
        print(f"Given: {slot_reveals}")
        print(f"Generated: {text}")
        print("-" * 60)
