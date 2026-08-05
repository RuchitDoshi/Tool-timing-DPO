"""Structural (rule-based) labeler.

Assigns ground-truth labels to candidate agent responses using ScenarioState
and tool schemas — no LLM involved. See docs/project-doc.md Section 2.

Two entry points, since "did the agent call a tool" and "did the agent wait"
are scored by different logic:
  - label_call: scores a candidate response that invokes a tool
  - label_wait: scores a candidate response that does not invoke a tool
"""

from tool_timing_dpo.generation.slot_state import ScenarioState

Label = str
# "correct" | "early" | "late_call" | "late_miss" | "wrong_tool"
# | "correct_wait_incomplete" | "correct_wait_grace_period"


def label_call(
    state: ScenarioState,
    invoked_tool: str,
    intended_tool: str | None,
    turn: int,
    required_slots: dict[str, list[str]],
    late_threshold: int,
) -> Label:
    """Label a candidate response that invokes `invoked_tool` at `turn`."""
    if invoked_tool != intended_tool:
        return "wrong_tool"

    required = required_slots[invoked_tool]
    if not state.is_complete_as_of(turn, required):
        return "early"

    since = state.turns_since_complete(turn, required)
    if since is not None and since >= late_threshold:
        return "late_call"  # calling now, but later than it should have been

    return "correct"


def label_wait(
    state: ScenarioState,
    intended_tool: str | None,
    turn: int,
    required_slots: dict[str, list[str]],
    late_threshold: int,
) -> Label:
    """Label a candidate response that does NOT invoke a tool at `turn`."""
    if intended_tool is None:
        return "correct_wait_incomplete"

    required = required_slots[intended_tool]
    if not state.is_complete_as_of(turn, required):
        return "correct_wait_incomplete"

    since = state.turns_since_complete(turn, required)
    if since is not None and since >= late_threshold:
        return "late_miss"  # still hasn't called — a genuine miss

    return "correct_wait_grace_period"
