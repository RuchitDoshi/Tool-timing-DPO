"""Scenario template — the scripted definition of one synthetic conversation.

A template fully specifies ground truth: which slots get revealed at which
turn, when the user's intent (which tool they're building toward) becomes
established, and which specific turns are ambiguous enough to require
LLM-judge labeling rather than structural rules.
"""

from dataclasses import dataclass, field


@dataclass
class TurnSpec:
    turn: int
    slot_reveals: dict[str, str] = field(default_factory=dict)
    # Slots revealed at this turn AND fed into ScenarioState — structurally filled.
    implied_reveals: dict[str, str] = field(default_factory=dict)
    # Slots phrased in the transcript's text but NOT fed into ScenarioState —
    # stays structurally missing. This is what makes a turn genuinely
    # ambiguous: the judge sees implied sufficiency in the text while the
    # ground-truth state says the slot is still unfilled.
    ambiguous: bool = False


@dataclass
class ScenarioTemplate:
    scenario_id: str
    tool_name: str
    turns: list[TurnSpec]
    intent_established_at_turn: int = 1
    # Before this turn, intended_tool is None (no tool should be called
    # yet at all — the user hasn't signaled what they want). From this
    # turn onward, intended_tool == tool_name.

    def intended_tool_at(self, turn: int) -> str | None:
        if turn < self.intent_established_at_turn:
            return None
        return self.tool_name
