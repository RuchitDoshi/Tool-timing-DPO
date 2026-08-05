"""Slot-state tracker.

Tracks, per scenario, which tool-schema slots have been revealed and at which
turn. This is the ground-truth backbone for structural labeling (Correct /
Early / Late) — see docs/project-doc.md Section 2-3 and CLAUDE.md.

Design: a single flat dict keyed by slot name, each entry carrying both the
value and the turn it was filled at. "State as of turn N" is derived by
filtering on filled_at_turn <= N, rather than storing a separate snapshot per
turn.
"""

from dataclasses import dataclass, field


@dataclass
class SlotFill:
    value: str
    filled_at_turn: int


@dataclass
class ScenarioState:
    """Ground-truth slot state for one scripted scenario."""

    slots: dict[str, SlotFill] = field(default_factory=dict)

    def fill(self, slot_name: str, value: str, turn: int) -> None:
        """Record that `slot_name` was revealed at `turn`.

        If the slot was already filled at an earlier turn, the earlier
        fill wins (a slot becomes known the first time it's revealed;
        a later restatement of the same info shouldn't move the clock).
        """
        existing = self.slots.get(slot_name)
        if existing is not None and existing.filled_at_turn <= turn:
            return
        self.slots[slot_name] = SlotFill(value=value, filled_at_turn=turn)

    def filled_as_of(self, turn: int) -> set[str]:
        """Slot names known to be filled by the given turn (inclusive)."""
        return {
            name for name, fill in self.slots.items() if fill.filled_at_turn <= turn
        }

    def is_complete_as_of(self, turn: int, required_slots: list[str]) -> bool:
        """True if every required slot is filled by the given turn."""
        return set(required_slots).issubset(self.filled_as_of(turn))

    def turn_completed(self, required_slots: list[str]) -> int | None:
        """The turn at which the last required slot was filled.

        Returns None if required slots are never all filled.
        """
        if not set(required_slots).issubset(self.slots.keys()):
            return None
        return max(self.slots[name].filled_at_turn for name in required_slots)

    def turns_since_complete(self, turn: int, required_slots: list[str]) -> int | None:
        """How many turns since all required slots became filled.

        Returns None if not yet complete as of `turn`.
        """
        completed_at = self.turn_completed(required_slots)
        if completed_at is None or completed_at > turn:
            return None
        return turn - completed_at
