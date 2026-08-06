"""Ties ScenarioState + structural labeler + LLM judge into (chosen,
rejected) preference pairs — the actual DPO training data.

Builds a real cumulative transcript per scenario: every turn (not just
ambiguous ones) gets natural-language text via generate_turn_text (or a
free filler phrase for turns with no slot reveals), generated once per
turn and reused across any pairs derived from that turn.
"""

import random
from dataclasses import dataclass, field

from tool_timing_dpo.generation.scenario_generator import (
    FILLER_PHRASES,
    sample_confusable_tool,
)
from tool_timing_dpo.generation.scenario_template import ScenarioTemplate
from tool_timing_dpo.generation.slot_state import ScenarioState
from tool_timing_dpo.generation.surface_realism import generate_turn_text
from tool_timing_dpo.labeling.llm_judge import judge_sufficiency
from tool_timing_dpo.labeling.structural import label_call, label_wait

_CALL_IS_CHOSEN = {"correct", "late_call"}


@dataclass
class PreferencePair:
    scenario_id: str
    turn: int
    tool_name: str
    chosen_action: str
    rejected_action: str
    chosen_label: str
    rejected_label: str
    labeler_type: str
    transcript: str = ""
    rationale: str = ""
    invoked_tool_name: str = ""
    known_slots_snapshot: dict[str, str] = field(default_factory=dict)
    implied_slots_snapshot: dict[str, str] = field(default_factory=dict)
    # Slot values implied by phrasing but NOT structurally filled (see
    # TurnSpec.implied_reveals). Only populated for llm_judge pairs — a
    # should_call chosen response needs these to render a complete,
    # realistic tool-call, since known_slots_snapshot alone is missing
    # exactly the slot the judge decided was implicitly sufficient.


def _known_slots_snapshot(state: ScenarioState, turn: int) -> dict[str, str]:
    return {
        name: fill.value
        for name, fill in state.slots.items()
        if fill.filled_at_turn <= turn
    }


def _turn_text(turn_spec, tool_name: str, rng: random.Random) -> str:
    """Natural-language text for one turn — LLM-generated if it reveals
    any slot (explicit or implied), a free filler phrase otherwise."""
    combined_reveals = {**turn_spec.slot_reveals, **turn_spec.implied_reveals}
    if combined_reveals:
        return generate_turn_text(
            slot_reveals=combined_reveals,
            tool_context=tool_name.replace("_", " "),
        )
    return rng.choice(FILLER_PHRASES)


def generate_pairs_for_scenario(
    template: ScenarioTemplate,
    required_slots: dict[str, list[str]],
    late_threshold: int,
    wrong_tool_probability: float = 0.0,
    seed: int = 0,
) -> list[PreferencePair]:
    state = ScenarioState()
    pairs: list[PreferencePair] = []
    rng = random.Random(f"{seed}_{template.scenario_id}")

    transcript_lines: list[str] = []

    for turn_spec in template.turns:
        for slot_name, value in turn_spec.slot_reveals.items():
            state.fill(slot_name, value, turn=turn_spec.turn)

        turn_text = _turn_text(turn_spec, template.tool_name, rng)
        if turn_text:
            transcript_lines.append(f"User: {turn_text}")
        transcript_so_far = "\n".join(transcript_lines)

        intended_tool = template.intended_tool_at(turn_spec.turn)
        known = _known_slots_snapshot(state, turn_spec.turn)

        if turn_spec.ambiguous:
            pair = _judge_ambiguous_turn(
                template,
                turn_spec,
                state,
                intended_tool,
                required_slots,
                transcript_so_far,
                known,
            )
        else:
            pair = _label_structural_turn(
                template,
                turn_spec,
                state,
                intended_tool,
                required_slots,
                late_threshold,
                transcript_so_far,
                known,
            )

        pairs.append(pair)

        if not turn_spec.ambiguous and rng.random() < wrong_tool_probability:
            wrong_tool_pair = generate_wrong_tool_pair(
                template,
                state,
                turn_spec.turn,
                required_slots,
                late_threshold,
                rng,
                transcript_so_far,
                known,
            )
            if wrong_tool_pair is not None:
                pairs.append(wrong_tool_pair)

    return pairs


def _label_structural_turn(
    template: ScenarioTemplate,
    turn_spec,
    state: ScenarioState,
    intended_tool: str | None,
    required_slots: dict[str, list[str]],
    late_threshold: int,
    transcript: str,
    known_slots: dict[str, str],
) -> PreferencePair:
    call_label = label_call(
        state,
        invoked_tool=template.tool_name,
        intended_tool=intended_tool,
        turn=turn_spec.turn,
        required_slots=required_slots,
        late_threshold=late_threshold,
    )
    wait_label = label_wait(
        state,
        intended_tool=intended_tool,
        turn=turn_spec.turn,
        required_slots=required_slots,
        late_threshold=late_threshold,
    )

    if call_label in _CALL_IS_CHOSEN:
        chosen_action, rejected_action = "call", "wait"
        chosen_label, rejected_label = call_label, wait_label
    else:
        chosen_action, rejected_action = "wait", "call"
        chosen_label, rejected_label = wait_label, call_label

    return PreferencePair(
        scenario_id=template.scenario_id,
        turn=turn_spec.turn,
        tool_name=template.tool_name,
        chosen_action=chosen_action,
        rejected_action=rejected_action,
        chosen_label=chosen_label,
        rejected_label=rejected_label,
        labeler_type="structural",
        transcript=transcript,
        known_slots_snapshot=known_slots,
    )


def _judge_ambiguous_turn(
    template: ScenarioTemplate,
    turn_spec,
    state: ScenarioState,
    intended_tool: str | None,
    required_slots: dict[str, list[str]],
    transcript: str,
    known_slots: dict[str, str],
) -> PreferencePair:
    missing = list(
        set(required_slots[template.tool_name]) - state.filled_as_of(turn_spec.turn)
    )

    result = judge_sufficiency(
        transcript=transcript,
        tool_name=template.tool_name,
        known_slots=known_slots,
        missing_required_slots=missing,
    )

    if result.label == "should_call":
        chosen_action, rejected_action = "call", "wait"
        chosen_label, rejected_label = "should_call", "should_wait"
    else:
        chosen_action, rejected_action = "wait", "call"
        chosen_label, rejected_label = "should_wait", "should_call"

    return PreferencePair(
        scenario_id=template.scenario_id,
        turn=turn_spec.turn,
        tool_name=template.tool_name,
        chosen_action=chosen_action,
        rejected_action=rejected_action,
        chosen_label=chosen_label,
        rejected_label=rejected_label,
        labeler_type="llm_judge",
        transcript=transcript,
        rationale=result.rationale,
        known_slots_snapshot=known_slots,
        implied_slots_snapshot=turn_spec.implied_reveals,
    )


def generate_wrong_tool_pair(
    template: ScenarioTemplate,
    state: ScenarioState,
    turn: int,
    required_slots: dict[str, list[str]],
    late_threshold: int,
    rng: random.Random,
    transcript: str,
    known_slots: dict[str, str],
) -> PreferencePair | None:
    wrong_tool = sample_confusable_tool(template.tool_name, rng)
    if wrong_tool is None:
        return None

    intended_tool = template.intended_tool_at(turn)

    wrong_call_label = label_call(
        state,
        invoked_tool=wrong_tool,
        intended_tool=intended_tool,
        turn=turn,
        required_slots=required_slots,
        late_threshold=late_threshold,
    )
    assert wrong_call_label == "wrong_tool"

    correct_call_label = label_call(
        state,
        invoked_tool=template.tool_name,
        intended_tool=intended_tool,
        turn=turn,
        required_slots=required_slots,
        late_threshold=late_threshold,
    )

    if correct_call_label in _CALL_IS_CHOSEN:
        chosen_action, chosen_label = "call", correct_call_label
    else:
        chosen_action, chosen_label = "wait", "correct_wait_incomplete"

    return PreferencePair(
        scenario_id=template.scenario_id,
        turn=turn,
        tool_name=template.tool_name,
        chosen_action=chosen_action,
        rejected_action="call",
        chosen_label=chosen_label,
        rejected_label="wrong_tool",
        labeler_type="structural",
        transcript=transcript,
        invoked_tool_name=wrong_tool,
        known_slots_snapshot=known_slots,
    )
