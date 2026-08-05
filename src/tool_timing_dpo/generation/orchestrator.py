"""Ties ScenarioState + structural labeler + LLM judge into (chosen,
rejected) preference pairs — the actual DPO training data.
"""

import random
from dataclasses import dataclass

from tool_timing_dpo.generation.scenario_template import ScenarioTemplate
from tool_timing_dpo.generation.slot_state import ScenarioState
from tool_timing_dpo.generation.surface_realism import generate_turn_text
from tool_timing_dpo.labeling.llm_judge import judge_sufficiency
from tool_timing_dpo.labeling.structural import label_call, label_wait
from tool_timing_dpo.generation.scenario_generator import sample_confusable_tool

# Labels for which "call" is the correct action (chosen)
_CALL_IS_CHOSEN = {"correct", "late_call"}


@dataclass
class PreferencePair:
    scenario_id: str
    turn: int
    tool_name: str
    chosen_action: str  # "call" | "wait"
    rejected_action: str  # "wait" | "call"
    chosen_label: str
    rejected_label: str
    labeler_type: str  # "structural" | "llm_judge"
    transcript: str = ""
    rationale: str = ""  # only populated for llm_judge rows, for audit
    invoked_tool_name: str = ""


def generate_pairs_for_scenario(
    template: ScenarioTemplate,
    required_slots: dict[str, list[str]],
    late_threshold: int,
    wrong_tool_probability: float = 0.0,
    seed: int = 0,
) -> list[PreferencePair]:
    state = ScenarioState()
    pairs: list[PreferencePair] = []
    rng = random.Random(f"{seed}_{template.scenario_id}_wrong_tool")

    for turn_spec in template.turns:
        for slot_name, value in turn_spec.slot_reveals.items():
            state.fill(slot_name, value, turn=turn_spec.turn)

        intended_tool = template.intended_tool_at(turn_spec.turn)

        if turn_spec.ambiguous:
            pair = _judge_ambiguous_turn(
                template, turn_spec, state, intended_tool, required_slots
            )
        else:
            pair = _label_structural_turn(
                template,
                turn_spec,
                state,
                intended_tool,
                required_slots,
                late_threshold,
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
    )


def _judge_ambiguous_turn(
    template: ScenarioTemplate,
    turn_spec,
    state: ScenarioState,
    intended_tool: str | None,
    required_slots: dict[str, list[str]],
) -> PreferencePair:
    missing = list(
        set(required_slots[template.tool_name]) - state.filled_as_of(turn_spec.turn)
    )
    known = {
        name: fill.value
        for name, fill in state.slots.items()
        if fill.filled_at_turn <= turn_spec.turn
    }

    # Transcript reflects BOTH what's structurally filled AND what's implied
    # by phrasing but not structurally filled — this is the whole point of
    # the ambiguous case: the judge reads implied sufficiency in text that
    # ground-truth state doesn't count as "filled".
    combined_reveals = {**turn_spec.slot_reveals, **turn_spec.implied_reveals}
    transcript = generate_turn_text(
        slot_reveals=combined_reveals,
        tool_context=template.tool_name.replace("_", " "),
    )

    result = judge_sufficiency(
        transcript=transcript,
        tool_name=template.tool_name,
        known_slots=known,
        missing_required_slots=missing,  # still includes the implied slot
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
    )


def generate_wrong_tool_pair(
    template: ScenarioTemplate,
    state: ScenarioState,
    turn: int,
    required_slots: dict[str, list[str]],
    late_threshold: int,
    rng,
) -> PreferencePair | None:
    """Generate a wrong_tool negative pair: invoking a plausible-but-wrong
    tool vs. invoking (or waiting for) the actually-correct one.

    Returns None if no confusable tool exists for this scenario's tool.
    """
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
        rejected_action="call",  # always the clean enum now
        chosen_label=chosen_label,
        rejected_label="wrong_tool",
        labeler_type="structural",
        invoked_tool_name=wrong_tool,  # the specific wrong tool, recorded here instead
    )
