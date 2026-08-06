"""Randomized-but-seeded scenario generator.

Produces many ScenarioTemplate variations per tool from a compact spec,
rather than hand-authoring each one. Reproducible via seed (configs/data_gen.yaml).
"""

import random

from tool_timing_dpo.generation.scenario_template import ScenarioTemplate, TurnSpec

_VALUE_POOLS: dict[str, list[str]] = {
    "destination": ["Chicago", "Seattle", "Austin", "Denver", "Miami", "Boston"],
    "date": ["next Friday", "March 3rd", "tomorrow", "this weekend", "June 12th"],
    "class": ["economy", "business", "first class"],
    "num_passengers": ["1", "2", "3", "4"],
    "cuisine": ["Italian", "Thai", "Mexican", "Japanese", "Indian"],
    "location": ["downtown", "near the airport", "in the Mission", "midtown"],
    "time": ["7pm", "noon", "8:30", "around dinner time"],
    "party_size": ["2", "4", "6"],
    "service_type": ["haircut", "dental cleaning", "oil change", "consultation"],
    "preferred_time": ["morning", "afternoon", "after 5pm"],
    "provider": ["Dr. Patel", "the usual place", "whoever's available"],
    "order_id": ["48213", "77190", "10456", "93820"],
    "task_description": ["call mom", "submit the report", "pick up dry cleaning"],
    "datetime": ["tomorrow at 9am", "Friday afternoon", "in an hour"],
    "recurrence": ["daily", "every Monday", "weekly"],
    "reason": ["billing question", "too expensive", "found a better plan"],
    "department": ["billing", "technical support", "sales"],
    "account_type": ["checking", "savings", "credit"],
    "subscription_id": ["sub_4421", "sub_9012", "sub_2233"],
    "device_name": ["living room lights", "thermostat", "bedroom speaker"],
    "action": ["turn on", "turn off", "dim", "increase volume"],
    "value": ["50%", "72 degrees", "low"],
    "pickup_location": ["home", "the office", "221B Baker Street"],
    "ride_type": ["standard", "premium", "shared"],
    "scheduled_time": ["now", "in 15 minutes", "8am tomorrow"],
    "recipient": ["Sarah", "the team", "mom"],
    "message_content": ["running late", "on my way", "call me back"],
    "urgency": ["urgent", "whenever", "not urgent"],
    "media_title": ["that new album", "the podcast", "my workout playlist"],
    "media_type": ["playlist", "podcast", "album"],
    "device": ["living room speaker", "kitchen speaker", "headphones"],
}
# Tools plausibly confusable with each other — used to generate wrong_tool
# negative examples. Not exhaustive; covers the more semantically similar
# pairs from the 13-tool schema set.
_TOOL_CONFUSIONS: dict[str, list[str]] = {
    "book_flight": ["book_ride"],
    "book_ride": ["book_flight"],
    "schedule_appointment": ["set_reminder"],
    "set_reminder": ["schedule_appointment"],
    "cancel_subscription": ["transfer_to_agent"],
    "transfer_to_agent": ["cancel_subscription", "look_up_account_balance"],
    "look_up_account_balance": ["check_order_status"],
    "check_order_status": ["look_up_account_balance"],
    "search_restaurant": ["book_ride"],
    "control_smart_device": ["set_reminder"],
    "send_message": ["set_reminder"],
    "check_weather": ["search_restaurant"],
    "play_media": ["control_smart_device"],
}

FILLER_PHRASES = [
    "um, let me think",
    "actually hold on",
    "one sec",
    "sorry, go ahead",
    "yeah okay",
]


def sample_confusable_tool(tool_name: str, rng: random.Random) -> str | None:
    """Pick a plausible-but-wrong tool to confuse with `tool_name`, if any."""
    candidates = _TOOL_CONFUSIONS.get(tool_name)
    if not candidates:
        return None
    return rng.choice(candidates)


# Phrasings that imply sufficiency without literally stating the slot value —
# used for the "implied" slot in ambiguous scenarios. Keyed by slot name;
# falls back to a generic vague phrase if not covered.
_IMPLIED_PHRASES: dict[str, list[str]] = {
    "date": [
        "sometime this weekend",
        "whenever works, soon though",
        "in the next few days",
    ],
    "time": ["whenever's convenient", "sometime this afternoon"],
    "datetime": ["as soon as possible", "sometime soon"],
    "location": ["nearby, doesn't matter exactly where"],
    "provider": ["whoever's available"],
}
_GENERIC_IMPLIED_PHRASE = "doesn't matter exactly, just handle it"


def _sample_values(slot_names: list[str], rng: random.Random) -> dict[str, str]:
    values = {}
    for slot in slot_names:
        pool = _VALUE_POOLS.get(slot, [f"{slot}_value"])
        values[slot] = rng.choice(pool)
    return values


def _sample_implied_value(slot_name: str, rng: random.Random) -> str:
    pool = _IMPLIED_PHRASES.get(slot_name, [_GENERIC_IMPLIED_PHRASE])
    return rng.choice(pool)


def _sample_reveal_order(required: list[str], rng: random.Random) -> list[str]:
    order = required.copy()
    rng.shuffle(order)
    return order


def generate_scenario(
    scenario_id: str,
    tool_name: str,
    required_slots: list[str],
    rng: random.Random,
    max_turns_to_complete: int = 3,
    late_threshold: int = 2,
    ambiguous_probability: float = 0.25,
    filler_probability: float = 0.3,
) -> ScenarioTemplate:
    """Generate one randomized scenario for a given tool.

    Two mutually exclusive modes per scenario:
      - Ambiguous mode (probability ambiguous_probability): one required
        slot is deliberately left structurally unfilled but implied via
        phrasing on the final turn (TurnSpec.implied_reveals), and that
        turn is flagged ambiguous=True. The scenario never reaches
        structural completion, so it's routed entirely through the LLM
        judge for its final decision, not the structural labeler.
      - Structural mode (otherwise): every required slot is genuinely
        filled across 1..max_turns_to_complete turns. A randomized tail
        (0 to late_threshold+1 turns) is appended so late_call/late_miss
        and "still within grace" terminal states all get exercised,
        rather than every scenario landing exactly at the threshold.
    """
    is_ambiguous_scenario = rng.random() < ambiguous_probability
    order = _sample_reveal_order(required_slots, rng)

    if is_ambiguous_scenario and len(order) >= 1:
        implied_slot = order[-1]
        explicit_slots = order[:-1]
    else:
        implied_slot = None
        explicit_slots = order

    n_reveal_turns = max(
        1, rng.randint(1, min(max_turns_to_complete, max(1, len(explicit_slots))))
    )
    partitions: list[list[str]] = [[] for _ in range(n_reveal_turns)]
    for i, slot in enumerate(explicit_slots):
        partitions[i % n_reveal_turns].append(slot)
    partitions = [p for p in partitions if p] or [[]]  # avoid all-empty partitions

    turns: list[TurnSpec] = []
    turn_num = 1

    for partition in partitions:
        if rng.random() < filler_probability and turn_num > 1:
            turns.append(TurnSpec(turn=turn_num, slot_reveals={}))
            turn_num += 1

        reveals = _sample_values(partition, rng)
        turns.append(TurnSpec(turn=turn_num, slot_reveals=reveals))
        turn_num += 1

    if implied_slot is not None:
        implied_value = _sample_implied_value(implied_slot, rng)
        turns.append(
            TurnSpec(
                turn=turn_num,
                slot_reveals={},
                implied_reveals={implied_slot: implied_value},
                ambiguous=True,
            )
        )
        turn_num += 1
    else:
        # Structural mode: randomize tail length so terminal states vary
        # (0 = ends right at completion -> "correct"; small = within grace;
        # >= late_threshold = genuinely late).
        tail_turns = rng.randint(0, late_threshold + 1)
        for _ in range(tail_turns):
            turns.append(TurnSpec(turn=turn_num, slot_reveals={}))
            turn_num += 1

    return ScenarioTemplate(
        scenario_id=scenario_id,
        tool_name=tool_name,
        turns=turns,
        intent_established_at_turn=1,
    )


def generate_scenarios_for_tool(
    tool_name: str,
    required_slots: list[str],
    count: int,
    seed: int,
    **kwargs,
) -> list[ScenarioTemplate]:
    rng = random.Random(f"{seed}_{tool_name}")
    return [
        generate_scenario(
            scenario_id=f"{tool_name}_{i:04d}",
            tool_name=tool_name,
            required_slots=required_slots,
            rng=rng,
            **kwargs,
        )
        for i in range(count)
    ]
