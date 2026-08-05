from tool_timing_dpo.generation.slot_state import ScenarioState


def test_fill_and_filled_as_of():
    state = ScenarioState()
    state.fill("destination", "Chicago", turn=2)
    state.fill("date", "next Friday", turn=3)

    assert state.filled_as_of(1) == set()
    assert state.filled_as_of(2) == {"destination"}
    assert state.filled_as_of(3) == {"destination", "date"}
    assert state.filled_as_of(10) == {"destination", "date"}


def test_is_complete_as_of():
    state = ScenarioState()
    state.fill("destination", "Chicago", turn=2)
    state.fill("date", "next Friday", turn=3)
    required = ["destination", "date"]

    assert not state.is_complete_as_of(2, required)
    assert state.is_complete_as_of(3, required)


def test_turn_completed_and_turns_since_complete():
    state = ScenarioState()
    state.fill("destination", "Chicago", turn=2)
    state.fill("date", "next Friday", turn=3)
    required = ["destination", "date"]

    assert state.turn_completed(required) == 3
    assert state.turns_since_complete(3, required) == 0
    assert state.turns_since_complete(5, required) == 2
    assert state.turns_since_complete(2, required) is None


def test_incomplete_scenario_returns_none():
    state = ScenarioState()
    state.fill("destination", "Chicago", turn=2)
    required = ["destination", "date"]

    assert state.turn_completed(required) is None
    assert state.turns_since_complete(10, required) is None


def test_restating_a_slot_does_not_move_the_clock():
    state = ScenarioState()
    state.fill("destination", "Chicago", turn=2)
    state.fill("destination", "Chicago (confirmed)", turn=4)

    assert state.slots["destination"].filled_at_turn == 2
    assert state.slots["destination"].value == "Chicago"


def test_out_of_order_fill_calls_still_take_earliest_turn():
    state = ScenarioState()
    state.fill("destination", "Chicago", turn=4)
    state.fill("destination", "Chicago", turn=2)

    assert state.slots["destination"].filled_at_turn == 2
