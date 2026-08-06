from unittest.mock import patch

from tool_timing_dpo.generation.orchestrator import generate_pairs_for_scenario
from tool_timing_dpo.generation.scenario_template import ScenarioTemplate, TurnSpec
from tool_timing_dpo.labeling.llm_judge import JudgeResult

REQUIRED_SLOTS = {"book_flight": ["destination", "date"]}
LATE_THRESHOLD = 2


def _structural_only_template():
    return ScenarioTemplate(
        scenario_id="s1",
        tool_name="book_flight",
        intent_established_at_turn=1,
        turns=[
            TurnSpec(turn=1, slot_reveals={}),
            TurnSpec(turn=2, slot_reveals={"destination": "Chicago"}),
            TurnSpec(turn=3, slot_reveals={"date": "next Friday"}),
            TurnSpec(turn=5, slot_reveals={}),
        ],
    )


@patch("tool_timing_dpo.generation.orchestrator.generate_turn_text")
def test_structural_scenario_produces_expected_labels(mock_surface):
    mock_surface.return_value = "some natural phrasing"

    pairs = generate_pairs_for_scenario(
        _structural_only_template(), REQUIRED_SLOTS, LATE_THRESHOLD
    )
    by_turn = {p.turn: p for p in pairs}

    assert by_turn[1].chosen_action == "wait"
    assert by_turn[1].chosen_label == "correct_wait_incomplete"
    assert by_turn[1].rejected_label == "early"

    assert by_turn[2].chosen_action == "wait"
    assert by_turn[2].chosen_label == "correct_wait_incomplete"

    assert by_turn[3].chosen_action == "call"
    assert by_turn[3].chosen_label == "correct"
    assert by_turn[3].rejected_label == "correct_wait_grace_period"

    assert by_turn[5].chosen_action == "call"
    assert by_turn[5].chosen_label == "late_call"
    assert by_turn[5].rejected_label == "late_miss"

    assert all(p.labeler_type == "structural" for p in pairs)
    assert all(p.rationale == "" for p in pairs)

    # generate_turn_text is called once per turn WITH reveals (turns 2 and
    # 3 here) — turns with no reveals (1 and 5) fall back to a filler
    # phrase and don't call the LLM at all.
    assert mock_surface.call_count == 2


@patch("tool_timing_dpo.generation.orchestrator.generate_turn_text")
@patch("tool_timing_dpo.generation.orchestrator.judge_sufficiency")
def test_ambiguous_turn_routes_to_llm_judge(mock_judge, mock_surface):
    mock_surface.return_value = "I want to book a flight this weekend."
    mock_judge.return_value = JudgeResult(
        label="should_call", rationale="Sufficient implicit signal."
    )

    template = ScenarioTemplate(
        scenario_id="s2",
        tool_name="book_flight",
        intent_established_at_turn=1,
        turns=[
            TurnSpec(turn=1, slot_reveals={"destination": "Chicago"}),
            TurnSpec(
                turn=2,
                slot_reveals={},
                implied_reveals={"date": "this weekend"},
                ambiguous=True,
            ),
        ],
    )

    pairs = generate_pairs_for_scenario(template, REQUIRED_SLOTS, LATE_THRESHOLD)
    by_turn = {p.turn: p for p in pairs}

    assert by_turn[1].labeler_type == "structural"

    ambiguous_pair = by_turn[2]
    assert ambiguous_pair.labeler_type == "llm_judge"
    assert ambiguous_pair.chosen_action == "call"
    assert ambiguous_pair.chosen_label == "should_call"
    assert ambiguous_pair.rejected_label == "should_wait"
    assert ambiguous_pair.rationale == "Sufficient implicit signal."
    # Transcript is now cumulative — should contain text from both turns.
    assert "User:" in ambiguous_pair.transcript

    mock_judge.assert_called_once()


@patch("tool_timing_dpo.generation.orchestrator.generate_turn_text")
@patch("tool_timing_dpo.generation.orchestrator.judge_sufficiency")
def test_ambiguous_turn_should_wait_flips_chosen_action(mock_judge, mock_surface):
    mock_surface.return_value = "I need a flight."
    mock_judge.return_value = JudgeResult(
        label="should_wait", rationale="Not enough info."
    )

    template = ScenarioTemplate(
        scenario_id="s3",
        tool_name="book_flight",
        intent_established_at_turn=1,
        turns=[
            TurnSpec(
                turn=1,
                slot_reveals={},
                implied_reveals={"destination": "Chicago"},
                ambiguous=True,
            )
        ],
    )

    pairs = generate_pairs_for_scenario(template, REQUIRED_SLOTS, LATE_THRESHOLD)
    pair = pairs[0]

    assert pair.chosen_action == "wait"
    assert pair.chosen_label == "should_wait"
    assert pair.rejected_action == "call"
    assert pair.rejected_label == "should_call"


@patch("tool_timing_dpo.generation.orchestrator.generate_turn_text")
def test_intent_not_yet_established_produces_correct_wait_incomplete(mock_surface):
    mock_surface.return_value = "some natural phrasing"

    template = ScenarioTemplate(
        scenario_id="s4",
        tool_name="book_flight",
        intent_established_at_turn=3,
        turns=[TurnSpec(turn=1, slot_reveals={})],
    )

    pairs = generate_pairs_for_scenario(template, REQUIRED_SLOTS, LATE_THRESHOLD)
    pair = pairs[0]

    assert pair.chosen_action == "wait"
    assert pair.chosen_label == "correct_wait_incomplete"


@patch("tool_timing_dpo.generation.orchestrator.generate_turn_text")
def test_wrong_tool_pair_generated_when_probability_hits(mock_surface):
    mock_surface.return_value = "some natural phrasing"

    template = ScenarioTemplate(
        scenario_id="s5",
        tool_name="book_flight",
        intent_established_at_turn=1,
        turns=[
            TurnSpec(turn=1, slot_reveals={"destination": "Chicago"}),
            TurnSpec(turn=2, slot_reveals={"date": "next Friday"}),
        ],
    )
    required = {
        "book_flight": ["destination", "date"],
        "book_ride": ["pickup_location", "destination"],
    }

    pairs = generate_pairs_for_scenario(
        template, required, LATE_THRESHOLD, wrong_tool_probability=1.0, seed=0
    )

    wrong_tool_pairs = [p for p in pairs if p.rejected_label == "wrong_tool"]
    assert len(wrong_tool_pairs) >= 1
    assert wrong_tool_pairs[0].invoked_tool_name  # populated, non-empty
    assert wrong_tool_pairs[0].transcript  # cumulative transcript carried through
