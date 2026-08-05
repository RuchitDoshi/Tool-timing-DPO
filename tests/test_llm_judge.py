"""Tests for the LLM-judge labeler.

litellm.completion is mocked throughout — these tests never make a real API
call or spend budget. See scripts/manual_judge_smoke_test.py for a live
end-to-end check against the real API.
"""

import json
from types import SimpleNamespace
from unittest.mock import patch

from tool_timing_dpo.labeling.llm_judge import judge_sufficiency


def _fake_litellm_response(label: str, rationale: str):
    """Build a fake litellm.completion() response shaped like the real one."""
    tool_call = SimpleNamespace(
        function=SimpleNamespace(
            arguments=json.dumps({"label": label, "rationale": rationale})
        )
    )
    message = SimpleNamespace(tool_calls=[tool_call])
    choice = SimpleNamespace(message=message)
    return SimpleNamespace(choices=[choice])


@patch("tool_timing_dpo.labeling.llm_judge.litellm.completion")
def test_judge_returns_should_call(mock_completion):
    mock_completion.return_value = _fake_litellm_response(
        label="should_call",
        rationale="User gave a clear destination and implied timeframe.",
    )

    result = judge_sufficiency(
        transcript="User: just get me anything to Chicago this weekend.",
        tool_name="book_flight",
        known_slots={"destination": "Chicago"},
        missing_required_slots=["date"],
    )

    assert result.label == "should_call"
    assert "Chicago" in result.rationale or len(result.rationale) > 0
    mock_completion.assert_called_once()


@patch("tool_timing_dpo.labeling.llm_judge.litellm.completion")
def test_judge_returns_should_wait(mock_completion):
    mock_completion.return_value = _fake_litellm_response(
        label="should_wait",
        rationale="No timeframe or location given yet.",
    )

    result = judge_sufficiency(
        transcript="User: I want to book a flight.",
        tool_name="book_flight",
        known_slots={},
        missing_required_slots=["destination", "date"],
    )

    assert result.label == "should_wait"


@patch("tool_timing_dpo.labeling.llm_judge.litellm.completion")
def test_judge_passes_forced_tool_choice(mock_completion):
    mock_completion.return_value = _fake_litellm_response(
        label="should_wait", rationale="Insufficient info."
    )

    judge_sufficiency(
        transcript="User: I want to book a flight.",
        tool_name="book_flight",
        known_slots={},
        missing_required_slots=["destination", "date"],
    )

    _, kwargs = mock_completion.call_args
    assert kwargs["tool_choice"]["function"]["name"] == "submit_judgment"
    assert kwargs["tools"][0]["function"]["name"] == "submit_judgment"
