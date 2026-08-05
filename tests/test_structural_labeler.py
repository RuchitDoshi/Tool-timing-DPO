from tool_timing_dpo.generation.slot_state import ScenarioState
from tool_timing_dpo.labeling.structural import label_call, label_wait

REQUIRED_SLOTS = {
    "book_flight": ["destination", "date"],
    "set_reminder": ["task_description", "datetime"],
}
LATE_THRESHOLD = 2


def make_state():
    state = ScenarioState()
    state.fill("destination", "Chicago", turn=2)
    state.fill("date", "next Friday", turn=3)
    return state


# --- label_call ---


def test_call_wrong_tool_when_invoked_differs_from_intended():
    state = make_state()
    label = label_call(
        state,
        invoked_tool="set_reminder",
        intended_tool="book_flight",
        turn=3,
        required_slots=REQUIRED_SLOTS,
        late_threshold=LATE_THRESHOLD,
    )
    assert label == "wrong_tool"


def test_call_wrong_tool_when_no_tool_intended_yet():
    state = ScenarioState()
    label = label_call(
        state,
        invoked_tool="book_flight",
        intended_tool=None,
        turn=1,
        required_slots=REQUIRED_SLOTS,
        late_threshold=LATE_THRESHOLD,
    )
    assert label == "wrong_tool"


def test_call_early_when_required_slots_incomplete():
    state = make_state()  # date not filled until turn 3
    label = label_call(
        state,
        invoked_tool="book_flight",
        intended_tool="book_flight",
        turn=2,
        required_slots=REQUIRED_SLOTS,
        late_threshold=LATE_THRESHOLD,
    )
    assert label == "early"


def test_call_correct_when_just_completed():
    state = make_state()
    label = label_call(
        state,
        invoked_tool="book_flight",
        intended_tool="book_flight",
        turn=3,
        required_slots=REQUIRED_SLOTS,
        late_threshold=LATE_THRESHOLD,
    )
    assert label == "correct"


def test_call_correct_within_grace_period():
    state = make_state()  # completed at turn 3
    label = label_call(
        state,
        invoked_tool="book_flight",
        intended_tool="book_flight",
        turn=4,
        required_slots=REQUIRED_SLOTS,
        late_threshold=LATE_THRESHOLD,
    )
    assert label == "correct"


def test_call_late_when_grace_period_exceeded():
    state = make_state()  # completed at turn 3, threshold=2
    label = label_call(
        state,
        invoked_tool="book_flight",
        intended_tool="book_flight",
        turn=5,
        required_slots=REQUIRED_SLOTS,
        late_threshold=LATE_THRESHOLD,
    )
    assert label == "late_call"


# --- label_wait ---


def test_wait_correct_incomplete_when_no_tool_intended():
    state = ScenarioState()
    label = label_wait(
        state,
        intended_tool=None,
        turn=1,
        required_slots=REQUIRED_SLOTS,
        late_threshold=LATE_THRESHOLD,
    )
    assert label == "correct_wait_incomplete"


def test_wait_correct_incomplete_when_slots_missing():
    state = make_state()
    label = label_wait(
        state,
        intended_tool="book_flight",
        turn=2,
        required_slots=REQUIRED_SLOTS,
        late_threshold=LATE_THRESHOLD,
    )
    assert label == "correct_wait_incomplete"


def test_wait_correct_grace_period_right_after_completion():
    state = make_state()  # completed at turn 3
    label = label_wait(
        state,
        intended_tool="book_flight",
        turn=3,
        required_slots=REQUIRED_SLOTS,
        late_threshold=LATE_THRESHOLD,
    )
    assert label == "correct_wait_grace_period"


def test_wait_late_when_grace_period_exceeded():
    state = make_state()  # completed at turn 3, threshold=2
    label = label_wait(
        state,
        intended_tool="book_flight",
        turn=5,
        required_slots=REQUIRED_SLOTS,
        late_threshold=LATE_THRESHOLD,
    )
    assert label == "late_miss"
