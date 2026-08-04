"""Tests for the structural (rule-based) labeler.

This is the correctness backbone of the dataset (see CLAUDE.md) — labels here
must be provably correct by construction. Placeholder until Week 1 labeling
module is implemented; expand alongside src/tool_timing_dpo/labeling/structural.py.
"""


def test_placeholder_structural_labeler():
    # TODO: replace with real tests once structural.py is implemented.
    # Cover: all-required-slots-filled -> Correct, missing-slot -> Early,
    # filled-N-turns-ago-uncalled -> Late, mismatched-tool -> Wrong-tool.
    assert True
