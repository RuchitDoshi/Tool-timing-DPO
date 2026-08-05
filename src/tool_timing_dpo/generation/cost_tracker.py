"""Shared cumulative cost tracker for LiteLLM calls.

Both llm_judge.judge_sufficiency and surface_realism.generate_turn_text
record into this after each call, so a full dataset-generation run can
report total spend at the end.
"""

import litellm


class CostTracker:
    def __init__(self):
        self.total_cost = 0.0
        self.call_count = 0

    def record(self, response) -> float:
        try:
            cost = litellm.completion_cost(completion_response=response)
        except Exception:
            # Some proxy/model combos don't have pricing registered in
            # litellm's cost map — fail soft rather than crash a long run.
            cost = 0.0
        self.total_cost += cost
        self.call_count += 1
        return cost

    def summary(self) -> str:
        return f"{self.call_count} calls, ${self.total_cost:.4f} total"


cost_tracker = CostTracker()
