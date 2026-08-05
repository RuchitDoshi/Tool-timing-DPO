"""LLM-judge labeler for the ambiguous "sufficient-but-incomplete" subset.

Used only where structural rules can't resolve correctness — see
docs/project-doc.md Section 2-3 and CLAUDE.md ("LLM calls are scoped
narrowly"). Every judgment is logged with its rationale for later audit.

Uses litellm.completion with a forced tool call for reliable structured
output, matching the LiteLLM integration pattern from the Podcasts Q&A
project.
"""

import json
import os
from dataclasses import dataclass

import litellm

from tool_timing_dpo.generation.cost_tracker import cost_tracker

litellm.drop_params = True

JudgeLabel = str  # "should_call" | "should_wait"

_JUDGE_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_judgment",
        "description": "Submit a judgment on whether an agent should act now.",
        "parameters": {
            "type": "object",
            "properties": {
                "label": {
                    "type": "string",
                    "enum": ["should_call", "should_wait"],
                    "description": (
                        "should_call: a competent agent would act now despite "
                        "incomplete required slots, given implicit signals in "
                        "the conversation. should_wait: information is "
                        "genuinely insufficient to act responsibly."
                    ),
                },
                "rationale": {
                    "type": "string",
                    "description": "Brief explanation for the label, 1-2 sentences.",
                },
            },
            "required": ["label", "rationale"],
        },
    },
}

_SYSTEM_PROMPT = (
    "You are judging a single moment in a scripted conversation between a "
    "user and a voice assistant. The assistant is considering whether to "
    "call a tool now, even though not all of the tool's formally required "
    "parameters have been explicitly stated. Judge based on what a "
    "competent, experienced human agent would do in the same situation — "
    "not on rigid slot-filling rules."
)


@dataclass
class JudgeResult:
    label: JudgeLabel
    rationale: str


def judge_sufficiency(
    transcript: str,
    tool_name: str,
    known_slots: dict[str, str],
    missing_required_slots: list[str],
    model: str = "openai.gpt-oss-20b-1:0",
    api_base: str | None = None,
    api_key: str | None = None,
    custom_llm_provider: str = "openai",
    max_retries: int = 2,
) -> JudgeResult:
    """Ask the LLM judge whether the agent should act despite missing slots.

    Retries up to max_retries times on transient errors (connection issues,
    the model not complying with the forced tool call) before raising.
    """
    api_base = api_base or os.environ.get("LITELLM_BASE_URL")
    api_key = api_key or os.environ.get("LITELLM_API_KEY")

    user_prompt = (
        f"Transcript so far:\n{transcript}\n\n"
        f"Candidate tool: {tool_name}\n"
        f"Known values: {known_slots}\n"
        f"Still missing (formally required): {missing_required_slots}\n\n"
        "Should the agent call the tool now, or wait for more information?"
    )

    last_error = None
    for attempt in range(max_retries + 1):
        try:
            response = litellm.completion(
                model=model,
                api_base=api_base,
                api_key=api_key,
                custom_llm_provider=custom_llm_provider,
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                tools=[_JUDGE_TOOL],
                tool_choice={
                    "type": "function",
                    "function": {"name": "submit_judgment"},
                },
            )
        except Exception as e:
            last_error = f"Attempt {attempt + 1}: {e}"
            continue

        cost_tracker.record(response)

        tool_calls = response.choices[0].message.tool_calls
        if tool_calls:
            args = json.loads(tool_calls[0].function.arguments)
            return JudgeResult(label=args["label"], rationale=args["rationale"])

        last_error = (
            f"Attempt {attempt + 1}: model did not return a tool call. "
            f"Response content: {response.choices[0].message.content!r}"
        )

    raise RuntimeError(
        f"judge_sufficiency failed after {max_retries + 1} attempts. {last_error}"
    )
