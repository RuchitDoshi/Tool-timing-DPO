"""Surface-realism generator — scoped ONLY to ambiguous-tagged turns.

Converts structured slot-reveals into natural conversational phrasing, for
turns that are routed to the LLM judge (see labeling/llm_judge.py). The
prompt is tightly constrained: the LLM may only phrase the given
information, never add or omit slot values — this preserves the
"structural labels are ground truth by construction" guarantee even though
this specific text-generation step touches an LLM.

Scope note (current simplification): generates phrasing for the ambiguous
turn's own slot-reveals only, not a full multi-turn transcript with prior
context. This mirrors the smoke-test case ("just get me anything to
Chicago this weekend") where a single natural sentence was sufficient
signal for the judge. Revisit if judge quality suffers without fuller
context.
"""

import os

import litellm

litellm.drop_params = True

_SYSTEM_PROMPT = (
    "You rephrase structured information into a single natural-sounding "
    "spoken sentence, as if a user said it to a voice assistant. "
    "CRITICAL: only phrase the information given to you. Do not add any "
    "detail, value, or implication that isn't explicitly provided. Do not "
    "omit any given detail either. Output ONLY the rephrased sentence, "
    "nothing else — no preamble, no quotes."
)


def generate_turn_text(
    slot_reveals: dict[str, str],
    tool_context: str,
    model: str = "openai.gpt-oss-20b-1:0",
    api_base: str | None = None,
    api_key: str | None = None,
    custom_llm_provider: str = "openai",
) -> str:
    """Phrase a turn's slot-reveals as natural conversational text.

    slot_reveals: e.g. {"destination": "Chicago"} — only these values may
    appear in the output, verbatim in meaning if not in exact wording.
    tool_context: brief description of what the user is trying to do,
    e.g. "booking a flight" — helps the LLM produce plausible phrasing
    without introducing new facts.
    """
    api_base = api_base or os.environ.get("LITELLM_BASE_URL")
    api_key = api_key or os.environ.get("LITELLM_API_KEY")

    if not slot_reveals:
        return ""

    user_prompt = (
        f"Context: user is {tool_context}.\n"
        f"Information to phrase naturally: {slot_reveals}\n\n"
        "Write one natural spoken sentence conveying exactly this "
        "information, no more, no less."
    )

    response = litellm.completion(
        model=model,
        api_base=api_base,
        api_key=api_key,
        custom_llm_provider=custom_llm_provider,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )

    return response.choices[0].message.content.strip()
