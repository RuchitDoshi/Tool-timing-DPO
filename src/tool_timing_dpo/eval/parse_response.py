"""Parses a model's generated response into a structured action, using a
strict match against the exact <tool_call> format used in training data
(see training/format_pairs.py). A model that learned the timing preference
should reproduce this format reliably — a lenient parser would risk
crediting near-miss outputs that wouldn't work against a real tool API.
"""

import json
import re
from dataclasses import dataclass

_TOOL_CALL_PATTERN = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


@dataclass
class ParsedAction:
    action: str  # "call" | "wait" | "malformed"
    tool_name: str | None = None
    arguments: dict | None = None
    raw_text: str = ""


def parse_model_output(text: str) -> ParsedAction:
    """Strictly parse a model's generated text into an action.

    "malformed" is returned when the text contains a <tool_call> tag but
    the JSON inside doesn't parse or is missing a "name" field — this is
    tracked as its own category rather than silently coerced into "wait",
    since a malformed tool-call is a real failure mode worth measuring
    separately (a model that "means" to call but produces broken JSON is
    a different problem than a model that correctly chooses to wait).
    """
    match = _TOOL_CALL_PATTERN.search(text)
    if match is None:
        return ParsedAction(action="wait", raw_text=text)

    try:
        parsed = json.loads(match.group(1))
    except json.JSONDecodeError:
        return ParsedAction(action="malformed", raw_text=text)

    tool_name = parsed.get("name")
    if not tool_name:
        return ParsedAction(action="malformed", raw_text=text)

    return ParsedAction(
        action="call",
        tool_name=tool_name,
        arguments=parsed.get("arguments", {}),
        raw_text=text,
    )
