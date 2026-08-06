"""Converts PreferencePair records into (prompt, chosen, rejected) text
triples for DPO training — see docs/project-doc.md Section 4.

"Call" actions are rendered as Qwen2.5's actual tool-call format, since
that's the literal behavior DPO needs to shape, not a paraphrase of it.
"Wait" actions are rendered as a short natural clarifying/acknowledging
response, sampled from a small pool to avoid DPO overfitting to one
literal phrase.
"""

import json
import random

_WAIT_RESPONSES = [
    "Got it, let me know when you have the rest of the details.",
    "Sure — anything else I should know before I go ahead?",
    "Okay, I'm listening.",
    "No problem, take your time.",
    "Understood — go ahead whenever you're ready.",
]


def _render_tool_call(tool_name: str, known_slots: dict[str, str]) -> str:
    call = {"name": tool_name, "arguments": known_slots}
    return f"<tool_call>\n{json.dumps(call)}\n</tool_call>"


def _render_wait(rng: random.Random) -> str:
    return rng.choice(_WAIT_RESPONSES)


def _render_action(
    action: str,
    tool_name: str,
    known_slots: dict[str, str],
    rng: random.Random,
    invoked_tool_name: str = "",
    implied_slots: dict[str, str] | None = None,
) -> str:
    if action == "call":
        called_tool = invoked_tool_name or tool_name
        # A real agent proceeding on implicit sufficiency uses whatever it
        # inferred — merge implied values in so the rendered call isn't
        # missing an argument the judge explicitly reasoned was present.
        args = {**known_slots, **(implied_slots or {})}
        return _render_tool_call(called_tool, args)
    return _render_wait(rng)


def build_prompt(transcript: str, tool_name: str) -> str:
    """Minimal prompt — extend with system/tool-schema context once wired
    into the actual DPOTrainer input format."""
    return transcript or f"(scripted conversation turn — tool: {tool_name})"


def format_pair(pair, seed: int = 0) -> dict[str, str]:
    """Convert one PreferencePair into a DPOTrainer-ready record."""
    rng = random.Random(f"{seed}_{pair.scenario_id}_{pair.turn}")
    prompt = build_prompt(pair.transcript, pair.tool_name)

    chosen = _render_action(
        pair.chosen_action,
        pair.tool_name,
        pair.known_slots_snapshot,
        rng,
        implied_slots=pair.implied_slots_snapshot,
    )
    rejected = _render_action(
        pair.rejected_action,
        pair.tool_name,
        pair.known_slots_snapshot,
        rng,
        invoked_tool_name=pair.invoked_tool_name,
        implied_slots=pair.implied_slots_snapshot,
    )

    return {"prompt": prompt, "chosen": chosen, "rejected": rejected}
