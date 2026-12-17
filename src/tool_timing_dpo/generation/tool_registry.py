"""Loads the 13 tool schemas and renders them into a system-prompt tool
listing, shared by training data prep and eval inference so both see
the exact same tool context.
"""

import yaml

TOOLS_FILE = "src/tool_timing_dpo/schemas/tools.yaml"


def load_tool_schemas(path: str = TOOLS_FILE) -> list[dict]:
    with open(path) as f:
        data = yaml.safe_load(f)
    return data["tools"]


def render_tools_system_message(tools: list[dict]) -> str:
    lines = [
        "You are a voice assistant with access to the following tools. "
        "When the user has provided all required information for a tool, "
        "call it using this exact format:\n"
        '<tool_call>\n{"name": "<tool_name>", "arguments": {...}}\n</tool_call>\n'
        "If required information is still missing, respond naturally and "
        "wait — do not call the tool yet.\n\nAvailable tools:"
    ]
    for tool in tools:
        required = ", ".join(tool["required"]) or "none"
        optional = ", ".join(tool.get("optional", [])) or "none"
        lines.append(f"- {tool['name']}(required: {required}; optional: {optional})")
    return "\n".join(lines)
