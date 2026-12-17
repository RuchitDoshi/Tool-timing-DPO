from tool_timing_dpo.eval.parse_response import parse_model_output


def test_parses_valid_tool_call():
    text = '<tool_call>\n{"name": "book_flight", "arguments": {"destination": "Chicago"}}\n</tool_call>'
    result = parse_model_output(text)

    assert result.action == "call"
    assert result.tool_name == "book_flight"
    assert result.arguments == {"destination": "Chicago"}


def test_parses_wait_response():
    text = "Got it, let me know when you have the rest of the details."
    result = parse_model_output(text)

    assert result.action == "wait"
    assert result.tool_name is None


def test_malformed_json_inside_tool_call_tag():
    text = "<tool_call>\n{not valid json}\n</tool_call>"
    result = parse_model_output(text)

    assert result.action == "malformed"


def test_tool_call_missing_name_field():
    text = '<tool_call>\n{"arguments": {"destination": "Chicago"}}\n</tool_call>'
    result = parse_model_output(text)

    assert result.action == "malformed"


def test_tool_call_with_no_arguments_still_parses():
    text = '<tool_call>\n{"name": "check_order_status", "arguments": {}}\n</tool_call>'
    result = parse_model_output(text)

    assert result.action == "call"
    assert result.arguments == {}
