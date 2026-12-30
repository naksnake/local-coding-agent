import pytest

from localcode.parsing import ArgError, extract_text_tool_calls, parse_args, validate_args

SCHEMA = {"properties": {"p": {"type": "string"}, "n": {"type": "integer"},
                         "b": {"type": "boolean"}}, "required": ["p"]}


def test_parse_args_variants():
    assert parse_args('{"a": 1}') == {"a": 1}
    assert parse_args("") == {}
    assert parse_args('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_args('"{\\"a\\": 1}"') == {"a": 1}  # double-encoded


@pytest.mark.parametrize("raw", ['{"a": ', "[1]", "not json"])
def test_parse_args_bad(raw):
    with pytest.raises(ArgError):
        parse_args(raw)


def test_validate_missing_and_coerce():
    _, err = validate_args(SCHEMA, {"n": 1})
    assert "missing" in err and "p" in err
    out, err = validate_args(SCHEMA, {"p": "x", "n": "5", "b": "true", "junk": 1})
    assert err is None and out == {"p": "x", "n": 5, "b": True}
    _, err = validate_args(SCHEMA, {"p": "x", "n": "abc"})
    assert "integer" in err


def test_text_fallback():
    text = 'ok <tool_call>{"name": "read_file", "arguments": {"path": "a"}}</tool_call> bye'
    clean, calls = extract_text_tool_calls(text)
    assert clean == "ok  bye" and calls[0].name == "read_file"
    assert parse_args(calls[0].arguments) == {"path": "a"}


def test_text_fallback_malformed_and_multi():
    _, calls = extract_text_tool_calls('<tool_call>{oops</tool_call>'
                                       '<tool_call>{"name":"glob","parameters":{"pattern":"*"}}</tool_call>')
    assert calls[0].name == "" and calls[1].name == "glob"
    _, calls = extract_text_tool_calls('<tool_call>{"name": "a", "arguments": {}}')  # unterminated
    assert calls[0].name == "a"
