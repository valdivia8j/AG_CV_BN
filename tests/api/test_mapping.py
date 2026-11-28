import pytest

from app.api.errors import APIError
from app.api.mapping import map_client_tools, map_input, parse_tool_choice
from app.llm.base import ImagePart, TextPart, ToolCallPart, ToolResultPart

LIMITS = {"max_items": 50, "max_text_chars": 8000}


def test_string_input_becomes_user_message():
    m = map_input("hola", None, **LIMITS)
    assert len(m.messages) == 1
    assert m.messages[0].role == "user"
    assert m.messages[0].parts == [TextPart("hola")]
    assert m.client_instructions is None


def test_items_roles_and_instructions():
    items = [
        {"type": "message", "role": "developer", "content": "Sé breve."},
        {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "¿Quién eres?"}],
        },
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Soy..."}],
        },
        {"role": "user", "content": "¿Y tu experiencia?"},
    ]
    m = map_input(items, "Responde en español.", **LIMITS)
    assert [msg.role for msg in m.messages] == ["user", "assistant", "user"]
    assert m.client_instructions == "Responde en español.\n\nSé breve."


def test_consecutive_same_role_messages_are_merged():
    m = map_input(
        [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}], None, **LIMITS
    )
    assert len(m.messages) == 1
    assert m.messages[0].parts == [TextPart("a"), TextPart("b")]


def test_function_call_roundtrip_items():
    items = [
        {"role": "user", "content": "clima"},
        {
            "type": "function_call",
            "call_id": "c1",
            "name": "get_weather",
            "arguments": '{"city": "CDMX"}',
        },
        {"type": "function_call_output", "call_id": "c1", "output": "22C"},
    ]
    m = map_input(items, None, **LIMITS)
    assert m.messages[1].parts == [ToolCallPart("c1", "get_weather", {"city": "CDMX"})]
    assert m.messages[2].parts == [ToolResultPart("c1", "22C")]


def test_image_part_and_rejections():
    ok = map_input(
        [{"role": "user", "content": [{"type": "input_image", "image_url": "https://x/y.png"}]}],
        None,
        **LIMITS,
    )
    assert ok.messages[0].parts == [ImagePart("https://x/y.png")]
    with pytest.raises(APIError):
        map_input(
            [
                {
                    "role": "user",
                    "content": [{"type": "input_image", "image_url": "file:///etc/passwd"}],
                }
            ],
            None,
            **LIMITS,
        )
    with pytest.raises(APIError):
        map_input(
            [{"role": "user", "content": [{"type": "input_file", "file_url": "https://x"}]}],
            None,
            **LIMITS,
        )


def test_ignored_items_are_reported():
    m = map_input(
        [{"type": "reasoning", "summary": []}, {"role": "user", "content": "hola"}], None, **LIMITS
    )
    assert m.ignored_item_types == ["reasoning"]


def test_limits():
    with pytest.raises(APIError) as e:
        map_input("x" * 8001, None, **LIMITS)
    assert e.value.code == "limit_exceeded"
    with pytest.raises(APIError):
        map_input([{"role": "user", "content": "a"}] * 51, None, **LIMITS)


def test_client_tools_and_tool_choice():
    tools = map_client_tools(
        [{"type": "function", "name": "get_weather", "parameters": {"type": "object"}}]
    )
    assert tools[0].origin == "client"
    assert tools[0].strict is False
    with pytest.raises(APIError):
        map_client_tools([{"type": "web_search"}])
    names = {"get_weather"}
    assert parse_tool_choice(None, names).mode == "auto"
    assert parse_tool_choice("none", names).mode == "none"
    assert parse_tool_choice("required", names).mode == "required"
    fn = parse_tool_choice({"type": "function", "name": "get_weather"}, names)
    assert (fn.mode, fn.function_name) == ("function", "get_weather")
    allowed = parse_tool_choice(
        {
            "type": "allowed_tools",
            "mode": "auto",
            "tools": [{"type": "function", "name": "get_weather"}],
        },
        names,
    )
    assert allowed.allowed == frozenset({"get_weather"})
    with pytest.raises(APIError):
        parse_tool_choice({"type": "function", "name": "no_existe"}, names)


def _code(exc: pytest.ExceptionInfo[APIError]) -> tuple[int, str | None, str | None]:
    return exc.value.status, exc.value.code, exc.value.param


def test_function_call_arguments_must_be_string():
    item = {"type": "function_call", "call_id": "c1", "name": "f", "arguments": {"a": 1}}
    with pytest.raises(APIError) as e:
        map_input([item], None, **LIMITS)
    assert _code(e) == (400, "invalid_body", "input[0].arguments")
    with pytest.raises(APIError) as e:
        map_input([{**item, "arguments": 3}], None, **LIMITS)
    assert e.value.status == 400
    with pytest.raises(APIError) as e:
        map_input([{**item, "arguments": "{bad"}], None, **LIMITS)
    assert e.value.status == 400
    ok = map_input([{**item, "arguments": ""}], None, **LIMITS)
    assert ok.messages[0].parts == [ToolCallPart("c1", "f", {})]


def test_missing_call_id_or_name_rejected():
    with pytest.raises(APIError) as e:
        map_input([{"type": "function_call", "name": "f", "arguments": "{}"}], None, **LIMITS)
    assert _code(e) == (400, "invalid_body", "input[0].call_id")
    with pytest.raises(APIError) as e:
        map_input([{"type": "function_call", "call_id": "c", "arguments": "{}"}], None, **LIMITS)
    assert e.value.param == "input[0].name"
    with pytest.raises(APIError) as e:
        map_input(
            [{"type": "function_call", "call_id": "c", "name": "bad name!", "arguments": "{}"}],
            None,
            **LIMITS,
        )
    assert e.value.param == "input[0].name"
    with pytest.raises(APIError) as e:
        map_input([{"type": "function_call_output", "output": "x"}], None, **LIMITS)
    assert e.value.param == "input[0].call_id"


def test_non_string_text_rejected():
    items = [{"role": "user", "content": [{"type": "input_text", "text": None}]}]
    with pytest.raises(APIError) as e:
        map_input(items, None, **LIMITS)
    assert e.value.status == 400
    assert e.value.param == "input[0].content[0].text"
    with pytest.raises(APIError):
        map_input([{"role": "user", "content": [{"type": "input_text"}]}], None, **LIMITS)


def test_instructions_limit():
    assert map_input("hi", "x" * 8000, **LIMITS).client_instructions == "x" * 8000
    with pytest.raises(APIError) as e:
        map_input("hi", "x" * 9000, **LIMITS)
    assert _code(e) == (400, "limit_exceeded", "instructions")


def test_nested_content_part_limit_boundary():
    def build(n: int):
        return [{"role": "user", "content": [{"type": "input_text", "text": "x" * n}]}]

    map_input(build(8000), None, **LIMITS)
    with pytest.raises(APIError) as e:
        map_input(build(8001), None, **LIMITS)
    assert e.value.code == "limit_exceeded"


def test_item_count_boundary():
    items = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}] * 25
    assert len(items) == 50
    map_input(items, None, **LIMITS)
    with pytest.raises(APIError) as e:
        map_input([*items, {"role": "user", "content": "c"}], None, **LIMITS)
    assert e.value.code == "limit_exceeded"


def test_unknown_item_type_rejected():
    with pytest.raises(APIError) as e:
        map_input([{"type": "mystery"}], None, **LIMITS)
    assert _code(e) == (400, "invalid_body", "input[0].type")


def test_function_call_output_limit_including_json_form():
    big = {"type": "function_call_output", "call_id": "c", "output": "x" * 8001}
    with pytest.raises(APIError) as e:
        map_input([big], None, **LIMITS)
    assert e.value.code == "limit_exceeded"
    nested = {**big, "output": [{"t": "x" * 8001}]}
    with pytest.raises(APIError) as e:
        map_input([nested], None, **LIMITS)
    assert e.value.code == "limit_exceeded"


def test_data_url_image_validation():
    def img(url: str):
        return [{"role": "user", "content": [{"type": "input_image", "image_url": url}]}]

    ok = map_input(img("data:image/png;base64,AAAA"), None, **LIMITS)
    assert ok.messages[0].parts == [ImagePart("data:image/png;base64,AAAA")]
    bad_urls = (
        "data:image/svg+xml;base64,AAAA",
        "data:image/png,AAAA",
        "data:image/",
        "http://x/y.png",
    )
    for bad in bad_urls:
        with pytest.raises(APIError):
            map_input(img(bad), None, **LIMITS)


def test_allowed_tools_malformed_is_400_and_mode_none():
    names = {"get_weather"}
    for bad in (
        {"type": "allowed_tools", "tools": 3},
        {"type": "allowed_tools", "tools": [3]},
        {"type": "allowed_tools", "tools": [{"type": "function"}]},
        {"type": "function", "name": ["x"]},
    ):
        with pytest.raises(APIError) as e:
            parse_tool_choice(bad, names)
        assert e.value.status == 400
    tools = [{"type": "function", "name": "get_weather"}]
    tc = parse_tool_choice({"type": "allowed_tools", "mode": "none", "tools": tools}, names)
    assert (tc.mode, tc.allowed) == ("none", frozenset({"get_weather"}))
    req = parse_tool_choice({"type": "allowed_tools", "mode": "required", "tools": tools}, names)
    assert req.mode == "required"


def test_user_merge_puts_tool_results_first():
    items = [
        {"role": "user", "content": "clima"},
        {"type": "function_call", "call_id": "c1", "name": "f", "arguments": "{}"},
        {"role": "user", "content": "además dime la hora"},
        {"type": "function_call_output", "call_id": "c1", "output": "22C"},
    ]
    m = map_input(items, None, **LIMITS)
    assert [x.role for x in m.messages] == ["user", "assistant", "user"]
    assert m.messages[2].parts == [ToolResultPart("c1", "22C"), TextPart("además dime la hora")]
