from app.agent.events import (
    AgentClientToolCall,
    AgentDone,
    AgentTextDelta,
    AgentToolDone,
    AgentToolStarted,
)
from app.api.errors import model_error
from app.api.resource import RESPONSE_ID_RE, ResponseContext, new_id
from app.api.response_builder import ResponseBuilder
from app.api.schemas import CreateResponseRequest
from app.llm.base import Message, TextPart, ToolCallPart, Usage
from tests.contract.schema import RESPONSE_SCHEMA, assert_valid, streaming_event_schema
from tests.helpers import parse_sse

REQUIRED_FIELDS = {
    "id", "object", "created_at", "completed_at", "status", "incomplete_details", "model",
    "previous_response_id", "instructions", "output", "error", "tools", "tool_choice", "truncation",
    "parallel_tool_calls", "text", "top_p", "presence_penalty", "frequency_penalty", "top_logprobs",
    "temperature", "reasoning", "usage", "max_output_tokens", "max_tool_calls", "store",
    "background", "service_tier", "metadata", "safety_identifier", "prompt_cache_key",
}  # fmt: skip


def _builder(**req) -> ResponseBuilder:
    ctx = ResponseContext(
        id=new_id("resp"),
        created_at=1_700_000_000,
        model="cv-agent",
        request=CreateResponseRequest.model_validate({"input": "hola", **req}),
    )
    return ResponseBuilder(ctx)


def _done(text: str = "Hola mundo", status="completed", reason=None) -> AgentDone:
    msg = Message("assistant", [TextPart(text)]) if text else None
    return AgentDone(
        status=status, incomplete_reason=reason, usage=Usage(100, 20, 50, 0), final_message=msg
    )


def _types(chunks: list[str]) -> list[str]:
    return [e["type"] for e in parse_sse("".join(chunks))]


def test_new_id_format():
    assert RESPONSE_ID_RE.fullmatch(new_id("resp"))


def test_text_flow_order_and_sequence():
    b = _builder()
    chunks = b.start()
    chunks += b.on_event(AgentTextDelta("Hola"))
    chunks += b.on_event(AgentTextDelta(" mundo"))
    chunks += b.on_event(_done())
    events = parse_sse("".join(chunks))
    assert [e["type"] for e in events] == [
        "response.created", "response.in_progress",
        "response.output_item.added", "response.content_part.added",
        "response.output_text.delta", "response.output_text.delta",
        "response.output_text.done", "response.content_part.done", "response.output_item.done",
        "response.completed",
    ]  # fmt: skip
    assert [e["sequence_number"] for e in events] == list(range(len(events)))
    final = events[-1]["response"]
    assert final["status"] == "completed"
    assert final["output"][0]["content"][0]["text"] == "Hola mundo"
    assert final["output"][0]["phase"] == "final_answer"
    assert final["usage"]["input_tokens_details"]["cached_tokens"] == 50


def test_resource_has_all_required_fields_and_validates():
    b = _builder()
    b.start()
    b.on_event(AgentTextDelta("Hola"))
    b.on_event(_done("Hola"))
    resource = b.resource
    assert REQUIRED_FIELDS <= set(resource)
    assert_valid(RESPONSE_SCHEMA, resource)


def test_tool_extension_events():
    b = _builder()
    types = _types(
        b.start()
        + b.on_event(AgentToolStarted("c1", "search_profile", '{"query":"ocr"}'))
        + b.on_event(AgentToolDone("c1", "search_profile", ("profile",), 12, False))
    )
    assert types[-2:] == ["cvagent:tool_call.started", "cvagent:tool_call.done"]


def test_client_function_call_flow():
    b = _builder(tools=[{"type": "function", "name": "get_weather"}])
    chunks = b.start() + b.on_event(AgentClientToolCall("c1", "get_weather", '{"city":"CDMX"}'))
    done = AgentDone(
        "completed",
        None,
        Usage(1, 1),
        Message("assistant", [ToolCallPart("c1", "get_weather", {"city": "CDMX"})]),
    )
    chunks += b.on_event(done)
    assert _types(chunks)[2:] == [
        "response.output_item.added", "response.function_call_arguments.delta",
        "response.function_call_arguments.done", "response.output_item.done", "response.completed",
    ]  # fmt: skip
    item = b.resource["output"][0]
    assert item["type"] == "function_call"
    assert item["arguments"] == '{"city":"CDMX"}'
    assert item["status"] == "completed"
    assert_valid(RESPONSE_SCHEMA, b.resource)


def test_incomplete_flow_marks_item_incomplete():
    b = _builder()
    chunks = (
        b.start()
        + b.on_event(AgentTextDelta("Parcial"))
        + b.on_event(_done("Parcial", "incomplete", "max_time"))
    )
    assert _types(chunks)[-1] == "response.incomplete"
    assert b.resource["status"] == "incomplete"
    assert b.resource["incomplete_details"] == {"reason": "max_time"}
    assert b.resource["output"][0]["status"] == "incomplete"


def test_fail_flow():
    b = _builder()
    chunks = b.start() + b.fail(model_error())
    events = parse_sse("".join(chunks))
    assert [e["type"] for e in events][-2:] == ["error", "response.failed"]
    assert events[-2]["error"]["type"] == "model_error"
    assert b.resource["status"] == "failed"


# --- Contrato: cada evento SSE estándar y el eco del request validan contra el OpenAPI ---


def _assert_events_valid(chunks: list[str]) -> list[dict]:
    events = parse_sse("".join(chunks))
    for ev in events:
        schema = streaming_event_schema(ev["type"])
        if schema is None:
            assert ev["type"].startswith("cvagent:"), f"evento sin esquema: {ev['type']}"
            continue
        assert_valid(schema, ev)
    return events


def test_every_streamed_event_validates_against_openapi():
    text = _builder()
    _assert_events_valid(
        text.start()
        + text.on_event(AgentToolStarted("c0", "search_profile", '{"query":"ocr"}'))
        + text.on_event(AgentToolDone("c0", "search_profile", ("profile",), 12, False))
        + text.on_event(AgentTextDelta("Hola"))
        + text.on_event(_done("Hola"))
    )

    call = _builder(tools=[{"type": "function", "name": "get_weather"}])
    _assert_events_valid(
        call.start()
        + call.on_event(AgentTextDelta("Consulto el clima."))
        + call.on_event(AgentClientToolCall("c1", "get_weather", '{"city":"CDMX"}'))
        + call.on_event(AgentDone("completed", None, Usage(1, 1), None))
    )
    assert [i["type"] for i in call.resource["output"]] == ["message", "function_call"]

    partial = _builder()
    _assert_events_valid(
        partial.start()
        + partial.on_event(AgentTextDelta("Parcial"))
        + partial.on_event(_done("Parcial", "incomplete", "max_time"))
    )

    failed = _builder()
    events = _assert_events_valid(failed.start() + failed.fail(model_error()))
    assert events[-1]["response"]["error"]["code"] == "model_unavailable"


def test_resource_echoes_request_fields_in_schema_shape():
    b = _builder(
        instructions="Sé breve.",
        tools=[{"type": "function", "name": "get_weather", "parameters": {"type": "object"}}],
        tool_choice={
            "type": "allowed_tools",
            "tools": [{"type": "function", "name": "get_weather"}],
        },
        reasoning={"effort": "low"},
        text={"verbosity": "low"},
        metadata={"k": "v"},
        store=False,
        max_output_tokens=512,
        temperature=0.2,
    )
    b.start()
    b.on_event(_done("Hola"))
    resource = b.resource
    assert_valid(RESPONSE_SCHEMA, resource)
    assert resource["instructions"] == "Sé breve."
    assert resource["tools"][0]["name"] == "get_weather"
    assert resource["tools"][0]["parameters"] == {"type": "object"}
    assert resource["tool_choice"]["type"] == "allowed_tools"
    assert resource["reasoning"]["effort"] == "low"
    assert resource["text"]["format"] == {"type": "text"}
    assert resource["text"]["verbosity"] == "low"
    assert resource["metadata"] == {"k": "v"}
    assert resource["store"] is False
    assert resource["max_output_tokens"] == 512
    assert resource["temperature"] == 0.2


# --- Endurecimiento (revisión T6) ---


def test_no_second_terminal_event():
    done = _builder()
    done.start()
    done.on_event(AgentTextDelta("Hola"))
    done.on_event(_done("Hola"))
    assert done.fail(model_error()) == []
    assert done.on_event(AgentTextDelta("más")) == []
    assert done.on_event(_done("otra")) == []
    assert done.resource["status"] == "completed"
    assert done.resource["error"] is None

    failed = _builder()
    failed.start()
    failed.fail(model_error())
    assert failed.fail(model_error()) == []
    assert failed.on_event(AgentTextDelta("tarde")) == []
    assert failed.on_event(_done("tarde")) == []
    assert failed.resource["status"] == "failed"
    assert failed.done is None


def test_fail_closes_open_message_before_error():
    b = _builder()
    chunks = b.start() + b.on_event(AgentTextDelta("Parcial")) + b.fail(model_error())
    events = _assert_events_valid(chunks)
    assert [e["type"] for e in events][-5:] == [
        "response.output_text.done", "response.content_part.done", "response.output_item.done",
        "error", "response.failed",
    ]  # fmt: skip
    assert [e["sequence_number"] for e in events] == list(range(len(events)))
    assert events[-3]["item"]["status"] == "incomplete"
    failed = events[-1]["response"]
    assert [i["status"] for i in failed["output"]] == ["incomplete"]
    assert failed["output"][0]["content"][0]["text"] == "Parcial"


def test_resource_from_off_spec_input_still_validates():
    b = _builder(
        tools=[
            {
                "type": "function",
                "name": "get_weather",
                "description": 123,
                "parameters": "x",
                "strict": "yes",
            }
        ],
        tool_choice={
            "type": "allowed_tools",
            "mode": "bogus",
            "tools": [{"type": "function", "name": "get_weather"}],
        },
        reasoning={"effort": "minimal", "summary": "bogus"},
        text={"verbosity": "loud"},
    )
    b.start()
    b.on_event(_done("Hola"))
    resource = b.resource
    assert_valid(RESPONSE_SCHEMA, resource)
    assert resource["tools"][0]["description"] is None
    assert resource["tools"][0]["parameters"] is None
    assert resource["tools"][0]["strict"] is None
    assert resource["tool_choice"]["mode"] == "auto"
    assert resource["reasoning"] == {"effort": None, "summary": None}
    assert "verbosity" not in resource["text"]  # VerbosityEnum no es nullable: se omite

    for choice in ("bogus", {"type": "web_search"}, {"type": "function", "name": 7}):
        odd = _builder(tool_choice=choice)
        odd.start()
        assert_valid(RESPONSE_SCHEMA, odd.resource)

    ok = _builder(reasoning={"effort": "xhigh", "summary": "auto"}, text={"verbosity": "high"})
    assert ok.resource["reasoning"] == {"effort": "xhigh", "summary": "auto"}
    assert ok.resource["text"]["verbosity"] == "high"
