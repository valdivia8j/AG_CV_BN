from types import SimpleNamespace

import anthropic
import httpx2
import pytest

from app.llm.anthropic_provider import (
    FALLBACK_BETA,
    AnthropicProvider,
    from_anthropic_message,
    to_anthropic_messages,
    to_anthropic_system,
    to_anthropic_tools,
)
from app.llm.base import (
    ImagePart,
    LLMError,
    LLMRateLimitError,
    LLMRequest,
    Message,
    SystemBlock,
    TextDelta,
    TextPart,
    ToolCallPart,
    ToolResultPart,
    ToolSpec,
    TurnEnd,
    Usage,
)

SECRET = "sk-ant-secreto-1234567890"


class FakeStream:
    def __init__(self, events, final, enter_error=None, iter_error=None):
        self._events, self._final = events, final
        self._enter_error, self._iter_error = enter_error, iter_error

    async def __aenter__(self):
        if self._enter_error:
            raise self._enter_error
        return self

    async def __aexit__(self, *exc):
        return False

    def __aiter__(self):
        async def gen():
            for e in self._events:
                yield e
            if self._iter_error:
                raise self._iter_error

        return gen()

    async def get_final_message(self):
        return self._final


class FakeClient:
    def __init__(self, stream):
        self.calls = []

        def _stream(**params):
            self.calls.append(params)
            return stream

        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=_stream))


FINAL = SimpleNamespace(
    content=[
        SimpleNamespace(type="thinking", thinking="", signature="sig"),
        SimpleNamespace(type="text", text="Hola"),
        SimpleNamespace(
            type="tool_use",
            id="tu_1",
            name="search_profile",
            input={"query": "x", "section": "any"},
        ),
    ],
    stop_reason="tool_use",
    usage=SimpleNamespace(
        input_tokens=100,
        output_tokens=20,
        cache_read_input_tokens=80,
        cache_creation_input_tokens=None,
    ),
)

INTERNAL = ToolSpec(
    "search_profile",
    "busca",
    {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
)
CLIENT = ToolSpec("get_weather", "clima", {"type": "object"}, origin="client", strict=False)


def _req(**overrides) -> LLMRequest:
    base = {
        "model": "claude-sonnet-5-5",
        "system": [SystemBlock("core", cacheable=True), SystemBlock("cliente")],
        "messages": [Message("user", [TextPart("hola")])],
        "tools": [INTERNAL, CLIENT],
        "max_output_tokens": 1000,
        "effort": "low",
    }
    return LLMRequest(**{**base, **overrides})


async def _drain(provider, req=None):
    return [e async for e in provider.stream(req or _req())]


async def test_stream_maps_events_and_params():
    client = FakeClient(FakeStream([SimpleNamespace(type="text", text="Hola")], FINAL))
    provider = AnthropicProvider("k", client=client)
    events = await _drain(provider)
    assert events[0] == TextDelta("Hola")
    end = events[-1]
    assert isinstance(end, TurnEnd) and end.stop_reason == "tool_use"
    assert end.message.tool_calls() == [
        ToolCallPart("tu_1", "search_profile", {"query": "x", "section": "any"})
    ]
    assert end.message.provider_raw is FINAL.content
    assert end.message.provider_name == "anthropic"
    assert end.usage.cache_read_tokens == 80 and end.usage.cache_write_tokens == 0

    params = client.calls[0]
    assert params["model"] == "claude-sonnet-5-5"
    assert params["max_tokens"] == 1000
    assert params["output_config"] == {"effort": "low"}
    assert params["betas"] == [FALLBACK_BETA] and params["fallbacks"] == "default"
    assert params["cache_control"] == {"type": "ephemeral"}
    assert params["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in params["system"][1]
    assert "thinking" not in params and "temperature" not in params
    assert "tool_choice" not in params and "top_p" not in params
    tools = {t["name"]: t for t in params["tools"]}
    assert tools["search_profile"]["strict"] is True
    assert "strict" not in tools["get_weather"]


async def test_no_fallbacks_no_tools_no_effort():
    client = FakeClient(FakeStream([], FINAL))
    provider = AnthropicProvider("k", client=client, use_fallbacks=False)
    await _drain(provider, _req(tools=[], effort=None))
    params = client.calls[0]
    assert "betas" not in params and "fallbacks" not in params
    assert "tools" not in params and "output_config" not in params


async def test_empty_text_delta_is_skipped_and_non_text_events_ignored():
    events = [
        SimpleNamespace(type="text", text=""),
        SimpleNamespace(type="thinking", thinking="x"),
        SimpleNamespace(type="input_json", partial_json="{"),
        SimpleNamespace(type="text", text="A"),
    ]
    provider = AnthropicProvider("k", client=FakeClient(FakeStream(events, FINAL)))
    out = await _drain(provider)
    assert [e for e in out if isinstance(e, TextDelta)] == [TextDelta("A")]


def test_message_conversion():
    raw = [{"type": "text", "text": "nativo"}]
    msgs = [
        Message("user", [TextPart("hola"), ImagePart("data:image/png;base64,QUJD")]),
        Message("assistant", [TextPart("x")], provider_raw=raw, provider_name="anthropic"),
        Message(
            "assistant", [ToolCallPart("c1", "f", {"a": 1})], provider_raw=raw, provider_name="otro"
        ),
        Message("user", [ToolResultPart("c1", "falló", is_error=True)]),
    ]
    out = to_anthropic_messages(msgs)
    assert out[0]["content"][1] == {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": "QUJD"},
    }
    assert out[1]["content"] is raw
    assert out[2]["content"] == [{"type": "tool_use", "id": "c1", "name": "f", "input": {"a": 1}}]
    assert out[3]["content"] == [
        {"type": "tool_result", "tool_use_id": "c1", "content": "falló", "is_error": True}
    ]
    assert to_anthropic_tools([CLIENT])[0] == {
        "name": "get_weather",
        "description": "clima",
        "input_schema": {"type": "object"},
    }


def test_image_url_tool_result_ok_and_empty_message_placeholder():
    msgs = [
        Message("user", [ImagePart("https://x.test/a.png")]),
        Message("user", [ToolResultPart("c1", "ok")]),
        Message("user", [TextPart("")]),
    ]
    out = to_anthropic_messages(msgs)
    assert out[0]["content"] == [
        {"type": "image", "source": {"type": "url", "url": "https://x.test/a.png"}}
    ]
    assert out[1]["content"] == [{"type": "tool_result", "tool_use_id": "c1", "content": "ok"}]
    assert out[2]["content"][0]["type"] == "text" and out[2]["content"][0]["text"]


def test_system_cache_control_only_on_cacheable_blocks():
    out = to_anthropic_system([SystemBlock("a", cacheable=True), SystemBlock("b")])
    assert out == [
        {"type": "text", "text": "a", "cache_control": {"type": "ephemeral"}},
        {"type": "text", "text": "b"},
    ]


def _final(stop, content=None, usage=None):
    return SimpleNamespace(
        content=content or [SimpleNamespace(type="text", text="ok")],
        stop_reason=stop,
        usage=usage or SimpleNamespace(input_tokens=1, output_tokens=2),
    )


@pytest.mark.parametrize(
    ("stop", "expected"),
    [
        ("end_turn", "end_turn"),
        ("tool_use", "tool_use"),
        ("max_tokens", "max_tokens"),
        ("refusal", "refusal"),
        ("pause_turn", "other"),
        ("stop_sequence", "other"),
        (None, "other"),
    ],
)
def test_stop_reason_mapping(stop, expected):
    _, mapped, _ = from_anthropic_message(_final(stop))
    assert mapped == expected


def test_usage_mapping_with_cache_tokens_and_missing_fields():
    usage = SimpleNamespace(
        input_tokens=5,
        output_tokens=7,
        cache_read_input_tokens=11,
        cache_creation_input_tokens=13,
    )
    _, _, u = from_anthropic_message(_final("end_turn", usage=usage))
    assert u == Usage(5, 7, 11, 13)
    _, _, bare = from_anthropic_message(_final("end_turn", usage=SimpleNamespace()))
    assert bare == Usage()


def test_from_message_ignores_thinking_and_fallback_blocks_but_keeps_raw():
    content = [
        SimpleNamespace(type="fallback"),
        SimpleNamespace(type="thinking", thinking="", signature="s"),
        SimpleNamespace(type="text", text="uno"),
        SimpleNamespace(type="text", text=" dos"),
        SimpleNamespace(type="tool_use", id="t", name="n", input=None),
    ]
    msg, _, _ = from_anthropic_message(_final("tool_use", content))
    assert msg.text() == "uno dos"
    assert msg.tool_calls() == [ToolCallPart("t", "n", {})]
    assert msg.provider_raw is content


async def test_provider_raw_round_trip_within_tool_loop():
    first = FakeClient(FakeStream([], FINAL))
    end = (await _drain(AnthropicProvider("k", client=first)))[-1]
    follow_up = [
        Message("user", [TextPart("hola")]),
        end.message,
        Message("user", [ToolResultPart("tu_1", "resultado")]),
    ]
    second = FakeClient(FakeStream([], _final("end_turn")))
    await _drain(AnthropicProvider("k", client=second), _req(messages=follow_up))
    sent = second.calls[0]["messages"]
    assert sent[1] == {"role": "assistant", "content": FINAL.content}
    assert sent[1]["content"][0].type == "thinking"
    assert sent[2]["content"][0]["tool_use_id"] == "tu_1"


def _status_error(cls, status, headers=None):
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx2.Response(status, request=request, headers=headers)
    return cls("error", response=response, body=None)


async def _raises(error, where="enter"):
    kwargs = {"enter_error": error} if where == "enter" else {"iter_error": error}
    provider = AnthropicProvider(SECRET, client=FakeClient(FakeStream([], FINAL, **kwargs)))
    with pytest.raises(LLMError) as info:
        await _drain(provider)
    return info.value


async def test_error_mapping():
    err = await _raises(_status_error(anthropic.RateLimitError, 429))
    assert isinstance(err, LLMRateLimitError) and err.retryable is True and err.status == 429
    err = await _raises(_status_error(anthropic.InternalServerError, 500))
    assert not isinstance(err, LLMRateLimitError)
    assert err.retryable is True and err.status == 500


async def test_rate_limit_carries_retry_after():
    err = await _raises(_status_error(anthropic.RateLimitError, 429, {"retry-after": "7"}))
    assert isinstance(err, LLMRateLimitError) and err.retry_after == 7.0
    err = await _raises(_status_error(anthropic.RateLimitError, 429, {"retry-after": "manana"}))
    assert isinstance(err, LLMRateLimitError) and err.retry_after is None
    err = await _raises(_status_error(anthropic.RateLimitError, 429))
    assert isinstance(err, LLMRateLimitError) and err.retry_after is None


async def test_client_errors_are_not_retryable():
    for cls, status in [
        (anthropic.BadRequestError, 400),
        (anthropic.AuthenticationError, 401),
        (anthropic.NotFoundError, 404),
    ]:
        err = await _raises(_status_error(cls, status))
        assert err.retryable is False and err.status == status


async def test_timeout_and_connection_errors_are_retryable():
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    for error in (
        anthropic.APITimeoutError(request=request),
        anthropic.APIConnectionError(request=request),
    ):
        err = await _raises(error)
        assert err.retryable is True and err.status is None


async def test_mid_stream_errors_are_mapped_too():
    err = await _raises(_status_error(anthropic.InternalServerError, 529), where="iter")
    assert err.retryable is True and err.status == 529


async def test_api_key_never_leaks_in_errors_or_repr():
    stream = FakeStream([], FINAL, _status_error(anthropic.AuthenticationError, 401))
    provider = AnthropicProvider(SECRET, client=FakeClient(stream))
    with pytest.raises(LLMError) as info:
        await _drain(provider)
    assert SECRET not in str(info.value) and SECRET not in repr(info.value)
    assert SECRET not in repr(provider) and SECRET not in repr(vars(provider))


def test_default_client_is_built_with_key_retries_and_per_phase_timeout():
    provider = AnthropicProvider(SECRET, timeout_s=12.0)
    client = provider._client
    assert isinstance(client, anthropic.AsyncAnthropic)
    assert client.max_retries == 1
    assert client.timeout.read == 12.0 and client.timeout.connect == 5.0
    custom = AnthropicProvider(SECRET, max_retries=3, timeout_s=2.0)
    assert custom._client.max_retries == 3
    assert custom._client.timeout.connect == 2.0  # connect nunca excede timeout_s


def _sse_error(error_type, body="dict"):
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx2.Response(200, request=request)
    payload = {"type": "error", "error": {"type": error_type, "message": "x"}}
    if body == "str":
        payload = "event: error"
    elif body == "none":
        payload = None
    return anthropic.APIStatusError("error", response=response, body=payload)


@pytest.mark.parametrize(
    ("error_type", "retryable", "status"),
    [
        ("overloaded_error", True, 529),
        ("api_error", True, 500),
        ("rate_limit_error", True, 429),
        ("invalid_request_error", False, None),
        ("raro", False, None),
    ],
)
async def test_status_200_sse_error_events_are_classified_by_body(error_type, retryable, status):
    err = await _raises(_sse_error(error_type), where="iter")
    assert err.retryable is retryable and err.status == status
    assert isinstance(err, LLMRateLimitError) == (error_type == "rate_limit_error")


@pytest.mark.parametrize("body", ["str", "none"])
async def test_status_200_error_with_unusable_body_is_not_retryable(body):
    err = await _raises(_sse_error("x", body=body), where="iter")
    assert err.retryable is False and err.status is None


def test_whitespace_only_text_parts_are_skipped_and_empty_message_gets_placeholder():
    msgs = [
        Message("user", [TextPart("  \n\t"), TextPart("hola"), TextPart("   ")]),
        Message("assistant", [TextPart("   ")]),
        Message("user", [TextPart(" ")]),
    ]
    out = to_anthropic_messages(msgs)
    assert out[0]["content"] == [{"type": "text", "text": "hola"}]
    assert len(out) == 3  # el orden de roles se conserva
    for m in out[1:]:
        assert len(m["content"]) == 1 and m["content"][0]["text"].strip()


def test_empty_system_blocks_are_dropped():
    out = to_anthropic_system(
        [SystemBlock("", cacheable=True), SystemBlock("  "), SystemBlock("real", cacheable=True)]
    )
    assert out == [{"type": "text", "text": "real", "cache_control": {"type": "ephemeral"}}]


async def test_system_omitted_when_all_blocks_empty():
    client = FakeClient(FakeStream([], FINAL))
    await _drain(AnthropicProvider("k", client=client), _req(system=[SystemBlock(" ")]))
    assert "system" not in client.calls[0]


def test_system_cache_breakpoints_capped_at_three():
    blocks = [SystemBlock(f"b{i}", cacheable=True) for i in range(5)] + [SystemBlock("plain")]
    out = to_anthropic_system(blocks)
    marked = [b["text"] for b in out if "cache_control" in b]
    assert marked == ["b0", "b1", "b2"]
    assert [b["text"] for b in out] == ["b0", "b1", "b2", "b3", "b4", "plain"]


@pytest.mark.parametrize("stop", ["pause_turn", "model_context_window_exceeded", "rarisimo", None])
def test_unmapped_stop_reasons_are_logged_without_content(stop, caplog):
    with caplog.at_level("WARNING", logger="app.llm.anthropic_provider"):
        _, mapped, _ = from_anthropic_message(
            _final(stop, [SimpleNamespace(type="text", text="CONTENIDO-SECRETO")])
        )
    assert mapped == "other"
    assert len(caplog.records) == 1
    assert "stop_reason" in caplog.text and "CONTENIDO-SECRETO" not in caplog.text


def test_mapped_stop_reasons_do_not_log(caplog):
    with caplog.at_level("WARNING", logger="app.llm.anthropic_provider"):
        from_anthropic_message(_final("end_turn"))
    assert caplog.records == []
