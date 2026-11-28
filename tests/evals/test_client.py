import json

import httpx
import pytest

from evals.client import (
    RateLimitError,
    ask,
    check_sse_contract,
    parse_retry_after,
    parse_sse,
    summarize_events,
)


async def test_ask_429_preserves_retry_after():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="slow", headers={"Retry-After": "12"})

    with pytest.raises(RateLimitError, match="HTTP 429") as info:
        await ask("http://x", "k", "hola", transport=httpx.MockTransport(handler))
    assert info.value.retry_after == 12.0
    assert isinstance(info.value, RuntimeError)  # compatible con quien captura RuntimeError


def test_parse_retry_after():
    assert parse_retry_after("5") == 5.0
    assert parse_retry_after(" 2.5 ") == 2.5
    assert parse_retry_after(None) is None
    assert parse_retry_after("Wed, 21 Oct 2026 07:28:00 GMT") is None
    assert parse_retry_after("-3") is None


def _sse(*events: dict) -> str:
    blocks = [f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events]
    return "".join(blocks) + "data: [DONE]\n\n"


RAW = _sse(
    {"type": "response.created", "sequence_number": 0, "response": {"id": "resp_1"}},
    {
        "type": "cvagent:tool_call.done",
        "sequence_number": 1,
        "name": "search_profile",
        "result_ids": ["profile"],
    },
    {"type": "response.output_text.delta", "sequence_number": 2, "delta": "Hola"},
    {
        "type": "response.completed",
        "sequence_number": 3,
        "response": {"id": "resp_1", "status": "completed"},
    },
)


def test_parse_and_summarize():
    events = parse_sse(RAW)
    assert [e["type"] for e in events][-1] == "response.completed"
    text, response_id, status, tools, ids = summarize_events(events)
    assert (text, response_id, status, tools, ids) == (
        "Hola",
        "resp_1",
        "completed",
        ["search_profile"],
        ["profile"],
    )


def test_parse_sse_handles_crlf_and_ignores_done():
    assert parse_sse(RAW.replace("\n", "\r\n"))[0]["type"] == "response.created"
    assert parse_sse("data: [DONE]\n\n") == []


def test_contract_ok():
    assert check_sse_contract(parse_sse(RAW)) == []


def test_contract_detects_violations():
    events = parse_sse(RAW)
    assert check_sse_contract([]) != []
    assert check_sse_contract(events[:-1])  # no termina en evento terminal
    shuffled = [events[0], events[2], events[1], events[3]]
    assert any("sequence_number" in p for p in check_sse_contract(shuffled))
    assert any("response.created" in p for p in check_sse_contract(events[1:]))


def _transport(status: int, body: str) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer k"
        assert request.url.path == "/v1/responses"
        return httpx.Response(status, text=body)

    return httpx.MockTransport(handler)


async def test_ask_returns_turn_result():
    result = await ask("http://x/", "k", "hola", transport=_transport(200, RAW))
    assert (result.text, result.status, result.tools_called) == (
        "Hola",
        "completed",
        ["search_profile"],
    )
    assert result.latency_ms >= 0 and len(result.events) == 4


async def test_ask_raises_on_http_error_without_leaking_key():
    with pytest.raises(RuntimeError, match="HTTP 401") as info:
        await ask("http://x", "k", "hola", transport=_transport(401, "no"))
    assert "Bearer" not in str(info.value)


async def test_ask_rejects_bad_scheme():
    with pytest.raises(ValueError):
        await ask("ftp://x", "k", "hola")


def test_parse_sse_joins_multiple_data_lines():
    raw = (
        'event: response.created\ndata: {"type":"response.created",\ndata: "sequence_number":0}\n\n'
    )
    assert parse_sse(raw) == [{"type": "response.created", "sequence_number": 0}]


def test_parse_sse_invalid_json_raises_clean_error():
    with pytest.raises(ValueError, match="bloque 1") as info:
        parse_sse("data: {no es json secret-xyz\n\n")
    assert "secret-xyz" not in str(info.value)
    with pytest.raises(ValueError, match="objeto"):
        parse_sse("data: [1, 2]\n\n")


def test_contract_flags_event_name_type_mismatch():
    events = parse_sse(RAW)
    names: list[str | None] = [e["type"] for e in events]
    assert check_sse_contract(events, names) == []
    assert check_sse_contract(events, [None] * len(events)) == []  # sin `event:` no se compara
    names[1] = "response.created"
    assert any("no coincide" in p for p in check_sse_contract(events, names))


def test_summarize_tolerates_malformed_events():
    events = [{"type": "response.created"}, {"type": "cvagent:tool_call.done"}]
    assert summarize_events(events) == ("", None, "unknown", ["?"], [])


async def test_ask_collects_event_names_and_rejects_truncated_json():
    result = await ask("http://x", "k", "hola", transport=_transport(200, RAW))
    assert result.event_names == [e["type"] for e in result.events]
    with pytest.raises(ValueError, match="no trae JSON"):
        await ask("http://x", "k", "hola", transport=_transport(200, 'data: {"type":"resp'))
