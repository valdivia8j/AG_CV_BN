import pytest

from app.llm.base import (
    LLMRequest,
    Message,
    SystemBlock,
    TextDelta,
    TextPart,
    ToolCallPart,
    TurnEnd,
    Usage,
)
from app.llm.fake_provider import FakeProvider, FakeTurn


def _req() -> LLMRequest:
    return LLMRequest(
        model="m",
        system=[SystemBlock("s")],
        messages=[Message("user", [TextPart("hola")])],
        tools=[],
    )


async def _collect(provider, req):
    return [ev async for ev in provider.stream(req)]


async def test_streams_text_then_turn_end():
    provider = FakeProvider([FakeTurn(text="Hola mundo")])
    events = await _collect(provider, _req())
    deltas = [e.text for e in events if isinstance(e, TextDelta)]
    assert "".join(deltas) == "Hola mundo"
    end = events[-1]
    assert isinstance(end, TurnEnd)
    assert end.stop_reason == "end_turn"
    assert end.message.text() == "Hola mundo"
    assert provider.requests[0].model == "m"


async def test_tool_calls_produce_tool_use_stop():
    provider = FakeProvider(
        [FakeTurn(tool_calls=[("search_profile", {"query": "ocr", "section": "any"})])]
    )
    end = (await _collect(provider, _req()))[-1]
    assert end.stop_reason == "tool_use"
    call = end.message.tool_calls()[0]
    assert isinstance(call, ToolCallPart)
    assert call.name == "search_profile"
    assert call.arguments == {"query": "ocr", "section": "any"}


async def test_default_turn_when_script_exhausted():
    provider = FakeProvider()
    end = (await _collect(provider, _req()))[-1]
    assert end.message.text() == "Respuesta de prueba."


async def test_error_is_raised():
    provider = FakeProvider(error=RuntimeError("boom"))
    with pytest.raises(RuntimeError):
        await _collect(provider, _req())


def test_usage_addition():
    total = Usage(1, 2, 3, 4) + Usage(10, 20, 30, 40)
    assert total == Usage(11, 22, 33, 44)
