import asyncio
import time

import pytest

from app.agent.events import AgentTextDelta, AgentToolDone, AgentToolStarted
from app.agent.orchestrator import AgentConfig, Orchestrator
from app.agent.prompts import StaticPromptBuilder
from app.api.mapping import ToolChoice
from app.llm.base import (
    LLMError,
    Message,
    TextDelta,
    TextPart,
    ToolCallPart,
    ToolResultPart,
    ToolSpec,
    TurnEnd,
    Usage,
)
from app.llm.fake_provider import FakeProvider, FakeTurn
from app.tools.registry import ToolRegistry, ToolResult

CLIENT_TOOL = ToolSpec("get_weather", "clima", {"type": "object"}, origin="client", strict=False)


class SearchTool:
    spec = ToolSpec("search_profile", "busca", {"type": "object"})

    async def run(self, args):
        return ToolResult(content='{"results": []}', result_ids=("profile",))


class HangingTool:
    spec = ToolSpec("search_profile", "busca", {"type": "object"})

    async def run(self, args):
        await asyncio.sleep(5)
        return ToolResult(content="nunca")


class RaisingTool:
    spec = ToolSpec("search_profile", "busca", {"type": "object"})

    async def run(self, args):
        raise ValueError("boom")


class TimelineTool:
    spec = ToolSpec("get_timeline", "linea", {"type": "object"})

    async def run(self, args):
        return ToolResult(content="[]", result_ids=("timeline",))


def _orch(*tools, **cfg) -> Orchestrator:
    return Orchestrator(
        tools=ToolRegistry(list(tools) or [SearchTool()]),
        prompt=StaticPromptBuilder("sistema"),
        config=AgentConfig(**cfg),
    )


def _kwargs(client_tools=(), choice=None):
    return {
        "model": "m",
        "history": [Message("user", [TextPart("hola")])],
        "client_instructions": None,
        "client_tools": list(client_tools),
        "tool_choice": choice or ToolChoice(),
    }


async def _run(orch, provider, **kw):
    return [ev async for ev in orch.run(provider=provider, **_kwargs(**kw))]


async def test_hanging_internal_tool_is_bounded_by_turn_deadline():
    provider = FakeProvider([FakeTurn(tool_calls=[("search_profile", {"query": "x"})])])
    started = time.monotonic()
    events = await _run(_orch(HangingTool(), turn_timeout_s=0.1), provider)
    assert time.monotonic() - started < 2
    assert events[-1].status == "incomplete" and events[-1].incomplete_reason == "max_time"
    done = next(e for e in events if isinstance(e, AgentToolDone))
    assert done.is_error is True
    assert len(provider.requests) == 1  # no vuelve al LLM después del timeout


async def test_separator_between_preamble_and_final_answer():
    provider = FakeProvider(
        [
            FakeTurn(text="Voy a buscar.", tool_calls=[("search_profile", {"query": "x"})]),
            FakeTurn(text="Trabajé en OCR."),
        ]
    )
    events = await _run(_orch(), provider)
    deltas = "".join(e.text for e in events if isinstance(e, AgentTextDelta))
    assert deltas == "Voy a buscar.\n\nTrabajé en OCR."
    assert events[-1].final_message.text() == deltas


async def test_closing_run_early_closes_provider_stream():
    closed = asyncio.Event()

    class Slow:
        name = "slow"

        async def stream(self, req):
            try:
                yield TextDelta("uno")
                await asyncio.sleep(5)
                yield TextDelta("dos")
            finally:
                closed.set()

    gen = _orch().run(provider=Slow(), **_kwargs())
    first = await gen.__anext__()
    assert isinstance(first, AgentTextDelta)
    await gen.aclose()
    assert closed.is_set()


async def test_provider_own_timeout_is_not_reported_as_max_time():
    class TimesOut:
        name = "t"

        async def stream(self, req):
            raise TimeoutError("del proveedor")
            yield  # pragma: no cover

    with pytest.raises(LLMError):
        await _run(_orch(), TimesOut())


async def test_tool_hint_only_for_offered_tools():
    provider = FakeProvider([FakeTurn(text="ok"), FakeTurn(text="ok"), FakeTurn(text="ok")])
    orch = _orch()
    unknown = ToolChoice("function", function_name="inventada")
    events = await _run(orch, provider, client_tools=[CLIENT_TOOL], choice=unknown)
    assert "inventada" not in " ".join(b.text for b in provider.requests[0].system)
    assert "tool_choice_unsatisfied" in events[-1].notes
    await _run(orch, provider, client_tools=[], choice=ToolChoice("required"))
    assert len(provider.requests[1].system) == 1  # sin pista
    await _run(orch, provider, client_tools=[CLIENT_TOOL], choice=ToolChoice("required"))
    assert "debes llamar" in provider.requests[2].system[1].text


async def test_client_call_mixed_with_internal_calls_notes_dropped():
    calls = [("search_profile", {"query": "x"}), ("get_weather", {"city": "CDMX"})]
    provider = FakeProvider([FakeTurn(tool_calls=calls)])
    events = await _run(_orch(), provider, client_tools=[CLIENT_TOOL])
    assert "internal_calls_dropped" in events[-1].notes
    assert not any(isinstance(e, AgentToolStarted) for e in events)
    assert [c.name for c in events[-1].final_message.tool_calls()] == ["get_weather"]


async def test_parallel_internal_calls_all_executed_in_one_user_message():
    calls = [("search_profile", {"query": "x"}), ("get_timeline", {})]
    provider = FakeProvider([FakeTurn(tool_calls=calls), FakeTurn(text="listo")])
    events = await _run(_orch(SearchTool(), TimelineTool()), provider)
    names = [e.name for e in events if isinstance(e, AgentToolDone)]
    assert names == ["search_profile", "get_timeline"]
    last = provider.requests[1].messages[-1]
    assert last.role == "user" and len(last.parts) == 2
    assert all(isinstance(p, ToolResultPart) for p in last.parts)


async def test_internal_tool_exception_becomes_error_result_for_the_model():
    provider = FakeProvider(
        [FakeTurn(tool_calls=[("search_profile", {"query": "x"})]), FakeTurn(text="ok")]
    )
    events = await _run(_orch(RaisingTool()), provider)
    result = provider.requests[1].messages[-1].parts[0]
    assert isinstance(result, ToolResultPart) and result.is_error is True
    assert "ValueError" in result.content
    assert next(e for e in events if isinstance(e, AgentToolDone)).is_error is True
    assert events[-1].status == "completed"


async def test_llm_request_count_at_iteration_cap():
    turns = [FakeTurn(tool_calls=[("search_profile", {"query": "x"})]) for _ in range(10)]
    provider = FakeProvider(turns)
    events = await _run(_orch(max_tool_iterations=4), provider)
    assert len(provider.requests) == 5  # 4 rondas de tools + 1 que ya no se atiende
    assert len([e for e in events if isinstance(e, AgentToolDone)]) == 4
    assert events[-1].incomplete_reason == "max_tool_calls"


async def test_provider_raw_is_forwarded_in_followup_request():
    raw = object()

    class Raw:
        name = "raw"

        def __init__(self):
            self.requests = []

        async def stream(self, req):
            self.requests.append(req)
            if len(self.requests) == 1:
                msg = Message(
                    "assistant",
                    [ToolCallPart("c1", "search_profile", {"query": "x"})],
                    provider_raw=raw,
                    provider_name="raw",
                )
                yield TurnEnd("tool_use", msg, Usage())
            else:
                yield TurnEnd("end_turn", Message("assistant", [TextPart("ok")]), Usage())

    provider = Raw()
    await _run(_orch(), provider)
    assistant = provider.requests[1].messages[-2]
    assert assistant.provider_raw is raw and assistant.provider_name == "raw"


async def test_auto_mode_with_client_tools_tells_model_to_call_matching_tool():
    provider = FakeProvider([FakeTurn(text="ok"), FakeTurn(text="ok")])
    orch = _orch()
    await _run(orch, provider, client_tools=[CLIENT_TOOL])
    system = provider.requests[0].system
    assert system[0].cacheable is True and system[0].text == "sistema"
    hint = system[1].text
    assert system[1].cacheable is False
    assert "get_weather" in hint and "fuera de alcance" in hint
    # sin herramientas del cliente no hay sección extra
    await _run(orch, provider, client_tools=[])
    assert len(provider.requests[1].system) == 1


async def test_auto_mode_hint_absent_when_tool_choice_none():
    provider = FakeProvider([FakeTurn(text="ok")])
    await _run(_orch(), provider, client_tools=[CLIENT_TOOL], choice=ToolChoice("none"))
    assert len(provider.requests[0].system) == 1
