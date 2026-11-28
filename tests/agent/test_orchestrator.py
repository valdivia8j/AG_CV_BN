from app.agent.events import (
    AgentClientToolCall,
    AgentDone,
    AgentTextDelta,
    AgentToolDone,
    AgentToolStarted,
)
from app.agent.orchestrator import NO_INFO_FALLBACK, REFUSAL_TEXT, AgentConfig, Orchestrator
from app.agent.prompts import StaticPromptBuilder
from app.api.mapping import ToolChoice
from app.llm.base import Message, TextPart, ToolCallPart, ToolResultPart, ToolSpec
from app.llm.fake_provider import FakeProvider, FakeTurn
from app.tools.registry import ToolRegistry, ToolResult

CLIENT_TOOL = ToolSpec("get_weather", "clima", {"type": "object"}, origin="client", strict=False)


class SearchTool:
    spec = ToolSpec("search_profile", "busca", {"type": "object"})

    async def run(self, args):
        return ToolResult(content='{"results": []}', result_ids=("profile",))


def _orch(**cfg) -> Orchestrator:
    return Orchestrator(
        tools=ToolRegistry([SearchTool()]),
        prompt=StaticPromptBuilder("sistema"),
        config=AgentConfig(**cfg),
    )


async def _run(orch, provider, *, client_tools=(), choice=None, instructions=None, history=None):
    history = history or [Message("user", [TextPart("hola")])]
    choice = choice or ToolChoice()
    return [
        ev
        async for ev in orch.run(
            provider=provider,
            model="m",
            history=history,
            client_instructions=instructions,
            client_tools=list(client_tools),
            tool_choice=choice,
        )
    ]


async def test_text_only():
    events = await _run(_orch(), FakeProvider([FakeTurn(text="Hola, soy Nombre")]))
    assert "".join(e.text for e in events if isinstance(e, AgentTextDelta)) == "Hola, soy Nombre"
    done = events[-1]
    assert isinstance(done, AgentDone) and done.status == "completed"
    assert done.final_message.text() == "Hola, soy Nombre"


async def test_internal_tool_then_answer():
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[("search_profile", {"query": "ocr", "section": "any"})]),
            FakeTurn(text="Trabajé en OCR."),
        ]
    )
    events = await _run(_orch(), provider)
    kinds = [type(e) for e in events]
    assert AgentToolStarted in kinds and AgentToolDone in kinds
    second_request = provider.requests[1]
    last = second_request.messages[-1]
    assert last.role == "user" and isinstance(last.parts[0], ToolResultPart)
    assert events[-1].usage.input_tokens == 20


async def test_requests_snapshot_messages():
    provider = FakeProvider(
        [FakeTurn(tool_calls=[("search_profile", {"query": "x"})]), FakeTurn(text="ok")]
    )
    await _run(_orch(), provider)
    assert len(provider.requests[0].messages) == 1  # la copia no sigue creciendo
    assert len(provider.requests[1].messages) == 3


async def test_client_tool_call_ends_turn():
    provider = FakeProvider([FakeTurn(tool_calls=[("get_weather", {"city": "CDMX"})])])
    events = await _run(_orch(), provider, client_tools=[CLIENT_TOOL])
    call = next(e for e in events if isinstance(e, AgentClientToolCall))
    assert call.name == "get_weather" and call.arguments_json == '{"city": "CDMX"}'
    assert events[-1].final_message.tool_calls()[0].name == "get_weather"


async def test_max_tool_iterations_is_incomplete():
    turns = [
        FakeTurn(tool_calls=[("search_profile", {"query": "x", "section": "any"})])
        for _ in range(10)
    ]
    events = await _run(_orch(max_tool_iterations=2), FakeProvider(turns))
    assert events[-1].status == "incomplete"
    assert events[-1].incomplete_reason == "max_tool_calls"


async def test_timeout_is_incomplete():
    events = await _run(
        _orch(turn_timeout_s=0.05), FakeProvider([FakeTurn(text="tarde")], delay_s=0.5)
    )
    assert events[-1].status == "incomplete"
    assert events[-1].incomplete_reason == "max_time"


async def test_max_tokens_is_incomplete():
    events = await _run(_orch(), FakeProvider([FakeTurn(text="corta", stop_reason="max_tokens")]))
    assert events[-1].incomplete_reason == "max_output_tokens"


async def test_refusal_and_empty_answer_fallbacks():
    refusal = await _run(_orch(), FakeProvider([FakeTurn(stop_reason="refusal")]))
    assert refusal[-1].final_message.text() == REFUSAL_TEXT
    empty = await _run(_orch(), FakeProvider([FakeTurn(text="")]))
    assert empty[-1].final_message.text() == NO_INFO_FALLBACK


async def test_fallback_is_also_emitted_as_delta():
    # El ResponseBuilder arma la salida solo desde deltas: el fallback debe viajar como delta.
    events = await _run(_orch(), FakeProvider([FakeTurn(text="")]))
    deltas = "".join(e.text for e in events if isinstance(e, AgentTextDelta))
    assert deltas == NO_INFO_FALLBACK


async def test_tool_choice_filters_client_tools_and_adds_hint():
    provider = FakeProvider([FakeTurn(text="ok"), FakeTurn(text="ok"), FakeTurn(text="ok")])
    orch = _orch()
    await _run(orch, provider, client_tools=[CLIENT_TOOL], choice=ToolChoice("none"))
    assert [t.name for t in provider.requests[0].tools] == ["search_profile"]
    await _run(
        orch, provider, client_tools=[CLIENT_TOOL], choice=ToolChoice("auto", allowed=frozenset())
    )
    assert [t.name for t in provider.requests[1].tools] == ["search_profile"]
    events = await _run(
        orch,
        provider,
        client_tools=[CLIENT_TOOL],
        choice=ToolChoice("function", function_name="get_weather"),
    )
    system_text = " ".join(b.text for b in provider.requests[2].system)
    assert "get_weather" in system_text
    assert "tool_choice_unsatisfied" in events[-1].notes


async def test_client_instructions_go_in_delimited_section():
    provider = FakeProvider([FakeTurn(text="ok")])
    await _run(_orch(), provider, instructions="Responde corto")
    assert provider.requests[0].system[0].text == "sistema"
    section = provider.requests[0].system[1].text
    assert "<client_instructions>\nResponde corto\n</client_instructions>" in section


async def test_unknown_tool_returns_error_result():
    provider = FakeProvider([FakeTurn(tool_calls=[("inventada", {})]), FakeTurn(text="ok")])
    events = await _run(_orch(), provider)
    result = provider.requests[1].messages[-1].parts[0]
    assert result.is_error is True
    assert "unknown_tool:inventada" in events[-1].notes


async def test_tolerates_history_with_text_and_tool_call_in_one_assistant_message():
    history = [
        Message("user", [TextPart("hola")]),
        Message(
            "assistant",
            [TextPart("busco"), ToolCallPart("c1", "get_weather", {"city": "CDMX"})],
        ),
        Message("user", [ToolResultPart("c1", "soleado")]),
    ]
    provider = FakeProvider([FakeTurn(text="Hace sol")])
    events = await _run(_orch(), provider, client_tools=[CLIENT_TOOL], history=history)
    assert events[-1].final_message.text() == "Hace sol"
    assert provider.requests[0].messages[1].parts[1].name == "get_weather"


async def test_redactor_is_applied():
    class Upper:
        def __init__(self):
            self.redactions = []

        def feed(self, text):
            if "secreto" in text:
                self.redactions.append("term")
            return text.replace("secreto", "[x]")

        def flush(self):
            return ""

    orch = Orchestrator(
        tools=ToolRegistry([]),
        prompt=StaticPromptBuilder("s"),
        config=AgentConfig(),
        redactor_factory=Upper,
    )
    events = await _run(orch, FakeProvider([FakeTurn(text="un secreto")]))
    assert events[-1].final_message.text() == "un [x]"
    assert "output_redacted:1" in events[-1].notes
