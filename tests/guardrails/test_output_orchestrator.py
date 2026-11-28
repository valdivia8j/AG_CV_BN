"""El redactor real dentro del loop del agente: notas, varias rondas y timeout."""

import asyncio

from app.agent.events import AgentDone, AgentTextDelta
from app.agent.orchestrator import AgentConfig, Orchestrator
from app.agent.prompts import StaticPromptBuilder
from app.api.mapping import ToolChoice
from app.guardrails.output import REDACTED, StreamRedactor
from app.llm.base import Message, TextDelta, TextPart, ToolSpec
from app.llm.fake_provider import FakeProvider, FakeTurn
from app.tools.registry import ToolRegistry, ToolResult


class SearchTool:
    spec = ToolSpec("search_profile", "busca", {"type": "object"})

    async def run(self, args):
        return ToolResult(content="{}", result_ids=("profile",))


def _orch(**cfg) -> Orchestrator:
    return Orchestrator(
        tools=ToolRegistry([SearchTool()]),
        prompt=StaticPromptBuilder("sistema"),
        config=AgentConfig(**cfg),
        redactor_factory=lambda: StreamRedactor(
            allowed_emails=["contacto@example.com"], private_terms=[]
        ),
    )


async def _run(orch, provider):
    events = [
        ev
        async for ev in orch.run(
            provider=provider,
            model="m",
            history=[Message("user", [TextPart("hola")])],
            client_instructions=None,
            client_tools=[],
            tool_choice=ToolChoice(),
        )
    ]
    text = "".join(e.text for e in events if isinstance(e, AgentTextDelta))
    done = events[-1]
    assert isinstance(done, AgentDone)
    return text, done


async def test_redaction_count_is_reported_in_notes_across_rounds():
    provider = FakeProvider(
        [
            FakeTurn(text="Mi cel es 55 1234 5678.", tool_calls=[("search_profile", {})]),
            FakeTurn(text="Escribe a otra@empresa.com o a contacto@example.com."),
        ]
    )
    text, done = await _run(_orch(), provider)
    assert text == f"Mi cel es {REDACTED}.\n\nEscribe a {REDACTED} o a contacto@example.com."
    assert "output_redacted:2" in done.notes
    assert done.final_message is not None and done.final_message.text() == text


async def test_clean_answer_has_no_redaction_note():
    text, done = await _run(_orch(), FakeProvider([FakeTurn(text="Trabajé en OCR.")]))
    assert text == "Trabajé en OCR."
    assert not any(n.startswith("output_redacted") for n in done.notes)


async def test_timeout_drops_the_held_back_tail_instead_of_leaking_a_partial_pattern():
    class Stalls:
        name = "stalls"

        async def stream(self, req):
            yield TextDelta("Sigo contándote sobre mi experiencia profesional y mis estudios. " * 3)
            yield TextDelta("Mi teléfono es 55 12")  # prefijo de un número, retenido
            await asyncio.sleep(5)

    text, done = await _run(_orch(turn_timeout_s=0.2), Stalls())
    assert done.status == "incomplete" and done.incomplete_reason == "max_time"
    assert "55 12" not in text and "teléfono" not in text.split("estudios.")[-1]
