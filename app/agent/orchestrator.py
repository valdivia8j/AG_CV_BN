"""Loop del agente: LLM → tools internas → LLM … hasta respuesta final o límite."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from collections import Counter
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from opentelemetry.context import Context
from opentelemetry.trace import Status, StatusCode

from app.agent.events import (
    AgentClientToolCall,
    AgentDone,
    AgentEvent,
    AgentTextDelta,
    AgentToolDone,
    AgentToolStarted,
)
from app.api.mapping import ToolChoice
from app.llm.base import (
    LLMError,
    LLMEvent,
    LLMProvider,
    LLMRequest,
    Message,
    Part,
    SystemBlock,
    TextDelta,
    TextPart,
    ToolCallPart,
    ToolResultPart,
    ToolSpec,
    TurnEnd,
    Usage,
)
from app.observability.logging import emit_event
from app.observability.tracing import in_span, tracer
from app.tools.registry import ToolRegistry, ToolResult

NO_INFO_FALLBACK = "No cuento con información suficiente sobre ese tema en el perfil disponible."
REFUSAL_TEXT = (
    "Prefiero no responder a eso. Puedo contarte sobre mi experiencia, habilidades, proyectos "
    "o formación."
)


TURN_SEPARATOR = "\n\n"

# Metadatos de tools que sí pueden ir a los spans. Lista cerrada: `retrieval.query` lleva el texto
# del usuario y nunca se exporta.
SPAN_SAFE_TOOL_META = frozenset({"retrieval.mode", "retrieval.section"})


@dataclass(frozen=True)
class AgentConfig:
    max_tool_iterations: int = 4
    turn_timeout_s: float = 60.0
    max_output_tokens: int = 4096
    effort: str | None = "low"


class SystemPromptBuilder(Protocol):
    def build(
        self, client_instructions: str | None, tool_hint: str | None
    ) -> list[SystemBlock]: ...


class Redactor(Protocol):
    redactions: list[str]

    def feed(self, text: str) -> str: ...

    def flush(self) -> str: ...


class PassthroughRedactor:
    def __init__(self) -> None:
        self.redactions: list[str] = []

    def feed(self, text: str) -> str:
        return text

    def flush(self) -> str:
        return ""


def tool_hint_for(choice: ToolChoice, offered: set[str]) -> str | None:
    """Pista de tool_choice; solo si la herramienta pedida existe entre las ofrecidas."""
    if choice.mode == "function" and choice.function_name in offered:
        return (
            f"En esta respuesta debes llamar a la herramienta `{choice.function_name}` del cliente."
        )
    if choice.mode == "required" and offered:
        return "En esta respuesta debes llamar al menos a una de las herramientas del cliente."
    if choice.mode == "auto" and offered:
        names = ", ".join(f"`{n}`" for n in sorted(offered))
        return (
            f"La aplicación cliente ofrece herramientas propias ({names}). Si la petición del "
            "usuario corresponde a una de ellas, llámala: no está fuera de alcance, aunque no "
            "trate del perfil, y no uses la frase de límite."
        )
    return None


def select_client_tools(tools: list[ToolSpec], choice: ToolChoice) -> list[ToolSpec]:
    if choice.mode == "none":
        return []
    if choice.allowed is not None:
        tools = [t for t in tools if t.name in choice.allowed]
    if choice.mode == "function" and choice.function_name:
        tools = [t for t in tools if t.name == choice.function_name]
    return tools


def summarize_args(args: dict[str, Any]) -> str:
    text = json.dumps(args, ensure_ascii=False)
    return text if len(text) <= 120 else text[:117] + "..."


async def bounded(stream: AsyncIterator[LLMEvent], deadline: float) -> AsyncGenerator[LLMEvent]:
    """Itera el stream del proveedor con fecha límite, sin ceder dentro de un cancel scope.

    Solo la fecha límite levanta TimeoutError: un TimeoutError propio del proveedor se
    convierte en LLMError para no confundirlo con max_time.
    """
    it = stream.__aiter__()

    async def next_event() -> LLMEvent:
        try:
            return await it.__anext__()
        except TimeoutError as exc:
            raise LLMError("Timeout del proveedor LLM", retryable=True) from exc

    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError
            try:
                event = await asyncio.wait_for(next_event(), timeout=remaining)
            except StopAsyncIteration:
                return
            yield event
    finally:
        aclose = getattr(it, "aclose", None)
        if aclose is not None:
            with contextlib.suppress(Exception):
                await aclose()


class Orchestrator:
    def __init__(
        self,
        *,
        tools: ToolRegistry,
        prompt: SystemPromptBuilder,
        config: AgentConfig,
        redactor_factory: Callable[[], Redactor] = PassthroughRedactor,
    ) -> None:
        self._tools = tools
        self._prompt = prompt
        self._config = config
        self._redactor_factory = redactor_factory

    @property
    def tool_names(self) -> set[str]:
        return self._tools.names()

    async def run(
        self,
        *,
        provider: LLMProvider,
        model: str,
        history: list[Message],
        client_instructions: str | None,
        client_tools: list[ToolSpec],
        tool_choice: ToolChoice,
        max_output_tokens: int | None = None,
        conversation_id: str | None = None,
        trace_context: Context | None = None,
    ) -> AsyncGenerator[AgentEvent]:
        cfg = self._config
        deadline = time.monotonic() + cfg.turn_timeout_s
        offered_client = select_client_tools(client_tools, tool_choice)
        client_names = {t.name for t in offered_client}
        tools = [*self._tools.specs(), *offered_client]
        system = self._prompt.build(client_instructions, tool_hint_for(tool_choice, client_names))
        messages = list(history)
        redactor = self._redactor_factory()
        text_out: list[str] = []
        usage = Usage()
        notes: list[str] = []
        client_calls: list[ToolCallPart] = []
        status: Literal["completed", "incomplete"] = "completed"
        reason: str | None = None
        iterations = 0
        llm_calls = 0

        while True:
            request = LLMRequest(
                model=model,
                system=system,
                messages=list(messages),  # copia: el loop sigue agregando mensajes
                tools=tools,
                # LLM_MAX_OUTPUT_TOKENS también topa lo que pide el cliente.
                max_output_tokens=min(
                    max_output_tokens or cfg.max_output_tokens, cfg.max_output_tokens
                ),
                effort=cfg.effort,
                conversation_id=conversation_id,
            )
            turn: TurnEnd | None = None
            turn_started = False
            timed_out = False
            llm_calls += 1
            # Span manual (no `start_as_current_span`): este generador cede eventos y su
            # cierre puede ocurrir desde otra tarea; el contexto no se adjunta a través de yields.
            llm_span = tracer.start_span("llm.call", context=trace_context)
            llm_span.set_attribute("gen_ai.operation.name", "chat")
            llm_span.set_attribute("gen_ai.provider.name", provider.name)
            llm_span.set_attribute("gen_ai.system", provider.name)
            llm_span.set_attribute("gen_ai.request.model", model)
            llm_span.set_attribute("gen_ai.request.max_tokens", request.max_output_tokens)
            llm_span.set_attribute("cvagent.iteration", iterations)
            started = time.monotonic()
            first_token_ms: int | None = None
            try:
                try:
                    # aclosing: si run() se cierra a medio stream, se cierra el del proveedor.
                    llm_stream = bounded(provider.stream(request), deadline)
                    async with contextlib.aclosing(llm_stream) as stream:
                        async for event in stream:
                            if isinstance(event, TextDelta):
                                if first_token_ms is None:
                                    first_token_ms = int((time.monotonic() - started) * 1000)
                                with in_span(llm_span):  # correlaciona los logs del redactor
                                    safe = redactor.feed(event.text)
                                if safe:
                                    if not turn_started and text_out:
                                        # preámbulo de una ronda con tools: separa los párrafos
                                        text_out.append(TURN_SEPARATOR)
                                        yield AgentTextDelta(TURN_SEPARATOR)
                                    turn_started = True
                                    text_out.append(safe)
                                    yield AgentTextDelta(safe)
                            else:
                                turn = event
                except TimeoutError:
                    # Sin redactor.flush(): lo retenido puede ser un patrón privado a medias;
                    # descartarlo es la dirección segura para la privacidad.
                    timed_out = True
                    llm_span.set_attribute("cvagent.timeout", True)
                if not timed_out:
                    with in_span(llm_span):
                        tail = redactor.flush()
                    if tail:
                        if not turn_started and text_out:
                            text_out.append(TURN_SEPARATOR)
                            yield AgentTextDelta(TURN_SEPARATOR)
                        text_out.append(tail)
                        yield AgentTextDelta(tail)
                    if turn is None:
                        raise LLMError("El proveedor terminó el stream sin TurnEnd")
                    llm_span.set_attribute("gen_ai.response.finish_reason", turn.stop_reason)
                    llm_span.set_attribute("gen_ai.usage.input_tokens", turn.usage.input_tokens)
                    llm_span.set_attribute("gen_ai.usage.output_tokens", turn.usage.output_tokens)
                    llm_span.set_attribute(
                        "cvagent.usage.cache_read_tokens", turn.usage.cache_read_tokens
                    )
                    llm_span.set_attribute(
                        "cvagent.usage.cache_write_tokens", turn.usage.cache_write_tokens
                    )
                if first_token_ms is not None:
                    llm_span.set_attribute("cvagent.ttft_ms", first_token_ms)
            except Exception as exc:
                # Solo el tipo: el mensaje del proveedor podría contener datos del request.
                llm_span.set_attribute("error.type", type(exc).__name__)
                llm_span.set_status(Status(StatusCode.ERROR))
                raise
            finally:
                llm_span.end()
            if timed_out:
                status, reason = "incomplete", "max_time"
                break
            assert turn is not None

            usage = usage + turn.usage
            messages.append(turn.message)
            if turn.stop_reason == "refusal":
                notes.append("refusal")
                break
            if turn.stop_reason == "max_tokens":
                status, reason = "incomplete", "max_output_tokens"
                break

            calls = turn.message.tool_calls()
            client_calls = [c for c in calls if c.name in client_names]
            internal = [c for c in calls if self._tools.has(c.name)]
            if client_calls:
                if internal:
                    notes.append("internal_calls_dropped")
                break
            unknown = [c for c in calls if not self._tools.has(c.name)]
            if not internal and not unknown:
                break
            if iterations >= cfg.max_tool_iterations:
                status, reason = "incomplete", "max_tool_calls"
                break
            iterations += 1

            results: list[Part] = []
            tools_timed_out = False
            for call in internal:
                yield AgentToolStarted(call.call_id, call.name, summarize_args(call.arguments))
                started = time.monotonic()
                result = await self._run_tool(call, deadline, trace_context)
                if result is None:
                    tools_timed_out = True
                    yield AgentToolDone(
                        call.call_id,
                        call.name,
                        (),
                        int((time.monotonic() - started) * 1000),
                        True,
                    )
                    break
                yield AgentToolDone(
                    call.call_id,
                    call.name,
                    tuple(result.result_ids),
                    int((time.monotonic() - started) * 1000),
                    result.is_error,
                )
                results.append(ToolResultPart(call.call_id, result.content, result.is_error))
            if tools_timed_out:
                status, reason = "incomplete", "max_time"
                break
            for call in unknown:
                results.append(
                    ToolResultPart(call.call_id, f"Herramienta desconocida: {call.name}", True)
                )
                notes.append(f"unknown_tool:{call.name}")
            messages.append(Message("user", results))

        if not text_out and not client_calls and status == "completed":
            filler = REFUSAL_TEXT if "refusal" in notes else NO_INFO_FALLBACK
            text_out.append(filler)
            yield AgentTextDelta(filler)
        if tool_choice.mode in ("required", "function") and not client_calls:
            notes.append("tool_choice_unsatisfied")
        if redactor.redactions:
            notes.append(f"output_redacted:{len(redactor.redactions)}")
            # Sin `yield` dentro: el redactor corre por deltas; aquí se resume qué disparó.
            with tracer.start_as_current_span("guardrail.output", context=trace_context) as gspan:
                gspan.set_attribute("cvagent.guardrail.redactions", len(redactor.redactions))
                gspan.set_attribute("cvagent.guardrail.kinds", sorted(Counter(redactor.redactions)))

        parts: list[Part] = []
        final_text = "".join(text_out)
        if final_text:
            parts.append(TextPart(final_text))
        for call in client_calls:
            yield AgentClientToolCall(
                call.call_id, call.name, json.dumps(call.arguments, ensure_ascii=False)
            )
            parts.append(call)
        yield AgentDone(
            status=status,
            incomplete_reason=reason,
            usage=usage,
            final_message=Message("assistant", parts) if parts else None,
            notes=tuple(notes),
            llm_calls=llm_calls,
        )

    async def _run_tool(
        self, call: ToolCallPart, deadline: float, trace_context: Context | None
    ) -> ToolResult | None:
        """Ejecuta una tool interna dentro de su span. None = se agotó el tiempo del turno.

        No cede eventos: aquí sí es seguro adjuntar el span (el retrieval cuelga de él).
        """
        span = tracer.start_span(f"tool.{call.name}", context=trace_context)
        try:
            with in_span(span):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError
                result = await asyncio.wait_for(
                    self._tools.execute(call.name, call.arguments), timeout=remaining
                )
                span.set_attribute("cvagent.tool.is_error", result.is_error)
                span.set_attribute("cvagent.tool.result_ids", list(result.result_ids))
                for key, value in result.meta.items():
                    if key in SPAN_SAFE_TOOL_META:
                        span.set_attribute(f"cvagent.{key}", str(value))
                if result.is_error:
                    emit_event("tool.error", logging.WARNING, tool=call.name)
                return result
        except TimeoutError:
            span.set_attribute("cvagent.timeout", True)
            span.set_attribute("cvagent.tool.is_error", True)
            return None
        finally:
            span.end()
