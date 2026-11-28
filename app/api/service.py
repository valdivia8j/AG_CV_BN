"""Caso de uso de POST /v1/responses: preparar, ejecutar (JSON o SSE) y persistir."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import time
from collections.abc import AsyncGenerator, AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.trace import Span, Status, StatusCode

from app.agent.events import AgentDone, AgentEvent, AgentTextDelta, AgentToolDone
from app.agent.orchestrator import Orchestrator
from app.agent.prompts import PROMPT_VERSION
from app.api.errors import (
    APIError,
    invalid,
    model_error,
    not_found_previous,
    rate_limited,
    request_rejected,
    server_error,
)
from app.api.mapping import ToolChoice, map_client_tools, map_input, parse_tool_choice
from app.api.resource import RESPONSE_ID_RE, ResponseContext, new_id
from app.api.response_builder import ResponseBuilder
from app.api.schemas import CreateResponseRequest
from app.api.sse import SSEWriter
from app.config import Settings
from app.guardrails.input import detect_injection, last_user_text
from app.llm.base import (
    LLMError,
    LLMProvider,
    LLMRateLimitError,
    Message,
    ToolResultPart,
    ToolSpec,
    Usage,
)
from app.llm.registry import ModelResolver, ProviderRegistry, ResolvedModel
from app.observability.logging import emit_event, estimate_cost_usd, log_event, truncate
from app.observability.redaction import redact_preview
from app.observability.tracing import add_span_event, in_span, tracer
from app.state.store import ResponseStore, StoredResponse

logger = logging.getLogger("cv-agent")


@dataclass
class PreparedTurn:
    ctx: ResponseContext
    provider: LLMProvider
    resolved: ResolvedModel
    history: list[Message]
    client_instructions: str | None
    client_tools: list[ToolSpec]
    tool_choice: ToolChoice
    store_enabled: bool
    max_output_tokens: int | None
    model_fell_back: bool = False
    ignored_item_types: list[str] = field(default_factory=list)
    guardrail_flags: list[str] = field(default_factory=list)
    # Estado local (no el span, que puede no grabar): ya se registró completed/incomplete/failed.
    outcome_recorded: bool = False


def check_tool_pairing(history: list[Message]) -> None:
    """Cada function_call_output debe responder a un function_call del mensaje previo y cada
    function_call debe tener su salida en el mensaje siguiente (lo exige el proveedor LLM)."""
    for i, msg in enumerate(history):
        previous = history[i - 1] if i > 0 else None
        following = history[i + 1] if i + 1 < len(history) else None
        answered_ids = {p.call_id for p in msg.parts if isinstance(p, ToolResultPart)}
        if answered_ids:
            call_ids = {c.call_id for c in previous.tool_calls()} if previous else set()
            if previous is None or previous.role != "assistant" or answered_ids - call_ids:
                raise invalid(
                    "function_call_output does not match a preceding function_call (call_id).",
                    code="unmatched_function_call_output",
                    param="input",
                )
        pending = {c.call_id for c in msg.tool_calls()}
        if pending:
            outputs = (
                {p.call_id for p in following.parts if isinstance(p, ToolResultPart)}
                if following and following.role == "user"
                else set()
            )
            if pending - outputs:
                raise invalid(
                    "function_call without a matching function_call_output.",
                    code="missing_function_call_output",
                    param="input",
                )


class ResponseService:
    def __init__(
        self,
        *,
        orchestrator: Orchestrator,
        resolver: ModelResolver,
        providers: ProviderRegistry,
        store: ResponseStore,
        settings: Settings,
    ) -> None:
        self.orchestrator = orchestrator
        self.resolver = resolver
        self.providers = providers
        self.store = store
        self.settings = settings

    async def load_previous(self, previous_response_id: str | None) -> list[Message]:
        """Historial de `previous_response_id` (vacío si no se indica; 404 si no existe)."""
        if not previous_response_id:
            return []
        if not RESPONSE_ID_RE.fullmatch(previous_response_id):
            raise not_found_previous(previous_response_id)
        previous = await self.store.get(previous_response_id)
        if previous is None:
            raise not_found_previous(previous_response_id)
        return list(previous.messages)

    async def prepare(
        self, req: CreateResponseRequest, *, output_tokens_cap: int | None = None
    ) -> PreparedTurn:
        if req.background:
            raise invalid(
                "background mode is not supported.",
                code="unsupported_parameter",
                param="background",
            )
        resolved, fell_back = self.resolver.resolve(req.model)
        mapped = map_input(
            req.input,
            req.instructions,
            max_items=self.settings.max_input_items,
            max_text_chars=self.settings.max_text_chars,
        )
        history = await self.load_previous(req.previous_response_id)
        history += mapped.messages
        if not history or history[-1].role != "user":
            raise invalid(
                "input must end with a user message or a function_call_output.", param="input"
            )
        check_tool_pairing(history)

        client_tools = map_client_tools(req.tools)
        conflicts = {t.name for t in client_tools} & self.orchestrator.tool_names
        if conflicts:
            raise invalid(
                f"Tool names reserved by the agent: {sorted(conflicts)}",
                code="tool_name_conflict",
                param="tools",
            )
        tool_choice = parse_tool_choice(req.tool_choice, {t.name for t in client_tools})
        self._log_ignored(req, mapped.ignored_item_types, resolved.alias if fell_back else None)
        ctx = ResponseContext(
            id=new_id("resp"), created_at=int(time.time()), model=resolved.alias, request=req
        )
        # Sin `await` ni `yield` dentro: es seguro adjuntar el span (y correlacionar el log).
        with tracer.start_as_current_span("guardrail.input") as guard_span:
            guardrail_flags = detect_injection(last_user_text(history))
            guard_span.set_attribute("cvagent.response_id", ctx.id)
            guard_span.set_attribute("cvagent.guardrail.flags", guardrail_flags)
            if guardrail_flags:
                # Solo se registra (no se bloquea) y sin repetir el texto del usuario en el log.
                emit_event(
                    "guardrail.injection_suspected",
                    logging.WARNING,
                    response_id=ctx.id,
                    patterns=guardrail_flags,
                )
        return PreparedTurn(
            ctx=ctx,
            provider=self.providers.get(resolved.provider),
            resolved=resolved,
            history=history,
            client_instructions=mapped.client_instructions,
            client_tools=client_tools,
            tool_choice=tool_choice,
            store_enabled=req.store is not False,
            max_output_tokens=(
                req.max_output_tokens
                if output_tokens_cap is None
                else min(req.max_output_tokens or output_tokens_cap, output_tokens_cap)
            ),
            model_fell_back=fell_back,
            ignored_item_types=mapped.ignored_item_types,
            guardrail_flags=guardrail_flags,
        )

    @staticmethod
    def _log_ignored(
        req: CreateResponseRequest, ignored_items: list[str], fallback_alias: str | None
    ) -> None:
        """Traza lo que se acepta pero no se honra (el recurso siempre refleja text.format=text)."""
        fmt = (req.text or {}).get("format")
        fmt_type = fmt.get("type") if isinstance(fmt, dict) else None
        if fmt_type not in (None, "text"):
            logger.info("text_format_ignored", extra={"format_type": str(fmt_type)})
        if ignored_items:
            logger.info("input_items_ignored", extra={"item_types": ignored_items})
        if req.unknown_fields():
            # Nombres controlados por el cliente: se acota cantidad y longitud antes de loguear.
            fields = [f[:64] for f in req.unknown_fields()[:10]]
            logger.info("request_fields_ignored", extra={"fields": fields})
        if fallback_alias is not None:
            log_event("model.alias_fallback", requested=(req.model or "")[:64], used=fallback_alias)

    def _events(self, turn: PreparedTurn, trace_context: Context) -> AsyncGenerator[AgentEvent]:
        return self.orchestrator.run(
            provider=turn.provider,
            model=turn.resolved.model,
            history=turn.history,
            client_instructions=turn.client_instructions,
            client_tools=turn.client_tools,
            tool_choice=turn.tool_choice,
            max_output_tokens=turn.max_output_tokens,
            conversation_id=turn.ctx.id,
            trace_context=trace_context,
        )

    # --- Observabilidad -------------------------------------------------------------------
    # El span `agent.turn` se abre a mano y se cierra en `finally`: run_stream cede eventos y
    # Starlette puede cerrarlo desde otra tarea, así que el contexto de OTel nunca se adjunta a
    # través de un `yield`; solo alrededor de secciones sin `yield` (`in_span`).

    def _begin_turn(self, turn: PreparedTurn) -> tuple[Span, Context]:
        span = tracer.start_span("agent.turn")
        span.set_attribute("cvagent.response_id", turn.ctx.id)
        span.set_attribute("gen_ai.provider.name", turn.resolved.provider)
        span.set_attribute("gen_ai.system", turn.resolved.provider)
        span.set_attribute("gen_ai.request.model", turn.resolved.model)
        span.set_attribute("gen_ai.operation.name", "invoke_agent")
        span.set_attribute("cvagent.model_alias", turn.resolved.alias)
        span.set_attribute("cvagent.stream", bool(turn.ctx.request.stream))
        span.set_attribute("cvagent.stateful", bool(turn.ctx.request.previous_response_id))
        span.set_attribute("cvagent.guardrail_flags", turn.guardrail_flags)
        span.set_attribute("cvagent.prompt_version", PROMPT_VERSION)
        with in_span(span):
            self._log_received(turn)
        return span, trace.set_span_in_context(span)

    def _log_received(self, turn: PreparedTurn) -> None:
        req = turn.ctx.request
        last = turn.history[-1].text() if turn.history else ""
        log_event(
            "request.received",
            response_id=turn.ctx.id,
            stream=bool(req.stream),
            mode="stateful" if req.previous_response_id else "stateless",
            model_alias=turn.resolved.alias,
            provider=turn.resolved.provider,
            # Único campo con texto del usuario (spec §6): se enmascaran credenciales, correos
            # y teléfonos ANTES de truncar (un dato partido por el corte no se reconocería).
            input_preview=truncate(redact_preview(last, self.settings.allowed_contact_emails)),
            unknown_field_count=len(req.unknown_fields()),
            ignored_item_types=[t[:64] for t in turn.ignored_item_types[:10]],
        )

    def _finish(
        self,
        turn: PreparedTurn,
        builder: ResponseBuilder,
        span: Span,
        started: float,
        ttft_ms: int | None,
        tool_calls: int,
    ) -> None:
        done = builder.done
        usage = done.usage if done else Usage()
        latency_ms = int((time.monotonic() - started) * 1000)
        cost = estimate_cost_usd(usage, self.settings)
        notes = [n[:80] for n in done.notes] if done else []
        status = str(builder.resource["status"])
        turn.outcome_recorded = True
        span.set_attribute("cvagent.status", status)
        span.set_attribute("gen_ai.usage.input_tokens", usage.input_tokens)
        span.set_attribute("gen_ai.usage.output_tokens", usage.output_tokens)
        span.set_attribute("cvagent.usage.cache_read_tokens", usage.cache_read_tokens)
        span.set_attribute("cvagent.usage.cache_write_tokens", usage.cache_write_tokens)
        span.set_attribute("cvagent.cost_usd", cost)
        span.set_attribute("cvagent.notes", notes)
        span.set_attribute("cvagent.tool_calls", tool_calls)
        span.set_attribute("cvagent.latency_ms", latency_ms)
        if done is not None:
            span.set_attribute("cvagent.llm_calls", done.llm_calls)
            if done.incomplete_reason:
                span.set_attribute("cvagent.incomplete_reason", done.incomplete_reason)
        if ttft_ms is not None:
            span.set_attribute("cvagent.ttft_ms", ttft_ms)
        with in_span(span):
            for note in notes:
                if note == "tool_choice_unsatisfied":
                    emit_event("tool_choice.unsatisfied", logging.WARNING, response_id=turn.ctx.id)
                elif note.startswith("output_redacted:"):
                    # El log por redacción ya lo emite el redactor; aquí solo el resumen del turno.
                    count = int(note.partition(":")[2] or 0)
                    span.set_attribute("cvagent.redactions", count)
                    add_span_event("guardrail.output_redacted", count=count)
            log_event(
                "response.completed",
                response_id=turn.ctx.id,
                status=status,
                latency_ms=latency_ms,
                ttft_ms=ttft_ms,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cache_read_tokens=usage.cache_read_tokens,
                cost_usd=round(cost, 6),
                tool_calls=tool_calls,
                notes=notes,
            )

    def _fail(self, turn: PreparedTurn, span: Span, error: str, **fields: Any) -> None:
        """Marca el span como fallido y registra response.failed (solo códigos, sin mensajes)."""
        turn.outcome_recorded = True
        span.set_attribute("cvagent.status", "failed")
        span.set_attribute("error.type", error)
        span.set_status(Status(StatusCode.ERROR))
        with in_span(span):
            log_event(
                "response.failed", logging.ERROR, response_id=turn.ctx.id, error=error, **fields
            )

    async def run_json(self, turn: PreparedTurn) -> dict[str, object]:
        span, ctx = self._begin_turn(turn)
        started, ttft_ms, tool_calls = time.monotonic(), None, 0
        builder = ResponseBuilder(turn.ctx)
        builder.start()
        try:
            try:
                # aclosing: ante cancelación o error se cierra el orquestador y el stream del LLM.
                async with contextlib.aclosing(self._events(turn, ctx)) as events:
                    async for event in events:
                        if ttft_ms is None and isinstance(event, AgentTextDelta):
                            ttft_ms = int((time.monotonic() - started) * 1000)
                        tool_calls += isinstance(event, AgentToolDone)
                        builder.on_event(event)
            except LLMError as exc:
                logger.warning(
                    "llm_rate_limited" if isinstance(exc, LLMRateLimitError) else "llm_error",
                    exc_info=exc,
                )
                api_error = _llm_api_error(exc)
                self._fail(turn, span, _code(api_error), status=exc.status)
                raise api_error from exc
            if builder.done is None:
                self._fail(turn, span, _code(server_error()))
                raise server_error()
            # Se persiste antes de responder: el cliente nunca recibe un id que luego dé 404.
            with in_span(span):
                await self._persist(turn, builder)
            self._finish(turn, builder, span, started, ttft_ms, tool_calls)
            return builder.resource
        except Exception:
            # Error inesperado (p. ej. el proveedor lanzó algo que no es LLMError): igual que en
            # streaming, el turno queda como fallido y se registra response.failed.
            if not turn.outcome_recorded:
                self._fail(turn, span, _code(server_error()))
            raise
        finally:
            if span.is_recording() and not turn.outcome_recorded:
                span.set_attribute("cvagent.status", "aborted")  # cancelado antes de terminar
            span.end()

    async def run_stream(self, turn: PreparedTurn) -> AsyncIterator[str]:
        span, ctx = self._begin_turn(turn)
        started, ttft_ms, tool_calls = time.monotonic(), None, 0
        builder = ResponseBuilder(turn.ctx)
        try:
            for chunk in builder.start():
                yield chunk
            try:
                async with contextlib.aclosing(self._events(turn, ctx)) as events:
                    async for event in events:
                        if ttft_ms is None and isinstance(event, AgentTextDelta):
                            ttft_ms = int((time.monotonic() - started) * 1000)
                        tool_calls += isinstance(event, AgentToolDone)
                        chunks = builder.on_event(event)
                        if isinstance(event, AgentDone):
                            # Persistir ANTES de emitir el evento terminal: un cliente que deja de
                            # leer (y cierra) al recibir response.completed cancelaría el
                            # generador antes de guardar. shield protege el put ante esa
                            # cancelación. El cierre del span y el log también van antes: tras el
                            # último yield puede que este código ya no corra.
                            with in_span(span):
                                await asyncio.shield(self._persist(turn, builder))
                            self._finish(turn, builder, span, started, ttft_ms, tool_calls)
                        for chunk in chunks:
                            yield chunk
                if builder.done is None:
                    raise RuntimeError("el orquestador terminó sin AgentDone")
            except Exception as exc:  # noqa: BLE001 - en streaming todo error se emite como evento
                err: APIError
                if isinstance(exc, LLMError):
                    logger.warning(
                        "llm_rate_limited" if isinstance(exc, LLMRateLimitError) else "llm_error",
                        exc_info=exc,
                    )
                    err = _llm_api_error(exc)
                else:
                    logger.exception("stream_error", exc_info=exc)
                    err = server_error()
                self._fail(turn, span, _code(err), status=getattr(exc, "status", None))
                for chunk in builder.fail(err):
                    yield chunk
                # Una respuesta fallida no se persiste: su id da 404 como previous_response_id.
                yield SSEWriter.done()
                return
            yield SSEWriter.done()
        finally:
            if span.is_recording() and not turn.outcome_recorded:
                span.set_attribute("cvagent.status", "aborted")  # el cliente cortó el stream
            span.end()

    async def _persist(self, turn: PreparedTurn, builder: ResponseBuilder) -> None:
        if not turn.store_enabled:
            return
        # Sin mensaje final (incomplete sin texto) igual se guarda el historial: el cliente ya
        # recibió este id y no debe dar 404 como previous_response_id.
        final = [builder.final_message] if builder.final_message is not None else []
        record = StoredResponse(
            id=turn.ctx.id,
            messages=[*turn.history, *final],
            created_at=turn.ctx.created_at,
        )
        try:
            await self.store.put(record)
        except Exception as exc:  # noqa: BLE001 - persistir no debe tumbar la respuesta
            logger.exception("store_put_failed", exc_info=exc)


# 4xx del proveedor atribuibles al contenido del cliente (el resto es config nuestra o suya).
_CLIENT_REJECTED_STATUSES = frozenset({400, 413, 422})


def _llm_api_error(exc: LLMError) -> APIError:
    if isinstance(exc, LLMRateLimitError):
        return rate_limited(math.ceil(exc.retry_after) if exc.retry_after else None)
    if exc.status in _CLIENT_REJECTED_STATUSES:
        return request_rejected()
    return model_error()


def _code(err: APIError) -> str:
    return err.code or err.type.value
