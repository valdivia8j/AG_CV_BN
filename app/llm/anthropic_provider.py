"""Adaptador del SDK oficial de Anthropic a la interfaz neutral LLMProvider."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from typing import Any

import anthropic

from app.llm.base import (
    ImagePart,
    LLMError,
    LLMEvent,
    LLMRateLimitError,
    LLMRequest,
    Message,
    Part,
    StopReason,
    SystemBlock,
    TextDelta,
    TextPart,
    ToolCallPart,
    ToolResultPart,
    ToolSpec,
    TurnEnd,
    Usage,
)

logger = logging.getLogger(__name__)

FALLBACK_BETA = "server-side-fallback-2026-07-01"
# La API admite 4 breakpoints de cache; el automatico de nivel superior cuenta como 1.
MAX_BLOCK_CACHE_BREAKPOINTS = 3
# Errores enviados como evento SSE `error` dentro de un HTTP 200: tipo -> (status, rate limit).
STREAM_ERROR_TYPES: dict[str, tuple[int, bool]] = {
    "overloaded_error": (529, False),
    "api_error": (500, False),
    "rate_limit_error": (429, True),
}
STOP_MAP: dict[str, StopReason] = {
    "end_turn": "end_turn",
    "tool_use": "tool_use",
    "max_tokens": "max_tokens",
    "refusal": "refusal",
}


def _image_block(url: str) -> dict[str, Any]:
    if url.startswith("data:"):
        header, data = url.split(",", 1)
        media_type = header[len("data:") :].split(";")[0]
        return {
            "type": "image",
            "source": {"type": "base64", "media_type": media_type, "data": data},
        }
    return {"type": "image", "source": {"type": "url", "url": url}}


def to_anthropic_messages(
    messages: list[Message], provider_name: str = "anthropic"
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for msg in messages:
        if msg.provider_raw is not None and msg.provider_name == provider_name:
            out.append({"role": msg.role, "content": msg.provider_raw})
            continue
        blocks: list[dict[str, Any]] = []
        for part in msg.parts:
            if isinstance(part, TextPart):
                if part.text.strip():  # la API rechaza bloques de texto vacios o en blanco
                    blocks.append({"type": "text", "text": part.text})
            elif isinstance(part, ImagePart):
                blocks.append(_image_block(part.url))
            elif isinstance(part, ToolCallPart):
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": part.call_id,
                        "name": part.name,
                        "input": part.arguments,
                    }
                )
            elif isinstance(part, ToolResultPart):
                block: dict[str, Any] = {
                    "type": "tool_result",
                    "tool_use_id": part.call_id,
                    "content": part.content,
                }
                if part.is_error:
                    block["is_error"] = True
                blocks.append(block)
        out.append(
            {"role": msg.role, "content": blocks or [{"type": "text", "text": "(sin contenido)"}]}
        )
    return out


def to_anthropic_tools(tools: list[ToolSpec]) -> list[dict[str, Any]]:
    result = []
    for tool in tools:
        spec: dict[str, Any] = {
            "name": tool.name,
            "description": tool.description,
            "input_schema": tool.parameters,
        }
        if tool.strict:
            spec["strict"] = True
        result.append(spec)
    return result


def to_anthropic_system(blocks: list[SystemBlock]) -> list[dict[str, Any]]:
    system = []
    breakpoints = 0
    for block in blocks:
        if not block.text.strip():  # la API rechaza bloques de sistema vacios
            continue
        entry: dict[str, Any] = {"type": "text", "text": block.text}
        if block.cacheable and breakpoints < MAX_BLOCK_CACHE_BREAKPOINTS:
            entry["cache_control"] = {"type": "ephemeral"}
            breakpoints += 1
        system.append(entry)
    return system


def from_anthropic_message(
    msg: Any, provider_name: str = "anthropic"
) -> tuple[Message, StopReason, Usage]:
    parts: list[Part] = []
    for block in msg.content:
        kind = getattr(block, "type", None)
        if kind == "text":
            parts.append(TextPart(block.text))
        elif kind == "tool_use":
            parts.append(ToolCallPart(block.id, block.name, dict(block.input or {})))
    u = msg.usage
    usage = Usage(
        input_tokens=getattr(u, "input_tokens", 0) or 0,
        output_tokens=getattr(u, "output_tokens", 0) or 0,
        cache_read_tokens=getattr(u, "cache_read_input_tokens", 0) or 0,
        cache_write_tokens=getattr(u, "cache_creation_input_tokens", 0) or 0,
    )
    stop = STOP_MAP.get(msg.stop_reason or "", "other")
    if msg.stop_reason not in STOP_MAP:
        # pause_turn, model_context_window_exceeded, desconocido: solo el valor, sin contenido.
        logger.warning("llm.stop_reason_unmapped: %s", msg.stop_reason)
    return (
        Message("assistant", parts, provider_raw=msg.content, provider_name=provider_name),
        stop,
        usage,
    )


def _retry_after(exc: anthropic.APIStatusError) -> float | None:
    try:
        return float(exc.response.headers.get("retry-after", ""))
    except (TypeError, ValueError):
        return None


def _stream_error_type(exc: anthropic.APIStatusError) -> str | None:
    """Tipo del evento SSE `error` (body = {"type": "error", "error": {"type": ...}}), si lo hay."""
    body = exc.body
    error = body.get("error") if isinstance(body, dict) else None
    kind = error.get("type") if isinstance(error, dict) else None
    return kind if isinstance(kind, str) else None


class AnthropicProvider:
    name = "anthropic"

    # Los reintentos del SDK ocurren antes del primer byte y comparten el plazo de turno del
    # orquestador (60 s). Con max_retries=1 y connect=5 s, un fallo de conexion cuesta ~11 s
    # en el peor caso; read/write/pool usan timeout_s (el SDK no reintenta una vez iniciado
    # el stream, y el orquestador cancela al llegar a su plazo).
    def __init__(
        self,
        api_key: str,
        *,
        client: Any = None,
        use_fallbacks: bool = True,
        max_retries: int = 1,
        timeout_s: float = 60.0,
    ) -> None:
        self._client: Any = client or anthropic.AsyncAnthropic(
            api_key=api_key,
            max_retries=max_retries,
            timeout=anthropic.Timeout(timeout_s, connect=min(5.0, timeout_s)),
        )
        self._use_fallbacks = use_fallbacks

    async def aclose(self) -> None:
        await self._client.close()

    async def stream(self, req: LLMRequest) -> AsyncIterator[LLMEvent]:
        params: dict[str, Any] = {
            "model": req.model,
            "max_tokens": req.max_output_tokens,
            "messages": to_anthropic_messages(req.messages, self.name),
            "cache_control": {"type": "ephemeral"},
        }
        system = to_anthropic_system(req.system)
        if system:
            params["system"] = system
        if req.tools:
            params["tools"] = to_anthropic_tools(req.tools)
        if req.effort:
            params["output_config"] = {"effort": req.effort}
        if self._use_fallbacks:
            params["betas"] = [FALLBACK_BETA]
            params["fallbacks"] = "default"
        # Los mensajes de error son fijos: nunca incluyen la clave ni el cuerpo de la API.
        try:
            async with self._client.beta.messages.stream(**params) as stream:
                async for event in stream:
                    if getattr(event, "type", None) == "text" and event.text:
                        yield TextDelta(event.text)
                final = await stream.get_final_message()
        except anthropic.RateLimitError as exc:
            raise LLMRateLimitError(
                "Anthropic rate limit", retryable=True, status=429, retry_after=_retry_after(exc)
            ) from exc
        except anthropic.APIStatusError as exc:
            if exc.status_code < 400:
                # Evento SSE `error` a mitad de stream (HTTP 200): se clasifica por el body.
                kind = _stream_error_type(exc)
                status, is_rate_limit = STREAM_ERROR_TYPES.get(kind or "", (None, False))
                if is_rate_limit:
                    raise LLMRateLimitError(
                        "Anthropic rate limit", retryable=True, status=429
                    ) from exc
                raise LLMError(
                    "Anthropic stream error", retryable=status is not None, status=status
                ) from exc
            raise LLMError(
                f"Anthropic API error {exc.status_code}",
                retryable=exc.status_code >= 500,
                status=exc.status_code,
            ) from exc
        except anthropic.APIConnectionError as exc:  # incluye APITimeoutError
            raise LLMError("Anthropic connection error", retryable=True) from exc
        except anthropic.APIError as exc:
            raise LLMError("Anthropic API error", retryable=False) from exc
        message, stop, usage = from_anthropic_message(final, self.name)
        yield TurnEnd(stop_reason=stop, message=message, usage=usage)
