"""Tipos neutrales al proveedor. El agente solo conoce estos tipos (portabilidad)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Literal, Protocol


@dataclass(frozen=True)
class TextPart:
    text: str
    type: Literal["text"] = "text"


@dataclass(frozen=True)
class ImagePart:
    url: str  # https:// o data:image/...
    type: Literal["image"] = "image"


@dataclass(frozen=True)
class ToolCallPart:
    call_id: str
    name: str
    arguments: dict[str, Any]
    type: Literal["tool_call"] = "tool_call"


@dataclass(frozen=True)
class ToolResultPart:
    call_id: str
    content: str
    is_error: bool = False
    type: Literal["tool_result"] = "tool_result"


Part = TextPart | ImagePart | ToolCallPart | ToolResultPart


@dataclass
class Message:
    role: Literal["user", "assistant"]
    parts: list[Part]
    # Contenido nativo del proveedor (p. ej. bloques thinking de Claude). Solo se reenvía
    # dentro del mismo loop de tools al mismo proveedor; nunca se persiste.
    provider_raw: Any = None
    provider_name: str | None = None

    def text(self) -> str:
        return "".join(p.text for p in self.parts if isinstance(p, TextPart))

    def tool_calls(self) -> list[ToolCallPart]:
        return [p for p in self.parts if isinstance(p, ToolCallPart)]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    origin: Literal["internal", "client"] = "internal"
    strict: bool = True


@dataclass(frozen=True)
class SystemBlock:
    text: str
    cacheable: bool = False


@dataclass
class LLMRequest:
    model: str
    system: list[SystemBlock]
    messages: list[Message]
    tools: list[ToolSpec]
    max_output_tokens: int = 4096
    effort: str | None = "low"
    conversation_id: str | None = None


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.cache_read_tokens + other.cache_read_tokens,
            self.cache_write_tokens + other.cache_write_tokens,
        )


StopReason = Literal["end_turn", "tool_use", "max_tokens", "refusal", "other"]


@dataclass(frozen=True)
class TextDelta:
    text: str
    type: Literal["text_delta"] = "text_delta"


@dataclass(frozen=True)
class TurnEnd:
    stop_reason: StopReason
    message: Message
    usage: Usage
    type: Literal["turn_end"] = "turn_end"


LLMEvent = TextDelta | TurnEnd


class LLMProvider(Protocol):
    name: str

    def stream(self, req: LLMRequest) -> AsyncIterator[LLMEvent]: ...


class LLMError(Exception):
    def __init__(self, message: str, *, retryable: bool = False, status: int | None = None) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.status = status


class LLMRateLimitError(LLMError):
    def __init__(
        self,
        message: str,
        *,
        retryable: bool = False,
        status: int | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message, retryable=retryable, status=status)
        self.retry_after = retry_after
