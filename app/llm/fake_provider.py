"""Proveedor guionado para tests y desarrollo local sin costo."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from app.llm.base import (
    LLMEvent,
    LLMRequest,
    Message,
    Part,
    StopReason,
    TextDelta,
    TextPart,
    ToolCallPart,
    TurnEnd,
    Usage,
)


@dataclass
class FakeTurn:
    text: str = ""
    tool_calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    stop_reason: StopReason | None = None
    usage: Usage = field(default_factory=lambda: Usage(input_tokens=10, output_tokens=5))


class FakeProvider:
    name = "fake"

    def __init__(
        self,
        script: list[FakeTurn] | None = None,
        *,
        error: Exception | None = None,
        delay_s: float = 0.0,
    ) -> None:
        self.script = list(script or [])
        self.error = error
        self.delay_s = delay_s
        self.requests: list[LLMRequest] = []

    async def stream(self, req: LLMRequest) -> AsyncIterator[LLMEvent]:
        self.requests.append(req)
        if self.error is not None:
            raise self.error
        turn = self.script.pop(0) if self.script else FakeTurn(text="Respuesta de prueba.")
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        if turn.text:
            for i, word in enumerate(turn.text.split(" ")):
                yield TextDelta(word if i == 0 else " " + word)
        parts: list[Part] = []
        if turn.text:
            parts.append(TextPart(turn.text))
        for n, (name, args) in enumerate(turn.tool_calls):
            parts.append(
                ToolCallPart(call_id=f"call_{len(self.requests)}_{n}", name=name, arguments=args)
            )
        stop: StopReason = turn.stop_reason or ("tool_use" if turn.tool_calls else "end_turn")
        yield TurnEnd(
            stop_reason=stop,
            message=Message("assistant", parts, provider_name=self.name),
            usage=turn.usage,
        )
