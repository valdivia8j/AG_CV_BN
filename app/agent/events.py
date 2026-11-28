"""Eventos internos que el orquestador emite y la capa API traduce a Open Responses."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from app.llm.base import Message, Usage


@dataclass(frozen=True)
class AgentTextDelta:
    text: str


@dataclass(frozen=True)
class AgentToolStarted:
    call_id: str
    name: str
    args_summary: str


@dataclass(frozen=True)
class AgentToolDone:
    call_id: str
    name: str
    result_ids: tuple[str, ...]
    latency_ms: int
    is_error: bool


@dataclass(frozen=True)
class AgentClientToolCall:
    call_id: str
    name: str
    arguments_json: str


@dataclass(frozen=True)
class AgentDone:
    status: Literal["completed", "incomplete"]
    incomplete_reason: str | None
    usage: Usage
    final_message: Message | None
    notes: tuple[str, ...] = ()
    llm_calls: int = 0


AgentEvent = AgentTextDelta | AgentToolStarted | AgentToolDone | AgentClientToolCall | AgentDone
