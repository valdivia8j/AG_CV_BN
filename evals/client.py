"""Cliente mínimo de Open Responses (SSE) para smoke tests y evals."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

TERMINAL_EVENTS = ("response.completed", "response.incomplete", "response.failed")


class RateLimitError(RuntimeError):
    """HTTP 429 del agente; conserva `Retry-After` (segundos) para que el llamador espere eso."""

    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


def parse_retry_after(value: str | None) -> float | None:
    """Segundos de un `Retry-After` numérico; una fecha HTTP o un valor inválido dan None."""
    if value is None:
        return None
    try:
        seconds = float(value.strip())
    except ValueError:
        return None
    return seconds if seconds >= 0 else None


def parse_sse_blocks(text: str) -> list[tuple[str | None, dict[str, Any]]]:
    """Bloques SSE como (nombre de `event:`, payload JSON).

    Las líneas `data:` de un bloque se unen con saltos de línea (regla del estándar). Un bloque
    con JSON inválido, o que no sea un objeto, lanza ValueError (sin incluir el contenido).
    """
    blocks: list[tuple[str | None, dict[str, Any]]] = []
    for number, block in enumerate(text.replace("\r\n", "\n").split("\n\n"), start=1):
        name: str | None = None
        data_lines: list[str] = []
        for line in block.split("\n"):
            if line.startswith("event:"):
                name = line[6:].strip()
            elif line.startswith("data:"):
                value = line[5:]
                data_lines.append(value[1:] if value.startswith(" ") else value)
        data = "\n".join(data_lines).strip()
        if not data or data == "[DONE]":
            continue
        try:
            payload = json.loads(data)
        except json.JSONDecodeError:
            raise ValueError(f"SSE: el bloque {number} no trae JSON válido") from None
        if not isinstance(payload, dict):
            raise ValueError(f"SSE: el bloque {number} no es un objeto JSON")
        blocks.append((name, payload))
    return blocks


def parse_sse(text: str) -> list[dict[str, Any]]:
    return [payload for _, payload in parse_sse_blocks(text)]


def summarize_events(
    events: list[dict[str, Any]],
) -> tuple[str, str | None, str, list[str], list[str]]:
    text, response_id, status = "", None, "unknown"
    tools: list[str] = []
    ids: list[str] = []
    for ev in events:
        kind = ev.get("type")
        if kind == "response.output_text.delta":
            text += str(ev.get("delta", ""))
        elif kind == "cvagent:tool_call.done":
            tools.append(str(ev.get("name", "?")))
            ids.extend(ev.get("result_ids") or [])
        elif kind == "response.created" or kind in TERMINAL_EVENTS:
            resp = ev.get("response") or {}
            response_id = resp.get("id", response_id)
            status = resp.get("status", status)
        elif kind == "error":
            status = "error"
    return text, response_id, status, tools, ids


def check_sse_contract(
    events: list[dict[str, Any]], event_names: list[str | None] | None = None
) -> list[str]:
    """Problemas del contrato de streaming (lista vacía = correcto).

    Si se pasan `event_names` (el campo `event:` de cada bloque, en orden), verifica además que
    coincida con el `type` del JSON cuando ambos existen.
    """
    if not events:
        return ["el stream no trajo eventos"]
    problems = []
    if event_names is not None:
        for name, ev in zip(event_names, events, strict=False):
            if name is not None and name != ev.get("type"):
                problems.append(f"event: '{name}' no coincide con type '{ev.get('type')}'")
    if events[0].get("type") != "response.created":
        problems.append("el primer evento no es response.created")
    if events[-1].get("type") not in TERMINAL_EVENTS:
        problems.append("el último evento no es terminal (completed/incomplete/failed)")
    seqs = [ev.get("sequence_number") for ev in events]
    ordered = all(isinstance(s, int) for s in seqs) and all(
        b > a for a, b in zip(seqs, seqs[1:], strict=False)
    )
    if not ordered:
        problems.append("sequence_number ausente o no monótono")
    return problems


@dataclass
class TurnResult:
    text: str
    response_id: str | None
    status: str
    tools_called: list[str]
    result_ids: list[str]
    latency_ms: int
    events: list[dict[str, Any]] = field(default_factory=list)
    event_names: list[str | None] = field(default_factory=list)


async def ask(
    base_url: str,
    api_key: str,
    text: str,
    *,
    previous_response_id: str | None = None,
    instructions: str | None = None,
    model: str = "cv-agent",
    timeout: float = 120.0,  # noqa: ASYNC109 - firma pública pedida por T23
    transport: httpx.AsyncBaseTransport | None = None,
) -> TurnResult:
    if not base_url.startswith(("http://", "https://")):
        raise ValueError("base_url debe empezar con http:// o https://")
    body: dict[str, Any] = {"model": model, "input": text, "stream": True}
    if previous_response_id:
        body["previous_response_id"] = previous_response_id
    if instructions:
        body["instructions"] = instructions
    started = time.monotonic()
    async with httpx.AsyncClient(timeout=timeout, transport=transport) as client:
        async with client.stream(
            "POST",
            f"{base_url.rstrip('/')}/v1/responses",
            headers={"Authorization": f"Bearer {api_key}"},
            json=body,
        ) as resp:
            raw = (await resp.aread()).decode("utf-8", errors="replace")
            if resp.status_code == 429:
                retry_after = parse_retry_after(resp.headers.get("retry-after"))
                raise RateLimitError(f"HTTP 429: {raw[:300]}", retry_after)
            if resp.status_code != 200:
                raise RuntimeError(f"HTTP {resp.status_code}: {raw[:300]}")
    blocks = parse_sse_blocks(raw)
    names = [name for name, _ in blocks]
    events = [payload for _, payload in blocks]
    answer, response_id, status, tools, ids = summarize_events(events)
    latency = int((time.monotonic() - started) * 1000)
    return TurnResult(answer, response_id, status, tools, ids, latency, events, names)
