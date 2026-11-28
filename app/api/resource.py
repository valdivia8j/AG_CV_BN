"""Construcción del ResponseResource con TODOS los campos requeridos por la spec."""

from __future__ import annotations

import secrets
from dataclasses import dataclass
from typing import Any

from app.api.mapping import allowed_tools_mode
from app.api.schemas import CreateResponseRequest
from app.llm.base import Usage
from app.state.store import RESPONSE_ID_RE as RESPONSE_ID_RE  # re-export (id format lives in state)

# Enums del OpenAPI oficial (2026-04-24) para los valores que se devuelven como eco.
_TOOL_CHOICE_VALUES = frozenset({"none", "auto", "required"})  # ToolChoiceValueEnum
_REASONING_EFFORTS = frozenset({"none", "low", "medium", "high", "xhigh"})  # ReasoningEffortEnum
_REASONING_SUMMARIES = frozenset({"concise", "detailed", "auto"})  # ReasoningSummaryEnum
_VERBOSITIES = frozenset({"low", "medium", "high"})  # VerbosityEnum


def new_id(prefix: str) -> str:
    return f"{prefix}_{secrets.token_hex(12)}"


@dataclass
class ResponseContext:
    id: str
    created_at: int
    model: str
    request: CreateResponseRequest


def output_text_part(text: str) -> dict[str, Any]:
    return {"type": "output_text", "text": text, "annotations": [], "logprobs": []}


def message_item(item_id: str, text: str, status: str) -> dict[str, Any]:
    return {
        "id": item_id,
        "type": "message",
        "status": status,
        "role": "assistant",
        "phase": "final_answer",
        "content": [output_text_part(text)],
    }


def function_call_item(
    item_id: str, call_id: str, name: str, arguments: str, status: str
) -> dict[str, Any]:
    return {
        "id": item_id,
        "type": "function_call",
        "status": status,
        "call_id": call_id,
        "name": name,
        "arguments": arguments,
    }


def usage_dict(u: Usage) -> dict[str, Any]:
    total_input = u.input_tokens + u.cache_read_tokens + u.cache_write_tokens
    return {
        "input_tokens": total_input,
        "output_tokens": u.output_tokens,
        "total_tokens": total_input + u.output_tokens,
        "input_tokens_details": {"cached_tokens": u.cache_read_tokens},
        "output_tokens_details": {"reasoning_tokens": 0},
    }


# El request admite formas abreviadas (y el servidor tolera valores fuera de la spec) que el
# ResponseResource del OpenAPI oficial no acepta. Estas funciones construyen el eco solo con
# valores válidos para el esquema de respuesta; lo que no encaja se devuelve como null/default.


def _enum_or_none(value: Any, allowed: frozenset[str]) -> str | None:
    return value if isinstance(value, str) and value in allowed else None


def _tools_echo(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    # Tool == FunctionTool, que exige description, parameters y strict (los tres nullables).
    # Otros tipos de tool se rechazan con 400 antes de llegar aquí; si llegan, no se reflejan.
    out: list[dict[str, Any]] = []
    for t in tools or []:
        name = t.get("name")
        if t.get("type") != "function" or not isinstance(name, str):
            continue
        description, parameters, strict = t.get("description"), t.get("parameters"), t.get("strict")
        out.append(
            {
                "type": "function",
                "name": name,
                "description": description if isinstance(description, str) else None,
                "parameters": parameters if isinstance(parameters, dict) else None,
                "strict": strict if isinstance(strict, bool) else None,
            }
        )
    return out


def _tool_choice_echo(value: str | dict[str, Any] | None) -> str | dict[str, Any]:
    if isinstance(value, str):
        return value if value in _TOOL_CHOICE_VALUES else "auto"
    if isinstance(value, dict) and value.get("type") == "function":
        name = value.get("name")
        return {"type": "function", "name": name} if isinstance(name, str) else {"type": "function"}
    if isinstance(value, dict) and value.get("type") == "allowed_tools":
        # AllowedToolChoice exige mode (el mismo que usa parse_tool_choice) y cada tool es
        # FunctionToolChoice {type, name}.
        tools = value.get("tools")
        names = [
            t["name"]
            for t in (tools if isinstance(tools, list) else [])
            if isinstance(t, dict) and isinstance(t.get("name"), str)
        ]
        return {
            "type": "allowed_tools",
            "mode": allowed_tools_mode(value),
            "tools": [{"type": "function", "name": n} for n in names],
        }
    return "auto"


def _text_echo(value: dict[str, Any] | None) -> dict[str, Any]:
    # TextField exige format. Solo se genera texto plano (sin structured outputs), así que se
    # reporta el formato efectivo. verbosity no es nullable: se conserva solo si es válido.
    out: dict[str, Any] = {"format": {"type": "text"}}
    verbosity = _enum_or_none((value or {}).get("verbosity"), _VERBOSITIES)
    if verbosity is not None:
        out["verbosity"] = verbosity
    return out


def _reasoning_echo(value: dict[str, Any] | None) -> dict[str, Any] | None:
    # Reasoning exige effort y summary (nullables); en el request ambos son opcionales.
    if value is None:
        return None
    return {
        "effort": _enum_or_none(value.get("effort"), _REASONING_EFFORTS),
        "summary": _enum_or_none(value.get("summary"), _REASONING_SUMMARIES),
    }


def build_resource(
    ctx: ResponseContext,
    *,
    status: str,
    output: list[dict[str, Any]],
    usage: Usage | None,
    error: dict[str, Any] | None = None,
    incomplete_reason: str | None = None,
    completed_at: int | None = None,
) -> dict[str, Any]:
    r = ctx.request
    return {
        "id": ctx.id,
        "object": "response",
        "created_at": ctx.created_at,
        "completed_at": completed_at,
        "status": status,
        "incomplete_details": {"reason": incomplete_reason} if incomplete_reason else None,
        "model": ctx.model,
        "previous_response_id": r.previous_response_id,
        "instructions": r.instructions,
        "output": output,
        "error": error,
        "tools": _tools_echo(r.tools),
        "tool_choice": _tool_choice_echo(r.tool_choice),
        "truncation": r.truncation or "disabled",
        "parallel_tool_calls": r.parallel_tool_calls if r.parallel_tool_calls is not None else True,
        "text": _text_echo(r.text),
        "top_p": r.top_p if r.top_p is not None else 1.0,
        "presence_penalty": r.presence_penalty or 0.0,
        "frequency_penalty": r.frequency_penalty or 0.0,
        "top_logprobs": r.top_logprobs or 0,
        "temperature": r.temperature if r.temperature is not None else 1.0,
        "reasoning": _reasoning_echo(r.reasoning),
        "usage": usage_dict(usage) if usage is not None else None,
        "max_output_tokens": r.max_output_tokens,
        "max_tool_calls": r.max_tool_calls,
        "store": r.store if r.store is not None else True,
        "background": False,
        "service_tier": r.service_tier or "default",
        "metadata": r.metadata or {},
        "safety_identifier": r.safety_identifier,
        "prompt_cache_key": r.prompt_cache_key,
    }
