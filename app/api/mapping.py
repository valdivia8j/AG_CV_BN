"""Traducción del input de Open Responses al modelo interno neutral."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Literal

from app.api.compaction import decode_summary, wrap_summary
from app.api.errors import invalid
from app.llm.base import (
    ImagePart,
    Message,
    Part,
    TextPart,
    ToolCallPart,
    ToolResultPart,
    ToolSpec,
)

TOOL_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
IGNORED_ITEM_TYPES = {"reasoning", "item_reference"}
TEXT_PART_TYPES = {"input_text", "output_text", "text"}
DATA_IMAGE_RE = re.compile(r"^data:image/(png|jpeg|gif|webp);base64,")


@dataclass(frozen=True)
class ToolChoice:
    mode: Literal["auto", "none", "required", "function"] = "auto"
    function_name: str | None = None
    allowed: frozenset[str] | None = None


@dataclass
class MappedInput:
    messages: list[Message]
    client_instructions: str | None
    ignored_item_types: list[str] = field(default_factory=list)


def _text(value: str, *, max_chars: int, param: str) -> TextPart:
    if len(value) > max_chars:
        raise invalid(f"Text exceeds {max_chars} characters.", code="limit_exceeded", param=param)
    return TextPart(value)


def _content_parts(content: Any, *, max_chars: int, param: str) -> list[Part]:
    if isinstance(content, str):
        return [_text(content, max_chars=max_chars, param=param)]
    if not isinstance(content, list):
        raise invalid("Message content must be a string or a list of parts.", param=param)
    parts: list[Part] = []
    for i, part in enumerate(content):
        p = f"{param}[{i}]"
        if not isinstance(part, dict):
            raise invalid("Each content part must be an object.", param=p)
        ptype = part.get("type")
        if ptype in TEXT_PART_TYPES or ptype == "refusal":
            key = "refusal" if ptype == "refusal" else "text"
            value = part.get(key)
            if not isinstance(value, str):
                raise invalid(f"Content part '{key}' must be a string.", param=f"{p}.{key}")
            parts.append(_text(value, max_chars=max_chars, param=p))
        elif ptype == "input_image":
            url = part.get("image_url")
            if not isinstance(url, str) or not (
                url.startswith("https://") or DATA_IMAGE_RE.match(url)
            ):
                raise invalid(
                    "input_image requires an https:// URL or a base64 data:image/ "
                    "(png, jpeg, gif, webp) URL.",
                    code="unsupported_content",
                    param=f"{p}.image_url",
                )
            parts.append(ImagePart(url))
        else:
            raise invalid(
                f"Unsupported content part type: {ptype}",
                code="unsupported_content",
                param=f"{p}.type",
            )
    return parts


def _merge_consecutive(messages: list[Message]) -> list[Message]:
    merged: list[Message] = []
    for msg in messages:
        if merged and merged[-1].role == msg.role:
            parts = [*merged[-1].parts, *msg.parts]
            if msg.role == "user":
                # Anthropic exige los tool_result antes de cualquier otro bloque del turno.
                parts.sort(key=lambda p: not isinstance(p, ToolResultPart))
            merged[-1] = Message(msg.role, parts)
        else:
            merged.append(msg)
    return merged


def _required_str(item: dict[str, Any], key: str, param: str) -> str:
    value = item.get(key)
    if not isinstance(value, str) or not value:
        raise invalid(f"{key} must be a non-empty string.", param=f"{param}.{key}")
    return value


def map_input(
    raw: Any, instructions: str | None, *, max_items: int, max_text_chars: int
) -> MappedInput:
    instr: list[str] = []
    if instructions:
        instr.append(_text(instructions, max_chars=max_text_chars, param="instructions").text)
    if raw is None:
        items: list[Any] = []
    elif isinstance(raw, str):
        items = [{"type": "message", "role": "user", "content": raw}]
    elif isinstance(raw, list):
        items = raw
    else:
        raise invalid("input must be a string or a list of items.", param="input")
    if len(items) > max_items:
        raise invalid(
            f"input has more than {max_items} items.", code="limit_exceeded", param="input"
        )

    messages: list[Message] = []
    ignored: list[str] = []
    for i, item in enumerate(items):
        p = f"input[{i}]"
        if not isinstance(item, dict):
            raise invalid("Each input item must be an object.", param=p)
        itype = item.get("type") or ("message" if "role" in item else None)
        if itype == "message":
            role = item.get("role")
            parts = _content_parts(
                item.get("content", ""), max_chars=max_text_chars, param=f"{p}.content"
            )
            if role in ("system", "developer"):
                instr.append("\n".join(pt.text for pt in parts if isinstance(pt, TextPart)))
            elif role in ("user", "assistant"):
                messages.append(Message(role=role, parts=parts))
            else:
                raise invalid(f"Unsupported role: {role}", param=f"{p}.role")
        elif itype == "function_call":
            call_id = _required_str(item, "call_id", p)
            name = _required_str(item, "name", p)
            if not TOOL_NAME_RE.match(name):
                raise invalid("Invalid function name.", param=f"{p}.name")
            args_raw = item.get("arguments")
            if args_raw is None or args_raw == "":
                args_raw = "{}"
            if not isinstance(args_raw, str):
                raise invalid(
                    "function_call.arguments must be a JSON string.", param=f"{p}.arguments"
                )
            try:
                args = json.loads(args_raw)
            except json.JSONDecodeError as exc:
                raise invalid(
                    "function_call.arguments must be valid JSON.", param=f"{p}.arguments"
                ) from exc
            messages.append(
                Message(
                    "assistant",
                    [
                        ToolCallPart(
                            call_id=call_id,
                            name=name,
                            arguments=args if isinstance(args, dict) else {"value": args},
                        )
                    ],
                )
            )
        elif itype == "function_call_output":
            call_id = _required_str(item, "call_id", p)
            output = item.get("output", "")
            content = output if isinstance(output, str) else json.dumps(output, ensure_ascii=False)
            content = _text(content, max_chars=max_text_chars, param=f"{p}.output").text
            messages.append(Message("user", [ToolResultPart(call_id=call_id, content=content)]))
        elif itype == "compaction":
            encrypted = item.get("encrypted_content")
            if not isinstance(encrypted, str):
                raise invalid(
                    "compaction.encrypted_content must be a string.",
                    param=f"{p}.encrypted_content",
                )
            try:
                summary = decode_summary(encrypted)
            except ValueError as exc:
                raise invalid(
                    "compaction.encrypted_content is not a valid compaction produced by this API.",
                    code="invalid_compaction",
                    param=f"{p}.encrypted_content",
                ) from exc
            messages.append(Message("user", [wrap_summary(summary)]))
        elif itype in IGNORED_ITEM_TYPES:
            ignored.append(str(itype))
        else:
            raise invalid(f"Unsupported input item type: {itype}", param=f"{p}.type")

    joined = "\n\n".join(t for t in instr if t and t.strip())
    return MappedInput(_merge_consecutive(messages), joined or None, ignored)


def map_client_tools(tools: list[dict[str, Any]] | None) -> list[ToolSpec]:
    specs: list[ToolSpec] = []
    for i, tool in enumerate(tools or []):
        if tool.get("type") != "function":
            raise invalid(
                f"Unsupported tool type: {tool.get('type')}",
                code="unsupported_tool",
                param=f"tools[{i}].type",
            )
        name = str(tool.get("name", ""))
        if not TOOL_NAME_RE.match(name):
            raise invalid("Invalid tool name.", param=f"tools[{i}].name")
        specs.append(
            ToolSpec(
                name=name,
                description=str(tool.get("description") or ""),
                parameters=tool.get("parameters") or {"type": "object", "properties": {}},
                origin="client",
                strict=bool(tool.get("strict", False)),
            )
        )
    return specs


def parse_tool_choice(value: Any, client_tool_names: set[str]) -> ToolChoice:
    if value is None or value == "auto":
        return ToolChoice("auto")
    if value in ("none", "required"):
        return ToolChoice(value)
    if isinstance(value, dict):
        if value.get("type") == "function":
            name = value.get("name")
            if not isinstance(name, str) or name not in client_tool_names:
                raise invalid(
                    "tool_choice names a tool that is not in tools.", param="tool_choice.name"
                )
            return ToolChoice("function", function_name=str(name))
        if value.get("type") == "allowed_tools":
            tools = value.get("tools", [])
            if not isinstance(tools, list) or not all(
                isinstance(t, dict) and isinstance(t.get("name"), str) for t in tools
            ):
                raise invalid(
                    "allowed_tools.tools must be a list of function tools with a name.",
                    param="tool_choice.tools",
                )
            names = frozenset(str(t["name"]) for t in tools)
            unknown = names - client_tool_names
            if unknown:
                raise invalid(
                    f"allowed_tools references unknown tools: {sorted(unknown)}",
                    param="tool_choice.tools",
                )
            return ToolChoice(allowed_tools_mode(value), allowed=names)
    raise invalid("Unsupported tool_choice value.", param="tool_choice")


def allowed_tools_mode(value: dict[str, Any]) -> Literal["auto", "none", "required"]:
    """Modo efectivo de un tool_choice allowed_tools; cualquier otro valor equivale a auto."""
    if value.get("mode") == "required":
        return "required"
    if value.get("mode") == "none":
        return "none"
    return "auto"
