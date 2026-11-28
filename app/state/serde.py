"""Serialización de Message para persistencia (sin provider_raw ni imágenes)."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from app.llm.base import ImagePart, Message, Part, TextPart, ToolCallPart, ToolResultPart

IMAGE_PLACEHOLDER = "[imagen omitida]"


def _part_to_dict(part: Part, drop_images: bool) -> dict[str, Any]:
    if isinstance(part, ImagePart) and drop_images:
        return asdict(TextPart(IMAGE_PLACEHOLDER))
    return asdict(part)


def _part_from_dict(data: dict[str, Any]) -> Part:
    kind = data.get("type")
    if kind == "text":
        return TextPart(data["text"])
    if kind == "image":
        return ImagePart(data["url"])
    if kind == "tool_call":
        return ToolCallPart(data["call_id"], data["name"], dict(data["arguments"]))
    if kind == "tool_result":
        return ToolResultPart(data["call_id"], data["content"], bool(data.get("is_error", False)))
    raise ValueError(f"Tipo de parte desconocido: {kind}")


def message_to_dict(message: Message, *, drop_images: bool = True) -> dict[str, Any]:
    return {"role": message.role, "parts": [_part_to_dict(p, drop_images) for p in message.parts]}


def message_from_dict(data: dict[str, Any]) -> Message:
    return Message(role=data["role"], parts=[_part_from_dict(p) for p in data["parts"]])
