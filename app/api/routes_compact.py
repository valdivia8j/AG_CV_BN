"""POST /v1/responses/compact: compactación determinista, sin LLM (ADR-027).

Devuelve un CompactResource con los mensajes de usuario tal cual y un item `compaction` cuyo
`encrypted_content` es un resumen de texto plano (ver `compaction.py`). Los tokens de uso son
ESTIMACIONES (caracteres / 4), no una medida de ningún tokenizador.
"""

from __future__ import annotations

import math
import time
from typing import Any

from fastapi import APIRouter, Depends, Request

from app.api.compaction import SummaryText, encode_summary, summarize
from app.api.errors import forbidden
from app.api.mapping import map_input
from app.api.resource import new_id, usage_dict
from app.api.schemas import CompactRequest
from app.api.service import ResponseService
from app.config import Settings
from app.llm.base import Message, TextPart, Usage
from app.observability.logging import log_event
from app.security.auth import Principal
from app.security.deps import require_principal

router = APIRouter()


def _estimate_tokens(chars: int) -> int:
    return math.ceil(chars / 4)


def _user_item(text: str) -> dict[str, Any]:
    return {
        "id": new_id("msg"),
        "type": "message",
        "status": "completed",
        "role": "user",
        "content": [{"type": "input_text", "text": text}],
    }


def build_compact_resource(history: list[Message], *, max_user_items: int) -> dict[str, Any]:
    """Arma el CompactResource a partir del historial completo (previo + input)."""
    summary = summarize(history)
    token = encode_summary(summary)
    users = [
        part.text
        for msg in history
        if msg.role == "user"
        for part in msg.parts
        if isinstance(part, TextPart) and not isinstance(part, SummaryText) and part.text.strip()
    ]
    output = [_user_item(t) for t in users[-max_user_items:]]
    output.append({"id": new_id("cmp"), "type": "compaction", "encrypted_content": token})
    chars_in = sum(len(p.text) for m in history for p in m.parts if isinstance(p, TextPart))
    usage = Usage(
        input_tokens=_estimate_tokens(chars_in),
        output_tokens=_estimate_tokens(len(summary) + sum(len(t) for t in users[-max_user_items:])),
    )
    return {
        "id": new_id("resp"),
        "object": "response.compaction",
        "created_at": int(time.time()),
        "output": output,
        "usage": usage_dict(usage),
    }


@router.post("/v1/responses/compact")
async def compact_response(
    body: CompactRequest,
    request: Request,
    principal: Principal = Depends(require_principal),  # noqa: B008
) -> dict[str, Any]:
    if principal.kind == "web_session":
        # El chat web no compacta: la ruta es para clientes con API key.
        raise forbidden("Compaction is not available in web sessions.", code="forbidden_session")
    service: ResponseService = request.app.state.service
    settings: Settings = request.app.state.settings
    # Mismo alias y fallback que /v1/responses.
    resolved, fell_back = service.resolver.resolve(body.model)
    mapped = map_input(
        body.input,
        body.instructions,
        max_items=settings.max_input_items,
        max_text_chars=settings.max_text_chars,
    )
    history = await service.load_previous(body.previous_response_id)
    history += mapped.messages
    resource = build_compact_resource(history, max_user_items=settings.max_input_items)
    # Solo cantidades y códigos: nunca texto de los mensajes ni del resumen.
    log_event(
        "compaction.created",
        response_id=resource["id"],
        model_alias=resolved.alias,
        model_fell_back=fell_back,
        stateful=bool(body.previous_response_id),
        input_messages=len(history),
        output_items=len(resource["output"]),
        input_tokens_estimated=resource["usage"]["input_tokens"],
    )
    return resource
