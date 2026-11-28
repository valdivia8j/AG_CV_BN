"""Store en Firestore para previous_response_id.

- Un documento por respuesta (id = response id) en la colección `responses`.
- `expire_at` es un datetime con zona horaria: la política TTL de Firestore borra los vencidos,
  pero ese borrado es diferido (hasta ~24 h), así que `get` también valida el vencimiento.
- Firestore limita cada documento a 1 MiB: el historial se recorta por el inicio (ver `_trim`).
- El historial se guarda como UN string JSON (`messages_json`), no como mapas anidados: los
  argumentos de tools del cliente son JSON arbitrario y Firestore rechaza arreglos dentro de
  arreglos y claves `__x__` o vacías. Un string no tiene esas restricciones y su tamaño en bytes
  es exacto. `expire_at` sigue siendo un datetime nativo para que funcione la política TTL.
- Toda llamada a Firestore tiene un timeout propio. Los errores y timeouts se propagan: `put`
  los entrega al servicio (que los registra y no tumba la respuesta) y `get` termina en un 500,
  nunca en un 404 que haría creer al cliente que el id no existe.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

from app.llm.base import Message, ToolResultPart
from app.observability.tracing import add_span_event
from app.state.serde import message_from_dict, message_to_dict
from app.state.store import RESPONSE_ID_RE, StoredResponse

logger = logging.getLogger("cv-agent")

DEFAULT_TIMEOUT_S = 4.0


def _utf8_safe(text: str) -> str:
    """Reemplaza surrogates sueltos (p. ej. "\ud800" de un cliente) que no son UTF-8 válido."""
    return text.encode("utf-8", errors="replace").decode("utf-8")


def _dumps(value: Any) -> str:
    return _utf8_safe(json.dumps(value, ensure_ascii=False, separators=(",", ":")))


def _json_size(value: Any) -> int:
    return len(_dumps(value).encode())


def _is_clean_start(message: Message) -> bool:
    """Un historial solo puede empezar en un turno de usuario sin function_call_output."""
    return message.role == "user" and not any(isinstance(p, ToolResultPart) for p in message.parts)


def _trim(messages: list[Message], max_bytes: int) -> tuple[list[dict[str, Any]], int, int] | None:
    """Serializa y recorta los mensajes más antiguos hasta caber en `max_bytes`.

    Devuelve (mensajes serializados, bytes originales, bytes finales) o None si ni el sufijo
    mínimo cabe. El sufijo conservado empieza siempre en un turno de usuario limpio, así que
    nunca separa un function_call de su function_call_output y siempre incluye el último turno
    de usuario completo (con su cadena de tools).
    """
    dicts = [message_to_dict(m) for m in messages]
    sizes = [_json_size(d) + 1 for d in dicts]  # +1: la coma del arreglo
    total = sum(sizes)
    if total <= max_bytes:
        return dicts, total, total
    remaining = total
    for i, message in enumerate(messages):
        if i > 0 and _is_clean_start(message) and remaining <= max_bytes:
            return dicts[i:], total, remaining
        remaining -= sizes[i]
    return None


class FirestoreStore:
    def __init__(
        self,
        client: Any = None,
        *,
        project: str | None = None,
        collection: str = "responses",
        ttl_hours: int = 24,
        max_bytes: int = 900_000,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        if client is None:
            # Import y cliente perezosos: solo existen si STATE_BACKEND=firestore.
            from google.cloud import firestore

            client = firestore.AsyncClient(project=project)
        self._client = client
        self._col = client.collection(collection)
        self._ttl = timedelta(hours=ttl_hours)
        self._max_bytes = max_bytes
        self._timeout_s = timeout_s
        self._clock = clock

    def close(self) -> None:
        """Cierra el cliente (el `close()` de AsyncClient es síncrono). Tolera fakes sin close."""
        close = getattr(self._client, "close", None)
        if callable(close):
            try:
                close()
            except Exception:  # noqa: BLE001 - cerrar al apagar no debe fallar el apagado
                logger.warning(
                    "state.close_failed", extra={"fields": {"event": "state.close_failed"}}
                )

    async def get(self, response_id: str) -> StoredResponse | None:
        if not RESPONSE_ID_RE.fullmatch(response_id):
            return None  # un id con otro formato no puede existir; no se consulta Firestore
        async with asyncio.timeout(self._timeout_s):
            snapshot = await self._col.document(response_id).get()
        if not snapshot.exists:
            return None
        data = snapshot.to_dict() or {}
        expire_at = data.get("expire_at")
        if not isinstance(expire_at, datetime):
            return None  # sin TTL válido el documento viviría para siempre: se ignora
        if expire_at.tzinfo is None:
            expire_at = expire_at.replace(tzinfo=UTC)
        if expire_at <= self._clock():
            return None  # el borrado por TTL de Firestore no es inmediato
        try:
            raw = json.loads(data["messages_json"])
            if not isinstance(raw, list):
                raise TypeError("messages_json must be a JSON array")
            return StoredResponse(
                id=response_id,
                messages=[message_from_dict(m) for m in raw],
                created_at=int(data.get("created_at", 0)),
            )
        except (KeyError, TypeError, ValueError):  # JSONDecodeError es ValueError
            # Documento ilegible (esquema viejo o dañado): se trata como ausente, sin contenido.
            logger.warning("state.corrupt", extra={"fields": {"event": "state.corrupt"}})
            return None

    async def put(self, record: StoredResponse) -> None:
        if not RESPONSE_ID_RE.fullmatch(record.id):
            raise ValueError("invalid response id")
        # -1: el string final suma "[" y "]" y un separador menos que los "+1 por mensaje" de _trim.
        trimmed = _trim(record.messages, self._max_bytes - 1)
        if trimmed is None:
            add_span_event("state.too_large", max_bytes=self._max_bytes)
            logger.warning(
                "state.too_large",
                extra={"fields": {"event": "state.too_large", "max_bytes": self._max_bytes}},
            )
            return
        messages, original_bytes, kept_bytes = trimmed
        if len(messages) < len(record.messages):
            add_span_event(
                "state.trimmed",
                original_bytes=original_bytes,
                kept_bytes=kept_bytes,
                dropped_messages=len(record.messages) - len(messages),
            )
            logger.warning(
                "state.trimmed",
                extra={
                    "fields": {
                        "event": "state.trimmed",
                        "original_bytes": original_bytes,
                        "kept_bytes": kept_bytes,
                        "dropped_messages": len(record.messages) - len(messages),
                        "kept_messages": len(messages),
                    }
                },
            )
        doc = {
            "messages_json": _dumps(messages),
            "created_at": record.created_at,
            "expire_at": self._clock() + self._ttl,
        }
        async with asyncio.timeout(self._timeout_s):
            await self._col.document(record.id).set(doc)
