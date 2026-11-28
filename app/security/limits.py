"""Límite de tamaño del body, aplicado antes de que la app lo lea completo.

- Con ``Content-Length`` mayor al tope se responde de inmediato, sin leer ni un byte.
- Sin ``Content-Length`` (chunked) o con uno válido, el body se acumula con un tope duro: al pasar
  de ``max_bytes`` se corta la lectura y se responde 400 ``limit_exceeded``. Solo un body que cabe
  en el tope llega a la app, así que la memoria por petición queda acotada a ``max_bytes``.
"""

from __future__ import annotations

import json
from typing import Any

from app.api.errors import invalid


class BodySizeLimitMiddleware:
    def __init__(self, app: Any, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def _reject(self, send: Any) -> None:
        err = invalid(f"Request body exceeds {self.max_bytes} bytes.", code="limit_exceeded")
        body = json.dumps(err.body()).encode()
        await send(
            {
                "type": "http.response.start",
                "status": 400,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                    (b"connection", b"close"),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = dict(scope.get("headers") or [])
        length = headers.get(b"content-length", b"")
        if length.isascii() and length.isdigit() and int(length) > self.max_bytes:
            await self._reject(send)
            return

        buffered: list[dict[str, Any]] = []
        total = 0
        while True:
            message = await receive()
            buffered.append(message)
            if message["type"] != "http.request":  # http.disconnect: la app lo verá al repetir
                break
            total += len(message.get("body", b""))
            if total > self.max_bytes:
                await self._reject(send)
                return
            if not message.get("more_body", False):
                break

        replay = iter(buffered)

        async def replay_receive() -> dict[str, Any]:
            nxt = next(replay, None)
            return nxt if nxt is not None else await receive()

        await self.app(scope, replay_receive, send)
