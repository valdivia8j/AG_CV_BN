"""Cabeceras de seguridad para todas las respuestas (CSP estricta: sin inline ni CDNs).

Middleware ASGI puro (no ``BaseHTTPMiddleware``): no envuelve ni bufferiza el cuerpo, así que el
streaming SSE de ``/v1/responses`` sigue emitiendo cada evento al instante. Solo añade cabeceras
al mensaje ``http.response.start`` y respeta las que la ruta ya haya fijado (p. ej. el
``Cache-Control: no-cache`` del SSE o las cabeceras CORS, que no toca).
"""

from __future__ import annotations

from typing import Any

CSP = (
    "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; "
    "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
)

_COMMON = [
    (b"content-security-policy", CSP.encode()),
    (b"x-content-type-options", b"nosniff"),
    (b"referrer-policy", b"no-referrer"),
    (b"permissions-policy", b"camera=(), microphone=(), geolocation=()"),
    (b"strict-transport-security", b"max-age=31536000"),
]


def _is_static(path: str) -> bool:
    return path == "/" or path.startswith("/static/")


def default_headers(path: str) -> list[tuple[bytes, bytes]]:
    """Cabeceras por defecto de una ruta.

    Los estáticos se revalidan siempre (sin nombre con hash no se puede cachear a largo plazo);
    todo lo demás (API, sesiones, errores) no se almacena.
    """
    cache = b"no-cache" if _is_static(path) else b"no-store"
    return [*_COMMON, (b"cache-control", cache)]


class SecurityHeadersMiddleware:
    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        defaults = default_headers(scope.get("path", ""))

        async def send_with_headers(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.start":
                present = {k.lower() for k, _ in message.get("headers", [])}
                message["headers"] = [
                    *message.get("headers", []),
                    *(h for h in defaults if h[0] not in present),
                ]
            await send(message)

        await self.app(scope, receive, send_with_headers)
