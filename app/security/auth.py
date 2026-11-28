"""API keys del agente: se guardan como hash SHA-256 y se comparan en tiempo constante."""

from __future__ import annotations

import hashlib
import hmac
import logging
import re
import secrets
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from app.api.errors import unauthorized

if TYPE_CHECKING:
    from app.security.session import SessionManager

logger = logging.getLogger("cv-agent")

API_KEY_PREFIX = "cvk_live_"
MAX_TOKEN_CHARS = 512  # una key real mide ~52; evita hashear cabeceras gigantes
_SHA256_HEX = re.compile(r"[0-9a-f]{64}")


def generate_api_key() -> str:
    return API_KEY_PREFIX + secrets.token_urlsafe(32)


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Principal:
    kind: Literal["api_key", "web_session"]
    id: str


class Authenticator:
    def __init__(self, api_key_hashes: list[str], sessions: SessionManager | None) -> None:
        normalized = [h.strip().lower() for h in api_key_hashes if h.strip()]
        valid = [h for h in normalized if _SHA256_HEX.fullmatch(h)]
        if len(valid) != len(normalized):
            # Solo el conteo: nunca el valor, que podría ser una key pegada por error.
            logger.warning(
                "auth.malformed_hashes_ignored", extra={"ignored": len(normalized) - len(valid)}
            )
        self._hashes = [h.encode("ascii") for h in valid]
        self._sessions = sessions

    def authenticate(self, authorization: str | None) -> Principal:
        if not authorization:
            raise unauthorized()
        scheme, _, rest = authorization.partition(" ")
        token = rest.strip()
        if scheme.lower() != "bearer" or not token or len(token) > MAX_TOKEN_CHARS:
            raise unauthorized()
        from app.security.session import SESSION_PREFIX

        if token.startswith(SESSION_PREFIX) and self._sessions is not None:
            return Principal("web_session", self._sessions.verify(token))
        digest = hash_key(token)
        candidate = digest.encode("ascii")
        # Recorre todas las keys sin cortar en la primera coincidencia.
        matched = False
        for stored in self._hashes:
            matched |= hmac.compare_digest(candidate, stored)
        if matched:
            return Principal("api_key", digest[:8])
        raise unauthorized()
