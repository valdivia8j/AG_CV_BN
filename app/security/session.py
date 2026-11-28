"""Tokens de sesión del chat web: HMAC-SHA256, expiración y tope de turnos (contador en memoria)."""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import time
from collections.abc import Callable

from app.api.errors import unauthorized

SESSION_PREFIX = "cvs_"
_PRUNE_THRESHOLD = 10_000


class SessionManager:
    """Formato: ``cvs_<sid>.<exp>.<firma>``; la firma cubre ``sid.exp``.

    El contador de turnos vive en memoria de este proceso (ver ADR-020): con varias instancias
    el tope efectivo es por instancia. Quien no tiene la clave no puede alargar la expiración.
    """

    def __init__(
        self,
        signing_key: bytes,
        *,
        ttl_s: int = 1800,
        max_turns: int = 20,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._key = signing_key
        self._ttl_s = ttl_s
        self._max_turns = max_turns
        self._clock = clock
        self._turns: dict[str, tuple[int, int]] = {}  # sid -> (turnos, exp)

    def _sign(self, payload: str) -> str:
        digest = hmac.new(self._key, payload.encode(), hashlib.sha256).digest()
        return base64.urlsafe_b64encode(digest).rstrip(b"=").decode()

    def issue(self) -> tuple[str, int]:
        sid = secrets.token_hex(8)
        exp = int(self._clock()) + self._ttl_s
        return f"{SESSION_PREFIX}{sid}.{exp}.{self._sign(f'{sid}.{exp}')}", exp

    def _prune(self) -> None:
        now = self._clock()
        self._turns = {k: v for k, v in self._turns.items() if v[1] >= now}

    def verify(self, token: str) -> str:
        """Valida firma y expiración y cuenta un turno. Devuelve el id de sesión."""
        if not token.startswith(SESSION_PREFIX):
            raise unauthorized("invalid_session")
        try:
            sid, exp_s, sig = token[len(SESSION_PREFIX) :].split(".")
        except ValueError as exc:
            raise unauthorized("invalid_session") from exc
        # Se comparan bytes: compare_digest con str no ASCII lanzaría TypeError (500).
        expected = self._sign(f"{sid}.{exp_s}").encode()
        if not hmac.compare_digest(sig.encode("utf-8"), expected):
            raise unauthorized("invalid_session")
        now = self._clock()
        if not (exp_s.isascii() and exp_s.isdigit()) or int(exp_s) < now:
            raise unauthorized("session_expired")
        count = self._turns.get(sid, (0, int(exp_s)))[0] + 1
        if count > self._max_turns:
            raise unauthorized("session_exhausted")
        if len(self._turns) > _PRUNE_THRESHOLD:
            self._prune()
        self._turns[sid] = (count, int(exp_s))
        return sid
