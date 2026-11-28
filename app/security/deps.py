from __future__ import annotations

import ipaddress
import logging
from dataclasses import dataclass

from fastapi import Request

from app.api.errors import APIError, rate_limited
from app.config import Settings
from app.security.auth import Authenticator, Principal
from app.security.ratelimit import TokenBucketLimiter
from app.security.session import SessionManager

logger = logging.getLogger("cv-agent")


@dataclass
class SecurityContext:
    authenticator: Authenticator
    sessions: SessionManager | None
    api_limiter: TokenBucketLimiter
    web_limiter: TokenBucketLimiter


def build_security(settings: Settings) -> SecurityContext:
    sessions = None
    if settings.session_signing_key is not None and settings.session_signing_key.get_secret_value():
        sessions = SessionManager(
            settings.session_signing_key.get_secret_value().encode(),
            ttl_s=settings.session_ttl_s,
            max_turns=settings.session_max_turns,
        )
    return SecurityContext(
        authenticator=Authenticator(settings.agent_api_key_hashes, sessions),
        sessions=sessions,
        api_limiter=TokenBucketLimiter(settings.rate_limit_api_per_min),
        web_limiter=TokenBucketLimiter(settings.rate_limit_web_per_min),
    )


def client_ip(request: Request) -> str:
    # En Cloud Run, el front end de Google AGREGA la IP real al final de X-Forwarded-For;
    # las entradas anteriores pueden venir del cliente, así que se usa la última.
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        candidate = forwarded.split(",")[-1].strip()
        try:  # solo IPs válidas: evita claves arbitrarias (y gigantes) en el rate limiter
            ip = ipaddress.ip_address(candidate)
            if isinstance(ip, ipaddress.IPv6Address):
                if ip.ipv4_mapped is not None:
                    return str(ip.ipv4_mapped)  # ::ffff:a.b.c.d y a.b.c.d comparten bucket
                # Un host IPv6 controla un /64: rotar direcciones no debe dar buckets nuevos.
                return str(ipaddress.ip_network(f"{ip}/64", strict=False))
            return str(ip)
        except ValueError:
            logger.warning("client_ip.invalid_forwarded_entry")
    return request.client.host if request.client else "unknown"


async def require_principal(request: Request) -> Principal:
    security: SecurityContext = request.app.state.security
    try:
        principal = security.authenticator.authenticate(request.headers.get("authorization"))
    except APIError as exc:
        # Solo el código del rechazo: nunca el token recibido.
        logger.warning("auth.rejected", extra={"code": exc.code, "status": exc.status})
        raise
    if principal.kind == "api_key":
        limiter, key = security.api_limiter, f"key:{principal.id}"
    else:
        limiter, key = security.web_limiter, f"ip:{client_ip(request)}"
    if not limiter.allow(key):
        raise rate_limited(limiter.retry_after(key))
    request.state.principal = principal
    return principal
