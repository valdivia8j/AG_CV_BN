"""Chat web: página estática (mismo origen) y emisión de tokens de sesión de corta vida."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse

from app.api.errors import rate_limited
from app.security.deps import SecurityContext, client_ip

STATIC_DIR = Path(__file__).resolve().parents[1] / "static"
router = APIRouter()


@router.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html", media_type="text/html; charset=utf-8")


@router.post("/session", include_in_schema=False)
async def create_session(request: Request) -> dict[str, object]:
    settings = request.app.state.settings
    security: SecurityContext = request.app.state.security
    if security.sessions is None:  # sin SESSION_SIGNING_KEY no hay chat web
        raise HTTPException(status_code=404)
    key = f"session-ip:{client_ip(request)}"
    if not security.web_limiter.allow(key):
        raise rate_limited(security.web_limiter.retry_after(key))
    token, expires_at = security.sessions.issue()
    return {"token": token, "expires_at": expires_at, "max_turns": settings.session_max_turns}
