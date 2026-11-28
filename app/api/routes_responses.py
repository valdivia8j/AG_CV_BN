from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from app.api.errors import invalid
from app.api.schemas import CreateResponseRequest
from app.api.service import ResponseService
from app.config import Settings
from app.security.auth import Principal
from app.security.deps import require_principal

router = APIRouter()


# Cloud Run reserva /healthz en su frontend público (devuelve un 404 de Google), así que la
# sonda externa (smoke test) usa /health; /healthz se conserva para local y Docker.
@router.get("/health")
@router.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/v1/responses")
async def create_response(
    body: CreateResponseRequest,
    request: Request,
    principal: Principal = Depends(require_principal),  # noqa: B008
) -> Response:
    service: ResponseService = request.app.state.service
    settings: Settings = request.app.state.settings
    output_cap = None
    if principal.kind == "web_session":
        # Sesión web anónima: sin tools propias, body menor y tope de salida propio.
        if body.tools:
            raise invalid("Client tools are not available in web sessions.", param="tools")
        if len(await request.body()) > settings.web_max_body_bytes:
            raise invalid(
                f"Request body exceeds {settings.web_max_body_bytes} bytes.", code="limit_exceeded"
            )
        output_cap = settings.web_max_output_tokens
    turn = await service.prepare(body, output_tokens_cap=output_cap)
    if body.stream:
        return StreamingResponse(
            service.run_stream(turn),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
    return JSONResponse(await service.run_json(turn))
