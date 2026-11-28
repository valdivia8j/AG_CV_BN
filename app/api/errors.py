"""Errores con el formato de Open Responses: {"error": {type, code, message, param}}."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import StrEnum

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.security.headers import default_headers

logger = logging.getLogger("cv-agent")


class ErrorType(StrEnum):
    # El OpenAPI oficial (tests/contract/openapi.json) define ErrorPayload.type como string
    # libre, sin enum ni sufijo `_error`: se mantienen estos valores.
    INVALID_REQUEST = "invalid_request"
    NOT_FOUND = "not_found"
    TOO_MANY_REQUESTS = "too_many_requests"
    MODEL_ERROR = "model_error"
    SERVER_ERROR = "server_error"


@dataclass(eq=False)
class APIError(Exception):
    status: int
    type: ErrorType
    code: str | None
    message: str
    param: str | None = None
    headers: dict[str, str] | None = None

    def body(self) -> dict[str, object]:
        return {
            "error": {
                "type": self.type.value,
                "code": self.code,
                "message": self.message,
                "param": self.param,
            }
        }


def invalid(message: str, code: str = "invalid_body", param: str | None = None) -> APIError:
    return APIError(400, ErrorType.INVALID_REQUEST, code, message, param)


def unauthorized(code: str = "invalid_api_key") -> APIError:
    return APIError(
        401,
        ErrorType.INVALID_REQUEST,
        code,
        "Missing or invalid credentials.",
        None,
        {"WWW-Authenticate": "Bearer"},
    )


def forbidden(message: str, code: str = "forbidden") -> APIError:
    return APIError(403, ErrorType.INVALID_REQUEST, code, message)


def not_found_previous(response_id: str) -> APIError:
    return APIError(
        404,
        ErrorType.NOT_FOUND,
        "previous_response_not_found",
        f"Previous response '{response_id[:64]}' was not found or has expired.",
        "previous_response_id",
    )


def rate_limited(retry_after_s: int | None = None) -> APIError:
    headers = {"Retry-After": str(retry_after_s)} if retry_after_s else None
    return APIError(
        429,
        ErrorType.TOO_MANY_REQUESTS,
        "rate_limit_exceeded",
        "Too many requests. Retry later.",
        None,
        headers,
    )


def request_rejected() -> APIError:
    """El proveedor LLM rechazó el contenido del cliente (schema de tool, imagen, contexto...)."""
    return invalid(
        "The model provider rejected the request content (tools, images or context size).",
        code="request_rejected",
    )


def model_error() -> APIError:
    return APIError(
        500, ErrorType.MODEL_ERROR, "model_unavailable", "The model provider failed to respond."
    )


def server_error() -> APIError:
    return APIError(500, ErrorType.SERVER_ERROR, "internal_error", "Internal server error.")


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(APIError)
    async def _api_error(_: Request, exc: APIError) -> JSONResponse:
        return JSONResponse(exc.body(), status_code=exc.status, headers=exc.headers)

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(p) for p in first.get("loc", []) if p != "body") or None
        err = invalid(str(first.get("msg", "Invalid request body.")), param=loc)
        return JSONResponse(err.body(), status_code=400)

    @app.exception_handler(StarletteHTTPException)
    async def _http(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        # Rutas desconocidas (404) o métodos no permitidos (405): mismo formato de error.
        status = exc.status_code
        kind = ErrorType.NOT_FOUND if status == 404 else ErrorType.INVALID_REQUEST
        code = {404: "not_found", 405: "method_not_allowed"}.get(status, "http_error")
        message = {404: "Not found.", 405: "Method not allowed."}.get(status, "Request failed.")
        err = APIError(status, kind, code, message)
        return JSONResponse(err.body(), status_code=status, headers=getattr(exc, "headers", None))

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled_error", exc_info=exc)
        # ServerErrorMiddleware responde por fuera de todo el stack: las cabeceras se fijan aquí.
        headers = {k.decode(): v.decode() for k, v in default_headers(request.url.path)}
        return JSONResponse(server_error().body(), status_code=500, headers=headers)
