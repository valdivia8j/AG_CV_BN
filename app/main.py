"""Punto de entrada: uvicorn --factory app.main:create_app"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api.errors import install_error_handlers
from app.api.routes_compact import router as compact_router
from app.api.routes_responses import router as responses_router
from app.api.routes_web import STATIC_DIR
from app.api.routes_web import router as web_router
from app.config import Settings, get_settings
from app.observability.logging import setup_logging
from app.observability.tracing import setup_tracing, shutdown_tracing
from app.security.deps import build_security
from app.security.headers import SecurityHeadersMiddleware
from app.security.limits import BodySizeLimitMiddleware
from app.wiring import Components, build_components


def create_app(settings: Settings | None = None, components: Components | None = None) -> FastAPI:
    settings = settings or get_settings()
    setup_logging(settings)  # antes de construir componentes: sus avisos ya salen en JSON
    components = components or build_components(settings)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        await components.aclose()
        shutdown_tracing()  # vacía los spans pendientes antes de apagar

    app = FastAPI(
        title="cv-agent",
        version="0.1.0",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.service = components.service
    app.state.security = build_security(settings)
    # Orden: el último en agregarse es el más externo. CORS va por fuera para que el preflight no
    # pase por auth/límites y para que los errores 400/401/429 también lleven sus cabeceras CORS.
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=settings.max_body_bytes)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_allow_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        # La barrera es el origen (lista cerrada); las cabeceras no. La auth va en Bearer, sin
        # cookies ni credenciales ambientales, y la suite de conformidad (navegador) envía
        # cabeceras propias que, listadas una a una, hacían que el preflight diera 400.
        allow_headers=["*"],
        max_age=600,
    )
    # Cabeceras de seguridad (CSP, nosniff...) en todas las respuestas, también las de error y las
    # de CORS: se agrega después de CORS para quedar por fuera. ASGI puro: no bufferiza el SSE.
    app.add_middleware(SecurityHeadersMiddleware)
    install_error_handlers(app)
    app.include_router(responses_router)
    app.include_router(compact_router)
    if settings.web_chat_enabled:  # desactivado: "/", "/static/*" y "/session" responden 404
        app.include_router(web_router)
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    # Último: queda como middleware más externo y la traza cubre auth, límites y CORS.
    setup_tracing(settings, app)
    return app
