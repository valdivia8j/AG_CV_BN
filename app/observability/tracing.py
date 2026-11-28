"""OpenTelemetry: Cloud Trace en producción, consola en desarrollo, nada en tests por defecto.

Reglas de uso de los spans (las sigue todo el código de la app):
- Atributos solo con metadatos (ids, conteos, modos, tokens). Nunca texto del usuario, prompts,
  respuestas del modelo, texto de fragmentos recuperados ni credenciales.
- Los generadores asíncronos que ceden eventos (`run_stream`, el orquestador) NO adjuntan el
  contexto de OTel a través de un `yield`: abren el span con `tracer.start_span(...)`, lo cierran
  en `finally` y solo adjuntan el contexto (`in_span`) alrededor de secciones sin `yield`. Así un
  cierre anticipado o desde otra tarea no deja contextos huérfanos ni "Failed to detach context".
"""

from __future__ import annotations

import os
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
)
from opentelemetry.trace import Span

from app.config import Settings

tracer = trace.get_tracer("cv-agent")

# Proveedor que instaló setup_tracing (para vaciarlo al apagar). None = nada instalado.
_installed_provider: TracerProvider | None = None


def in_span(span: Span) -> Any:
    """Hace `span` el activo dentro de un bloque `with` SIN cerrarlo al salir.

    Solo para secciones sin `yield` (un `await` sí es seguro: la tarea es la misma).
    """
    return trace.use_span(
        span, end_on_exit=False, record_exception=False, set_status_on_exception=False
    )


def _attr_value(value: Any) -> Any:
    if isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, list | tuple | set | frozenset):
        return [str(v) for v in value]
    return str(value)


def add_span_event(name: str, **attrs: Any) -> None:
    """Agrega un evento (con atributos `cvagent.*`) al span activo, si está grabando."""
    span = trace.get_current_span()
    if not span.is_recording():
        return
    span.add_event(
        name, {f"cvagent.{k}": _attr_value(v) for k, v in attrs.items() if v is not None}
    )


def _build_provider(settings: Settings) -> TracerProvider:
    resource = Resource.create(
        {"service.name": "cv-agent", "service.version": os.getenv("K_REVISION", "local")}
    )
    provider = TracerProvider(resource=resource)
    if settings.otel_exporter == "gcp":
        # Import y construcción solo aquí: nunca al importar el módulo ni con otel_exporter=none.
        from opentelemetry.exporter.cloud_trace import CloudTraceSpanExporter
        from opentelemetry.propagate import set_global_textmap
        from opentelemetry.propagators.cloud_trace_propagator import CloudTraceFormatPropagator
        from opentelemetry.propagators.composite import CompositePropagator
        from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

        provider.add_span_processor(
            BatchSpanProcessor(CloudTraceSpanExporter(project_id=settings.gcp_project))
        )
        # Cloud Run entrega la traza del front end en X-Cloud-Trace-Context.
        set_global_textmap(
            CompositePropagator([CloudTraceFormatPropagator(), TraceContextTextMapPropagator()])
        )
    else:
        provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
    return provider


def setup_tracing(settings: Settings, app: Any = None) -> None:
    """Instala el proveedor solo si OTEL_EXPORTER es `console` o `gcp`; idempotente."""
    global _installed_provider
    if settings.otel_exporter == "none":
        return
    if _installed_provider is None:
        provider = _build_provider(settings)
        trace.set_tracer_provider(provider)
        _installed_provider = provider
    if app is not None:
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

        # Sin spans send/receive: en SSE habría uno por cada trozo enviado (ruido y costo).
        FastAPIInstrumentor.instrument_app(
            app,
            tracer_provider=_installed_provider,
            excluded_urls="healthz,/health$",
            exclude_spans=["receive", "send"],
        )


def shutdown_tracing() -> None:
    """Vacía y apaga el proveedor instalado por setup_tracing (llamar al apagar el servicio)."""
    global _installed_provider
    provider, _installed_provider = _installed_provider, None
    if provider is not None:
        provider.shutdown()
