"""Logs JSON a stdout (Cloud Logging los ingiere como jsonPayload) correlacionados con trazas.

Solo se registran metadatos: el único campo que lleva texto del usuario es `input_preview` de
`request.received`, truncado a 300 caracteres (spec §6) y con correos, teléfonos y credenciales
enmascarados antes de truncar. Cualquier secreto se redacta al formatear, el texto de las
excepciones también pierde correos y teléfonos, y formatear nunca lanza.
"""

from __future__ import annotations

import json
import logging
import re
import sys
from datetime import UTC, datetime
from typing import Any

from opentelemetry import trace

from app.config import Settings
from app.llm.base import Usage
from app.observability.redaction import CREDENTIAL_PATTERNS, mask_pii
from app.observability.tracing import add_span_event

logger = logging.getLogger("cv-agent")

REDACTED = "[REDACTED]"
MAX_DEPTH = 6

# Claves cuyo valor se redacta entero, sea cual sea su contenido. `token` no cubre el plural:
# `input_tokens` y similares son contadores de uso, no credenciales.
_SENSITIVE_KEY = re.compile(r"authorization|api_?key|password|secret|token(?!s)")

# Atributos propios de LogRecord: todo lo demás en record.__dict__ llegó por `extra=`.
_STANDARD_ATTRS = frozenset(
    {
        *vars(logging.LogRecord("", 0, "", 0, "", None, None)),
        "message",
        "asctime",
        "taskName",
    }
)

# Severidades de Cloud Logging (los nombres de niveles de Python ya coinciden).
_SEVERITY = {
    logging.DEBUG: "DEBUG",
    logging.INFO: "INFO",
    logging.WARNING: "WARNING",
    logging.ERROR: "ERROR",
    logging.CRITICAL: "CRITICAL",
}


def _severity(levelno: int) -> str:
    for level in sorted(_SEVERITY, reverse=True):
        if levelno >= level:
            return _SEVERITY[level]
    return "DEFAULT"


class JsonFormatter(logging.Formatter):
    def __init__(self, project: str | None, secrets: list[str]) -> None:
        super().__init__()
        self._project = project
        self._secrets = sorted({s for s in secrets if s}, key=len, reverse=True)

    def _redact(self, text: str) -> str:
        for secret in self._secrets:
            text = text.replace(secret, REDACTED)
        return CREDENTIAL_PATTERNS.sub(REDACTED, text)

    def _text(self, value: Any) -> str:
        """str(value) redactado; un objeto cuyo __str__ falla no tumba el log."""
        try:
            return self._redact(str(value))
        except Exception:  # noqa: BLE001
            return f"<unprintable {type(value).__name__}>"

    def _scrub(self, value: Any, depth: int = 0) -> Any:
        """Copia serializable del valor con los secretos redactados (antes de json.dumps, para
        no depender de cómo JSON escapa comillas o saltos de línea dentro del secreto)."""
        if isinstance(value, str):
            return self._redact(value)
        if value is None or isinstance(value, bool | int | float):
            return value
        if depth >= MAX_DEPTH:
            return self._text(value)
        if isinstance(value, dict):
            return {
                self._text(k): (
                    REDACTED
                    if _SENSITIVE_KEY.search(self._text(k).lower())
                    else self._scrub(v, depth + 1)
                )
                for k, v in value.items()
            }
        if isinstance(value, list | tuple | set | frozenset):
            return [self._scrub(v, depth + 1) for v in value]
        return self._text(value)

    def _build(self, record: logging.LogRecord) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        extras = {k: v for k, v in record.__dict__.items() if k not in _STANDARD_ATTRS}
        fields = extras.pop("fields", None)
        payload.update(extras)
        if isinstance(fields, dict):
            payload.update(fields)
        elif fields is not None:
            payload["fields"] = fields
        # Los campos centrales van al final: ningún extra puede suplantarlos.
        payload["severity"] = _severity(record.levelno)
        try:
            payload["message"] = record.getMessage()
        except Exception as exc:  # noqa: BLE001 - args que no calzan con la plantilla
            payload["message"] = self._text(record.msg)
            payload["format_error"] = type(exc).__name__
        payload["logger"] = record.name
        payload["time"] = datetime.fromtimestamp(record.created, UTC).isoformat()
        if record.exc_info:
            # El texto de la excepción puede repetir datos del usuario (p. ej. un error del
            # proveedor que cita el prompt): se enmascaran correos y teléfonos.
            payload["exception"] = mask_pii(self.formatException(record.exc_info))
        ctx = trace.get_current_span().get_span_context()
        if ctx.is_valid:
            trace_id = format(ctx.trace_id, "032x")
            payload["logging.googleapis.com/trace"] = (
                f"projects/{self._project}/traces/{trace_id}" if self._project else trace_id
            )
            payload["logging.googleapis.com/spanId"] = format(ctx.span_id, "016x")
            payload["logging.googleapis.com/trace_sampled"] = ctx.trace_flags.sampled
        return payload

    def format(self, record: logging.LogRecord) -> str:
        """Una línea JSON válida y UTF-8 segura. Nunca lanza: un log roto no debe romper la app."""
        try:
            line = json.dumps(self._scrub(self._build(record)), ensure_ascii=False, default=str)
        except Exception as exc:  # noqa: BLE001
            line = json.dumps(
                {
                    "severity": "ERROR",
                    "message": self._text(record.msg),
                    "logger": record.name,
                    "format_error": type(exc).__name__,
                },
                ensure_ascii=False,
            )
        # Un surrogate suelto (p. ej. en un preview) no es UTF-8 válido: se reemplaza.
        return line.encode("utf-8", "replace").decode("utf-8")


class _StdoutHandler(logging.StreamHandler):  # type: ignore[type-arg]
    """Escribe en el sys.stdout vigente en cada emisión (no el de cuando se creó el handler)."""

    def __init__(self) -> None:
        logging.Handler.__init__(self)

    @property
    def stream(self) -> Any:
        return sys.stdout

    @stream.setter
    def stream(self, _value: Any) -> None:  # StreamHandler lo asigna; aquí se ignora
        pass


def setup_logging(settings: Settings) -> None:
    """Agrega (una sola vez) un handler JSON a stdout sin quitar los existentes (p. ej. caplog).

    Es idempotente: una nueva llamada actualiza formateador (secretos) y nivel, no duplica.
    """
    root = logging.getLogger()
    formatter = JsonFormatter(settings.gcp_project, settings.secret_values())
    existing = next((h for h in root.handlers if isinstance(h.formatter, JsonFormatter)), None)
    if existing is None:
        existing = _StdoutHandler()
        root.addHandler(existing)
    existing.setFormatter(formatter)
    root.setLevel(settings.log_level.upper())


def log_event(event: str, level: int = logging.INFO, **fields: Any) -> None:
    logger.log(level, event, extra={"fields": {"event": event, **fields}})


def emit_event(event: str, level: int = logging.INFO, **fields: Any) -> None:
    """Evento de decisión: registro de log con nombre estable y evento en el span activo."""
    log_event(event, level, **fields)
    add_span_event(event, **fields)


def truncate(text: str, n: int = 300) -> str:
    return text if len(text) <= n else text[:n] + "…"


def estimate_cost_usd(usage: Usage, settings: Settings) -> float:
    per_in = settings.cost_per_mtok_input_usd / 1_000_000
    per_out = settings.cost_per_mtok_output_usd / 1_000_000
    return (
        usage.input_tokens * per_in
        + usage.cache_read_tokens * per_in * 0.1
        + usage.cache_write_tokens * per_in * 1.25
        + usage.output_tokens * per_out
    )
