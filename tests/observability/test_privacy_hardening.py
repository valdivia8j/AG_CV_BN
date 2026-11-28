import json
import logging

from fastapi.testclient import TestClient
from opentelemetry.trace import StatusCode

from app.llm.base import LLMError
from app.observability.logging import JsonFormatter
from app.observability.redaction import MASK, redact_preview
from tests.conftest import TEST_API_KEY
from tests.helpers import parse_sse

PHONE = "+52 55 1234 5678"
EMAIL = "otra.persona@example.com"
TEXT = f"Mi tel es {PHONE}, correo {EMAIL}"
ALLOWED = "contacto@example.com"


def _lines(caplog):
    fmt = JsonFormatter(project=None, secrets=[])
    return [fmt.format(r) for r in caplog.records]


def _span_blob(exporter):
    parts = []
    for span in exporter.get_finished_spans():
        parts += [span.name, *(str(v) for v in (span.attributes or {}).values())]
        for event in span.events:
            parts += [event.name, *(str(v) for v in (event.attributes or {}).values())]
        parts.append(span.status.description or "")
    return "\n".join(parts)


def _assert_no_pii(text):
    for needle in ("5678", "1234", "otra.persona", "example.com"):
        assert needle not in text, needle


# --- 1. input_preview enmascara correos y teléfonos ------------------------------------------


def test_redact_preview_masks_phone_email_and_credentials_before_truncating():
    out = redact_preview(f"{TEXT} y {ALLOWED} y Bearer abc.def-1 y cvk_live_zzz", [ALLOWED])
    assert PHONE not in out and EMAIL not in out
    assert out.count(MASK) == 2 and ALLOWED in out
    assert "abc.def-1" not in out and "cvk_live_zzz" not in out
    assert redact_preview("0.92 0.88 0.90 versión 3.12") == "0.92 0.88 0.90 versión 3.12"


def test_request_received_masks_pii_in_every_log_and_span(app_factory, caplog, exporter):
    client, _ = app_factory()
    with caplog.at_level(logging.DEBUG):
        r = client.post("/v1/responses", json={"input": f"{TEXT} y {ALLOWED}"})
    assert r.status_code == 200
    lines = _lines(caplog)
    received = json.loads(next(ln for ln in lines if '"request.received"' in ln))
    assert MASK in received["input_preview"] and ALLOWED in received["input_preview"]
    _assert_no_pii("\n".join(lines))
    _assert_no_pii(_span_blob(exporter))


def test_pii_split_by_the_truncation_point_is_masked_first(app_factory, caplog):
    client, _ = app_factory()
    text = "x" * 296 + " 55 1234 5678 fin"  # el teléfono cruza el corte de 300
    with caplog.at_level(logging.INFO, logger="cv-agent"):
        client.post("/v1/responses", json={"input": text})
    received = next(r for r in caplog.records if r.getMessage() == "request.received")
    preview = received.fields["input_preview"]
    assert "55" not in preview.replace("x", "") and "12" not in preview


# --- 2. redacción por nombre de clave ---------------------------------------------------------


def test_sensitive_key_names_are_redacted_but_usage_counters_are_not():
    fmt = JsonFormatter(project=None, secrets=[])
    record = logging.LogRecord("cv-agent", logging.INFO, __file__, 1, "m", None, None)
    record.fields = {
        "Authorization": "lo-que-sea",
        "x_api_key": "valor1",
        "apikey": "valor2",
        "DB_PASSWORD": "valor3",
        "access_token": "valor4",
        "client_secret": "valor5",
        "nested": {"password": ["a", "b"], "ok": 1},
        "input_tokens": 12,
        "output_tokens": 3,
        "cache_read_tokens": 1,
    }
    data = json.loads(fmt.format(record))
    for key in ("Authorization", "x_api_key", "apikey", "DB_PASSWORD", "access_token"):
        assert data[key] == "[REDACTED]", key
    assert data["client_secret"] == "[REDACTED]"
    assert data["nested"] == {"password": "[REDACTED]", "ok": 1}
    assert (data["input_tokens"], data["output_tokens"], data["cache_read_tokens"]) == (12, 3, 1)


# --- 3 y 4. formatear nunca lanza y la línea es UTF-8 segura ----------------------------------


class _Boom:
    def __str__(self):
        raise RuntimeError("no se puede imprimir")

    __repr__ = __str__


def test_format_never_raises_on_unprintable_objects_and_bad_message_args():
    fmt = JsonFormatter(project=None, secrets=[])
    rec = logging.LogRecord("cv-agent", logging.WARNING, __file__, 1, "x", None, None)
    rec.fields = {"event": "e", "obj": _Boom(), "ok": 1}
    data = json.loads(fmt.format(rec))
    assert data["event"] == "e" and data["ok"] == 1 and "unprintable" in data["obj"]

    bad = logging.LogRecord("cv-agent", logging.ERROR, __file__, 1, "valor %d y %s", ("x",), None)
    data = json.loads(fmt.format(bad))
    assert data["message"] == "valor %d y %s" and data["format_error"] == "TypeError"

    unprintable_msg = logging.LogRecord("cv-agent", logging.ERROR, __file__, 1, _Boom(), None, None)
    data = json.loads(fmt.format(unprintable_msg))
    assert data["severity"] == "ERROR" and "unprintable" in data["message"]


def test_final_line_is_valid_utf8_with_lone_surrogates():
    fmt = JsonFormatter(project=None, secrets=[])
    rec = logging.LogRecord("cv-agent", logging.INFO, __file__, 1, "hola \ud800 fin", None, None)
    rec.fields = {"input_preview": "texto \ud800 roto"}
    line = fmt.format(rec)
    line.encode("utf-8")  # no lanza
    assert json.loads(line)["input_preview"] == "texto ? roto"


def test_surrogate_in_the_user_input_reaches_the_log_safely(app_factory, caplog):
    client, _ = app_factory()
    with caplog.at_level(logging.INFO, logger="cv-agent"):
        client.post(
            "/v1/responses",
            content=b'{"input": "hola \\ud800 mundo"}',
            headers={"content-type": "application/json"},
        )
    for line in _lines(caplog):
        line.encode("utf-8")


# --- 5. run_json: error inesperado ------------------------------------------------------------


def _no_raise_client(client):
    return TestClient(
        client.app,
        raise_server_exceptions=False,
        headers={"Authorization": f"Bearer {TEST_API_KEY}"},
    )


def test_json_unexpected_error_marks_the_turn_failed(app_factory, exporter, caplog):
    client, fake = app_factory()
    fake.error = RuntimeError(f"boom con {TEXT}")
    with caplog.at_level(logging.INFO, logger="cv-agent"):
        r = _no_raise_client(client).post("/v1/responses", json={"input": "hola"})
    assert r.status_code == 500 and r.json()["error"]["type"] == "server_error"
    turn = next(s for s in exporter.get_finished_spans() if s.name == "agent.turn")
    assert turn.attributes["cvagent.status"] == "failed"
    assert turn.status.status_code == StatusCode.ERROR
    failed = [
        r for r in caplog.records if getattr(r, "fields", {}).get("event") == "response.failed"
    ]
    assert len(failed) == 1 and failed[0].fields["error"] == "internal_error"
    assert not any(
        getattr(r, "fields", {}).get("event") == "response.completed" for r in caplog.records
    )


# --- 6. los textos de excepción no repiten datos del usuario ------------------------------------


def test_exception_logs_mask_phone_and_email_json_llm_error(app_factory, caplog, exporter):
    client, fake = app_factory()
    fake.error = LLMError(f"el proveedor citó: {TEXT}", retryable=True, status=503)
    with caplog.at_level(logging.INFO):
        assert client.post("/v1/responses", json={"input": "hola"}).status_code == 500
    assert any(r.exc_info for r in caplog.records)  # se conserva el traceback
    lines = _lines(caplog)
    assert any('"exception"' in ln and "LLMError" in ln for ln in lines)
    _assert_no_pii("\n".join(lines))
    _assert_no_pii(_span_blob(exporter))


def test_exception_logs_mask_phone_and_email_stream_and_unhandled(app_factory, caplog):
    client, fake = app_factory()
    fake.error = RuntimeError(f"explotó con {TEXT}")
    with caplog.at_level(logging.INFO):
        with client.stream("POST", "/v1/responses", json={"input": "x", "stream": True}) as r:
            events = parse_sse(r.read().decode("utf-8"))
        assert events[-1]["type"] == "response.failed"
        # y por el handler global de excepciones (ruta JSON)
        assert (
            _no_raise_client(client).post("/v1/responses", json={"input": "x"}).status_code == 500
        )
    lines = _lines(caplog)
    assert any("stream_error" in ln for ln in lines) and any(
        "unhandled_error" in ln for ln in lines
    )
    assert any("RuntimeError" in ln for ln in lines)
    _assert_no_pii("\n".join(lines))


def test_exception_logs_mask_rate_limit(app_factory, caplog):
    from app.llm.base import LLMRateLimitError

    client, fake = app_factory()
    fake.error = LLMRateLimitError(f"límite: {TEXT}", retryable=True, status=429)
    with caplog.at_level(logging.INFO):
        assert client.post("/v1/responses", json={"input": "hola"}).status_code == 429
    _assert_no_pii("\n".join(_lines(caplog)))
