import json
import logging
import sys

import pytest
from opentelemetry.sdk.trace import TracerProvider
from pydantic import SecretStr

from app.llm.base import Usage
from app.observability.logging import (
    JsonFormatter,
    emit_event,
    estimate_cost_usd,
    log_event,
    setup_logging,
    truncate,
)


def _record(msg="evento", level=logging.INFO, **fields):
    record = logging.LogRecord("cv-agent", level, __file__, 1, msg, None, None)
    record.fields = fields
    return record


def test_json_format_with_fields_and_secret_redaction():
    fmt = JsonFormatter(project="proj", secrets=["sk-ant-SECRETO"])
    line = fmt.format(
        _record("response.completed", event="response.completed", leaked="sk-ant-SECRETO", n=3)
    )
    data = json.loads(line)
    assert data["severity"] == "INFO"
    assert data["event"] == "response.completed" and data["n"] == 3
    assert "sk-ant-SECRETO" not in line and data["leaked"] == "[REDACTED]"
    assert data["logger"] == "cv-agent" and data["message"] == "response.completed"
    assert "time" in data


@pytest.mark.parametrize(
    "secret",
    [
        "cvk_live_abcDEF123_-xyz",
        "cvs_abc.def-123_xyz",
        "sk-ant-api03-AbC_dEf-123",
        "Bearer abc.def-123",
    ],
)
def test_token_patterns_are_redacted_anywhere(secret):
    fmt = JsonFormatter(project=None, secrets=[])
    record = _record(f"auth {secret}", nested={"k": [f"x {secret} y"]}, **{secret: 1})
    try:
        raise ValueError(f"boom {secret}")
    except ValueError:
        record.exc_info = sys.exc_info()
    line = fmt.format(record)
    token = secret.split(" ")[-1]
    assert token not in line and "[REDACTED]" in line


def test_secret_values_with_json_special_chars_are_redacted():
    secret = 'pa"ss\\wo\nrd-0123456789'
    fmt = JsonFormatter(project=None, secrets=[secret])
    line = fmt.format(_record(f"x {secret} y", other=secret))
    data = json.loads(line)
    assert data["other"] == "[REDACTED]" and "pa" + '"' + "ss" not in line


def test_extras_at_top_level_and_non_dict_fields_are_kept():
    fmt = JsonFormatter(project=None, secrets=[])
    top = logging.LogRecord("cv-agent", logging.WARNING, __file__, 1, "auth.rejected", None, None)
    top.code = "invalid_api_key"
    top.status = 401
    data = json.loads(fmt.format(top))
    assert data["severity"] == "WARNING" and data["code"] == "invalid_api_key"
    assert data["status"] == 401
    as_list = logging.LogRecord("cv-agent", logging.INFO, __file__, 1, "ignored", None, None)
    as_list.fields = ["a", "b"]
    assert json.loads(fmt.format(as_list))["fields"] == ["a", "b"]


def test_extras_cannot_override_core_fields():
    fmt = JsonFormatter(project=None, secrets=[])
    data = json.loads(fmt.format(_record("m", severity="HACKED", logger="x")))
    assert data["severity"] == "INFO" and data["logger"] == "cv-agent"


@pytest.mark.parametrize(
    ("level", "expected"),
    [
        (logging.DEBUG, "DEBUG"),
        (logging.INFO, "INFO"),
        (logging.WARNING, "WARNING"),
        (logging.ERROR, "ERROR"),
        (logging.CRITICAL, "CRITICAL"),
    ],
)
def test_severity_mapping(level, expected):
    fmt = JsonFormatter(project=None, secrets=[])
    assert json.loads(fmt.format(_record(level=level)))["severity"] == expected


def test_trace_correlation_fields():
    tracer = TracerProvider().get_tracer("t")
    fmt = JsonFormatter(project="proj", secrets=[])
    with tracer.start_as_current_span("s") as span:
        data = json.loads(fmt.format(_record()))
    trace_id = format(span.get_span_context().trace_id, "032x")
    assert data["logging.googleapis.com/trace"] == f"projects/proj/traces/{trace_id}"
    assert data["logging.googleapis.com/spanId"] == format(span.get_span_context().span_id, "016x")
    assert data["logging.googleapis.com/trace_sampled"] is True


def test_no_trace_fields_without_active_span():
    data = json.loads(JsonFormatter(project="p", secrets=[]).format(_record()))
    assert not any(k.startswith("logging.googleapis.com") for k in data)


def test_truncate_and_cost(settings_factory):
    assert truncate("a" * 400).endswith("…") and len(truncate("a" * 400)) == 301
    assert truncate("corto") == "corto"
    s = settings_factory()
    cost = estimate_cost_usd(Usage(1_000_000, 100_000, 0, 0), s)
    assert round(cost, 4) == round(2.0 + 1.0, 4)
    cached = estimate_cost_usd(Usage(0, 0, 1_000_000, 1_000_000), s)
    assert round(cached, 4) == round(2.0 * 0.1 + 2.0 * 1.25, 4)


def test_setup_logging_is_idempotent_and_keeps_existing_handlers(
    settings_factory, clean_root_logging, capsys
):
    root = logging.getLogger()
    # create_app de otros tests ya pudo instalar el handler JSON: se parte de cero.
    root.handlers[:] = [h for h in root.handlers if not isinstance(h.formatter, JsonFormatter)]
    sentinel = logging.NullHandler()
    root.addHandler(sentinel)
    before = len(root.handlers)
    setup_logging(settings_factory(log_level="INFO"))
    setup_logging(settings_factory(log_level="INFO"))
    json_handlers = [h for h in root.handlers if isinstance(h.formatter, JsonFormatter)]
    assert len(json_handlers) == 1
    assert len(root.handlers) == before + 1 and sentinel in root.handlers
    log_event("probe.event", logging.INFO, n=1)
    line = capsys.readouterr().out.strip().splitlines()[-1]
    data = json.loads(line)
    assert data["event"] == "probe.event" and data["n"] == 1


def test_setup_logging_applies_latest_secrets_and_level(settings_factory, clean_root_logging):
    setup_logging(settings_factory(log_level="INFO"))
    setup_logging(
        settings_factory(log_level="WARNING", anthropic_api_key=SecretStr("sk-ant-nuevo-123456"))
    )
    root = logging.getLogger()
    assert root.level == logging.WARNING
    handler = next(h for h in root.handlers if isinstance(h.formatter, JsonFormatter))
    line = handler.formatter.format(_record("x sk-ant-nuevo-123456"))
    assert "sk-ant-nuevo-123456" not in line


def test_emit_event_logs_and_adds_span_event(caplog):
    tracer = TracerProvider().get_tracer("t")  # span propio: basta con que grabe
    with caplog.at_level(logging.INFO, logger="cv-agent"), tracer.start_as_current_span("s") as sp:
        emit_event("decision.x", logging.WARNING, count=2, kinds=["a", "b"], skip=None)
    rec = next(r for r in caplog.records if r.getMessage() == "decision.x")
    assert rec.levelno == logging.WARNING and rec.fields["event"] == "decision.x"
    assert rec.fields["count"] == 2
    ev = next(e for e in sp.events if e.name == "decision.x")
    assert ev.attributes["cvagent.count"] == 2
    assert list(ev.attributes["cvagent.kinds"]) == ["a", "b"]
    assert "cvagent.skip" not in ev.attributes
