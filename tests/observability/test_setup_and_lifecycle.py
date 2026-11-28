import asyncio
import logging
import subprocess
import sys

import pytest
from fastapi import FastAPI
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.trace import StatusCode

import app.observability.tracing as tracing
from app.api.schemas import CreateResponseRequest
from app.llm.fake_provider import FakeTurn
from tests.conftest import REPO

LONG_TEXT = " ".join(f"palabra{i}" for i in range(60))  # supera con holgura la retención de 64


def test_importing_the_app_does_not_construct_or_import_the_cloud_exporter():
    code = (
        "import sys, app.main, app.observability.tracing;"
        "print('opentelemetry.exporter.cloud_trace' in sys.modules)"
    )
    out = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=REPO
    )
    assert out.stdout.strip() == "False"


@pytest.fixture
def isolated_tracing(monkeypatch):
    """Evita tocar el proveedor global: captura lo que setup_tracing intentaría instalar."""
    installed: list[TracerProvider] = []
    monkeypatch.setattr(trace, "set_tracer_provider", installed.append)
    monkeypatch.setattr(tracing, "_installed_provider", None)
    return installed


def test_exporter_none_installs_nothing(settings_factory, isolated_tracing):
    tracing.setup_tracing(settings_factory(otel_exporter="none"), FastAPI())
    assert isolated_tracing == []


def test_console_exporter_installs_provider_and_instruments_the_app(
    settings_factory, isolated_tracing
):
    app = FastAPI()
    tracing.setup_tracing(settings_factory(otel_exporter="console"), app)
    assert len(isolated_tracing) == 1 and isinstance(isolated_tracing[0], TracerProvider)
    assert getattr(app, "_is_instrumented_by_opentelemetry", False) is True
    tracing.setup_tracing(settings_factory(otel_exporter="console"), FastAPI())
    assert len(isolated_tracing) == 1  # no reinstala el proveedor
    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

    FastAPIInstrumentor.uninstrument_app(app)


def test_gcp_exporter_is_built_only_when_enabled(settings_factory, isolated_tracing, monkeypatch):
    import opentelemetry.exporter.cloud_trace as cloud_trace

    built: list[str | None] = []

    class FakeCloudExporter:
        def __init__(self, project_id=None, **_):
            built.append(project_id)

        def export(self, spans):
            from opentelemetry.sdk.trace.export import SpanExportResult

            return SpanExportResult.SUCCESS

        def shutdown(self):
            pass

        def force_flush(self, timeout_millis=30000):
            return True

    monkeypatch.setattr(cloud_trace, "CloudTraceSpanExporter", FakeCloudExporter)
    tracing.setup_tracing(settings_factory(otel_exporter="none", gcp_project="proj-x"))
    assert built == []
    tracing.setup_tracing(settings_factory(otel_exporter="gcp", gcp_project="proj-x"))
    assert built == ["proj-x"]
    tracing.shutdown_tracing()  # no falla y es idempotente
    tracing.shutdown_tracing()


def test_add_span_event_sanitizes_attributes():
    tracer = TracerProvider().get_tracer("t")
    with tracer.start_as_current_span("s") as span:
        tracing.add_span_event("x", n=1, ok=True, none=None, items=["a", "b"], obj=object())
    ev = span.events[0]
    assert ev.attributes["cvagent.n"] == 1 and ev.attributes["cvagent.ok"] is True
    assert "cvagent.none" not in ev.attributes
    assert list(ev.attributes["cvagent.items"]) == ["a", "b"]
    assert isinstance(ev.attributes["cvagent.obj"], str)


async def _prepared(client, text="cuéntame algo"):
    service = client.app.state.service
    return service, await service.prepare(CreateResponseRequest.model_validate({"input": text}))


async def test_early_closed_stream_ends_spans_without_detach_errors(app_factory, exporter, caplog):
    client, _ = app_factory([FakeTurn(text=LONG_TEXT)])
    service, turn = await _prepared(client)
    gen = service.run_stream(turn)
    seen = []
    with caplog.at_level(logging.DEBUG):
        async for chunk in gen:
            seen.append(chunk)
            if "response.output_text.delta" in chunk:
                break  # el cliente corta a mitad del stream
        await gen.aclose()
    assert any("response.output_text.delta" in c for c in seen)
    assert not [r for r in caplog.records if r.name.startswith("opentelemetry")]
    assert not [r for r in caplog.records if "detach" in r.getMessage().lower()]
    spans = {s.name: s for s in exporter.get_finished_spans()}
    assert {"agent.turn", "llm.call"} <= set(spans)  # todos cerrados (finished)
    assert spans["agent.turn"].attributes["cvagent.status"] == "aborted"
    assert spans["llm.call"].parent.span_id == spans["agent.turn"].context.span_id


async def test_stream_consumed_in_one_task_and_closed_from_another_has_no_detach_errors(
    app_factory, exporter, caplog
):
    """Starlette puede cerrar el generador desde otra tarea (p. ej. al cancelar): con contexto
    adjunto a través de los yields eso rompería el detach de OTel."""
    client, _ = app_factory([FakeTurn(text=LONG_TEXT)])
    service, turn = await _prepared(client)
    gen = service.run_stream(turn)

    async def consume_some() -> None:
        async for chunk in gen:
            if "response.output_text.delta" in chunk:
                return

    with caplog.at_level(logging.DEBUG):
        await asyncio.create_task(consume_some())
        await asyncio.create_task(gen.aclose())
    assert not [r for r in caplog.records if r.name.startswith("opentelemetry")]
    names = {s.name for s in exporter.get_finished_spans()}
    assert {"agent.turn", "llm.call"} <= names
    assert trace.get_current_span().get_span_context().is_valid is False  # nada quedó adjunto


async def test_cancelled_run_json_ends_spans(app_factory, exporter, caplog):
    client, fake = app_factory([FakeTurn(text="x")])
    fake.delay_s = 5.0
    service, turn = await _prepared(client)
    with caplog.at_level(logging.DEBUG):
        task = asyncio.create_task(service.run_json(turn))
        await asyncio.sleep(0.1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert not [r for r in caplog.records if r.name.startswith("opentelemetry")]
    spans = {s.name: s for s in exporter.get_finished_spans()}
    assert {"agent.turn", "llm.call"} <= set(spans)
    assert spans["agent.turn"].status.status_code != StatusCode.ERROR
    assert spans["agent.turn"].attributes["cvagent.status"] == "aborted"


class _MiniFirestore:
    """Solo collection().document().set()/get(): lo que usa FirestoreStore.put."""

    def __init__(self):
        self.db = {}

    def collection(self, _name):
        client = self

        class Col:
            def document(self, doc_id):
                class Doc:
                    async def set(self, data):
                        client.db[doc_id] = data

                return Doc()

        return Col()


async def test_state_trimmed_is_a_span_event_with_sizes_only(exporter):
    from datetime import UTC, datetime

    from app.llm.base import Message, TextPart
    from app.state.firestore_store import FirestoreStore
    from app.state.store import StoredResponse

    secret_text = "contenido-privado-" + "y" * 400
    msgs = [
        Message("user" if i % 2 == 0 else "assistant", [TextPart(secret_text)]) for i in range(6)
    ]
    store = FirestoreStore(
        _MiniFirestore(), max_bytes=1_500, clock=lambda: datetime(2026, 11, 26, tzinfo=UTC)
    )
    with tracing.tracer.start_as_current_span("t") as span:
        await store.put(StoredResponse(id="resp_" + "c" * 24, messages=msgs, created_at=1))
    event = next(e for e in span.events if e.name == "state.trimmed")
    assert event.attributes["cvagent.dropped_messages"] > 0
    assert event.attributes["cvagent.original_bytes"] > event.attributes["cvagent.kept_bytes"]
    assert "contenido-privado" not in str(dict(event.attributes))
