import asyncio
import logging

import pytest
from fastapi.testclient import TestClient

from app.llm.base import LLMError, LLMRateLimitError, TextDelta
from app.llm.fake_provider import FakeProvider, FakeTurn
from app.main import create_app
from app.security.auth import hash_key
from app.state.store import StoredResponse
from app.wiring import build_components
from tests.conftest import TEST_API_KEY
from tests.contract.schema import RESPONSE_SCHEMA, assert_valid, streaming_event_schema
from tests.helpers import parse_sse

TERMINAL = {"response.completed", "response.incomplete", "response.failed"}
WEATHER = [{"type": "function", "name": "get_weather", "parameters": {"type": "object"}}]


def _stream(client, body: dict) -> tuple[list[dict], str]:
    with client.stream("POST", "/v1/responses", json={**body, "stream": True}) as r:
        assert r.status_code == 200
        raw = r.read().decode("utf-8")
    events = parse_sse(raw)
    for ev in events:
        schema = streaming_event_schema(ev["type"])
        if schema is None:
            assert ev["type"].startswith("cvagent:"), ev["type"]
        else:
            assert_valid(schema, ev)
    return events, raw


def _only_one_terminal(events: list[dict]) -> None:
    terminals = [e["type"] for e in events if e["type"] in TERMINAL]
    assert len(terminals) == 1 and events[-1]["type"] == terminals[0]


def _client_with(settings_factory, fake, **kwargs) -> TestClient:
    settings = settings_factory(
        llm_provider="fake",
        llm_model="m",
        model_aliases={"cv-agent": "fake:m"},
        agent_api_key_hashes=[hash_key(TEST_API_KEY)],
        **kwargs.pop("overrides", {}),
    )
    components = build_components(settings, provider_factories={"fake": lambda: fake}, **kwargs)
    return TestClient(
        create_app(settings, components), headers={"Authorization": f"Bearer {TEST_API_KEY}"}
    )


def test_healthz(app_factory):
    client, _ = app_factory()
    assert client.get("/healthz").json() == {"status": "ok"}
    assert client.get("/health").json() == {"status": "ok"}  # la sonda externa de Cloud Run


def test_json_response(app_factory):
    client, _ = app_factory([FakeTurn(text="Soy el asistente de Nombre.")])
    r = client.post("/v1/responses", json={"model": "cv-agent", "input": "¿Quién eres?"})
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "response" and body["status"] == "completed"
    assert body["model"] == "cv-agent"
    assert body["output"][0]["content"][0]["text"] == "Soy el asistente de Nombre."
    assert_valid(RESPONSE_SCHEMA, body)


def test_streaming_response(app_factory):
    client, _ = app_factory([FakeTurn(text="Hola desde el stream")])
    with client.stream("POST", "/v1/responses", json={"input": "hola", "stream": True}) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        raw = r.read().decode("utf-8")
    events = parse_sse(raw)
    types = [e["type"] for e in events]
    assert types[0] == "response.created" and types[-1] == "response.completed"
    text = "".join(e["delta"] for e in events if e["type"] == "response.output_text.delta")
    assert text == "Hola desde el stream"
    assert [e["sequence_number"] for e in events] == list(range(len(events)))
    assert raw.rstrip().endswith("data: [DONE]")
    _stream(client, {"input": "otra vez"})  # todos los eventos validan contra el OpenAPI


def test_previous_response_id_continues_conversation(app_factory):
    client, fake = app_factory([FakeTurn(text="Primera"), FakeTurn(text="Segunda")])
    first = client.post("/v1/responses", json={"input": "uno"}).json()
    second = client.post(
        "/v1/responses", json={"input": "dos", "previous_response_id": first["id"]}
    )
    assert second.status_code == 200
    roles = [m.role for m in fake.requests[1].messages]
    assert roles == ["user", "assistant", "user"]
    assert fake.requests[1].messages[1].text() == "Primera"
    assert_valid(RESPONSE_SCHEMA, second.json())


def test_streamed_response_is_persisted(app_factory):
    client, fake = app_factory([FakeTurn(text="Primera"), FakeTurn(text="Segunda")])
    events, _ = _stream(client, {"input": "uno"})
    rid = events[0]["response"]["id"]
    r = client.post("/v1/responses", json={"input": "dos", "previous_response_id": rid})
    assert r.status_code == 200
    assert fake.requests[1].messages[1].text() == "Primera"


def test_store_false_is_not_persisted(app_factory):
    client, _ = app_factory([FakeTurn(text="x")])
    first = client.post("/v1/responses", json={"input": "uno", "store": False}).json()
    r = client.post("/v1/responses", json={"input": "dos", "previous_response_id": first["id"]})
    assert r.status_code == 404


def test_unknown_previous_response_is_404(app_factory):
    client, _ = app_factory()
    r = client.post(
        "/v1/responses", json={"input": "x", "previous_response_id": "resp_" + "0" * 24}
    )
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "previous_response_not_found"
    r2 = client.post("/v1/responses", json={"input": "x", "previous_response_id": "../etc"})
    assert r2.status_code == 404


def test_client_function_call_roundtrip(app_factory):
    client, _ = app_factory(
        [FakeTurn(tool_calls=[("get_weather", {"city": "CDMX"})]), FakeTurn(text="Hace 22C")]
    )
    first = client.post("/v1/responses", json={"input": "¿clima?", "tools": WEATHER}).json()
    assert_valid(RESPONSE_SCHEMA, first)
    call = first["output"][0]
    assert call["type"] == "function_call"
    follow = client.post(
        "/v1/responses",
        json={
            "previous_response_id": first["id"],
            "tools": WEATHER,
            "input": [
                {"type": "function_call_output", "call_id": call["call_id"], "output": "22C"}
            ],
        },
    )
    assert follow.json()["output"][0]["content"][0]["text"] == "Hace 22C"


def test_invalid_requests(app_factory):
    client, _ = app_factory()
    assert client.post("/v1/responses", json={}).status_code == 400
    assert client.post("/v1/responses", json={"input": "x", "background": True}).status_code == 400
    assert client.post("/v1/responses", json={"input": 123}).status_code == 400
    bad_tool = {"input": "x", "tools": [{"type": "web_search"}]}
    assert client.post("/v1/responses", json=bad_tool).status_code == 400


def test_model_error_in_stream_emits_failed(app_factory):
    client, fake = app_factory()
    fake.error = LLMError("caído", retryable=True, status=503)
    with client.stream("POST", "/v1/responses", json={"input": "x", "stream": True}) as r:
        events = parse_sse(r.read().decode("utf-8"))
    assert [e["type"] for e in events][-2:] == ["error", "response.failed"]
    assert client.post("/v1/responses", json={"input": "x"}).status_code == 500


# --- Notas arrastradas de revisiones previas ---


def test_incomplete_without_text_json(app_factory):
    # AgentDone.final_message None (sin texto): debe ser un recurso incomplete válido.
    client, _ = app_factory([FakeTurn(stop_reason="max_tokens")])
    r = client.post("/v1/responses", json={"input": "x"})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "incomplete"
    assert body["incomplete_details"] == {"reason": "max_output_tokens"}
    assert body["output"] == [] and body["completed_at"] is None
    assert_valid(RESPONSE_SCHEMA, body)


def test_incomplete_without_text_is_still_stored(app_factory):
    client, fake = app_factory([FakeTurn(stop_reason="max_tokens"), FakeTurn(text="ok")])
    events, _ = _stream(client, {"input": "x"})
    _only_one_terminal(events)
    assert events[-1]["type"] == "response.incomplete"
    assert events[-1]["response"]["incomplete_details"] == {"reason": "max_output_tokens"}
    rid = events[-1]["response"]["id"]
    again = client.post("/v1/responses", json={"input": "y", "previous_response_id": rid})
    # M-3: el cliente recibió ese id, así que no puede dar 404 después (se guarda el historial).
    assert again.status_code == 200
    assert [m.text() for m in fake.requests[1].messages] == ["x", "y"]


def test_incomplete_max_time_with_partial_text(settings_factory):
    fake = FakeProvider([FakeTurn(text="Parcial")], delay_s=0.5)
    client = _client_with(settings_factory, fake, overrides={"turn_timeout_s": 0.05})
    body = client.post("/v1/responses", json={"input": "x"}).json()
    assert body["status"] == "incomplete"
    assert body["incomplete_details"] == {"reason": "max_time"}
    assert_valid(RESPONSE_SCHEMA, body)


def test_llm_error_json_is_generic_500(app_factory):
    client, fake = app_factory()
    fake.error = LLMError("secreto-del-proveedor api_key=sk-123", retryable=True, status=503)
    r = client.post("/v1/responses", json={"input": "x"})
    assert r.status_code == 500
    err = r.json()["error"]
    assert err["type"] == "model_error" and err["code"] == "model_unavailable"
    assert "secreto" not in r.text and "sk-123" not in r.text and "503" not in r.text


def test_llm_rate_limit_json_is_429(app_factory):
    client, fake = app_factory()
    fake.error = LLMRateLimitError("slow down", retryable=True, status=429)
    r = client.post("/v1/responses", json={"input": "x"})
    assert r.status_code == 429 and r.json()["error"]["code"] == "rate_limit_exceeded"


def test_llm_error_stream_single_terminal_and_safe_message(app_factory):
    client, fake = app_factory()
    fake.error = LLMError("secreto-del-proveedor", retryable=True)
    events, raw = _stream(client, {"input": "x"})
    _only_one_terminal(events)
    assert [e["type"] for e in events][-2:] == ["error", "response.failed"]
    assert "secreto" not in raw
    failed = events[-1]["response"]
    assert failed["status"] == "failed" and failed["error"]["code"] == "model_unavailable"
    assert_valid(RESPONSE_SCHEMA, failed)


def test_llm_error_midstream_after_text_closes_message(settings_factory):
    class Boom(FakeProvider):
        async def stream(self, req):
            # Más largo que la retención del redactor de salida: un delta corto se queda en su
            # buffer y se descarta (sin flush) cuando el stream falla.
            yield TextDelta("uno dos tres " * 10)
            raise LLMError("corte", retryable=True)

    client = _client_with(settings_factory, Boom())
    events, _ = _stream(client, {"input": "x"})
    _only_one_terminal(events)
    assert events[-1]["type"] == "response.failed"
    assert any(e["type"] == "response.output_text.delta" for e in events)
    assert all(i["status"] != "in_progress" for i in events[-1]["response"]["output"])


def test_function_call_output_without_matching_call_is_400(app_factory):
    client, _ = app_factory()
    item = {"type": "function_call_output", "call_id": "call_x", "output": "1"}
    r = client.post("/v1/responses", json={"input": [item]})
    assert r.status_code == 400
    assert r.json()["error"]["type"] == "invalid_request"
    assert r.json()["error"]["param"] == "input"


def test_function_call_output_with_wrong_call_id_after_previous_is_400(app_factory):
    client, _ = app_factory([FakeTurn(tool_calls=[("get_weather", {"city": "CDMX"})])])
    first = client.post("/v1/responses", json={"input": "¿clima?", "tools": WEATHER}).json()
    wrong = {"type": "function_call_output", "call_id": "call_otro", "output": "22C"}
    r = client.post(
        "/v1/responses",
        json={"previous_response_id": first["id"], "tools": WEATHER, "input": [wrong]},
    )
    assert r.status_code == 400


def test_stateless_history_with_matching_pair_is_accepted(app_factory):
    client, _ = app_factory([FakeTurn(text="Hace 22C")])
    items = [
        {"type": "message", "role": "user", "content": "¿clima?"},
        {"type": "function_call", "call_id": "c1", "name": "get_weather", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "c1", "output": "22C"},
    ]
    r = client.post("/v1/responses", json={"input": items, "tools": WEATHER})
    assert r.status_code == 200
    assert_valid(RESPONSE_SCHEMA, r.json())


def test_function_call_without_output_before_user_message_is_400(app_factory):
    client, _ = app_factory()
    items = [
        {"type": "function_call", "call_id": "c1", "name": "get_weather", "arguments": "{}"},
        {"type": "message", "role": "user", "content": "hola"},
    ]
    r = client.post("/v1/responses", json={"input": items, "tools": WEATHER})
    assert r.status_code == 400


def test_unsupported_text_format_is_ignored_and_logged(app_factory, caplog):
    client, _ = app_factory([FakeTurn(text="hola")])
    body = {"input": "x", "text": {"format": {"type": "json_object"}}}
    with caplog.at_level(logging.INFO, logger="cv-agent"):
        r = client.post("/v1/responses", json=body)
    assert r.status_code == 200
    assert r.json()["text"]["format"] == {"type": "text"}
    assert any("text_format_ignored" in rec.getMessage() for rec in caplog.records)
    assert_valid(RESPONSE_SCHEMA, r.json())


def test_unknown_route_and_method_use_open_responses_error_shape(app_factory):
    client, _ = app_factory()
    r = client.get("/nope")
    assert r.status_code == 404 and "detail" not in r.json()
    assert r.json()["error"]["type"] == "not_found"
    r2 = client.get("/v1/responses")
    assert r2.status_code == 405
    assert set(r2.json()["error"]) == {"type", "code", "message", "param"}


def test_client_tool_name_clash_with_internal_is_400(settings_factory):
    client = _client_with(settings_factory, FakeProvider())
    clash = [{"type": "function", "name": "search_profile", "parameters": {"type": "object"}}]
    r = client.post("/v1/responses", json={"input": "x", "tools": clash})
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "tool_name_conflict"


def test_store_failure_does_not_break_response(settings_factory):
    class Broken:
        async def get(self, response_id):
            return None

        async def put(self, record: StoredResponse) -> None:
            raise RuntimeError("firestore caído")

    client = _client_with(settings_factory, FakeProvider(), store=Broken())
    assert client.post("/v1/responses", json={"input": "x"}).status_code == 200
    events, _ = _stream(client, {"input": "x"})
    assert events[-1]["type"] == "response.completed"


def test_internal_tool_events_are_streamed(settings_factory):
    fake = FakeProvider(
        [FakeTurn(tool_calls=[("search_profile", {"query": "ocr"})]), FakeTurn(text="Hecho")]
    )
    client = _client_with(settings_factory, fake)
    events, _ = _stream(client, {"input": "ocr?"})
    types = [e["type"] for e in events]
    assert "cvagent:tool_call.started" in types and "cvagent:tool_call.done" in types
    assert types[-1] == "response.completed"


# --- Ronda de fixes: persistencia ante cierre temprano, cierre del stream y endurecimiento ---


class SlowStore:
    """Store cuyo put tarda; registra lo guardado."""

    def __init__(self, delay_s: float = 0.2) -> None:
        self.delay_s = delay_s
        self.saved: dict[str, StoredResponse] = {}
        self.get_calls: list[str] = []

    async def get(self, response_id):
        self.get_calls.append(response_id)
        return self.saved.get(response_id)

    async def put(self, record: StoredResponse) -> None:
        await asyncio.sleep(self.delay_s)
        self.saved[record.id] = record


async def _prepared(settings_factory, fake, store):
    from app.api.schemas import CreateResponseRequest

    settings = settings_factory(
        llm_provider="fake", llm_model="m", model_aliases={"cv-agent": "fake:m"}
    )
    components = build_components(settings, provider_factories={"fake": lambda: fake}, store=store)
    service = components.service
    turn = await service.prepare(CreateResponseRequest.model_validate({"input": "hola"}))
    return service, turn


async def test_stream_persists_before_terminal_event_even_if_client_stops_there(settings_factory):
    store = SlowStore()
    service, turn = await _prepared(settings_factory, FakeProvider([FakeTurn(text="Hola")]), store)
    gen = service.run_stream(turn)
    async for chunk in gen:
        if chunk.startswith("event: response.completed"):
            break  # el cliente deja de leer y cierra al ver el evento terminal
    await gen.aclose()
    assert turn.ctx.id in store.saved


async def test_stream_persist_survives_cancellation_during_put(settings_factory):
    store = SlowStore(delay_s=0.2)
    service, turn = await _prepared(settings_factory, FakeProvider([FakeTurn(text="Hola")]), store)

    async def consume():
        async for _ in service.run_stream(turn):
            pass

    task = asyncio.create_task(consume())
    await asyncio.sleep(0.05)  # dentro de store.put
    task.cancel()
    await asyncio.sleep(0.4)
    assert turn.ctx.id in store.saved


async def test_json_persists_before_returning(settings_factory):
    store = SlowStore()
    service, turn = await _prepared(settings_factory, FakeProvider([FakeTurn(text="Hola")]), store)
    body = await service.run_json(turn)
    assert body["id"] in store.saved


async def test_client_disconnect_closes_provider_stream(settings_factory):
    closed: list[bool] = []

    class Hanging(FakeProvider):
        async def stream(self, req):
            from app.llm.base import TextDelta

            try:
                # Más largo que la retención del redactor para que el delta se emita ya.
                yield TextDelta("uno dos tres " * 10)
                await asyncio.sleep(30)
            finally:
                closed.append(True)

    service, turn = await _prepared(settings_factory, Hanging(), SlowStore(0))
    gen = service.run_stream(turn)
    async for chunk in gen:
        if "output_text.delta" in chunk:
            break
    await gen.aclose()
    assert closed == [True]


def test_failed_response_is_not_persisted(app_factory):
    client, fake = app_factory()
    fake.error = LLMError("caído", retryable=True)
    events, _ = _stream(client, {"input": "x"})
    rid = events[-1]["response"]["id"]
    fake.error = None
    r = client.post("/v1/responses", json={"input": "y", "previous_response_id": rid})
    assert r.status_code == 404


def test_previous_response_id_with_trailing_newline_never_reaches_store(settings_factory):
    store = SlowStore(0)
    client = _client_with(settings_factory, FakeProvider(), store=store)
    r = client.post(
        "/v1/responses", json={"input": "x", "previous_response_id": "resp_" + "a" * 24 + "\n"}
    )
    assert r.status_code == 404 and store.get_calls == []


def test_not_found_does_not_echo_unbounded_id(app_factory):
    client, _ = app_factory()
    r = client.post("/v1/responses", json={"input": "x", "previous_response_id": "z" * 5000})
    assert r.status_code == 404
    assert "z" * 65 not in r.text


def test_ignored_fields_log_is_bounded(app_factory, caplog):
    client, _ = app_factory()
    body = {"input": "x", "model": "m" * 500, **{("f" * 200) + str(i): 1 for i in range(30)}}
    with caplog.at_level(logging.INFO, logger="cv-agent"):
        assert client.post("/v1/responses", json=body).status_code == 200
    fields = next(r.fields for r in caplog.records if r.getMessage() == "request_fields_ignored")
    assert len(fields) == 10 and all(len(f) <= 64 for f in fields)
    requested = next(
        r.fields["requested"] for r in caplog.records if r.getMessage() == "model.alias_fallback"
    )
    assert len(requested) == 64


def _failed_events(caplog) -> list[str]:
    return [
        r.fields["error"]
        for r in caplog.records
        if getattr(r, "fields", {}).get("event") == "response.failed"
    ]


def test_json_failure_logs_one_decision_event_with_non_recording_spans(
    app_factory, caplog, monkeypatch
):
    # Con spans que no graban (sin exportador o no muestreados) no se puede leer el resultado del
    # span: el servicio lo lleva en estado local y no duplica response.failed.
    from opentelemetry import trace

    monkeypatch.setattr("app.api.service.tracer", trace.NoOpTracer())
    for error in (
        LLMError("x", retryable=True, status=503),
        LLMRateLimitError("x", retry_after=3),
        RuntimeError("inesperado"),
    ):
        client, fake = app_factory()
        fake.error = error
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="cv-agent"):
            if isinstance(error, RuntimeError):  # el TestClient re-lanza lo no controlado
                with pytest.raises(RuntimeError):
                    client.post("/v1/responses", json={"input": "x"})
            else:
                assert client.post("/v1/responses", json={"input": "x"}).status_code in (429, 500)
        assert len(_failed_events(caplog)) == 1, (error, _failed_events(caplog))


def test_stream_failure_logs_one_decision_event_with_non_recording_spans(
    app_factory, caplog, monkeypatch
):
    from opentelemetry import trace

    monkeypatch.setattr("app.api.service.tracer", trace.NoOpTracer())
    client, fake = app_factory()
    fake.error = LLMError("x", retryable=True)
    with caplog.at_level(logging.INFO, logger="cv-agent"):
        with client.stream("POST", "/v1/responses", json={"input": "x", "stream": True}) as r:
            r.read()
    assert len(_failed_events(caplog)) == 1


# --- Errores del proveedor (M-2) ---


def test_provider_rejection_of_client_input_is_a_400_not_a_500(app_factory):
    for status in (400, 413, 422):
        client, fake = app_factory()
        fake.error = LLMError("x", status=status)
        r = client.post("/v1/responses", json={"input": "x"})
        assert r.status_code == 400, status
        assert r.json()["error"]["type"] == "invalid_request"
        assert r.json()["error"]["code"] == "request_rejected"
    for status in (401, 404, 500, 503, None):  # fallas nuestras o del proveedor: siguen en 500
        client, fake = app_factory()
        fake.error = LLMError("x", status=status)
        assert client.post("/v1/responses", json={"input": "x"}).status_code == 500, status


def test_provider_rate_limit_keeps_retry_after(app_factory):
    client, fake = app_factory()
    fake.error = LLMRateLimitError("x", status=429, retry_after=2.3)
    r = client.post("/v1/responses", json={"input": "x"})
    assert r.status_code == 429 and r.headers["retry-after"] == "3"
    client2, fake2 = app_factory()
    fake2.error = LLMRateLimitError("x", status=429)
    assert "retry-after" not in client2.post("/v1/responses", json={"input": "x"}).headers


def test_provider_rejection_in_stream_is_a_failed_event_with_the_client_code(app_factory):
    client, fake = app_factory()
    fake.error = LLMError("x", status=400)
    events, _ = _stream(client, {"input": "x"})
    _only_one_terminal(events)
    assert events[-1]["type"] == "response.failed"
    assert events[-1]["response"]["error"]["code"] == "request_rejected"
