import logging

from fastapi.testclient import TestClient

from app.llm.fake_provider import FakeTurn
from app.security.deps import client_ip
from tests.conftest import TEST_API_KEY


def _post(c, **kw):
    return c.post("/v1/responses", json={"input": "x"}, **kw)


def test_requires_valid_api_key(app_factory):
    client, _ = app_factory([FakeTurn(text="ok")])
    anon = TestClient(client.app)
    r = anon.post("/v1/responses", json={"input": "x"})
    assert r.status_code == 401
    assert r.headers["www-authenticate"] == "Bearer"
    bad = anon.post(
        "/v1/responses", json={"input": "x"}, headers={"Authorization": "Bearer cvk_live_mala"}
    )
    assert bad.status_code == 401 and bad.json()["error"]["code"] == "invalid_api_key"
    assert client.post("/v1/responses", json={"input": "x"}).status_code == 200
    assert anon.get("/healthz").status_code == 200  # healthz es público


def test_auth_is_checked_before_body_validation(app_factory):
    client, _ = app_factory()
    anon = TestClient(client.app)
    assert anon.post("/v1/responses", json={"input": 123}).status_code == 401


def test_bad_key_value_never_leaks_to_response_or_logs(app_factory, caplog):
    client, _ = app_factory()
    anon = TestClient(client.app)
    secret = "cvk_live_SUPER-SECRET-ATTEMPT-1234567890"
    with caplog.at_level(logging.DEBUG):
        r = _post(anon, headers={"Authorization": f"Bearer {secret}"})
        s = _post(anon, headers={"Authorization": "Bearer cvs_é.1.é".encode("latin-1")})
    assert r.status_code == 401 and s.status_code == 401
    assert "SUPER-SECRET" not in r.text and "SUPER-SECRET" not in str(r.headers)
    assert "SUPER-SECRET" not in caplog.text
    assert "cvs_é" not in caplog.text and "cvs_é" not in s.text


def test_valid_key_never_logged(app_factory, caplog):
    client, _ = app_factory([FakeTurn(text="ok")])
    with caplog.at_level(logging.DEBUG):
        assert _post(client).status_code == 200
    assert TEST_API_KEY not in caplog.text


def test_session_token_can_call_api(app_factory):
    client, _ = app_factory([FakeTurn(text="ok")])
    token, _ = client.app.state.security.sessions.issue()
    anon = TestClient(client.app)
    r = _post(anon, headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 200


def test_session_turn_cap_returns_401(app_factory):
    client, _ = app_factory([FakeTurn(text="ok")] * 3, session_max_turns=1)
    token, _ = client.app.state.security.sessions.issue()
    anon = TestClient(client.app)
    h = {"Authorization": f"Bearer {token}"}
    assert _post(anon, headers=h).status_code == 200
    r = _post(anon, headers=h)
    assert r.status_code == 401 and r.json()["error"]["code"] == "session_exhausted"


def test_rate_limit_returns_429(app_factory):
    client, _ = app_factory([FakeTurn(text="ok")] * 5, rate_limit_api_per_min=2)
    codes = [client.post("/v1/responses", json={"input": "x"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    r = client.post("/v1/responses", json={"input": "x"})
    assert r.json()["error"]["type"] == "too_many_requests"
    assert int(r.headers["retry-after"]) >= 1


def test_web_rate_limit_is_per_ip_using_last_forwarded_entry(app_factory):
    client, _ = app_factory([FakeTurn(text="ok")] * 10, rate_limit_web_per_min=1)
    sm = client.app.state.security.sessions
    anon = TestClient(client.app)

    def call(xff: str) -> int:
        token, _ = sm.issue()
        headers = {"Authorization": f"Bearer {token}", "X-Forwarded-For": xff}
        return _post(anon, headers=headers).status_code

    assert call("6.6.6.6, 203.0.113.9") == 200
    # Un cliente no puede esquivar el límite cambiando la primera entrada (la controla él).
    assert call("1.2.3.4, 203.0.113.9") == 429
    assert call("1.2.3.4, 203.0.113.10") == 200  # otra IP real
    # Los API keys no usan el límite por IP.
    assert _post(client).status_code == 200


class _Req:
    def __init__(self, xff, host):
        self.headers = {"x-forwarded-for": xff} if xff is not None else {}
        self.client = type("C", (), {"host": host})() if host else None


def test_client_ip_parsing():
    assert client_ip(_Req("a, 203.0.113.9", "10.0.0.1")) == "203.0.113.9"  # type: ignore[arg-type]
    assert client_ip(_Req(None, "10.0.0.1")) == "10.0.0.1"  # type: ignore[arg-type]
    assert client_ip(_Req(None, None)) == "unknown"  # type: ignore[arg-type]
    assert client_ip(_Req("2001:db8::1", "10.0.0.1")) == "2001:db8::/64"  # type: ignore[arg-type]
    # IPv4 mapeada en IPv6: misma clave que la forma IPv4.
    assert client_ip(_Req("::ffff:203.0.113.9", "10.0.0.1")) == "203.0.113.9"  # type: ignore[arg-type]
    assert client_ip(_Req("::FFFF:203.0.113.9", "10.0.0.1")) == "203.0.113.9"  # type: ignore[arg-type]
    # Basura / demasiado larga: no se usa como clave, se cae a la IP del socket.
    assert client_ip(_Req("x" * 5000, "10.0.0.1")) == "10.0.0.1"  # type: ignore[arg-type]
    assert client_ip(_Req("1.2.3.4, <script>", "10.0.0.1")) == "10.0.0.1"  # type: ignore[arg-type]


def test_body_too_large(app_factory):
    client, _ = app_factory(max_body_bytes=1000)
    r = client.post("/v1/responses", json={"input": "x" * 2000})
    assert r.status_code == 400 and r.json()["error"]["code"] == "limit_exceeded"


def test_body_limit_applies_before_auth(app_factory):
    client, _ = app_factory(max_body_bytes=1000)
    anon = TestClient(client.app)
    assert anon.post("/v1/responses", json={"input": "x" * 2000}).status_code == 400


def test_chunked_body_without_content_length_is_capped(app_factory):
    client, _ = app_factory(max_body_bytes=1000)

    def chunks():
        yield b'{"input":"'
        for _ in range(9):
            yield b"y" * 500

    r = client.post("/v1/responses", content=chunks(), headers={"Content-Type": "application/json"})
    assert "content-length" not in r.request.headers
    assert r.status_code == 400 and r.json()["error"]["code"] == "limit_exceeded"


def test_body_at_limit_is_accepted(app_factory):
    client, _ = app_factory([FakeTurn(text="ok")], max_body_bytes=1000)
    body = b'{"input":"' + b"a" * (1000 - 12) + b'"}'
    assert len(body) == 1000
    r = client.post("/v1/responses", content=body, headers={"Content-Type": "application/json"})
    assert r.status_code == 200


def test_cors_allows_conformance_runner_only(app_factory):
    client, _ = app_factory()
    ok = client.options(
        "/v1/responses",
        headers={
            "Origin": "https://openresponses.org",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "authorization,content-type",
        },
    )
    assert ok.headers.get("access-control-allow-origin") == "https://openresponses.org"
    assert "access-control-allow-credentials" not in ok.headers
    www = client.options(
        "/v1/responses",
        headers={
            "Origin": "https://www.openresponses.org",  # origen real de la suite de conformidad
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "authorization,content-type",
        },
    )
    assert www.headers.get("access-control-allow-origin") == "https://www.openresponses.org"
    other = client.options(
        "/v1/responses",
        headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"},
    )
    assert "access-control-allow-origin" not in other.headers
    # El origen permitido puede pedir cualquier cabecera (la suite de conformidad manda las suyas)
    extra_headers = client.options(
        "/v1/responses",
        headers={
            "Origin": "https://openresponses.org",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "authorization,content-type,x-api-key,openai-beta",
        },
    )
    assert extra_headers.status_code == 200
    assert extra_headers.headers["access-control-allow-origin"] == "https://openresponses.org"
    # ...pero un origen ajeno sigue sin recibir permiso, pida lo que pida.
    evil_headers = client.options(
        "/v1/responses",
        headers={
            "Origin": "https://evil.example",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "authorization,x-evil",
        },
    )
    assert "access-control-allow-origin" not in evil_headers.headers
    simple = client.get("/healthz", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in simple.headers


def test_error_responses_keep_open_responses_shape(app_factory):
    client, _ = app_factory()
    r = client.get("/nope")
    assert r.status_code == 404 and r.json()["error"]["code"] == "not_found"
    r = client.get("/v1/responses")
    assert r.status_code == 405 and r.json()["error"]["type"] == "invalid_request"
