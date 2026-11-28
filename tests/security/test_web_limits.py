"""Controles de costo de la sesión web (I-4) y tope de salida del servidor (M-1)."""

from fastapi.testclient import TestClient

from app.llm.fake_provider import FakeTurn
from app.security.deps import client_ip

TOOLS = [{"type": "function", "name": "get_weather", "parameters": {"type": "object"}}]


class _Req:
    def __init__(self, xff):
        self.headers = {"x-forwarded-for": xff}
        self.client = None


def _web(client) -> tuple[TestClient, dict[str, str]]:
    token, _ = client.app.state.security.sessions.issue()
    return TestClient(client.app), {"Authorization": f"Bearer {token}"}


def test_ipv6_clients_share_the_bucket_of_their_slash_64():
    same = {
        client_ip(_Req("2001:db8:0:1::1")),  # type: ignore[arg-type]
        client_ip(_Req("2001:db8:0:1:ffff:ffff:ffff:ffff")),  # type: ignore[arg-type]
    }
    assert same == {"2001:db8:0:1::/64"}
    assert client_ip(_Req("2001:db8:0:2::1")) != client_ip(_Req("2001:db8:0:1::1"))  # type: ignore[arg-type]
    assert client_ip(_Req("203.0.113.9")) == "203.0.113.9"  # type: ignore[arg-type]


def test_web_rate_limit_cannot_be_bypassed_by_rotating_ipv6_addresses(app_factory):
    client, _ = app_factory([FakeTurn(text="ok")] * 5, rate_limit_web_per_min=1)
    anon, auth = _web(client)

    def call(ip: str) -> int:
        r = anon.post("/v1/responses", json={"input": "x"}, headers={**auth, "X-Forwarded-For": ip})
        return r.status_code

    assert call("2001:db8:0:1::1") == 200
    assert call("2001:db8:0:1::2") == 429
    assert call("2001:db8:0:1:dead:beef:0:3") == 429
    assert call("2001:db8:0:2::1") == 200  # otro /64


def test_web_session_cannot_send_client_tools(app_factory):
    client, fake = app_factory([FakeTurn(text="ok")] * 2)
    anon, auth = _web(client)
    r = anon.post("/v1/responses", json={"input": "x", "tools": TOOLS}, headers=auth)
    assert r.status_code == 400 and r.json()["error"]["param"] == "tools"
    assert fake.requests == []
    # Las API keys conservan las tools del cliente.
    assert client.post("/v1/responses", json={"input": "x", "tools": TOOLS}).status_code == 200


def test_web_session_output_tokens_are_capped(app_factory):
    client, fake = app_factory([FakeTurn(text="ok")] * 3, web_max_output_tokens=512)
    anon, auth = _web(client)
    for body in ({"input": "x"}, {"input": "x", "max_output_tokens": 4000}):
        assert anon.post("/v1/responses", json=body, headers=auth).status_code == 200
    anon2, auth2 = _web(client)
    r = anon2.post("/v1/responses", json={"input": "x", "max_output_tokens": 100}, headers=auth2)
    assert r.status_code == 200
    assert [q.max_output_tokens for q in fake.requests] == [512, 512, 100]
    # El recurso sigue reflejando lo que pidió el cliente.
    assert r.json()["max_output_tokens"] == 100


def test_web_session_body_is_smaller_than_the_api_limit(app_factory):
    client, _ = app_factory([FakeTurn(text="ok")] * 2, web_max_body_bytes=2000)
    anon, auth = _web(client)
    r = anon.post("/v1/responses", json={"input": "x" * 3000}, headers=auth)
    assert r.status_code == 400 and r.json()["error"]["code"] == "limit_exceeded"
    # Con API key el tope sigue siendo el general.
    assert client.post("/v1/responses", json={"input": "x" * 3000}).status_code == 200


def test_api_key_keeps_requested_output_tokens_up_to_the_server_cap(app_factory):
    client, fake = app_factory([FakeTurn(text="ok")] * 3, llm_max_output_tokens=1000)
    for requested in (None, 300, 64000):
        body = {"input": "x"} | ({"max_output_tokens": requested} if requested else {})
        assert client.post("/v1/responses", json=body).status_code == 200
    # M-1: un max_output_tokens del cliente nunca supera LLM_MAX_OUTPUT_TOKENS.
    assert [q.max_output_tokens for q in fake.requests] == [1000, 300, 1000]
