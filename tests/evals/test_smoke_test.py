import importlib.util

import httpx
import pytest

from app.llm.fake_provider import FakeTurn
from tests.conftest import REPO, TEST_API_KEY

_spec = importlib.util.spec_from_file_location("smoke_test", REPO / "scripts" / "smoke_test.py")
assert _spec and _spec.loader
smoke = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(smoke)


def _turns() -> list[FakeTurn]:
    return [FakeTurn(text="Soy un ingeniero de datos.")] * 2


async def test_smoke_passes_against_real_app(app_factory, capsys):
    client, _ = app_factory(_turns())
    transport = httpx.ASGITransport(app=client.app)
    assert await smoke.run_smoke("http://test", TEST_API_KEY, transport=transport) == []
    assert "OK (" in capsys.readouterr().out


async def test_smoke_fails_with_wrong_key(app_factory):
    client, _ = app_factory(_turns())
    transport = httpx.ASGITransport(app=client.app)
    failures = await smoke.run_smoke("http://test", "cvk_live_wrong", transport=transport)
    assert any("JSON: HTTP 401" in f for f in failures)
    assert not any("cvk_live_wrong" in f for f in failures)


async def test_smoke_reports_private_service():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, text="Forbidden")

    failures = await smoke.run_smoke("http://x", "k", transport=httpx.MockTransport(handler))
    assert any("run.invoker" in f for f in failures)


def test_main_exit_codes(monkeypatch, capsys):
    monkeypatch.delenv("SMOKE_API_KEY", raising=False)
    monkeypatch.setattr("sys.argv", ["smoke_test.py", "--url", "http://x"])
    assert smoke.main() == 2
    monkeypatch.setenv("SMOKE_API_KEY", "secret-value-xyz")
    monkeypatch.setattr("sys.argv", ["smoke_test.py", "--url", "ftp://x"])
    assert smoke.main() == 2
    assert "secret-value-xyz" not in capsys.readouterr().err


def test_main_returns_1_on_failures_and_never_prints_key(monkeypatch, capsys):
    async def fake_run(url: str, key: str, **_: object) -> list[str]:
        return ["algo falló"]

    monkeypatch.setenv("SMOKE_API_KEY", "secret-value-xyz")
    monkeypatch.setattr("sys.argv", ["smoke_test.py", "--url", "http://x"])
    monkeypatch.setattr(smoke, "run_smoke", fake_run)
    assert smoke.main() == 1
    captured = capsys.readouterr()
    assert "secret-value-xyz" not in captured.out + captured.err


@pytest.mark.parametrize("body", ["<html>oops</html>", '{"object": "resp', "[1, 2]", "null"])
async def test_smoke_survives_non_json_bodies_without_leaking_key(body):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if "authorization" not in request.headers:
            return httpx.Response(401, json={})
        return httpx.Response(200, text=body)

    failures = await smoke.run_smoke(
        "http://x", "secret-key-xyz", transport=httpx.MockTransport(handler)
    )
    assert failures  # falla de forma limpia (sin traceback)
    assert any(f.startswith("JSON:") for f in failures)
    assert any(f.startswith("SSE:") for f in failures)
    assert "secret-key-xyz" not in " ".join(failures)


async def test_smoke_flags_sse_event_name_mismatch():
    sse = (
        'event: response.created\ndata: {"type":"response.created","sequence_number":0,'
        '"response":{"id":"r"}}\n\n'
        'event: response.output_text.delta\ndata: {"type":"response.completed",'
        '"sequence_number":1,"response":{"id":"r","status":"completed"}}\n\n'
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={})
        if "authorization" not in request.headers:
            return httpx.Response(401, json={})
        if request.content and b'"stream":true' in request.content.replace(b" ", b""):
            return httpx.Response(200, text=sse)
        return httpx.Response(
            200,
            json={
                "object": "response",
                "status": "completed",
                "output": [{"type": "message", "content": [{"text": "hola"}]}],
            },
        )

    failures = await smoke.run_smoke("http://x", "k", transport=httpx.MockTransport(handler))
    assert any("no coincide" in f for f in failures)
