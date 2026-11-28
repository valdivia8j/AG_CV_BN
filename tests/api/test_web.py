"""Chat web (T24): estáticos, /session, cabeceras de seguridad e higiene del frontend."""

import asyncio
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

from app.llm.fake_provider import FakeTurn
from app.security.deps import build_security
from app.security.headers import CSP
from tests.conftest import TEST_API_KEY
from tests.helpers import parse_sse

STATIC = Path(__file__).parents[2] / "app" / "static"
JS_TESTS = sorted((Path(__file__).parents[1] / "web").glob("*.test.js"))
EXPECTED_CSP = (
    "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; "
    "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
)
TOKENS = {
    "--bg": "#1e1716",
    "--sidebar": "#181211",
    "--surface": "#2a2120",
    "--border": "#3d3230",
    "--text": "#f3edeb",
    "--muted": "#b4a7a4",
    "--accent": "#b3263a",
    "--accent-hover": "#cf3247",
}


def _anon(client) -> TestClient:
    return TestClient(client.app)


def test_index_served_with_security_headers(app_factory):
    client, _ = app_factory()
    r = _anon(client).get("/")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    assert "Agente de CV" in r.text and "JV" in r.text
    assert r.headers["content-security-policy"] == EXPECTED_CSP == CSP
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["referrer-policy"] == "no-referrer"
    assert "camera=()" in r.headers["permissions-policy"]
    assert r.headers["cache-control"] == "no-cache"


def test_static_assets_content_types_and_cache(app_factory):
    client, _ = app_factory()
    anon = _anon(client)
    expected = {
        "chat.js": "javascript",
        "md.js": "javascript",
        "chat.css": "text/css",
        "index.html": "text/html",
    }
    for name, ctype in expected.items():
        r = anon.get(f"/static/{name}")
        assert r.status_code == 200, name
        assert ctype in r.headers["content-type"], name
        assert r.headers["cache-control"] == "no-cache", name
        assert r.headers["content-security-policy"] == EXPECTED_CSP, name
    assert anon.get("/static/no-existe.js").status_code == 404
    assert anon.get("/static/../config.py").status_code in (400, 404)


def test_security_headers_on_errors_and_cors_preserved(app_factory):
    client, _ = app_factory(cors_allow_origins=["https://openresponses.org"])
    anon = _anon(client)
    for r in (
        anon.get("/no-existe"),  # 404
        anon.post("/v1/responses", json={"input": "hola"}),  # 401
    ):
        assert r.headers["content-security-policy"] == EXPECTED_CSP, r.status_code
        assert r.headers["x-content-type-options"] == "nosniff"
        assert r.headers["cache-control"] == "no-store"
    pre = anon.options(
        "/v1/responses",
        headers={
            "Origin": "https://openresponses.org",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "authorization,content-type",
        },
    )
    assert pre.status_code == 200
    assert pre.headers["access-control-allow-origin"] == "https://openresponses.org"
    assert pre.headers["x-content-type-options"] == "nosniff"
    ok = client.post(
        "/v1/responses",
        json={"input": "hola"},
        headers={"Origin": "https://openresponses.org"},
    )
    assert ok.headers["access-control-allow-origin"] == "https://openresponses.org"


def test_security_headers_on_unhandled_500(app_factory):
    client, _ = app_factory()
    app = client.app

    @app.get("/_boom")
    async def boom() -> None:
        raise RuntimeError("boom")

    r = TestClient(app, raise_server_exceptions=False).get("/_boom")
    assert r.status_code == 500
    assert r.headers["content-security-policy"] == EXPECTED_CSP


def test_sse_streaming_keeps_security_headers_and_session_auth(app_factory):
    client, _ = app_factory([FakeTurn(text="Hola desde el chat")])
    anon = _anon(client)
    token = anon.post("/session").json()["token"]
    r = anon.post(
        "/v1/responses",
        json={"input": "hola", "stream": True},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    assert r.headers["content-security-policy"] == EXPECTED_CSP
    assert r.headers["cache-control"] == "no-cache"  # el de la ruta SSE se respeta
    types = [e["type"] for e in parse_sse(r.text)]
    assert types[0] == "response.created" and types[-1] == "response.completed"


def test_session_flow_and_rate_limit(app_factory):
    client, _ = app_factory([FakeTurn(text="Hola desde el chat")], rate_limit_web_per_min=2)
    anon = _anon(client)
    first = anon.post("/session")
    data = first.json()
    assert data["token"].startswith("cvs_") and data["max_turns"] == 20
    assert isinstance(data["expires_at"], int)
    assert first.headers["cache-control"] == "no-store"
    r = anon.post(
        "/v1/responses",
        json={"input": "hola"},
        headers={"Authorization": f"Bearer {data['token']}"},
    )
    assert r.status_code == 200
    anon.post("/session")
    limited = anon.post("/session")
    assert limited.status_code == 429
    assert int(limited.headers["retry-after"]) >= 1
    assert limited.json()["error"]["code"] == "rate_limit_exceeded"


def test_web_chat_can_be_disabled(app_factory):
    client, _ = app_factory(web_chat_enabled=False)
    anon = _anon(client)
    assert anon.get("/").status_code == 404
    assert anon.get("/static/chat.js").status_code == 404
    assert anon.post("/session").status_code == 404


def test_session_unavailable_without_signing_key(app_factory, settings_factory):
    client, _ = app_factory()
    client.app.state.security = build_security(settings_factory(session_signing_key=None))
    assert _anon(client).post("/session").status_code == 404


# --- Higiene del frontend (regresión) ---
def _static_files() -> list[Path]:
    return sorted(p for p in STATIC.iterdir() if p.is_file())


def test_static_files_are_unbranded_and_have_no_external_resources():
    names = {p.name for p in _static_files()}
    assert {"index.html", "chat.css", "chat.js", "md.js"} <= names
    for path in _static_files():
        low = path.read_text(encoding="utf-8").lower()
        assert "[marca de terceros]" not in low, path.name
        assert "http://" not in low and "//cdn" not in low and "cdn." not in low, path.name
        assert "@import" not in low, path.name
        if path.suffix in (".html", ".css"):
            assert "https://" not in low, path.name
        assert not re.search(r"\b(?:src|href)\s*=\s*[\"'](?:https?:)?//", low), path.name


def test_static_files_never_inject_html_or_eval():
    forbidden = (
        "innerhtml",
        "outerhtml",
        "insertadjacenthtml",
        "document.write",
        "eval(",
        "new function",
        "dangerouslysetinnerhtml",
        "createcontextualfragment",
        "srcdoc",
    )
    for path in _static_files():
        low = path.read_text(encoding="utf-8").lower()
        for token in forbidden:
            assert token not in low, f"{path.name}: {token}"
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    assert not re.search(r"\sstyle\s*=", html) and not re.search(r"\son\w+\s*=", html)
    assert not re.search(r"<script(?![^>]*\bsrc=)[^>]*>", html)  # sin scripts inline
    assert "<style" not in html


def test_css_has_design_tokens_and_accessibility_hooks():
    css = (STATIC / "chat.css").read_text(encoding="utf-8")
    for name, value in TOKENS.items():
        assert f"{name}: {value}" in css
    assert "prefers-reduced-motion" in css and ":focus-visible" in css
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    assert 'lang="es"' in html and 'name="viewport"' in html
    assert "Asistente de IA que responde con el perfil de Nombre Ejemplo" in html


def _luminance(hex_color: str) -> float:
    rgb = [int(hex_color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def _contrast(a: str, b: str) -> float:
    hi, lo = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def test_color_contrast_meets_wcag_aa():
    t = TOKENS
    pairs = [
        (t["--text"], t["--bg"]),
        (t["--text"], t["--surface"]),
        (t["--muted"], t["--bg"]),
        (t["--muted"], t["--sidebar"]),
        (t["--muted"], t["--surface"]),
        ("#ffffff", t["--accent"]),
        ("#ffffff", t["--accent-hover"]),
    ]
    for fg, bg in pairs:
        assert _contrast(fg, bg) >= 4.5, (fg, bg)


@pytest.mark.skipif(shutil.which("node") is None, reason="node no disponible")
@pytest.mark.parametrize("script", JS_TESTS, ids=lambda p: p.name)
def test_pure_js_modules_in_node(script):
    r = subprocess.run(
        ["node", str(script)], capture_output=True, text=True, timeout=60, check=False
    )
    assert r.returncode == 0, r.stdout + r.stderr


def test_js_test_scripts_are_discovered():
    assert {p.name for p in JS_TESTS} >= {"md.test.js", "util.test.js"}


# --- Streaming a través del stack completo de middlewares (ASGI) ---
async def _asgi_post(app, path, body, headers, on_message):
    """Llama a la app como un servidor ASGI y entrega cada mensaje de `send` al instante."""
    sent = False
    disconnect = asyncio.Event()

    async def receive():
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        await disconnect.wait()
        return {"type": "http.disconnect"}

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": "",
        "client": ("127.0.0.1", 5000),
        "server": ("testserver", 80),
        "headers": [
            (b"host", b"testserver"),
            (b"content-length", str(len(body)).encode()),
            *[(k.encode(), v.encode()) for k, v in headers.items()],
        ],
    }
    await app(scope, receive, on_message)
    disconnect.set()


def test_sse_body_chunks_arrive_incrementally_through_full_stack(app_factory):
    """Un middleware que bufferice el cuerpo (p. ej. BaseHTTPMiddleware) hace fallar este test."""
    client, _ = app_factory([FakeTurn(text=" ".join(f"palabra{i}" for i in range(120)))])
    messages = []

    async def run():
        async def on_message(m):
            messages.append(m)

        await _asgi_post(
            client.app,
            "/v1/responses",
            json.dumps({"input": "hola", "stream": True}).encode(),
            {"content-type": "application/json", "authorization": f"Bearer {TEST_API_KEY}"},
            on_message,
        )

    asyncio.run(run())
    start = messages[0]
    assert start["type"] == "http.response.start" and start["status"] == 200
    hdrs = dict(start["headers"])
    assert hdrs[b"content-security-policy"] == EXPECTED_CSP.encode()
    assert hdrs[b"cache-control"] == b"no-cache"
    bodies = [m for m in messages if m["type"] == "http.response.body"]
    assert len(bodies) > 3, "el SSE debe llegar en varios mensajes, no en uno solo"
    assert all(m.get("more_body") for m in bodies[:-1])
    deltas = [m for m in bodies if b"response.output_text.delta" in m["body"]]
    assert len(deltas) >= 3  # el redactor retiene 64 caracteres y va soltando el resto


def test_streaming_is_not_buffered_by_the_middleware_stack(app_factory):
    """El segundo trozo de la ruta solo se produce después de que el cliente recibió el primero."""
    client, _ = app_factory()
    holder: dict[str, asyncio.Event] = {}

    @client.app.post("/_gated")
    async def gated():
        async def gen():
            yield b"primero\n"
            await asyncio.wait_for(holder["gate"].wait(), timeout=3)  # bloquea si se bufferiza
            yield b"segundo\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    order: list[str] = []

    async def run():
        holder["gate"] = asyncio.Event()

        async def on_message(m):
            if m["type"] == "http.response.body" and m.get("body"):
                order.append(m["body"].decode().strip())
                holder["gate"].set()  # el cliente ya recibió el primer trozo

        await _asgi_post(client.app, "/_gated", b"", {}, on_message)

    asyncio.run(run())
    assert order == ["primero", "segundo"]
