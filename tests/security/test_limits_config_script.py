import asyncio
import os
import subprocess
import sys
from pathlib import Path

import pytest

from app.config import Settings
from app.security.auth import API_KEY_PREFIX, hash_key
from app.security.limits import BodySizeLimitMiddleware

REPO = Path(__file__).resolve().parents[2]


def _run_asgi(max_bytes, headers, messages):
    """Corre el middleware con una app ASGI mínima: (enviado, leído, mensajes sin leer)."""
    sent: list[dict] = []
    reads: list[bytes] = []
    pending = list(messages)

    async def inner(scope, receive, send):
        while True:
            m = await receive()
            reads.append(m.get("body", b""))
            if m["type"] != "http.request" or not m.get("more_body"):
                break
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    async def receive():
        return pending.pop(0) if pending else {"type": "http.disconnect"}

    async def send(m):
        sent.append(m)

    scope = {"type": "http", "headers": headers}
    asyncio.run(BodySizeLimitMiddleware(inner, max_bytes)(scope, receive, send))
    return sent, reads, pending


def test_content_length_over_limit_rejects_without_reading_body():
    chunk = {"type": "http.request", "body": b"x" * 10, "more_body": False}
    sent, reads, pending = _run_asgi(5, [(b"content-length", b"10")], [chunk])
    assert sent[0]["status"] == 400
    assert reads == [] and pending == [chunk]  # nada se leyó


def test_streaming_cap_stops_reading_at_first_excess_chunk():
    msgs = [{"type": "http.request", "body": b"x" * 4, "more_body": True} for _ in range(100)]
    sent, reads, pending = _run_asgi(10, [], msgs)
    assert sent[0]["status"] == 400
    assert len(pending) == 100 - 3  # dejó de leer en el 3.er chunk (12 > 10 bytes)


def test_small_body_is_replayed_intact_to_the_app():
    msgs = [
        {"type": "http.request", "body": b"ab", "more_body": True},
        {"type": "http.request", "body": b"cd", "more_body": False},
    ]
    sent, reads, _ = _run_asgi(10, [], msgs)
    assert sent[0]["status"] == 200 and reads == [b"ab", b"cd"]


def test_cors_origins_parse_from_csv_and_wildcard_is_rejected():
    s = Settings(_env_file=None, cors_allow_origins="https://a.example, https://b.example")
    assert s.cors_allow_origins == ["https://a.example", "https://b.example"]
    assert Settings(_env_file=None).cors_allow_origins == [
        "https://openresponses.org",
        "https://www.openresponses.org",
    ]
    with pytest.raises(ValueError):
        Settings(_env_file=None, cors_allow_origins="*")


def test_new_api_key_script_prints_key_once_and_matching_hash(tmp_path):
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    before = set(REPO.iterdir())
    out = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-I",
            "-X",
            "utf8",
            str(REPO / "scripts" / "new_api_key.py"),
            "--label",
            "t",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        cwd=tmp_path,
        check=True,
    ).stdout
    assert set(REPO.iterdir()) == before and not list(tmp_path.iterdir())  # no escribe archivos
    key = next(w for w in out.split() if w.startswith(API_KEY_PREFIX))
    assert out.count(key) == 1
    assert hash_key(key) in out


def test_session_signing_key_minimum_length():
    from pydantic import SecretStr

    assert Settings(_env_file=None).session_signing_key is None  # None = chat web sin sesiones
    for short in ("Q", "Z" * 31):
        with pytest.raises(ValueError) as e:
            Settings(_env_file=None, session_signing_key=SecretStr(short))
        assert "SESSION_SIGNING_KEY" in str(e.value) and short not in str(e.value)
    ok = Settings(_env_file=None, session_signing_key=SecretStr("Z" * 32))
    assert ok.session_signing_key is not None


def test_short_signing_key_from_env_is_rejected(monkeypatch):
    monkeypatch.setenv("SESSION_SIGNING_KEY", "corta-pero-secreta")
    with pytest.raises(ValueError) as e:
        Settings(_env_file=None)
    assert "corta-pero-secreta" not in str(e.value)
