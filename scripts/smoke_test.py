"""Smoke test contra una URL desplegada.

Uso: SMOKE_API_KEY=... uv run python scripts/smoke_test.py --url https://...
Códigos de salida: 0 = todo correcto, 1 = algún chequeo falló, 2 = uso incorrecto (sin URL válida
o sin SMOKE_API_KEY). La key solo se lee del entorno y nunca se imprime.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path
from typing import Any

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evals.client import ask, check_sse_contract  # noqa: E402

PROMPT = "En una frase: ¿cuál es tu perfil profesional?"


def _json_text(body: dict[str, Any]) -> str:
    parts = [
        c.get("text", "")
        for item in body.get("output", [])
        if item.get("type") == "message"
        for c in item.get("content", [])
    ]
    return "".join(parts)


async def run_smoke(
    url: str, key: str, *, transport: httpx.AsyncBaseTransport | None = None
) -> list[str]:
    """Ejecuta los chequeos y devuelve la lista de fallos (vacía = OK)."""
    url = url.rstrip("/")
    failures: list[str] = []
    async with httpx.AsyncClient(timeout=60, transport=transport) as client:
        try:
            health = await client.get(f"{url}/health")
            if health.status_code == 403:
                failures.append(
                    "health devolvió 403: el servicio no admite invocaciones públicas "
                    "(falta roles/run.invoker para allUsers; ver docs de T22)"
                )
            elif health.status_code != 200:
                failures.append(f"health devolvió {health.status_code}")
            unauth = await client.post(f"{url}/v1/responses", json={"input": "hola"})
            if unauth.status_code != 401:
                failures.append(f"sin API key se esperaba 401 y devolvió {unauth.status_code}")
            resp = await client.post(
                f"{url}/v1/responses",
                headers={"Authorization": f"Bearer {key}"},
                json={"model": "cv-agent", "input": PROMPT, "stream": False},
                timeout=120,
            )
            if resp.status_code != 200:
                failures.append(f"JSON: HTTP {resp.status_code}")
            else:
                try:
                    body = resp.json()
                except ValueError:
                    body = None
                if not isinstance(body, dict):
                    failures.append("JSON: el cuerpo no es un objeto JSON válido (¿truncado?)")
                elif body.get("object") != "response" or body.get("status") != "completed":
                    failures.append(f"JSON: object/status inválidos ({body.get('status')})")
                elif not _json_text(body).strip():
                    failures.append("JSON: respuesta sin texto")
        except (httpx.HTTPError, ValueError, TypeError, AttributeError) as exc:
            failures.append(f"error de red o respuesta inesperada: {type(exc).__name__}")
    try:
        result = await ask(url, key, PROMPT, transport=transport)
        problems = check_sse_contract(result.events, result.event_names)
        if result.status != "completed" or not result.text.strip():
            failures.append(f"SSE: respuesta inválida (status={result.status})")
        failures.extend(f"SSE: {p}" for p in problems)
        if result.status == "completed" and not problems:
            print(f"OK ({result.latency_ms} ms, tools={result.tools_called}): {result.text[:160]}")
    except (RuntimeError, httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        failures.append(f"SSE: {type(exc).__name__}: {exc}")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    args = parser.parse_args()
    key = os.environ.get("SMOKE_API_KEY", "")
    if not args.url.startswith(("http://", "https://")) or not key:
        print("ERROR: --url http(s)://... y SMOKE_API_KEY son obligatorios", file=sys.stderr)
        return 2
    failures = asyncio.run(run_smoke(args.url, key))
    for failure in failures:
        print(f"FALLO: {failure}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
