"""Genera una API key del agente. Uso: uv run python scripts/new_api_key.py --label plataforma

Imprime la key UNA sola vez en la terminal (no escribe archivos ni la registra en ningún lado).
Guarda solo el hash en el secreto agent-api-keys / AGENT_API_KEY_HASHES.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.security.auth import generate_api_key, hash_key  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Genera una API key del agente")
    parser.add_argument("--label", default="sin-etiqueta")
    label = parser.parse_args(argv).label
    key = generate_api_key()
    print(f"Etiqueta: {label}")
    print(f"API key (entrégala una sola vez; no se guarda en ningún lado): {key}")
    print(
        f"Hash SHA-256 (agrégalo al secreto agent-api-keys / AGENT_API_KEY_HASHES): {hash_key(key)}"
    )


if __name__ == "__main__":
    main()
