"""Smoke real contra Anthropic (cuesta centavos). Uso: uv run python scripts/smoke_anthropic.py"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings  # noqa: E402
from app.llm.anthropic_provider import AnthropicProvider  # noqa: E402
from app.llm.base import (  # noqa: E402
    LLMRequest,
    Message,
    SystemBlock,
    TextDelta,
    TextPart,
    TurnEnd,
)


async def main() -> int:
    settings = get_settings()
    if settings.anthropic_api_key is None:
        print("Falta ANTHROPIC_API_KEY en .env", file=sys.stderr)
        return 2
    provider = AnthropicProvider(settings.anthropic_api_key.get_secret_value())
    req = LLMRequest(
        model=settings.llm_model,
        system=[SystemBlock("Responde en una sola frase en español.", cacheable=True)],
        messages=[Message("user", [TextPart("Di hola y menciona qué modelo eres.")])],
        tools=[],
        max_output_tokens=200,
        effort=settings.llm_effort,
    )
    async for event in provider.stream(req):
        if isinstance(event, TextDelta):
            print(event.text, end="", flush=True)
        elif isinstance(event, TurnEnd):
            print(f"\n\nstop={event.stop_reason} usage={event.usage}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
