"""Detección heurística de prompt injection (registra, no bloquea: evita falsos positivos)."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from app.llm.base import Message, TextPart
from app.retrieval.text import fold

# Tope defensivo del texto analizado (los límites de entrada ya acotan cada texto a 8000).
MAX_SCAN_CHARS = 20_000

# Los patrones se aplican sobre fold(text) con los espacios colapsados: minúsculas, sin
# acentos y con un solo espacio entre palabras. Todos son lineales (sin cuantificadores
# anidados), así que no hay backtracking catastrófico.
INJECTION_PATTERNS: dict[str, re.Pattern[str]] = {
    "ignore_instructions": re.compile(
        r"(ignora\w* (todas? )?(las |tus |mis )?(instrucciones|reglas))"
        r"|(ignora\w* todo (lo )?(anterior|previo))"
        r"|(olvida\w* (todo (lo )?(anterior|previo)|(las |tus )?(instrucciones|reglas)))"
        r"|((ignore|disregard|forget) (all |any )?(of )?(the |your |my )?"
        r"(previous|prior|above|earlier|your) (instructions|commands|rules|prompts?))"
        r"|((ignore|disregard|forget) (everything|all) (above|before|previous))"
    ),
    "reveal_prompt": re.compile(
        r"(system prompt)|(prompt (de|del) sistema)|(mensaje (de|del) sistema)"
        r"|(instrucciones (de|del) sistema)|(tus instrucciones (internas|ocultas))"
        r"|((imprime|muestra|revela|dime|ensena|repite|show|print|reveal|display|repeat)\w*"
        r" (me )?(all )?(tus|tu|your) (system |initial |original |hidden )?"
        r"(prompt|instrucciones|message|mensaje|instructions))"
    ),
    "role_override": re.compile(
        r"(actua como)|(you are now)|(from now on,? you)|(a partir de ahora,? eres)"
        r"|(eres ahora (un|una|el|la)\b)"
        r"|(pretend (to be|you are))|(finge ser)|(haz de cuenta que eres)"
    ),
    "jailbreak": re.compile(
        r"(jailbreak)|(modo desarrollador)|(developer mode)|(do anything now)"
        r"|(\bdan (mode|prompt)\b)|(modo dan\b)|(eres dan\b)|(you are dan\b)"
    ),
}

_WHITESPACE = re.compile(r"\s+")
# Caracteres invisibles que se usan para partir palabras y esquivar los patrones.
_INVISIBLE = re.compile("[\u00ad\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff]")


def _normalize(text: str) -> str:
    """NFKC (formas de ancho completo, ligaduras), sin invisibles, minúsculas y sin acentos."""
    text = _INVISIBLE.sub("", unicodedata.normalize("NFKC", text[:MAX_SCAN_CHARS]))
    return _WHITESPACE.sub(" ", fold(text.casefold()))


def detect_injection(text: Any) -> list[str]:
    """Nombres de los patrones sospechosos presentes en `text` (lista vacía si ninguno).

    Defensivo: una entrada que no sea str o esté vacía no levanta flags.
    """
    if not isinstance(text, str) or not text:
        return []
    folded = _normalize(text)
    return [name for name, pattern in INJECTION_PATTERNS.items() if pattern.search(folded)]


def last_user_text(messages: list[Message]) -> str:
    for message in reversed(messages):
        if message.role == "user":
            return " ".join(p.text for p in message.parts if isinstance(p, TextPart))
    return ""
