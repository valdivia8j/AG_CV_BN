"""Normalización de texto para BM25, slugs e ids (ES/EN)."""

from __future__ import annotations

import re
import unicodedata

TOKEN_RE = re.compile(r"[a-z0-9]+(?:\+\+|#)?")
STOPWORDS = {
    # español
    "de", "la", "el", "en", "y", "a", "los", "las", "del", "se", "por", "un", "una", "con", "para",
    "que", "es", "al", "lo", "como", "o", "su", "sus", "tu", "tus", "mi", "mis", "me", "te",
    "sobre", "cual", "cuales", "has", "le", "les", "ese", "esa", "este", "esta", "eso", "esto",
    "fue", "son",
    # inglés
    "the", "an", "of", "in", "on", "and", "or", "to", "for", "with", "is", "are", "was", "what",
    "your", "you", "my", "about", "tell", "do", "did", "how",
}  # fmt: skip


def fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def tokenize(text: str) -> list[str]:
    return [
        t
        for t in TOKEN_RE.findall(fold(text))
        if t not in STOPWORDS and (len(t) > 1 or t.isdigit())
    ]


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", fold(text)).strip("-")
