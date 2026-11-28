"""Serializador SSE: 'event:' == type, sequence_number monotónico desde 0, sin campo id."""

from __future__ import annotations

import json
from typing import Any

# U+0085, U+2028 y U+2029 son saltos de línea para str.splitlines (p. ej. httpx.iter_lines) y
# partirían el JSON. json.dumps solo los deja dentro de strings, donde \uXXXX es equivalente.
_LINE_SEPARATORS = str.maketrans({"\u0085": "\\u0085", " ": "\\u2028", " ": "\\u2029"})


class SSEWriter:
    def __init__(self) -> None:
        self._seq = 0

    def event(self, type_: str, **payload: Any) -> str:
        body = {"type": type_, "sequence_number": self._seq, **payload}
        self._seq += 1
        data = json.dumps(body, ensure_ascii=False, separators=(",", ":"))
        data = data.translate(_LINE_SEPARATORS)
        return f"event: {type_}\ndata: {data}\n\n"

    @staticmethod
    def done() -> str:
        return "data: [DONE]\n\n"
