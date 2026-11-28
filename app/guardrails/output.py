"""Redactor de salida en streaming: retiene una cola para detectar patrones partidos entre deltas.

Defensa en profundidad: lo privado ya no está en el índice; esto atrapa fugas residuales
(teléfonos, correos ajenos, salario, domicilio, claves y términos privados).

Diseño (lo que hace correcto el streaming):
- El buffer guarda el texto CRUDO y nunca se reescribe: en cada `feed` se vuelve a buscar sobre
  todo el buffer. Una coincidencia a medio llegar (p. ej. el correo permitido que aún no
  terminó) no se decide hasta tener texto suficiente, así que no se redacta de más.
- Solo se emite el prefijo que queda al menos `holdback` caracteres antes del final y cuyo corte
  cae en un espacio en blanco fuera de cualquier coincidencia. Ningún patrón es más largo que la
  retención, así que una coincidencia nunca queda partida entre lo emitido y lo retenido.
- El texto emitido es siempre `redact(prefijo)`: concatenar todos los deltas más `flush()` da
  exactamente la redacción del texto completo, sin importar cómo se partió el stream.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterable, Iterator
from typing import Any, Protocol

from app.guardrails.phone import PHONE_FINDER, is_phone_hit
from app.retrieval.text import fold

logger = logging.getLogger("cv-agent")

REDACTED = "[dato omitido]"

# Retención mínima de la spec (§5.8). La efectiva es mayor si un patrón puede ser más largo.
DEFAULT_HOLDBACK = 64
# Longitud máxima de una coincidencia de los patrones integrados (verificada en los tests).
_BUILTIN_SPAN = 96
# Sin espacios en blanco no hay dónde cortar; pasado este tamaño se corta igual (fuera de
# coincidencias) para no retener indefinidamente un texto sin espacios.
_MAX_BUFFER = 1024
# Tamaño mínimo de un secreto literal (de Settings) para redactarlo: evita borrar texto común.
_MIN_SECRET_LEN = 8
# Los términos privados más cortos se ignoran: redactarían fragmentos de palabras comunes.
_MIN_TERM_LEN = 4

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,253}\.[A-Za-z]{2,24}")
KEY_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:cvk_live_[A-Za-z0-9_-]{8,}|sk-ant-[A-Za-z0-9_-]{8,}"
    r"|cvs_[A-Za-z0-9_.-]{8,})"
)

_SALARY_KW = (
    r"(?:salarios?|sueldos?|salary|salaries|salarial(?:es)?|compensaci[oó]n|compensation"
    r"|remuneraci[oó]n|ingresos?|pretensi[oó]n(?:es)?|expectativas?\s+(?:econ[oó]micas?|salariales?)"
    r"|gan(?:a|as|o|ó|é|aba|abas|aban|ar[ií]a|ar[eé])|earn(?:s|ed|ing)?|i\s+make|i'm\s+making"
    r"|cobro|cobraba)"
)
# La moneda suelta tras el monto ("30 mil pesos", "$45,000 MXN") forma parte de la coincidencia.
_CURRENCY_WORD = r"(?:\s?(?:pesos|mxn|usd|eur|d[oó]lares|dollars|euros)\b)?"
_AMOUNT = (
    r"(?:(?:[$€£]\s?\d(?:[\d,.]{0,10}\d)?(?:\s?(?:k|mil|m|mxn|usd|eur)\b)?"
    r"|\d(?:[\d,.]{0,10}\d)?\s?(?:k|mil|mxn|usd|eur|pesos|d[oó]lares|dollars|euros)\b"
    rf"|\d{{1,3}}(?:,\d{{3}})+|\d{{5,9}}){_CURRENCY_WORD})"
)
_GAP = r"[^.\n!?;]{0,24}?"
# Lookahead con grupo: así se obtienen coincidencias que se traslapan ("monto ... salario ...
# monto"); con finditer normal la primera consumiría la palabra clave de la segunda.
SALARY_RE = re.compile(
    rf"(?=(\b{_SALARY_KW}\b{_GAP}(?<![\w$]){_AMOUNT}|(?<![\w$]){_AMOUNT}{_GAP}\b{_SALARY_KW}\b))",
    re.IGNORECASE,
)

_CAP_NAME = r"[A-ZÁÉÍÓÚÑ][A-Za-zÁÉÍÓÚÑÜáéíóúñü.]{0,13}"
_STREET_KW = r"(?:calle|avenida|av\.|blvd\.?|boulevard|calzada|colonia|col\.|privada|cerrada|paseo)"
ADDRESS_RE = re.compile(
    # Calle/Av./Colonia + nombre capitalizado (hasta 3 palabras) + número de domicilio.
    rf"(?<![A-Za-z])(?i:{_STREET_KW})\s{{1,2}}{_CAP_NAME}"
    rf"(?:\s(?:(?i:de|del|la|los|las|y)\s)?{_CAP_NAME}){{0,2}}"
    r"[,\s]{1,2}(?:(?i:#|no\.?|n[úu]m\.?)\s?)?\d{1,5}\b"
    # 221 Baker Street
    r"|\b\d{1,5}\s(?:[A-Z][a-z]{1,14}\s){1,3}"
    r"(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Drive)\b\.?"
    # Código postal
    r"|(?<![A-Za-z])(?i:c\.?\s?p\.?|c[oó]digo\s+postal|zip(?:\s+code)?)(?:\s{0,2}(?:es|is|de|:))?\s{0,2}\d{5}\b"
)

_Filter = Callable[[Any], bool]
_Span = tuple[int, int, str]


class _Finder(Protocol):
    """Lo que usa StreamRedactor de un patrón: re.Pattern o un detector propio (teléfonos)."""

    @property
    def groups(self) -> int: ...

    def finditer(self, text: str) -> Iterator[Any]: ...


def _letter_variants() -> dict[str, str]:
    """Letra base -> variantes latinas con acento que se pliegan a ella (á, Á, ñ, ü...)."""
    variants: dict[str, str] = {}
    for code in range(0xC0, 0x250):
        char = chr(code)
        base = fold(char)
        if len(base) == 1 and base != char.lower() and base.isalpha():
            variants[base] = variants.get(base, "") + char
    return variants


_VARIANTS = _letter_variants()


def _term_regex(term: str) -> tuple[str, int] | None:
    """Regex tolerante (mayúsculas, acentos y espacios) de un término privado y su largo máximo."""
    words = fold(term).split()
    if not words or len("".join(words)) < _MIN_TERM_LEN:
        return None
    parts: list[str] = []
    for word in words:
        chars = []
        for ch in word:
            extra = _VARIANTS.get(ch)
            chars.append(f"[{ch}{re.escape(extra)}]" if extra else re.escape(ch))
        parts.append("".join(chars))
    span = sum(len(w) for w in words) + 4 * (len(words) - 1)
    return r"\s{1,4}".join(parts), span


class StreamRedactor:
    """Una instancia por turno: tiene estado (buffer y conteo) y no es segura entre peticiones."""

    def __init__(
        self,
        *,
        allowed_emails: Iterable[str],
        private_terms: Iterable[str],
        holdback: int = DEFAULT_HOLDBACK,
        secrets: Iterable[str] = (),
    ) -> None:
        self._allowed = {e.strip().lower() for e in allowed_emails}
        longest = _BUILTIN_SPAN
        self._patterns: list[tuple[str, _Finder, _Filter | None]] = []

        literals = sorted(
            {s for s in secrets if len(s) >= _MIN_SECRET_LEN}, key=lambda s: (-len(s), s)
        )
        if literals:
            self._patterns.append(
                ("secret", re.compile("|".join(re.escape(s) for s in literals)), None)
            )
            longest = max(longest, len(literals[0]))
        self._patterns.append(("secret", KEY_RE, None))

        compiled = [r for t in private_terms if t.strip() and (r := _term_regex(t)) is not None]
        if compiled:
            alternatives = "|".join(src for src, _ in sorted(compiled, key=lambda c: -c[1]))
            # Límites de palabra: un término corto no debe mutilar palabras ("Val" en "Ejemplo").
            self._patterns.append(
                (
                    "private_term",
                    re.compile(rf"(?<!\w)(?:{alternatives})(?!\w)", re.IGNORECASE),
                    None,
                )
            )
            longest = max(longest, max(span for _, span in compiled) + 8)

        self._patterns += [
            ("email", EMAIL_RE, self._email_is_disallowed),
            ("phone", PHONE_FINDER, is_phone_hit),
            ("salary", SALARY_RE, None),
            ("address", ADDRESS_RE, None),
        ]
        self._holdback = max(holdback, longest)
        self._buf = ""
        self.redactions: list[str] = []

    def _email_is_disallowed(self, match: re.Match[str]) -> bool:
        # lstrip: el guion bajo de cursiva en Markdown ("_correo@x.com_") pega al local-part.
        return match.group(0).lstrip("._%+-").lower() not in self._allowed

    def _spans(self, text: str) -> list[_Span]:
        """Coincidencias de todos los patrones, fusionadas donde se traslapan, ordenadas."""
        found: list[tuple[int, int, int, str]] = []
        for priority, (kind, pattern, keep) in enumerate(self._patterns):
            for match in pattern.finditer(text):
                if keep is None or keep(match):
                    start, end = match.span(1) if pattern.groups else match.span()
                    found.append((start, end, priority, kind))
        found.sort(key=lambda f: (f[0], -f[1], f[2]))
        merged: list[_Span] = []
        for start, end, _, kind in found:
            if merged and start < merged[-1][1]:
                prev_start, prev_end, prev_kind = merged[-1]
                merged[-1] = (prev_start, max(prev_end, end), prev_kind)
            else:
                merged.append((start, end, kind))
        return merged

    def _cut_point(self, buf: str, spans: list[_Span]) -> int:
        """Dónde partir: espacio en blanco, a ≥ holdback del final y fuera de toda coincidencia."""
        limit = len(buf) - self._holdback
        # Tampoco dentro de una corrida de cifras: el detector de teléfonos interpreta cada token
        # según su posición en la corrida, y partirla cambiaría esa lectura entre chunks.
        protected = [*spans, *((s, e, "") for s, e in PHONE_FINDER.runs(buf))]
        for pos in range(limit, 0, -1):
            if buf[pos].isspace() and not any(s < pos < e for s, e, _ in protected):
                return pos
        # Sin dónde cortar (texto sin espacios o una cadena interminable de dígitos): se corta en
        # el límite aunque caiga dentro de una coincidencia; _drain redacta la parte emitida.
        return max(limit, 0) if len(buf) > _MAX_BUFFER else 0

    def _drain(self, *, final: bool) -> str:
        buf = self._buf
        spans = self._spans(buf)
        cut = len(buf) if final else self._cut_point(buf, spans)
        if cut <= 0:
            return ""
        out: list[str] = []
        pos = 0
        for start, end, kind in spans:
            if start >= cut:
                break  # se queda en el buffer hasta tener más texto
            out.append(buf[pos:start])
            out.append(REDACTED)
            pos = min(end, cut)  # end > cut solo en el corte forzado por _MAX_BUFFER
            self.redactions.append(kind)
            logger.warning(
                "guardrail.output_redacted",
                extra={"event": "guardrail.output_redacted", "kind": kind},
            )
        out.append(buf[pos:cut])
        self._buf = buf[cut:]
        return "".join(out)

    def feed(self, text: str) -> str:
        self._buf += text
        if len(self._buf) <= self._holdback:
            return ""
        return self._drain(final=False)

    def flush(self) -> str:
        return self._drain(final=True)
