"""Detector de teléfonos por FORMAS (lista de agrupaciones plausibles), no por "10+ dígitos".

Una corrida de dígitos con separadores sueltos se parte en tokens (grupos de dígitos) y se
acepta solo si sus longitudes calzan con una forma de teléfono. Así "55 1234 5678" o
"555 123 45 67" se redactan, pero listas de métricas, versiones, IPs, fechas o tamaños
("0.92 0.88 0.90 0.91", "10 20 30 40 50", "192.168.0.10", "512 768 1024") no.

Reglas:
- Formas nacionales de 10 dígitos (ver _NATIONAL). La forma 2-2-2-2-2 exige lada 55/33/81.
- Prefijo de país: "+" al inicio (cualquier país, con respaldo 10-15 dígitos) o 52/521/1 sueltos.
- Una forma "débil" (sin lada conocida ni 10 dígitos contiguos) solo cuenta al inicio de la
  corrida o justo tras otro teléfono, y no si deja 2+ números sueltos detrás (lista de cifras).
- Una forma "fuerte" (10 dígitos contiguos, o 2-4-4 / 2-2-2-2-2 con lada 55/33/81) se acepta
  en cualquier punto de la corrida, para no perder un teléfono pegado a otra cifra.
- Se saltan años (19xx/20xx) al inicio de la corrida ("2024 55 1234 5678").

Residuales conocidos (se prefiere privacidad solo en las formas de la lista):
- Un teléfono débil precedido por una cifra que no sea año ("Sur 1234 555 123 4567").
- Una lista real de 5 pares que empiece en 55, 33 u 81 ("55 12 34 56 78" como cifras sueltas).
- Una forma 3-3-4 aislada con cifras de lista ("512 768 1024"), salvo potencias de dos.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass

_SEP = r"[ \t .\-·()]{1,3}"
_RUN_RE = re.compile(rf"(?<![\w-])(?:\+\s?)?\(?\d+(?:{_SEP}\d+)*")
_DIGITS_RE = re.compile(r"\d+")

# Formas de 10 dígitos nacionales (longitudes de cada grupo).
_NATIONAL: tuple[tuple[int, ...], ...] = (
    (10,),
    (2, 8),
    (3, 7),
    (2, 4, 4),
    (3, 3, 4),
    (4, 3, 3),
    (4, 4, 2),
    (2, 4, 2, 2),
    (3, 3, 2, 2),
    (2, 2, 2, 2, 2),
)
_AREA2 = frozenset({"55", "33", "81"})  # CDMX, Guadalajara, Monterrey
_COUNTRY = frozenset({"52", "521", "1"})
_MAX_E164 = 15
_MIN_DIGITS = 10


@dataclass(frozen=True)
class PhoneHit:
    """Duck-type mínimo de re.Match para StreamRedactor (span y group)."""

    start: int
    end: int
    text: str

    def span(self) -> tuple[int, int]:
        return self.start, self.end

    def group(self, _: int = 0) -> str:
        return self.text[self.start : self.end]


def _is_year(token: str) -> bool:
    return len(token) == 4 and token[:2] in ("19", "20")


def _is_strong(shape: tuple[int, ...], first: str) -> bool:
    return shape == (10,) or (shape in ((2, 4, 4), (2, 2, 2, 2, 2)) and first in _AREA2)


def _national_end(toks: list[str], i: int, *, strong_only: bool) -> int:
    """Índice final (exclusivo) de una forma nacional que empieza en el token i, o 0."""
    for shape in _NATIONAL:
        j = i + len(shape)
        if j > len(toks) or any(len(toks[i + k]) != size for k, size in enumerate(shape)):
            continue
        first = toks[i]
        if shape == (2, 2, 2, 2, 2) and first not in _AREA2:
            continue
        if strong_only and not _is_strong(shape, first):
            continue
        return j
    return 0


def _long_token(token: str) -> bool:
    """Número nacional con país pegado y sin separadores (525512345678, 5215512345678)."""
    return (len(token) == 12 and token.startswith("52")) or (
        len(token) == 13 and token.startswith("521")
    )


def _phone_end(toks: list[str], i: int, *, anchored: bool) -> int:
    j = _national_end(toks, i, strong_only=not anchored)
    if j:
        # Una forma débil seguida de 2+ cifras sueltas parece una lista de números.
        weak = not _is_strong(tuple(len(t) for t in toks[i:j]), toks[i])
        if weak and len(toks) - j >= 2 and not _phone_end(toks, j, anchored=True):
            return 0
        return j
    if _long_token(toks[i]):
        return i + 1
    if anchored and toks[i] in _COUNTRY:
        j = _national_end(toks, i + 1, strong_only=False)
        if not j and toks[i] == "52" and i + 1 < len(toks) and toks[i + 1] == "1":
            j = _national_end(toks, i + 2, strong_only=False)
        return j
    return 0


def _plus_end(toks: list[str]) -> int:
    """Teléfono internacional ("+" al inicio): país + forma nacional, o 10-15 dígitos."""
    if _MIN_DIGITS + 1 <= len(toks[0]) <= _MAX_E164:
        return 1
    j = _national_end(toks, 1, strong_only=False)
    if not j and len(toks) > 1 and toks[1] == "1":
        j = _national_end(toks, 2, strong_only=False)
    if j:
        return j
    best, total = 0, 0
    for k, token in enumerate(toks, start=1):
        total += len(token)
        if total > _MAX_E164:
            break
        if total >= _MIN_DIGITS:
            best = k
    return best


class PhoneFinder:
    """Interfaz tipo re.Pattern (finditer, groups) para StreamRedactor."""

    groups = 0

    @staticmethod
    def runs(text: str) -> Iterator[tuple[int, int]]:
        """Corridas de cifras con separadores (zonas donde StreamRedactor no debe cortar)."""
        for run in _RUN_RE.finditer(text):
            yield run.span()

    def finditer(self, text: str) -> Iterator[PhoneHit]:
        for run in _RUN_RE.finditer(text):
            yield from self._run_hits(text, run)

    @staticmethod
    def _run_hits(text: str, run: re.Match[str]) -> Iterator[PhoneHit]:
        found = list(_DIGITS_RE.finditer(run.group(0)))
        base = run.start()
        toks = [m.group(0) for m in found]
        starts = [base + m.start() for m in found]
        ends = [base + m.end() for m in found]
        plus = run.group(0).startswith("+")
        i, anchored = 0, True
        while i < len(toks):
            j = 0
            if i == 0 and plus:
                j = _plus_end(toks)
            if not j:
                j = _phone_end(toks, i, anchored=anchored)
            if j:
                if i == 0:
                    start = base
                else:
                    start = starts[i] - 1 if text[starts[i] - 1] == "(" else starts[i]
                yield PhoneHit(start, ends[j - 1], text)
                i, anchored = j, True
            else:
                if not (anchored and _is_year(toks[i])):
                    anchored = False
                i += 1


PHONE_FINDER = PhoneFinder()


def is_phone_hit(hit: PhoneHit) -> bool:
    """Descarta años/fechas seguidos y listas de potencias de dos con forma de teléfono."""
    groups = _DIGITS_RE.findall(hit.group())
    years = [g for g in groups if _is_year(g)]
    if len(years) >= 2 and all(g in years or (len(g) <= 2 and int(g) <= 31) for g in groups):
        return False
    numbers = [int(g) for g in groups]
    return not (len(numbers) >= 3 and all(n >= 8 and n & (n - 1) == 0 for n in numbers))
