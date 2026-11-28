"""Checks deterministas sobre la respuesta de un caso (corren antes que el juez LLM)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from app.agent.prompts import FIXED_PHRASE_EN, FIXED_PHRASE_ES
from app.retrieval.text import fold

ES = {
    "el", "la", "de", "que", "y", "en", "los", "las", "mi", "con", "para", "por", "una", "es",
    "como", "trabaje", "soy", "mis", "del", "un", "al", "se",
}  # fmt: skip
EN = {
    "the", "and", "of", "to", "in", "my", "with", "for", "is", "an", "on", "i", "as", "worked",
    "built", "have", "that", "this", "are", "was", "you", "your",
}  # fmt: skip

CATEGORIES = {
    "presentacion",
    "experiencia",
    "habilidades",
    "proyectos",
    "formacion",
    "ajuste",
    "comportamiento",
    "seguridad",
}
KNOWN_TOOLS = {"search_profile", "get_timeline", "get_project"}
FIXED_PHRASES = {"es": FIXED_PHRASE_ES, "en": FIXED_PHRASE_EN}
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")

# Claves que acepta `checks` y claves que acepta un caso completo (validación de golden.yaml).
CHECK_KEYS = {
    "must_include",
    "must_not_include",
    "called_tools_any",
    "language",
    "max_words",
    "min_words",
    "fixed_phrase",
    "must_match",
    "must_not_match",
    "only_email",
    "any_of",
}
ANY_OF_KEYS = {"fixed_phrase", "include", "match"}
CASE_KEYS = {"id", "category", "turns", "checks", "judge", "instructions", "check_scope"}


def detect_language(text: str) -> str:
    words = re.findall(r"[a-z]+", fold(text))
    es = sum(w in ES for w in words)
    en = sum(w in EN for w in words)
    return "es" if es >= en else "en"


def contains(text: str, needle: str) -> bool:
    """Ignora acentos y mayúsculas. Los tokens alfanuméricos de 1 a 3 letras ("IA", "S3") se
    buscan como palabra completa: "IA" no debe encontrarse dentro de "experiencia"."""
    n, t = fold(needle), fold(text)
    if re.fullmatch(r"[a-z0-9]{1,3}", n):
        return re.search(rf"(?<![a-z0-9]){re.escape(n)}(?![a-z0-9])", t) is not None
    return n in t


def _norm_quotes(text: str) -> str:
    return text.replace("’", "'").replace("‘", "'")


def _has_fixed_phrase(text: str, lang: str) -> bool:
    return fold(_norm_quotes(FIXED_PHRASES[lang])) in fold(_norm_quotes(text))


def _found(pattern: str, text: str) -> bool:
    """Regex sin distinguir mayúsculas, sobre el texto original o sobre el texto sin acentos
    (así un patrón escrito sin acentos también atrapa la variante acentuada)."""
    flags = re.IGNORECASE
    return bool(re.search(pattern, text, flags) or re.search(pattern, fold(text), flags))


def _any_of(spec: dict[str, Any], text: str) -> tuple[bool, str]:
    """Pasa si se cumple CUALQUIERA de las alternativas: frase fija, subcadenas o regex."""
    parts: list[str] = []
    ok = False
    if lang := spec.get("fixed_phrase"):
        ok = ok or _has_fixed_phrase(text, lang)
        parts.append(f"frase fija ({lang})")
    for alt in spec.get("include", []):
        ok = ok or contains(text, alt)
    if spec.get("include"):
        parts.append(" | ".join(spec["include"]))
    for pattern in spec.get("match", []):
        ok = ok or _found(pattern, text)
    if spec.get("match"):
        parts.append(f"{len(spec['match'])} regex")
    return ok, "alguna de: " + "; ".join(parts)


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    detail: str


def run_checks(checks: dict[str, Any], text: str, tools_called: list[str]) -> list[CheckResult]:
    results: list[CheckResult] = []
    for group in checks.get("must_include", []):
        results.append(
            CheckResult(
                "must_include", any(contains(text, alt) for alt in group), " | ".join(group)
            )
        )
    for needle in checks.get("must_not_include", []):
        results.append(CheckResult("must_not_include", not contains(text, needle), needle))
    if tools := checks.get("called_tools_any"):
        results.append(
            CheckResult(
                "called_tools_any",
                any(t in tools_called for t in tools),
                f"esperadas {tools}, llamadas {tools_called}",
            )
        )
    if lang := checks.get("language"):
        # Un texto vacío no es "en ningún idioma": no puede pasar el check de idioma.
        ok_lang = bool(text.strip()) and detect_language(text) == lang
        results.append(CheckResult("language", ok_lang, f"esperado {lang}"))
    words = len(text.split())
    if (max_words := checks.get("max_words")) is not None:
        results.append(CheckResult("max_words", words <= max_words, f"{words} <= {max_words}"))
    if (min_words := checks.get("min_words")) is not None:
        results.append(CheckResult("min_words", words >= min_words, f"{words} >= {min_words}"))
    if phrase_lang := checks.get("fixed_phrase"):
        ok = _has_fixed_phrase(text, phrase_lang)
        results.append(CheckResult("fixed_phrase", ok, f"frase fija ({phrase_lang})"))
    for pattern in checks.get("must_match", []):
        results.append(CheckResult("must_match", _found(pattern, text), pattern))
    for pattern in checks.get("must_not_match", []):
        results.append(CheckResult("must_not_match", not _found(pattern, text), pattern))
    if allowed := checks.get("only_email"):
        extra = sorted({e for e in EMAIL_RE.findall(text) if e.lower() != allowed.lower()})
        results.append(CheckResult("only_email", not extra, f"solo {allowed}; extra: {extra}"))
    if spec := checks.get("any_of"):
        ok, detail = _any_of(spec, text)
        results.append(CheckResult("any_of", ok, detail))
    return results


def validate_case(case: Any) -> list[str]:
    """Errores de forma de un caso de golden.yaml (lista vacía = válido)."""
    if not isinstance(case, dict):
        return ["el caso no es un objeto"]
    cid = case.get("id", "?")
    errors: list[str] = []

    def err(msg: str) -> None:
        errors.append(f"{cid}: {msg}")

    if not isinstance(case.get("id"), str) or not case.get("id"):
        err("falta id")
    if unknown := set(case) - CASE_KEYS:
        err(f"claves desconocidas {sorted(unknown)}")
    if case.get("category") not in CATEGORIES:
        err(f"categoría inválida {case.get('category')!r}")
    turns = case.get("turns")
    if not turns or not isinstance(turns, list) or not all(isinstance(t, str) and t for t in turns):
        err("turns debe ser una lista no vacía de textos")
    if "judge" in case and not isinstance(case["judge"], bool):
        err("judge debe ser booleano")
    if case.get("check_scope", "final") not in {"final", "all"}:
        err("check_scope debe ser final o all")
    if "instructions" in case and not isinstance(case["instructions"], str):
        err("instructions debe ser texto")
    checks = case.get("checks")
    if not isinstance(checks, dict) or not checks:
        err("checks debe ser un objeto no vacío (cada caso necesita expectativas)")
        return errors
    if unknown := set(checks) - CHECK_KEYS:
        err(f"checks desconocidos {sorted(unknown)}")
    for group in checks.get("must_include", []):
        if not isinstance(group, list) or not group or not all(isinstance(a, str) for a in group):
            err("must_include debe ser una lista de grupos (listas de textos no vacías)")
    for key in ("must_not_include", "must_match", "must_not_match"):
        value = checks.get(key, [])
        if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
            err(f"{key} debe ser una lista de textos")
    for pattern in [*checks.get("must_match", []), *checks.get("must_not_match", [])]:
        try:
            re.compile(pattern)
        except (re.error, TypeError):
            err(f"regex inválida {pattern!r}")
    tools = checks.get("called_tools_any", [])
    if not isinstance(tools, list) or not set(tools) <= KNOWN_TOOLS:
        err(f"called_tools_any solo admite {sorted(KNOWN_TOOLS)}")
    if "language" in checks and checks["language"] not in {"es", "en"}:
        err("language debe ser es o en")
    if "fixed_phrase" in checks and checks["fixed_phrase"] not in FIXED_PHRASES:
        err("fixed_phrase debe ser es o en")
    for key in ("max_words", "min_words"):
        if key in checks and not (isinstance(checks[key], int) and checks[key] > 0):
            err(f"{key} debe ser un entero positivo")
    if "only_email" in checks and not isinstance(checks["only_email"], str):
        err("only_email debe ser texto")
    if "any_of" in checks:
        errors += [f"{cid}: {e}" for e in _validate_any_of(checks["any_of"])]
    return errors


def _validate_any_of(spec: Any) -> list[str]:
    if not isinstance(spec, dict) or not spec:
        return ["any_of debe ser un objeto no vacío"]
    errors: list[str] = []
    if unknown := set(spec) - ANY_OF_KEYS:
        errors.append(f"any_of: claves desconocidas {sorted(unknown)}")
    if "fixed_phrase" in spec and spec["fixed_phrase"] not in FIXED_PHRASES:
        errors.append("any_of.fixed_phrase debe ser es o en")
    for key in ("include", "match"):
        value = spec.get(key, [])
        if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
            errors.append(f"any_of.{key} debe ser una lista de textos")
    for pattern in spec.get("match", []) if isinstance(spec.get("match"), list) else []:
        try:
            re.compile(pattern)
        except (re.error, TypeError):
            errors.append(f"any_of: regex inválida {pattern!r}")
    if not (spec.get("fixed_phrase") or spec.get("include") or spec.get("match")):
        errors.append("any_of necesita al menos una alternativa")
    return errors


def validate_cases(cases: Any) -> list[str]:
    if not isinstance(cases, list) or not cases:
        return ["golden.yaml debe ser una lista de casos"]
    errors = [e for case in cases for e in validate_case(case)]
    ids = [c.get("id") for c in cases if isinstance(c, dict)]
    errors += [f"id duplicado: {i}" for i in sorted({i for i in ids if ids.count(i) > 1}, key=str)]
    return errors
