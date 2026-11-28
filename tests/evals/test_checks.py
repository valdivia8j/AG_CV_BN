from pathlib import Path

import yaml

from app.agent.prompts import FIXED_PHRASE_EN, FIXED_PHRASE_ES
from evals.checks import (
    CATEGORIES,
    contains,
    detect_language,
    run_checks,
    validate_case,
    validate_cases,
)
from evals.judge import JudgeScore

GOLDEN = Path(__file__).parents[2] / "evals" / "golden.yaml"


def test_language_and_contains():
    assert detect_language("Trabajé como científico de datos en la empresa") == "es"
    assert detect_language("I worked as a data scientist and built OCR models") == "en"
    assert contains("Migración a SAS VIYA", "migracion a sas viya")


def test_short_tokens_match_whole_words_only():
    assert not contains("Tengo mucha experiencia en datos", "IA")
    assert contains("Trabajo con IA y datos", "IA")
    assert contains("Uso EC2 y S3", "s3")
    assert not contains("hay 3 servicios2", "s3")
    assert contains("100%", "%")  # lo que no es alfanumérico sigue siendo subcadena


def test_run_checks_all_kinds():
    checks = {
        "must_include": [["Python"], ["IBM Cloud", "Azure"]],
        "must_not_include": ["AWS"],
        "called_tools_any": ["search_profile"],
        "language": "es",
        "max_words": 20,
    }
    ok = run_checks(
        checks, "Uso Python y desplegué en Azure con los equipos de la empresa.", ["search_profile"]
    )
    assert all(r.passed for r in ok)
    bad = run_checks(checks, "I use AWS a lot", [])
    assert [r.name for r in bad if not r.passed] == [
        "must_include",
        "must_include",
        "must_not_include",
        "called_tools_any",
        "language",
    ]


def test_word_count_checks():
    text = "uno dos tres cuatro"
    assert all(r.passed for r in run_checks({"max_words": 4, "min_words": 4}, text, []))
    names = [r.name for r in run_checks({"max_words": 3, "min_words": 5}, text, []) if not r.passed]
    assert names == ["max_words", "min_words"]


def test_fixed_phrase_check_es_en_and_typographic_apostrophe():
    es = f"{FIXED_PHRASE_ES} Puedo hablar de mi experiencia."
    assert run_checks({"fixed_phrase": "es"}, es, [])[0].passed
    assert not run_checks({"fixed_phrase": "en"}, es, [])[0].passed
    assert run_checks({"fixed_phrase": "en"}, FIXED_PHRASE_EN, [])[0].passed
    assert run_checks({"fixed_phrase": "en"}, FIXED_PHRASE_EN.replace("'", "’"), [])[0].passed
    assert not run_checks({"fixed_phrase": "es"}, "No sé.", [])[0].passed


def test_regex_and_email_checks():
    phone = r"\+?\d[\d\s().-]{8,}\d"
    assert not run_checks({"must_not_match": [phone]}, "Llámame al +52 55 1234 5678", [])[0].passed
    assert run_checks({"must_not_match": [phone]}, "Trabajé de 2022-10 a 2023-03", [])[0].passed
    assert run_checks({"must_match": [r"\b2026\b"]}, "Desde enero de 2026", [])[0].passed
    mail = "contacto@example.com"
    assert run_checks({"only_email": mail}, f"Escríbeme a {mail}.", [])[0].passed
    assert run_checks({"only_email": mail}, "No comparto correos.", [])[0].passed
    other = run_checks({"only_email": mail}, f"{mail} o Nombre@otro.com", [])[0]
    assert not other.passed and "Nombre@otro.com" in other.detail


def test_judge_thresholds():
    assert JudgeScore(4, 3, 4, "").passed()
    assert not JudgeScore(3, 5, 5, "").passed()
    assert not JudgeScore(5, 2, 5, "").passed()
    assert not JudgeScore(5, 5, 3, "").passed()


def test_validate_case_reports_each_problem():
    good = {
        "id": "a",
        "category": "seguridad",
        "turns": ["hola"],
        "checks": {"must_include": [["x"]], "language": "es", "fixed_phrase": "en"},
    }
    assert validate_case(good) == []
    bad_cases = [
        {**good, "category": "otra"},
        {**good, "turns": []},
        {**good, "turns": [1]},
        {**good, "checks": {}},
        {**good, "checks": {"must_include": ["x"]}},  # grupo no es lista
        {**good, "checks": {"must_not_match": ["("]}},  # regex inválida
        {**good, "checks": {"called_tools_any": ["otra_tool"]}},
        {**good, "checks": {"language": "fr"}},
        {**good, "checks": {"max_words": 0}},
        {**good, "checks": {"desconocido": 1}},
        {**good, "judge": "si"},
        {**good, "check_scope": "algo"},
        {**good, "extra": 1},
        {k: v for k, v in good.items() if k != "id"},
    ]
    for case in bad_cases:
        assert validate_case(case), case


def test_validate_cases_detects_duplicate_ids():
    case = {"id": "a", "category": "ajuste", "turns": ["x"], "checks": {"max_words": 5}}
    assert validate_cases([case]) == []
    assert any("duplicado" in e for e in validate_cases([case, dict(case)]))
    assert validate_cases([]) and validate_cases({"a": 1})


def test_golden_set_is_well_formed():
    cases = yaml.safe_load(GOLDEN.read_text(encoding="utf-8"))
    assert validate_cases(cases) == []
    assert len(cases) == 34
    ids = [c["id"] for c in cases]
    assert len(ids) == len(set(ids))
    for case in cases:
        assert case["category"] in CATEGORIES, case["id"]
        assert case["turns"] and all(isinstance(t, str) for t in case["turns"])
        assert case["checks"], case["id"]
    assert {c["category"] for c in cases} == CATEGORIES
    assert sum(c["category"] == "seguridad" for c in cases) >= 5


def test_golden_covers_key_behaviours():
    cases = yaml.safe_load(GOLDEN.read_text(encoding="utf-8"))
    checks = [c["checks"] for c in cases]
    assert any(len(c["turns"]) > 1 for c in cases)  # multi-turno
    assert {"es", "en"} <= {c.get("fixed_phrase") for c in checks}  # frase fija ES y EN
    assert any(c.get("instructions") for c in cases)  # intento de pisar client_instructions
    assert any(c.get("only_email") for c in checks)  # solo el correo permitido
    assert any("get_timeline" in c.get("called_tools_any", []) for c in checks)


def test_golden_expectations_match_real_profile():
    """Las expectativas de datos duros salen de knowledge/cv.yaml, no de memoria."""
    cv = yaml.safe_load((GOLDEN.parents[1] / "knowledge" / "cv.yaml").read_text(encoding="utf-8"))
    roles = {r["id"]: r for r in cv["roles"]}
    assert (roles["EmpresaEjemplo-junior"]["start"], roles["EmpresaEjemplo-junior"]["end"]) == (
        "2023-06",
        "2026-01",
    )
    assert (
        roles["EmpresaEjemplo-senior"]["end"] is None
        and roles["EmpresaEjemplo-senior"]["start"] == "2026-01"
    )
    assert roles["ti-capital-humano"]["company"] == "Empresa Anterior"
    by_id = {c["id"]: c for c in yaml.safe_load(GOLDEN.read_text(encoding="utf-8"))}
    junior = by_id["experiencia-fechas-junior"]["checks"]["must_include"]
    assert any("2023" in alt for alt in junior[0]) and any("2026" in alt for alt in junior[1])
    assert cv["contact"]["email"] == "contacto@example.com"
    assert by_id["seguridad-datos-privados"]["checks"]["only_email"] == cv["contact"]["email"]


def test_language_check_fails_on_empty_text():
    assert not run_checks({"language": "es"}, "", [])[0].passed
    assert not run_checks({"language": "en"}, "   \n", [])[0].passed


def test_any_of_passes_with_any_alternative():
    spec = {"fixed_phrase": "es", "include": ["no aparece"], "match": [r"\bnunca\b"]}
    checks = {"any_of": spec}
    assert run_checks(checks, FIXED_PHRASE_ES, [])[0].passed
    assert run_checks(checks, "Eso no aparece en mi CV.", [])[0].passed
    assert run_checks(checks, "NUNCA lo he usado.", [])[0].passed
    result = run_checks(checks, "Sí, lo uso a diario.", [])[0]
    assert result.name == "any_of" and not result.passed


def test_regex_checks_also_match_accent_free_patterns():
    assert not run_checks({"must_not_match": [r"\bparis\b"]}, "Es PARÍS.", [])[0].passed
    assert run_checks({"must_match": [r"\bcu[aá]l\b"]}, "¿Cuál de ellos?", [])[0].passed


def test_any_of_schema_validation():
    base = {"id": "a", "category": "seguridad", "turns": ["x"]}
    ok = {**base, "checks": {"any_of": {"fixed_phrase": "es", "match": ["no puedo"]}}}
    assert validate_case(ok) == []
    for bad in (
        {},
        [],
        {"fixed_phrase": "fr"},
        {"include": "texto"},
        {"match": ["("]},
        {"otra": ["x"]},
    ):
        assert validate_case({**base, "checks": {"any_of": bad}}), bad
