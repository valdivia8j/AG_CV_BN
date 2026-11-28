from pathlib import Path

import pytest
from pydantic import ValidationError

from app.knowledge.loader import format_month, load_knowledge, strip_private, validate_knowledge
from app.knowledge.models import Role

FIXTURES = Path(__file__).parents[1] / "fixtures" / "knowledge"
REAL = Path(__file__).parents[2] / "knowledge"


def test_loads_cv_and_public_projects():
    kb = load_knowledge(FIXTURES)
    assert kb.cv.preferred_name == "Ana Prueba"
    assert [p.id for p in kb.projects] == ["proj-a"]  # privado y plantilla excluidos


def test_private_blocks_and_comments_are_stripped():
    kb = load_knowledge(FIXTURES)
    text = " ".join(s.text for s in kb.projects[0].sections)
    assert "Cliente Secreto" not in text
    assert "9 millones" not in text
    assert "COMPLETAR" not in text
    assert "Redujo el tiempo de proceso." in text


def test_private_terms_collected_from_frontmatter_and_private_cards():
    kb = load_knowledge(FIXTURES)
    assert "Cliente Secreto SA" in kb.private_terms
    assert "Proyecto Halcón Interno" in kb.private_terms


def test_empty_sections_are_dropped(tmp_path):
    (tmp_path / "projects").mkdir()
    (tmp_path / "cv.yaml").write_text(
        (FIXTURES / "cv.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (tmp_path / "projects" / "p.md").write_text(
        "---\nid: p\ntitle: P\nrole_ref: rol-a\nperiod: x\nstack: []\n---\n\n"
        "## Problema\nTexto.\n\n## Resultados\n<!-- COMPLETAR -->\n",
        encoding="utf-8",
    )
    kb = load_knowledge(tmp_path)
    assert [s.title for s in kb.projects[0].sections] == ["Problema"]


def test_strip_private_handles_multiline():
    assert strip_private("a\n<!-- private -->\nx\ny\n<!-- /private -->\nb").split() == ["a", "b"]


def test_validate_detects_unknown_role_ref(tmp_path):
    kb = load_knowledge(FIXTURES)
    kb.projects[0] = kb.projects[0].model_copy(update={"role_ref": "no-existe"})
    errors = validate_knowledge(kb)
    assert any("no-existe" in e for e in errors)


@pytest.mark.parametrize(
    ("value", "expected"),
    [("2026-01", "enero 2026"), ("2023-06", "junio 2023"), (None, "actualidad")],
)
def test_format_month(value, expected):
    assert format_month(value) == expected


def test_real_knowledge_base_is_valid():
    kb = load_knowledge(REAL)
    assert validate_knowledge(kb) == []
    assert {r.id for r in kb.cv.roles} == {
        "EmpresaEjemplo-senior",
        "EmpresaEjemplo-junior",
        "ti-capital-humano",
    }
    assert len(kb.projects) >= 4


def _kb_with_body(tmp_path, body):
    (tmp_path / "projects").mkdir()
    (tmp_path / "cv.yaml").write_text(
        (FIXTURES / "cv.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (tmp_path / "projects" / "p.md").write_text(
        "---\nid: p\ntitle: P\nrole_ref: rol-a\nperiod: x\nstack: []\n---\n\n" + body,
        encoding="utf-8",
    )
    return load_knowledge(tmp_path)


def test_private_block_spanning_a_heading_does_not_leak(tmp_path):
    body = (
        "## Problema\nTexto público.\n\n"
        "<!-- private -->\n## Confidencial\nCliente X 9 millones\n<!-- /private -->\n\n"
        "## Resultados\nResultado público.\n"
    )
    kb = _kb_with_body(tmp_path, body)
    assert [s.title for s in kb.projects[0].sections] == ["Problema", "Resultados"]
    text = " ".join(s.text for s in kb.projects[0].sections)
    assert "Cliente X" not in text
    assert "9 millones" not in text


@pytest.mark.parametrize(
    "body",
    [
        "## Problema\na\n<!-- private -->\nSECRET\nb\n",  # sin cerrar
        "## Problema\na\n<!-- private -->\nSECRET\n<!-- / private -->\nb\n",  # cierre mal escrito
        "## Problema\na\n<!-- /private -->\nb\n",  # cierre huérfano
    ],
)
def test_malformed_private_markers_fail_the_load(tmp_path, body):
    with pytest.raises(ValueError, match=r"p\.md"):
        _kb_with_body(tmp_path, body)


def test_multiline_html_comments_are_still_removed(tmp_path):
    kb = _kb_with_body(tmp_path, "## Problema\nHola.\n<!-- COMPLETAR\nvarias\nlíneas -->\nFin.\n")
    assert kb.projects[0].sections[0].text.split() == ["Hola.", "Fin."]


@pytest.mark.parametrize("bad", ["2026-00", "2026-13"])
def test_invalid_month_is_rejected(bad):
    with pytest.raises(ValidationError):
        Role(id="r", title="t", company="c", start=bad)
