from pathlib import Path

from app.knowledge.loader import load_knowledge
from app.retrieval.chunking import build_chunks
from app.retrieval.text import fold, slugify, tokenize

FIXTURES = Path(__file__).parents[1] / "fixtures" / "knowledge"


def test_fold_tokenize_slugify():
    assert fold("Migración SAS") == "migracion sas"
    assert tokenize("¿Qué es la migración de SAS 9 → Viya en C++?") == [
        "migracion",
        "sas",
        "9",
        "viya",
        "c++",
    ]
    assert slugify("Ingeniería y despliegue") == "ingenieria-y-despliegue"


def test_build_chunks_ids_and_privacy():
    chunks = build_chunks(load_knowledge(FIXTURES))
    ids = {c.id for c in chunks}
    assert {
        "profile",
        "role:rol-a",
        "highlight:rol-a:hl-a",
        "project:proj-a:problema",
        "project:proj-a:resultados",
        "education:0",
        "cert:0",
        "skills:lenguajes",
    } <= ids
    all_text = " ".join(c.title + " " + c.text for c in chunks)
    assert "Cliente Secreto" not in all_text
    assert "Halcón" not in all_text
    role = next(c for c in chunks if c.id == "role:rol-a")
    assert role.section == "experience"
    assert "febrero 2024" in role.text and "actualidad" in role.text


def _kb_with(tmp_path, project_body: str, skills: str = "  Lenguajes: [Python]\n"):
    (tmp_path / "projects").mkdir()
    cv = (FIXTURES / "cv.yaml").read_text(encoding="utf-8")
    cv = cv.replace("skills:\n  Lenguajes: [Python, SQL]\n", "skills:\n" + skills)
    (tmp_path / "cv.yaml").write_text(cv, encoding="utf-8")
    (tmp_path / "projects" / "x.md").write_text(
        "---\nid: x\ntitle: X\nrole_ref: rol-a\nperiod: p\nstack: [Python, dbt]\n---\n\n"
        + project_body,
        encoding="utf-8",
    )
    return load_knowledge(tmp_path)


def test_colliding_headings_get_deterministic_suffixes(tmp_path):
    kb = _kb_with(tmp_path, "## Resultados\nUno.\n\n## Resultados!\nDos.\n\n## resultados\nTres.\n")
    ids = [c.id for c in build_chunks(kb) if c.id.startswith("project:x:")]
    assert ids == ["project:x:resultados", "project:x:resultados-2", "project:x:resultados-3"]
    assert ids == [c.id for c in build_chunks(kb) if c.id.startswith("project:x:")]


def test_empty_slug_heading_gets_fallback(tmp_path):
    kb = _kb_with(tmp_path, "## 日本\nTexto.\n\n## 中国\nOtro.\n")
    ids = [c.id for c in build_chunks(kb) if c.id.startswith("project:x:")]
    assert ids == ["project:x:section", "project:x:section-2"]


def test_colliding_skill_categories_and_global_uniqueness(tmp_path):
    kb = _kb_with(tmp_path, "## A\nt.\n", skills="  Datos: [SQL]\n  datos!: [Spark]\n  日本: [X]\n")
    chunks = build_chunks(kb)
    ids = [c.id for c in chunks]
    assert len(ids) == len(set(ids))
    assert {"skills:datos", "skills:datos-2", "skills:category"} <= set(ids)


def test_project_chunks_carry_context_line():
    chunks = build_chunks(load_knowledge(FIXTURES))
    chunk = next(c for c in chunks if c.id == "project:proj-a:problema")
    assert chunk.text.startswith(
        "Proyecto: Proyecto A. Rol: Ingeniera de Datos en Empresa A. Stack: Python.\n"
    )
    assert "Problema público del proyecto A." in chunk.text
    assert chunk.id == "project:proj-a:problema"
