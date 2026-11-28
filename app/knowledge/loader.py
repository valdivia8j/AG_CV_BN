"""Carga y validación de knowledge/ (cv.yaml + projects/*.md)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import frontmatter
import yaml

from app.knowledge.models import CV, ProjectCard, ProjectSection

PRIVATE_BLOCK = re.compile(r"<!--\s*private\s*-->.*?<!--\s*/private\s*-->", re.S | re.I)
HTML_COMMENT = re.compile(r"<!--.*?-->", re.S)
PRIVATE_MARKER = re.compile(r"<!--\s*/?\s*private", re.I)
SECTION_HEADING = re.compile(r"^##\s+(.+?)\s*$", re.M)
MONTHS = [
    "enero", "febrero", "marzo", "abril", "mayo", "junio",
    "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre",
]  # fmt: skip


@dataclass
class KnowledgeBase:
    cv: CV
    projects: list[ProjectCard]
    private_terms: list[str] = field(default_factory=list)


def strip_private(text: str) -> str:
    text = PRIVATE_BLOCK.sub("", text)
    text = HTML_COMMENT.sub("", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def format_month(value: str | None) -> str:
    if value is None:
        return "actualidad"
    year, month = value.split("-")
    return f"{MONTHS[int(month) - 1]} {year}"


def _parse_sections(body: str) -> list[ProjectSection]:
    matches = list(SECTION_HEADING.finditer(body))
    sections: list[ProjectSection] = []
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
        text = strip_private(body[match.end() : end])
        if text:
            sections.append(ProjectSection(title=match.group(1).strip(), text=text))
    return sections


def load_knowledge(directory: Path) -> KnowledgeBase:
    cv = CV.model_validate(yaml.safe_load((directory / "cv.yaml").read_text(encoding="utf-8")))
    projects: list[ProjectCard] = []
    private_terms: list[str] = []
    projects_dir = directory / "projects"
    paths = sorted(projects_dir.glob("*.md")) if projects_dir.exists() else []
    for path in paths:
        if path.name.startswith("_"):
            continue
        post = frontmatter.loads(path.read_text(encoding="utf-8"))
        meta: dict[str, Any] = dict(post.metadata)
        terms = [str(t) for t in meta.get("private_terms") or []]
        private_terms.extend(terms)
        if meta.get("visibility", "public") == "private":
            private_terms.append(str(meta.get("title", path.stem)))
            continue
        # Los bloques privados se eliminan del documento completo ANTES de separar secciones,
        # para que un bloque que abarque encabezados no se filtre. Un marcador que sobreviva
        # (sin cerrar, mal escrito) hace fallar la carga en vez de filtrarse al índice.
        body = PRIVATE_BLOCK.sub("", post.content)
        if PRIVATE_MARKER.search(body):
            raise ValueError(f"{path.name}: marcador <!-- private --> sin cerrar o mal escrito")
        card = ProjectCard.model_validate({**meta, "sections": _parse_sections(body)})
        projects.append(card)
    unique_terms = sorted({t for t in private_terms if t.strip()}, key=lambda t: (-len(t), t))
    return KnowledgeBase(cv=cv, projects=projects, private_terms=unique_terms)


def validate_knowledge(kb: KnowledgeBase) -> list[str]:
    errors: list[str] = []
    role_ids = {r.id for r in kb.cv.roles}
    for card in kb.projects:
        if card.role_ref not in role_ids:
            errors.append(f"projects/{card.id}.md: role_ref '{card.role_ref}' no existe en cv.yaml")
        if not card.sections:
            errors.append(f"projects/{card.id}.md: no tiene secciones con contenido")
    ids = [p.id for p in kb.projects]
    if len(ids) != len(set(ids)):
        errors.append("projects/: hay ids de ficha duplicados")
    for role in kb.cv.roles:
        if role.end is not None and role.end < role.start:
            errors.append(f"cv.yaml: el rol {role.id} termina antes de empezar")
    return errors
