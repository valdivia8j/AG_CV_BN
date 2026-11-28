"""Convierte la base de conocimiento en chunks con ids estables y trazables."""

from __future__ import annotations

from dataclasses import dataclass

from app.knowledge.loader import KnowledgeBase, format_month
from app.knowledge.models import ProjectCard, Role
from app.retrieval.text import slugify

SECTIONS = ("profile", "experience", "projects", "education", "certifications", "skills")


@dataclass(frozen=True)
class Chunk:
    id: str
    section: str
    source: str
    title: str
    text: str

    def embed_text(self) -> str:
        return f"{self.title}\n{self.text}"


def _unique_id(base: str, seen: set[str]) -> str:
    """Devuelve `base` o `base-2`, `base-3`... (determinista) y lo registra en `seen`."""
    candidate, n = base, 2
    while candidate in seen:
        candidate = f"{base}-{n}"
        n += 1
    seen.add(candidate)
    return candidate


def _project_context(card: ProjectCard, roles: dict[str, Role]) -> str:
    parts = [f"Proyecto: {card.title}."]
    role = roles.get(card.role_ref)
    if role is not None:
        parts.append(f"Rol: {role.title} en {role.company}.")
    if card.stack:
        parts.append(f"Stack: {', '.join(card.stack)}.")
    return " ".join(parts)


def build_chunks(kb: KnowledgeBase) -> list[Chunk]:
    cv = kb.cv
    roles = {r.id: r for r in cv.roles}
    seen: set[str] = {"profile"}
    chunks: list[Chunk] = [
        Chunk(
            "profile",
            "profile",
            "cv.yaml#profile",
            f"Perfil profesional de {cv.preferred_name}",
            f"{cv.headline}. {cv.location}. {cv.profile}",
        ),
    ]
    for role in cv.roles:
        period = f"{format_month(role.start)} – {format_month(role.end)}"
        context = f" · {role.context}" if role.context else ""
        names = "; ".join(h.title for h in role.highlights)
        seen.add(f"role:{role.id}")
        chunks.append(
            Chunk(
                f"role:{role.id}",
                "experience",
                f"cv.yaml#roles.{role.id}",
                f"{role.title} en {role.company} ({period})",
                f"{role.title} en {role.company}{context}. Periodo: {period}. "
                f"Proyectos y responsabilidades: {names}.",
            )
        )
        for hl in role.highlights:
            seen.add(f"highlight:{role.id}:{hl.id}")
            chunks.append(
                Chunk(
                    f"highlight:{role.id}:{hl.id}",
                    "experience",
                    f"cv.yaml#roles.{role.id}.{hl.id}",
                    f"{hl.title} — {role.title} en {role.company} ({period})",
                    hl.text,
                )
            )
    for card in kb.projects:
        for section in card.sections:
            slug = slugify(section.title) or "section"
            chunk_id = _unique_id(f"project:{card.id}:{slug}", seen)
            chunks.append(
                Chunk(
                    chunk_id,
                    "projects",
                    f"projects/{card.id}.md#{chunk_id.split(':', 2)[2]}",
                    f"{card.title} — {section.title} ({card.period})",
                    f"{_project_context(card, roles)}\n{section.text}",
                )
            )
    for i, edu in enumerate(cv.education):
        chunks.append(
            Chunk(
                f"education:{i}",
                "education",
                f"cv.yaml#education.{i}",
                edu.degree,
                f"{edu.degree} — {edu.institution}",
            )
        )
    for i, cert in enumerate(cv.certifications):
        verify = f" Verificable en {cert.verify_url}." if cert.verify_url else ""
        chunks.append(
            Chunk(
                f"cert:{i}",
                "certifications",
                f"cv.yaml#certifications.{i}",
                cert.name,
                f"{cert.name} — {cert.issuer}.{verify}",
            )
        )
    for category, items in cv.skills.items():
        chunk_id = _unique_id(f"skills:{slugify(category) or 'category'}", seen)
        chunks.append(
            Chunk(
                chunk_id,
                "skills",
                f"cv.yaml#skills.{chunk_id.split(':', 1)[1]}",
                f"Habilidades: {category}",
                ", ".join(items),
            )
        )
    return chunks
