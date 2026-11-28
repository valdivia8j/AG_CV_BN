"""Tools internas de solo lectura: RAG (search_profile) + datos estructurados (timeline, fichas)."""

from __future__ import annotations

import json
from typing import Any

from app.knowledge.loader import KnowledgeBase, format_month
from app.llm.base import ToolSpec
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.text import slugify
from app.tools.registry import InternalTool, ToolResult

SEARCH_SECTIONS = [
    "any",
    "profile",
    "experience",
    "projects",
    "education",
    "certifications",
    "skills",
]


def _dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False)


class SearchProfileTool:
    def __init__(self, retriever: HybridRetriever) -> None:
        self._retriever = retriever
        self.spec = ToolSpec(
            name="search_profile",
            description=(
                "Busca en el CV y en las fichas de proyecto de Nombre Ejemplo. Úsala antes de "
                "afirmar cualquier dato sobre su experiencia, proyectos, habilidades, formación o "
                "certificaciones. Devuelve fragmentos con chunk_id y fuente. Formula la consulta "
                "en español."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Consulta en lenguaje natural, de preferencia en español.",
                    },
                    "section": {
                        "type": "string",
                        "enum": SEARCH_SECTIONS,
                        "description": "Sección donde buscar; 'any' busca en todo el perfil.",
                    },
                },
                "required": ["query", "section"],
                "additionalProperties": False,
            },
        )

    async def run(self, args: dict[str, Any]) -> ToolResult:
        raw_query = args.get("query")
        query = raw_query.strip()[:500] if isinstance(raw_query, str) else ""
        section = args.get("section", "any")
        if section not in SEARCH_SECTIONS:
            section = "any"
        result = await self._retriever.search(query, section, top_k=5)
        # El score RRF es solo de ordenación (no es una probabilidad): no se expone al modelo.
        payload: dict[str, Any] = {
            "mode": result.mode,
            "results": [
                {
                    "chunk_id": h.chunk.id,
                    "source": h.chunk.source,
                    "title": h.chunk.title,
                    "text": h.chunk.text,
                }
                for h in result.hits
            ],
        }
        if not result.hits:
            payload["note"] = (
                "Sin resultados en el perfil para esta consulta. "
                "No inventes: responde con la frase de límite."
            )
        return ToolResult(
            content=_dumps(payload),
            result_ids=tuple(h.chunk.id for h in result.hits),
            meta={
                "retrieval.mode": result.mode,
                "retrieval.query": query,
                "retrieval.section": section,
            },
        )


class GetTimelineTool:
    spec = ToolSpec(
        name="get_timeline",
        description=(
            "Devuelve la trayectoria laboral exacta (empresa, cargo, fechas de inicio y fin) en "
            "orden cronológico inverso. Úsala para cualquier pregunta sobre fechas, duración, "
            "orden o empleo actual."
        ),
        parameters={
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
    )

    def __init__(self, kb: KnowledgeBase) -> None:
        self._kb = kb

    async def run(self, args: dict[str, Any]) -> ToolResult:
        roles = [
            {
                "role_id": r.id,
                "title": r.title,
                "company": r.company,
                "context": r.context,
                "start": r.start,
                "end": r.end,
                "period": f"{format_month(r.start)} – {format_month(r.end)}",
                "is_current": r.end is None,
                "highlights": [h.title for h in r.highlights],
            }
            for r in sorted(self._kb.cv.roles, key=lambda r: r.start, reverse=True)
        ]
        return ToolResult(
            content=_dumps({"roles": roles}),
            result_ids=tuple(f"role:{r['role_id']}" for r in roles),
        )


class GetProjectTool:
    def __init__(self, kb: KnowledgeBase) -> None:
        self._cards = {p.id: p for p in kb.projects}
        ids = sorted(self._cards) or ["sin-fichas"]
        self.spec = ToolSpec(
            name="get_project",
            description=(
                "Devuelve la ficha pública completa de un proyecto (problema, contribución, "
                "decisiones, tecnologías, resultados). Úsala para profundizar en un proyecto "
                "concreto."
            ),
            parameters={
                "type": "object",
                "properties": {"project_id": {"type": "string", "enum": ids}},
                "required": ["project_id"],
                "additionalProperties": False,
            },
        )

    async def run(self, args: dict[str, Any]) -> ToolResult:
        card = self._cards.get(str(args.get("project_id")))
        if card is None:
            return ToolResult(
                content=_dumps(
                    {"error": "Proyecto no encontrado", "available": sorted(self._cards)}
                ),
                is_error=True,
            )
        data = {
            "project_id": card.id,
            "title": card.title,
            "role_ref": card.role_ref,
            "period": card.period,
            "stack": card.stack,
            "sections": [{"title": s.title, "text": s.text} for s in card.sections],
        }
        return ToolResult(
            content=_dumps(data),
            result_ids=tuple(f"project:{card.id}:{slugify(s.title)}" for s in card.sections),
        )


def build_profile_tools(kb: KnowledgeBase, retriever: HybridRetriever) -> list[InternalTool]:
    return [SearchProfileTool(retriever), GetTimelineTool(kb), GetProjectTool(kb)]
