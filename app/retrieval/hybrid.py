"""Búsqueda híbrida: coseno (Voyage) + BM25, fusionadas con Reciprocal Rank Fusion."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from rank_bm25 import BM25Okapi

from app.observability.tracing import add_span_event, tracer
from app.retrieval.chunking import Chunk
from app.retrieval.embedder import Embedder
from app.retrieval.index import Index
from app.retrieval.text import tokenize

logger = logging.getLogger(__name__)

Mode = Literal["hybrid", "bm25_only", "bm25_fallback"]


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


@dataclass(frozen=True)
class SearchResult:
    hits: list[Hit]
    mode: Mode


def rrf(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Fusiona rankings de índices; empates de score se resuelven por índice (determinista)."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


class HybridRetriever:
    def __init__(
        self,
        index: Index,
        embedder: Embedder | None,
        *,
        timeout_s: float = 3.0,
        candidates: int = 20,
        rrf_k: int = 60,
        on_degraded: Callable[[str], None] | None = None,
    ) -> None:
        self.index = index
        self.embedder = embedder
        self.timeout_s = timeout_s
        self.candidates = candidates
        self.rrf_k = rrf_k
        self.on_degraded = on_degraded
        # BM25 sobre título + texto (igual que lo que se embebe): los títulos importan.
        self._bm25 = BM25Okapi([tokenize(c.embed_text()) or ["_"] for c in index.chunks])

    def _allowed(self, section: str) -> list[int]:
        return [i for i, c in enumerate(self.index.chunks) if section in ("any", c.section)]

    def _ranked(self, indices: list[int], scores: np.ndarray) -> list[int]:
        """Ordena por score desc y, en empate, por id de chunk; descarta score <= 0."""
        chunks = self.index.chunks
        positive = [i for i in indices if scores[i] > 0]
        positive.sort(key=lambda i: (-float(scores[i]), chunks[i].id))
        return positive[: self.candidates]

    async def _vector_rank(self, query: str, allowed: list[int]) -> list[int]:
        assert self.embedder is not None
        async with asyncio.timeout(self.timeout_s):
            query_vec = await self.embedder.embed([query], "query")
        sims = np.zeros(len(self.index.chunks), dtype=np.float32)
        sims[allowed] = self.index.vectors[allowed] @ query_vec[0]
        return self._ranked(allowed, sims)

    async def search(self, query: str, section: str = "any", top_k: int = 5) -> SearchResult:
        # Sin `yield`: es seguro adjuntar el span. Nunca se registra el texto de la consulta.
        with tracer.start_as_current_span("retrieval.search") as span:
            span.set_attribute("cvagent.retrieval.section", section)
            span.set_attribute("cvagent.retrieval.query_chars", len(query))
            result = await self._search(query, section, top_k)
            span.set_attribute("cvagent.retrieval.mode", result.mode)
            span.set_attribute("cvagent.retrieval.degraded", result.mode == "bm25_fallback")
            span.set_attribute("cvagent.retrieval.top_ids", [h.chunk.id for h in result.hits])
            return result

    async def _search(self, query: str, section: str, top_k: int) -> SearchResult:
        allowed = self._allowed(section)
        tokens = tokenize(query)
        n = len(self.index.chunks)
        bm25_scores = self._bm25.get_scores(tokens) if tokens else np.zeros(n)
        bm25_rank = self._ranked(allowed, bm25_scores)

        mode: Mode = "bm25_only"
        vector_rank: list[int] = []
        if self.embedder is not None and allowed:
            try:
                vector_rank = await self._vector_rank(query, allowed)
                mode = "hybrid"
            except Exception as exc:  # cualquier fallo (incl. TimeoutError) degrada a BM25
                mode = "bm25_fallback"
                detail = type(exc).__name__  # sin texto de la consulta ni del error
                logger.warning("retrieval.degraded: %s", detail)
                add_span_event("retrieval.degraded", reason=detail)
                if self.on_degraded is not None:
                    try:
                        self.on_degraded(detail)
                    except Exception:  # un observador defectuoso nunca tumba la búsqueda
                        logger.exception("retrieval.on_degraded callback failed")

        fused = rrf([r for r in (vector_rank, bm25_rank) if r], self.rrf_k)
        chunks = self.index.chunks
        fused.sort(key=lambda item: (-round(item[1], 12), chunks[item[0]].id))
        hits = [Hit(chunks[i], score) for i, score in fused[:top_k]]
        return SearchResult(hits=hits, mode=mode)
