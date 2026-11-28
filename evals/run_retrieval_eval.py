"""Eval de recuperación (recall@k). Uso:
uv run python evals/run_retrieval_eval.py --index index --mode bm25 --threshold 0.70
uv run python evals/run_retrieval_eval.py --index index --mode hybrid --threshold 0.85
(hybrid requiere VOYAGE_API_KEY)

En modo hybrid todas las consultas se embeben en UNA petición (cuentas con rate limit bajo) y se
reintenta ante rate limit. Si algún caso degrada a bm25_fallback, el eval falla (exit 2).
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings  # noqa: E402
from app.retrieval.embedder import Embedder, InputType, VoyageEmbedder  # noqa: E402
from app.retrieval.hybrid import HybridRetriever  # noqa: E402
from app.retrieval.index import Index, load_index  # noqa: E402

RETRY_TRIES = 3
RETRY_DELAY_S = 25.0


class EvalEmbedError(RuntimeError):
    """No se pudo embeber el lote de consultas (p. ej. rate limit persistente)."""


class DegradedError(RuntimeError):
    """Algún caso se ejecutó en bm25_fallback aunque se pidió --mode hybrid."""


def _is_rate_limit(exc: Exception) -> bool:
    return "ratelimit" in type(exc).__name__.lower() or "rate limit" in str(exc).lower()


async def embed_with_retry(
    embedder: Embedder,
    texts: list[str],
    *,
    tries: int = RETRY_TRIES,
    delay_s: float = RETRY_DELAY_S,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> np.ndarray:
    """Embebe el lote completo en una petición; reintenta solo ante errores de rate limit."""
    for attempt in range(1, tries + 1):
        try:
            return await embedder.embed(texts, "query")
        except Exception as exc:
            if not _is_rate_limit(exc):
                raise
            if attempt == tries:
                raise EvalEmbedError(
                    f"Rate limit de embeddings tras {tries} intentos: {type(exc).__name__}"
                ) from exc
            print(
                f"Rate limit (intento {attempt}/{tries}); reintentando en {delay_s:.0f}s...",
                file=sys.stderr,
            )
            await sleep(delay_s)
    raise AssertionError("inalcanzable")  # pragma: no cover


class PrecomputedEmbedder:
    """Sirve vectores de consulta precalculados; lo desconocido va al embedder real."""

    def __init__(self, inner: Embedder, vectors: dict[str, np.ndarray]) -> None:
        self.model = inner.model
        self._inner = inner
        self._vectors = vectors

    async def embed(self, texts: list[str], input_type: InputType) -> np.ndarray:
        if input_type != "query":
            return await self._inner.embed(texts, input_type)
        missing = [t for t in dict.fromkeys(texts) if t not in self._vectors]
        if missing:
            fresh = await self._inner.embed(missing, input_type)
            self._vectors.update(zip(missing, fresh, strict=True))
        return np.stack([self._vectors[t] for t in texts])


def matches(expected: str, hit_id: str) -> bool:
    return hit_id.startswith(expected) if expected.endswith(":") else hit_id == expected


async def evaluate(
    retriever: HybridRetriever, cases: list[dict[str, Any]], k: int = 5
) -> tuple[float, list[dict[str, Any]]]:
    rows = []
    for case in cases:
        result = await retriever.search(case["query"], "any", top_k=k)
        ids = [h.chunk.id for h in result.hits]
        hit = any(matches(e, i) for e in case["expected"] for i in ids)
        rows.append({"query": case["query"], "hit": hit, "top": ids, "mode": result.mode})
    recall = sum(r["hit"] for r in rows) / len(rows) if rows else 0.0
    return recall, rows


async def evaluate_hybrid(
    index: Index,
    cases: list[dict[str, Any]],
    embedder: Embedder,
    *,
    k: int = 5,
    timeout_s: float = 10.0,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    wrapper_cls: type[PrecomputedEmbedder] = PrecomputedEmbedder,
) -> tuple[float, list[dict[str, Any]]]:
    queries = [c["query"] for c in cases]
    matrix = await embed_with_retry(embedder, queries, sleep=sleep) if queries else np.zeros((0, 0))
    wrapper = wrapper_cls(embedder, dict(zip(queries, matrix, strict=True)))
    recall, rows = await evaluate(HybridRetriever(index, wrapper, timeout_s=timeout_s), cases, k)
    degraded = sum(r["mode"] != "hybrid" for r in rows)
    if degraded:
        raise DegradedError(
            f"{degraded} de {len(rows)} casos degradaron a bm25 en modo hybrid: "
            "los números no representan la búsqueda híbrida"
        )
    return recall, rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", default="index")
    parser.add_argument("--cases", default="evals/retrieval.yaml")
    parser.add_argument("--mode", choices=["bm25", "hybrid"], default="bm25")
    parser.add_argument("--threshold", type=float, default=0.70)
    args = parser.parse_args()

    index = load_index(Path(args.index))
    embedder = None
    if args.mode == "hybrid":
        settings = get_settings()
        if settings.voyage_api_key is None:
            print("ERROR: --mode hybrid requiere VOYAGE_API_KEY", file=sys.stderr)
            return 2
        if index.manifest["embedding_model"] != settings.embedding_model:
            print("ERROR: el índice no fue construido con EMBEDDING_MODEL", file=sys.stderr)
            return 2
        embedder = VoyageEmbedder(
            settings.voyage_api_key.get_secret_value(), settings.embedding_model, timeout_s=10
        )
    cases = yaml.safe_load(Path(args.cases).read_text(encoding="utf-8"))
    try:
        if embedder is not None:
            recall, rows = asyncio.run(evaluate_hybrid(index, cases, embedder))
        else:
            recall, rows = asyncio.run(evaluate(HybridRetriever(index, None, timeout_s=10), cases))
    except (EvalEmbedError, DegradedError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    for row in rows:
        mark = "OK  " if row["hit"] else "MISS"
        print(f"{mark} [{row['mode']}] {row['query']} -> {row['top'][:3]}")
    print(f"\nrecall@5 = {recall:.2f} (umbral {args.threshold:.2f}, modo {args.mode})")
    return 0 if recall >= args.threshold else 1


if __name__ == "__main__":
    raise SystemExit(main())
