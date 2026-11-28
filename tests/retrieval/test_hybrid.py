import asyncio
import logging
from pathlib import Path

import numpy as np
import pytest

from app.retrieval.chunking import Chunk
from app.retrieval.embedder import FakeEmbedder
from app.retrieval.hybrid import HybridRetriever, rrf
from app.retrieval.index import Index, build_index

FIXTURES = Path(__file__).parents[1] / "fixtures" / "knowledge"


@pytest.fixture
async def index():
    return await build_index(FIXTURES, FakeEmbedder())


def _tiny_index(chunks: list[Chunk]) -> Index:
    # Relleno: con corpus diminutos el IDF de BM25 Okapi se anula (término en >= la mitad).
    chunks = [
        *chunks,
        *(Chunk(f"fill{i}", "x", "p", f"Relleno {i}", f"nada{i} aqui") for i in range(6)),
    ]
    vectors = np.zeros((len(chunks), 4), dtype=np.float32)
    vectors[:, 0] = 1.0
    manifest = {"embedding_model": "fake", "dim": 4, "chunk_count": len(chunks)}
    return Index(chunks=chunks, vectors=vectors, manifest=manifest, private_terms=[])


def test_rrf_orders_by_fused_rank():
    fused = rrf([[1, 2, 3], [3, 1]], k=60)
    assert [i for i, _ in fused] == [1, 3, 2]


def test_rrf_ties_are_deterministic():
    fused = rrf([[5, 2], [2, 5]], k=60)
    assert [i for i, _ in fused] == [2, 5]


async def test_bm25_only(index):
    r = HybridRetriever(index, None)
    res = await r.search("pipeline Python", "any")
    assert res.mode == "bm25_only"
    assert res.hits[0].chunk.id == "highlight:rol-a:hl-a"


async def test_hybrid_mode_and_section_filter(index):
    r = HybridRetriever(index, FakeEmbedder())
    res = await r.search("pipeline Python", "skills")
    assert res.mode == "hybrid"
    assert all(h.chunk.section == "skills" for h in res.hits)


async def test_fallback_on_embedder_error(index, caplog):
    degraded = []

    class Broken:
        model = "fake-hash-256"

        async def embed(self, texts, input_type):
            raise ConnectionError("voyage caído")

    r = HybridRetriever(index, Broken(), on_degraded=degraded.append)
    with caplog.at_level(logging.WARNING, logger="app.retrieval.hybrid"):
        res = await r.search("pipeline Python", "any")
    assert res.mode == "bm25_fallback"
    assert res.hits and degraded and "ConnectionError" in degraded[0]
    assert any("retrieval.degraded" in rec.getMessage() for rec in caplog.records)
    assert "pipeline Python" not in caplog.text


async def test_fallback_on_timeout(index):
    class Slow:
        model = "fake-hash-256"

        async def embed(self, texts, input_type):
            await asyncio.sleep(1)

    degraded = []
    r = HybridRetriever(index, Slow(), timeout_s=0.05, on_degraded=degraded.append)
    assert (await r.search("pipeline", "any")).mode == "bm25_fallback"
    assert degraded and "TimeoutError" in degraded[0]


async def test_default_timeout_is_three_seconds(index):
    assert HybridRetriever(index, None).timeout_s == 3.0


async def test_fallback_on_vector_dimension_mismatch(index):
    class WrongDim:
        model = "fake-hash-256"

        async def embed(self, texts, input_type):
            return np.ones((1, 7), dtype=np.float32)

    r = HybridRetriever(index, WrongDim())
    res = await r.search("pipeline Python", "any")
    assert res.mode == "bm25_fallback" and res.hits


async def test_cancellation_propagates(index):
    started = asyncio.Event()

    class Hang:
        model = "fake-hash-256"

        async def embed(self, texts, input_type):
            started.set()
            await asyncio.sleep(10)

    r = HybridRetriever(index, Hang(), timeout_s=5.0)
    task = asyncio.create_task(r.search("pipeline", "any"))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_top_k_and_no_results(index):
    r = HybridRetriever(index, None)
    assert len((await r.search("datos Python prueba", "any", top_k=2)).hits) <= 2
    assert (await r.search("zzzz qqqq", "any")).hits == []


async def test_bm25_indexes_title_not_only_text():
    chunks = [
        Chunk("a", "projects", "p", "Titulo zafiro", "contenido neutro uno"),
        Chunk("b", "projects", "p", "Otro", "contenido neutro dos"),
    ]
    res = await HybridRetriever(_tiny_index(chunks), None).search("zafiro")
    assert [h.chunk.id for h in res.hits] == ["a"]


async def test_bm25_folds_accents():
    chunks = [
        Chunk("a", "profile", "p", "Perfil", "Ingeniería de datos"),
        Chunk("b", "x", "p", "T", "otro"),
    ]
    res = await HybridRetriever(_tiny_index(chunks), None).search("ingenieria")
    assert [h.chunk.id for h in res.hits] == ["a"]


async def test_ties_break_by_chunk_id():
    # Mismo texto -> mismo score BM25; el orden no debe depender del orden de inserción.
    chunks = [
        Chunk("z", "profile", "p", "Igual", "mismo texto"),
        Chunk("a", "profile", "p", "Igual", "mismo texto"),
        Chunk("m", "profile", "p", "Igual", "mismo texto"),
    ]
    res = await HybridRetriever(_tiny_index(chunks), None).search("mismo texto")
    assert [h.chunk.id for h in res.hits] == ["a", "m", "z"]


async def test_hybrid_vector_side_returns_hit_without_lexical_overlap():
    # La consulta no comparte tokens con ningún chunk (BM25 vacío); el vector sí apunta a "b".
    chunks = [
        Chunk("a", "projects", "p", "Alfa", "contenido uno"),
        Chunk("b", "projects", "p", "Beta", "contenido dos"),
    ]
    tiny = _tiny_index(chunks)
    tiny.vectors[:] = 0.0
    tiny.vectors[1, 1] = 1.0  # "b" apunta al eje 1

    class AxisOne:
        model = "fake"

        async def embed(self, texts, input_type):
            return np.array([[0.0, 1.0, 0.0, 0.0]], dtype=np.float32)

    res = await HybridRetriever(tiny, AxisOne()).search("zzzz qqqq", "any")
    assert res.mode == "hybrid"
    assert [h.chunk.id for h in res.hits] == ["b"]


async def test_broken_on_degraded_callback_never_crashes_search(index):
    class Broken:
        model = "fake-hash-256"

        async def embed(self, texts, input_type):
            raise ConnectionError("x")

    def bad_callback(_msg: str) -> None:
        raise RuntimeError("observador roto")

    res = await HybridRetriever(index, Broken(), on_degraded=bad_callback).search("pipeline")
    assert res.mode == "bm25_fallback" and res.hits
