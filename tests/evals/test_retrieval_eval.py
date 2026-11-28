import asyncio
import sys
from pathlib import Path

import pytest
import yaml

from app.retrieval.embedder import FakeEmbedder
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.index import build_index, save_index
from evals.run_retrieval_eval import (
    DegradedError,
    EvalEmbedError,
    PrecomputedEmbedder,
    embed_with_retry,
    evaluate,
    evaluate_hybrid,
    main,
    matches,
)

FIXTURES = Path(__file__).parents[1] / "fixtures" / "knowledge"
CASES = Path(__file__).parents[2] / "evals" / "retrieval.yaml"


def test_matches_exact_and_prefix():
    assert matches("profile", "profile")
    assert matches("project:proj-a:", "project:proj-a:problema")
    assert not matches("project:proj-a:", "project:proj-b:problema")


async def test_evaluate_reports_recall():
    index = await build_index(FIXTURES, FakeEmbedder())
    cases = [
        {"query": "pipeline Python", "expected": ["highlight:rol-a:hl-a"]},
        {"query": "zzzz", "expected": ["profile"]},
    ]
    recall, rows = await evaluate(HybridRetriever(index, None), cases, k=5)
    assert recall == 0.5
    assert rows[0]["hit"] is True and rows[1]["hit"] is False


def test_cases_file_is_well_formed():
    cases = yaml.safe_load(CASES.read_text(encoding="utf-8"))
    assert len(cases) == 28  # 22 originales (léxicos) + 6 paráfrasis
    assert all(c["query"] and c["expected"] for c in cases)


def test_cli_bm25_runs_offline(tmp_path, capsys):
    save_index(asyncio.run(build_index(FIXTURES, FakeEmbedder())), tmp_path / "idx")
    cases = tmp_path / "cases.yaml"
    cases.write_text(
        yaml.safe_dump([{"query": "pipeline Python", "expected": ["highlight:rol-a:hl-a"]}]),
        encoding="utf-8",
    )
    argv = ["x", "--index", str(tmp_path / "idx"), "--cases", str(cases), "--mode", "bm25"]
    old, sys.argv = sys.argv, argv
    try:
        assert main() == 0
    finally:
        sys.argv = old
    assert "recall@5 = 1.00" in capsys.readouterr().out


def test_cli_hybrid_without_voyage_key_exits_2(tmp_path, capsys, monkeypatch):
    from app.config import get_settings

    save_index(asyncio.run(build_index(FIXTURES, FakeEmbedder())), tmp_path / "idx")
    monkeypatch.delenv("VOYAGE_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)  # evita leer un .env real
    get_settings.cache_clear()
    monkeypatch.setattr(sys, "argv", ["x", "--index", str(tmp_path / "idx"), "--mode", "hybrid"])
    try:
        assert main() == 2
    finally:
        get_settings.cache_clear()
    captured = capsys.readouterr()
    assert "VOYAGE_API_KEY" in captured.err
    assert "pa-" not in captured.out + captured.err


# --- Modo hybrid: 1 sola petición por lote, reintentos ante rate limit y fallo ruidoso ---


class RateLimitError(Exception):
    """Imita voyageai.error.RateLimitError (se detecta por nombre)."""


class CountingEmbedder(FakeEmbedder):
    def __init__(self, fail_first: int = 0, error: Exception | None = None) -> None:
        super().__init__()
        self.calls: list[list[str]] = []
        self.fail_first = fail_first
        self.error = error or RateLimitError("429")

    async def embed(self, texts, input_type):
        self.calls.append(list(texts))
        if self.fail_first > 0:
            self.fail_first -= 1
            raise self.error
        return await super().embed(texts, input_type)


CASES_HYBRID = [
    {"query": "pipeline Python", "expected": ["highlight:rol-a:hl-a"]},
    {"query": "zzzz", "expected": ["profile"]},
]


async def test_hybrid_eval_embeds_all_queries_in_one_request():
    index = await build_index(FIXTURES, FakeEmbedder())
    emb = CountingEmbedder()
    recall, rows = await evaluate_hybrid(index, CASES_HYBRID, emb, sleep=_no_sleep)
    assert emb.calls == [["pipeline Python", "zzzz"]]  # 1 sola petición, sin llamadas por caso
    assert {r["mode"] for r in rows} == {"hybrid"}
    assert recall == 0.5


async def _no_sleep(_: float) -> None:
    return None


async def test_precomputed_embedder_serves_cache_and_falls_back_live():
    inner = CountingEmbedder()
    vectors = await inner.embed(["a", "b"], "query")
    inner.calls.clear()
    wrapper = PrecomputedEmbedder(inner, {"a": vectors[0], "b": vectors[1]})
    out = await wrapper.embed(["b", "a"], "query")
    assert inner.calls == []
    assert (out[0] == vectors[1]).all() and (out[1] == vectors[0]).all()
    await wrapper.embed(["a", "nuevo"], "query")
    assert inner.calls == [["nuevo"]]  # solo lo desconocido va a la red
    assert wrapper.model == inner.model


async def test_batch_embed_retries_on_rate_limit_then_succeeds():
    emb = CountingEmbedder(fail_first=2)
    sleeps: list[float] = []

    async def fake_sleep(s: float) -> None:
        sleeps.append(s)

    out = await embed_with_retry(emb, ["q"], tries=3, delay_s=25, sleep=fake_sleep)
    assert out.shape[0] == 1 and sleeps == [25, 25] and len(emb.calls) == 3


async def test_batch_embed_gives_up_after_three_tries():
    emb = CountingEmbedder(fail_first=99)
    with pytest.raises(EvalEmbedError, match="3"):
        await embed_with_retry(emb, ["q"], tries=3, delay_s=25, sleep=_no_sleep)
    assert len(emb.calls) == 3


async def test_non_rate_limit_error_is_not_retried():
    emb = CountingEmbedder(fail_first=99, error=ValueError("otro"))
    with pytest.raises(ValueError, match="otro"):
        await embed_with_retry(emb, ["q"], tries=3, delay_s=25, sleep=_no_sleep)
    assert len(emb.calls) == 1


async def test_hybrid_eval_fails_loudly_when_any_case_degrades():
    index = await build_index(FIXTURES, FakeEmbedder())

    class Degrading(PrecomputedEmbedder):
        async def embed(self, texts, input_type):
            raise RuntimeError("voyage caído")

    with pytest.raises(DegradedError, match="2 de 2"):
        await evaluate_hybrid(
            index, CASES_HYBRID, CountingEmbedder(), sleep=_no_sleep, wrapper_cls=Degrading
        )
