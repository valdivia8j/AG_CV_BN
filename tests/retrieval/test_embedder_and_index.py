from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from app.retrieval.embedder import FakeEmbedder, VoyageEmbedder
from app.retrieval.index import build_index, load_index, save_index, sources_hash

FIXTURES = Path(__file__).parents[1] / "fixtures" / "knowledge"


async def test_fake_embedder_is_deterministic_and_normalized():
    emb = FakeEmbedder()
    a = await emb.embed(
        ["pipeline de datos en Python", "pipeline de datos en Python", "cocina mexicana"],
        "document",
    )
    assert a.shape == (3, 256)
    assert np.allclose(np.linalg.norm(a, axis=1), 1.0)
    assert np.allclose(a[0], a[1])
    q = await emb.embed(["pipeline Python"], "query")
    assert float(a[0] @ q[0]) > float(a[2] @ q[0])


async def test_voyage_embedder_batches_with_injected_client():
    calls = []

    class FakeClient:
        async def embed(self, texts, model, input_type):
            calls.append((len(texts), model, input_type))
            return SimpleNamespace(embeddings=[[1.0, 0.0] for _ in texts])

    emb = VoyageEmbedder("k", "voyage-4", batch_size=2, client=FakeClient())
    out = await emb.embed(["a", "b", "c"], "document")
    assert out.shape == (3, 2)
    assert calls == [(2, "voyage-4", "document"), (1, "voyage-4", "document")]


async def test_build_save_load_roundtrip(tmp_path):
    index = await build_index(FIXTURES, FakeEmbedder())
    assert index.manifest["embedding_model"] == "fake-hash-256"
    assert index.manifest["chunk_count"] == len(index.chunks) == index.vectors.shape[0]
    assert "Cliente Secreto SA" in index.private_terms
    save_index(index, tmp_path)
    loaded = load_index(tmp_path)
    assert [c.id for c in loaded.chunks] == [c.id for c in index.chunks]
    assert np.allclose(loaded.vectors, index.vectors)
    assert loaded.manifest["sources_hash"] == sources_hash(FIXTURES)


def test_sources_hash_changes_with_content(tmp_path):
    (tmp_path / "projects").mkdir()
    (tmp_path / "cv.yaml").write_text("a", encoding="utf-8")
    before = sources_hash(tmp_path)
    (tmp_path / "cv.yaml").write_text("b", encoding="utf-8")
    assert sources_hash(tmp_path) != before


async def test_build_index_rejects_invalid_knowledge(tmp_path):
    (tmp_path / "projects").mkdir()
    (tmp_path / "cv.yaml").write_text(
        (FIXTURES / "cv.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (tmp_path / "projects" / "x.md").write_text(
        "---\nid: x\ntitle: X\nrole_ref: no-existe\nperiod: p\n---\n\n## Problema\nTexto.\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="no-existe"):
        await build_index(tmp_path, FakeEmbedder())


async def test_fake_embedder_pins_sha256_bucket():
    # sha256("python") % 256 == 225: fallaría si se cambiara a hash() de Python (no determinista).
    vec = (await FakeEmbedder().embed(["python"], "document"))[0]
    assert int(np.argmax(vec)) == 225 and float(vec[225]) == 1.0


async def test_voyage_embedder_empty_input_skips_api():
    class Boom:
        async def embed(self, *a, **k):
            raise AssertionError("no debe llamarse")

    out = await VoyageEmbedder("k", "voyage-4", client=Boom()).embed([], "query")
    assert out.shape == (0, 0) and out.dtype == np.float32


async def test_voyage_embedder_validates_response_shape():
    class Short:
        async def embed(self, texts, model, input_type):
            return SimpleNamespace(embeddings=[[1.0, 0.0]])

    class Ragged:
        async def embed(self, texts, model, input_type):
            return SimpleNamespace(embeddings=[[1.0, 0.0], [1.0]])

    with pytest.raises(ValueError, match="vectores"):
        await VoyageEmbedder("k", "m", client=Short()).embed(["a", "b"], "document")
    with pytest.raises(ValueError, match="dimensi"):
        await VoyageEmbedder("k", "m", client=Ragged()).embed(["a", "b"], "document")


async def test_build_index_rejects_duplicate_ids(tmp_path, monkeypatch):
    from app.retrieval import index as index_mod

    chunk = index_mod.Chunk("a", "profile", "s", "t", "x")
    monkeypatch.setattr(index_mod, "build_chunks", lambda kb: [chunk, chunk])
    with pytest.raises(ValueError, match="duplicad"):
        await build_index(FIXTURES, FakeEmbedder())


async def test_save_index_is_atomic_and_manifest_last(tmp_path, monkeypatch):
    import os

    from app.retrieval import index as index_mod

    index = await build_index(FIXTURES, FakeEmbedder())
    replaced: list[str] = []
    real_replace = os.replace
    monkeypatch.setattr(
        index_mod.os, "replace", lambda a, b: (replaced.append(Path(b).name), real_replace(a, b))
    )
    save_index(index, tmp_path)
    assert replaced[-1] == "manifest.json"
    assert sorted(replaced) == sorted(
        ["vectors.npy", "chunks.json", "private_terms.json", "manifest.json"]
    )
    assert not list(tmp_path.glob("*.tmp"))
    assert load_index(tmp_path).manifest == index.manifest


async def _saved(tmp_path):
    index = await build_index(FIXTURES, FakeEmbedder())
    save_index(index, tmp_path)
    return index


def _rewrite_manifest(tmp_path, **changes):
    import json

    path = tmp_path / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8")) | changes
    path.write_text(json.dumps(manifest), encoding="utf-8")


async def test_load_index_rejects_corruption(tmp_path):
    import json

    index = await _saved(tmp_path)
    n, dim = index.vectors.shape

    _rewrite_manifest(tmp_path, chunk_count=n + 1)
    with pytest.raises(ValueError, match="chunk_count"):
        load_index(tmp_path)
    _rewrite_manifest(tmp_path, chunk_count=n, dim=dim + 1)
    with pytest.raises(ValueError, match="dim"):
        load_index(tmp_path)
    _rewrite_manifest(tmp_path, dim=dim)

    np.save(tmp_path / "vectors.npy", index.vectors.astype(np.float64))
    with pytest.raises(ValueError, match="float32"):
        load_index(tmp_path)
    np.save(tmp_path / "vectors.npy", index.vectors.reshape(-1))
    with pytest.raises(ValueError, match="2D"):
        load_index(tmp_path)
    np.save(tmp_path / "vectors.npy", index.vectors * 2)
    with pytest.raises(ValueError, match="norma"):
        load_index(tmp_path)
    np.save(tmp_path / "vectors.npy", index.vectors[:-1])
    with pytest.raises(ValueError, match="no coincide"):
        load_index(tmp_path)
    np.save(tmp_path / "vectors.npy", index.vectors)

    chunks = json.loads((tmp_path / "chunks.json").read_text(encoding="utf-8"))
    chunks[1]["id"] = chunks[0]["id"]
    (tmp_path / "chunks.json").write_text(json.dumps(chunks), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicad"):
        load_index(tmp_path)
