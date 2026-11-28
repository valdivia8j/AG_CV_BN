"""Índice en archivos (vectors.npy + chunks.json + manifest.json + private_terms.json)."""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

from app.knowledge.loader import load_knowledge, validate_knowledge
from app.retrieval.chunking import Chunk, build_chunks
from app.retrieval.embedder import Embedder


def _check_unique_ids(chunks: list[Chunk], where: str) -> None:
    dups = sorted(i for i, n in Counter(c.id for c in chunks).items() if n > 1)
    if dups:
        raise ValueError(f"{where}: ids de chunk duplicados: {', '.join(dups)}")


@dataclass
class Index:
    chunks: list[Chunk]
    vectors: np.ndarray
    manifest: dict[str, Any]
    private_terms: list[str]


def sources_hash(knowledge_dir: Path) -> str:
    digest = hashlib.sha256()
    files = [knowledge_dir / "cv.yaml", *sorted((knowledge_dir / "projects").glob("*.md"))]
    for path in files:
        if path.exists() and not path.name.startswith("_"):
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


async def build_index(knowledge_dir: Path, embedder: Embedder) -> Index:
    kb = load_knowledge(knowledge_dir)
    errors = validate_knowledge(kb)
    if errors:
        raise ValueError("Base de conocimiento inválida:\n" + "\n".join(errors))
    chunks = build_chunks(kb)
    _check_unique_ids(chunks, "Base de conocimiento")
    vectors = await embedder.embed([c.embed_text() for c in chunks], "document")
    sections: dict[str, int] = {}
    for chunk in chunks:
        sections[chunk.section] = sections.get(chunk.section, 0) + 1
    manifest = {
        "embedding_model": embedder.model,
        "dim": int(vectors.shape[1]),
        "chunk_count": len(chunks),
        "sections": sections,
        "sources_hash": sources_hash(knowledge_dir),
        "built_at": datetime.now(UTC).isoformat(),
    }
    return Index(chunks=chunks, vectors=vectors, manifest=manifest, private_terms=kb.private_terms)


def _write_atomic(path: Path, write: Callable[[BinaryIO], object]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as fh:
        write(fh)
    os.replace(tmp, path)


def save_index(index: Index, out_dir: Path) -> None:
    """Escribe cada archivo de forma atómica; el manifest va al final (marca índice completo)."""
    out_dir.mkdir(parents=True, exist_ok=True)

    def text(content: str) -> Callable[[BinaryIO], object]:
        return lambda fh: fh.write(content.encode("utf-8"))

    _write_atomic(out_dir / "vectors.npy", lambda fh: np.save(fh, index.vectors))
    _write_atomic(
        out_dir / "chunks.json",
        text(json.dumps([asdict(c) for c in index.chunks], ensure_ascii=False, indent=1)),
    )
    _write_atomic(
        out_dir / "private_terms.json", text(json.dumps(index.private_terms, ensure_ascii=False))
    )
    _write_atomic(out_dir / "manifest.json", text(json.dumps(index.manifest, indent=2)))


def load_index(directory: Path) -> Index:
    chunks = [
        Chunk(**c) for c in json.loads((directory / "chunks.json").read_text(encoding="utf-8"))
    ]
    vectors = np.load(directory / "vectors.npy")
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    private_terms = json.loads((directory / "private_terms.json").read_text(encoding="utf-8"))
    if vectors.ndim != 2:
        raise ValueError(f"Índice corrupto: vectors.npy debe ser 2D (ndim={vectors.ndim})")
    if vectors.dtype != np.float32:
        raise ValueError(f"Índice corrupto: vectors.npy debe ser float32 (es {vectors.dtype})")
    if len(chunks) != vectors.shape[0]:
        raise ValueError("Índice corrupto: el número de chunks no coincide con el de vectores")
    if manifest.get("chunk_count") != len(chunks):
        raise ValueError("Índice corrupto: manifest.chunk_count no coincide con los chunks")
    if manifest.get("dim") != vectors.shape[1]:
        raise ValueError("Índice corrupto: manifest.dim no coincide con los vectores")
    _check_unique_ids(chunks, "Índice corrupto")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-3):
        raise ValueError("Índice corrupto: hay vectores cuya norma no es 1")
    return Index(chunks=chunks, vectors=vectors, manifest=manifest, private_terms=private_terms)
