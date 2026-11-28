"""Embeddings: Voyage AI en producción, FakeEmbedder determinista para tests y CI."""

from __future__ import annotations

import hashlib
from typing import Any, Literal, Protocol

import numpy as np

from app.retrieval.text import tokenize

InputType = Literal["document", "query"]


def normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


class Embedder(Protocol):
    model: str

    async def embed(self, texts: list[str], input_type: InputType) -> np.ndarray: ...


class VoyageEmbedder:
    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        timeout_s: float = 3.0,
        batch_size: int = 64,
        client: Any = None,
    ) -> None:
        self.model = model
        self.batch_size = batch_size
        if client is None:
            import voyageai

            client = voyageai.AsyncClient(api_key=api_key, max_retries=1, timeout=timeout_s)
        self._client = client

    async def aclose(self) -> None:
        for method in ("aclose", "close"):
            closer = getattr(self._client, method, None)
            if callable(closer):
                result = closer()
                if hasattr(result, "__await__"):
                    await result
                return

    async def embed(self, texts: list[str], input_type: InputType) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            result = await self._client.embed(batch, model=self.model, input_type=input_type)
            vectors.extend(result.embeddings)
        if len(vectors) != len(texts):
            raise ValueError(f"Voyage devolvió {len(vectors)} vectores para {len(texts)} textos")
        if len({len(v) for v in vectors}) != 1:
            raise ValueError("Voyage devolvió vectores con dimensiones distintas")
        return normalize(np.asarray(vectors, dtype=np.float32))


class FakeEmbedder:
    """Bolsa de palabras con hashing: determinista, sin red, con similitud léxica real."""

    model = "fake-hash-256"

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    async def embed(self, texts: list[str], input_type: InputType) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in tokenize(text):
                bucket = int(hashlib.sha256(token.encode()).hexdigest(), 16) % self.dim
                matrix[row, bucket] += 1.0
        return normalize(matrix)
