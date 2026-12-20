"""Embedding providers. Every provider returns one unit-length row per text."""

import hashlib
from collections.abc import Sequence
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from openai import OpenAI

from app.services.text import search_terms

Vectors = NDArray[np.float32]


class Embedder(Protocol):
    @property
    def name(self) -> str:
        """Identifies the model, so an index is never queried with a different one."""
        ...

    def embed(self, texts: Sequence[str]) -> Vectors: ...


def _unit_rows(vectors: Vectors) -> Vectors:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.asarray(vectors / np.where(norms == 0, 1, norms), dtype=np.float32)


class HashEmbedder:
    """Offline stand-in for tests. It only knows word overlap, not meaning."""

    def __init__(self, dimensions: int = 512) -> None:
        self._dimensions = dimensions

    @property
    def name(self) -> str:
        return f"mock-hash-{self._dimensions}"

    def embed(self, texts: Sequence[str]) -> Vectors:
        vectors = np.zeros((len(texts), self._dimensions), dtype=np.float32)
        for row, text in enumerate(texts):
            for term in search_terms(text):
                digest = hashlib.blake2b(term.encode(), digest_size=8).digest()
                value = int.from_bytes(digest, "big")
                vectors[row, (value >> 1) % self._dimensions] += 1.0 if value & 1 else -1.0
        return _unit_rows(vectors)


class OpenAIEmbedder:
    """Embeddings from OpenAI, or from any service with an OpenAI-compatible endpoint."""

    def __init__(self, client: OpenAI, model: str, batch_size: int = 128) -> None:
        self._client = client
        self._model = model
        self._batch_size = batch_size

    @property
    def name(self) -> str:
        return self._model

    def embed(self, texts: Sequence[str]) -> Vectors:
        if not texts:
            raise ValueError("No texts to embed")
        rows: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = list(texts[start : start + self._batch_size])
            response = self._client.embeddings.create(model=self._model, input=batch)
            rows.extend(item.embedding for item in sorted(response.data, key=lambda d: d.index))
        if len(rows) != len(texts):
            raise RuntimeError(f"Expected {len(texts)} embeddings but received {len(rows)}")
        return _unit_rows(np.asarray(rows, dtype=np.float32))
