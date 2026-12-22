"""Embedding providers. Every provider returns one unit-length row per text."""

import hashlib
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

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


class TextEmbeddingModel(Protocol):
    """The part of ``fastembed.TextEmbedding`` that is used here."""

    def embed(self, documents: list[str], batch_size: int = ...) -> Iterable[NDArray[Any]]: ...


class LocalEmbedder:
    """Embeddings computed on this machine by a small ONNX model, so no text leaves it."""

    def __init__(self, model: TextEmbeddingModel, name: str, batch_size: int = 64) -> None:
        self._model = model
        self._name = name
        self._batch_size = batch_size

    @property
    def name(self) -> str:
        return self._name

    def embed(self, texts: Sequence[str]) -> Vectors:
        if not texts:
            raise ValueError("No texts to embed")
        rows = list(self._model.embed(list(texts), batch_size=self._batch_size))
        if len(rows) != len(texts):
            raise RuntimeError(f"Expected {len(texts)} embeddings but received {len(rows)}")
        return _unit_rows(np.asarray(rows, dtype=np.float32))


def load_local_embedder(model_name: str, cache_dir: Path) -> LocalEmbedder:
    """Load a fastembed model, downloading it into ``cache_dir`` the first time."""
    from fastembed import TextEmbedding  # imported here so tests never load ONNX Runtime

    model = TextEmbedding(model_name=model_name, cache_dir=str(cache_dir))
    return LocalEmbedder(model, model_name)
