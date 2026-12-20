"""Hybrid retrieval: BM25 and dense search, fused by reciprocal rank, with a confidence gate."""

import hashlib
import math
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import numpy as np
from numpy.typing import NDArray
from rank_bm25 import BM25Okapi
from sqlalchemy import create_engine, select

from app.schemas.corpus import Chunk, RetrievalResult, RetrievedChunk
from app.services.embeddings import Embedder, Vectors
from app.services.ingestion import (
    BM25_FILE,
    CHUNKS_FILE,
    DATABASE_FILE,
    EMBEDDINGS_FILE,
    build_info_table,
)
from app.services.text import search_terms

RRF_K = 60
CANDIDATES = 20
TOP_K = 6


class CorpusIndexError(Exception):
    """The index is missing, damaged or was built with another embedding model."""


@dataclass(frozen=True)
class CorpusIndex:
    """The index files, loaded and checked."""

    chunks: list[Chunk]
    vectors: Vectors
    bm25: BM25Okapi
    embedding_model: str

    @classmethod
    def load(cls, directory: Path) -> Self:
        database = directory / DATABASE_FILE
        if not database.exists():
            raise CorpusIndexError(f"No index in {directory}. Run the ingestion command first.")
        engine = create_engine(f"sqlite:///{database}")
        try:
            with engine.connect() as connection:
                rows = connection.execute(select(build_info_table.c.key, build_info_table.c.value))
                info = {row.key: row.value for row in rows}
        finally:
            engine.dispose()

        files: dict[str, bytes] = {}
        for name in (CHUNKS_FILE, EMBEDDINGS_FILE, BM25_FILE):
            path = directory / name
            files[name] = path.read_bytes() if path.exists() else b""
            if hashlib.sha256(files[name]).hexdigest() != info.get(f"sha256:{name}"):
                raise CorpusIndexError(f"{path} is missing or damaged. Run ingestion again.")

        chunks = [Chunk.model_validate_json(line) for line in files[CHUNKS_FILE].splitlines()]
        # Safe to unpickle: the hash above shows it is the file our own ingestion wrote.
        bm25 = pickle.loads(files[BM25_FILE])  # noqa: S301
        vectors = np.load(directory / EMBEDDINGS_FILE, allow_pickle=False)
        if not len(chunks) == len(vectors) == bm25.corpus_size:
            raise CorpusIndexError(f"The index files in {directory} do not match each other")
        return cls(chunks, vectors, bm25, info["embedding_model"])


def _top(scores: NDArray[np.float64], limit: int) -> list[int]:
    """Return positions from best to worst. Ties keep corpus order, so results are stable."""
    return [int(i) for i in np.argsort(-scores, kind="stable")[:limit]]


class HybridRetriever:
    def __init__(
        self,
        index: CorpusIndex,
        embedder: Embedder,
        *,
        min_dense_score: float,
        min_lexical_coverage: float,
    ) -> None:
        if embedder.name != index.embedding_model:
            raise CorpusIndexError(
                f"The index was built with {index.embedding_model!r} but queries would use "
                f"{embedder.name!r}. Run ingestion again."
            )
        self._index = index
        self._embedder = embedder
        self._min_dense_score = min_dense_score
        self._min_lexical_coverage = min_lexical_coverage

    def search(self, query: str, top_k: int = TOP_K) -> RetrievalResult:
        """Return the best chunks, and whether they are too weak a match to answer from."""
        if not query.strip():
            raise ValueError("The query is empty")
        terms = search_terms(query)
        dense = (self._index.vectors @ self._embedder.embed([query])[0]).astype(np.float64)
        sparse = np.asarray(self._index.bm25.get_scores(terms), dtype=np.float64)

        fused: dict[int, float] = {}
        # A BM25 score of zero means no shared words, so it must not earn a rank.
        sparse_ranking = [i for i in _top(sparse, CANDIDATES) if sparse[i] > 0]
        for ranking in (sparse_ranking, _top(dense, CANDIDATES)):
            for rank, position in enumerate(ranking, start=1):
                fused[position] = fused.get(position, 0.0) + 1 / (RRF_K + rank)
        best = sorted(fused, key=lambda position: (-fused[position], position))[:top_k]

        max_dense = float(dense.max())
        coverage = self._lexical_coverage(terms)
        return RetrievalResult(
            chunks=[
                RetrievedChunk(
                    chunk=self._index.chunks[position],
                    rrf_score=fused[position],
                    dense_score=float(dense[position]),
                    bm25_score=float(sparse[position]),
                )
                for position in best
            ],
            max_dense_score=max_dense,
            max_bm25_score=float(sparse.max()),
            lexical_coverage=coverage,
            low_retrieval_confidence=(
                max_dense < self._min_dense_score and coverage < self._min_lexical_coverage
            ),
        )

    def _lexical_coverage(self, terms: list[str]) -> float:
        """Share of the query's informative words that one chunk contains, from 0 to 1.

        Raw BM25 scores have no fixed scale, so they cannot be compared with a threshold.
        Rare words weigh more, and words the corpus has never seen weigh the most, so a
        question about an unknown topic scores low even if it shares everyday words. Numbers
        are ignored, because a patient's age says nothing about the topic.
        """
        bm25 = self._index.bm25
        size = bm25.corpus_size
        weights = {}
        for term in {term for term in terms if not term[0].isdigit()}:
            found_in = sum(term in frequencies for frequencies in bm25.doc_freqs)
            weights[term] = math.log(1 + (size - found_in + 0.5) / (found_in + 0.5))
        total = sum(weights.values())
        if total == 0:
            return 0.0
        return max(
            sum(weight for term, weight in weights.items() if term in frequencies) / total
            for frequencies in bm25.doc_freqs
        )
