"""Per-session in-memory NumPy vector index with Maximal Marginal Relevance (MMR)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from qa_bot_rag.chunker import DocumentChunk


class Embedder(Protocol):
    """Protocol for dense text embedding models."""

    def embed_documents(self, texts: Sequence[str]) -> NDArray[np.float32]:
        """Embed a sequence of document texts into an ``(N, D)`` float32 matrix."""

    def embed_query(self, text: str) -> NDArray[np.float32]:
        """Embed a single query string into a ``(D,)`` float32 vector."""


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    """Single retrieved chunk paired with its cosine similarity to the query."""

    chunk: DocumentChunk
    score: float


def _l2_normalize_rows(matrix: NDArray[np.float32]) -> NDArray[np.float32]:
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    return np.asarray(arr / safe_norms, dtype=np.float32)


def _l2_normalize_vec(vec: NDArray[np.float32]) -> NDArray[np.float32]:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        return np.asarray(arr / norm, dtype=np.float32)
    return arr


class VectorIndex:
    """Isolated, immutable in-memory vector index for a single uploaded PDF."""

    def __init__(
        self,
        chunks: Sequence[DocumentChunk],
        embeddings: NDArray[np.float32],
    ) -> None:
        if not chunks:
            raise ValueError("Cannot build a VectorIndex from an empty chunk list.")
        norm_matrix = _l2_normalize_rows(embeddings)
        if norm_matrix.shape[0] != len(chunks):
            raise ValueError(
                f"Embedding row count ({norm_matrix.shape[0]}) does not match "
                f"chunk count ({len(chunks)})."
            )
        self._chunks = tuple(chunks)
        self._embeddings = norm_matrix

    @property
    def chunks(self) -> tuple[DocumentChunk, ...]:
        return self._chunks

    def __len__(self) -> int:
        return len(self._chunks)

    @classmethod
    def from_chunks(cls, chunks: Sequence[DocumentChunk], embedder: Embedder) -> VectorIndex:
        """Embed ``chunks`` and return a fresh, isolated ``VectorIndex``."""
        texts = [c.text for c in chunks]
        matrix = embedder.embed_documents(texts)
        return cls(chunks=chunks, embeddings=matrix)

    def search_mmr(
        self,
        query_vector: NDArray[np.float32],
        *,
        k: int = 3,
        fetch_k: int = 12,
        lambda_mult: float = 0.7,
    ) -> list[RetrievalResult]:
        """Select up to ``k`` diverse, relevant chunks using Maximal Marginal Relevance."""
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}.")
        if not (0.0 <= lambda_mult <= 1.0):
            raise ValueError(f"lambda_mult must be in [0.0, 1.0], got {lambda_mult}.")

        q_vec = _l2_normalize_vec(query_vector)
        query_sims = self._embeddings @ q_vec

        pool_size = min(max(fetch_k, k), len(self._chunks))
        # Candidate indices ordered by descending query similarity
        candidate_indices = [int(i) for i in np.argsort(-query_sims, kind="stable")[:pool_size]]
        target_k = min(k, len(candidate_indices))

        selected: list[int] = [candidate_indices[0]]
        remaining = candidate_indices[1:]

        while len(selected) < target_k and remaining:
            selected_matrix = self._embeddings[selected]
            best_idx = remaining[0]
            best_mmr = float("-inf")

            for idx in remaining:
                relevance = float(query_sims[idx])
                redundancy = float(np.max(selected_matrix @ self._embeddings[idx]))
                mmr_score = lambda_mult * relevance - (1.0 - lambda_mult) * redundancy
                if mmr_score > best_mmr:
                    best_mmr = mmr_score
                    best_idx = idx

            selected.append(best_idx)
            remaining.remove(best_idx)

        return [
            RetrievalResult(chunk=self._chunks[idx], score=float(query_sims[idx]))
            for idx in selected
        ]
