"""Tests for qa_bot_rag.retriever (NumPy cosine + MMR VectorIndex)."""

from __future__ import annotations

import numpy as np
import pytest

from qa_bot_rag.chunker import DocumentChunk
from qa_bot_rag.retriever import VectorIndex


def _chunk(idx: int, text: str) -> DocumentChunk:
    return DocumentChunk(text=text, source="doc.pdf", page=idx + 1, chunk_index=idx)


def test_mmr_prefers_diverse_chunk_over_near_duplicate() -> None:
    chunks = [
        _chunk(0, "primary answer"),
        _chunk(1, "near duplicate of primary"),
        _chunk(2, "diverse relevant angle"),
    ]
    # Chunk 0 & 1 are almost identical; Chunk 2 is relevant along a second orthogonal axis
    embeddings = np.array(
        [
            [0.98, 0.20, 0.0],
            [0.97, 0.24, 0.0],
            [0.75, 0.0, 0.66],
        ],
        dtype=np.float32,
    )
    index = VectorIndex(chunks, embeddings)
    query = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    # With lambda_mult=0.5, MMR penalizes the near-duplicate (1) and picks diverse chunk (2)
    results = index.search_mmr(query, k=2, fetch_k=3, lambda_mult=0.5)
    picked = [r.chunk.chunk_index for r in results]
    assert picked == [0, 2]

    # Pure similarity (lambda_mult=1.0) picks top-2 by relevance regardless of redundancy
    pure_sim = index.search_mmr(query, k=2, fetch_k=3, lambda_mult=1.0)
    assert [r.chunk.chunk_index for r in pure_sim] == [0, 1]


def test_vector_index_handles_k_larger_than_index_and_validation() -> None:
    chunks = [_chunk(0, "only chunk")]
    index = VectorIndex(chunks, np.array([[1.0, 0.0]], dtype=np.float32))

    res = index.search_mmr(np.array([1.0, 0.0], dtype=np.float32), k=5)
    assert len(res) == 1
    assert res[0].chunk.text == "only chunk"

    with pytest.raises(ValueError, match="empty chunk list"):
        VectorIndex([], np.zeros((0, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="does not match"):
        VectorIndex(chunks, np.zeros((2, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="k must be"):
        index.search_mmr(np.array([1.0, 0.0], dtype=np.float32), k=0)
    with pytest.raises(ValueError, match="lambda_mult"):
        index.search_mmr(np.array([1.0, 0.0], dtype=np.float32), lambda_mult=-0.1)
