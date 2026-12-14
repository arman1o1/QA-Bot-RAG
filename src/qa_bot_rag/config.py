"""Configuration dataclass for the PDF RAG pipeline."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RAGConfig:
    """Validated configuration for PDF ingestion, MMR retrieval, and answer generation."""

    llm_model: str = "google/flan-t5-base"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    device: str = "cpu"
    chunk_size: int = 800
    chunk_overlap: int = 50
    top_k: int = 3
    fetch_k: int = 12
    mmr_lambda: float = 0.7
    max_new_tokens: int = 256
    min_question_length: int = 5

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError(f"chunk_size must be > 0, got {self.chunk_size}.")
        if not (0 <= self.chunk_overlap < self.chunk_size):
            raise ValueError(
                f"chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size, "
                f"got {self.chunk_overlap} (chunk_size={self.chunk_size})."
            )
        if self.top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {self.top_k}.")
        if self.fetch_k < self.top_k:
            raise ValueError(f"fetch_k ({self.fetch_k}) must be >= top_k ({self.top_k}).")
        if not (0.0 <= self.mmr_lambda <= 1.0):
            raise ValueError(f"mmr_lambda must be in [0.0, 1.0], got {self.mmr_lambda}.")
        if self.max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {self.max_new_tokens}.")
        if self.min_question_length < 1:
            raise ValueError(f"min_question_length must be >= 1, got {self.min_question_length}.")
