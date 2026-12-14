"""Core RAG pipeline, strict grounding prompt, and isolated per-PDF QA sessions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from qa_bot_rag.chunker import load_pdf_chunks
from qa_bot_rag.config import RAGConfig
from qa_bot_rag.models import get_default_embedder, get_default_generator
from qa_bot_rag.retriever import Embedder, RetrievalResult, VectorIndex

PROMPT_TEMPLATE = (
    "Answer the question using ONLY the context below.\n"
    'If the answer cannot be found in the context, say "I don\'t know."\n\n'
    "Context:\n"
    "{context}\n\n"
    "Question:\n"
    "{question}\n\n"
    "Answer:\n"
)


class Generator(Protocol):
    """Protocol for text generation models."""

    def generate(self, prompt: str) -> str:
        """Generate an answer string from a formatted RAG prompt."""


@dataclass(frozen=True, slots=True)
class QAResponse:
    """Structured answer with deduplicated citations and retrieved chunks."""

    answer: str
    sources: tuple[str, ...]
    chunks: tuple[RetrievalResult, ...]

    def format_text(self) -> str:
        """Format answer and source citations for display."""
        if not self.sources:
            return self.answer
        sources_text = "\n".join(self.sources)
        return f"{self.answer}\n\nSources:\n{sources_text}"


def build_prompt(
    question: str, retrieved: tuple[RetrievalResult, ...] | list[RetrievalResult]
) -> str:
    """Construct the grounded prompt from retrieved chunks and the user question."""
    context = "\n\n".join(item.chunk.text for item in retrieved)
    return PROMPT_TEMPLATE.format(context=context, question=question.strip())


class PDFQASession:
    """Isolated QA session bound to a single uploaded PDF's in-memory ``VectorIndex``."""

    def __init__(
        self,
        *,
        source_name: str,
        index: VectorIndex,
        embedder: Embedder,
        generator: Generator,
        config: RAGConfig,
    ) -> None:
        self.source_name = source_name
        self.index = index
        self._embedder = embedder
        self._generator = generator
        self.config = config

    @property
    def num_chunks(self) -> int:
        return len(self.index)

    def ask(self, question: str) -> QAResponse:
        """Retrieve relevant chunks via MMR and generate a grounded answer."""
        cleaned_q = question.strip()
        if len(cleaned_q) < self.config.min_question_length:
            raise ValueError(
                f"Question must be at least {self.config.min_question_length} characters long."
            )

        query_vec = self._embedder.embed_query(cleaned_q)
        retrieved = self.index.search_mmr(
            query_vec,
            k=self.config.top_k,
            fetch_k=self.config.fetch_k,
            lambda_mult=self.config.mmr_lambda,
        )
        prompt = build_prompt(cleaned_q, retrieved)
        answer = self._generator.generate(prompt).strip() or "I don't know."
        unique_sources = {
            (item.chunk.source, item.chunk.page): item.chunk.citation for item in retrieved
        }
        sources = tuple(unique_sources[key] for key in sorted(unique_sources))
        return QAResponse(answer=answer, sources=sources, chunks=tuple(retrieved))


class RAGPipeline:
    """High-level coordinator that lazily loads models and creates isolated PDF QA sessions."""

    def __init__(
        self,
        config: RAGConfig | None = None,
        *,
        embedder: Embedder | None = None,
        generator: Generator | None = None,
    ) -> None:
        self.config = config or RAGConfig()
        self._embedder = embedder
        self._generator = generator

    def _get_embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = get_default_embedder(
                self.config.embedding_model,
                self.config.device,
            )
        return self._embedder

    def _get_generator(self) -> Generator:
        if self._generator is None:
            self._generator = get_default_generator(
                self.config.llm_model,
                self.config.max_new_tokens,
                self.config.device,
            )
        return self._generator

    def build_session(self, file_input: str | Path | object) -> PDFQASession:
        """Load a PDF, chunk it, embed it, and return an isolated ``PDFQASession``."""
        chunks = load_pdf_chunks(
            file_input,
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )
        embedder = self._get_embedder()
        generator = self._get_generator()
        index = VectorIndex.from_chunks(chunks, embedder)
        return PDFQASession(
            source_name=chunks[0].source,
            index=index,
            embedder=embedder,
            generator=generator,
            config=self.config,
        )
