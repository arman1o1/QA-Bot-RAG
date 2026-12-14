"""Tests for qa_bot_rag.pipeline, qa_bot_rag.ui callbacks, and qa_bot_rag.cli."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.typing import NDArray

from qa_bot_rag import __version__
from qa_bot_rag.cli import build_parser
from qa_bot_rag.config import RAGConfig
from qa_bot_rag.pipeline import RAGPipeline
from qa_bot_rag.ui import handle_ask_question, handle_process_pdf
from tests.test_chunker import _write_sample_pdf


class _KeywordEmbedder:
    """Deterministic lightweight embedder for offline testing."""

    VOCAB = ("python", "rust", "revenue", "margin", "mars", "jupiter")

    def _encode_one(self, text: str) -> NDArray[np.float32]:
        lower = text.lower()
        vec = np.array([float(lower.count(word)) for word in self.VOCAB], dtype=np.float32)
        if float(np.linalg.norm(vec)) == 0.0:
            vec[0] = 1e-3
        return vec

    def embed_documents(self, texts: Sequence[str]) -> NDArray[np.float32]:
        return np.vstack([self._encode_one(t) for t in texts])

    def embed_query(self, text: str) -> NDArray[np.float32]:
        return self._encode_one(text)


class _EchoContextGenerator:
    """Deterministic generator that records the prompt and echoes the first context line."""

    def __init__(self) -> None:
        self.last_prompt: str = ""

    def generate(self, prompt: str) -> str:
        self.last_prompt = prompt
        marker = "Context:\n"
        start = prompt.index(marker) + len(marker)
        end = prompt.index("\n\nQuestion:")
        context = prompt[start:end].strip()
        return f"Grounded answer from: {context.splitlines()[0]}"


def test_per_session_isolation_prevents_cross_pdf_leakage(tmp_path: Path) -> None:
    """Regression test: uploading PDF B must never return chunks from PDF A."""
    pdf_a = _write_sample_pdf(tmp_path / "planets.pdf", ["Mars is the fourth planet."])
    pdf_b = _write_sample_pdf(tmp_path / "finance.pdf", ["Revenue grew sharply in Q4."])

    gen = _EchoContextGenerator()
    pipeline = RAGPipeline(
        config=RAGConfig(top_k=1, fetch_k=2),
        embedder=_KeywordEmbedder(),
        generator=gen,
    )

    session_a = pipeline.build_session(str(pdf_a))
    session_b = pipeline.build_session(SimpleNamespace(name=str(pdf_b)))

    resp_a = session_a.ask("Tell me about Mars")
    resp_b = session_b.ask("What happened to revenue?")

    assert "Mars" in resp_a.answer
    assert resp_a.sources == ("planets.pdf (Page 1)",)
    assert "Revenue" in resp_b.answer
    assert "Mars" not in resp_b.answer
    assert resp_b.sources == ("finance.pdf (Page 1)",)


def test_ui_callbacks_handle_errors_and_happy_path(tmp_path: Path) -> None:
    pdf = _write_sample_pdf(tmp_path / "guide.pdf", ["Python is a great language for RAG."])
    empty_pdf = _write_sample_pdf(tmp_path / "empty.pdf", [""])

    pipeline = RAGPipeline(
        config=RAGConfig(top_k=1, fetch_k=2),
        embedder=_KeywordEmbedder(),
        generator=_EchoContextGenerator(),
    )

    session_none, msg_none = handle_process_pdf(None, pipeline)
    assert session_none is None
    assert "No PDF uploaded" in msg_none

    session_empty, msg_empty = handle_process_pdf(str(empty_pdf), pipeline)
    assert session_empty is None
    assert "No extractable text" in msg_empty

    assert "Upload and process" in handle_ask_question("What is Python?", None)

    session, status = handle_process_pdf(str(pdf), pipeline)
    assert session is not None
    assert "guide.pdf" in status
    assert "more specific" in handle_ask_question("hi", session)

    answer = handle_ask_question("What is Python used for?", session)
    assert "Python is a great language for RAG." in answer
    assert "guide.pdf (Page 1)" in answer
    assert str(tmp_path) not in answer


def test_citations_sort_pages_numerically(tmp_path: Path) -> None:
    """Page 2 must precede Page 10 rather than sorting lexicographically."""
    pages = [""] * 10
    pages[1] = "Python powers data pipelines."
    pages[9] = "Python powers retrieval indexing."
    pdf = _write_sample_pdf(tmp_path / "report.pdf", pages)

    pipeline = RAGPipeline(
        config=RAGConfig(top_k=2, fetch_k=2),
        embedder=_KeywordEmbedder(),
        generator=_EchoContextGenerator(),
    )
    session = pipeline.build_session(pdf)
    resp = session.ask("How is Python used?")

    assert resp.sources == ("report.pdf (Page 2)", "report.pdf (Page 10)")


def test_cli_parser_defaults_and_version(capsys: pytest.CaptureFixture[str]) -> None:
    parser = build_parser()
    args = parser.parse_args([])
    assert args.host == "127.0.0.1"
    assert args.port == 7860
    assert args.llm_model == "google/flan-t5-base"

    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["--version"])
    assert exc_info.value.code == 0
    assert __version__ in capsys.readouterr().out
