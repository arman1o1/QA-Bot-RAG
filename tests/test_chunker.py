"""Tests for qa_bot_rag.config and qa_bot_rag.chunker."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from qa_bot_rag.chunker import load_pdf_chunks, recursive_split_text, resolve_pdf_path
from qa_bot_rag.config import RAGConfig


def _write_sample_pdf(path: Path, pages: list[str]) -> Path:
    """Create a real valid multi-page PDF with extractable text using pure pypdf."""
    writer = PdfWriter()
    for text in pages:
        page = writer.add_blank_page(width=612, height=792)
        if text:
            font_dict = DictionaryObject(
                {
                    NameObject("/Type"): NameObject("/Font"),
                    NameObject("/Subtype"): NameObject("/Type1"),
                    NameObject("/BaseFont"): NameObject("/Helvetica"),
                }
            )
            font_ref = writer._add_object(font_dict)
            page[NameObject("/Resources")] = DictionaryObject(
                {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
            )
            escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            stream = DecodedStreamObject()
            stream.set_data(f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode())
            stream_ref = writer._add_object(stream)
            page[NameObject("/Contents")] = stream_ref
    with path.open("wb") as f:
        writer.write(f)
    return path


class TestRAGConfig:
    def test_defaults_valid(self) -> None:
        cfg = RAGConfig()
        assert cfg.chunk_size == 800
        assert cfg.top_k == 3

    def test_invalid_configs_raise(self) -> None:
        with pytest.raises(ValueError, match="chunk_size"):
            RAGConfig(chunk_size=0)
        with pytest.raises(ValueError, match="chunk_overlap"):
            RAGConfig(chunk_size=100, chunk_overlap=100)
        with pytest.raises(ValueError, match="top_k"):
            RAGConfig(top_k=0)
        with pytest.raises(ValueError, match="fetch_k"):
            RAGConfig(top_k=5, fetch_k=3)
        with pytest.raises(ValueError, match="mmr_lambda"):
            RAGConfig(mmr_lambda=1.5)
        with pytest.raises(ValueError, match="max_new_tokens"):
            RAGConfig(max_new_tokens=0)
        with pytest.raises(ValueError, match="min_question_length"):
            RAGConfig(min_question_length=0)


class TestResolvePdfPath:
    def test_accepts_str_path_and_file_like(self, tmp_path: Path) -> None:
        pdf = _write_sample_pdf(tmp_path / "sample.pdf", ["Hello world"])
        assert resolve_pdf_path(str(pdf)) == pdf
        assert resolve_pdf_path(pdf) == pdf
        assert resolve_pdf_path(SimpleNamespace(name=str(pdf))) == pdf

    def test_rejects_none_missing_and_bad_type(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="No PDF"):
            resolve_pdf_path(None)
        with pytest.raises(ValueError, match="PDF file path is empty"):
            resolve_pdf_path("")
        with pytest.raises(ValueError, match="PDF file path is empty"):
            resolve_pdf_path("   ")
        with pytest.raises(ValueError, match="PDF file path is empty"):
            resolve_pdf_path(SimpleNamespace(name="   "))
        with pytest.raises(FileNotFoundError):
            resolve_pdf_path(tmp_path / "missing.pdf")
        with pytest.raises(TypeError, match="Unsupported PDF input"):
            resolve_pdf_path(12345)


class TestRecursiveSplitText:
    def test_short_and_empty(self) -> None:
        assert recursive_split_text("   ") == []
        assert recursive_split_text("Short paragraph.", chunk_size=100) == ["Short paragraph."]

    def test_splits_with_overlap_and_bounds(self) -> None:
        text = "alpha beta gamma delta\n\nepsilon zeta eta theta\n\niota kappa lambda mu"
        chunks = recursive_split_text(text, chunk_size=30, chunk_overlap=5)
        assert len(chunks) >= 3
        assert all(len(c) <= 30 for c in chunks)

    def test_character_fallback_for_long_token(self) -> None:
        chunks = recursive_split_text("a" * 50, chunk_size=20, chunk_overlap=5)
        assert len(chunks) >= 3
        assert all(len(c) <= 20 for c in chunks)


class TestLoadPdfChunks:
    def test_extracts_clean_filename_and_1_indexed_pages(self, tmp_path: Path) -> None:
        pdf = _write_sample_pdf(
            tmp_path / "quarterly_report.pdf",
            ["Revenue grew twenty percent in Q1.", "", "Operating margin reached fifteen percent."],
        )
        chunks = load_pdf_chunks(pdf, chunk_size=200, chunk_overlap=20)
        assert len(chunks) == 2
        assert chunks[0].source == "quarterly_report.pdf"
        assert chunks[0].page == 1
        assert chunks[0].citation == "quarterly_report.pdf (Page 1)"
        assert chunks[1].page == 3
        assert chunks[1].citation == "quarterly_report.pdf (Page 3)"

    def test_empty_pdf_raises_clear_error(self, tmp_path: Path) -> None:
        pdf = _write_sample_pdf(tmp_path / "scanned.pdf", ["", ""])
        with pytest.raises(ValueError, match="No extractable text"):
            load_pdf_chunks(pdf)
