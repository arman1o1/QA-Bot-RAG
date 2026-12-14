"""PDF text extraction and recursive character chunking."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

DEFAULT_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", " ", "")


@dataclass(frozen=True, slots=True)
class DocumentChunk:
    """Single text chunk extracted from a PDF page with clean citation metadata."""

    text: str
    source: str
    page: int
    chunk_index: int

    @property
    def citation(self) -> str:
        """Human-readable citation string (e.g. ``'report.pdf (Page 3)'``)."""
        return f"{self.source} (Page {self.page})"


def resolve_pdf_path(file_input: str | Path | object) -> Path:
    """Resolve a Gradio 3 file object (``.name``) or Gradio 4+/5+ ``str``/``Path`` to a ``Path``."""
    if file_input is None:
        raise ValueError("No PDF file provided.")
    if isinstance(file_input, Path):
        path = file_input
    elif isinstance(file_input, str):
        if not file_input.strip():
            raise ValueError("PDF file path is empty.")
        path = Path(file_input)
    elif hasattr(file_input, "name") and isinstance(file_input.name, (str, Path)):
        if isinstance(file_input.name, str) and not file_input.name.strip():
            raise ValueError("PDF file path is empty.")
        path = Path(file_input.name)
    else:
        raise TypeError(f"Unsupported PDF input type: {type(file_input).__name__}")

    if not str(path).strip():
        raise ValueError("PDF file path is empty.")
    if not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")
    return path


def _merge_splits(
    splits: Sequence[str], separator: str, chunk_size: int, overlap: int
) -> list[str]:
    """Merge atomic splits into overlapping chunks no larger than ``chunk_size``."""
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    sep_len = len(separator)

    for piece in splits:
        piece_len = len(piece)
        added_len = piece_len + (sep_len if current else 0)

        if current and current_len + added_len > chunk_size:
            chunks.append(separator.join(current))
            while current and (
                current_len > overlap or (current_len + piece_len + sep_len > chunk_size)
            ):
                removed = current.pop(0)
                current_len -= len(removed) + (sep_len if current else 0)

        current.append(piece)
        current_len += piece_len + (sep_len if len(current) > 1 else 0)

    if current:
        chunks.append(separator.join(current))
    return chunks


def recursive_split_text(
    text: str,
    chunk_size: int = 800,
    chunk_overlap: int = 50,
    separators: Sequence[str] = DEFAULT_SEPARATORS,
) -> list[str]:
    """Recursively split ``text`` along natural boundaries with configurable character overlap."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be > 0, got {chunk_size}.")
    if not (0 <= chunk_overlap < chunk_size):
        raise ValueError("chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size.")

    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    sep = separators[-1]
    remaining_seps: Sequence[str] = ()
    for idx, candidate in enumerate(separators):
        if candidate == "" or candidate in cleaned:
            sep = candidate
            remaining_seps = separators[idx + 1 :]
            break

    raw_parts = list(cleaned) if sep == "" else cleaned.split(sep)
    good_splits: list[str] = []
    final_chunks: list[str] = []

    for part in raw_parts:
        if len(part) <= chunk_size:
            good_splits.append(part)
        else:
            if good_splits:
                final_chunks.extend(_merge_splits(good_splits, sep, chunk_size, chunk_overlap))
                good_splits.clear()
            if remaining_seps:
                final_chunks.extend(
                    recursive_split_text(part, chunk_size, chunk_overlap, remaining_seps)
                )
            else:
                step = max(1, chunk_size - chunk_overlap)
                for start in range(0, len(part), step):
                    final_chunks.append(part[start : start + chunk_size])

    if good_splits:
        final_chunks.extend(_merge_splits(good_splits, sep, chunk_size, chunk_overlap))

    return [c.strip() for c in final_chunks if c.strip()]


def load_pdf_chunks(
    file_input: str | Path | object,
    *,
    chunk_size: int = 800,
    chunk_overlap: int = 50,
) -> list[DocumentChunk]:
    """Extract text from a PDF and return ordered ``DocumentChunk`` instances."""
    pdf_path = resolve_pdf_path(file_input)
    reader = PdfReader(str(pdf_path))
    source_name = pdf_path.name

    chunks: list[DocumentChunk] = []
    chunk_idx = 0
    for page_num, page in enumerate(reader.pages, start=1):
        page_text = (page.extract_text() or "").strip()
        if not page_text:
            continue
        for piece in recursive_split_text(
            page_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        ):
            chunks.append(
                DocumentChunk(
                    text=piece,
                    source=source_name,
                    page=page_num,
                    chunk_index=chunk_idx,
                )
            )
            chunk_idx += 1

    if not chunks:
        raise ValueError(
            f"No extractable text found in '{source_name}'. "
            "The PDF may be empty or contain only scanned images."
        )
    return chunks
