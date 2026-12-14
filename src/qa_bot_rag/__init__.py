"""QA-Bot-RAG: Lightweight PDF Question-Answering RAG pipeline."""

from qa_bot_rag.chunker import DocumentChunk, load_pdf_chunks, recursive_split_text
from qa_bot_rag.config import RAGConfig
from qa_bot_rag.pipeline import PDFQASession, QAResponse, RAGPipeline
from qa_bot_rag.retriever import RetrievalResult, VectorIndex

__version__ = "0.2.0"

__all__ = [
    "DocumentChunk",
    "PDFQASession",
    "QAResponse",
    "RAGConfig",
    "RAGPipeline",
    "RetrievalResult",
    "VectorIndex",
    "__version__",
    "load_pdf_chunks",
    "recursive_split_text",
]
