# QA Chatbot using RAG

[![CI](https://github.com/arman1o1/QA-Bot-RAG/actions/workflows/ci.yml/badge.svg)](https://github.com/arman1o1/QA-Bot-RAG/actions/workflows/ci.yml)
[![Python Version](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A lightweight **Retrieval-Augmented Generation (RAG)** chatbot that lets you upload a PDF and ask questions answered strictly from the document's content – with isolated per-session indexing, exact MMR retrieval, clean page citations, and zero API keys required.

## App Demo Screenshot
![App Demo Interface](demo.png)

## Features

- **Isolated Per-Session Indexing**: Each uploaded PDF gets its own immutable in-memory NumPy `VectorIndex`, preventing cross-document leakage across uploads or concurrent Gradio users.
- **Exact MMR Retrieval**: Balances semantic relevance and chunk diversity using cosine Maximal Marginal Relevance (`lambda_mult=0.7`, `k=3`).
- **Lazy Cached Model Loading**: Loads `sentence-transformers/all-MiniLM-L6-v2` and `google/flan-t5-base` once per process on first use rather than at import time or on every PDF upload.
- **Clean Source Citations**: Reports deduplicated `filename.pdf (Page N)` references without leaking raw temporary upload paths.
- **Gradio 4/5+ & Hugging Face Spaces Ready**: Supports both `qa-bot-rag` CLI execution and the thin root `app.py` launcher.

## Architecture

- `src/qa_bot_rag/`
  - `config.py`: Validated `RAGConfig` dataclass.
  - `chunker.py`: `pypdf` page extraction, Gradio file-path normalization, and recursive character chunking with overlap.
  - `retriever.py`: Isolated in-memory `VectorIndex` with L2-normalized NumPy cosine similarity and MMR search.
  - `models.py`: Lazy-cached `SentenceTransformerEmbedder` and deterministic `FlanT5Generator`.
  - `pipeline.py`: `RAGPipeline` and `PDFQASession` with strict grounding prompt and citation formatting.
  - `ui.py` & `cli.py`: Gradio Blocks UI, testable callback handlers, and `qa-bot-rag` CLI entry point.
- `app.py`: Thin entry point for `python app.py` and Hugging Face Spaces.
- `tests/`: Fast offline `pytest` suite (no model downloads required).

## Installation

### With `uv` (recommended)
```bash
git clone https://github.com/arman1o1/QA-Bot-RAG.git
cd QA-Bot-RAG
uv venv
uv pip install -e .
```

### With `pip`
```bash
git clone https://github.com/arman1o1/QA-Bot-RAG.git
cd QA-Bot-RAG
pip install -e .
```

## Usage

Launch the Gradio app via the installed CLI or `app.py`:

```bash
qa-bot-rag --host 127.0.0.1 --port 7860
# Or:
python app.py
```

On first query, the embedding and FLAN-T5 models download automatically from Hugging Face and stay cached in memory.

## Development & Offline Testing

You can run the full lint, type-check, and offline test suite without downloading PyTorch or Hugging Face weights:

```bash
uv pip install --no-deps -e .
uv pip install "numpy>=1.26.0" "pypdf>=4.0.0" "pytest>=8.0.0" "pytest-cov>=5.0.0" "ruff>=0.9.0" "mypy>=1.14.0"
ruff check .
ruff format --check .
mypy src tests
pytest --cov=qa_bot_rag --cov-report=term-missing
```

## License

This project is licensed under the MIT License – see [LICENSE](LICENSE) for details.

Model licenses:
- [`google/flan-t5-base`](https://huggingface.co/google/flan-t5-base) – Apache 2.0
- [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) – Apache 2.0
