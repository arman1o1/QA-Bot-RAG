"""Command-line entry point for launching QA-Bot-RAG."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from qa_bot_rag import __version__
from qa_bot_rag.config import RAGConfig
from qa_bot_rag.pipeline import RAGPipeline
from qa_bot_rag.ui import create_demo


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="qa-bot-rag",
        description="Launch the PDF Question-Answering RAG Gradio app.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--host", default="127.0.0.1", help="Host address (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=7860, help="Port number (default: 7860).")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link.")
    parser.add_argument(
        "--llm-model",
        default="google/flan-t5-base",
        help="Hugging Face Seq2Seq model name (default: google/flan-t5-base).",
    )
    parser.add_argument(
        "--embedding-model",
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="Sentence-Transformers embedding model (default: all-MiniLM-L6-v2).",
    )
    parser.add_argument("--device", default="cpu", help="Compute device for models (default: cpu).")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Parse CLI arguments and launch the Gradio server."""
    args = build_parser().parse_args(argv)
    config = RAGConfig(
        llm_model=args.llm_model,
        embedding_model=args.embedding_model,
        device=args.device,
    )
    demo = create_demo(RAGPipeline(config=config))
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
