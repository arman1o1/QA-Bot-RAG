"""Thin launcher for Hugging Face Spaces and `python app.py`."""

from __future__ import annotations

import sys
from pathlib import Path

# Support running `python app.py` directly from a source checkout without installing first.
_SRC_DIR = Path(__file__).resolve().parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from qa_bot_rag.ui import create_demo  # noqa: E402


def main() -> None:
    demo = create_demo()
    demo.launch()


if __name__ == "__main__":
    main()
