"""Lazy-loaded, cached Hugging Face embedding and seq2seq generation backends."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from typing import Any

import numpy as np
from numpy.typing import NDArray


class SentenceTransformerEmbedder:
    """Lazy-cached wrapper around ``sentence_transformers.SentenceTransformer``."""

    def __init__(self, model_name: str, device: str = "cpu") -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.device = device
        self._model = SentenceTransformer(model_name, device=device)

    def embed_documents(self, texts: Sequence[str]) -> NDArray[np.float32]:
        vectors = self._model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, text: str) -> NDArray[np.float32]:
        vector = self._model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vector, dtype=np.float32).reshape(-1)


class FlanT5Generator:
    """Deterministic Seq2Seq generator backed by ``transformers`` (default: FLAN-T5)."""

    def __init__(self, model_name: str, max_new_tokens: int = 256, device: str = "cpu") -> None:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.device = device
        self._tokenizer: Any = AutoTokenizer.from_pretrained(model_name)
        model: Any = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        self._model: Any = model.to(device)
        self._model.eval()

    def generate(self, prompt: str) -> str:
        import torch

        inputs = self._tokenizer(prompt, return_tensors="pt", truncation=True)
        inputs = {key: value.to(self._model.device) for key, value in inputs.items()}
        with torch.inference_mode():
            # Greedy decoding (do_sample=False) avoids transformers>=4.40 temperature warnings
            # and avoids pipeline("text2text-generation") which was removed in transformers>=5.0.
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )
        if len(output_ids) == 0:
            return "I don't know."
        text = str(self._tokenizer.decode(output_ids[0], skip_special_tokens=True)).strip()
        return text or "I don't know."


@lru_cache(maxsize=2)
def get_default_embedder(model_name: str, device: str = "cpu") -> SentenceTransformerEmbedder:
    """Return a process-cached ``SentenceTransformerEmbedder`` (avoids reloading per upload)."""
    return SentenceTransformerEmbedder(model_name=model_name, device=device)


@lru_cache(maxsize=2)
def get_default_generator(
    model_name: str, max_new_tokens: int = 256, device: str = "cpu"
) -> FlanT5Generator:
    """Return a process-cached ``FlanT5Generator``."""
    return FlanT5Generator(model_name=model_name, max_new_tokens=max_new_tokens, device=device)
