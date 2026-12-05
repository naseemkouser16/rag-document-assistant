"""Embedding back-ends.

Claude does not provide an embeddings endpoint, so embeddings run locally:
- `FastEmbedEmbedder` uses a small ONNX model (BGE-small, ~130 MB, CPU-only), no API key needed.
- `HashingEmbedder` is a dependency-free fallback (feature hashing of words and bigrams).
  It is used in tests and works offline, but it only matches words, not meaning.
"""

import hashlib
import re
from typing import Protocol

import numpy as np

_TOKEN = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.where(norms == 0, 1, norms)


class HashingEmbedder:
    def __init__(self, dim: int = 1024):
        self.dim = dim

    def _bucket(self, token: str) -> tuple[int, float]:
        h = int.from_bytes(hashlib.md5(token.encode()).digest()[:8], "little")
        return h % self.dim, 1.0 if (h >> 63) & 1 else -1.0

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            words = _TOKEN.findall(text.lower())
            for feat in words + [f"{a}_{b}" for a, b in zip(words, words[1:], strict=False)]:
                idx, sign = self._bucket(feat)
                out[row, idx] += sign
        return _normalize(out)


class FastEmbedEmbedder:
    def __init__(self, model_name: str):
        from fastembed import TextEmbedding  # optional dependency, imported lazily

        self._model = TextEmbedding(model_name=model_name)
        self.dim = len(next(iter(self._model.embed(["dimension probe"]))))

    def embed(self, texts: list[str]) -> np.ndarray:
        return _normalize(np.array(list(self._model.embed(texts)), dtype=np.float32))


def build_embedder(kind: str, model_name: str) -> Embedder:
    if kind == "hashing":
        return HashingEmbedder()
    if kind == "fastembed":
        return FastEmbedEmbedder(model_name)
    raise ValueError(f"Unknown embedder '{kind}'")
