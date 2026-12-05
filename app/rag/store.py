"""A small vector store with hybrid search.

Search combines two rankings:
- dense: cosine similarity between query and chunk embeddings (meaning)
- sparse: BM25 keyword scores (exact terms, names, codes)
and merges them with Reciprocal Rank Fusion, which needs no score tuning.
Everything is kept in memory as NumPy arrays and saved to disk as JSON + .npy.
"""

import json
import math
import re
import threading
import uuid
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from app.rag.embeddings import Embedder

_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = set(
    "a an the and or of to in on for is are was were be by with as at from that this it its what which who how why".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


@dataclass
class Chunk:
    id: str
    doc_id: str
    source: str
    page: int | None
    text: str


@dataclass
class SearchResult:
    chunk: Chunk
    score: float


class VectorStore:
    def __init__(self, embedder: Embedder, path: Path | None = None):
        self.embedder = embedder
        self.path = path
        self.chunks: list[Chunk] = []
        self.vectors = np.zeros((0, embedder.dim), dtype=np.float32)
        self._lock = threading.Lock()
        self._rebuild_bm25()
        if path and (path / "chunks.json").exists():
            self._load()

    # ---------- write ----------
    def add(self, doc_id: str, source: str, items: list[tuple[str, int | None]]) -> int:
        if not items:
            return 0
        new = [Chunk(id=uuid.uuid4().hex, doc_id=doc_id, source=source, page=page, text=text) for text, page in items]
        vecs = self.embedder.embed([c.text for c in new])
        with self._lock:
            self.chunks.extend(new)
            self.vectors = np.vstack([self.vectors, vecs])
            self._rebuild_bm25()
            self._save()
        return len(new)

    def delete_document(self, doc_id: str) -> int:
        with self._lock:
            keep = [i for i, c in enumerate(self.chunks) if c.doc_id != doc_id]
            removed = len(self.chunks) - len(keep)
            self.chunks = [self.chunks[i] for i in keep]
            self.vectors = self.vectors[keep] if keep else np.zeros((0, self.embedder.dim), dtype=np.float32)
            self._rebuild_bm25()
            self._save()
        return removed

    def documents(self) -> list[dict]:
        docs: dict[str, dict] = {}
        for c in self.chunks:
            d = docs.setdefault(c.doc_id, {"doc_id": c.doc_id, "source": c.source, "chunks": 0})
            d["chunks"] += 1
        return list(docs.values())

    # ---------- search ----------
    def _rebuild_bm25(self) -> None:
        self._doc_tokens = [Counter(tokenize(c.text)) for c in self.chunks]
        self._doc_len = np.array([sum(t.values()) for t in self._doc_tokens], dtype=np.float32)
        self._avgdl = float(self._doc_len.mean()) if len(self._doc_len) else 0.0
        df: Counter[str] = Counter()
        for toks in self._doc_tokens:
            df.update(toks.keys())
        n = len(self.chunks)
        self._idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def _bm25(self, query: str, k1: float = 1.5, b: float = 0.75) -> np.ndarray:
        scores = np.zeros(len(self.chunks), dtype=np.float32)
        for term in set(tokenize(query)):
            idf = self._idf.get(term)
            if idf is None:
                continue
            tf = np.array([toks.get(term, 0) for toks in self._doc_tokens], dtype=np.float32)
            scores += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * self._doc_len / (self._avgdl or 1)))
        return scores

    def search(self, query: str, top_k: int = 5, rrf_k: int = 60) -> list[SearchResult]:
        if not self.chunks:
            return []
        dense = self.vectors @ self.embedder.embed([query])[0]
        sparse = self._bm25(query)

        fused = np.zeros(len(self.chunks), dtype=np.float64)
        for scores, only_positive in ((dense, False), (sparse, True)):
            order = np.argsort(-scores)
            for rank, idx in enumerate(order):
                if only_positive and scores[idx] <= 0:
                    break  # chunks with no keyword match get no BM25 credit
                fused[idx] += 1.0 / (rrf_k + rank + 1)

        best = np.argsort(-fused)[:top_k]
        return [SearchResult(chunk=self.chunks[i], score=float(fused[i])) for i in best]

    # ---------- persistence ----------
    def _save(self) -> None:
        if not self.path:
            return
        self.path.mkdir(parents=True, exist_ok=True)
        (self.path / "chunks.json").write_text(json.dumps([asdict(c) for c in self.chunks]))
        np.save(self.path / "vectors.npy", self.vectors)

    def _load(self) -> None:
        assert self.path
        self.chunks = [Chunk(**c) for c in json.loads((self.path / "chunks.json").read_text())]
        vectors = np.load(self.path / "vectors.npy")
        if vectors.shape[1:] != (self.embedder.dim,):
            raise RuntimeError("Saved index was built with a different embedder. Delete the data dir and re-ingest.")
        self.vectors = vectors
        self._rebuild_bm25()
