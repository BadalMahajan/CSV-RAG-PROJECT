"""Vector search over pre-computed, normalised embeddings.

Both indexes accept an optional `allowed` array of ids, so metadata filtering
restricts the search instead of forcing a re-embed of the filtered rows.
"""
from __future__ import annotations

from typing import Optional, Protocol

import numpy as np

Hit = tuple[int, float]  # (id, cosine score)


class VectorIndex(Protocol):
    def search(self, query: np.ndarray, top_k: int, allowed: Optional[np.ndarray] = None) -> list[Hit]:
        ...


class NumpyIndex:
    """Exact search with one matrix product. Fast enough for tens of thousands of rows."""

    def __init__(self, vectors: np.ndarray):
        self._vectors = np.asarray(vectors, dtype=np.float32)

    def __len__(self) -> int:
        return len(self._vectors)

    def search(self, query: np.ndarray, top_k: int, allowed: Optional[np.ndarray] = None) -> list[Hit]:
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")
        if len(self._vectors) == 0:
            return []

        scores = self._vectors @ np.asarray(query, dtype=np.float32)
        if allowed is not None:
            mask = np.zeros(len(scores), dtype=bool)
            mask[np.asarray(allowed, dtype=int)] = True
            scores = np.where(mask, scores, -np.inf)
            k = min(top_k, int(mask.sum()))
        else:
            k = min(top_k, len(scores))
        if k == 0:
            return []

        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(int(i), float(scores[i])) for i in top]


class FaissIndex:
    """Same interface, backed by FAISS (pip install faiss-cpu). Use for large datasets."""

    def __init__(self, vectors: np.ndarray):
        import faiss

        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        self._index = faiss.IndexFlatIP(vectors.shape[1])
        self._index.add(vectors)

    def __len__(self) -> int:
        return self._index.ntotal

    def search(self, query: np.ndarray, top_k: int, allowed: Optional[np.ndarray] = None) -> list[Hit]:
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")
        n = self._index.ntotal
        if n == 0:
            return []
        q = np.ascontiguousarray(query, dtype=np.float32).reshape(1, -1)

        if allowed is None:
            scores, ids = self._index.search(q, min(top_k, n))
            return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]

        allowed_set = {int(i) for i in allowed}
        if not allowed_set:
            return []
        # Over-fetch, then keep only allowed ids; widen the search until we have enough.
        fetch = min(n, top_k * 10)
        while True:
            scores, ids = self._index.search(q, fetch)
            hits = [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if int(i) in allowed_set]
            if len(hits) >= top_k or fetch == n:
                return hits[:top_k]
            fetch = min(n, fetch * 4)


def make_index(vectors: np.ndarray, backend: str = "numpy") -> VectorIndex:
    if backend == "numpy":
        return NumpyIndex(vectors)
    if backend == "faiss":
        return FaissIndex(vectors)
    raise ValueError(f"Unknown index backend: {backend!r} (use 'numpy' or 'faiss')")
