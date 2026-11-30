"""Two-level retrieval: rank whole jobs (parents), then pick the best evidence chunks inside each job."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np

from src.chunking import Chunk
from src.embeddings import Embedder, embed_corpus
from src.vector_index import NumpyIndex, make_index

logger = logging.getLogger(__name__)


@dataclass
class RetrievedJob:
    row_id: int
    score: float
    evidence: list[str]  # child chunk texts, or the parent text if the job has no children


class HierarchicalRetriever:
    def __init__(
        self,
        parents: list[Chunk],
        children: list[Chunk],
        embedder: Embedder,
        backend: str = "numpy",
        cache_dir: Optional[str] = None,
    ):
        if not parents:
            raise ValueError("Cannot build a retriever with no jobs")
        if any(p.row_id != i for i, p in enumerate(parents)):
            raise ValueError("parents[i] must belong to row i")

        self._parents = parents
        self._children = children
        self._embedder = embedder

        # Embedded once, at start-up (and cached on disk if cache_dir is set).
        self._parent_index = make_index(embed_corpus(embedder, [p.text for p in parents], cache_dir), backend)
        self._child_index = NumpyIndex(embed_corpus(embedder, [c.text for c in children], cache_dir))

        # row_id -> positions of that job's children, built once instead of scanned per query.
        by_row: dict[int, list[int]] = {}
        for pos, child in enumerate(children):
            by_row.setdefault(child.row_id, []).append(pos)
        self._children_by_row = {row: np.asarray(ids) for row, ids in by_row.items()}

        logger.info("Indexed %d jobs and %d child chunks", len(parents), len(children))

    def retrieve(
        self,
        query: str,
        allowed_rows: Optional[np.ndarray] = None,
        top_k_parents: int = 5,
        top_k_children: int = 2,
    ) -> list[RetrievedJob]:
        query_vec = self._embedder.embed([query])[0]
        results = []
        for row_id, score in self._parent_index.search(query_vec, top_k_parents, allowed=allowed_rows):
            child_ids = self._children_by_row.get(row_id)
            if child_ids is None:
                # A job with no skills/summary text still has its parent chunk (bug 5).
                evidence = [self._parents[row_id].text]
            else:
                hits = self._child_index.search(query_vec, top_k_children, allowed=child_ids)
                evidence = [self._children[i].text for i, _ in hits]
            results.append(RetrievedJob(row_id=row_id, score=score, evidence=evidence))
        return results
