"""Retrieval metrics used by eval/run_eval.py."""
from __future__ import annotations

from typing import Sequence


def hit_at_k(retrieved: Sequence[str], expected: set[str], k: int) -> float:
    """1.0 if any expected job is in the top k results, else 0.0."""
    return 1.0 if any(job_id in expected for job_id in retrieved[:k]) else 0.0


def reciprocal_rank(retrieved: Sequence[str], expected: set[str]) -> float:
    """1/rank of the first expected job (1.0 if it is first, 0.5 if second, ...), 0.0 if absent."""
    for rank, job_id in enumerate(retrieved, start=1):
        if job_id in expected:
            return 1.0 / rank
    return 0.0
