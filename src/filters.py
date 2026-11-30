"""Metadata filtering: which rows satisfy the extracted filters."""
from __future__ import annotations

import re

from src.query_parser import QueryFilters, split_values
from src.schema import SKILL_COLUMNS, Col


def _norm(text: str) -> str:
    """'On-site' -> 'onsite', 'Remote ' -> 'remote'"""
    return re.sub(r"[^a-z0-9+#]", "", (text or "").lower())


def row_matches(row: dict, filters: QueryFilters) -> bool:
    """A row must satisfy every filter that is set. Within one filter, any value may match."""
    if filters.work_modes:
        # Work mode lives in its own column, not in Location (bug 3).
        mode = _norm(row.get(Col.WORK_MODE, ""))
        if not any(_norm(m) in mode for m in filters.work_modes):
            return False

    if filters.locations:
        if not set(filters.locations) & set(split_values(row.get(Col.LOCATION, ""))):
            return False

    if filters.titles:
        if row.get(Col.TITLE, "").strip().lower() not in filters.titles:
            return False

    if filters.skills:
        row_skills = {s for col in SKILL_COLUMNS for s in split_values(row.get(col, ""))}
        if not set(filters.skills) & row_skills:
            return False

    return True


def filter_rows(rows: list[dict], filters: QueryFilters) -> list[int]:
    """Return the ids of matching rows.

    An empty list means nothing matched. There is deliberately no fallback to
    "all rows": that sent unrelated jobs to the LLM (bug 4).
    """
    return [i for i, row in enumerate(rows) if row_matches(row, filters)]
