"""Pull structured filters (work mode, location, job title, skills) out of a free-text query.

The vocabulary comes from the dataset itself, so new skills or cities in the
sheet are picked up without code changes.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from rapidfuzz import fuzz

from src.schema import SKILL_COLUMNS, Col

WORK_MODES = ("remote", "hybrid", "onsite")
WORK_MODE_SYNONYMS = {
    "wfh": "remote",
    "work from home": "remote",
    "on-site": "onsite",
    "on site": "onsite",
    "in office": "onsite",
}
# Terms this short must match exactly: fuzzy matching on "aws" or "sql" gives false hits.
MIN_FUZZY_LENGTH = 4

_SPLIT = re.compile(r"[,;|\n]")
_TOKEN = re.compile(r"[a-z0-9+#./\-]+")


def split_values(value: str) -> list[str]:
    """'Python, SQL; AWS' -> ['python', 'sql', 'aws']"""
    return [v.strip().lower() for v in _SPLIT.split(value or "") if v.strip()]


@dataclass(frozen=True)
class QueryFilters:
    work_modes: tuple[str, ...] = ()
    locations: tuple[str, ...] = ()
    titles: tuple[str, ...] = ()
    skills: tuple[str, ...] = ()

    def is_empty(self) -> bool:
        return not (self.work_modes or self.locations or self.titles or self.skills)

    def as_dict(self) -> dict:
        return {k: list(v) for k, v in asdict(self).items() if v}


@dataclass(frozen=True)
class Vocabulary:
    locations: tuple[str, ...]
    titles: tuple[str, ...]
    skills: tuple[str, ...]

    @classmethod
    def from_rows(cls, rows: list[dict]) -> "Vocabulary":
        locations, titles, skills = set(), set(), set()
        for row in rows:
            locations.update(v for v in split_values(row.get(Col.LOCATION, "")) if v not in WORK_MODES)
            if row.get(Col.TITLE):
                titles.add(row[Col.TITLE].strip().lower())
            for col in SKILL_COLUMNS:
                skills.update(split_values(row.get(col, "")))
        return cls(tuple(sorted(locations)), tuple(sorted(titles)), tuple(sorted(skills)))


class QueryParser:
    def __init__(self, vocabulary: Vocabulary, threshold: int = 80):
        self._vocab = vocabulary
        self._threshold = threshold

    def parse(self, query: str) -> QueryFilters:
        tokens = [t.strip(".-/") for t in _TOKEN.findall(query.lower())]
        tokens = [t for t in tokens if t]
        ngrams = {n: [" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)] for n in range(1, 5)}

        modes = {WORK_MODE_SYNONYMS[s] for s in WORK_MODE_SYNONYMS if s in ngrams.get(len(s.split()), [])}
        modes.update(t for t, _ in self._matches(WORK_MODES, ngrams))

        titles = self._matches(self._vocab.titles, ngrams)
        if titles:
            # "product manager" also looks a lot like "project manager"; keep only the closest title(s).
            best = max(score for _, score in titles)
            titles = [(t, s) for t, s in titles if s == best]

        return QueryFilters(
            work_modes=tuple(sorted(modes)),
            locations=tuple(t for t, _ in self._matches(self._vocab.locations, ngrams)),
            titles=tuple(t for t, _ in titles),
            skills=tuple(t for t, _ in self._matches(self._vocab.skills, ngrams)),
        )

    def _matches(self, terms, ngrams: dict[int, list[str]]) -> list[tuple[str, float]]:
        """Return (term, score) for vocabulary terms that appear in the query, allowing typos."""
        found = []
        for term in terms:
            candidates = ngrams.get(len(term.split()), [])
            if not candidates:
                continue
            if len(term) < MIN_FUZZY_LENGTH:
                if term in candidates:
                    found.append((term, 100.0))
                continue
            score = max(fuzz.ratio(term, c) for c in candidates)
            if score >= self._threshold:
                found.append((term, score))
        return found
