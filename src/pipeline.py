"""The RAG pipeline: parse -> filter -> retrieve -> generate.

This class only coordinates. Each step lives in its own module and is passed
in, so it can be swapped or faked in tests.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from src.chunking import build_chunks, job_header
from src.config import Settings
from src.filters import filter_rows
from src.llm import LLMClient, make_llm
from src.loader import load_jobs
from src.prompts import NO_MATCH_MESSAGE, build_system_prompt, build_user_prompt
from src.query_parser import QueryFilters, QueryParser, Vocabulary
from src.retriever import HierarchicalRetriever, RetrievedJob
from src.schema import Col

logger = logging.getLogger(__name__)


@dataclass
class RAGResult:
    answer: str
    filters: QueryFilters
    jobs: list[dict] = field(default_factory=list)  # what was retrieved, for display and debugging


class JobSearchRAG:
    def __init__(
        self,
        rows: list[dict],
        parser: QueryParser,
        retriever: HierarchicalRetriever,
        llm: Optional[LLMClient] = None,
        top_k_parents: int = 5,
        top_k_children: int = 2,
        min_score: float = 0.0,
    ):
        self._rows = rows
        self._parser = parser
        self._retriever = retriever
        self._llm = llm
        self._top_k_parents = top_k_parents
        self._top_k_children = top_k_children
        self._min_score = min_score

    @classmethod
    def from_settings(cls, settings: Settings, with_llm: bool = True) -> "JobSearchRAG":
        from src.embeddings import SentenceTransformerEmbedder

        rows = load_jobs(settings.data_path)
        parents, children = build_chunks(rows)
        retriever = HierarchicalRetriever(
            parents,
            children,
            SentenceTransformerEmbedder(settings.embedding_model),
            backend=settings.index_backend,
            cache_dir=settings.cache_dir,
        )
        llm = make_llm(settings) if with_llm else None
        return cls(
            rows=rows,
            parser=QueryParser(Vocabulary.from_rows(rows), settings.fuzzy_threshold),
            retriever=retriever,
            llm=llm,
            top_k_parents=settings.top_k_parents,
            top_k_children=settings.top_k_children,
            min_score=settings.min_score,
        )

    def retrieve(
        self, question: str, filters: Optional[QueryFilters] = None, use_filters: bool = True
    ) -> tuple[QueryFilters, list[RetrievedJob]]:
        """Retrieval only, no LLM call. Used by the evaluation script.

        `filters` overrides the auto-extracted ones; `use_filters=False` turns
        metadata filtering off (for comparing with and without it).
        """
        if not use_filters:
            filters = QueryFilters()
        elif filters is None:
            filters = self._parser.parse(question)
        logger.info("Filters for %r: %s", question, filters.as_dict())

        allowed = None
        if not filters.is_empty():
            ids = filter_rows(self._rows, filters)
            if not ids:
                return filters, []
            allowed = np.asarray(ids)

        # Add the corrected terms ("remtoe" -> "remote") so typos don't drag the similarity down.
        search_text = " ".join([question, *filters.work_modes, *filters.locations, *filters.titles, *filters.skills])
        hits = self._retriever.retrieve(search_text, allowed, self._top_k_parents, self._top_k_children)
        # Vector search always returns its nearest neighbours, even for a job that isn't in the
        # sheet. Dropping weak matches lets the system say "nothing found".
        return filters, [h for h in hits if h.score >= self._min_score]

    def answer(self, question: str, filters: Optional[QueryFilters] = None) -> RAGResult:
        filters, hits = self.retrieve(question, filters)
        if not hits:
            # Nothing passed the filters or the score cutoff, so do not ask the LLM to guess.
            return RAGResult(answer=NO_MATCH_MESSAGE, filters=filters)
        if self._llm is None:
            raise RuntimeError("No LLM configured. Build the pipeline with with_llm=True or use retrieve().")

        blocks = [self._format_job(hit) for hit in hits]
        text = self._llm.complete(build_system_prompt(), build_user_prompt(question, blocks))
        return RAGResult(answer=text.strip(), filters=filters, jobs=[self._summary(hit) for hit in hits])

    def job_id(self, hit: RetrievedJob) -> str:
        return self._rows[hit.row_id].get(Col.JOB_ID, "")

    def _format_job(self, hit: RetrievedJob) -> str:
        evidence = "\n".join(text.split("\n", 1)[-1] for text in hit.evidence)
        return f"[{job_header(self._rows[hit.row_id])}]\n{evidence}"

    def _summary(self, hit: RetrievedJob) -> dict:
        row = self._rows[hit.row_id]
        return {
            "job_id": row.get(Col.JOB_ID, ""),
            "title": row.get(Col.TITLE, ""),
            "company": row.get(Col.COMPANY, ""),
            "score": round(hit.score, 4),
        }
