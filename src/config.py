"""All runtime settings in one place, read from environment variables / .env."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    data_path: str = "data/Jobs_Data.xlsx"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Which LLM answers the question: "gemini" or "huggingface".
    llm_provider: str = "gemini"

    # Gemini. "gemini-flash-latest" always points at Google's current Flash model;
    # pin an exact id from Google AI Studio if you want answers that don't change.
    gemini_api_key: Optional[str] = None
    gemini_model: str = "gemini-3.5-flash-lite"

    # Hugging Face
    hf_token: Optional[str] = None
    llm_model: str = "openai/gpt-oss-120b:groq"
    hf_api_url: str = "https://router.huggingface.co/v1/chat/completions"
    index_backend: str = "numpy"  # "numpy" or "faiss"
    cache_dir: str = ".cache"
    top_k_parents: int = 5
    top_k_children: int = 2
    fuzzy_threshold: int = 80
    # Jobs scoring below this cosine similarity are dropped. Tune it with the
    # "expect_no_results" questions in eval/eval_set.json.
    min_score: float = 0.3
    request_timeout: float = 30.0
    max_retries: int = 3

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()
        return cls(
            data_path=os.getenv("DATA_PATH", cls.data_path),
            embedding_model=os.getenv("EMBEDDING_MODEL", cls.embedding_model),
            llm_provider=os.getenv("LLM_PROVIDER", cls.llm_provider).strip().lower(),
            gemini_api_key=os.getenv("GEMINI_API_KEY"),
            gemini_model=os.getenv("GEMINI_MODEL", cls.gemini_model),
            hf_token=os.getenv("HF_TOKEN"),
            llm_model=os.getenv("LLM_MODEL", cls.llm_model),
            index_backend=os.getenv("INDEX_BACKEND", cls.index_backend),
            cache_dir=os.getenv("CACHE_DIR", cls.cache_dir),
            min_score=float(os.getenv("MIN_SCORE", cls.min_score)),
        )
