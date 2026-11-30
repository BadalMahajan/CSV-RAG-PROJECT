"""HTTP API.  Run with:  uvicorn api:app --reload   then open http://127.0.0.1:8000/docs"""
import logging
from contextlib import asynccontextmanager
from typing import List

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import Settings
from src.llm import LLMError
from src.pipeline import JobSearchRAG

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("api")

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load data and build the index once at start-up, not per request.
    state["rag"] = JobSearchRAG.from_settings(Settings.from_env())
    yield
    state.clear()


app = FastAPI(title="Job Search RAG", lifespan=lifespan)


class SearchRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500, examples=["remote product manager jobs with kubernetes"])


class JobOut(BaseModel):
    job_id: str
    title: str
    company: str
    score: float


class SearchResponse(BaseModel):
    answer: str
    filters: dict
    jobs: List[JobOut]


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "index_loaded": "rag" in state}


@app.post("/search", response_model=SearchResponse)
def search(request: SearchRequest) -> SearchResponse:
    try:
        result = state["rag"].answer(request.question)
    except LLMError:
        logger.exception("LLM call failed")
        raise HTTPException(status_code=502, detail="The language model is unavailable, please try again.")
    return SearchResponse(answer=result.answer, filters=result.filters.as_dict(), jobs=result.jobs)
