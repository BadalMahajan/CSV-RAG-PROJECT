"""Prompt text, kept separate from pipeline logic so it can be changed and reviewed on its own."""
from __future__ import annotations

NO_MATCH_MESSAGE = "No relevant jobs found."

SYSTEM_PROMPT = f"""You help users find jobs in a fixed list of job postings.

Rules:
- Use only the job postings given in the context. Never invent jobs, companies or details.
- For each relevant job write one bullet: Job ID, job title, company, and one short reason it matches.
- List at most {{max_items}} jobs, most relevant first, with no duplicates.
- If none of the postings answer the question, reply exactly: {NO_MATCH_MESSAGE}"""


def build_system_prompt(max_items: int = 5) -> str:
    return SYSTEM_PROMPT.format(max_items=max_items)


def build_user_prompt(question: str, job_blocks: list[str]) -> str:
    context = "\n\n".join(job_blocks)
    return f"Job postings:\n\n{context}\n\nQuestion: {question}"
