"""Shared fixtures. The fake embedder keeps tests fast and offline (no model download)."""
import hashlib
import re

import numpy as np
import pytest

from src.chunking import build_chunks
from src.query_parser import QueryParser, Vocabulary
from src.retriever import HierarchicalRetriever
from src.schema import Col


class FakeEmbedder:
    """Bag-of-words hashed into 256 dimensions. Shared words -> similar vectors."""

    model_id = "fake-bow"

    def embed(self, texts):
        out = np.zeros((len(texts), 256), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                out[row, int(hashlib.md5(word.encode()).hexdigest(), 16) % 256] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


class FakeLLM:
    def __init__(self, reply="- J1 | Product Manager | Acme"):
        self.reply = reply
        self.calls = []

    def complete(self, system, user):
        self.calls.append((system, user))
        return self.reply


def job(job_id, title, company, location, mode, skills, summary="", responsibilities=""):
    return {
        Col.JOB_ID: job_id,
        Col.TITLE: title,
        Col.COMPANY: company,
        Col.LOCATION: location,
        Col.WORK_MODE: mode,
        Col.SKILLS: skills,
        Col.SUMMARY: summary,
        Col.RESPONSIBILITIES: responsibilities,
    }


@pytest.fixture
def rows():
    return [
        job("J1", "Product Manager", "Acme", "Pune", "Remote", "Kubernetes, Docker, AWS",
            "Own the roadmap for a cloud platform", "Write specs, work with engineers"),
        job("J2", "Product Manager", "Globex", "Mumbai", "Onsite", "Django, SQL",
            "Lead a payments product", "Talk to customers"),
        job("J3", "Software Engineer", "Initech", "Pune", "Hybrid", "Python, Django, SQL",
            "Build backend APIs", "Write and review code"),
        job("J4", "Project Manager", "Umbrella", "Hyderabad", "Remote", "Jira, Agile",
            "Run delivery for client projects", "Plan sprints"),
        # No skills, summary or responsibilities: has no child chunks at all.
        job("J5", "UI/UX Designer", "Hooli", "Mumbai", "On-site", ""),
    ]


@pytest.fixture
def embedder():
    return FakeEmbedder()


@pytest.fixture
def parser(rows):
    return QueryParser(Vocabulary.from_rows(rows), threshold=80)


@pytest.fixture
def retriever(rows, embedder):
    parents, children = build_chunks(rows)
    return HierarchicalRetriever(parents, children, embedder)
