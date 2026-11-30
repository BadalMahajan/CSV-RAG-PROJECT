import pytest

from eval.run_eval import evaluate
from src.loader import load_jobs
from src.pipeline import JobSearchRAG


def test_loader_turns_empty_cells_into_empty_strings(tmp_path):
    path = tmp_path / "jobs.csv"
    path.write_text("Job ID,Job Title,Location\nJ1,Data Analyst,\nJ2, ML Engineer ,Pune\n", encoding="utf-8")
    rows = load_jobs(str(path))
    assert rows[0]["Location"] == ""
    assert rows[1]["Job Title"] == "ML Engineer"


def test_loader_rejects_missing_columns(tmp_path):
    path = tmp_path / "jobs.csv"
    path.write_text("Title\nAnalyst\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Job ID"):
        load_jobs(str(path))


def test_eval_scores(rows, parser, retriever):
    rag = JobSearchRAG(rows, parser, retriever, llm=None, top_k_parents=3, min_score=0.3)
    cases = [
        {"question": "remtoe prodct manager kubernets", "expected_job_ids": ["J1"]},
        {"question": "onsite airline pilot jobs", "expect_no_results": True},
    ]
    report = evaluate(rag, cases, k=3, use_filters=True)
    assert report["hit@3"] == 1.0
    assert report["mrr"] == 1.0
    assert report["no_match_accuracy"] == 1.0
