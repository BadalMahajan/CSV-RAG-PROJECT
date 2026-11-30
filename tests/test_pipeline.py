from src.pipeline import JobSearchRAG
from src.prompts import NO_MATCH_MESSAGE
from tests.conftest import FakeLLM


def make_rag(rows, parser, retriever, llm=None):
    return JobSearchRAG(rows, parser, retriever, llm=llm or FakeLLM(), top_k_parents=3, top_k_children=2)


def test_typo_query_end_to_end(rows, parser, retriever):
    llm = FakeLLM()
    result = make_rag(rows, parser, retriever, llm).answer("Find remtoe prodct manager jobs with kubernets experience")
    assert [j["job_id"] for j in result.jobs] == ["J1"]
    system, user = llm.calls[0]
    assert "Never invent jobs" in system
    assert "J1 | Product Manager | Acme" in user  # the LLM sees which job each fact belongs to


def test_no_match_skips_the_llm(rows, parser, retriever):
    llm = FakeLLM()
    result = make_rag(rows, parser, retriever, llm).answer("onsite product manager jobs in hyderabad")
    assert result.answer == NO_MATCH_MESSAGE
    assert llm.calls == []


def test_retrieval_without_filters(rows, parser, retriever):
    rag = make_rag(rows, parser, retriever)
    filters, hits = rag.retrieve("remote product manager", use_filters=False)
    assert filters.is_empty()
    assert len(hits) == 3
