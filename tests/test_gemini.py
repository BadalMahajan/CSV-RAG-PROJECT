import pytest

from src.config import Settings
from src.llm import GeminiClient, HuggingFaceChatClient, LLMError, make_llm
from tests.test_llm_and_metrics import FakeResponse, FakeSession


def gemini(session, retries=3):
    return GeminiClient("key", "gemini-flash-latest", max_retries=retries, session=session, sleep=lambda s: None)


def reply(*parts, finish="STOP"):
    return FakeResponse(200, {"candidates": [{"content": {"parts": list(parts)}, "finishReason": finish}]})


def test_request_shape():
    session = FakeSession([reply({"text": "- J1 | Product Manager"})])
    assert gemini(session).complete("be strict", "question") == "- J1 | Product Manager"
    call = session.calls[0]
    assert call["headers"]["x-goog-api-key"] == "key"
    assert call["json"]["systemInstruction"] == {"parts": [{"text": "be strict"}]}
    assert call["json"]["contents"] == [{"role": "user", "parts": [{"text": "question"}]}]
    assert call["timeout"] == 30.0


def test_thought_parts_are_ignored():
    session = FakeSession([reply({"text": "thinking...", "thought": True}, {"text": "answer"})])
    assert gemini(session).complete("s", "u") == "answer"


def test_rate_limit_is_retried():
    session = FakeSession([FakeResponse(429), reply({"text": "ok"})])
    assert gemini(session).complete("s", "u") == "ok"
    assert len(session.calls) == 2


def test_blocked_prompt_gives_clear_error():
    session = FakeSession([FakeResponse(200, {"promptFeedback": {"blockReason": "SAFETY"}})])
    with pytest.raises(LLMError, match="SAFETY"):
        gemini(session).complete("s", "u")


def test_empty_answer_gives_clear_error():
    with pytest.raises(LLMError, match="MAX_TOKENS"):
        gemini(FakeSession([reply(finish="MAX_TOKENS")])).complete("s", "u")


def test_missing_key_message():
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        GeminiClient(None, "gemini-flash-latest")


def test_provider_switch():
    assert isinstance(make_llm(Settings(gemini_api_key="k")), GeminiClient)
    assert isinstance(make_llm(Settings(llm_provider="huggingface", hf_token="t")), HuggingFaceChatClient)
    with pytest.raises(ValueError, match="LLM_PROVIDER"):
        make_llm(Settings(llm_provider="openai"))
