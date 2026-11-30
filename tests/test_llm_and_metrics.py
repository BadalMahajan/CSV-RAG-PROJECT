import pytest
import requests

from src.llm import HuggingFaceChatClient, LLMError
from src.metrics import hit_at_k, reciprocal_rank


class FakeResponse:
    def __init__(self, status, body=None):
        self.status_code = status
        self.ok = 200 <= status < 300
        self._body = body or {}
        self.text = str(body)

    def json(self):
        return self._body


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def post(self, url, **kwargs):
        self.calls.append(kwargs)
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


OK = FakeResponse(200, {"choices": [{"message": {"content": "hello"}}]})


def client(session, retries=3):
    return HuggingFaceChatClient("tok", "m", "http://x", max_retries=retries, session=session, sleep=lambda s: None)


def test_missing_token_has_a_clear_message():
    with pytest.raises(ValueError, match="HF_TOKEN"):
        HuggingFaceChatClient(None, "m", "http://x")


def test_retries_then_succeeds():
    session = FakeSession([requests.Timeout(), FakeResponse(503), OK])
    assert client(session).complete("sys", "user") == "hello"
    assert len(session.calls) == 3
    assert session.calls[0]["timeout"] == 30.0
    assert session.calls[0]["json"]["messages"][0] == {"role": "system", "content": "sys"}


def test_client_errors_are_not_retried():
    session = FakeSession([FakeResponse(401, {"error": "bad token"})])
    with pytest.raises(LLMError, match="401"):
        client(session).complete("s", "u")
    assert len(session.calls) == 1


def test_gives_up_after_max_retries():
    with pytest.raises(LLMError, match="after 2 attempts"):
        client(FakeSession([FakeResponse(500), FakeResponse(500)]), retries=2).complete("s", "u")


def test_metrics():
    assert hit_at_k(["J3", "J1"], {"J1"}, k=2) == 1.0
    assert hit_at_k(["J3", "J1"], {"J1"}, k=1) == 0.0
    assert reciprocal_rank(["J3", "J1"], {"J1"}) == 0.5
    assert reciprocal_rank(["J3"], {"J1"}) == 0.0
