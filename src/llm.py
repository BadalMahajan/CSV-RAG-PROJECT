"""LLM clients. The pipeline depends on the LLMClient protocol, not on any one provider.

Supported: Google Gemini (default) and Hugging Face. Pick one with LLM_PROVIDER.
"""
from __future__ import annotations

import logging
import time
from typing import Callable, Optional, Protocol

import requests

logger = logging.getLogger(__name__)

RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class LLMError(RuntimeError):
    pass


class LLMClient(Protocol):
    def complete(self, system: str, user: str) -> str:
        ...


class _HTTPChatClient:
    """Shared HTTP + retry logic. Subclasses only build the request and parse the reply."""

    def __init__(
        self,
        timeout: float = 30.0,
        max_retries: int = 3,
        backoff_seconds: float = 1.0,
        session: Optional[requests.Session] = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self._timeout = timeout
        self._max_retries = max_retries
        self._backoff = backoff_seconds
        self._session = session or requests.Session()
        self._sleep = sleep

    def _post(self, url: str, headers: dict, payload: dict) -> dict:
        last_error: Optional[Exception] = None
        for attempt in range(1, self._max_retries + 1):
            try:
                response = self._session.post(url, headers=headers, json=payload, timeout=self._timeout)
            except (requests.ConnectionError, requests.Timeout) as exc:
                last_error = exc
            else:
                if response.status_code in RETRYABLE_STATUS:
                    last_error = LLMError(f"HTTP {response.status_code}")
                elif not response.ok:
                    # 400/401/403/404 will not fix themselves, so fail straight away.
                    raise LLMError(f"LLM request failed with HTTP {response.status_code}: {response.text[:300]}")
                else:
                    return response.json()

            if attempt < self._max_retries:
                wait = self._backoff * 2 ** (attempt - 1)
                logger.warning("LLM call failed (%s), retry %d/%d in %.1fs", last_error, attempt, self._max_retries - 1, wait)
                self._sleep(wait)

        raise LLMError(f"LLM request failed after {self._max_retries} attempts: {last_error}")


class GeminiClient(_HTTPChatClient):
    """Google Gemini through the REST generateContent endpoint (key from Google AI Studio)."""

    BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(self, api_key: Optional[str], model: str, **kwargs):
        if not api_key:
            raise ValueError("GEMINI_API_KEY is not set. Create a key in Google AI Studio and add it to .env.")
        super().__init__(**kwargs)
        self._headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
        self._url = f"{self.BASE_URL}/{model}:generateContent"

    def complete(self, system: str, user: str) -> str:
        payload = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
        }
        return self._parse(self._post(self._url, self._headers, payload))

    @staticmethod
    def _parse(data: dict) -> str:
        candidates = data.get("candidates") or []
        if not candidates:
            reason = (data.get("promptFeedback") or {}).get("blockReason", "no candidates returned")
            raise LLMError(f"Gemini returned no answer: {reason}")
        parts = (candidates[0].get("content") or {}).get("parts") or []
        # Skip "thought" parts that thinking models can include; keep only the answer text.
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        if not text:
            raise LLMError(f"Gemini returned an empty answer (finishReason={candidates[0].get('finishReason')})")
        return text


class HuggingFaceChatClient(_HTTPChatClient):
    """Hugging Face router, OpenAI-style chat completions."""

    def __init__(self, token: Optional[str], model: str, url: str, **kwargs):
        if not token:
            raise ValueError("HF_TOKEN is not set. Copy .env.example to .env and add your Hugging Face token.")
        super().__init__(**kwargs)
        self._headers = {"Authorization": f"Bearer {token}"}
        self._model = model
        self._url = url

    def complete(self, system: str, user: str) -> str:
        payload = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0.1,
        }
        data = self._post(self._url, self._headers, payload)
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"Unexpected LLM response shape: {str(data)[:200]}") from exc


def make_llm(settings) -> LLMClient:
    """Build the client named by settings.llm_provider."""
    common = {"timeout": settings.request_timeout, "max_retries": settings.max_retries}
    if settings.llm_provider == "gemini":
        return GeminiClient(settings.gemini_api_key, settings.gemini_model, **common)
    if settings.llm_provider == "huggingface":
        return HuggingFaceChatClient(settings.hf_token, settings.llm_model, settings.hf_api_url, **common)
    raise ValueError(f"Unknown LLM_PROVIDER {settings.llm_provider!r} (use 'gemini' or 'huggingface')")
