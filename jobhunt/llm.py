"""LLM adapter. Google Gemini free tier by default; anything with .generate() works."""
from __future__ import annotations

import os
from typing import Protocol


class LLMError(RuntimeError):
    """Any non-quota model failure (bad model name, 5xx, network)."""


class QuotaExhausted(RuntimeError):
    """The model's free-tier quota/rate limit ran out."""


class LLM(Protocol):
    def generate(self, prompt: str) -> str: ...


def is_quota_error(exc: BaseException) -> bool:
    text = f"{type(exc).__name__} {exc}".upper()
    return any(s in text for s in ("RESOURCE_EXHAUSTED", "429", "QUOTA", "RATE LIMIT"))


class GeminiLLM:
    def __init__(self, api_key: str | None = None, model: str | None = None):
        from google import genai
        key = api_key or os.getenv("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set (see .env.example)")
        self.client = genai.Client(api_key=key)
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

    def generate(self, prompt: str) -> str:
        try:
            resp = self.client.models.generate_content(model=self.model, contents=prompt)
        except Exception as e:
            if is_quota_error(e):
                raise QuotaExhausted(str(e)) from e
            raise LLMError(type(e).__name__) from e
        return (resp.text or "").strip()
