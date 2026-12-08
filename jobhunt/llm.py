"""LLM adapter. Google Gemini free tier by default; anything with .generate() works."""
from __future__ import annotations

import os
import re
import time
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

        self.retries = int(os.getenv("GEMINI_RETRIES", "3"))
        self.max_wait = float(os.getenv("GEMINI_MAX_WAIT_SECONDS", "65"))

    def generate(self, prompt: str) -> str:
        for attempt in range(self.retries + 1):
            try:
                resp = self.client.models.generate_content(model=self.model, contents=prompt,
                                                           config={"temperature": 0})
                return (resp.text or "").strip()
            except Exception as e:
                if not is_quota_error(e):
                    if type(e).__name__ != "ServerError" or attempt >= self.retries:
                        raise LLMError(type(e).__name__) from e
                    time.sleep(retry_delay(e, attempt, self.max_wait))  # temporary 5xx
                    continue
                if attempt >= self.retries:  # still limited: treat as quota exhausted
                    raise QuotaExhausted(type(e).__name__) from e
                time.sleep(retry_delay(e, attempt, self.max_wait))
        raise QuotaExhausted("retries exhausted")


def retry_delay(exc: BaseException, attempt: int, cap: float = 65.0) -> float:
    """Use the server's suggested retry delay if given, else exponential backoff."""
    m = re.search(r"retry(?:Delay)?\D{0,10}(\d+(?:\.\d+)?)s", str(exc), re.I)
    return min(cap, float(m.group(1)) + 1 if m else 5.0 * (2 ** attempt))
