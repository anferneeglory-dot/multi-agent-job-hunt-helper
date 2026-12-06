"""Tracing. Langfuse when configured, a no-op otherwise. Never breaks a run.

PII rule: only structural metadata (node name, counts, opaque job ids, numeric
scores, error codes) is sent. Job titles, companies, URLs, job text, summaries
and rationales never reach the tracer. `redact` is also installed as the
Langfuse mask as a second line of defence.
"""
from __future__ import annotations

import contextlib
import logging
import os
import re
import threading
from typing import Any, Iterator

log = logging.getLogger(__name__)

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE = re.compile(r"\+?\d[\d\s().-]{7,}\d")
_URL = re.compile(r"https?://\S+")
ALLOWED_KEYS = {"node", "scored", "summarized", "job_ids", "halted", "error",
                "finder_runs", "route", "count", "ok"}
_SCALAR = (int, float, bool, type(None))


def redact(data: Any = None, **kwargs: Any) -> Any:
    if data is None and "data" in kwargs:
        data = kwargs["data"]
    if isinstance(data, str):
        return _URL.sub("[url]", _PHONE.sub("[phone]", _EMAIL.sub("[email]", data)))
    if isinstance(data, dict):
        return {k: redact(v) for k, v in data.items()}
    if isinstance(data, (list, tuple)):
        return [redact(v) for v in data]
    return data


def safe_metadata(meta: dict[str, Any]) -> dict[str, Any]:
    """Drop any key not on the allow-list, then redact what is left."""
    out: dict[str, Any] = {}
    for k, v in meta.items():
        if k not in ALLOWED_KEYS:
            continue
        if k == "job_ids" and isinstance(v, list) and all(isinstance(x, str) and len(x) <= 16 for x in v):
            out[k] = v  # opaque hashes only
        elif isinstance(v, _SCALAR) or (k in ("node", "route", "halted", "error") and isinstance(v, str) and len(v) <= 64):
            out[k] = v
        # anything else (dicts, long strings, lists of objects) is dropped
    return redact(out)


class NullTracer:
    enabled = False

    @contextlib.contextmanager
    def span(self, name: str, **meta: Any) -> Iterator[None]:
        yield

    def flush(self, timeout: float = 5.0) -> None:
        pass


class LangfuseTracer(NullTracer):
    enabled = True

    def __init__(self, client: Any):
        self.client = client

    @contextlib.contextmanager
    def span(self, name: str, **meta: Any) -> Iterator[None]:
        cm = None
        try:
            cm = self.client.start_as_current_observation(
                name=name, as_type="agent" if name != "run" else "chain",
                metadata=safe_metadata(meta))
            cm.__enter__()
        except Exception as e:  # tracing must never break the run
            log.warning("tracing disabled for span %s: %s", name, type(e).__name__)
            cm = None
        try:
            yield
        finally:
            if cm is not None:
                with contextlib.suppress(Exception):
                    cm.__exit__(None, None, None)

    def flush(self, timeout: float = 5.0) -> None:
        t = threading.Thread(target=lambda: _quiet(self.client.flush), daemon=True)
        t.start()
        t.join(timeout)  # unreachable Langfuse can't hang the run


def _quiet(fn: Any) -> None:
    with contextlib.suppress(Exception):
        fn()


def make_tracer() -> NullTracer:
    pk, sk = os.getenv("LANGFUSE_PUBLIC_KEY"), os.getenv("LANGFUSE_SECRET_KEY")
    if not (pk and sk):
        return NullTracer()
    try:
        from langfuse import Langfuse
        client = Langfuse(public_key=pk, secret_key=sk,
                          host=os.getenv("LANGFUSE_HOST", "http://localhost:3000"),
                          timeout=5, mask=redact)
        return LangfuseTracer(client)
    except Exception as e:
        log.warning("Langfuse unavailable (%s); continuing without traces", type(e).__name__)
        return NullTracer()
