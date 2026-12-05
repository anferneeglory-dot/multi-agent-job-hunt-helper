from __future__ import annotations

from typing import Any, Optional, TypedDict


class Job(TypedDict, total=False):
    id: str
    title: str
    company: str
    url: str
    text: str


class Score(TypedDict):
    score: Optional[int]  # None when the job text is unusable
    rationale: str  # always non-empty: the reason when score is None


class JobState(TypedDict, total=False):
    query: str
    jobs: list[Job]
    scores: dict[str, Score]
    summaries: dict[str, Optional[str]]
    # bookkeeping
    finder_runs: int
    halted: Optional[str]  # e.g. "gemini_quota_exhausted"
    errors: list[str]


def initial_state(query: str) -> JobState:
    return {"query": query, "jobs": [], "scores": {}, "summaries": {},
            "finder_runs": 0, "halted": None, "errors": []}


def add_error(state: dict[str, Any], msg: str) -> list[str]:
    return list(state.get("errors") or []) + [msg]
