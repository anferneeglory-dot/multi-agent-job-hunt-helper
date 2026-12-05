"""Supervisor graph: routes to Finder, Scorer, Summarizer or END."""
from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from .agents import Agents
from .state import JobState


def route(state: JobState) -> str:
    if state.get("halted"):
        return END
    jobs = state.get("jobs") or []
    if not jobs:
        # Finder already tried and found nothing: stop instead of looping.
        return END if state.get("finder_runs", 0) >= 1 else "finder"
    scores, sums = state.get("scores") or {}, state.get("summaries") or {}
    if any(j["id"] not in scores for j in jobs):
        return "scorer"
    if any(j["id"] not in sums for j in jobs):
        return "summarizer"
    return END


def build_graph(agents: Agents) -> Any:
    g = StateGraph(JobState)
    g.add_node("supervisor", lambda s: {})
    g.add_node("finder", agents.finder)
    g.add_node("scorer", agents.scorer)
    g.add_node("summarizer", agents.summarizer)
    g.add_edge(START, "supervisor")
    g.add_conditional_edges("supervisor", route,
                            {"finder": "finder", "scorer": "scorer",
                             "summarizer": "summarizer", END: END})
    for n in ("finder", "scorer", "summarizer"):
        g.add_edge(n, "supervisor")
    return g.compile()
