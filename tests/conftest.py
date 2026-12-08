import json
import time

import pytest

from jobhunt.agents import Agents
from jobhunt.graph import build_graph
from jobhunt.llm import QuotaExhausted
from jobhunt.mcp_tools import ToolClient, build_server
from jobhunt.tracing import NullTracer

GOOD = ("We are hiring an AI Automation Engineer to design LangGraph multi agent workflows, "
        "build MCP tool integrations in Python and ship reliable automation for enterprise clients.")
RESULTS = [
    {"title": "AI Automation Engineer - Acme", "url": "https://acme.com/jobs/1", "content": GOOD},
    {"title": "Agent Orchestration Developer - Beta", "url": "https://beta.io/careers/7",
     "content": GOOD.replace("Engineer", "Developer")},
]


class FakeLLM:
    """Returns a score JSON for scoring prompts and 2 sentences for summaries."""

    def __init__(self, quota_after=None, score_reply=None, summary_reply=None):
        self.calls, self.quota_after = 0, quota_after
        self.score_reply = score_reply or (
            '{"skills": [{"need": "Python", "have": "Python"}, {"need": "LangGraph", "have": "LangGraph"}], '
            '"role_fit": "exact", "seniority": "mid", "work_mode": "remote", '
            '"rationale": "Strong Python and agent match."}')
        self.summary_reply = summary_reply or "This role builds agent workflows. It fits the candidate well."
        self.prompts = []

    def generate(self, prompt):
        self.calls += 1
        if self.quota_after is not None and self.calls > self.quota_after:
            raise QuotaExhausted("429 RESOURCE_EXHAUSTED")
        self.prompts.append(prompt)
        return self.score_reply if prompt.startswith("You score") else self.summary_reply


def make_search(results=None, delay=0.0, fail=False):
    def search(query, max_results):
        if delay:
            time.sleep(delay)
        if fail:
            raise RuntimeError("tavily down")
        return list(RESULTS if results is None else results)
    return search


@pytest.fixture
def profile(tmp_path):
    p = tmp_path / "skills.json"
    p.write_text(json.dumps({"skills": ["Python", "LangGraph", "MCP"]}))
    return p


@pytest.fixture
def make_app(profile):
    def _make(search=None, llm=None, tracer=None, profile_path=None, timeout=5.0):
        server = build_server(search or make_search(), profile_path or profile)
        agents = Agents(ToolClient(server, timeout=timeout), llm or FakeLLM(), tracer or NullTracer())
        return build_graph(agents), agents
    return _make
