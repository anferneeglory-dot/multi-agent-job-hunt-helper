import json

from jobhunt.output import to_document
from jobhunt.state import initial_state
from jobhunt.tracing import LangfuseTracer, NullTracer, redact, safe_metadata
from tests.conftest import FakeLLM, make_search


async def test_zero_tavily_results_ends_cleanly(make_app):
    app, _ = make_app(search=make_search([]))
    s = await app.ainvoke(initial_state("nothing"), {"recursion_limit": 10})
    assert s["jobs"] == [] and s["finder_runs"] == 1
    assert to_document(s)["jobs"] == []


async def test_tavily_error_is_recorded_not_raised(make_app):
    app, _ = make_app(search=make_search(fail=True))
    s = await app.ainvoke(initial_state("q"), {"recursion_limit": 10})
    assert s["jobs"] == [] and any("finder" in e for e in s["errors"])


async def test_tavily_timeout(make_app):
    app, _ = make_app(search=make_search(delay=1.0), timeout=0.2)
    s = await app.ainvoke(initial_state("q"), {"recursion_limit": 10})
    assert s["jobs"] == [] and any("timeout" in e for e in s["errors"])


async def test_skills_lookup_error_gives_null_scores(make_app, tmp_path):
    app, _ = make_app(profile_path=tmp_path / "missing.json")
    s = await app.ainvoke(initial_state("q"), {"recursion_limit": 10})
    doc = to_document(s)
    assert doc["jobs"] and all(j["score"] is None and "skills profile" in j["rationale"] for j in doc["jobs"])
    assert any("scorer" in e for e in s["errors"])


async def test_gemini_quota_mid_run_keeps_partial_results(make_app):
    llm = FakeLLM(quota_after=1)  # first score works, second call hits quota
    app, _ = make_app(llm=llm)
    s = await app.ainvoke(initial_state("q"), {"recursion_limit": 10})
    assert s["halted"] == "gemini_quota_exhausted"
    doc = to_document(s)
    scored = [j for j in doc["jobs"] if j["score"] is not None]
    assert len(scored) == 1 and doc["halted"] == "gemini_quota_exhausted"


async def test_langfuse_unreachable_run_still_completes(make_app):
    from langfuse import Langfuse
    client = Langfuse(public_key="pk-lf-test", secret_key="sk-lf-test",
                      host="http://127.0.0.1:9", timeout=1)
    tracer = LangfuseTracer(client)
    app, _ = make_app(tracer=tracer)
    with tracer.span("run", node="run"):
        s = await app.ainvoke(initial_state("q"), {"recursion_limit": 10})
    tracer.flush(timeout=3)
    assert len(s["jobs"]) == 2 and len(s["summaries"]) == 2


class RecordingTracer(NullTracer):
    def __init__(self):
        self.records = []

    def span(self, name, **meta):
        self.records.append((name, safe_metadata(meta)))
        return super().span(name, **meta)


async def test_no_job_pii_in_traces(make_app):
    secret = "Contact jane.doe@acme.com or +1 415 555 0199 at https://acme.com/apply"
    results = [{"title": "AI Engineer - Acme", "url": "https://acme.com/jobs/1",
                "content": "We build LangGraph multi agent workflows in Python for enterprise clients. " + secret}]
    tracer = RecordingTracer()
    app, _ = make_app(search=make_search(results), tracer=tracer)
    await app.ainvoke(initial_state("q"), {"recursion_limit": 10})
    dump = json.dumps(tracer.records)
    assert tracer.records
    for leak in ("jane.doe", "555", "acme.com", "Acme", "AI Engineer", "LangGraph", "enterprise"):
        assert leak not in dump


def test_redact_and_allowlist():
    assert redact("mail a@b.co call +63 917 123 4567 see https://x.y") == "mail [email] call [phone] see [url]"
    assert safe_metadata({"title": "secret", "count": 2}) == {"count": 2}


async def test_model_error_gives_null_score_not_crash(make_app):
    from jobhunt.llm import LLMError

    class BrokenLLM:
        def generate(self, prompt):
            raise LLMError("ClientError")

    app, _ = make_app(llm=BrokenLLM())
    s = await app.ainvoke(initial_state("q"), {"recursion_limit": 10})
    doc = to_document(s)
    assert doc["jobs"] and all(j["score"] is None and "model call failed" in j["rationale"] for j in doc["jobs"])
    assert any("model error" in e for e in s["errors"])


def test_gemini_retries_rate_limit_then_succeeds(monkeypatch):
    from types import SimpleNamespace
    from jobhunt import llm as L
    monkeypatch.setattr(L.time, "sleep", lambda s: None)
    calls = {"n": 0}

    def gen(model, contents, config=None):
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError("429 RESOURCE_EXHAUSTED retryDelay: 7s")
        return SimpleNamespace(text=" ok ")

    g = L.GeminiLLM.__new__(L.GeminiLLM)
    g.client = SimpleNamespace(models=SimpleNamespace(generate_content=gen))
    g.model, g.retries, g.max_wait = "m", 3, 65
    assert g.generate("p") == "ok" and calls["n"] == 3
    assert L.retry_delay(RuntimeError("retryDelay: 7s"), 0) == 8
    g.retries, calls["n"] = 0, -10
    import pytest
    with pytest.raises(L.QuotaExhausted):
        g.generate("p")


async def test_step_limit_becomes_clean_halt():
    from langgraph.graph import StateGraph, START
    from jobhunt.__main__ import invoke_safely
    from jobhunt.state import JobState
    g = StateGraph(JobState)
    g.add_node("loop", lambda s: {"finder_runs": s.get("finder_runs", 0) + 1})
    g.add_edge(START, "loop"); g.add_edge("loop", "loop")
    s = await invoke_safely(g.compile(), initial_state("q"), limit=5)
    assert s["halted"] == "step_limit_reached" and to_document(s)["halted"] == "step_limit_reached"


def test_allowlist_drops_raw_job_data():
    leaky = {"job_ids": ["abc123"], "count": 2, "node": "scorer",
             "scored": [{"title": "Secret Corp role", "rationale": "x"}],
             "error": "y" * 500, "jobs": [{"title": "Secret"}], "scores": {"a": {"rationale": "Secret"}}}
    out = safe_metadata(leaky)
    assert out == {"job_ids": ["abc123"], "count": 2, "node": "scorer"}
    assert "Secret" not in json.dumps(out)


def test_failed_write_leaves_no_temp_file(tmp_path):
    import pytest
    from jobhunt.output import write_output
    bad = {"schema_version": 1, "generated_at": "t", "query": "q", "halted": None, "errors": [],
           "jobs": [], "unserializable": object()}
    with pytest.raises(TypeError):
        write_output(bad, tmp_path / "r.json")
    assert list(tmp_path.iterdir()) == []


def test_gemini_retries_temporary_server_error(monkeypatch):
    from types import SimpleNamespace
    from jobhunt import llm as L
    monkeypatch.setattr(L.time, "sleep", lambda s: None)

    class ServerError(Exception):
        pass

    replies = [ServerError("503"), SimpleNamespace(text="ok")]

    def gen(model, contents, config=None):
        r = replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    g = L.GeminiLLM.__new__(L.GeminiLLM)
    g.client = SimpleNamespace(models=SimpleNamespace(generate_content=gen))
    g.model, g.retries, g.max_wait = "m", 3, 65.0
    assert g.generate("p") == "ok"
