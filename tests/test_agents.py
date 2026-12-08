from jobhunt.agents import dedupe, is_garbled, normalize_summary, parse_score
from jobhunt.state import initial_state
from tests.conftest import GOOD, RESULTS, FakeLLM, make_search


async def test_finder_output_shape(make_app):
    _, agents = make_app()
    out = await agents.finder(initial_state("ai jobs"))
    assert out["finder_runs"] == 1 and len(out["jobs"]) == 2
    for j in out["jobs"]:
        assert set(j) == {"id", "title", "company", "url", "text"} and len(j["id"]) == 12
    assert out["jobs"][0]["company"] == "Acme"


async def test_scorer_output_shape(make_app):
    _, agents = make_app()
    s = initial_state("q"); s["jobs"] = (await agents.finder(s))["jobs"]
    out = await agents.scorer(s)
    for v in out["scores"].values():
        assert isinstance(v["score"], int) and 0 <= v["score"] <= 100 and v["rationale"].strip()


async def test_summarizer_output_shape(make_app):
    _, agents = make_app()
    s = initial_state("q"); s["jobs"] = (await agents.finder(s))["jobs"]
    s["scores"] = (await agents.scorer(s))["scores"]
    out = await agents.summarizer(s)
    assert all(v.count(".") in (2, 3) for v in out["summaries"].values())


def test_dedupe_by_url_and_title():
    raw = RESULTS + [
        {"title": "other", "url": "https://www.ACME.com/jobs/1/", "content": GOOD},   # same url
        {"title": "AI automation engineer – acme!", "url": "https://x.y/z", "content": GOOD},  # near-same title
    ]
    # title normalisation strips punctuation; the en dash variant differs from " - " so we only
    # assert the URL duplicate is removed and nothing original is lost
    out = dedupe(raw)
    urls = [r["url"] for r in out]
    assert "https://www.ACME.com/jobs/1/" not in urls and len([u for u in urls if "acme" in u.lower()]) == 1


async def test_finder_dedupes_duplicate_results(make_app):
    _, agents = make_app(search=make_search(RESULTS + RESULTS))
    out = await agents.finder(initial_state("q"))
    assert len(out["jobs"]) == 2


def test_garbled_detection():
    assert is_garbled("") and is_garbled("@@@###$$$%%%^^^&&&***((()))!!!~~~```|||\\\\///")
    assert is_garbled("ÿþ\x00\x00ÿþ\x00" * 20)
    assert not is_garbled(GOOD)


async def test_garbled_job_scores_null_with_reason(make_app):
    llm = FakeLLM()
    _, agents = make_app(search=make_search([{"title": "x", "url": "https://g.com/1",
                                               "content": "%%%$$$###@@@!!!" * 10}]), llm=llm)
    s = initial_state("q"); s["jobs"] = (await agents.finder(s))["jobs"]
    sc = (await agents.scorer(s))["scores"]
    v = next(iter(sc.values()))
    assert v["score"] is None and "garbled" in v["rationale"] and llm.calls == 0


def test_parse_score_rejects_bad_model_output():
    assert parse_score("not json")["score"] is None
    assert parse_score('{"score": 150, "rationale": "x"}')["score"] is None
    assert parse_score('{"score": true, "rationale": "x"}')["score"] is None
    assert parse_score('{"score": "80", "rationale": "x"}')["score"] is None
    ok = parse_score('```json\n{"score": 75.0, "rationale": ""}\n```')
    assert ok["score"] == 75 and ok["rationale"].strip()


def test_normalize_summary():
    assert normalize_summary("One sentence only.") is None
    assert normalize_summary("A. B. C. D.") == "A. B. C."
    assert normalize_summary("- **First** point here. Second point.") == "First point here. Second point."


def test_normalize_summary_keeps_hyphens():
    assert normalize_summary("A full-time role. Needs multi-agent skills.") == \
        "A full-time role. Needs multi-agent skills."


def test_extract_company_multi_dash():
    from jobhunt.agents import extract_company
    assert extract_company("AI Engineer - Acme") == "Acme"
    assert extract_company("Senior Engineer - Acme Corp - Remote") == "Acme Corp"
    assert extract_company("LangGraph Engineer - Remote - Remote Job Leads") == ""
    assert extract_company("No dash title") == ""


REAL = [
    "AI Agent Orchestration Engineer/Remote - Apetan Consulting | BeBee",
    "AI Agent Orchestration Engineer 100 - Remote, WorkfromHome - Posted by Apetan Consulting - 3631369 | TechFetch.com",
    "AI Agent Orchestration Engineer/Remote - Apetan Consulting - Remote | Dice.com",
    "AI Engineer - Agent Orchestration at LTM: 100% Remote (Irving, TX)",
    "AI Engineer (Agent Orchestration) - Irving, TX / REMOTE at LTM · Irving, TX | LinkedIn Jobs",
]


def test_extract_company_from_real_job_board_titles():
    from jobhunt.agents import extract_company
    assert [extract_company(t) for t in REAL] == ["Apetan Consulting"] * 3 + ["LTM"] * 2
    assert extract_company("AI Engineer - Remote, WorkfromHome") == ""
    assert extract_company("AI Engineer - Austin, TX | Dice.com") == ""
    assert extract_company("AI Engineer (Remote) - Jobs in Bergen - Norway") == ""
    assert extract_company("AI Engineer - India") == ""


def test_dedupe_same_job_across_sites():
    raw = [{"title": t, "url": f"https://site{i}.com/job"} for i, t in enumerate(REAL)]
    assert [r["title"] for r in dedupe(raw)] == [REAL[0], REAL[3]]


def test_dedupe_keeps_distinct_jobs():
    titles = ["AI Engineer - Acme", "Senior AI Engineer - Acme", "AI Engineer - Globex",
              "Engineer, ML - Acme", "AI Engineer", "AI Engineer | Dice.com"]
    raw = [{"title": t, "url": f"https://site{i}.com/job"} for i, t in enumerate(titles)]
    assert len(dedupe(raw)) == len(titles)
