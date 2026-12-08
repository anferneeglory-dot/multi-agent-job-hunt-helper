import json

from jobhunt import boards as B

RSS = """<rss><channel><item><title>Acme: AI Automation Engineer</title><region>Anywhere in the World</region>
<link>https://wwr.example/1</link><description>&lt;p&gt;Python&lt;/p&gt;</description></item></channel></rss>"""


def feeds(url):
    if "weworkremotely" in url:
        return RSS
    if "remotive" in url:
        return json.dumps({"jobs": [{"title": "IT Support Specialist", "company_name": "Globex",
                                     "url": "https://r.example/2", "description": "<b>help</b>",
                                     "candidate_required_location": "Philippines"}]})
    raise OSError("down")


def test_collect_parses_feeds_and_survives_a_dead_one():
    jobs, errors = B.collect(feeds)
    assert {(j["company"], j["title"], j["content"]) for j in jobs} == {
        ("Acme", "AI Automation Engineer", "Python"), ("Globex", "IT Support Specialist", "help")}
    assert len(errors) == 3


def test_shortlist_filters_title_country_and_seen():
    def job(title, loc="Worldwide", n=0):
        return {"title": title, "company": "C", "url": f"https://x.example/{title}{n}", "location": loc,
                "content": "", "source": "s"}

    jobs = [job("Senior AI Engineer"), job("Python Developer", ""), job("AI Engineer", "USA Only"),
            job("Automation Engineer", "Anywhere in the US"), job("Business Analyst, AI"),
            job("Graphic Designer"), job("Help Desk Technician", "Philippines")]
    got = [j["title"] for j in B.shortlist(jobs, set(), "Philippines", 10)]
    assert got == ["Python Developer", "Help Desk Technician"]
    assert "Senior AI Engineer" in [j["title"] for j in B.shortlist(jobs, set(), "Philippines", 10, senior=True)]
    assert B.shortlist([job("Software Developer (Argentina)")], set(), "Philippines", 10) == []
    seen = {B.job_id(jobs[1]["url"], jobs[1]["title"])}
    assert "Python Developer" not in [j["title"] for j in B.shortlist(jobs, seen, "Philippines", 10)]


async def test_score_keeps_only_jobs_above_minimum(make_app):
    _, agents = make_app()
    pick = {"title": "AI Engineer", "company": "C", "url": "https://x.example/1", "source": "s",
            "location": "", "content": "We build LangGraph multi agent workflows in Python for enterprise clients."}
    rows, done, halted = await B.score(agents, [pick], 0)
    assert len(rows) == 1 and done == {rows[0]["id"]} and not halted
    assert (await B.score(agents, [pick], 101))[0] == []


def test_shortlist_caps_bulk_postings():
    jobs = [{"title": f"AI Engineer {n}", "company": "Bulk", "url": f"https://x.example/{n}", "location": "",
             "content": "", "source": "s"} for n in range(6)]
    assert len(B.shortlist(jobs, set(), "Philippines", 10)) == B.PER_COMPANY
