"""Daily search across free public job feeds.

    python -m jobhunt.boards --min 55 --out shortlist.json

Feeds need no account or key. Each listing links back to the site it came from.
Jobs are filtered by title and country first, so model calls are spent only on likely fits.
"""
from __future__ import annotations

import argparse
import asyncio
import html
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote_plus
from xml.etree import ElementTree

from .agents import Agents, MAX_TEXT, dedupe, job_id
from .state import initial_state

FEEDS = {
    "Remotive": "https://remotive.com/api/remote-jobs",
    "Remote OK": "https://remoteok.com/api",
    "Jobicy": "https://jobicy.com/api/v2/remote-jobs?count=100",
    "Himalayas": "https://himalayas.app/jobs/api?limit=100",
    "We Work Remotely": "https://weworkremotely.com/remote-jobs.rss",
}
WANTED = re.compile(
    r"\b(ai|a\.i\.|llm|agent|agentic|automation|prompt)\b|python|full[- ]?stack|"
    r"(software|web|junior) (developer|engineer)|"
    r"\b(it|technical|application|product) support|service ?desk|help ?desk|servicenow|it coordinator", re.I)
UNWANTED = re.compile(r"business analyst|\b(director|head of|vp|vice president|principal)\b|"
                      r"\bsales\b|marketing|ai trainer|trainers network", re.I)
# the search targets junior and mid-level roles; --senior keeps these
SENIOR = re.compile(r"\b(senior|sr|lead|staff|manager|architect|iii)\b", re.I)
ELSEWHERE = re.compile(r"[(\[-]\s*(argentina|brazil|chile|colombia|mexico|canada|usa?|uk|india|poland|"
                       r"germany|latam|emea|europe)\b", re.I)
PER_COMPANY = 2
SEARCHES = ("automation", "ai engineer", "it support", "help desk", "python developer", "software developer")
OPEN_TO = re.compile(r"worldwide|anywhere|global|\basia\b|\bapac\b|south ?east asia", re.I)
# a limit such as "Anywhere in the US" is not open
CLOSED = re.compile(r"anywhere in (?!the world)|\bonly\b", re.I)


def clean(text: Any) -> str:
    text = re.sub(r"<[^>]+>", " ", html.unescape(str(text or "")))
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def _job(source: str, title: Any, company: Any, url: Any, text: Any, place: Any) -> dict[str, str]:
    if isinstance(place, list):
        place = ", ".join(map(str, place))
    return {"source": source, "title": clean(title), "company": clean(company), "url": str(url or ""),
            "content": clean(text), "location": clean(place)}


def parse(source: str, body: str) -> list[dict[str, str]]:
    if source == "We Work Remotely":
        out = []
        for item in ElementTree.fromstring(body).iter("item"):
            company, sep, title = (item.findtext("title") or "").partition(": ")
            out.append(_job(source, title if sep else company, company if sep else "",
                            item.findtext("link"), item.findtext("description"), item.findtext("region")))
        return out
    data = json.loads(body)
    if source == "Remote OK":
        return [_job(source, j.get("position"), j.get("company"), j.get("url"), j.get("description"),
                     j.get("location")) for j in data if j.get("position")]
    rows = data.get("jobs", [])
    if source == "Remotive":
        return [_job(source, j.get("title"), j.get("company_name"), j.get("url"), j.get("description"),
                     j.get("candidate_required_location")) for j in rows]
    if source == "Jobicy":
        return [_job(source, j.get("jobTitle"), j.get("companyName"), j.get("url"),
                     j.get("jobDescription") or j.get("jobExcerpt"), j.get("jobGeo")) for j in rows]
    return [_job(source, j.get("title"), j.get("companyName"), j.get("applicationLink"),
                 j.get("description") or j.get("excerpt"), j.get("locationRestrictions")) for j in rows]


def http_get(url: str) -> str:
    import httpx
    r = httpx.get(url, headers={"User-Agent": "job-search-helper"}, timeout=40, follow_redirects=True)
    r.raise_for_status()
    return r.text


def feed_urls(country: str) -> list[tuple[str, str]]:
    urls = dict(FEEDS)
    if not country:
        return list(urls.items())
    del urls["Himalayas"]  # replaced by searches limited to the country
    urls["Jobicy"] += f"&geo={quote_plus(country.lower())}"
    return list(urls.items()) + [
        ("Himalayas", "https://himalayas.app/jobs/api/search?sort=recent"
                      f"&q={quote_plus(q)}&country={quote_plus(country)}") for q in SEARCHES]


def collect(get: Callable[[str], str] = http_get,
            country: str = "") -> tuple[list[dict[str, str]], list[str]]:
    jobs, errors = [], []
    for source, url in feed_urls(country):
        try:
            jobs += parse(source, get(url))
        except Exception as e:  # one feed being down must not stop the others
            errors.append(f"{source}: {type(e).__name__}")
    return jobs, errors


def open_to(location: str, country: str) -> bool:
    """No stated limit, a worldwide or Asia listing, or one naming the candidate's country."""
    if not location or (country and country.lower() in location.lower()):
        return True
    return bool(OPEN_TO.search(location)) and not CLOSED.search(location)


def shortlist(jobs: list[dict[str, str]], seen: set[str], country: str, limit: int,
              senior: bool = False) -> list[dict[str, str]]:
    fits = [j for j in jobs if j["url"] and WANTED.search(j["title"]) and not UNWANTED.search(j["title"])
            and open_to(j["location"], country) and not ELSEWHERE.search(j["title"])
            and (senior or not SENIOR.search(j["title"]))]
    fits = [j for j in dedupe(fits) if job_id(j["url"], j["title"]) not in seen]
    # titles closest to the main goal are scored first
    fits.sort(key=lambda j: not re.search(r"\b(ai|llm|agent|agentic|automation|prompt)\b", j["title"], re.I))
    picks, per_company = [], Counter()
    for j in fits:  # one company's bulk postings must not use up the whole run
        per_company[j["company"].lower()] += 1
        if per_company[j["company"].lower()] <= PER_COMPANY:
            picks.append(j)
    return picks[:limit]


async def score(agents: Agents, picks: list[dict[str, str]], minimum: int) -> tuple[list[dict], set[str], str]:
    state = initial_state("daily")
    state["jobs"] = [{"id": job_id(j["url"], j["title"]), "title": j["title"], "company": j["company"],
                      "url": j["url"], "source": j["source"], "location": j["location"],
                      "text": f"Location: {j['location'] or 'not stated'}. {j['content']}"[:MAX_TEXT * 3]}
                     for j in picks]
    result = await agents.scorer(state)
    scores = result.get("scores", {})
    good = [j for j in state["jobs"] if (scores.get(j["id"], {}).get("score") or 0) >= minimum]
    done = {i for i, s in scores.items() if s.get("score") is not None}  # retry failures tomorrow
    rows = [{**{k: j[k] for k in ("id", "title", "company", "url", "source", "location")},
             "score": scores[j["id"]]["score"], "rationale": scores[j["id"]]["rationale"]} for j in good]
    return sorted(rows, key=lambda r: -r["score"]), done, result.get("halted") or ""


def main(argv: list[str] | None = None) -> int:
    from dotenv import load_dotenv

    from .llm import GeminiLLM
    from .mcp_tools import ToolClient, build_server

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--min", type=int, default=55, help="lowest score to keep")
    p.add_argument("--limit", type=int, default=20, help="most jobs to score per run")
    p.add_argument("--senior", action="store_true", help="also score senior and lead roles")
    p.add_argument("--out", default="shortlist.json")
    p.add_argument("--seen", default="seen_jobs.json")
    args = p.parse_args(argv)
    load_dotenv()

    seen_path = Path(args.seen)
    seen = set(json.loads(seen_path.read_text(encoding="utf-8"))) if seen_path.exists() else set()
    country = os.getenv("CANDIDATE_COUNTRY", "").strip()
    jobs, errors = collect(country=country)
    picks = shortlist(jobs, seen, country, args.limit, args.senior)
    rows, done, halted = asyncio.run(score(Agents(ToolClient(build_server()), GeminiLLM()), picks, args.min))
    doc = {"fetched": len(jobs), "scored": len(done), "halted": halted or None, "errors": errors, "jobs": rows}
    Path(args.out).write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    seen_path.write_text(json.dumps(sorted(seen | done)), encoding="utf-8")
    print(f"{len(jobs)} listings, {len(done)} scored, {len(rows)} at {args.min}+ -> {args.out}")
    return 0 if jobs else 1


if __name__ == "__main__":
    sys.exit(main())
