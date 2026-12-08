"""Finder, Scorer and Summarizer nodes."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
from typing import Any
from urllib.parse import urlsplit

from .llm import LLM, LLMError, QuotaExhausted
from .mcp_tools import ToolClient, ToolError
from .state import JobState, add_error
from .tracing import NullTracer

MAX_TEXT = 2000


# ---------- helpers ----------
def norm_url(url: str) -> str:
    p = urlsplit((url or "").strip().lower())
    return f"{p.netloc.removeprefix('www.')}{p.path.rstrip('/')}"


def norm_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (title or "").lower()).strip()


def job_id(url: str, title: str) -> str:
    return hashlib.sha1((norm_url(url) or norm_title(title)).encode()).hexdigest()[:12]


_BOARD = re.compile(r"\s*\|\s*(?:[\w-]+\.(?:com|io|net|org)|bebee|dice|indeed|glassdoor|flexjobs|"
                    r"ziprecruiter|linkedin(?: jobs)?)\s*$", re.I)
_STATES = ("AL|AK|AZ|AR|CA|CO|CT|DE|FL|GA|HI|ID|IL|IN|IA|KS|KY|LA|ME|MD|MA|MI|MN|MS|MO|MT|NE|NV|NH|NJ|"
           "NM|NY|NC|ND|OH|OK|OR|PA|RI|SC|SD|TN|TX|UT|VT|VA|WA|WV|WI|WY|DC")
_CITY = re.compile(rf"\b[A-Z][a-z]+(?: [A-Z][a-z]+)?, (?:{_STATES})\b")
_PLACE = re.compile(r"\b(?:100\s*%|100(?!\w)|remote|hybrid|on-?site|work\s*from\s*home|full[- ]time|"
                    r"part[- ]time|contract)", re.I)
_END = re.compile(r"\s+[-–—]\s+|[:(|,/·•�]")
_NOISE = {"linkedin", "indeed", "norway", "india", "philippines", "united states", "usa", "us", "uk",
          "united kingdom", "canada", "australia", "germany", "singapore", "europe", "emea", "apac", "worldwide"}


def _is_company(segment: str) -> bool:
    rest = _PLACE.sub("", _CITY.sub("", segment))
    low = segment.lower()
    return (bool(re.search(r"[A-Za-z]", rest)) and rest.strip(" ,/()") == segment.strip(" ,/()")
            and low not in _NOISE and "job" not in low)


def extract_company(title: str) -> str:
    """'Posted by X', then 'Role at X', then the first segment after ' - ' that is not a place."""
    text = _BOARD.sub("", title or "")
    for pattern in (r"\b[Pp]osted by\s+(.+)", r"\s(?:at|@)\s+(?!scale\b)([A-Z0-9].*)"):
        m = re.search(pattern, text)
        if m:
            return _END.split(m.group(1))[0].strip()
    for part in text.split(" - ")[1:]:
        part = part.split(" | ")[0].strip()
        if part.lower().startswith("jobs in "):  # what follows is a place
            break
        if part and _is_company(part):
            return part
    return ""


def job_key(title: str) -> str:
    """Role + company, so one job reposted on several sites matches. Empty if no company is known."""
    company = extract_company(title)
    if not company:
        return ""
    role = _BOARD.sub("", title).split(company)[0]
    role = re.sub(r"(?:\bposted by|\bat|@)\s*$", "", role.strip(" -|"), flags=re.I)
    role = norm_title(_PLACE.sub(" ", _CITY.sub(" ", role)))
    return f"{role}@{norm_title(company)}" if role else ""


def dedupe(raw: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen_urls, seen_titles, seen_jobs, out = set(), set(), set(), []
    for r in raw:
        title = str(r.get("title", ""))
        u, t, k = norm_url(r.get("url", "")), norm_title(title), job_key(title)
        if (u and u in seen_urls) or (t and t in seen_titles) or (k and k in seen_jobs):
            continue
        seen_urls.add(u)
        seen_titles.add(t)
        seen_jobs.add(k)
        out.append(r)
    return out


def is_garbled(text: str) -> bool:
    t = (text or "").strip()
    if len(t) < 40:
        return True
    if sum(c.isalpha() or c.isspace() for c in t) / len(t) < 0.7:
        return True
    return len(re.findall(r"[A-Za-z]{2,}", t)) < 8


def extract_json(text: str) -> dict[str, Any] | None:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", (text or "").strip())
    return [p.strip() for p in parts if p.strip()]


# ---------- agents ----------
class Agents:
    def __init__(self, tools: ToolClient, llm: LLM, tracer: NullTracer | None = None,
                 max_results: int = 5):
        self.tools, self.llm = tools, llm
        self.tracer = tracer or NullTracer()
        self.max_results = max_results

    async def finder(self, state: JobState) -> dict[str, Any]:
        runs = state.get("finder_runs", 0) + 1
        with self.tracer.span("finder", node="finder", finder_runs=runs):
            try:
                raw = await self.tools.call("tavily_search",
                                            {"query": state["query"], "max_results": self.max_results * 2})
            except ToolError as e:
                return {"finder_runs": runs, "jobs": [], "errors": add_error(state, f"finder: {e}")}
            if not isinstance(raw, list):
                raw = []
            jobs = []
            for r in dedupe([x for x in raw if isinstance(x, dict)])[:self.max_results]:
                title = str(r.get("title", "")).strip()
                company = extract_company(title)
                jobs.append({"id": job_id(r.get("url", ""), title), "title": title,
                             "company": company, "url": str(r.get("url", "")),
                             "text": str(r.get("content", ""))[:MAX_TEXT]})
            return {"finder_runs": runs, "jobs": jobs}

    async def scorer(self, state: JobState) -> dict[str, Any]:
        scores = dict(state.get("scores") or {})
        todo = [j for j in state.get("jobs", []) if j["id"] not in scores]
        with self.tracer.span("scorer", node="scorer", count=len(todo), job_ids=[j["id"] for j in todo]):
            profile: Any = None
            try:
                profile = await self.tools.call("skills_profile_lookup")
            except ToolError as e:
                for j in todo:
                    scores[j["id"]] = {"score": None, "rationale": f"skills profile unavailable ({e})"}
                return {"scores": scores, "errors": add_error(state, f"scorer: {e}")}
            for j in todo:
                if is_garbled(j.get("text", "")):
                    scores[j["id"]] = {"score": None,
                                       "rationale": "job text is missing or garbled; cannot score"}
                    continue
                prompt = score_prompt(profile, j)
                try:
                    out = await asyncio.to_thread(self.llm.generate, prompt)
                except QuotaExhausted:
                    return {"scores": scores, "halted": "gemini_quota_exhausted",
                            "errors": add_error(state, "scorer: Gemini quota exhausted")}
                except LLMError as e:
                    scores[j["id"]] = {"score": None, "rationale": f"model call failed ({e})"}
                    state = {**state, "errors": add_error(state, f"scorer: model error {e}")}
                    continue
                scores[j["id"]] = parse_score(out, profile_skills(profile))
            if state.get("errors"):
                return {"scores": scores, "errors": list(state["errors"])}
            return {"scores": scores}

    async def summarizer(self, state: JobState) -> dict[str, Any]:
        sums = dict(state.get("summaries") or {})
        scores = state.get("scores") or {}
        todo = [j for j in state.get("jobs", []) if j["id"] not in sums]
        with self.tracer.span("summarizer", node="summarizer", count=len(todo)):
            for j in todo:
                if scores.get(j["id"], {}).get("score") is None:
                    sums[j["id"]] = None  # nothing reliable to summarise
                    continue
                prompt = ("Summarise this job posting in exactly 2 or 3 plain sentences "
                          "(role, key requirements, why it may fit). No lists, no markdown.\n"
                          f"Title: {j['title']}\nText: {j['text']}")
                try:
                    out = await asyncio.to_thread(self.llm.generate, prompt)
                except QuotaExhausted:
                    return {"summaries": sums, "halted": "gemini_quota_exhausted",
                            "errors": add_error(state, "summarizer: Gemini quota exhausted")}
                except LLMError as e:
                    sums[j["id"]] = None
                    state = {**state, "errors": add_error(state, f"summarizer: model error {e}")}
                    continue
                sums[j["id"]] = normalize_summary(out)
            if state.get("errors"):
                return {"summaries": sums, "errors": list(state["errors"])}
            return {"summaries": sums}


# The model only reports facts about the posting; the points are added up here.
ROLE_POINTS = {"exact": 20, "related": 12, "unrelated": 0}
LEVEL_POINTS = {"junior": 15, "mid": 11, "unstated": 9, "senior": 4}
MODE_POINTS = {"remote": 10, "hybrid": 7, "unstated": 5, "onsite": 0}
SKILL_POINTS = 55
MIN_SKILLS = 5          # a posting that names fewer skills cannot earn full skill points
COUNTRY_CAP = 40        # highest score for a job closed to the candidate's country


def score_prompt(profile: Any, job: dict[str, Any]) -> str:
    country = os.getenv("CANDIDATE_COUNTRY", "").strip()
    where = (f"The candidate lives in {country}. " if country else "The candidate's country is unknown. ")
    return (
        "You score how well a job matches a candidate. Do not give a number: report facts from the "
        "posting as JSON only:\n"
        '{"skills": [{"need": "<skill, tool or experience the posting asks for>", '
        '"have": "<the profile skill that really covers it, copied exactly, or null>"}], '
        '"role_fit": "exact|related|unrelated", "seniority": "junior|mid|senior|unstated", '
        '"work_mode": "remote|hybrid|onsite|unstated", "country_allowed": "yes|no|unstated", '
        '"rationale": "<one sentence on the biggest strength and the biggest gap>"}\n'
        "List every distinct requirement, including ones the candidate lacks. Be strict: a related "
        "but different tool does not cover a need. senior means senior, lead, staff, principal or "
        "5+ years. country_allowed is no only if the posting limits applicants to other places. "
        f"{where}\n"
        f"Candidate profile: {json.dumps(profile)}\n"
        f"Job title: {job['title']}\nJob text: {job['text']}")


def profile_skills(profile: Any) -> set[str]:
    if isinstance(profile, str):
        profile = extract_json(profile)
    skills = profile.get("skills") if isinstance(profile, dict) else None
    return {norm_title(str(x)) for x in skills or []}


def parse_score(text: str, known: set[str]) -> dict[str, Any]:
    obj = extract_json(text)
    if obj is None:
        return {"score": None, "rationale": "model returned no valid JSON"}
    skills = obj.get("skills")
    role, level, mode = (str(obj.get(k, "")).lower() for k in ("role_fit", "seniority", "work_mode"))
    if (not isinstance(skills, list) or not all(isinstance(x, dict) and x.get("need") for x in skills)
            or role not in ROLE_POINTS or level not in LEVEL_POINTS or mode not in MODE_POINTS):
        return {"score": None, "rationale": "model returned an invalid assessment"}
    needs: dict[str, bool] = {}
    for x in skills:  # a match counts only if it names a skill that is in the profile
        need = str(x["need"]).strip()
        needs[need] = needs.get(need, False) or norm_title(str(x.get("have") or "")) in known
    met = sum(needs.values())
    score = (round(SKILL_POINTS * met / max(len(needs), MIN_SKILLS))
             + ROLE_POINTS[role] + LEVEL_POINTS[level] + MODE_POINTS[mode])
    facts = [f"skills {met} of {len(needs)}", f"role {role}", f"level {level}", f"work {mode}"]
    missing = [n for n, ok in needs.items() if not ok]
    if missing:
        facts.append("missing: " + ", ".join(missing[:4]))
    if str(obj.get("country_allowed", "")).lower() == "no":
        score = min(score, COUNTRY_CAP)
        facts.append("not open to your country")
    why = str(obj.get("rationale") or "").strip()
    return {"score": score, "rationale": f"{why} [{'; '.join(facts)}]".strip()}


def normalize_summary(text: str) -> str | None:
    clean = re.sub(r"(?m)^\s*(?:[-*+>]|#+|\d+[.)])\s+", "", text or "")  # list/heading markers
    clean = re.sub(r"[*_`#]+", "", clean)  # inline emphasis, keeps hyphenated words
    sents = split_sentences(clean)
    if len(sents) < 2:
        return None
    return " ".join(sents[:3])
