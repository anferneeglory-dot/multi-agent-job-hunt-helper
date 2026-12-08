# Multi-Agent Job-Hunt Helper

**Directed by Anfernee Glory, built with AI agents.**
This project is a human + AI collaboration: Anfernee set the goal, the scope and the
acceptance criteria. His AI agent team did the work: a business-analyst agent wrote
the plan, a chief-of-staff agent wrote the code, and a QA agent tested it before release.

A small, $0 multi-agent system that finds job postings, scores them against a
skills profile, and summarises them. It's built to show **AI agent orchestration**:
a supervisor routes work between specialist agents, tools are reached over **MCP**,
and every run can be traced in **self-hosted Langfuse**.

```
            ┌──────────────┐
  START ──▶ │  Supervisor  │ ──▶ END
            └──────┬───────┘
     no jobs │  unscored │  no summary
             ▼           ▼            ▼
         Finder       Scorer      Summarizer
     (tavily_search) (skills_profile_lookup)
             └───────────┴────────────┘  (each returns to the Supervisor)
```

| Piece | Choice (all free) |
|---|---|
| Orchestration | LangGraph `StateGraph`, conditional routing |
| Shared state | `{query, jobs, scores, summaries}` (+ run bookkeeping) |
| Tools | MCP server: `tavily_search`, `skills_profile_lookup` |
| Model | Google Gemini free API tier (`gemini-3.5-flash-lite` by default) |
| Tracing | Langfuse, self-hosted with `docker compose` |
| Output | A local JSON file with a pinned schema |

Out of scope on purpose: no auto-apply, no UI, and no LinkedIn scraping.

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # add your free GEMINI_API_KEY and TAVILY_API_KEY
python -m jobhunt --hello   # M1: one hello-world graph run (traced if Langfuse is set)
python -m jobhunt "remote AI automation engineer" --out results.json
```

Optional tracing: set the Langfuse variables in `.env` (random passwords, your own `pk-lf-`/`sk-lf-`
keys and a local admin), then `docker compose up -d` and open http://localhost:3000. The admin,
project and keys are created on first start. If Langfuse is down, runs still complete without traces.

A real run traced locally: Finder → Scorer → Summarizer, with each tool call nested.

![Langfuse trace of one run](docs/langfuse-trace.png)

## Daily search across job sites

`python -m jobhunt.boards` reads free public feeds (Remotive, Remote OK, Jobicy, Himalayas and
We Work Remotely), keeps titles that fit and are open to `CANDIDATE_COUNTRY`, scores them and writes
`shortlist.json`. Already-scored jobs are remembered in `seen_jobs.json`. It does not apply to anything.

## Routing rules

| State | Next |
|---|---|
| run halted (e.g. Gemini quota exhausted) | END |
| no jobs, Finder hasn't run | Finder |
| no jobs, Finder already ran (zero results or error) | END (no loop) |
| any job without a score | Scorer |
| any job without a summary | Summarizer |
| otherwise | END |

## Output (`results.json`)

Each job: `id, title, company, url, score, rationale, summary`.
- `score` is an integer 0–100, or `null` when the job can't be scored (garbled text,
  skills profile unavailable, bad model output). `rationale` is never empty and holds the reason.
- Scoring: the model reports facts about each posting and code adds up the points: skills 55,
  role 20, level 15, work mode 10. A skill counts only if it is in the profile. Jobs closed to
  `CANDIDATE_COUNTRY` are capped at 40. Results are listed best first.
- `summary` is 2–3 sentences, or `null` for unscored jobs.
- `--mode overwrite` (default) replaces the file. `--mode append` merges by job id: a job
  found again replaces its old entry. Writes are atomic.
- If the Gemini quota runs out mid-run, partial results are saved and `halted` says why.

## Privacy

Traces carry structure only: node names, counts, opaque job ids and scores. Job titles,
companies, URLs, job text, summaries and rationales never go to Langfuse, and a redaction mask
removes emails, phone numbers and URLs as a second safeguard. Keys live in `.env`, which is git-ignored.

## Tests

```bash
pytest -q            # mocked tools and model: no keys or network needed
pytest -m live       # one real end-to-end run (needs both keys)
```

Coverage: output shape of each agent; routing on mocked state; zero Tavily results;
garbled job text (null score plus a reason); Langfuse unreachable; the pinned JSON schema;
the Gemini quota running out mid-run; duplicate jobs; Tavily and skills-lookup timeouts and errors;
no job PII in traces; overwrite and append behaviour.

## Milestones
M1 scaffolding + traced hello-world · M2 Finder over MCP · M3 Scorer (0–100 + rationale) ·
M4 Summarizer + full routing · M5 this README · M6 QA pass by the QA agent.

## License
MIT
