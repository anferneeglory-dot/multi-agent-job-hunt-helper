"""Pinned output schema and the local JSON writer.

Write modes:
  overwrite (default): the file is replaced with this run's results.
  append: jobs are merged into the existing file by id; a job found again
          replaces its older entry; other jobs are kept. Writes are atomic.
"""
from __future__ import annotations

import contextlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import jsonschema

from .agents import split_sentences
from .state import JobState

SCHEMA_VERSION = 1
JOB_SCHEMA = {
    "type": "object",
    "required": ["id", "title", "company", "url", "score", "rationale", "summary"],
    "additionalProperties": False,
    "properties": {
        "id": {"type": "string", "minLength": 1},
        "title": {"type": "string"},
        "company": {"type": "string"},
        "url": {"type": "string"},
        "score": {"type": ["integer", "null"], "minimum": 0, "maximum": 100},
        "rationale": {"type": "string", "minLength": 1, "pattern": r"\S"},
        "summary": {"type": ["string", "null"], "minLength": 1},
    },
}
OUTPUT_SCHEMA = {
    "type": "object",
    "required": ["schema_version", "generated_at", "query", "halted", "errors", "jobs"],
    "properties": {
        "schema_version": {"const": SCHEMA_VERSION},
        "generated_at": {"type": "string"},
        "query": {"type": "string"},
        "halted": {"type": ["string", "null"]},
        "errors": {"type": "array", "items": {"type": "string"}},
        "jobs": {"type": "array", "items": JOB_SCHEMA},
    },
}


def validate(doc: dict[str, Any]) -> None:
    jsonschema.validate(doc, OUTPUT_SCHEMA)
    for j in doc["jobs"]:
        if j["summary"] is not None and not 2 <= len(split_sentences(j["summary"])) <= 3:
            raise jsonschema.ValidationError(f"summary for {j['id']} must be 2-3 sentences")


def to_document(state: JobState) -> dict[str, Any]:
    scores, sums = state.get("scores") or {}, state.get("summaries") or {}
    jobs = []
    for j in state.get("jobs") or []:
        sc = scores.get(j["id"]) or {"score": None, "rationale": "not scored (run stopped early)"}
        jobs.append({"id": j["id"], "title": j.get("title", ""), "company": j.get("company", ""),
                     "url": j.get("url", ""), "score": sc["score"], "rationale": sc["rationale"],
                     "summary": sums.get(j["id"])})
    jobs.sort(key=lambda j: -1 if j["score"] is None else j["score"], reverse=True)  # best first
    doc = {"schema_version": SCHEMA_VERSION,
           "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "query": state.get("query", ""), "halted": state.get("halted"),
           "errors": list(state.get("errors") or []), "jobs": jobs}
    validate(doc)
    return doc


def write_output(doc: dict[str, Any], path: str | Path, mode: str = "overwrite") -> dict[str, Any]:
    if mode not in ("overwrite", "append"):
        raise ValueError("mode must be 'overwrite' or 'append'")
    path = Path(path)
    if mode == "append" and path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        merged = {j["id"]: j for j in old.get("jobs", [])}
        merged.update({j["id"]: j for j in doc["jobs"]})
        doc = {**doc, "jobs": list(merged.values()),
               "errors": list(old.get("errors", [])) + doc["errors"]}
    validate(doc)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=2, ensure_ascii=False)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise
    return doc
