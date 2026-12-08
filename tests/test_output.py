import json

import jsonschema
import pytest

from jobhunt.output import to_document, validate, write_output
from jobhunt.state import initial_state


def _doc(jobs):
    return {"schema_version": 1, "generated_at": "t", "query": "q", "halted": None, "errors": [], "jobs": jobs}


def _job(i="a", score=50, rationale="ok", summary="One. Two."):
    return {"id": i, "title": "t", "company": "c", "url": "u", "score": score,
            "rationale": rationale, "summary": summary}


@pytest.mark.parametrize("bad", [
    _job(score=101), _job(score=-1), _job(score=5.5), _job(score="50"),
    _job(rationale=""), _job(rationale="   "), _job(summary="Only one."), _job(summary="A. B. C. D."),
])
def test_schema_rejects(bad):
    with pytest.raises(jsonschema.ValidationError):
        validate(_doc([bad]))


@pytest.mark.parametrize("good", [_job(), _job(score=None, rationale="garbled"), _job(summary=None),
                                  _job(score=0), _job(score=100, summary="A. B. C.")])
def test_schema_accepts(good):
    validate(_doc([good]))


async def test_full_run_document_is_valid(make_app):
    app, _ = make_app()
    s = await app.ainvoke(initial_state("q"), {"recursion_limit": 10})
    doc = to_document(s)
    assert len(doc["jobs"]) == 2 and all(j["score"] is not None and j["summary"] for j in doc["jobs"])


def test_overwrite_replaces_file(tmp_path):
    p = tmp_path / "r.json"
    write_output(_doc([_job("a")]), p)
    write_output(_doc([_job("b")]), p)
    assert [j["id"] for j in json.loads(p.read_text())["jobs"]] == ["b"]


def test_append_merges_by_id(tmp_path):
    p = tmp_path / "r.json"
    write_output(_doc([_job("a", score=10), _job("b")]), p)
    write_output(_doc([_job("a", score=90), _job("c")]), p, mode="append")
    jobs = {j["id"]: j for j in json.loads(p.read_text())["jobs"]}
    assert set(jobs) == {"a", "b", "c"} and jobs["a"]["score"] == 90


def test_bad_mode(tmp_path):
    with pytest.raises(ValueError):
        write_output(_doc([]), tmp_path / "r.json", mode="merge")
