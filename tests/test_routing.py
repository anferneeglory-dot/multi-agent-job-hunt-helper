from langgraph.graph import END

from jobhunt.graph import route

J = [{"id": "a"}, {"id": "b"}]


def test_no_jobs_goes_to_finder():
    assert route({"jobs": [], "finder_runs": 0}) == "finder"


def test_no_jobs_after_finder_ran_ends():
    assert route({"jobs": [], "finder_runs": 1}) == END


def test_unscored_goes_to_scorer():
    assert route({"jobs": J, "scores": {"a": {}}}) == "scorer"


def test_unsummarized_goes_to_summarizer():
    assert route({"jobs": J, "scores": {"a": {}, "b": {}}, "summaries": {"a": "x"}}) == "summarizer"


def test_complete_ends():
    assert route({"jobs": J, "scores": {"a": {}, "b": {}}, "summaries": {"a": "x", "b": None}}) == END


def test_halted_ends():
    assert route({"jobs": J, "halted": "gemini_quota_exhausted"}) == END
