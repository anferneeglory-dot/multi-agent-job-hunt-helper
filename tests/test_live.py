"""One live end-to-end run. Skipped unless real keys are present."""
import json
import os

import pytest
from dotenv import load_dotenv

load_dotenv()
pytestmark = pytest.mark.live


@pytest.mark.skipif(not (os.getenv("GEMINI_API_KEY") and os.getenv("TAVILY_API_KEY")),
                    reason="live E2E needs GEMINI_API_KEY and TAVILY_API_KEY")
async def test_live_end_to_end(tmp_path):
    from jobhunt.__main__ import run
    out = tmp_path / "live.json"
    doc = await run("remote AI automation engineer job", str(out), "overwrite")
    assert json.loads(out.read_text())["jobs"] == doc["jobs"]
    assert doc["jobs"], "expected at least one job"
