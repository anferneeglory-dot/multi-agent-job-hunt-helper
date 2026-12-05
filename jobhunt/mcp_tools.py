"""MCP server exposing the agents' tools, plus a small client wrapper.

Tools:
  tavily_search(query, max_results)  -> list of {title, url, content}
  skills_profile_lookup()            -> the candidate's skills profile (local JSON)

Agents only reach tools through MCP (in-process transport by default; the same
server runs over stdio with `python -m jobhunt.mcp_tools`).
"""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any, Callable

from mcp.server import MCPServer

DEFAULT_PROFILE = Path(__file__).resolve().parent.parent / "data" / "skills_profile.json"
TOOL_TIMEOUT = float(os.getenv("TOOL_TIMEOUT_SECONDS", "20"))


class ToolError(RuntimeError):
    """A tool failed, timed out or returned an error."""


def tavily_http_search(query: str, max_results: int = 5) -> list[dict[str, str]]:
    import httpx
    key = os.getenv("TAVILY_API_KEY")
    if not key:
        raise RuntimeError("TAVILY_API_KEY is not set")
    r = httpx.post("https://api.tavily.com/search",
                   headers={"Authorization": f"Bearer {key}"},
                   json={"query": query, "max_results": max_results, "search_depth": "basic"},
                   timeout=TOOL_TIMEOUT)
    r.raise_for_status()
    return [{"title": x.get("title", ""), "url": x.get("url", ""), "content": x.get("content", "")}
            for x in r.json().get("results", [])]


def build_server(search_fn: Callable[[str, int], list[dict]] | None = None,
                 profile_path: str | Path | None = None) -> MCPServer:
    search = search_fn or tavily_http_search
    path = Path(profile_path or os.getenv("SKILLS_PROFILE_PATH") or DEFAULT_PROFILE)
    server = MCPServer("jobhunt-tools")

    @server.tool()
    def tavily_search(query: str, max_results: int = 5) -> str:
        """Search the web for job postings via Tavily. Returns a JSON list."""
        return json.dumps(search(query, max_results))

    @server.tool()
    def skills_profile_lookup() -> str:
        """Return the candidate's local skills profile as JSON."""
        return path.read_text(encoding="utf-8")

    return server


class ToolClient:
    """Calls MCP tools with a timeout; every failure becomes ToolError."""

    def __init__(self, server: Any, timeout: float = TOOL_TIMEOUT):
        self.server, self.timeout = server, timeout

    async def call(self, name: str, args: dict[str, Any] | None = None) -> Any:
        from mcp import Client
        try:
            async with asyncio.timeout(self.timeout):
                async with Client(self.server) as c:
                    res = await c.call_tool(name, args or {})
        except TimeoutError as e:
            raise ToolError(f"{name}: timeout") from e
        except Exception as e:
            raise ToolError(f"{name}: {type(e).__name__}") from e
        if getattr(res, "is_error", False):
            raise ToolError(f"{name}: tool error")
        text = "".join(getattr(b, "text", "") for b in res.content)
        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            raise ToolError(f"{name}: bad JSON") from e


if __name__ == "__main__":  # stdio server
    asyncio.run(build_server().run_stdio_async())
