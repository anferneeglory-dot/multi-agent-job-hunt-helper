"""CLI: python -m jobhunt "AI agent orchestration engineer remote" [--out results.json] [--mode append]
       python -m jobhunt --hello   (M1: one traced hello-world run, no API keys needed)"""
from __future__ import annotations

import argparse
import asyncio
import logging

from dotenv import load_dotenv

from .tracing import make_tracer


async def hello(tracer) -> str:
    from langgraph.graph import END, START, StateGraph
    from typing import TypedDict

    class S(TypedDict):
        msg: str

    def node(s: S) -> S:
        with tracer.span("hello", node="hello"):
            return {"msg": "hello from the supervisor graph"}

    g = StateGraph(S)
    g.add_node("hello", node)
    g.add_edge(START, "hello")
    g.add_edge("hello", END)
    with tracer.span("run", node="run"):
        out = await g.compile().ainvoke({"msg": ""})
    return out["msg"]


async def invoke_safely(app, state, limit: int = 25) -> dict:
    """Run the graph; a routing loop that hits the step limit becomes a clean halt."""
    from langgraph.errors import GraphRecursionError
    try:
        return await app.ainvoke(state, {"recursion_limit": limit})
    except GraphRecursionError:
        logging.getLogger(__name__).warning("graph hit the %d-step limit; halting", limit)
        return {**state, "halted": "step_limit_reached",
                "errors": list(state.get("errors") or []) + ["supervisor: step limit reached"]}


async def run(query: str, out: str, mode: str) -> dict:
    from .agents import Agents
    from .graph import build_graph
    from .llm import GeminiLLM
    from .mcp_tools import ToolClient, build_server
    from .output import to_document, write_output
    from .state import initial_state

    tracer = make_tracer()
    agents = Agents(ToolClient(build_server()), GeminiLLM(), tracer)
    try:
        with tracer.span("run", node="run"):
            state = await invoke_safely(build_graph(agents), initial_state(query))
        return write_output(to_document(state), out, mode)
    finally:
        tracer.flush()


def main() -> None:
    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    p = argparse.ArgumentParser(prog="jobhunt")
    p.add_argument("query", nargs="?")
    p.add_argument("--out", default="results.json")
    p.add_argument("--mode", choices=["overwrite", "append"], default="overwrite")
    p.add_argument("--hello", action="store_true")
    a = p.parse_args()
    if a.hello:
        tracer = make_tracer()
        print(asyncio.run(hello(tracer)), "| tracing:", "langfuse" if tracer.enabled else "off")
        tracer.flush()
        return
    if not a.query:
        p.error("query is required")
    doc = asyncio.run(run(a.query, a.out, a.mode))
    print(f"{len(doc['jobs'])} jobs written to {a.out}" + (f" (halted: {doc['halted']})" if doc["halted"] else ""))


if __name__ == "__main__":
    main()
