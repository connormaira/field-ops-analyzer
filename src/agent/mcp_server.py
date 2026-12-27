"""MCP server (stdio) exposing the analyzer tools to any MCP client.

Same schemas (`tools.TOOL_SCHEMAS`) and same dispatch path (`tools.execute`)
as the Claude API harness, so G1-G3 apply identically. The client's agent
loop owns its own tool budget; this server adds a per-process runaway guard
and honors the kill switch on every call.

Run:   PYTHONPATH=<repo> python3 -m src.agent.mcp_server
Trace: set FOA_MCP_TRACE=<path.jsonl> to log each call (no payloads).

Nothing may print to stdout: stdout is the protocol channel.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import anyio
import mcp.types as types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from . import gates, tools

SERVER_NAME = "field-ops-analyzer"
SERVER_VERSION = "0.1.0"
MAX_CALLS_PER_PROCESS = 200

_calls = 0


def _trace(**rec: Any) -> None:
    path = os.environ.get("FOA_MCP_TRACE")
    if not path:
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as f:
        f.write(json.dumps({"ts": round(time.time(), 3), **rec}) + "\n")


def _error(message: str) -> types.CallToolResult:
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=message)], is_error=True
    )


def handle_call(name: str, arguments: dict | None) -> types.CallToolResult:
    """Synchronous core, so it is testable without a transport."""
    global _calls
    if not gates.agent_enabled():
        _trace(event="tool_call", name=name, ok=False, gate="G5")
        return _error("[G5] agent tools are disabled by the kill switch")
    if _calls >= MAX_CALLS_PER_PROCESS:
        _trace(event="tool_call", name=name, ok=False, gate="G5")
        return _error(f"[G5] server call limit {MAX_CALLS_PER_PROCESS} reached")
    _calls += 1

    env = tools.execute(name, arguments if arguments is not None else {})
    _trace(event="tool_call", name=name, ok=env["ok"], gate=env.get("gate"))
    if not env["ok"]:
        return _error(env["error"])
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=json.dumps(env["result"]))],
        structured_content=env["result"],
    )


def list_tool_defs() -> list[types.Tool]:
    return [
        types.Tool(
            name=t["name"],
            description=t["description"],
            input_schema=t["input_schema"],
            annotations=types.ToolAnnotations(
                read_only_hint=True, destructive_hint=False,
                idempotent_hint=True, open_world_hint=False,
            ),
        )
        for t in tools.TOOL_SCHEMAS
    ]


async def _on_list_tools(ctx, params) -> types.ListToolsResult:
    return types.ListToolsResult(tools=list_tool_defs())


async def _on_call_tool(ctx, params) -> types.CallToolResult:
    # Tools are CPU-bound and fast; run off the event loop anyway.
    return await anyio.to_thread.run_sync(
        handle_call, params.name, params.arguments
    )


def build_server() -> Server:
    return Server(
        SERVER_NAME,
        version=SERVER_VERSION,
        on_list_tools=_on_list_tools,
        on_call_tool=_on_call_tool,
    )


async def _main() -> None:
    server = build_server()
    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream, write_stream, server.create_initialization_options()
        )


if __name__ == "__main__":  # pragma: no cover
    anyio.run(_main)
