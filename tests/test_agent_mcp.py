"""MCP server tests: in-process client, plus one real stdio subprocess run.

No API calls, no network.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import anyio
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from mcp import Client, StdioServerParameters  # noqa: E402

from src.agent import gates, mcp_server, tools  # noqa: E402

DS = "seed:7"


def _run(coro_fn):
    return anyio.run(coro_fn)


def _in_process(fn):
    async def go():
        async with Client(mcp_server.build_server()) as c:
            return await fn(c)
    return _run(go)


def _text(result) -> str:
    return "".join(b.text for b in result.content if b.type == "text")


# --- protocol surface ----------------------------------------------------------

def test_lists_exactly_the_shared_tools():
    res = _in_process(lambda c: c.list_tools())
    assert {t.name for t in res.tools} == set(tools.TOOLS)


def test_schemas_match_harness_schemas():
    res = _in_process(lambda c: c.list_tools())
    by_name = {t["name"]: t["input_schema"] for t in tools.TOOL_SCHEMAS}
    for t in res.tools:
        assert t.input_schema == by_name[t.name]


def test_all_tools_marked_read_only():
    res = _in_process(lambda c: c.list_tools())
    assert all(t.annotations.read_only_hint for t in res.tools)
    assert not any(t.annotations.destructive_hint for t in res.tools)


# --- calls go through the same gates -------------------------------------------

def test_call_returns_structured_and_text():
    res = _in_process(lambda c: c.call_tool("find_outliers", {"dataset_id": DS}))
    assert not res.is_error
    assert res.structured_content["outliers"][0]["site"] == "BIR"
    assert json.loads(_text(res))["outliers"][0]["site"] == "BIR"


def test_g2_floor_is_an_error_result():
    res = _in_process(lambda c: c.call_tool(
        "find_outliers", {"dataset_id": DS, "min_events": 3}))
    assert res.is_error
    assert "[G2]" in _text(res)  # our gate fires, not just SDK validation


def test_g3_suppressed_over_mcp():
    res = _in_process(lambda c: c.call_tool(
        "get_site_profile", {"dataset_id": DS, "site": "ASH", "period": "2025-10"}))
    assert res.structured_content["labor_efficiency_pct"]["status"] == "SUPPRESSED"


def test_unknown_tool_is_an_error():
    res = mcp_server.handle_call("drop_tables", {"dataset_id": DS})
    assert res.is_error and "[G1]" in _text(res)


def test_path_dataset_rejected():
    res = mcp_server.handle_call("rank_sites", {"dataset_id": "../../etc"})
    assert res.is_error and "unknown dataset_id" in _text(res)


def test_none_arguments_hit_g1_not_a_crash():
    res = mcp_server.handle_call("rank_sites", None)
    assert res.is_error and "[G1]" in _text(res)


# --- G5 --------------------------------------------------------------------------

def test_kill_switch(monkeypatch):
    monkeypatch.setenv(gates.KILL_SWITCH_ENV, "1")
    res = mcp_server.handle_call("rank_sites", {"dataset_id": DS})
    assert res.is_error and "[G5]" in _text(res)


def test_runaway_guard(monkeypatch):
    monkeypatch.setattr(mcp_server, "_calls", mcp_server.MAX_CALLS_PER_PROCESS)
    res = mcp_server.handle_call("rank_sites", {"dataset_id": DS})
    assert res.is_error and "call limit" in _text(res)


def test_trace_logs_calls_without_payloads(monkeypatch, tmp_path):
    p = tmp_path / "mcp.jsonl"
    monkeypatch.setenv("FOA_MCP_TRACE", str(p))
    mcp_server.handle_call("rank_sites", {"dataset_id": DS})
    rec = json.loads(p.read_text().splitlines()[-1])
    assert rec["name"] == "rank_sites" and rec["ok"] is True
    assert "result" not in rec and "args" not in rec


# --- the real thing: stdio subprocess, as Claude Code launches it ----------------

def test_stdio_subprocess_end_to_end():
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "src.agent.mcp_server"],
        env={**os.environ, "PYTHONPATH": str(REPO)},
        cwd=str(REPO),
    )

    async def go():
        async with Client(params) as c:
            listed = await c.list_tools()
            res = await c.call_tool("find_outliers", {"dataset_id": DS})
            return listed, res

    listed, res = _run(go)
    assert len(listed.tools) == len(tools.TOOLS)
    assert res.structured_content["outliers"][0]["site"] == "BIR"
