"""Offline harness tests with a fake Anthropic client. No API calls."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agent import gates, harness, tools  # noqa: E402

DS = "seed:7"


def text(t):
    return NS(type="text", text=t)


def call(name, args, id_="tu_1"):
    return NS(type="tool_use", id=id_, name=name, input=args)


def resp(content, stop):
    return NS(content=content, stop_reason=stop, model="fake",
              usage=NS(input_tokens=10, output_tokens=5))


class FakeClient:
    """Replays scripted responses and records every request it receives."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.requests = []
        self.beta = NS(messages=NS(create=self._create))

    def _create(self, **kw):
        # Snapshot: the harness appends to the same list after the call,
        # while the real SDK serializes the request at call time.
        self.requests.append({**kw, "messages": list(kw["messages"])})
        return self._responses.pop(0)


OUTLIER_CALL = call("find_outliers", {"dataset_id": DS})


def fact(site, metric, period="ALL"):
    return {"site": site, "metric": metric, "period": period}


def submit(summary, *facts, id_="tu_s"):
    return call("submit_answer", {"summary": summary, "facts": list(facts)}, id_)


GOOD = submit("BIR is flagged.", fact("BIR", "controllable_share_pct"))
GOOD_ANSWER = "BIR is flagged.\n\n- BIR, controllable share of lost revenue: 73.6%"


def test_happy_path_grounded_answer():
    c = FakeClient([resp([OUTLIER_CALL], "tool_use"),
                    resp([GOOD], "tool_use")])
    r = harness.run("q", DS, client=c)
    assert r.status == "ok"
    assert r.answer == GOOD_ANSWER
    assert [n for n, _ in r.run.calls] == ["find_outliers"]
    assert r.input_tokens == 20


def test_request_shape():
    c = FakeClient([resp([submit("No figures here.")], "tool_use")])
    harness.run("q", DS, client=c)
    req = c.requests[0]
    assert req["model"] == harness.DEFAULT_MODEL
    assert req["fallbacks"] == "default"
    assert harness.FALLBACK_BETA in req["betas"]
    assert all(t["strict"] for t in req["tools"])
    assert "tool_choice" not in req  # forced tool choice 400s on this model


def _keywords(node):
    if isinstance(node, dict):
        for k, v in node.items():
            yield k
            yield from _keywords(v)
    elif isinstance(node, list):
        for v in node:
            yield from _keywords(v)


def test_request_schemas_have_no_numeric_bounds():
    # The API answers a strict schema that has these with a 400.
    c = FakeClient([resp([submit("No figures here.")], "tool_use")])
    harness.run("q", DS, client=c)
    for t in c.requests[0]["tools"]:
        assert not {"minimum", "maximum", "multipleOf"} & set(
            _keywords(t["input_schema"])), t["name"]


def test_bounds_are_described_to_the_model_and_kept_for_g2():
    sent = {t["name"]: t for t in harness._api_tools()}
    props = sent["find_outliers"]["input_schema"]["properties"]
    assert "at least 1.0 and at most 5.0" in props["threshold"]["description"]
    assert "at least 20" in props["min_events"]["description"]
    for args in ({"threshold": 0.5}, {"threshold": 9}, {"min_events": 3}):
        r = tools.execute("find_outliers", {"dataset_id": DS, **args})
        assert r["gate"] == "G2", args


def test_tool_result_sent_back_matches_tool_use_id():
    c = FakeClient([resp([OUTLIER_CALL], "tool_use"),
                    resp([GOOD], "tool_use")])
    harness.run("q", DS, client=c)
    tool_msg = c.requests[1]["messages"][-1]
    assert tool_msg["role"] == "user"
    block = tool_msg["content"][0]
    assert block["tool_use_id"] == "tu_1"
    assert "BIR" in json.loads(block["content"])["outliers"][0]["site"]


def test_gate_violation_returned_as_error_result():
    bad = call("find_outliers", {"dataset_id": DS, "min_events": 3})
    c = FakeClient([resp([bad], "tool_use"),
                    resp([submit("The event floor is fixed.")], "tool_use")])
    r = harness.run("q", DS, client=c)
    block = c.requests[1]["messages"][-1]["content"][0]
    assert block["is_error"] is True
    assert r.run.results[0]["gate"] == "G2"
    assert r.status == "ok"


def test_ungrounded_answer_gets_one_retry_then_passes():
    c = FakeClient([resp([OUTLIER_CALL], "tool_use"),
                    resp([submit("BIR lost $999,999.")], "tool_use"),
                    resp([GOOD], "tool_use")])
    r = harness.run("q", DS, client=c)
    assert r.status == "ok"
    block = c.requests[2]["messages"][-1]["content"][0]
    assert block["is_error"] is True
    assert "$999,999" in block["content"]


def test_ungrounded_twice_fails_closed_to_report():
    c = FakeClient([resp([OUTLIER_CALL], "tool_use"),
                    resp([submit("BIR lost $999,999.")], "tool_use"),
                    resp([submit("BIR lost $888,888.")], "tool_use")])
    r = harness.run("q", DS, client=c)
    assert r.status == "fallback"
    assert r.answer.startswith("# Multi-Site Missed-Job Analysis")


def test_refusal_fails_closed():
    c = FakeClient([resp([], "refusal")])
    r = harness.run("q", DS, client=c)
    assert r.status == "refused"
    assert "Missed-Job Analysis" in r.answer


def test_api_error_fails_closed():
    class Boom:
        beta = NS(messages=NS(create=lambda **kw: (_ for _ in ()).throw(
            RuntimeError("network"))))
    r = harness.run("q", DS, client=Boom())
    assert r.status == "error"
    assert "Missed-Job Analysis" in r.answer


def _failing_client(exc):
    def create(**kw):
        raise exc
    return NS(beta=NS(messages=NS(create=create)))


def test_api_error_reason_is_reported_without_the_key():
    exc = RuntimeError("bad schema, key sk-ant-api03-SECRET_x-1")
    exc.status_code = 400
    r = harness.run("q", DS, client=_failing_client(exc))
    assert r.status == "error"
    assert "HTTP 400" in r.error and "bad schema" in r.error
    assert "SECRET" not in r.error + json.dumps(r.trace)


def test_non_http_error_reports_only_its_type():
    r = harness.run("q", DS, client=_failing_client(
        ValueError("Illegal header value b'SECRET'")))
    assert r.error == "ValueError"
    assert "SECRET" not in json.dumps(r.trace)


def test_missing_credentials_are_named():
    e = TypeError("Could not resolve authentication method. Expected ...")
    assert "set ANTHROPIC_API_KEY" in harness._describe_error(e)


def test_kill_switch_never_calls_model(monkeypatch):
    monkeypatch.setenv(gates.KILL_SWITCH_ENV, "1")
    c = FakeClient([])
    r = harness.run("q", DS, client=c)
    assert r.status == "disabled"
    assert c.requests == []


def test_budget_exhaustion_is_an_error_result():
    many = [call("rank_sites", {"dataset_id": DS}, id_=f"tu_{i}")
            for i in range(gates.MAX_TOOL_CALLS + 1)]
    c = FakeClient([resp(many, "tool_use"),
                    resp([submit("Stopped: budget reached.")], "tool_use")])
    r = harness.run("q", DS, client=c)
    gates_fired = [e.get("gate") for e in r.run.results]
    assert gates_fired.count("G5") == 1
    assert len(c.requests[1]["messages"][-1]["content"]) == len(many)


def test_runaway_loop_stops_at_max_turns():
    loop = [resp([call("rank_sites", {"dataset_id": DS}, id_=f"tu_{i}")],
                 "tool_use") for i in range(harness.MAX_TURNS)]
    r = harness.run("q", DS, client=FakeClient(loop))
    assert r.status == "fallback"


def test_trace_written(tmp_path):
    p = tmp_path / "trace.jsonl"
    c = FakeClient([resp([OUTLIER_CALL], "tool_use"),
                    resp([GOOD], "tool_use")])
    harness.run("q", DS, client=c, trace_path=p)
    events = [json.loads(line)["event"] for line in p.read_text().splitlines()]
    assert events[0] == "start" and events[-1] == "final"
    assert "tool_call" in events and "gate" in events


# --- G4: numbers must be tied to the right site -------------------------------

RANK_CALL = call("rank_sites", {"dataset_id": DS})
# 114,958 is BIR's missed_usd in seed:7; ELM's is 245,220.
SWAPPED = "ELM lost $114,958 to missed jobs."


@pytest.mark.parametrize("final", [
    resp([text(SWAPPED)], "end_turn"),
    resp([submit(SWAPPED)], "tool_use"),
    resp([submit(SWAPPED, fact("BIR", "missed_usd"))], "tool_use"),
])
def test_swap_site_dollars_never_reach_user(final):
    """The number is real but belongs to BIR."""
    c = FakeClient([resp([RANK_CALL], "tool_use"), final, final])
    r = harness.run("q", DS, client=c)
    assert r.status == "fallback"
    assert SWAPPED not in r.answer


def test_cited_fact_is_printed_under_its_own_site():
    c = FakeClient([resp([RANK_CALL], "tool_use"),
                    resp([submit("ELM lost the most.", fact("BIR", "missed_usd"))],
                         "tool_use")])
    r = harness.run("q", DS, client=c)
    assert "- BIR, lost revenue: $114,958" in r.answer


def test_plain_text_answer_is_not_shown():
    c = FakeClient([resp([text("All good.")], "end_turn")] * 2)
    r = harness.run("q", DS, client=c)
    assert r.status == "fallback"


def test_submission_in_same_turn_sees_that_turns_results():
    c = FakeClient([resp([GOOD, OUTLIER_CALL], "tool_use")])
    assert harness.run("q", DS, client=c).answer == GOOD_ANSWER


# --- several calls to one tool -------------------------------------------------

@pytest.mark.parametrize("first, second", [
    (call("find_outliers", {"dataset_id": DS, "threshold": 1.5}, "a"),
     call("find_outliers", {"dataset_id": DS, "threshold": 2.0}, "b")),
    (call("find_outliers", {"dataset_id": DS}, "a"),
     call("find_outliers", {"dataset_id": DS, "min_events": 30}, "b")),
    (call("get_data_quality", {"dataset_id": DS}, "a"),
     call("get_data_quality", {"dataset_id": DS, "severity": "BLOCKER"}, "b")),
])
def test_calls_that_differ_only_in_arguments_do_not_crash(first, second):
    client = FakeClient([
        resp([OUTLIER_CALL, first, second], "tool_use"), resp([GOOD], "tool_use")])
    r = harness.run("q", DS, client=client)
    assert (r.status, r.answer) == ("ok", GOOD_ANSWER)


def test_another_datasets_figures_cannot_be_cited():
    other = call("find_outliers", {"dataset_id": "seed:8"})
    client = FakeClient([resp([other], "tool_use"), resp([GOOD], "tool_use"),
                         resp([GOOD], "tool_use")])
    r = harness.run("q", DS, client=client)
    assert r.run.results[0]["gate"] == "G1"
    assert r.status == "fallback"


def test_conflicting_facts_fail_closed(monkeypatch):
    def conflict(_):
        raise harness.FactConflict("two values")
    monkeypatch.setattr(harness, "build_index", conflict)
    client = FakeClient([resp([OUTLIER_CALL], "tool_use"),
                         resp([GOOD], "tool_use"), resp([GOOD], "tool_use")])
    assert harness.run("q", DS, client=client).status == "fallback"


def test_null_optional_argument_means_the_default():
    env = tools.execute("find_outliers", {"dataset_id": DS, "threshold": None})
    assert env == tools.execute("find_outliers", {"dataset_id": DS})
