"""G4 unit tests: what a final answer may and may not contain."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agent.answer import MAX_FACTS, compose  # noqa: E402
from src.agent.facts import FactIndex  # noqa: E402
from src.agent.gates import GateViolation  # noqa: E402

PERIODS = ["2025-08", "2025-10"]


@pytest.fixture
def idx():
    i = FactIndex()
    i.add("BIR", "missed_usd", None, 114958)
    i.add("ELM", "missed_usd", None, 245220)
    i.add("BIR", "completions", "2025-08", 12)
    i.add("BIR", "reason_share_pct:Parts Unavailable", None, 4.25)
    i.add("BIR", "unlabelled_metric", None, 5)
    return i


def ref(site="BIR", metric="missed_usd", period="ALL"):
    return {"site": site, "metric": metric, "period": period}


def sub(summary="BIR is flagged.", facts=()):
    return {"summary": summary, "facts": list(facts)}


def test_each_fact_carries_its_site_metric_and_period(idx):
    out = compose(sub(facts=[ref(), ref("ELM"), ref("BIR", "completions", "2025-08")]),
                  idx, PERIODS)
    assert "- BIR, lost revenue: $114,958" in out
    assert "- ELM, lost revenue: $245,220" in out
    assert "- BIR (2025-08), completed jobs: 12" in out


def test_period_ids_are_allowed_in_prose(idx):
    assert "2025-10" in compose(sub("2025-10 is suppressed."), idx, PERIODS)


@pytest.mark.parametrize("summary", [
    "BIR lost $114,958.", "About 50% is controllable.", "It is 1.8× the rate.",
    "BIR lost four hundred thousand dollars.", "Twice the company rate.",
    "Half is controllable.", "It lost a fifth of revenue.",
    "Two-tenths is controllable.", "Nearly a twentieth is.", "Roughly ½ is controllable.", "2025-12 was bad.",
    "2025-10-99 was bad.", "Sites: ３ flagged.", "", "   ",
])
def test_bad_summaries_are_rejected(idx, summary):
    with pytest.raises(GateViolation) as e:
        compose(sub(summary), idx, PERIODS)
    assert e.value.gate == "G4"


@pytest.mark.parametrize("submission", [
    None, [], {}, {"summary": "x"}, {**sub(), "extra": 1},
    {"summary": 5, "facts": []}, {"summary": "x", "facts": "BIR"},
    sub(facts=["BIR"]), sub(facts=[{"site": "BIR"}]),
    sub(facts=[ref(metric=None)]),
    sub(facts=[ref(site="ZZZ")]), sub(facts=[ref(period="2025-10")]),
    sub(facts=[ref(metric="unlabelled_metric")]),
    sub(facts=[ref()] * (MAX_FACTS + 1)),
])
def test_malformed_or_unknown_facts_are_rejected(idx, submission):
    with pytest.raises(GateViolation) as e:
        compose(submission, idx, PERIODS)
    assert e.value.gate == "G4"
