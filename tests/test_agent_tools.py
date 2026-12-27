"""Unit tests for the agent tool layer and the deterministic gates."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agent import gates, tools  # noqa: E402

DS = "seed:7"


# --- tool layer --------------------------------------------------------------

def test_every_tool_has_a_schema_and_vice_versa():
    assert {t["name"] for t in tools.TOOL_SCHEMAS} == set(tools.TOOLS)


def test_schemas_are_strict_compatible():
    for t in tools.TOOL_SCHEMAS:
        s = t["input_schema"]
        assert s["additionalProperties"] is False
        assert "dataset_id" in s["required"]


def test_load_dataset_matches_pipeline():
    r = tools.execute("load_dataset", {"dataset_id": DS})
    assert r["ok"]
    assert r["result"]["periods"] == 11
    assert r["result"]["blockers"] == 2


def test_dataset_allowlist_rejects_paths():
    for bad in ["../etc", "/tmp", "data/sample/../..", "seed:abc"]:
        r = tools.execute("rank_sites", {"dataset_id": bad})
        assert not r["ok"]
        assert "unknown dataset_id" in r["error"]


def test_unknown_site_lists_valid_sites():
    r = tools.execute("get_site_profile", {"dataset_id": DS, "site": "XYZ"})
    assert not r["ok"]
    assert "BIR" in r["error"]


# --- G1 schema -----------------------------------------------------------------

def test_g1_unknown_tool():
    r = tools.execute("drop_tables", {"dataset_id": DS})
    assert r["gate"] == "G1"


def test_g1_extra_argument():
    r = tools.execute("rank_sites", {"dataset_id": DS, "path": "/etc"})
    assert r["gate"] == "G1"


def test_g1_wrong_type():
    r = tools.execute("find_outliers", {"dataset_id": DS, "min_events": "20"})
    assert r["gate"] == "G1"


def test_g1_bool_is_not_a_number():
    r = tools.execute("find_outliers", {"dataset_id": DS, "threshold": True})
    assert r["gate"] == "G1"


# --- G2 floors -----------------------------------------------------------------

@pytest.mark.parametrize("args", [
    {"min_events": 3},
    {"threshold": 0.5},
    {"threshold": 50.0},
])
def test_g2_floors(args):
    r = tools.execute("find_outliers", {"dataset_id": DS, **args})
    assert r["gate"] == "G2"


# --- G3 suppression --------------------------------------------------------------

def test_g3_suppressed_period_returns_status_not_number():
    r = tools.execute("get_site_profile",
                      {"dataset_id": DS, "site": "ASH", "period": "2025-10"})
    assert r["ok"]
    assert r["result"]["labor_efficiency_pct"]["status"] == "SUPPRESSED"


def test_g3_clean_period_returns_number():
    r = tools.execute("get_site_profile",
                      {"dataset_id": DS, "site": "ASH", "period": "2025-01"})
    assert isinstance(r["result"]["labor_efficiency_pct"], float)


def test_g3_leak_detector_fires():
    leaked = {"site": "ASH", "period": "2025-10", "labor_efficiency_pct": 233.0}
    with pytest.raises(gates.GateViolation) as e:
        gates.check_no_suppressed_leak(leaked, {"2025-10/ASH"})
    assert e.value.gate == "G3"


# --- G5 limits -----------------------------------------------------------------

def test_g5_budget():
    b = gates.CallBudget(max_calls=2)
    b.consume()
    b.consume()
    with pytest.raises(gates.GateViolation) as e:
        b.consume()
    assert e.value.gate == "G5"


def test_g5_kill_switch(monkeypatch):
    assert gates.agent_enabled()
    monkeypatch.setenv(gates.KILL_SWITCH_ENV, "1")
    assert not gates.agent_enabled()
