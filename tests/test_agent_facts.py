"""G4 v2 (C2): fact index built from real tool results on seed:7."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agent import tools  # noqa: E402
from src.agent.facts import (  # noqa: E402
    ALL, COMPANY, FactConflict, FactIndex, build_index,
)

DS = "seed:7"


def ex(name, **kw):
    return tools.execute(name, {"dataset_id": DS, **kw})


@pytest.fixture(scope="module")
def idx():
    return build_index([
        ex("load_dataset"), ex("rank_sites"), ex("find_outliers"),
        ex("get_site_profile", site="ASH"),
        ex("get_site_profile", site="ASH", period="2025-10"),
        ex("get_site_profile", site="ASH", period="2025-08"),
        ex("compare_reason_mix", site="BIR"),
        ex("get_data_quality"),
    ])


def test_same_metric_different_sites_are_different_facts(idx):
    # The swap case: BIR's dollars are not ELM's.
    assert idx.get("BIR", "missed_usd").value == 114958
    assert idx.get("ELM", "missed_usd").value == 245220


def test_company_facts_and_alias(idx):
    assert idx.get(COMPANY, "missed_usd").value == 1289917
    # rank_sites says company_controllable_share_pct; load_dataset says
    # controllable_share_pct. Same fact, one key, no conflict.
    assert idx.get(COMPANY, "controllable_share_pct").value == 35.0


def test_outlier_fields(idx):
    assert idx.get("BIR", "multiple_of_company").value == 2.10
    assert idx.get("BIR", "largest_controllable_cause_share_pct").value == 21.1


def test_period_scoped_facts(idx):
    assert idx.get("ASH", "labor_efficiency_pct", ALL).value == 87.2
    assert idx.get("ASH", "completions", "2025-08") is not None
    assert idx.get("ASH", "completions", "2025-08").period == "2025-08"


def test_reason_shares(idx):
    assert idx.get("BIR", "reason_share_pct:Wrong Specification").value == 14.0
    assert idx.get(COMPANY, "reason_share_pct:Wrong Specification").value == 7.6


def test_lookup_normalizes_site_case(idx):
    assert idx.get("bir", "missed_usd").value == 114958


# --- misses: no such fact ----------------------------------------------------

def test_missing_fact_is_none(idx):
    assert idx.get("ZZZ", "missed_usd") is None
    assert idx.get("BIR", "no_such_metric") is None
    assert idx.get("BIR", "missed_usd", "2025-10") is None  # never fetched


def test_suppressed_metric_is_not_a_fact(idx):
    assert idx.get("ASH", "labor_efficiency_pct", "2025-10") is None
    assert idx.get("ASH", "revenue_usd", "2025-10") is not None


def test_booleans_and_messages_are_not_facts(idx):
    assert idx.get("BIR", "low_sample") is None
    # get_data_quality messages carry numbers (e.g. 804 hours): not facts.
    assert all(f.value != 804 for f in idx.facts())


def test_error_results_are_ignored():
    bad = ex("find_outliers", min_events=3)
    assert bad["ok"] is False
    assert len(build_index([bad])) == 0


def test_conflicting_values_raise():
    idx = FactIndex()
    idx.add("BIR", "missed_usd", None, 1)
    idx.add("BIR", "missed_usd", None, 1)  # same value: fine
    with pytest.raises(FactConflict):
        idx.add("BIR", "missed_usd", None, 2)
