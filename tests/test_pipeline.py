"""Tests for the ingest → validate → analyze pipeline.

The generator plants five specific defects; these tests assert that each one is
either handled or reported, because a loader that silently drops rows produces
an analysis that looks correct and is not.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import analyze, ingest, validate  # noqa: E402
from src.generate_sample_data import build  # noqa: E402
from src.schema import Reason  # noqa: E402
from src.validate import Severity  # noqa: E402


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("wb")
    build(d, seed=7)
    return ingest.load_directory(d)


@pytest.fixture(scope="module")
def result(data):
    return analyze.run(data, validate.run(data))


# --- defect 2: site rename -------------------------------------------------

def test_renamed_site_is_unified(data):
    """OAK becomes OKW mid-year; both must resolve to one site."""
    assert "OKW" in data.sites
    assert "OAK" not in data.sites


def test_renamed_site_has_full_year_of_records(data):
    okw = [sp for sp in data.site_periods if sp.site == "OKW"]
    assert len(okw) == len(data.periods)


# --- defect 4: missing period ----------------------------------------------

def test_missing_period_is_reported(data):
    findings = validate.run(data)
    codes = {(f.code, f.scope) for f in findings}
    assert ("PERIOD_MISSING", "2025-04") in codes


# --- defect 3: corrupt labor data ------------------------------------------

def test_inverted_hours_are_blocking(data):
    findings = validate.run(data)
    blockers = [f for f in findings if f.severity is Severity.BLOCKER]
    assert blockers, "inverted standard/actual hours must block"
    assert all(f.code == "LABOR_INVERTED" for f in blockers)


def test_suppressed_scopes_excluded_from_labor(result):
    """No site may report a labor efficiency above 100%."""
    for s in result.sites.values():
        if s.labor_efficiency is not None:
            assert 0 < s.labor_efficiency <= 1.0


def test_suppression_does_not_drop_revenue(data, result):
    """Blocking a labor metric must not remove the period's revenue."""
    total = sum(sp.revenue for sp in data.site_periods)
    assert result.company.revenue == pytest.approx(total)


# --- defect 1 & 5: sheet drift, late openings ------------------------------

def test_all_periods_loaded(data):
    assert len(data.periods) == 11  # 12 minus the planted gap


def test_renamed_sheet_still_loads_missed_jobs(data):
    """The missed-jobs sheet changes name mid-year; no period may load empty."""
    assert {e.period for e in data.events} == set(data.periods)


def test_period_gaps_cross_a_year_boundary():
    assert validate._expected_period_gaps(["2024-11", "2025-02"]) == [
        "2024-12", "2025-01"]


def test_late_opening_sites_have_fewer_records(data):
    counts = {}
    for sp in data.site_periods:
        counts[sp.site] = counts.get(sp.site, 0) + 1
    assert counts["YEW"] < counts["ASH"]


# --- analysis --------------------------------------------------------------

def test_reason_shares_sum_to_one(result):
    c = result.company
    total = sum(c.by_reason.values())
    assert total == pytest.approx(c.missed_total)


def test_controllable_partition_is_exhaustive():
    ctrl = {r for r in Reason if r.controllable}
    exog = {r for r in Reason if not r.controllable}
    assert ctrl | exog == set(Reason)
    assert not (ctrl & exog)


def test_company_controllable_share_between_zero_and_one(result):
    assert 0 <= result.company.controllable_share <= 1


def test_low_sample_sites_are_not_flagged(result):
    flagged = {s.site for s, _ in result.outliers()}
    assert not (flagged & result.low_sample())


def test_outlier_ratio_matches_definition(result):
    base = result.company.controllable_share
    for site, ratio in result.outliers():
        assert ratio == pytest.approx(site.controllable_share / base)
        assert ratio >= 1.5
