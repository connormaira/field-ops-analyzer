"""Data-quality gates that run before any metric is computed.

This module exists because of a specific failure mode: a corrupted export
produces numbers that are wrong but not obviously wrong, and those numbers end
up in a report someone acts on. A labor-efficiency figure above 100% is
arithmetically impossible, but it renders as a perfectly ordinary cell.

Findings are severity-tagged. `BLOCKER` means a downstream metric will be
wrong, and the analyzer suppresses that metric rather than publishing it.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .ingest import LoadResult


class Severity(str, Enum):
    BLOCKER = "BLOCKER"
    WARNING = "WARNING"
    INFO = "INFO"


@dataclass(frozen=True)
class Finding:
    severity: Severity
    code: str
    message: str
    scope: str = ""


def _expected_period_gaps(periods: list[str]) -> list[str]:
    """Months missing between the first and last YYYY-MM period loaded."""
    months = []
    for p in periods:
        try:
            year, month = p.split("-")
            months.append(int(year) * 12 + int(month) - 1)
        except ValueError:
            continue
    if not months:
        return []
    have = set(months)
    return [f"{n // 12}-{n % 12 + 1:02d}"
            for n in range(min(months), max(months) + 1) if n not in have]


def run(data: LoadResult) -> list[Finding]:
    findings: list[Finding] = []

    # 1. Impossible labor figures. Standard hours cannot exceed hours worked.
    for sp in data.site_periods:
        if sp.actual_hours > 0 and sp.standard_hours > sp.actual_hours:
            findings.append(Finding(
                Severity.BLOCKER,
                "LABOR_INVERTED",
                f"standard hours ({sp.standard_hours:,.0f}) exceed actual hours "
                f"({sp.actual_hours:,.0f}) — timesheet export is unreliable",
                scope=f"{sp.period}/{sp.site}",
            ))
        elif sp.completions > 0 and sp.actual_hours == 0:
            findings.append(Finding(
                Severity.BLOCKER,
                "LABOR_MISSING",
                f"{sp.completions} completions recorded with zero hours",
                scope=f"{sp.period}/{sp.site}",
            ))

    # 2. Gaps in the period series.
    for missing in _expected_period_gaps(data.periods):
        findings.append(Finding(
            Severity.WARNING,
            "PERIOD_MISSING",
            f"no workbook for {missing}; period totals exclude it",
            scope=missing,
        ))

    # 3. Anything the loader could not resolve.
    for w in data.warnings:
        findings.append(Finding(Severity.WARNING, "LOAD", w))

    # 4. Sites with missed jobs but no operating record, or the reverse.
    with_ops = {sp.site for sp in data.site_periods}
    with_events = {e.site for e in data.events}
    for site in sorted(with_events - with_ops):
        findings.append(Finding(
            Severity.WARNING, "ORPHAN_EVENTS",
            "missed jobs recorded for a site with no operating summary",
            scope=site,
        ))

    # 5. Non-positive revenue on a completed job.
    bad = [e for e in data.events if e.revenue <= 0]
    if bad:
        findings.append(Finding(
            Severity.WARNING, "NONPOSITIVE_REVENUE",
            f"{len(bad)} missed job(s) carry zero or negative revenue",
        ))

    findings.append(Finding(
        Severity.INFO, "COVERAGE",
        f"{len(data.periods)} periods, {len(data.sites)} sites, "
        f"{len(data.events):,} missed jobs, "
        f"{len(data.site_periods):,} site-period records",
    ))
    return findings


def blocked_scopes(findings: list[Finding]) -> set[str]:
    """Scopes whose labor metrics must be suppressed."""
    return {
        f.scope for f in findings
        if f.severity is Severity.BLOCKER and f.code.startswith("LABOR")
    }
