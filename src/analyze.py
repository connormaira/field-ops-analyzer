"""Compute the concentration metrics.

The central idea: ranking sites by lost revenue just ranks them by size.
The useful comparison is each site's *mix* of causes against the company mix.
A site losing 30% of its lost revenue to specification errors when the company
averages 10% has a specific, addressable upstream problem — regardless of
whether its absolute dollars are the largest or the smallest in the network.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from .ingest import LoadResult
from .schema import Reason
from .validate import Finding, blocked_scopes

# Minimum missed jobs before a site's concentration ratio is treated as
# signal rather than noise. Chosen so a single unlucky period cannot flag a
# site on its own.
MIN_EVENTS = 20


@dataclass
class SiteProfile:
    site: str
    missed_total: float = 0.0
    missed_jobs: int = 0
    revenue: float = 0.0
    completions: int = 0
    by_reason: dict[Reason, float] = field(default_factory=dict)
    events_by_reason: dict[Reason, int] = field(default_factory=dict)
    labor_efficiency: float | None = None
    labor_periods_used: int = 0

    @property
    def controllable_share(self) -> float:
        if not self.missed_total:
            return 0.0
        total = sum(v for r, v in self.by_reason.items() if r.controllable)
        return total / self.missed_total

    @property
    def missed_rate(self) -> float | None:
        """Lost revenue as a share of realized revenue."""
        if not self.revenue:
            return None
        return self.missed_total / self.revenue

    def share_of(self, reason: Reason) -> float:
        if not self.missed_total:
            return 0.0
        return self.by_reason.get(reason, 0.0) / self.missed_total


@dataclass
class Analysis:
    sites: dict[str, SiteProfile]
    company: SiteProfile
    findings: list[Finding]
    suppressed_labor: set[str]

    def ranked_by_controllable(self) -> list[SiteProfile]:
        return sorted(
            self.sites.values(), key=lambda s: -s.controllable_share
        )

    def outliers(
        self, threshold: float = 1.5, min_events: int = MIN_EVENTS
    ) -> list[tuple[SiteProfile, float]]:
        """Sites whose controllable share exceeds the company rate by
        `threshold`x or more, returned with the multiple.

        `min_events` guards against small-sample noise. A site with six
        missed jobs can show a 2x concentration on one unlucky month; the
        ratio is arithmetically correct and operationally meaningless. Sites
        below the threshold are still reported in the ranking table, marked as
        low-sample, but are not flagged for action.
        """
        base = self.company.controllable_share
        if not base:
            return []
        out = [
            (s, s.controllable_share / base)
            for s in self.sites.values()
            if s.missed_jobs >= min_events
            and s.controllable_share / base >= threshold
        ]
        return sorted(out, key=lambda t: -t[1])

    def low_sample(self, min_events: int = MIN_EVENTS) -> set[str]:
        return {
            s.site for s in self.sites.values() if s.missed_jobs < min_events
        }


def run(data: LoadResult, findings: list[Finding]) -> Analysis:
    suppressed = blocked_scopes(findings)

    sites: dict[str, SiteProfile] = defaultdict(lambda: SiteProfile(site=""))
    for code in data.sites:
        sites[code] = SiteProfile(site=code)

    # Operating totals, skipping labor for any scope the validator blocked.
    labor_num: dict[str, float] = defaultdict(float)
    labor_den: dict[str, float] = defaultdict(float)
    for sp in data.site_periods:
        p = sites[sp.site]
        p.revenue += sp.revenue
        p.completions += sp.completions
        scope = f"{sp.period}/{sp.site}"
        if scope in suppressed or sp.actual_hours <= 0:
            continue
        labor_num[sp.site] += sp.standard_hours
        labor_den[sp.site] += sp.actual_hours
        p.labor_periods_used += 1

    for code, p in sites.items():
        if labor_den[code]:
            p.labor_efficiency = labor_num[code] / labor_den[code]

    # Lost revenue by reason.
    for e in data.events:
        p = sites[e.site]
        p.missed_total += e.revenue
        p.missed_jobs += 1
        p.by_reason[e.reason] = p.by_reason.get(e.reason, 0.0) + e.revenue
        p.events_by_reason[e.reason] = p.events_by_reason.get(e.reason, 0) + 1

    company = SiteProfile(site="COMPANY")
    for p in sites.values():
        company.missed_total += p.missed_total
        company.missed_jobs += p.missed_jobs
        company.revenue += p.revenue
        company.completions += p.completions
        for r, v in p.by_reason.items():
            company.by_reason[r] = company.by_reason.get(r, 0.0) + v
        for r, n in p.events_by_reason.items():
            company.events_by_reason[r] = company.events_by_reason.get(r, 0) + n
    if sum(labor_den.values()):
        company.labor_efficiency = sum(labor_num.values()) / sum(labor_den.values())

    return Analysis(
        sites=dict(sites),
        company=company,
        findings=findings,
        suppressed_labor=suppressed,
    )
