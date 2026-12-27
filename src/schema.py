"""Domain vocabulary for multi-site field-service operations.

Deliberately generic. Any business that dispatches crews to complete scheduled
jobs — installation, repair, delivery, field service — produces this shape of
data: jobs that were scheduled, jobs that completed, and jobs that were
missed, each with a reason.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Reason(str, Enum):
    """Why a scheduled job did not complete.

    Reason codes are split into two families because the split is the whole
    point of the analysis: some causes a site controls, and some it does not.
    Comparing raw lost revenue across sites of different sizes tells you
    almost nothing. Comparing the *mix* tells you where to intervene.
    """

    SPECIFICATION = "Wrong Specification"
    SCHEDULING = "Crew Scheduling"
    WORKMANSHIP = "Incomplete Work"
    PARTS = "Parts Unavailable"
    SITE = "Site Not Ready"
    CUSTOMER = "Customer Cancelled"

    @property
    def controllable(self) -> bool:
        """True when the operator could plausibly have prevented it.

        A site that is not ready and a customer who cancels are outside the
        operator's control. The other four are process failures upstream.
        """
        return self in {
            Reason.SPECIFICATION,
            Reason.SCHEDULING,
            Reason.WORKMANSHIP,
            Reason.PARTS,
        }


CONTROLLABLE = [r for r in Reason if r.controllable]
EXOGENOUS = [r for r in Reason if not r.controllable]


@dataclass(frozen=True)
class MissedJob:
    """One scheduled job that did not complete."""

    period: str
    site: str
    job_id: str
    revenue: float
    reason: Reason
    note: str = ""


@dataclass(frozen=True)
class SitePeriod:
    """One site's operating result for one period."""

    period: str
    site: str
    completions: int
    revenue: float
    actual_hours: float
    standard_hours: float

    @property
    def labor_efficiency(self) -> float | None:
        if not self.actual_hours:
            return None
        return self.standard_hours / self.actual_hours

    @property
    def revenue_per_job(self) -> float | None:
        if not self.completions:
            return None
        return self.revenue / self.completions
