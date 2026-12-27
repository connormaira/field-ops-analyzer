"""Generate synthetic period workbooks with deliberate defects.

Every figure comes from a seeded random generator. Site codes are tree names,
job IDs are a running count, and the volumes, prices and rates below are
invented round numbers, not estimates of any real operation.

Planted defects, so the loader and validator have something to handle:

  1. A sheet name drifts mid-year    ("Missed Jobs" -> "MissedJobs")
  2. A site is renamed mid-year      ("OAK" -> "OKW")
  3. One period has corrupt hours    (standard > actual)
  4. One period is missing entirely  (a gap in the series)
  5. Two sites open mid-year         (no rows before their launch period)
"""

from __future__ import annotations

import random
from pathlib import Path

from openpyxl import Workbook

from .schema import Reason

PERIODS = [f"2025-{m:02d}" for m in range(1, 13)]

MISSING_PERIOD = "2025-04"        # defect 4
CORRUPT_HOURS_PERIOD = "2025-10"  # defect 3
CORRUPT_HOURS_SITES = {"ASH", "FIR"}
SHEET_DRIFT_AT = 5                # defect 1: period index
RENAME_AT = 7                     # defect 2: period index

JOBS_PER_MONTH = 100
JOB_PRICE = 2_000
HOURS_PER_JOB = 8
MISSED_RATE = 0.10

# site -> (launch period index, scale factor, controllable skew 0..1)
SITES = {
    "ASH": (0, 1.00, 0.30),
    "OAK": (0, 0.80, 0.30),   # defect 2: renamed to OKW at RENAME_AT
    "ELM": (0, 1.10, 0.30),
    "FIR": (0, 0.60, 0.30),
    "BIR": (0, 0.50, 0.70),   # the outlier this tool is built to surface
    "CED": (0, 0.90, 0.30),
    "PIN": (0, 0.70, 0.30),
    "LAR": (8, 0.40, 0.30),   # opens late
    "YEW": (10, 0.30, 0.30),  # opens later
}

RENAMES = {"OAK": "OKW"}

NOTES = {
    Reason.SPECIFICATION: ["Wrong part listed on order", "Order details incomplete"],
    Reason.SCHEDULING: ["No crew available", "Double-booked"],
    Reason.WORKMANSHIP: ["Work not finished", "Failed inspection"],
    Reason.PARTS: ["Part out of stock", "Part arrived damaged"],
    Reason.SITE: ["No site access", "Site not prepared"],
    Reason.CUSTOMER: ["Customer cancelled", "Customer asked to reschedule"],
}


def _site_code(site: str, period_idx: int) -> str:
    if site in RENAMES and period_idx >= RENAME_AT:
        return RENAMES[site]
    return site


def _pick_reason(rng: random.Random, skew: float) -> Reason:
    """`skew` is the probability mass placed on controllable causes."""
    controllable = [r for r in Reason if r.controllable]
    exogenous = [r for r in Reason if not r.controllable]
    pool = controllable if rng.random() < skew else exogenous
    return rng.choice(pool)


def build(out_dir: Path, seed: int = 7) -> list[Path]:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    job_no = 0

    for idx, period in enumerate(PERIODS):
        if period == MISSING_PERIOD:
            continue  # defect 4: gap in the series

        wb = Workbook()
        wb.remove(wb.active)

        totals = wb.create_sheet("Site Totals")
        totals.append(
            ["Site", "Completions", "Revenue", "Actual Hours", "Standard Hours"]
        )
        missed = wb.create_sheet(
            "MissedJobs" if idx >= SHEET_DRIFT_AT else "Missed Jobs"
        )
        missed.append(["Period", "Site", "Job ID", "Revenue", "Reason", "Note"])

        for site, (launch, scale, skew) in SITES.items():
            if idx < launch:
                continue  # defect 5: site not open yet

            code = _site_code(site, idx)
            completions = max(1, round(rng.gauss(JOBS_PER_MONTH * scale, 5)))
            revenue = round(completions * rng.gauss(JOB_PRICE, 100), 2)
            actual = round(completions * rng.gauss(HOURS_PER_JOB, 0.5), 1)
            standard = round(actual * rng.uniform(0.75, 0.95), 1)
            if period == CORRUPT_HOURS_PERIOD and site in CORRUPT_HOURS_SITES:
                actual = round(standard / 2, 1)  # defect 3: standard > actual
            totals.append([code, completions, revenue, actual, standard])

            for _ in range(max(0, round(rng.gauss(completions * MISSED_RATE, 1)))):
                reason = _pick_reason(rng, skew)
                job_no += 1
                missed.append([
                    period, code, f"JOB-{job_no:05d}",
                    round(rng.gauss(JOB_PRICE, 300), 2),
                    reason.value, rng.choice(NOTES[reason]),
                ])

        path = out_dir / f"field_ops_{period}.xlsx"
        wb.save(path)
        written.append(path)

    return written


if __name__ == "__main__":  # pragma: no cover
    paths = build(Path("data/sample"))
    print(f"wrote {len(paths)} workbooks to data/sample/")
