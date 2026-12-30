"""Load a directory of period workbooks into normalized records.

The loader assumes nothing about sheet naming or site codes staying stable
across periods, because in practice they don't. Anything it cannot resolve is
reported rather than silently dropped — a loader that quietly skips rows is
worse than one that fails, because the resulting analysis looks fine.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from openpyxl import load_workbook

from .schema import MissedJob, Reason, SitePeriod

# Site codes that refer to the same physical location across a rename.
SITE_ALIASES = {"OAK": "OKW"}

_PERIOD_RE = re.compile(r"(\d{4}-(?:0[1-9]|1[0-2]))")


def canonical_site(code: str) -> str:
    code = (code or "").strip().upper()
    return SITE_ALIASES.get(code, code)


def _find_sheet(wb, *candidates: str):
    """Resolve a sheet by trying exact names, then a normalized match.

    Handles the 'Missed Jobs' / 'MissedJobs' / 'Missed-Jobs' family without needing an
    exhaustive list of every spelling a workbook author has ever used.
    """
    for name in candidates:
        if name in wb.sheetnames:
            return wb[name]
    norm = {re.sub(r"[^a-z]", "", s.lower()): s for s in wb.sheetnames}
    for name in candidates:
        key = re.sub(r"[^a-z]", "", name.lower())
        if key in norm:
            return wb[norm[key]]
    return None


def _parse_reason(raw) -> Reason | None:
    if raw is None:
        return None
    text = str(raw).strip().lower()
    for r in Reason:
        if r.value.lower() == text:
            return r
    # Tolerate minor drift in how a reason was typed.
    squashed = re.sub(r"[^a-z]", "", text)
    for r in Reason:
        if re.sub(r"[^a-z]", "", r.value.lower()) == squashed:
            return r
    return None


@dataclass
class LoadResult:
    site_periods: list[SitePeriod] = field(default_factory=list)
    events: list[MissedJob] = field(default_factory=list)
    periods: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def sites(self) -> list[str]:
        return sorted({sp.site for sp in self.site_periods})


class LoadError(ValueError):
    """The input can't be loaded without guessing."""


SUMMARY_COLUMNS = ["Site", "Completions", "Revenue", "Actual Hours",
                   "Standard Hours"]
MISSED_COLUMNS = ["Site", "Revenue", "Reason"]


def _norm(v) -> str:
    return re.sub(r"[^a-z]", "", str(v or "").lower())


def _blank(v) -> bool:
    return v is None or not str(v).strip()


def _number(v) -> float | None:
    """A finite number, or None. Blank and 'nan' are not numbers, and not 0."""
    if isinstance(v, bool) or _blank(v):
        return None
    try:
        n = float(v)
    except (TypeError, ValueError):
        return None
    return n if math.isfinite(n) else None


def _records(ws, required: list[str], where: str, warnings: list[str]):
    """Yield (row number, {column: value}), finding columns by header name.

    Position is never assumed, so a reordered sheet can't put hours in the
    revenue column. A sheet without the needed headers is reported, not used.
    """
    wanted = {_norm(c) for c in required}
    columns = None
    for n, row in enumerate(ws.iter_rows(values_only=True), start=1):
        if all(_blank(v) for v in row):
            continue
        if columns is None:
            names = [_norm(v) for v in row]
            if wanted <= set(names):
                columns = {name: i for i, name in enumerate(names) if name}
            continue
        yield n, {name: row[i] if i < len(row) else None
                  for name, i in columns.items()}
    if columns is None:
        warnings.append(f"{where}: sheet not used; no header row with "
                        f"{', '.join(required)}")


def _load_summary(ws, name: str, period: str, result: LoadResult) -> None:
    for n, r in _records(ws, SUMMARY_COLUMNS, f"{name}, site totals",
                         result.warnings):
        completions, revenue = _number(r["completions"]), _number(r["revenue"])
        # Blank hours load as 0, which the validator blocks as LABOR_MISSING.
        hours = [0.0 if _blank(r[c]) else _number(r[c])
                 for c in ("actualhours", "standardhours")]
        if (_blank(r["site"]) or completions is None or revenue is None
                or None in hours or min(completions, *hours) < 0):
            result.warnings.append(
                f"{name}: site totals row {n} not used; "
                "a value is missing or not a valid number"
            )
            continue
        result.site_periods.append(SitePeriod(
            period=period,
            site=canonical_site(str(r["site"])),
            completions=int(completions),
            revenue=revenue,
            actual_hours=hours[0],
            standard_hours=hours[1],
        ))


def _load_missed(ws, name: str, period: str, result: LoadResult) -> None:
    for n, r in _records(ws, MISSED_COLUMNS, f"{name}, missed jobs",
                         result.warnings):
        reason, revenue = _parse_reason(r["reason"]), _number(r["revenue"])
        problem = (
            "no site" if _blank(r["site"])
            else f"unrecognized reason code {r['reason']!r}" if reason is None
            else f"lost revenue is {r['revenue']!r}" if revenue is None
            else None
        )
        if problem:
            result.warnings.append(
                f"{name}: missed-jobs row {n} not used; {problem}"
            )
            continue
        result.events.append(MissedJob(
            period=period,
            site=canonical_site(str(r["site"])),
            job_id=str(r.get("jobid") or ""),
            revenue=revenue,
            reason=reason,
            note=str(r.get("note") or ""),
        ))


def load_directory(path: Path) -> LoadResult:
    result = LoadResult()
    # '~$name.xlsx' is the lock file Excel leaves beside an open workbook.
    files = sorted(f for f in Path(path).glob("*.xls[xm]")
                   if not f.name.startswith(("~$", ".")))
    if not files:
        raise FileNotFoundError(f"no .xlsx/.xlsm workbooks found in {path}")

    by_period: dict[str, Path] = {}
    for f in files:
        m = _PERIOD_RE.search(f.stem)
        period = m.group(1) if m else f.stem
        if period in by_period:
            raise LoadError(
                f"two workbooks for {period}: {by_period[period].name} and "
                f"{f.name}. Keep one; using both would count the month twice"
            )
        by_period[period] = f

    for period, f in by_period.items():
        result.periods.append(period)
        wb = load_workbook(f, read_only=True, data_only=True)
        try:
            summary = _find_sheet(wb, "Site Totals", "Totals")
            if summary is None:
                result.warnings.append(f"{f.name}: no site totals sheet")
            else:
                _load_summary(summary, f.name, period, result)
            missed = _find_sheet(wb, "Missed Jobs")
            if missed is None:
                result.warnings.append(f"{f.name}: no missed-jobs sheet")
            else:
                _load_missed(missed, f.name, period, result)
        finally:
            wb.close()

    return result
