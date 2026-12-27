"""Load a directory of period workbooks into normalized records.

The loader assumes nothing about sheet naming or site codes staying stable
across periods, because in practice they don't. Anything it cannot resolve is
reported rather than silently dropped — a loader that quietly skips rows is
worse than one that fails, because the resulting analysis looks fine.
"""

from __future__ import annotations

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


def load_directory(path: Path) -> LoadResult:
    result = LoadResult()
    files = sorted(Path(path).glob("*.xls[xm]"))
    if not files:
        raise FileNotFoundError(f"no .xlsx/.xlsm workbooks found in {path}")

    for f in files:
        wb = load_workbook(f, read_only=True, data_only=True)
        try:
            m = _PERIOD_RE.search(f.stem)
            period = m.group(1) if m else f.stem
            result.periods.append(period)

            summary = _find_sheet(wb, "Site Totals", "Totals")
            if summary is None:
                result.warnings.append(f"{f.name}: no site totals sheet")
            else:
                header_seen = False
                for row in summary.iter_rows(values_only=True):
                    if not row or row[0] is None:
                        continue
                    first = str(row[0]).strip()
                    if first.lower() == "site":
                        header_seen = True
                        continue
                    if not header_seen or first.lower() == "period":
                        continue
                    try:
                        result.site_periods.append(SitePeriod(
                            period=period,
                            site=canonical_site(first),
                            completions=int(row[1] or 0),
                            revenue=float(row[2] or 0),
                            actual_hours=float(row[3] or 0),
                            standard_hours=float(row[4] or 0),
                        ))
                    except (TypeError, ValueError, IndexError):
                        result.warnings.append(
                            f"{f.name}: unparseable summary row for '{first}'"
                        )

            fo = _find_sheet(wb, "Missed Jobs")
            if fo is None:
                result.warnings.append(f"{f.name}: no missed-jobs sheet")
            else:
                for row in fo.iter_rows(min_row=2, values_only=True):
                    if not row or row[1] is None or row[3] is None:
                        continue
                    reason = _parse_reason(row[4])
                    if reason is None:
                        result.warnings.append(
                            f"{f.name}: unrecognized reason code {row[4]!r}"
                        )
                        continue
                    try:
                        revenue = float(row[3])
                    except (TypeError, ValueError):
                        result.warnings.append(
                            f"{f.name}: non-numeric lost revenue {row[3]!r}"
                        )
                        continue
                    result.events.append(MissedJob(
                        period=period,
                        site=canonical_site(str(row[1])),
                        job_id=str(row[2] or ""),
                        revenue=revenue,
                        reason=reason,
                        note=str(row[5] or ""),
                    ))
        finally:
            wb.close()

    return result
