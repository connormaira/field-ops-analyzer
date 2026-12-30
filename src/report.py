"""Render the analysis as Markdown.

Deterministic. Every number here comes from `analyze.py`; nothing is inferred
or estimated at render time. Narrative generation, if enabled, is a separate
optional step in `narrate.py` and never touches the arithmetic.
"""

from __future__ import annotations

from .analyze import MIN_EVENTS, Analysis
from .schema import Reason
from .validate import Severity


def _pct(x: float | None) -> str:
    return "—" if x is None else f"{x * 100:.1f}%"


def _usd(x: float) -> str:
    return f"${x:,.0f}"


def render(a: Analysis) -> str:
    L: list[str] = []
    c = a.company

    L.append("# Multi-Site Missed-Job Analysis")
    L.append("")
    L.append(
        f"**Coverage:** {len(a.sites)} sites · {c.completions:,} completions · "
        f"{_usd(c.revenue)} revenue · {c.missed_jobs:,} missed jobs "
        f"worth {_usd(c.missed_total)} ({_pct(c.missed_rate)} of revenue)"
    )
    L.append("")

    blockers = [f for f in a.findings if f.severity is Severity.BLOCKER]
    warnings = [f for f in a.findings if f.severity is Severity.WARNING]

    L.append("## Data quality")
    L.append("")
    if blockers:
        L.append(
            f"**{len(blockers)} blocking issue(s).** Labor metrics are "
            f"suppressed for {len(a.suppressed_labor)} site-period(s); every "
            "other figure in this report is unaffected."
        )
        L.append("")
        L.append("| Scope | Issue |")
        L.append("|---|---|")
        for f in blockers[:10]:
            L.append(f"| `{f.scope}` | {f.message} |")
        if len(blockers) > 10:
            L.append(f"| … | {len(blockers) - 10} more |")
    else:
        L.append("No blocking issues.")
    L.append("")
    if warnings:
        L.append(f"<details><summary>{len(warnings)} warning(s)</summary>")
        L.append("")
        for f in warnings[:25]:
            scope = f" (`{f.scope}`)" if f.scope else ""
            L.append(f"- **{f.code}**{scope} — {f.message}")
        if len(warnings) > 25:
            L.append(f"- {len(warnings) - 25} more not shown")
        L.append("")
        L.append("</details>")
        L.append("")

    L.append("## Company baseline — lost revenue by cause")
    L.append("")
    L.append("| Cause | Controllable | Dollars | Events | Share |")
    L.append("|---|---|---:|---:|---:|")
    for r in sorted(Reason, key=lambda r: -c.by_reason.get(r, 0.0)):
        v = c.by_reason.get(r, 0.0)
        n = c.events_by_reason.get(r, 0)
        share = v / c.missed_total if c.missed_total else 0
        L.append(
            f"| {r.value} | {'yes' if r.controllable else 'no'} | "
            f"{_usd(v)} | {n:,} | {share * 100:.1f}% |"
        )
    L.append("")
    L.append(
        f"**Controllable causes account for {_pct(c.controllable_share)} of "
        "company lost revenue.** This is the baseline every site is measured "
        "against below."
    )
    L.append("")

    L.append("## Site concentration")
    L.append("")
    L.append(
        "Ranked by the share of lost revenue attributable to controllable causes, "
        "not by dollars. A small site with a bad mix ranks above a large site "
        "with a normal one — which is the point."
    )
    L.append("")
    low = a.low_sample()
    L.append(
        "| Site | Events | Lost revenue | % of revenue | Controllable | "
        "vs company | Labor eff. |"
    )
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    base = c.controllable_share or 1
    for s in a.ranked_by_controllable():
        ratio = s.controllable_share / base
        if s.site in low:
            mark, note = "", " ᵃ"
        else:
            mark, note = (" ⚑" if ratio >= 1.5 else ""), ""
        L.append(
            f"| **{s.site}**{mark} | {s.missed_jobs}{note} | "
            f"{_usd(s.missed_total)} | {_pct(s.missed_rate)} | "
            f"{_pct(s.controllable_share)} | {ratio:.2f}× | "
            f"{_pct(s.labor_efficiency)} |"
        )
    L.append("")
    if low:
        L.append(
            f"ᵃ Below the {MIN_EVENTS}-event minimum. Ratio shown for "
            "completeness but not flagged — at this sample size a single "
            f"period can move it. Low-sample sites: {', '.join(sorted(low))}."
        )
        L.append("")

    outliers = a.outliers()
    if outliers:
        L.append("## Flagged sites")
        L.append("")
        for s, ratio in outliers:
            L.append(
                f"### {s.site} — {ratio:.2f}× the company controllable rate"
            )
            L.append("")
            L.append("| Cause | Dollars | Events | Site share | Company share |")
            L.append("|---|---:|---:|---:|---:|")
            for r in sorted(Reason, key=lambda r: -s.by_reason.get(r, 0.0)):
                if not s.by_reason.get(r):
                    continue
                comp_share = (
                    c.by_reason.get(r, 0.0) / c.missed_total
                    if c.missed_total else 0
                )
                L.append(
                    f"| {r.value} | {_usd(s.by_reason[r])} | "
                    f"{s.events_by_reason.get(r, 0)} | "
                    f"{s.share_of(r) * 100:.1f}% | {comp_share * 100:.1f}% |"
                )
            L.append("")
            top = max(
                (r for r in Reason if r.controllable),
                key=lambda r: s.by_reason.get(r, 0.0),
            )
            L.append(
                f"Largest controllable cause: **{top.value}** at "
                f"{_usd(s.by_reason.get(top, 0.0))} across "
                f"{s.events_by_reason.get(top, 0)} events."
            )
            L.append("")
    else:
        L.append("## Flagged sites")
        L.append("")
        L.append(
            "No site with a sufficient sample exceeds 1.5× the company "
            "controllable rate."
        )
        L.append("")

    L.append("---")
    L.append("")
    L.append(
        "*Generated by field-ops-analyzer. All figures computed "
        "deterministically from the source workbooks; no values are estimated.*"
    )
    return "\n".join(L)
