"""G4: the model picks which facts to cite; code writes every number.

A final answer is a submission: a prose `summary` that contains no figures,
plus a list of fact references (site, metric, period). Each reference is
looked up in the FactIndex and printed by code next to its own site, metric
and period. The model therefore cannot invent a number, and cannot move a
real number to the wrong site.

What this does not check: a wrong claim made in words alone ("ELM is worst").
"""

from __future__ import annotations

import re
from typing import Any, Iterable

from . import gates
from .facts import ALL, COMPANY, REASON_PREFIX, FactIndex, key

MAX_FACTS = 12

_PCT, _USD, _INT, _MULT = "{:.1f}%", "${:,.0f}", "{:,.0f}", "{:.2f}×"

# metric -> (label, format). A metric that is not listed cannot be cited.
METRICS = {
    "completions": ("completed jobs", _INT),
    "revenue_usd": ("revenue", _USD),
    "missed_jobs": ("missed jobs", _INT),
    "missed_usd": ("lost revenue", _USD),
    "missed_rate_pct": ("lost revenue as a share of revenue", _PCT),
    "controllable_share_pct": ("controllable share of lost revenue", _PCT),
    "multiple_of_company": ("multiple of the company controllable rate", _MULT),
    "largest_controllable_cause_share_pct":
        ("share from its largest controllable cause", _PCT),
    "labor_efficiency_pct": ("labor efficiency", _PCT),
    "periods": ("periods covered", _INT),
    "min_events": ("minimum events before a site is flagged", _INT),
    "blockers": ("blocking data issues", _INT),
}

SUBMIT_TOOL = {
    "name": "submit_answer",
    "description": (
        "Submit the final answer. `summary` is prose with no figures, in "
        "digits or in words. List every figure the reader needs in `facts`; "
        "each is looked up and printed under your summary with its site and "
        "metric. Only facts your tool calls returned can be cited."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "summary": {"type": "string"},
            "facts": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "site": {"type": "string",
                                 "description": f"Site code, or {COMPANY}."},
                        "metric": {"type": "string",
                                   "description": "One of: "
                                   + ", ".join(METRICS)
                                   + f"; or {REASON_PREFIX}<Reason>."},
                        "period": {"type": "string",
                                   "description": f"Period id, or {ALL}."},
                    },
                    "required": ["site", "metric", "period"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["summary", "facts"],
        "additionalProperties": False,
    },
}

# 'one' is left out: it is usually a pronoun ("the one site ...").
_NUMBER_WORDS = re.compile(
    r"\b(zero|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"\w+teen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundreds?|"
    r"thousands?|millions?|billions?|dozens?|half|third|quarter|double[ds]?|"
    r"twice|triple[ds]?|\w+fold|percent|"
    r"(?:four|fif|six|seven|eigh|nin|ten|eleven|twelf|\w+teen|\w+tie|hundred|"
    r"thousand|million)ths?)\b", re.IGNORECASE)


def figures_in(text: str, identifiers: Iterable[str] = ()) -> list[str]:
    """Figures in prose, ignoring exact period or dataset identifiers."""
    for i in sorted(identifiers, key=len, reverse=True):
        text = re.sub(rf"(?<![\w-]){re.escape(i)}(?![\w-])", " ", text)
    found = [t for t in re.findall(r"\S+", text)
             if any(ch.isnumeric() for ch in t)]
    return found + [m.group(0) for m in _NUMBER_WORDS.finditer(text)]


def _describe(metric: str) -> tuple[str, str] | None:
    if metric.startswith(REASON_PREFIX):
        return f"share of lost revenue from {metric[len(REASON_PREFIX):]}", _PCT
    return METRICS.get(metric)


def compose(submission: Any, index: FactIndex,
            identifiers: Iterable[str] = ()) -> str:
    """Render a submission, or raise GateViolation('G4')."""
    def fail(msg: str):
        raise gates.GateViolation("G4", msg)

    if not isinstance(submission, dict) or set(submission) != {"summary", "facts"}:
        fail("an answer needs exactly 'summary' and 'facts'")
    summary, refs = submission["summary"], submission["facts"]
    if not isinstance(summary, str) or not summary.strip():
        fail("'summary' must be non-empty text")
    if not isinstance(refs, list) or len(refs) > MAX_FACTS:
        fail(f"'facts' must be a list of at most {MAX_FACTS}")
    figures = figures_in(summary, identifiers)
    if figures:
        fail(f"summary contains figure(s) {figures}; cite them in 'facts'")

    lines: list[str] = []
    for ref in refs:
        if (not isinstance(ref, dict)
                or set(ref) != {"site", "metric", "period"}
                or not all(isinstance(v, str) for v in ref.values())):
            fail("each fact needs text 'site', 'metric' and 'period'")
        site, metric, period = key(ref["site"], ref["metric"], ref["period"])
        desc = _describe(metric)
        fact = index.get(site, metric, period)
        if desc is None or fact is None:
            fail(f"no such fact: {site} / {metric} / {period}")
        label, fmt = desc
        who = "Company" if site == COMPANY else site
        when = "" if period == ALL else f" ({period})"
        line = f"- {who}{when}, {label}: {fmt.format(fact.value)}"
        if line not in lines:
            lines.append(line)
    return "\n\n".join([summary.strip()] + (["\n".join(lines)] if lines else []))
