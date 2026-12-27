"""Optional LLM narrative layer.

The model never sees raw data and never performs arithmetic. It receives
computed findings, writes a summary without figures, and lists which facts to
show. The same G4 check the agent uses (`agent.answer.compose`) looks each fact
up and prints it with its site and metric. If the check fails, the narrative is
dropped and the deterministic report stands on its own.

Requires ANTHROPIC_API_KEY. Without it, `--narrate` is a no-op.
"""

from __future__ import annotations

import json
import os
from typing import Any

from .agent import answer, gates
from .agent.facts import COMPANY, REASON_PREFIX, FactIndex
from .analyze import Analysis, SiteProfile
from .schema import Reason

SYSTEM = """You write short operational briefings for an operations lead.

Rules:
- Reply only by calling submit_answer.
- The summary must contain no figures, in digits or in words. List the figures \
the reader needs in facts, using only facts present in the supplied JSON.
- A few short paragraphs. No headings, no bullet points.
- Name each flagged site and its largest controllable cause explicitly.
- Plain language. No adjectives that do not carry information."""


def _largest_cause(s: SiteProfile) -> Reason:
    return max((r for r in Reason if r.controllable),
               key=lambda r: s.by_reason.get(r, 0.0))


def build_index(a: Analysis) -> FactIndex:
    """Every fact the narrative may cite, rounded as the report shows it."""
    idx = FactIndex()

    def add(site: str, s: SiteProfile) -> None:
        idx.add(site, "missed_usd", None, round(s.missed_total))
        idx.add(site, "missed_jobs", None, s.missed_jobs)
        idx.add(site, "missed_rate_pct", None,
                round((s.missed_rate or 0) * 100, 1))
        idx.add(site, "controllable_share_pct", None,
                round(s.controllable_share * 100, 1))
        for r in Reason:
            idx.add(site, REASON_PREFIX + r.value, None,
                    round(s.share_of(r) * 100, 1))

    add(COMPANY, a.company)
    idx.add(COMPANY, "completions", None, a.company.completions)
    idx.add(COMPANY, "revenue_usd", None, round(a.company.revenue))
    for s, ratio in a.outliers():
        add(s.site, s)
        idx.add(s.site, "multiple_of_company", None, round(ratio, 2))
    return idx


def build_payload(a: Analysis) -> dict:
    return {
        "facts": [
            {"site": f.site, "metric": f.metric, "period": f.period,
             "value": f.value}
            for f in build_index(a).facts()
        ],
        "flagged_sites": [
            {"site": s.site, "largest_controllable_cause": _largest_cause(s).value}
            for s, _ in a.outliers()
        ],
        "some_labor_metrics_suppressed": bool(a.suppressed_labor),
    }


def narrate(a: Analysis, client: Any = None) -> tuple[str | None, str]:
    """Return (text, "") or (None, why there is no narrative)."""
    if not gates.agent_enabled():
        return None, "disabled by the kill switch"
    if client is None:
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            return None, "no ANTHROPIC_API_KEY"
        try:
            import anthropic
        except ImportError:
            return None, "anthropic package not installed"
        client = anthropic.Anthropic(api_key=key)

    try:
        msg = client.messages.create(
            model=os.environ.get("ANALYZER_MODEL", "claude-sonnet-4-6"),
            max_tokens=2000,
            system=SYSTEM,
            tools=[answer.SUBMIT_TOOL],
            messages=[{
                "role": "user",
                "content": "Write the briefing for these findings:\n\n"
                           + json.dumps(build_payload(a), indent=2),
            }],
        )
    except Exception as e:  # API failure: the report stands without it
        return None, f"API call failed ({type(e).__name__})"

    calls = [b for b in msg.content if getattr(b, "type", None) == "tool_use"]
    if len(calls) != 1 or calls[0].name != answer.SUBMIT_TOOL["name"]:
        return None, "[G4] the model did not submit an answer"
    try:
        periods = {sc.split("/")[0] for sc in a.suppressed_labor}
        return answer.compose(calls[0].input, build_index(a), periods), ""
    except gates.GateViolation as e:
        return None, str(e)
