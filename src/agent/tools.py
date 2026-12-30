"""Read-only tools over the deterministic pipeline.

Every tool takes a `dataset_id` from a closed allowlist, never a file path, and
returns plain JSON-serializable dicts. Percentages are reported as percent
values rounded to one decimal (73.6, not 0.736); currency to whole dollars.
Those are the only forms a final answer may cite (see `answer.compose`).

`TOOL_SCHEMAS` is the single definition shared by the Claude API harness and
the MCP server. `execute()` is the single dispatch path: gates -> tool -> audit.
"""

from __future__ import annotations

import re
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

from .. import analyze, ingest, validate
from ..analyze import MIN_EVENTS, Analysis
from ..generate_sample_data import build
from ..schema import Reason
from ..validate import Severity
from . import gates

REPO_ROOT = Path(__file__).resolve().parents[2]
_SEED_RE = re.compile(r"^seed:(\d{1,6})$")


class ToolError(Exception):
    """A tool-level failure returned to the model as an error result."""


# --- datasets --------------------------------------------------------------

@lru_cache(maxsize=8)
def _dataset_dir(dataset_id: str) -> Path:
    if dataset_id == "sample":
        path = REPO_ROOT / "data" / "sample"
        if not any(path.glob("*.xlsx")):
            raise ToolError(
                "dataset 'sample' is empty; run `python3 -m src.cli generate`"
            )
        return path
    m = _SEED_RE.match(dataset_id)
    if m:
        out = Path(tempfile.mkdtemp(prefix=f"foa-seed{m.group(1)}-"))
        build(out, seed=int(m.group(1)))
        return out
    raise ToolError(
        f"unknown dataset_id {dataset_id!r}; allowed: 'sample' or 'seed:<int>'"
    )


@lru_cache(maxsize=8)
def _load(dataset_id: str) -> tuple[ingest.LoadResult, Analysis]:
    data = ingest.load_directory(_dataset_dir(dataset_id))
    result = analyze.run(data, validate.run(data))
    return data, result


def suppressed_scopes(dataset_id: str) -> set[str]:
    return set(_load(dataset_id)[1].suppressed_labor)


def _pct(x: float | None) -> float | None:
    return None if x is None else round(x * 100, 1)


def _usd(x: float) -> int:
    return round(x)


def _require_site(a: Analysis, site: str) -> None:
    if site not in a.sites:
        raise ToolError(
            f"unknown site {site!r}; valid sites: {sorted(a.sites)}"
        )


def _suppressed(reason: str) -> dict:
    return {"status": "SUPPRESSED", "reason": reason}


# --- tools -----------------------------------------------------------------

def load_dataset(dataset_id: str) -> dict:
    data, a = _load(dataset_id)
    c = a.company
    sev = [f.severity for f in a.findings]
    return {
        "dataset_id": dataset_id,
        "periods": len(data.periods),
        "sites": sorted(a.sites),
        "completions": c.completions,
        "revenue_usd": _usd(c.revenue),
        "missed_jobs": c.missed_jobs,
        "missed_usd": _usd(c.missed_total),
        "missed_rate_pct": _pct(c.missed_rate),
        "controllable_share_pct": _pct(c.controllable_share),
        "blockers": sev.count(Severity.BLOCKER),
        "warnings": sev.count(Severity.WARNING),
    }


def get_data_quality(dataset_id: str, severity: str | None = None) -> dict:
    _, a = _load(dataset_id)
    rows = [
        {"severity": f.severity.value, "code": f.code,
         "scope": f.scope, "message": f.message}
        for f in a.findings
        if severity is None or f.severity.value == severity
    ]
    return {"dataset_id": dataset_id, "count": len(rows), "findings": rows}


def rank_sites(dataset_id: str) -> dict:
    _, a = _load(dataset_id)
    base = a.company.controllable_share
    low = a.low_sample()
    rows = [
        {
            "site": s.site,
            "missed_jobs": s.missed_jobs,
            "missed_usd": _usd(s.missed_total),
            "missed_rate_pct": _pct(s.missed_rate),
            "controllable_share_pct": _pct(s.controllable_share),
            "multiple_of_company": round(s.controllable_share / base, 2)
            if base else None,
            "low_sample": s.site in low,
        }
        for s in a.ranked_by_controllable()
    ]
    return {
        "dataset_id": dataset_id,
        "company_controllable_share_pct": _pct(base),
        "min_events": MIN_EVENTS,
        "sites": rows,
    }


def find_outliers(
    dataset_id: str, threshold: float = 1.5, min_events: int = MIN_EVENTS
) -> dict:
    _, a = _load(dataset_id)
    out = []
    for s, ratio in a.outliers(threshold=threshold, min_events=min_events):
        top = max(
            (r for r in Reason if r.controllable),
            key=lambda r: s.by_reason.get(r, 0.0),
        )
        out.append({
            "site": s.site,
            "multiple_of_company": round(ratio, 2),
            "controllable_share_pct": _pct(s.controllable_share),
            "missed_jobs": s.missed_jobs,
            "missed_usd": _usd(s.missed_total),
            "largest_controllable_cause": top.value,
            "largest_controllable_cause_share_pct": _pct(s.share_of(top)),
        })
    return {
        "dataset_id": dataset_id,
        "threshold": threshold,
        "min_events": min_events,
        "company_controllable_share_pct": _pct(a.company.controllable_share),
        "outliers": out,
    }


def get_site_profile(
    dataset_id: str, site: str, period: str | None = None
) -> dict:
    data, a = _load(dataset_id)
    _require_site(a, site)

    if period is not None:
        matches = [
            sp for sp in data.site_periods
            if sp.site == site and sp.period == period
        ]
        if not matches:
            raise ToolError(
                f"no record for {site} in {period!r}; periods: {data.periods}"
            )
        sp = matches[0]
        scope = f"{period}/{site}"
        labor = (
            _suppressed("BLOCKER: timesheet export unreliable for this scope")
            if scope in a.suppressed_labor else _pct(sp.labor_efficiency)
        )
        return {
            "dataset_id": dataset_id, "site": site, "period": period,
            "completions": sp.completions,
            "revenue_usd": _usd(sp.revenue),
            "labor_efficiency_pct": labor,
        }

    s = a.sites[site]
    blocked = sorted(sc for sc in a.suppressed_labor if sc.endswith(f"/{site}"))
    return {
        "dataset_id": dataset_id, "site": site,
        "completions": s.completions,
        "revenue_usd": _usd(s.revenue),
        "missed_jobs": s.missed_jobs,
        "missed_usd": _usd(s.missed_total),
        "missed_rate_pct": _pct(s.missed_rate),
        "controllable_share_pct": _pct(s.controllable_share),
        "labor_efficiency_pct": _pct(s.labor_efficiency),
        "labor_periods_used": s.labor_periods_used,
        "labor_suppressed_scopes": blocked,
        "low_sample": s.site in a.low_sample(),
    }


def compare_reason_mix(dataset_id: str, site: str) -> dict:
    _, a = _load(dataset_id)
    _require_site(a, site)
    s, c = a.sites[site], a.company
    return {
        "dataset_id": dataset_id, "site": site,
        "reasons": [
            {
                "reason": r.value,
                "controllable": r.controllable,
                "site_share_pct": _pct(s.share_of(r)),
                "company_share_pct": _pct(c.share_of(r)),
            }
            for r in Reason
        ],
    }


# --- schemas (shared by the API harness and the MCP server) ----------------

_DATASET = {
    "type": "string",
    "description": "Dataset to analyze: 'sample' or 'seed:<int>' (synthetic).",
}
_SITE = {"type": "string", "description": "Site code, e.g. 'BIR'."}


def _schema(props: dict, required: list[str]) -> dict:
    return {
        "type": "object",
        "properties": props,
        "required": required,
        "additionalProperties": False,
    }


TOOL_SCHEMAS: list[dict] = [
    {
        "name": "load_dataset",
        "description": "Coverage and headline totals for a dataset, plus "
                       "counts of blocking and warning data-quality findings. "
                       "Call this first.",
        "input_schema": _schema({"dataset_id": _DATASET}, ["dataset_id"]),
    },
    {
        "name": "get_data_quality",
        "description": "Data-quality findings. BLOCKER findings mean the "
                       "affected metric is suppressed and must not be cited.",
        "input_schema": _schema({
            "dataset_id": _DATASET,
            "severity": {"type": "string",
                         "enum": ["BLOCKER", "WARNING", "INFO"]},
        }, ["dataset_id"]),
    },
    {
        "name": "rank_sites",
        "description": "All sites ranked by controllable share of lost revenue, "
                       "with multiple of the company rate and a low-sample flag.",
        "input_schema": _schema({"dataset_id": _DATASET}, ["dataset_id"]),
    },
    {
        "name": "find_outliers",
        "description": "Sites whose controllable share is at least "
                       "`threshold` times the company rate, with their largest "
                       "controllable cause. Low-sample sites are never flagged.",
        "input_schema": _schema({
            "dataset_id": _DATASET,
            "threshold": {"type": "number",
                          "minimum": gates.THRESHOLD_MIN,
                          "maximum": gates.THRESHOLD_MAX},
            "min_events": {"type": "integer", "minimum": MIN_EVENTS},
        }, ["dataset_id"]),
    },
    {
        "name": "get_site_profile",
        "description": "One site's metrics for the year, or for one period "
                       "(e.g. '2025-10'). Suppressed labor metrics come back "
                       "as status SUPPRESSED instead of a number.",
        "input_schema": _schema({
            "dataset_id": _DATASET, "site": _SITE,
            "period": {"type": "string",
                       "description": "Optional period, e.g. '2025-10'."},
        }, ["dataset_id", "site"]),
    },
    {
        "name": "compare_reason_mix",
        "description": "A site's share of lost revenue by reason against the "
                       "company share, split into controllable and exogenous.",
        "input_schema": _schema({"dataset_id": _DATASET, "site": _SITE},
                                ["dataset_id", "site"]),
    },
]

TOOLS: dict[str, Callable[..., dict]] = {
    "load_dataset": load_dataset,
    "get_data_quality": get_data_quality,
    "rank_sites": rank_sites,
    "find_outliers": find_outliers,
    "get_site_profile": get_site_profile,
    "compare_reason_mix": compare_reason_mix,
}

_SCHEMA_BY_NAME = {t["name"]: t["input_schema"] for t in TOOL_SCHEMAS}


def execute(name: str, args: Any) -> dict:
    """The only path from a model's tool call to a tool.

    Returns {"ok": True, "result": ...} or {"ok": False, "error": ...}.
    Gate violations and tool errors are returned, not raised, so the caller
    can hand them back to the model as error results.
    """
    try:
        if name not in TOOLS:
            raise gates.GateViolation(
                "G1", f"unknown tool {name!r}; tools: {sorted(TOOLS)}"
            )
        gates.validate_args(_SCHEMA_BY_NAME[name], args)
        # An optional argument sent as null means "use the default".
        args = {k: v for k, v in args.items() if v is not None}
        result = TOOLS[name](**args)
        gates.check_no_suppressed_leak(
            result, suppressed_scopes(args["dataset_id"])
        )
        return {"ok": True, "result": result}
    except gates.GateViolation as e:
        return {"ok": False, "error": str(e), "gate": e.gate}
    except ToolError as e:
        return {"ok": False, "error": str(e)}
