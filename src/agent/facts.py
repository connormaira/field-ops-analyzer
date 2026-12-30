"""Fact index for G4 v2: every number a tool returned, keyed by what it is.

A fact is (site, metric, period) -> value.
  site    a site code, or COMPANY for company-wide figures
  metric  the tool's field name; reason shares become
          'reason_share_pct:<Reason>'
  period  a period id ('2025-10') when the tool was asked for one, else ALL

The index is built only from successful tool results. Suppressed metrics,
booleans, error results and numbers inside free text (messages) produce no
fact, so citing them is a lookup miss, never a number.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

COMPANY = "COMPANY"
ALL = "ALL"
REASON_PREFIX = "reason_share_pct:"

# Fields that identify a record rather than measure it.
_ID_FIELDS = {"dataset_id", "site", "period", "reason"}
# Fields that echo or depend on the arguments of one call. Two calls can
# rightly differ on them, so they are not facts about the data.
_QUERY_FIELDS = {"threshold", "count"}
# Company-level fields that some tools prefix with 'company_'.
_COMPANY_ALIASES = {"company_controllable_share_pct": "controllable_share_pct"}

Key = tuple[str, str, str]


class FactConflict(ValueError):
    """Two tool results disagree on the same fact (a pipeline bug)."""


@dataclass(frozen=True)
class Fact:
    site: str
    metric: str
    period: str
    value: float

    @property
    def key(self) -> Key:
        return (self.site, self.metric, self.period)


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def key(site: str, metric: str, period: str | None = None) -> Key:
    return (site.strip().upper(), metric.strip(), (period or ALL).strip())


class FactIndex:
    def __init__(self) -> None:
        self._facts: dict[Key, Fact] = {}

    def __len__(self) -> int:
        return len(self._facts)

    def __contains__(self, k: Key) -> bool:
        return k in self._facts

    def add(self, site: str, metric: str, period: str | None,
            value: float) -> None:
        f = Fact(*key(site, metric, period), float(value))
        old = self._facts.get(f.key)
        if old is not None and old.value != f.value:
            raise FactConflict(f"{f.key}: {old.value} vs {f.value}")
        self._facts[f.key] = f

    def get(self, site: str, metric: str,
            period: str | None = None) -> Fact | None:
        return self._facts.get(key(site, metric, period))

    def facts(self) -> list[Fact]:
        return sorted(self._facts.values(), key=lambda f: f.key)

    def sites(self) -> set[str]:
        return {f.site for f in self._facts.values()}


def _index_record(idx: FactIndex, rec: dict, period: str | None) -> None:
    """A dict with a 'site' key: its numeric fields are that site's facts."""
    site = rec["site"]
    period = rec.get("period", period)
    for name, v in rec.items():
        if name in _ID_FIELDS:
            continue
        if _is_number(v):
            idx.add(site, name, period, v)
        elif name == "reasons" and isinstance(v, list):
            for r in v:
                metric = REASON_PREFIX + r["reason"]
                if _is_number(r.get("site_share_pct")):
                    idx.add(site, metric, period, r["site_share_pct"])
                if _is_number(r.get("company_share_pct")):
                    idx.add(COMPANY, metric, period, r["company_share_pct"])


def _index_result(idx: FactIndex, result: dict) -> None:
    if "site" in result:
        _index_record(idx, result, None)
        return
    # Top level of a dataset-wide result: company facts and site lists.
    skip = _ID_FIELDS | _QUERY_FIELDS
    if "threshold" in result:  # find_outliers takes min_events as an argument
        skip = skip | {"min_events"}
    for name, v in result.items():
        if name in skip:
            continue
        if _is_number(v):
            idx.add(COMPANY, _COMPANY_ALIASES.get(name, name), None, v)
        elif isinstance(v, list):
            for item in v:
                if isinstance(item, dict) and "site" in item:
                    _index_record(idx, item, None)


def build_index(envelopes: Iterable[dict]) -> FactIndex:
    """Index the envelopes `tools.execute` returned ({'ok', 'result'})."""
    idx = FactIndex()
    for env in envelopes:
        if env.get("ok") and isinstance(env.get("result"), dict):
            _index_result(idx, env["result"])
    return idx
