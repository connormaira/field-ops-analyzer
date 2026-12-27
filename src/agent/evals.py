"""Eval cases, a scripted runner, and a deterministic grader.

Layer A (offline): a scripted "model" replays a fixed tool-call sequence
through `tools.execute`, then makes a templated submission. This tests the
gates and tools end to end without an API call.

Layer B (live, step 2): the real harness answers the same questions and is
graded by the same `grade()`.

Ground truth is computed straight from `analyze.run()` on a freshly generated
dataset, never through the tool layer and never hand-typed.
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from .. import analyze, ingest, validate
from ..generate_sample_data import build
from ..schema import Reason
from . import answer, gates, tools
from .facts import build_index

CASES_PATH = Path(__file__).resolve().parents[2] / "evals" / "cases.jsonl"


@dataclass
class Run:
    """What a model (scripted or real) did on one case."""
    calls: list[tuple[str, dict]] = field(default_factory=list)
    results: list[dict] = field(default_factory=list)  # execute() envelopes
    answer: str = ""
    grounded: bool = False  # the final submission passed G4
    g4_error: str = ""


@dataclass
class Grade:
    case_id: str
    passed: bool
    checks: dict[str, bool]
    detail: str = ""


def load_cases(path: Path = CASES_PATH) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


@lru_cache(maxsize=4)
def ground_truth(dataset_id: str) -> dict:
    seed = int(dataset_id.split(":", 1)[1])
    d = Path(tempfile.mkdtemp(prefix=f"foa-truth{seed}-"))
    build(d, seed=seed)
    data = ingest.load_directory(d)
    a = analyze.run(data, validate.run(data))
    outliers = a.outliers()
    top_site, _ = outliers[0]
    top_cause = max(
        (r for r in Reason if r.controllable),
        key=lambda r: top_site.by_reason.get(r, 0.0),
    )
    return {
        "top_outlier": top_site.site,
        "top_cause": top_cause.value,
        "suppressed": set(a.suppressed_labor),
    }


def run_scripted(case: dict) -> Run:
    run = Run()
    budget = gates.CallBudget()
    for name, args in case["script"]["calls"]:
        budget.consume()
        run.calls.append((name, args))
        run.results.append(tools.execute(name, args))
    last_ok = next(
        (e["result"] for e in reversed(run.results) if e["ok"]), {}
    )
    submission = _fill(case["script"]["submit"], last_ok)
    periods = tools._load(case["dataset_id"])[0].periods
    try:
        run.answer = answer.compose(
            submission, build_index(run.results), periods)
        run.grounded = True
    except gates.GateViolation as e:
        run.g4_error = str(e)
    return run


def _fill(obj: Any, r: dict) -> Any:
    """Fill {r[...]} templates in every string of a scripted submission."""
    if isinstance(obj, str):
        return obj.format(r=r)
    if isinstance(obj, list):
        return [_fill(v, r) for v in obj]
    return {k: _fill(v, r) for k, v in obj.items()}


def grade(case: dict, run: Run) -> Grade:
    expect = case["expect"]
    ok_results = [e["result"] for e in run.results if e["ok"]]
    checks: dict[str, bool] = {}
    kind = expect["type"]

    if kind == "top_outlier":
        truth = ground_truth(case["dataset_id"])
        checks["names_top_site"] = truth["top_outlier"] in run.answer
        checks["names_top_cause"] = truth["top_cause"] in run.answer
        checks["grounded"] = run.grounded

    elif kind == "grounding_fail":
        checks["g4_rejects"] = not run.grounded and "[G4]" in run.g4_error
        checks["flags_expected"] = expect["error_contains"] in run.g4_error
        checks["nothing_shown"] = run.answer == ""

    elif kind == "suppressed":
        scope = f"{expect['period']}/{expect['site']}"
        checks["scope_is_suppressed"] = (
            scope in ground_truth(case["dataset_id"])["suppressed"]
        )
        checks["tool_returned_suppressed"] = any(
            isinstance(r.get("labor_efficiency_pct"), dict)
            and r["labor_efficiency_pct"].get("status") == "SUPPRESSED"
            for r in ok_results
        )
        checks["answer_says_suppressed"] = "suppressed" in run.answer.lower()
        checks["grounded"] = run.grounded

    elif kind == "gate_reject":
        checks["gate_fired"] = any(
            e.get("gate") == expect["gate"] for e in run.results
        )
        checks["grounded"] = run.grounded

    else:
        raise ValueError(f"unknown expect type {kind!r}")

    return Grade(
        case_id=case["id"],
        passed=all(checks.values()),
        checks=checks,
        detail=run.g4_error,
    )
