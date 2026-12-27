"""Deterministic gates. No LLM judges anything here.

G1  schema        — tool exists; args match its JSON schema exactly
G2  floors        — numeric bounds (min_events >= MIN_EVENTS, threshold range)
G3  suppression   — a BLOCKER-suppressed metric never leaves a tool as a number
G4  grounding     — code prints every number, tied to its site (see answer.py)
G5  limits        — tool-call budget and a kill switch
"""

from __future__ import annotations

import math
import os
from typing import Any, Iterable

THRESHOLD_MIN = 1.0
THRESHOLD_MAX = 5.0
MAX_TOOL_CALLS = 8
KILL_SWITCH_ENV = "FOA_AGENT_DISABLED"


class GateViolation(Exception):
    def __init__(self, gate: str, message: str):
        super().__init__(f"[{gate}] {message}")
        self.gate = gate


# --- G1 / G2: argument validation ------------------------------------------

_TYPES = {
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
    and math.isfinite(v),
}


def validate_args(schema: dict, args: Any) -> None:
    """Validate against the small JSON-schema subset the tools use."""
    if not isinstance(args, dict):
        raise GateViolation("G1", "arguments must be an object")
    props = schema.get("properties", {})
    for key in schema.get("required", []):
        if key not in args:
            raise GateViolation("G1", f"missing required argument {key!r}")
    if schema.get("additionalProperties") is False:
        extra = sorted(set(args) - set(props))
        if extra:
            raise GateViolation("G1", f"unexpected argument(s) {extra}")
    for key, value in args.items():
        spec = props[key]
        if value is None and key not in schema.get("required", []):
            continue
        check = _TYPES.get(spec.get("type"))
        if check and not check(value):
            raise GateViolation(
                "G1", f"{key!r} must be {spec['type']}, got {value!r}"
            )
        if "enum" in spec and value not in spec["enum"]:
            raise GateViolation(
                "G1", f"{key!r} must be one of {spec['enum']}, got {value!r}"
            )
        if "minimum" in spec and value < spec["minimum"]:
            raise GateViolation(
                "G2", f"{key!r}={value} is below the floor {spec['minimum']}"
            )
        if "maximum" in spec and value > spec["maximum"]:
            raise GateViolation(
                "G2", f"{key!r}={value} is above the ceiling {spec['maximum']}"
            )


# --- G3: suppressed metrics never leak -------------------------------------

def _walk_dicts(obj: Any) -> Iterable[dict]:
    if isinstance(obj, dict):
        yield obj
        for v in obj.values():
            yield from _walk_dicts(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk_dicts(v)


def check_no_suppressed_leak(result: Any, suppressed: set[str]) -> None:
    for d in _walk_dicts(result):
        if "period" in d and "site" in d:
            scope = f"{d['period']}/{d['site']}"
            labor = d.get("labor_efficiency_pct")
            if scope in suppressed and isinstance(labor, (int, float)):
                raise GateViolation(
                    "G3", f"labor metric for suppressed scope {scope} "
                          "was about to be returned as a number"
                )


# --- G5: limits --------------------------------------------------------------

def agent_enabled() -> bool:
    return os.environ.get(KILL_SWITCH_ENV, "").strip() not in {"1", "true", "yes"}


class CallBudget:
    def __init__(self, max_calls: int = MAX_TOOL_CALLS):
        self.max_calls = max_calls
        self.used = 0

    def consume(self) -> None:
        if self.used >= self.max_calls:
            raise GateViolation(
                "G5", f"tool-call budget of {self.max_calls} exhausted"
            )
        self.used += 1
