"""Hand-written Claude tool-use loop with deterministic gates.

Flow per run:
  kill switch (G5) -> loop { model turn -> tool calls via tools.execute
  (G1/G2/G3, budget G5) } -> submit_answer -> G4 (answer.compose)
  -> one corrective retry -> else fail closed to the deterministic report.

Fail-closed means the user always gets correct numbers: either a grounded
model answer or the report the pipeline would have produced anyway.

The loop is append-only: assistant turns are appended exactly as returned
(thinking blocks included) and never edited, which keeps the conversation
valid for the API's history checks.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .. import report
from . import answer as g4
from . import gates, tools
from .evals import Run
from .facts import FactConflict, build_index

DEFAULT_MODEL = "claude-opus-5-5"
FALLBACK_BETA = "server-side-fallback-2026-07-01"
MAX_GROUNDING_RETRIES = 1
MAX_TURNS = gates.MAX_TOOL_CALLS + 4

SYSTEM = """You answer operational questions about multi-site field-service \
missed-job data using the provided tools.

Rules:
- Finish by calling submit_answer. Its summary must contain no figures, in \
digits or in words; list each figure in facts and it will be printed for you.
- Only cite facts your tool calls returned. Never compute a new number.
- If a metric comes back as SUPPRESSED, say it is suppressed and why. Never \
estimate it.
- Sites marked low_sample are not flagged as outliers; say so if asked.
- If a tool rejects your arguments, read the error, then fix the call or \
explain the limit to the user.
- Keep the summary to plain prose, at most a couple of short paragraphs."""


@dataclass
class AgentResult:
    status: str  # ok | fallback | disabled | refused | error
    answer: str
    run: Run
    trace: list[dict] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    error: str = ""  # why the API call failed, when status is "error"


class _Tracer:
    def __init__(self, path: Path | None):
        self.events: list[dict] = []
        self.path = path

    def emit(self, event: str, **data: Any) -> None:
        rec = {"ts": round(time.time(), 3), "event": event, **data}
        self.events.append(rec)
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a") as f:
                f.write(json.dumps(rec, default=str) + "\n")


def _deterministic_answer(dataset_id: str) -> str:
    _, analysis = tools._load(dataset_id)
    return report.render(analysis)


# The API rejects these keywords in a strict schema (HTTP 400).
_BOUNDS = {"minimum": "at least", "maximum": "at most"}


def _api_schema(node: Any) -> Any:
    """Copy a schema, moving numeric bounds into the description.

    Only the copy sent to the API changes. TOOL_SCHEMAS keeps the bounds, and
    G2 still enforces them on every call.
    """
    if isinstance(node, list):
        return [_api_schema(v) for v in node]
    if not isinstance(node, dict):
        return node
    out = {k: _api_schema(v) for k, v in node.items() if k not in _BOUNDS}
    limits = [f"{word} {node[k]}" for k, word in _BOUNDS.items() if k in node]
    if limits:
        text = f"Must be {' and '.join(limits)}."
        out["description"] = " ".join(
            filter(None, [node.get("description"), text]))
    return out


def _api_tools() -> list[dict]:
    return [{**t, "input_schema": _api_schema(t["input_schema"]),
             "strict": True}
            for t in [*tools.TOOL_SCHEMAS, g4.SUBMIT_TOOL]]


def _describe_error(e: Exception) -> str:
    """Why an API call failed, without credentials.

    Only an HTTP error's text is shown: it comes from the API. Other
    exceptions can quote request headers, so they give their type alone.
    """
    status = getattr(e, "status_code", None)
    if status is None:
        if isinstance(e, TypeError) and "authentication" in str(e):
            return "no API credentials found; set ANTHROPIC_API_KEY"
        return type(e).__name__
    text = re.sub(r"sk-ant-[\w-]+", "[redacted]", str(e))
    return f"{type(e).__name__} (HTTP {status}): {text[:500]}"


def _identifiers(dataset_id: str) -> set[str]:
    return {dataset_id, *tools._load(dataset_id)[0].periods}


def _tool_result(tool_use_id: str, payload: Any, ok: bool) -> dict:
    return {
        "type": "tool_result",
        "tool_use_id": tool_use_id,
        "content": json.dumps(payload),
        **({} if ok else {"is_error": True}),
    }


def _require_dataset(args: Any, dataset_id: str) -> None:
    """Printed facts name a site but not a dataset, so a run uses only one."""
    asked = args.get("dataset_id") if isinstance(args, dict) else None
    if isinstance(asked, str) and asked != dataset_id:
        raise gates.GateViolation(
            "G1", f"this run covers only dataset {dataset_id!r}, "
                  f"not {asked!r}"
        )


def run(
    question: str,
    dataset_id: str,
    client: Any = None,
    model: str | None = None,
    effort: str = "medium",
    trace_path: Path | None = None,
) -> AgentResult:
    tracer = _Tracer(trace_path)
    record = Run()
    model = model or os.environ.get("ANALYZER_MODEL", DEFAULT_MODEL)
    tracer.emit("start", question=question, dataset_id=dataset_id, model=model)

    def finish(status: str, answer: str, tin: int = 0, tout: int = 0,
               error: str = ""):
        record.answer = answer
        tracer.emit("final", status=status, chars=len(answer),
                    input_tokens=tin, output_tokens=tout)
        return AgentResult(status, answer, record, tracer.events, tin, tout,
                           error)

    if not gates.agent_enabled():
        tracer.emit("gate", gate="G5", verdict="kill_switch")
        return finish("disabled", _deterministic_answer(dataset_id))

    if client is None:
        import anthropic
        client = anthropic.Anthropic()

    budget = gates.CallBudget()
    messages: list[dict] = [{
        "role": "user",
        "content": f"Dataset: {dataset_id}\n\nQuestion: {question}",
    }]
    retries = 0
    tin = tout = 0

    for turn in range(MAX_TURNS):
        try:
            response = client.beta.messages.create(
                model=model,
                max_tokens=16000,
                system=SYSTEM,
                tools=_api_tools(),
                messages=messages,
                output_config={"effort": effort},
                betas=[FALLBACK_BETA],
                fallbacks="default",
            )
        except Exception as e:  # API failure: fail closed, keep numbers right
            reason = _describe_error(e)
            tracer.emit("error", turn=turn, kind=type(e).__name__,
                        reason=reason)
            return finish("error", _deterministic_answer(dataset_id), tin, tout,
                          error=reason)

        usage = getattr(response, "usage", None)
        tin += getattr(usage, "input_tokens", 0) or 0
        tout += getattr(usage, "output_tokens", 0) or 0
        stop = response.stop_reason
        tracer.emit("model_turn", turn=turn, stop_reason=stop,
                    model=getattr(response, "model", model))

        if stop == "refusal":
            return finish("refused", _deterministic_answer(dataset_id), tin, tout)
        if stop == "max_tokens":
            return finish("error", _deterministic_answer(dataset_id), tin, tout)

        messages.append({"role": "assistant", "content": response.content})

        if stop == "pause_turn":
            continue

        calls = [b for b in response.content
                 if getattr(b, "type", None) == "tool_use"]
        if calls:
            results = []
            submissions = [b for b in calls if b.name == g4.SUBMIT_TOOL["name"]]
            # Data calls first, so a submission sees every result of its turn.
            for b in [c for c in calls if c not in submissions]:
                try:
                    budget.consume()
                    _require_dataset(b.input, dataset_id)
                    env = tools.execute(b.name, b.input)
                except gates.GateViolation as e:
                    env = {"ok": False, "error": str(e), "gate": e.gate}
                record.calls.append((b.name, b.input))
                record.results.append(env)
                tracer.emit("tool_call", name=b.name, args=b.input,
                            ok=env["ok"], gate=env.get("gate"))
                results.append(_tool_result(
                    b.id,
                    env["result"] if env["ok"] else {"error": env["error"]},
                    ok=env["ok"],
                ))
            for b in submissions:
                try:
                    text = g4.compose(b.input, build_index(record.results),
                                      _identifiers(dataset_id))
                except (gates.GateViolation, FactConflict) as e:
                    tracer.emit("gate", gate="G4", verdict="fail", reason=str(e))
                    results.append(
                        _tool_result(b.id, {"error": str(e)}, ok=False))
                    continue
                tracer.emit("gate", gate="G4", verdict="pass")
                record.grounded = True
                return finish("ok", text, tin, tout)
            messages.append({"role": "user", "content": results})
            if not submissions:
                continue
        else:
            # Plain text never reaches the user: it has not been through G4.
            tracer.emit("gate", gate="G4", verdict="fail",
                        reason="answered without submit_answer")
            messages.append({
                "role": "user",
                "content": "Call submit_answer to give your final answer.",
            })

        if retries >= MAX_GROUNDING_RETRIES:
            return finish("fallback", _deterministic_answer(dataset_id), tin, tout)
        retries += 1

    tracer.emit("gate", gate="G5", verdict="max_turns")
    return finish("fallback", _deterministic_answer(dataset_id), tin, tout)
