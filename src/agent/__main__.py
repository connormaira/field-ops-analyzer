"""python3 -m src.agent "question" [--dataset seed:7] [--trace out/trace.jsonl]

Calls the Claude API (costs money). Set FOA_AGENT_DISABLED=1 to get the
deterministic report instead.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import harness


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python3 -m src.agent")
    p.add_argument("question")
    p.add_argument("--dataset", default="seed:7")
    p.add_argument("--trace", default=None)
    p.add_argument("--effort", default="medium",
                   choices=["low", "medium", "high", "xhigh", "max"])
    args = p.parse_args(argv)

    r = harness.run(
        args.question, args.dataset, effort=args.effort,
        trace_path=Path(args.trace) if args.trace else None,
    )
    print(r.answer)
    print(f"\n[status={r.status} tool_calls={len(r.run.calls)} "
          f"tokens_in={r.input_tokens} tokens_out={r.output_tokens}]")
    if r.error:
        print(f"API call failed: {r.error}", file=sys.stderr)
    return 0 if r.status == "ok" else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
