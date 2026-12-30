"""Command-line entry point."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import analyze, ingest, report, validate
from .generate_sample_data import build
from .validate import Severity


def cmd_generate(args) -> int:
    paths = build(Path(args.out), seed=args.seed)
    print(f"Wrote {len(paths)} workbooks to {args.out}/")
    for p in paths:
        print(f"  {p.name}")
    return 0


def cmd_analyze(args) -> int:
    try:
        data = ingest.load_directory(Path(args.data))
    except (FileNotFoundError, ingest.LoadError) as e:
        print(f"Stopped, no report: {e}", file=sys.stderr)
        return 2
    findings = validate.run(data)
    result = analyze.run(data, findings)
    out = report.render(result)

    if args.narrate:
        from .narrate import narrate
        text, why = narrate(result)
        if text:
            out = out.replace(
                "## Data quality",
                "## Summary\n\n" + text + "\n\n## Data quality",
                1,
            )
        else:
            print(f"note: --narrate skipped: {why}", file=sys.stderr)

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(out, encoding="utf-8")
        print(f"Wrote {args.output}")
    else:
        print(out)

    n_block = sum(1 for f in findings if f.severity is Severity.BLOCKER)
    if n_block:
        print(
            f"\n{n_block} blocking data-quality issue(s); affected labor "
            "metrics were suppressed.", file=sys.stderr,
        )
    return 1 if (n_block and args.strict) else 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="field-ops-analyzer",
        description="Missed-job root-cause analysis across multi-site field "
                    "operations.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="create synthetic sample workbooks")
    g.add_argument("--out", default="data/sample")
    g.add_argument("--seed", type=int, default=7)
    g.set_defaults(func=cmd_generate)

    a = sub.add_parser("analyze", help="analyze a directory of workbooks")
    a.add_argument("--data", default="data/sample")
    a.add_argument("--output", "-o", default=None)
    a.add_argument("--narrate", action="store_true",
                   help="add an LLM-written summary (needs ANTHROPIC_API_KEY)")
    a.add_argument("--strict", action="store_true",
                   help="exit non-zero if any blocking issue is found")
    a.set_defaults(func=cmd_analyze)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
