"""Layer B evals: the real model through the real harness. COSTS MONEY.

Skipped unless FOA_LIVE=1 is set explicitly (an API key alone is not enough,
so a plain `pytest` never spends). Graded by the same `evals.grade()`.

    FOA_LIVE=1 python3 -m pytest -q tests/test_agent_live.py -s
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agent import evals, harness  # noqa: E402

LIVE_TYPES = {"top_outlier", "suppressed"}
CASES = [c for c in evals.load_cases() if c["expect"]["type"] in LIVE_TYPES]

pytestmark = pytest.mark.skipif(
    os.environ.get("FOA_LIVE") != "1", reason="live eval: set FOA_LIVE=1"
)


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_live_case(case, tmp_path):
    trace = Path("out/traces") / f"{case['id']}.jsonl"
    r = harness.run(case["question"], case["dataset_id"], trace_path=trace)
    g = evals.grade(case, r.run)
    print(f"\n{case['id']}: status={r.status} calls={len(r.run.calls)} "
          f"in={r.input_tokens} out={r.output_tokens}\n{r.answer}\n{g.checks}")
    assert r.status == "ok", f"harness ended {r.status} {r.error}"
    assert g.passed, f"{g.checks} {g.detail}"
