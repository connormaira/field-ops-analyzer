"""Layer A evals: scripted model, real tools and gates, deterministic grading.

No API key, no cost. Each case in evals/cases.jsonl is one test.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agent import evals  # noqa: E402

CASES = evals.load_cases()


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_scripted_case(case):
    run = evals.run_scripted(case)
    g = evals.grade(case, run)
    assert g.passed, f"{g.case_id}: {g.checks} {g.detail} | answer={run.answer!r}"


def test_ground_truth_is_not_hand_typed():
    """The expected outlier comes from analyze.run(), and matches the README."""
    truth = evals.ground_truth("seed:7")
    assert truth["top_outlier"] == "BIR"


def test_grader_fails_a_wrong_answer():
    """A grader that passes everything is worthless; prove it can fail."""
    case = next(c for c in CASES if c["expect"]["type"] == "top_outlier")
    run = evals.run_scripted(case)
    assert evals.grade(case, run).passed
    run.answer = "FIR has the worst controllable mix."
    assert not evals.grade(case, run).passed
