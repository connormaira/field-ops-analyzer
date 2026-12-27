"""--narrate goes through G4 before it can reach the report. No API calls."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import cli  # noqa: E402
from src import narrate as narrate_mod  # noqa: E402
from src.agent import gates, tools  # noqa: E402


@pytest.fixture(scope="module")
def result():
    return tools._load("seed:7")[1]


def client(*blocks):
    return NS(messages=NS(create=lambda **kw: NS(content=list(blocks))))


def submit(summary, facts=()):
    return NS(type="tool_use", name="submit_answer",
              input={"summary": summary, "facts": list(facts)})


FACT = {"site": "BIR", "metric": "missed_usd", "period": "ALL"}


def test_good_narrative_is_rendered_with_its_facts(result):
    text, why = narrate_mod.narrate(result, client(submit("BIR is flagged.", [FACT])))
    assert why == ""
    assert "- BIR, lost revenue: $114,958" in text


@pytest.mark.parametrize("block", [
    submit("BIR lost $999,999."),
    submit("ELM lost $114,958."),
    submit("See below.", [{**FACT, "site": "ZZZ"}]),
    NS(type="text", text="BIR lost $114,958."),
])
def test_ungrounded_narrative_is_dropped(result, block):
    text, why = narrate_mod.narrate(result, client(block))
    assert text is None
    assert "[G4]" in why


def test_api_failure_and_kill_switch_drop_the_narrative(result, monkeypatch):
    def boom(**kw):
        raise RuntimeError("network")
    text, why = narrate_mod.narrate(result, NS(messages=NS(create=boom)))
    assert text is None and "RuntimeError" in why
    monkeypatch.setenv(gates.KILL_SWITCH_ENV, "1")
    text, why = narrate_mod.narrate(result, client(submit("BIR is flagged.")))
    assert text is None and "kill switch" in why


def test_cli_report_survives_a_rejected_narrative(tmp_path, monkeypatch, capsys):
    cli.main(["generate", "--out", str(tmp_path)])
    monkeypatch.setattr(narrate_mod, "narrate",
                        lambda a: (None, "[G4] rejected"))
    capsys.readouterr()
    assert cli.main(["analyze", "--data", str(tmp_path), "--narrate"]) == 0
    out = capsys.readouterr()
    assert "## Summary" not in out.out and "## Data quality" in out.out
    assert "[G4] rejected" in out.err
