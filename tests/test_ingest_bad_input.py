"""Damaged workbooks: every row that isn't used must be named in a warning."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest
from openpyxl import load_workbook

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import analyze, cli, ingest, report, validate  # noqa: E402
from src.generate_sample_data import build  # noqa: E402

FIRST = "field_ops_2025-01.xlsx"


@pytest.fixture
def folder(tmp_path):
    build(tmp_path, seed=7)
    return tmp_path


def edit(folder, change):
    wb = load_workbook(folder / FIRST)
    change(wb)
    wb.save(folder / FIRST)


def set_cell(sheet, cell, value):
    def change(wb):
        wb[sheet][cell] = value
    return change


def totals(folder):
    data = ingest.load_directory(folder)
    c = analyze.run(data, validate.run(data)).company
    return data, (c.completions, c.revenue, c.missed_jobs, c.missed_total)


@pytest.mark.parametrize("cell, value", [
    ("D2", None), ("D2", "  "), ("D2", "nan"), ("D2", "inf"), ("D2", "n/a"),
    ("B2", None), ("E2", None), ("E2", "Bad luck"),
])
def test_unusable_missed_job_is_left_out_and_named(folder, cell, value):
    before, (_, _, jobs, lost) = totals(folder)
    edit(folder, set_cell("Missed Jobs", cell, value))
    data, (_, _, jobs_now, lost_now) = totals(folder)
    assert jobs_now == jobs - 1
    assert lost_now == pytest.approx(lost - before.events[0].revenue)
    assert len(data.warnings) == 1
    assert "row 2 not used" in data.warnings[0]


@pytest.mark.parametrize("cell, value", [
    ("A2", None), ("B2", None), ("B2", -5), ("C2", None), ("C2", "nan"),
    ("D2", "n/a"), ("E2", -1),
])
def test_unusable_site_total_is_left_out_and_named(folder, cell, value):
    n = len(ingest.load_directory(folder).site_periods)
    edit(folder, set_cell("Site Totals", cell, value))
    data = ingest.load_directory(folder)
    assert len(data.site_periods) == n - 1
    assert len(data.warnings) == 1 and "row 2 not used" in data.warnings[0]


def test_blank_hours_block_labor_but_keep_revenue(folder):
    _, before = totals(folder)
    edit(folder, set_cell("Site Totals", "D2", None))
    data, after = totals(folder)
    assert after == before
    assert "LABOR_MISSING" in {f.code for f in validate.run(data)}


def test_reordered_columns_give_the_same_totals(folder):
    _, before = totals(folder)

    def swap(wb):
        for row in wb["Site Totals"].iter_rows():
            row[1].value, row[2].value = row[2].value, row[1].value
    edit(folder, swap)
    data, after = totals(folder)
    assert after == before and not data.warnings


def test_missing_header_is_named(folder):
    edit(folder, set_cell("Site Totals", "A1", "Location"))
    data = ingest.load_directory(folder)
    assert len(data.warnings) == 1 and "sheet not used" in data.warnings[0]


def test_blank_rows_and_a_missing_note_column_are_fine(folder):
    _, before = totals(folder)

    def change(wb):
        wb["Missed Jobs"].delete_cols(6)
        wb["Missed Jobs"].insert_rows(3)
    edit(folder, change)
    data, after = totals(folder)
    assert after == before and not data.warnings


def test_two_workbooks_for_one_month_stop_the_run(folder, capsys):
    shutil.copy(folder / FIRST, folder / "field_ops_2025-01 copy.xlsx")
    with pytest.raises(ingest.LoadError, match="two workbooks for 2025-01"):
        ingest.load_directory(folder)
    assert cli.main(["analyze", "--data", str(folder)]) == 2
    out = capsys.readouterr()
    assert out.out == "" and "Stopped, no report" in out.err


def test_excel_lock_file_is_ignored(folder):
    _, before = totals(folder)
    (folder / f"~${FIRST}").write_bytes(b"not a workbook")
    assert totals(folder)[1] == before


def test_report_says_when_warnings_are_cut_short(folder):
    def change(wb):
        for r in range(2, 32):
            wb["Missed Jobs"].cell(r, 4).value = None
    edit(folder, change)
    data = ingest.load_directory(folder)
    text = report.render(analyze.run(data, validate.run(data)))
    assert "31 warning(s)" in text and "6 more not shown" in text
