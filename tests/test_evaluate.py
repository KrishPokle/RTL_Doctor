"""
Tests for the agent's evaluation: the checks that decide whether an answer passes.

    python -m pytest tests

Skipped without fastapi (portal/evaluate.py asks through the portal's API).
The checks run on answers written out by hand: no chat model, no trained
model and no network. The fix check compiles with iverilog and is skipped
without it.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
import portal.evaluate as ev                   # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
needs_iverilog = pytest.mark.skipif(not shutil.which("iverilog"), reason="needs iverilog")

COUNTER = """module counter (
  input clk, input rst_n, input en,
  output reg [7:0] cnt
);
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) cnt <= 8'd0;
    else if (en) cnt = cnt + 8'd1;
  end
endmodule
"""
FIXED = COUNTER.replace("cnt = cnt", "cnt <= cnt")


def answer(reply="", **parts):
    """An answer as POST /api/chat gives it, with these parts filled in."""
    return {"status": 200, "reply": reply, "tools": [], "detection": None, "findings": None, "schematic": None,
            "repair": None, "report": None, "filtered_lines": [], **parts}


def verdict(bug_type, confidence=0.9):
    """What the bug detector says, as in detect/model.py."""
    return {"label": "clean" if bug_type == "none" else "buggy", "bug_type": bug_type, "confidence": confidence}


def finding(code, line):
    """One lint finding, as in rtl_tools.lint_rtl."""
    return {"line": line, "col": 22, "severity": "warning", "code": code, "message": "made up"}


# ------------------------------------------------------------------ a clean file
def test_no_lint_findings_do_not_pass_the_clean_test_when_the_detector_did_not_run():
    assert ev.check_clean(answer(findings=[])) == (False, "the bug detector did not run")
    assert ev.check_clean(answer())[0] is False


def test_a_clean_verdict_with_no_lint_findings_passes_the_clean_test():
    ok, why = ev.check_clean(answer(detection=verdict("none"), findings=[]))
    assert ok is True and "clean (90% sure)" in why and "the linter found nothing" in why
    assert ev.check_clean(answer(detection=verdict("none")))[0] is True


def test_a_bug_from_either_tool_fails_the_clean_test():
    assert ev.check_clean(answer(detection=verdict("blocking_in_seq"), findings=[]))[0] is False
    assert ev.check_clean(answer(detection=verdict("none"), findings=[finding("BLKSEQ", 8)]))[0] is False


# ------------------------------------------------------------------ a bug found
def test_the_detector_alone_finds_the_bug():
    assert ev.found(answer(detection=verdict("blocking_in_seq")), "blocking_in_seq", "BLKSEQ", 8) == \
        (True, "the detector found it")


def test_the_linter_alone_finds_the_bug_with_the_right_check_on_the_right_line():
    assert ev.found(answer(findings=[finding("BLKSEQ", 8)]), "blocking_in_seq", "BLKSEQ", 8) == \
        (True, "the linter found it")


def test_both_tools_finding_it_are_both_named():
    a = answer(detection=verdict("blocking_in_seq"), findings=[finding("BLKSEQ", 8)])
    assert ev.found(a, "blocking_in_seq", "BLKSEQ", 8) == (True, "the detector and the linter found it")


@pytest.mark.parametrize("findings", [[finding("BLKSEQ", 9)], [finding("WIDTHTRUNC", 8)], [], None])
def test_a_finding_on_another_line_or_of_another_check_does_not_count(findings):
    a = answer(detection=verdict("none"), findings=findings)
    assert ev.found(a, "blocking_in_seq", "BLKSEQ", 8) == (False, "neither the detector nor the linter reported it")


def test_a_reply_that_says_there_are_no_bugs_fails_even_when_a_tool_found_one():
    a = answer("There are no bugs.", detection=verdict("blocking_in_seq"), findings=[finding("BLKSEQ", 8)])
    assert ev.found(a, "blocking_in_seq", "BLKSEQ", 8) == (False, "a tool found it, but the reply says there is no bug")


def test_calling_one_line_correct_is_not_saying_there_is_no_bug():
    reply = "The reset on line 7 is correct, but line 8 uses a blocking assignment"
    assert ev.says_no_bug(reply) is False
    assert ev.found(answer(reply, findings=[finding("BLKSEQ", 8)]), "blocking_in_seq", "BLKSEQ", 8)[0] is True


# ------------------------------------------------------------------ the schematic, the report, the fix
def test_a_schematic_drawn_at_the_other_level_fails_and_says_which_level():
    ok, why = ev.drawn_at("gate")(answer(schematic={"svg": "<svg/>", "level": "rtl"}))
    assert ok is False and "rtl" in why
    assert ev.drawn_at("gate")(answer(schematic={"svg": "<svg/>", "level": "gate"}))[0] is True
    assert ev.drawn_at("gate")(answer()) == (False, "not drawn")


def test_the_report_test_needs_a_draft_with_a_team_address_and_names_no_address():
    assert ev.check_report(answer()) == (False, "no draft")
    ok, why = ev.check_report(answer(report={"to": [], "subject": "s", "summary": "x", "can_send": False}))
    assert ok is False and "REPORT_TO" in why
    ok, why = ev.check_report(answer(report={"to": ["alice@example.com"], "subject": "s", "summary": "x",
                                             "can_send": True}))
    assert ok is True and "1 team address" in why and "@" not in why


@needs_iverilog
def test_the_fix_passes_when_line_8_is_fixed_and_the_module_compiles():
    a = answer(repair={"bug_type": "blocking_in_seq", "patched": FIXED, "diff": []})
    assert ev.check_fix(a) == (True, "the fixed module compiles")


@needs_iverilog
def test_a_fixed_line_in_a_module_that_does_not_compile_fails_and_says_so():
    broken = FIXED.replace("endmodule", "")
    assert "cnt <= cnt + 8'd1;" in broken
    a = answer(repair={"bug_type": "blocking_in_seq", "patched": broken, "diff": []})
    assert ev.check_fix(a) == (False, "the fixed module does not compile")


def test_no_fix_or_a_fix_of_something_else_fails():
    assert ev.check_fix(answer()) == (False, "no fix came back")
    a = answer(repair={"bug_type": "blocking_in_seq", "patched": COUNTER, "diff": []})
    assert ev.check_fix(a) == (False, "the fix changed something else")


# ------------------------------------------------------------------ the table and the command line
def test_the_actual_column_counts_the_team_addresses_and_never_lists_them():
    a = answer("The report is drafted.", report={"to": ["alice@example.com", "bob@example.com"], "subject": "s",
                                                 "summary": "x", "can_send": True})
    cell = ev.describe(a)
    assert "report drafted to 2 team address(es)" in cell and "@" not in cell


def test_an_id_no_test_has_is_said_plainly(tmp_path):
    env = {**os.environ, "LLM_BASE_URL": ""}            # the stand-in: nothing is asked of a model anyway
    run = subprocess.run([sys.executable, "-m", "portal.evaluate", "--only", "99", "--out", str(tmp_path / "e.csv")],
                         cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    output = run.stdout + run.stderr
    assert run.returncode != 0 and "no test has the id" in output
    assert "ZeroDivisionError" not in output and "Traceback" not in output
