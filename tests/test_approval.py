"""Tests for agent/approval.py: everything goes to stderr, no input is a no."""

import io
import sys

import pytest

from agent import approval

ARGS = {"date": "2026-10-29", "start": "17:00", "title": "Pufferzeit für Müller"}


def test_an_action_is_described_in_one_readable_line():
    line = approval.describe("create_appointment", ARGS)
    assert line == (
        'create_appointment(date="2026-10-29", start="17:00", '
        'title="Pufferzeit für Müller")'
    )


def test_the_plan_lists_every_action_on_stderr(capsys):
    approval.show_plan([("create_appointment", ARGS), ("create_appointment", {})])
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("Plan:")
    assert "  1. create_appointment(date=" in captured.err
    assert "  2. create_appointment()" in captured.err


def test_the_question_goes_to_stderr_and_names_the_action(monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", io.StringIO("y\n"))
    assert approval.ask("create_appointment", ARGS, 2, 3) is True
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Approve action 2/3: create_appointment(" in captured.err
    assert captured.err.rstrip().endswith("[y/N]")


@pytest.mark.parametrize("text", ["y", "Y", "yes", "YES", "j", "ja", " Ja "])
def test_yes_answers(monkeypatch, text):
    monkeypatch.setattr(sys, "stdin", io.StringIO(text + "\n"))
    assert approval.ask("create_appointment", ARGS, 1, 1) is True


@pytest.mark.parametrize("text", ["n", "no", "nein", "", "yep", "sure", "1", "yes no"])
def test_every_other_answer_is_a_no(monkeypatch, text):
    monkeypatch.setattr(sys, "stdin", io.StringIO(text + "\n"))
    assert approval.ask("create_appointment", ARGS, 1, 1) is False


def test_end_of_input_is_a_no_and_finishes_the_prompt_line(monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    assert approval.ask("create_appointment", ARGS, 1, 1) is False
    assert capsys.readouterr().err.endswith("\n")


def test_only_one_line_is_read_per_question(monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO("y\nn\n"))
    assert approval.ask("create_appointment", ARGS, 1, 2) is True
    assert approval.ask("create_appointment", ARGS, 2, 2) is False


def test_the_report_goes_to_stderr(capsys):
    approval.report("create_appointment", ARGS, {"created": ARGS})
    approval.report("create_appointment", ARGS, {"error": "disk full"})
    approval.report_denied("create_appointment", ARGS)
    captured = capsys.readouterr()
    assert captured.out == ""
    done, failed, denied = captured.err.splitlines()
    assert done.startswith("Done: create_appointment(")
    assert failed.startswith("Failed: ") and failed.endswith("disk full")
    assert denied.startswith("Not approved, nothing was changed: ")
