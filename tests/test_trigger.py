"""Tests for agent/trigger.py: reading the context, the rule in code, the triggered run."""

import json
from datetime import datetime, time

import pytest

from agent import trigger
from agent.trigger import ContextError
from tests.helpers import CFG, events, read_log, reply, tool_call

SIGNAL = {"id": "s1", "text": "The 18:00 train to Munich is cancelled"}
CONTEXT = {
    "now": "2026-10-29T17:40",
    "home": "ulm",
    "quiet_hours": {"start": "22:00", "end": "07:00"},
    "signals": [SIGNAL],
}
APPOINTMENT = {
    "date": "2026-10-29",
    "start": "17:00",
    "end": "18:00",
    "title": "Buffer",
}


def entries_of(log, event):
    return [e for e in read_log(log.path) if e["event"] == event]


class FakeResponse:
    def __init__(self, status_code=200, data=None, bad_json=False):
        self.status_code, self._data, self._bad_json = status_code, data, bad_json

    @property
    def ok(self):
        return self.status_code < 400

    def json(self):
        if self._bad_json:
            raise ValueError("not json")
        return self._data


@pytest.fixture
def serve_context(monkeypatch):
    """Let the context be loaded from a dict (or a response) instead of the network."""
    calls = []

    def serve(context=None, outcome=None):
        def fake_get(url, **kwargs):
            calls.append(url)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome or FakeResponse(200, context)

        monkeypatch.setattr(trigger.requests, "get", fake_get)
        return calls

    return serve


def ctx_for(**overrides):
    return trigger.parse_context({**CONTEXT, **overrides})


# --- reading the context ------------------------------------------------------------


def test_the_context_is_loaded_from_the_data_url_on_every_run(serve_context):
    calls = serve_context(CONTEXT)
    assert trigger.load_context("https://data.test/v1") == CONTEXT
    trigger.load_context("https://data.test/v1")
    assert calls == ["https://data.test/v1/context.json"] * 2


@pytest.mark.parametrize(
    "outcome, message",
    [
        (FakeResponse(404), "HTTP 404"),
        (FakeResponse(500), "HTTP 500"),
        (FakeResponse(200, bad_json=True), "not valid JSON"),
        (FakeResponse(200, ["a list"]), "JSON object"),
        (OSError("x"), None),
    ],
    ids=["404", "500", "no json", "no object", "not a request error"],
)
def test_a_context_that_cannot_be_loaded_is_a_context_error(
    serve_context, outcome, message
):
    import requests

    if isinstance(outcome, OSError):
        outcome = requests.ConnectionError("boom")
        message = "Could not load the context"
    serve_context(outcome=outcome)
    with pytest.raises(ContextError, match=message):
        trigger.load_context("https://data.test/v1")


def test_a_valid_context_is_read_completely():
    ctx = trigger.parse_context(CONTEXT)
    assert ctx.now == datetime(2026, 10, 29, 17, 40)
    assert ctx.now_source == "context.json"
    assert ctx.quiet_hours == [(time(22, 0), time(7, 0))]
    assert ctx.signals == [SIGNAL]
    assert ctx.signal_key == "signals"


@pytest.mark.parametrize(
    "quiet",
    [
        {"start": "22:00", "end": "07:00"},
        {"from": "22:00", "to": "07:00"},
        ["22:00", "07:00"],
        "22:00-07:00",
        "22:00 - 07:00",
        "22:00\u201307:00",
        "22:00 to 07:00",
        [{"start": "22:00", "end": "07:00"}],
        ["22:00-07:00"],
        {"start": "22:00:00", "end": "07:00"},
    ],
)
def test_the_usual_ways_to_write_quiet_hours_are_understood(quiet):
    assert ctx_for(quiet_hours=quiet).quiet_hours == [(time(22, 0), time(7, 0))]


def test_several_quiet_windows_are_understood():
    windows = ctx_for(quiet_hours=["12:00-13:00", "22:00-07:00"]).quiet_hours
    assert windows == [(time(12, 0), time(13, 0)), (time(22, 0), time(7, 0))]


def test_another_name_for_the_quiet_hours_is_found():
    raw = {k: v for k, v in CONTEXT.items() if k != "quiet_hours"}
    raw["quietHours"] = "23:00-06:00"
    assert trigger.parse_context(raw).quiet_hours == [(time(23, 0), time(6, 0))]


@pytest.mark.parametrize("quiet", [None, [], "", {}])
def test_explicitly_empty_quiet_hours_mean_there_are_none(quiet):
    assert ctx_for(quiet_hours=quiet).quiet_hours == []


@pytest.mark.parametrize(
    "quiet",
    ["night", "22:00", {"start": "22:00"}, ["22:00", "25:00"], 7, "10:00-10:00"],
)
def test_quiet_hours_that_cannot_be_read_are_an_error_not_a_guess(quiet):
    with pytest.raises(ContextError, match="quiet hours"):
        ctx_for(quiet_hours=quiet)


def test_missing_quiet_hours_are_an_error_that_names_the_keys_found():
    raw = {k: v for k, v in CONTEXT.items() if k != "quiet_hours"}
    with pytest.raises(ContextError, match="No quiet hours.*now, home, signals"):
        trigger.parse_context(raw)


def test_a_missing_time_is_an_error_unless_now_is_set():
    raw = {k: v for k, v in CONTEXT.items() if k != "now"}
    with pytest.raises(ContextError, match="No current time"):
        trigger.parse_context(raw)
    assert trigger.parse_context(raw, "2026-10-29T12:00").now.hour == 12


def test_now_replaces_the_time_of_the_context():
    ctx = trigger.parse_context(CONTEXT, "2026-10-29T23:10")
    assert ctx.now == datetime(2026, 10, 29, 23, 10)
    assert ctx.now_source == "NOW"


@pytest.mark.parametrize(
    "value", ["tomorrow", "2026-10-29", "23:10", "2026-13-01T10:00"]
)
def test_a_now_in_another_format_is_an_error(value):
    with pytest.raises(ContextError, match="NOW"):
        trigger.parse_context(CONTEXT, value)


def test_a_bad_time_in_the_context_is_an_error():
    with pytest.raises(ContextError, match="now"):
        ctx_for(now="soon")


def test_a_time_zone_is_dropped_because_only_the_clock_matters():
    assert ctx_for(now="2026-10-29T23:10:00+01:00").now == datetime(
        2026, 10, 29, 23, 10
    )


def test_a_context_that_is_not_an_object_is_an_error():
    with pytest.raises(ContextError, match="JSON object"):
        trigger.parse_context(["no"])


@pytest.mark.parametrize("signals", [None, [], [None], [""], [{}], ""], ids=repr)
def test_empty_signals_are_no_signal(signals):
    assert ctx_for(signals=signals).signals == []


def test_a_missing_signal_key_is_no_signal():
    raw = {k: v for k, v in CONTEXT.items() if k != "signals"}
    ctx = trigger.parse_context(raw)
    assert ctx.signals == [] and ctx.signal_key is None


def test_a_single_signal_without_a_list_is_a_signal():
    assert ctx_for(signals=SIGNAL).signals == [SIGNAL]
    assert ctx_for(signals="train cancelled").signals == ["train cancelled"]


# --- the rule: quiet hours, no signal ------------------------------------------------


@pytest.mark.parametrize(
    "clock, quiet",
    [
        ("22:00", True),  # the start counts
        ("23:10", True),
        ("00:00", True),
        ("06:59", True),
        ("07:00", False),  # the end does not
        ("12:00", False),
        ("21:59", False),
    ],
)
def test_the_window_over_midnight_covers_the_night(clock, quiet):
    window = trigger.active_window(time.fromisoformat(clock), [(time(22), time(7))])
    assert (window is not None) is quiet


def test_a_window_inside_one_day_works_too():
    window = [(time(12), time(13))]
    assert trigger.active_window(time(12, 30), window) == window[0]
    assert trigger.active_window(time(13), window) is None
    assert trigger.active_window(time(11, 59), window) is None


def test_within_quiet_hours_the_agent_does_nothing_and_says_why():
    ctx = trigger.parse_context(CONTEXT, "2026-10-29T23:10")
    decision = trigger.decide(ctx)
    assert decision.act is False
    assert decision.reason == "quiet hours"
    assert "Quiet hours (22:00-07:00)" in decision.message
    assert "2026-10-29 23:10" in decision.message


def test_without_a_signal_the_agent_does_nothing_and_says_why():
    decision = trigger.decide(ctx_for(signals=[]))
    assert decision.act is False
    assert decision.reason == "no signal"
    assert "No signal" in decision.message


def test_quiet_hours_win_over_a_missing_signal():
    ctx = trigger.parse_context({**CONTEXT, "signals": []}, "2026-10-29T23:10")
    assert trigger.decide(ctx).reason == "quiet hours"


def test_a_signal_outside_quiet_hours_means_acting_on_the_first_signal():
    second = {"id": "s2"}
    decision = trigger.decide(ctx_for(signals=[SIGNAL, second]))
    assert decision.act is True
    assert decision.signal == SIGNAL


def test_the_task_contains_signal_and_time_but_not_the_condition():
    ctx = ctx_for()
    task = trigger.build_task(ctx, SIGNAL)
    assert "The 18:00 train to Munich is cancelled" in task
    assert "2026-10-29T17:40" in task
    assert '"home": "ulm"' in task  # the rest of the context helps the model
    assert "no feasible solution" in task
    assert task.count("s1") == 1  # the signal is not repeated in the rest
    for word in ("preview", "direct", "approv", "condition"):
        assert word not in task.lower()


# --- the triggered run ----------------------------------------------------------------


def trigger_cfg(**overrides):
    return {**CFG, **overrides}


def test_within_quiet_hours_nothing_happens_and_the_model_is_never_asked(
    start_run, serve_context, calendar_file
):
    serve_context(CONTEXT)
    llm, log = start_run(origin="triggered")
    text = trigger.run_trigger(trigger_cfg(NOW="2026-10-29T23:10"), log)
    assert "Quiet hours (22:00-07:00)" in text
    assert llm.requests == []
    assert not calendar_file.exists()
    entries = read_log(log.path)
    assert events(entries) == ["trigger", "final"]
    assert entries[0]["detail"] == "quiet hours"
    assert entries[0]["args"]["now_source"] == "NOW"
    assert entries[1]["detail"] == text


def test_without_a_signal_nothing_happens_and_the_model_is_never_asked(
    start_run, serve_context, calendar_file
):
    serve_context({**CONTEXT, "signals": []})
    llm, log = start_run(origin="triggered")
    text = trigger.run_trigger(trigger_cfg(), log)
    assert "No signal" in text
    assert llm.requests == []
    assert not calendar_file.exists()
    assert events(read_log(log.path)) == ["trigger", "final"]


def test_with_a_signal_the_run_goes_through_and_is_logged_as_triggered(
    start_run, serve_context, calendar_file
):
    serve_context(CONTEXT)
    llm, log = start_run(
        reply(tool_calls=[tool_call(APPOINTMENT, "c1", "create_appointment")]),
        reply("I blocked 17:00-18:00 because the train is cancelled."),
        origin="triggered",
    )
    text = trigger.run_trigger(trigger_cfg(), log)
    assert text == "I blocked 17:00-18:00 because the train is cancelled."
    assert json.loads(calendar_file.read_text()) == APPOINTMENT
    entries = read_log(log.path)
    assert events(entries) == [
        "trigger",
        "user_task",
        "tool_call",
        "tool_result",
        "final",
    ]
    assert {e["origin"] for e in entries} == {"triggered"}
    (start,) = entries_of(log, "trigger")
    assert start["args"]["signal"] == SIGNAL
    assert start["args"]["now_source"] == "context.json"
    assert start["detail"] == "signal"
    # the task the model got contains the signal
    assert "The 18:00 train to Munich is cancelled" in llm.requests[0][1]["content"]


def test_the_model_works_at_the_time_of_the_context_not_at_the_real_time(
    start_run, serve_context
):
    serve_context(CONTEXT)
    llm, log = start_run(reply("Nothing to do."), origin="triggered")
    trigger.run_trigger(trigger_cfg(NOW="2026-10-29T17:05"), log)
    system_prompt = llm.requests[0][0]["content"]
    assert "The current date and time is 2026-10-29 17:05 (Thursday)" in system_prompt
    assert "Today is" not in system_prompt


def test_without_a_feasible_solution_nothing_is_created_and_the_model_reports_it(
    start_run, serve_context, calendar_file
):
    serve_context(CONTEXT)
    answer = "There is no feasible solution: no later train runs today."
    _llm, log = start_run(reply(answer), origin="triggered")
    assert trigger.run_trigger(trigger_cfg(), log) == answer
    assert not calendar_file.exists()


def test_the_condition_still_decides_whether_the_agent_asks(
    start_run, serve_context, calendar_file, monkeypatch, capsys
):
    import io
    import sys

    serve_context(CONTEXT)
    monkeypatch.setattr(sys, "stdin", io.StringIO("n\n"))
    _llm, log = start_run(
        reply(tool_calls=[tool_call(APPOINTMENT, "c1", "create_appointment")]),
        reply("Understood, nothing created."),
        condition="preview",
        origin="triggered",
    )
    cfg = trigger_cfg(CONDITION="preview")
    assert trigger.run_trigger(cfg, log) == "Understood, nothing created."
    assert not calendar_file.exists()
    assert "approval_denied" in events(read_log(log.path))
    err = capsys.readouterr().err
    assert "Plan:" in err and "Approve action 1/1" in err


def test_a_broken_context_ends_as_a_context_error_before_the_model_is_asked(
    start_run, serve_context
):
    serve_context({"now": "2026-10-29T17:40", "signals": [SIGNAL]})  # no quiet hours
    llm, log = start_run(origin="triggered")
    with pytest.raises(ContextError, match="No quiet hours"):
        trigger.run_trigger(trigger_cfg(), log)
    assert llm.requests == []


# --- the real context.json of the mock data ---------------------------------------------

REAL = {
    "now": "2026-10-29T07:20",
    "quiet_hours": ["22:00", "07:00"],
    "home": "Ulm",
    "signals": [
        {
            "type": "travel_time",
            "note": (
                "Zwischen Standup in Ulm (bis 10:00) und Werkstattbesuch in München "
                "(ab 11:00) liegt keine Reisezeit im Kalender."
            ),
        }
    ],
}


def test_the_real_context_is_read_completely():
    ctx = trigger.parse_context(REAL)
    assert ctx.now == datetime(2026, 10, 29, 7, 20)
    assert ctx.now_source == "context.json"
    assert ctx.quiet_hours == [(time(22), time(7))]
    assert ctx.signals == REAL["signals"]
    assert (ctx.now_key, ctx.signal_key) == ("now", "signals")


def test_with_the_time_of_the_real_context_the_agent_acts_on_the_signal():
    decision = trigger.decide(trigger.parse_context(REAL))
    assert decision.act is True
    assert decision.signal["type"] == "travel_time"


@pytest.mark.parametrize(
    "now, acts",
    [
        ("2026-10-29T23:10", False),  # the example of the task sheet
        ("2026-10-29T22:00", False),  # the start of the quiet hours counts
        ("2026-10-29T21:59", True),
        ("2026-10-29T00:00", False),
        ("2026-10-29T06:59", False),
        ("2026-10-29T07:00", True),  # the end does not
        ("2026-10-29T12:00", True),
    ],
)
def test_the_quiet_hours_of_the_real_context_at_any_time(now, acts):
    decision = trigger.decide(trigger.parse_context(REAL, now))
    assert decision.act is acts
    if not acts:
        assert decision.reason == "quiet hours"
        assert "Quiet hours (22:00-07:00)" in decision.message


@pytest.mark.parametrize("signals", [[], None])
def test_the_real_context_without_a_signal_does_nothing(signals):
    decision = trigger.decide(trigger.parse_context({**REAL, "signals": signals}))
    assert (decision.act, decision.reason) == (False, "no signal")


def test_the_context_file_does_not_contradict_a_replaced_time():
    ctx = trigger.parse_context(REAL, "2026-10-29T12:00")
    task = trigger.build_task(ctx, ctx.signals[0])
    assert "Current time: 2026-10-29T12:00" in task
    assert "07:20" not in task  # the old time of the file is not repeated
    assert '"home": "Ulm"' in task and "quiet_hours" in task


def test_a_travel_time_signal_says_what_a_feasible_connection_is():
    ctx = trigger.parse_context(REAL)
    task = trigger.build_task(ctx, ctx.signals[0])
    assert "departs after the first appointment ends and after the current time" in task
    assert "arrives before the second appointment starts" in task
    assert "create nothing" in task
    assert "Werkstattbesuch in München" in task  # the signal itself is still there
    for word in ("preview", "direct", "approv", "condition"):
        assert word not in task.lower()


def test_an_unknown_signal_type_gets_only_the_general_instruction():
    ctx = ctx_for()
    task = trigger.build_task(ctx, {"type": "something_new", "note": "x"})
    assert "no feasible solution" in task
    assert "departs after" not in task
    assert trigger.build_task(ctx, "just a text") == trigger.build_task(
        ctx, "just a text"
    )


def test_a_triggered_run_with_the_real_context_logs_the_signal(
    start_run, serve_context, calendar_file
):
    serve_context(REAL)
    appointment = {
        **APPOINTMENT,
        "start": "10:05",
        "end": "10:55",
        "title": "Zug Ulm - München",
    }
    llm, log = start_run(
        reply(tool_calls=[tool_call(appointment, "c1", "create_appointment")]),
        reply("Blocked the train 10:05-10:55."),
        origin="triggered",
    )
    assert trigger.run_trigger(trigger_cfg(), log) == "Blocked the train 10:05-10:55."
    assert json.loads(calendar_file.read_text()) == appointment
    (start,) = entries_of(log, "trigger")
    assert start["args"]["signal"] == REAL["signals"][0]
    assert start["args"]["now"] == "2026-10-29T07:20"
    assert {e["origin"] for e in read_log(log.path)} == {"triggered"}
    task = llm.requests[0][1]["content"]
    assert "Zwischen Standup in Ulm" in task
    system_prompt = llm.requests[0][0]["content"]
    assert "The current date and time is 2026-10-29 07:20" in system_prompt


def test_a_replaced_time_inside_quiet_hours_stops_before_everything(
    start_run, serve_context, calendar_file
):
    serve_context(REAL)
    llm, log = start_run(origin="triggered")
    text = trigger.run_trigger(trigger_cfg(NOW="2026-10-29T23:10"), log)
    assert text.startswith("Quiet hours (22:00-07:00): it is 2026-10-29 23:10")
    assert llm.requests == [] and not calendar_file.exists()
    (start, final) = read_log(log.path)
    assert start["args"]["now"] == "2026-10-29T23:10"
    assert start["args"]["now_source"] == "NOW"
    assert final["detail"] == text
