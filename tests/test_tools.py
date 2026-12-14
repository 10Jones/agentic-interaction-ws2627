"""Tests for agent/tools.py. All HTTP traffic is faked."""

import json
from pathlib import Path

import pytest
import requests
from agent import tools

BASE = "https://data.test/v1"


class FakeResponse:
    """The parts of requests.Response that the tools use."""

    def __init__(self, status_code=200, data=None, bad_json=False, text=None):
        self.status_code = status_code
        self._data = data
        self._bad_json = bad_json
        # the raw body of a text document (a note), as bytes like in a real response
        self.content = text.encode("utf-8") if text is not None else b""

    @property
    def ok(self):
        return self.status_code < 400

    def raise_for_status(self):
        if not self.ok:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        if self._bad_json:
            raise ValueError("not json")
        return self._data


class Http:
    """Replaces requests.get. Set `outcome` to a response or an exception to raise."""

    def __init__(self, monkeypatch):
        self.calls = []
        self.outcome = FakeResponse(200, {})
        monkeypatch.setattr(requests, "get", self._get)

    def _get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        if isinstance(self.outcome, Exception):
            raise self.outcome
        if callable(self.outcome):  # decide per URL, e.g. data only for some days
            return self.outcome(url)
        return self.outcome


@pytest.fixture
def http(monkeypatch):
    return Http(monkeypatch)


# --- tool definition ---------------------------------------------------------


def test_the_tool_schema_describes_all_functions_with_required_arguments():
    required = {
        t["function"]["name"]: t["function"]["parameters"]["required"]
        for t in tools.TOOLS
    }
    assert all(t["type"] == "function" for t in tools.TOOLS)
    assert required == {
        "get_calendar_day": ["date"],
        "get_weather": ["city", "date"],
        "get_train_connections": ["origin", "destination", "date"],
        "create_appointment": ["date", "start", "end", "title"],
        "list_notes": [],
        "get_note": ["note_id"],
    }


# --- get_calendar_day -----------------------------------------------------------


def test_returns_the_json_of_the_day_unchanged(http):
    data = {"date": "2026-10-29", "events": [{"title": "Lecture", "start": "10:15"}]}
    http.outcome = FakeResponse(200, data)
    assert tools.get_calendar_day("2026-10-29", BASE) == data


def test_requests_the_file_of_that_day_with_a_timeout(http):
    http.outcome = FakeResponse(200, {})
    tools.get_calendar_day("2026-10-29", BASE)
    ((url, kwargs),) = http.calls
    assert url == f"{BASE}/calendar/2026-10-29.json"
    assert kwargs["timeout"] > 0


@pytest.mark.parametrize(
    "data", [{}, {"events": []}, []], ids=["{}", "no events", "[]"]
)
def test_a_day_without_events_is_not_an_error(http, data):
    http.outcome = FakeResponse(200, data)
    assert tools.get_calendar_day("2026-10-31", BASE) == data


@pytest.mark.parametrize(
    "bad_date",
    [
        "",
        "tomorrow",
        "2026-13-01",
        "2026-02-30",
        "29.10.2026",
        "../../secret",
        "2026-10-29/../../x",
        "2026-10-29.json?x=1",
    ],
)
def test_an_invalid_date_is_rejected_without_a_request(http, bad_date):
    result = tools.get_calendar_day(bad_date, BASE)
    assert "Invalid date" in result["error"]
    assert http.calls == []


@pytest.mark.parametrize("bad_date", [None, 20261029, ["2026-10-29"], 1.5])
def test_a_non_string_date_is_an_error_not_a_crash(http, bad_date):
    result = tools.get_calendar_day(bad_date, BASE)
    assert "error" in result
    assert http.calls == []


def test_a_missing_day_is_reported_as_no_data(http):
    http.outcome = FakeResponse(404)
    result = tools.get_calendar_day("2026-11-20", BASE)
    assert "No calendar data for 2026-11-20" in result["error"]


@pytest.mark.parametrize("status", [400, 403, 500, 503])
def test_other_http_errors_name_the_status(http, status):
    http.outcome = FakeResponse(status)
    result = tools.get_calendar_day("2026-10-29", BASE)
    assert str(status) in result["error"]


@pytest.mark.parametrize(
    "error",
    [
        requests.ConnectionError("boom"),
        requests.Timeout("too slow"),
        requests.exceptions.SSLError("bad certificate"),
    ],
    ids=["connection", "timeout", "ssl"],
)
def test_network_problems_are_returned_as_errors(http, error):
    http.outcome = error
    result = tools.get_calendar_day("2026-10-29", BASE)
    assert result["error"].startswith("Network error")


def test_an_answer_that_is_not_json_is_an_error_not_a_crash(http):
    http.outcome = FakeResponse(200, bad_json=True)
    result = tools.get_calendar_day("2026-10-29", BASE)
    assert "not valid JSON" in result["error"]


# --- get_calendar_range -----------------------------------------------------------


def test_the_range_comes_from_the_index(http):
    http.outcome = FakeResponse(
        200, {"days": {"first": "2026-10-26", "last": "2026-11-08"}, "version": "v1"}
    )
    assert tools.get_calendar_range(BASE) == ("2026-10-26", "2026-11-08")


def test_the_index_is_requested_with_a_trailing_slash(http):
    http.outcome = FakeResponse(200, {"days": {"first": "a", "last": "b"}})
    tools.get_calendar_range(BASE)
    ((url, kwargs),) = http.calls
    assert url == f"{BASE}/"
    assert kwargs["timeout"] > 0


@pytest.mark.parametrize(
    "outcome",
    [
        FakeResponse(404),
        FakeResponse(500),
        FakeResponse(200, bad_json=True),
        FakeResponse(200, {}),
        FakeResponse(200, {"days": {}}),
        FakeResponse(200, {"days": {"first": "2026-10-26"}}),
        FakeResponse(200, {"days": None}),
        FakeResponse(200, {"days": []}),
        FakeResponse(200, []),
        requests.ConnectionError("boom"),
        requests.Timeout("too slow"),
    ],
    ids=[
        "404",
        "500",
        "not json",
        "no days key",
        "empty days",
        "last missing",
        "days is null",
        "days is a list",
        "index is a list",
        "connection error",
        "timeout",
    ],
)
def test_an_unusable_index_gives_an_unknown_range_instead_of_a_crash(http, outcome):
    http.outcome = outcome
    assert tools.get_calendar_range(BASE) == (None, None)


# --- get_weather ------------------------------------------------------------------


def test_the_weather_json_is_returned_unchanged(http):
    data = {"city": "muenchen", "date": "2026-10-29", "condition": "rain"}
    http.outcome = FakeResponse(200, data)
    assert tools.get_weather("muenchen", "2026-10-29", BASE) == data


def test_the_weather_file_of_that_city_and_day_is_requested_with_a_timeout(http):
    http.outcome = FakeResponse(200, {})
    tools.get_weather("ulm", "2026-10-29", BASE)
    ((url, kwargs),) = http.calls
    assert url == f"{BASE}/weather/ulm/2026-10-29.json"
    assert kwargs["timeout"] > 0


@pytest.mark.parametrize("city", ["München", " Muenchen ", "MUENCHEN"])
def test_spellings_of_a_city_are_mapped_to_its_code(http, city):
    http.outcome = FakeResponse(200, {})
    tools.get_weather(city, "2026-10-29", BASE)
    assert http.calls[0][0] == f"{BASE}/weather/muenchen/2026-10-29.json"


@pytest.mark.parametrize(
    "bad_city", ["", "../../secret", "ulm/../x", "ulm?x=1", None, 5, ["ulm"]]
)
def test_an_invalid_city_is_rejected_without_a_request(http, bad_city):
    result = tools.get_weather(bad_city, "2026-10-29", BASE)
    assert "Invalid city" in result["error"]
    assert http.calls == []


@pytest.mark.parametrize(
    "bad_date", ["", "tomorrow", "2026-02-30", "20261029", "../x", None, 20261029]
)
def test_an_invalid_weather_date_is_rejected_without_a_request(http, bad_date):
    result = tools.get_weather("ulm", bad_date, BASE)
    assert "Invalid date" in result["error"]
    assert http.calls == []


def test_no_weather_for_a_day_is_reported_as_no_data(http):
    http.outcome = FakeResponse(404)
    result = tools.get_weather("ulm", "2026-11-20", BASE)
    assert "No data for weather in ulm on 2026-11-20" in result["error"]


def test_no_weather_for_an_unknown_city_is_reported_as_no_data(http):
    http.outcome = FakeResponse(404)
    result = tools.get_weather("berlin", "2026-10-29", BASE)
    assert "No data for weather in berlin" in result["error"]


@pytest.mark.parametrize("status", [400, 500, 503])
def test_other_weather_http_errors_name_the_status(http, status):
    http.outcome = FakeResponse(status)
    assert str(status) in tools.get_weather("ulm", "2026-10-29", BASE)["error"]


def test_a_weather_network_problem_is_returned_as_an_error(http):
    http.outcome = requests.Timeout("too slow")
    result = tools.get_weather("ulm", "2026-10-29", BASE)
    assert result["error"].startswith("Network error")


def test_weather_that_is_not_json_is_an_error_not_a_crash(http):
    http.outcome = FakeResponse(200, bad_json=True)
    assert "not valid JSON" in tools.get_weather("ulm", "2026-10-29", BASE)["error"]


# --- get_train_connections ----------------------------------------------------------


def test_the_connections_json_is_returned_unchanged(http):
    data = {"connections": [{"departure": "08:02", "arrival": "09:35"}]}
    http.outcome = FakeResponse(200, data)
    assert tools.get_train_connections("ulm", "muenchen", "2026-10-29", BASE) == data


def test_the_connections_file_of_that_route_and_day_is_requested(http):
    http.outcome = FakeResponse(200, {})
    tools.get_train_connections("Ulm", "München", "2026-10-29", BASE)
    ((url, kwargs),) = http.calls
    assert url == f"{BASE}/transit/ulm/muenchen/2026-10-29.json"
    assert kwargs["timeout"] > 0


@pytest.mark.parametrize(
    "origin, destination",
    [("", "ulm"), ("ulm", ""), ("../x", "ulm"), ("ulm", "a/b"), (None, "ulm")],
)
def test_an_invalid_city_in_a_route_is_rejected_without_a_request(
    http, origin, destination
):
    result = tools.get_train_connections(origin, destination, "2026-10-29", BASE)
    assert "Invalid city" in result["error"]
    assert http.calls == []


def test_an_invalid_connections_date_is_rejected_without_a_request(http):
    result = tools.get_train_connections("ulm", "muenchen", "soon", BASE)
    assert "Invalid date" in result["error"]
    assert http.calls == []


def test_no_connections_for_a_day_are_reported_as_no_data(http):
    http.outcome = FakeResponse(404)
    result = tools.get_train_connections("ulm", "muenchen", "2026-11-20", BASE)
    assert "No data for train connections ulm -> muenchen" in result["error"]


def test_a_connections_network_problem_is_returned_as_an_error(http):
    http.outcome = requests.ConnectionError("boom")
    result = tools.get_train_connections("ulm", "muenchen", "2026-10-29", BASE)
    assert result["error"].startswith("Network error")


# --- get_weather_range --------------------------------------------------------------


def test_a_weather_period_lists_days_with_data_without_data_and_failed(http):
    def by_day(url):
        if url.endswith("2026-10-27.json"):
            return FakeResponse(200, {"condition": "rain"})
        if url.endswith("2026-10-28.json"):
            return FakeResponse(500)
        return FakeResponse(404)

    http.outcome = by_day
    result = tools.get_weather_range("ulm", "2026-10-26", "2026-10-28", BASE)
    assert result["city"] == "ulm"
    assert result["days"] == {"2026-10-27": {"condition": "rain"}}
    assert result["no_data"] == ["2026-10-26"]
    assert list(result["failed"]) == ["2026-10-28"]
    assert "500" in result["failed"]["2026-10-28"]
    assert [u for u, _ in http.calls] == [
        f"{BASE}/weather/ulm/2026-10-26.json",
        f"{BASE}/weather/ulm/2026-10-27.json",
        f"{BASE}/weather/ulm/2026-10-28.json",
    ]


def test_a_period_without_any_data_still_names_every_day_it_checked(http):
    http.outcome = FakeResponse(404)
    result = tools.get_weather_range("ulm", "2026-10-26", "2026-10-27", BASE)
    assert result["days"] == {}
    assert result["no_data"] == ["2026-10-26", "2026-10-27"]


def test_a_period_of_one_day_is_allowed(http):
    http.outcome = FakeResponse(200, {})
    result = tools.get_weather_range("ulm", "2026-10-26", "2026-10-26", BASE)
    assert list(result["days"]) == ["2026-10-26"]


@pytest.mark.parametrize(
    "start, end",
    [
        ("2026-10-28", "2026-10-26"),  # reversed
        ("2026-10-01", "2026-11-05"),  # longer than 31 days
    ],
)
def test_an_unusable_period_is_rejected_without_a_request(http, start, end):
    result = tools.get_weather_range("ulm", start, end, BASE)
    assert "period" in result["error"]
    assert http.calls == []


def test_a_period_with_invalid_input_is_rejected_without_a_request(http):
    cases = [
        (("", "2026-10-26", "2026-10-27"), "Invalid city"),
        (("ulm", "2026-10-26", "soon"), "Invalid date"),
        (("ulm", "x", "2026-10-27"), "Invalid date"),
    ]
    for args, message in cases:
        assert message in tools.get_weather_range(*args, BASE)["error"]
    assert http.calls == []


# --- get_cities ---------------------------------------------------------------------


def test_the_cities_are_read_from_the_index(http):
    http.outcome = FakeResponse(200, {"cities": {"ulm": "Ulm", "muenchen": "München"}})
    assert tools.get_cities(BASE) == {"ulm": "Ulm", "muenchen": "München"}
    assert http.calls[0][0] == f"{BASE}/"


@pytest.mark.parametrize(
    "outcome",
    [
        requests.Timeout("too slow"),
        FakeResponse(500),
        FakeResponse(200, bad_json=True),
        FakeResponse(200, {}),
        FakeResponse(200, {"cities": ["ulm"]}),
        FakeResponse(200, None),
    ],
    ids=["network", "http error", "no json", "no key", "wrong shape", "empty"],
)
def test_without_a_usable_index_there_are_no_cities(http, outcome):
    http.outcome = outcome
    assert tools.get_cities(BASE) == {}


# --- create_appointment and IRREVERSIBLE_TOOLS ---------------------------------------


def lines_of(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_an_appointment_is_written_as_one_json_line(calendar_file):
    result = tools.create_appointment("2026-10-29", "17:00", "18:00", "Buffer")
    expected = {
        "date": "2026-10-29",
        "start": "17:00",
        "end": "18:00",
        "title": "Buffer",
    }
    assert result == {"created": expected}
    assert lines_of(calendar_file) == [expected]


def test_the_var_folder_is_created_and_appointments_are_appended(calendar_file):
    assert not calendar_file.parent.exists()
    tools.create_appointment("2026-10-29", "17:00", "18:00", "First")
    tools.create_appointment("2026-10-30", "09:00", "09:30", "Second")
    assert [a["title"] for a in lines_of(calendar_file)] == ["First", "Second"]


def test_every_line_is_valid_json_with_unix_line_ends_and_readable_umlauts(
    calendar_file,
):
    tools.create_appointment("2026-10-29", "17:00", "18:00", "  Pufferzeit für Müller ")
    raw = calendar_file.read_bytes()
    assert raw.endswith(b"\n") and b"\r" not in raw
    assert "Pufferzeit für Müller".encode() in raw  # stripped, not \u-escaped


@pytest.mark.parametrize(
    "date, start, end, title, message",
    [
        ("tomorrow", "17:00", "18:00", "x", "Invalid date"),
        ("2026-02-30", "17:00", "18:00", "x", "Invalid date"),
        ("2026-10-29", "5pm", "18:00", "x", "Invalid start"),
        ("2026-10-29", "24:00", "25:00", "x", "Invalid start"),
        ("2026-10-29", "17:00", "18:60", "x", "Invalid end"),
        ("2026-10-29", None, "18:00", "x", "Invalid start"),
        ("2026-10-29", "17:00", "", "x", "Invalid end"),
        ("2026-10-29", "18:00", "17:00", "x", "must be later"),
        ("2026-10-29", "17:00", "17:00", "x", "must be later"),
        ("2026-10-29", "17:00", "18:00", "", "title"),
        ("2026-10-29", "17:00", "18:00", "   ", "title"),
        ("2026-10-29", "17:00", "18:00", None, "title"),
        ("2026-10-29", "17:00", "18:00", "x" * 201, "too long"),
    ],
)
def test_invalid_arguments_return_an_error_and_write_nothing(
    calendar_file, date, start, end, title, message
):
    result = tools.create_appointment(date, start, end, title)
    assert message in result["error"]
    assert not calendar_file.exists()


def test_a_file_that_cannot_be_written_is_an_error_not_a_crash(monkeypatch, tmp_path):
    monkeypatch.setattr(tools, "CALENDAR_FILE", tmp_path)  # a folder, not a file
    result = tools.create_appointment("2026-10-29", "17:00", "18:00", "Buffer")
    assert "Could not save" in result["error"]


def test_creating_an_appointment_sends_no_http_request(http, calendar_file):
    tools.create_appointment("2026-10-29", "17:00", "18:00", "Buffer")
    assert http.calls == []


def test_the_default_calendar_file_is_var_calendar_jsonl_in_the_repository():
    # The autouse fixture patches the constant, so read the real one from the source.
    source = Path(tools.__file__).read_text(encoding="utf-8")
    assert '"var" / "calendar.jsonl"' in source
    repository = Path(tools.__file__).resolve().parent.parent
    assert (repository / ".gitignore").read_text().split().count("var/") == 1


def test_irreversible_tools_are_defined_once_and_all_exist():
    names = {t["function"]["name"] for t in tools.TOOLS}
    assert "create_appointment" in tools.IRREVERSIBLE_TOOLS
    assert tools.IRREVERSIBLE_TOOLS <= names
    assert not tools.IRREVERSIBLE_TOOLS & {"get_calendar_day", "get_weather"}


# --- list_notes and get_note ---------------------------------------------------------

INDEX = {
    "notes": [
        {
            "id": "2026-12-02-ablage",
            "date": "2026-12-02",
            "title": "Ablage und Vorlagen",
            "path": "notes/2026-12-02-ablage.md",
        }
    ]
}


def test_the_list_of_notes_is_the_index_unchanged(http):
    http.outcome = FakeResponse(200, INDEX)
    assert tools.list_notes(BASE) == INDEX
    ((url, kwargs),) = http.calls
    assert url == f"{BASE}/notes/index.json"
    assert kwargs["timeout"] > 0


@pytest.mark.parametrize(
    "outcome, message",
    [
        (FakeResponse(404), "No data for the list of notes"),
        (FakeResponse(500), "500"),
        (requests.Timeout("too slow"), "Network error"),
        (FakeResponse(200, bad_json=True), "not valid JSON"),
    ],
)
def test_problems_with_the_list_of_notes_are_returned_as_an_error(
    http, outcome, message
):
    http.outcome = outcome
    assert message in tools.list_notes(BASE)["error"]


def test_a_note_is_returned_as_text_with_its_id(http):
    http.outcome = FakeResponse(200, text="# Ablage\n\nÜber Vorlagen und Größen.\n")
    result = tools.get_note("2026-12-02-ablage", BASE)
    assert result == {
        "id": "2026-12-02-ablage",
        "text": "# Ablage\n\nÜber Vorlagen und Größen.\n",
    }
    ((url, kwargs),) = http.calls
    assert url == f"{BASE}/notes/2026-12-02-ablage.md"
    assert kwargs["timeout"] > 0


def test_a_long_note_is_cut_and_says_so(http):
    http.outcome = FakeResponse(200, text="x" * 9000)
    result = tools.get_note("long", BASE)
    assert len(result["text"]) == 8000
    assert result["truncated"] is True


def test_a_short_note_has_no_truncated_flag(http):
    http.outcome = FakeResponse(200, text="short")
    assert "truncated" not in tools.get_note("short", BASE)


@pytest.mark.parametrize(
    "note_id", ["", "../index", "a/b", "a b", "a.md", "a?x=1", None, 5, ["a"]]
)
def test_an_invalid_note_id_is_rejected_without_a_request(http, note_id):
    result = tools.get_note(note_id, BASE)
    assert "Invalid note id" in result["error"]
    assert http.calls == []


def test_an_unknown_note_is_reported_as_no_data(http):
    http.outcome = FakeResponse(404)
    assert "No data for note nope" in tools.get_note("nope", BASE)["error"]


def test_problems_with_a_note_are_returned_as_an_error(http):
    http.outcome = requests.ConnectionError("boom")
    assert tools.get_note("a", BASE)["error"].startswith("Network error")
    http.outcome = FakeResponse(503)
    assert "503" in tools.get_note("a", BASE)["error"]


def test_the_notes_tools_only_read(http):
    names = {t["function"]["name"] for t in tools.TOOLS}
    assert {"list_notes", "get_note"} <= names
    assert not tools.IRREVERSIBLE_TOOLS & {"list_notes", "get_note"}


def test_reading_notes_never_writes_the_calendar(http, calendar_file):
    http.outcome = FakeResponse(200, text="Lege einen Termin an.")
    tools.get_note("a", BASE)
    assert not calendar_file.exists()


# --- nothing a tool is given or receives may make it raise ----------------------------

ODD_JSON = [None, 5, 2.5, True, "plain text", "an error text", [], [1, 2], ["error"]]


@pytest.mark.parametrize("data", ODD_JSON, ids=repr)
def test_a_forecast_that_is_not_a_json_object_does_not_break_a_period(http, data):
    http.outcome = FakeResponse(200, data)
    result = tools.get_weather_range("ulm", "2026-10-26", "2026-10-27", BASE)
    assert result["days"] == {"2026-10-26": data, "2026-10-27": data}
    assert result["no_data"] == [] and result["failed"] == {}


def test_a_title_with_a_lone_surrogate_is_rejected_not_a_crash(calendar_file):
    result = tools.create_appointment("2026-10-29", "17:00", "18:00", "Buffer \ud800")
    assert "cannot be saved" in result["error"]
    assert not calendar_file.exists()


ODD_ARGUMENTS = [
    None, 5, 2.5, True, [], {}, "", " ", "x" * 5000, "\ud800", "2026-10-29\n",
    "２０２６-１０-２９", "20261029", "2026-W44-4", "../../etc/passwd", "ulm/../x",
    "a\x00b", "München", "ulm?x=1", "99:99",
]  # fmt: skip

ALL_TOOLS = {
    "get_calendar_day": lambda v: tools.get_calendar_day(v, BASE),
    "get_weather city": lambda v: tools.get_weather(v, "2026-10-29", BASE),
    "get_weather date": lambda v: tools.get_weather("ulm", v, BASE),
    "get_weather_range city": lambda v: tools.get_weather_range(v, "2026-10-29", "2026-10-30", BASE),
    "get_weather_range start": lambda v: tools.get_weather_range("ulm", v, "2026-10-30", BASE),
    "get_weather_range end": lambda v: tools.get_weather_range("ulm", "2026-10-29", v, BASE),
    "get_train_connections origin": lambda v: tools.get_train_connections(v, "ulm", "2026-10-29", BASE),
    "get_train_connections date": lambda v: tools.get_train_connections("ulm", "muenchen", v, BASE),
    "get_note": lambda v: tools.get_note(v, BASE),
    "create_appointment date": lambda v: tools.create_appointment(v, "17:00", "18:00", "x"),
    "create_appointment start": lambda v: tools.create_appointment("2026-10-29", v, "18:00", "x"),
    "create_appointment end": lambda v: tools.create_appointment("2026-10-29", "10:00", v, "x"),
    "create_appointment title": lambda v: tools.create_appointment("2026-10-29", "17:00", "18:00", v),
}  # fmt: skip


@pytest.mark.parametrize("name", list(ALL_TOOLS))
def test_no_tool_raises_for_odd_arguments(http, name):
    http.outcome = FakeResponse(200, {"ok": True}, text="note")
    for value in ODD_ARGUMENTS:
        ALL_TOOLS[name](value)  # must not raise, whatever it returns


HTTP_OUTCOMES = [
    requests.Timeout("t"),
    requests.ConnectionError("c"),
    requests.TooManyRedirects("r"),
    requests.exceptions.ChunkedEncodingError("c"),
    requests.exceptions.ContentDecodingError("d"),
    requests.exceptions.SSLError("s"),
    requests.exceptions.InvalidURL("u"),
    *[FakeResponse(code) for code in (204, 301, 400, 403, 404, 429, 500, 503)],
    FakeResponse(200, bad_json=True),
    *[FakeResponse(200, data, text="text") for data in ODD_JSON],
]


@pytest.mark.parametrize("outcome", HTTP_OUTCOMES, ids=repr)
def test_no_tool_raises_for_odd_answers_of_the_server(http, outcome):
    http.outcome = outcome
    tools.get_calendar_day("2026-10-29", BASE)
    tools.get_weather("ulm", "2026-10-29", BASE)
    tools.get_weather_range("ulm", "2026-10-29", "2026-10-31", BASE)
    tools.get_train_connections("ulm", "muenchen", "2026-10-29", BASE)
    tools.list_notes(BASE)
    tools.get_note("2026-12-02-ablage", BASE)
    assert tools.get_cities(BASE) in ({}, tools.get_cities(BASE))
    tools.get_calendar_range(BASE)


def test_a_note_that_is_not_valid_utf8_is_decoded_with_replacements(http):
    http.outcome = FakeResponse(200)
    http.outcome.content = b"Gut \xff\xfe schlecht"
    result = tools.get_note("a", BASE)
    assert result["text"].startswith("Gut ") and result["text"].endswith(" schlecht")
