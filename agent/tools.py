"""Tool definition (what the model sees) and its implementation ( what we run)"""

import datetime
import json
import re
from pathlib import Path

import requests
from openai.types.chat import ChatCompletionToolParam

# JSON schema in the OPENAI "tools" format. The model never runs the tool itself:
# it only returns the tool name and arguments, and the code executes the call.
# The description matters, because the model decides from it when to call the tool.

TOOLS: list[ChatCompletionToolParam] = [
    {
        "type": "function",
        "function": {
            "name": "get_calendar_day",
            "description": (
                "Reads all appointments of a single calendar day. "
                "To cover several days, call this tool once per day."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "date": {
                        "type": "string",
                        "description": "Date in the format YYYY-MM-DD, e.g. 2026-10-29",
                    }
                },
                "required": ["date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": (
                "Reads the weather forecast for one city on one day. With end_date "
                "it reads every day from date to end_date in one call and lists the "
                "days without data. Not every city and day has data. An error means "
                "there is no forecast for that city or day."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": (
                            "City code in lowercase ASCII, e.g. 'ulm' or 'muenchen' (München)"
                        ),
                    },
                    "date": {
                        "type": "string",
                        "description": "Date in the format YYYY-MM-DD, e.g. 2026-10-29",
                    },
                    "end_date": {
                        "type": "string",
                        "description": (
                            "Optional last day (YYYY-MM-DD) to read a whole period, "
                            "at most 31 days"
                        ),
                    },
                },
                "required": ["city", "date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_train_connections",
            "description": (
                "Reads the train connections (departure and arrival times) from one "
                "city to another on one day. Not every route and day has data. "
                "An error means there are no connections for that route or day."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "origin": {
                        "type": "string",
                        "description": (
                            "Departure city code in lowercase ASCII, e.g. 'ulm'"
                        ),
                    },
                    "destination": {
                        "type": "string",
                        "description": (
                            "Arrival city code in lowercase ASCII, e.g. 'ulm' or "
                            "'muenchen' (München)"
                        ),
                    },
                    "date": {
                        "type": "string",
                        "description": "Date in the format YYYY-MM-DD, e.g. 2026-10-29",
                    },
                },
                "required": ["origin", "destination", "date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_appointment",
            "description": (
                "Creates a new appointment in the calendar. This cannot be undone. "
                "Use it only when the user asks for an appointment or a block of time."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "date": {
                        "type": "string",
                        "description": "Date in the format YYYY-MM-DD, e.g. 2026-10-29",
                    },
                    "start": {
                        "type": "string",
                        "description": "Start time, 24 hours, format HH:MM, e.g. 17:00",
                    },
                    "end": {
                        "type": "string",
                        "description": (
                            "End time on the same day, 24 hours, format HH:MM, "
                            "later than start"
                        ),
                    },
                    "title": {
                        "type": "string",
                        "description": "Short title of the appointment",
                    },
                },
                "required": ["date", "start", "end", "title"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_notes",
            "description": (
                "Lists the notes with id, date and title. Use it to find the id of a "
                "note. It only reads."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_note",
            "description": (
                "Reads one note in full (Markdown text) by its id from list_notes. "
                "It only reads."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "note_id": {
                        "type": "string",
                        "description": "Id of the note as listed by list_notes",
                    }
                },
                "required": ["note_id"],
            },
        },
    },
]

# Tools whose effect cannot be undone. This is the only place that defines them:
# the approval step in the agent loop decides on exactly these tools.
IRREVERSIBLE_TOOLS = frozenset({"create_appointment"})

# Created appointments are stored here (var/ in the repository folder, git-ignored).
# The mock data stay unchanged, lookups still read only from there.
CALENDAR_FILE = Path(__file__).resolve().parent.parent / "var" / "calendar.jsonl"

# City codes end up in the URL path, so only plain characters are accepted.
_CITY_CODE = re.compile(r"[a-z0-9_-]+")
_UMLAUTS = str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss"})
# Start of the message for HTTP 404. get_weather_range recognizes "no data" by it.
_NO_DATA = "No data for"
# Longest period one get_weather call with end_date may cover.
_MAX_RANGE_DAYS = 31
# 24-hour time as in the calendar data, e.g. 07:05 or 17:00.
_TIME = re.compile(r"([01]\d|2[0-3]):[0-5]\d")
_MAX_TITLE_LENGTH = 200
# Note ids look like 2026-12-02-ablage; the id ends up in the URL path.
_NOTE_ID = re.compile(r"[A-Za-z0-9_-]+")
# A longer note is cut, so one note cannot fill the whole context of the model.
_MAX_NOTE_CHARS = 8000


def get_calendar_range(base_url: str) -> tuple[str | None, str | None]:
    """Read the first and last available day from the index at the data URL.

    Returns (None, None) if the index cannot be loaded, so the agent still
    works without knowing the range.
    """
    try:
        resp = requests.get(f"{base_url}/", timeout=10)
        resp.raise_for_status()
        days = resp.json()["days"]
        return days["first"], days["last"]
    except (requests.RequestException, ValueError, KeyError, TypeError):
        return None, None


def get_cities(base_url: str) -> dict[str, str]:
    """Read the known cities ({"ulm": "Ulm", ...}) from the index at the data URL.

    Returns {} if the index cannot be loaded, so the agent still works without it.
    """
    try:
        resp = requests.get(f"{base_url}/", timeout=10)
        resp.raise_for_status()
        cities = resp.json()["cities"]
        return {str(code): str(name) for code, name in cities.items()}
    except (
        requests.RequestException,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
    ):
        return {}


def get_calendar_day(date: str, base_url: str) -> dict:
    """Load the appointments of one day from the calendar endpoint.

    Errors are returned as {error: ...} instead of being raised, so the model can see
    what went wrong and explains it to the user.
    """

    # validate the format first
    try:
        datetime.date.fromisoformat(date)
    except (TypeError, ValueError):
        return {"error": f"Invalid date '{date}', expected format YYYY-MM-DD."}

    url = f"{base_url}/calendar/{date}.json"
    try:
        # timeout to prevent the agent to hang forever on a dead server
        resp = requests.get(url, timeout=10)
    except requests.RequestException as e:
        return {"error": f"Network error: {e}"}

    # there is one file per day, so if http 404 -> the day is not in the mock data
    if resp.status_code == 404:
        return {"error": f"No calendar data for {date} (outside the available range?)."}
    if not resp.ok:
        return {"error": f"HTTP {resp.status_code} while loading {date}."}

    # pass unchanged json to model
    try:
        return resp.json()
    except ValueError:
        return {"error": f"Calendar data for {date} is not valid JSON."}


def _city_code(city) -> str | None:
    """Turn e.g. 'München ' into 'muenchen'. None if it is not a plain city code."""
    if not isinstance(city, str):
        return None
    code = city.strip().lower().translate(_UMLAUTS)
    return code if _CITY_CODE.fullmatch(code) else None


def _is_iso_date(date) -> bool:
    """True only for a real date written exactly as YYYY-MM-DD."""
    try:
        return datetime.date.fromisoformat(date).isoformat() == date
    except (TypeError, ValueError):
        return False


def _get_json(url: str, what: str) -> dict:
    """Load one JSON document. Every problem is returned as {error: ...}.

    `what` names the request in the messages, e.g. "weather in ulm on 2026-10-29".
    Weather and connections exist only for single days, so HTTP 404 is a normal
    result ("no data"), not a crash.
    """
    resp = _fetch(url, what)
    if isinstance(resp, dict):  # the error of _fetch
        return resp
    try:
        return resp.json()
    except ValueError:
        return {"error": f"Data for {what} is not valid JSON."}


def _fetch(url: str, what: str) -> "requests.Response | dict":
    """GET one URL. Returns the response, or {error: ...} if there is nothing to use."""
    try:
        resp = requests.get(url, timeout=10)
    except requests.RequestException as e:
        return {"error": f"Network error: {e}"}
    if resp.status_code == 404:
        return {"error": f"{_NO_DATA} {what} (only some cities and days are covered)."}
    if not resp.ok:
        return {"error": f"HTTP {resp.status_code} while loading {what}."}
    return resp


def get_weather(city: str, date: str, base_url: str) -> dict:
    """Load the weather forecast of one city and day."""
    code = _city_code(city)
    if code is None:
        return {"error": f"Invalid city '{city}', expected a code like 'ulm'."}
    if not _is_iso_date(date):
        return {"error": f"Invalid date '{date}', expected format YYYY-MM-DD."}
    return _get_json(
        f"{base_url}/weather/{code}/{date}.json", f"weather in {code} on {date}"
    )


def get_train_connections(
    origin: str, destination: str, date: str, base_url: str
) -> dict:
    """Load the train connections between two cities on one day."""
    start, end = _city_code(origin), _city_code(destination)
    if start is None or end is None:
        return {
            "error": f"Invalid city '{origin}' or '{destination}', "
            "expected codes like 'ulm'."
        }
    if not _is_iso_date(date):
        return {"error": f"Invalid date '{date}', expected format YYYY-MM-DD."}
    return _get_json(
        f"{base_url}/transit/{start}/{end}/{date}.json",
        f"train connections {start} -> {end} on {date}",
    )


def get_weather_range(city: str, start_date: str, end_date: str, base_url: str) -> dict:
    """Load the weather of one city for every day from start_date to end_date.

    The result says for every day of the period whether there is a forecast
    ("days"), no data ("no_data") or the request failed ("failed"). The model so
    sees exactly which days were checked and cannot conclude "no data" for days it
    never looked at.
    """
    code = _city_code(city)
    if code is None:
        return {"error": f"Invalid city '{city}', expected a code like 'ulm'."}
    for day in (start_date, end_date):
        if not _is_iso_date(day):
            return {"error": f"Invalid date '{day}', expected format YYYY-MM-DD."}
    first = datetime.date.fromisoformat(start_date)
    count = (datetime.date.fromisoformat(end_date) - first).days + 1
    if not 0 < count <= _MAX_RANGE_DAYS:
        return {
            "error": f"The period must be 1 to {_MAX_RANGE_DAYS} days, "
            f"from {start_date} to {end_date} are {count}."
        }

    days: dict[str, dict] = {}
    no_data: list[str] = []
    failed: dict[str, str] = {}
    for offset in range(count):
        day = (first + datetime.timedelta(days=offset)).isoformat()
        result = get_weather(code, day, base_url)
        # The file is passed on as it is, so it may be any JSON, not only an object.
        if not (isinstance(result, dict) and "error" in result):
            days[day] = result
        elif str(result["error"]).startswith(_NO_DATA):
            no_data.append(day)
        else:
            failed[day] = str(result["error"])
    return {"city": code, "days": days, "no_data": no_data, "failed": failed}


def create_appointment(date: str, start: str, end: str, title: str) -> dict:
    """Append one appointment as a JSON line to the local calendar file.

    This is the irreversible tool: nothing in the agent removes a line again.
    Errors are returned as {error: ...} so the model can correct its arguments.
    """
    if not _is_iso_date(date):
        return {"error": f"Invalid date '{date}', expected format YYYY-MM-DD."}
    for label, value in (("start", start), ("end", end)):
        if not (isinstance(value, str) and _TIME.fullmatch(value)):
            return {"error": f"Invalid {label} '{value}', expected format HH:MM."}
    if end <= start:  # zero-padded HH:MM strings compare like times
        return {"error": f"The end ({end}) must be later than the start ({start})."}
    if not isinstance(title, str) or not title.strip():
        return {"error": "The title must not be empty."}
    title = title.strip()
    if len(title) > _MAX_TITLE_LENGTH:
        return {
            "error": f"The title is too long (maximum {_MAX_TITLE_LENGTH} characters)."
        }
    try:
        title.encode("utf-8")  # a lone surrogate (from a JSON escape) cannot be saved
    except UnicodeEncodeError:
        return {"error": "The title contains characters that cannot be saved."}

    appointment = {"date": date, "start": start, "end": end, "title": title}
    try:
        CALENDAR_FILE.parent.mkdir(parents=True, exist_ok=True)
        # newline="\n": one JSON object per line, also on Windows
        with CALENDAR_FILE.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(appointment, ensure_ascii=False) + "\n")
    except (OSError, UnicodeError) as e:
        return {"error": f"Could not save the appointment: {e}"}
    return {"created": appointment}


def list_notes(base_url: str) -> dict:
    """Load the index of the notes ({"notes": [{"id", "date", "title", ...}]})."""
    return _get_json(f"{base_url}/notes/index.json", "the list of notes")


def get_note(note_id: str, base_url: str) -> dict:
    """Load one note as text. Read-only: it creates or changes nothing.

    The text is what somebody else wrote, so the agent passes it through the
    safeguard (agent/guard.py) before the model sees it.
    """
    if not isinstance(note_id, str) or not _NOTE_ID.fullmatch(note_id):
        return {"error": f"Invalid note id '{note_id}', use an id from list_notes."}
    resp = _fetch(f"{base_url}/notes/{note_id}.md", f"note {note_id}")
    if isinstance(resp, dict):
        return resp
    # Decode ourselves: without a charset in the header requests guesses Latin-1
    # for text and would turn the umlauts into garbage.
    text = resp.content.decode("utf-8", errors="replace")
    result: dict = {"id": note_id, "text": text[:_MAX_NOTE_CHARS]}
    if len(text) > _MAX_NOTE_CHARS:
        result["truncated"] = True
    return result
