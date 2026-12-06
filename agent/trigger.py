"""Second entry point: python -m agent --trigger

A single run without a task, as a cron entry would start it (no service, no loop).
The agent reads the context (time, quiet hours, signals) and decides IN CODE whether
there is anything to do. Only with a signal outside quiet hours the model gets a task.
"""

import json
import re
from dataclasses import dataclass
from datetime import datetime, time
from typing import Any

import requests

from .agent import run

# Everything this module assumes about the format of context.json is in this block
# and in the parse functions below: the names under which the parts may be listed.
NOW_KEYS = ("now", "current_time", "currentTime", "time", "datetime")
QUIET_KEYS = ("quiet_hours", "quietHours", "quiet", "ruhezeiten")
SIGNAL_KEYS = ("signals", "signal", "hints", "hinweise", "triggers")
START_KEYS = ("start", "from", "begin")
END_KEYS = ("end", "to", "until")

# What "feasible" means for a known type of signal. Without this a small model tends to
# book something that does not fit. Unknown types only get the general instruction.
HINTS = {
    "travel_time": (
        "For this signal, look up the appointments of that day in the calendar and "
        "the train connections between their places. A connection is feasible only "
        "if it departs after the first appointment ends and after the current time, "
        "and arrives before the second appointment starts. If one is feasible, block "
        "the travel time with create_appointment from its departure to its arrival "
        "(title with the route, for example 'Train Ulm - Muenchen'). If none is, or "
        "there are no train data for that day, create nothing. "
    ),
}

Window = tuple[time, time]


class ContextError(RuntimeError):
    """The context cannot be loaded or does not look as expected. The run ends as
    an error (exit code 1) instead of guessing, so it never acts on a wrong reading."""


@dataclass
class Context:
    raw: dict
    now: datetime
    now_source: str  # "NOW" or "context.json"
    quiet_hours: list[Window]
    signals: list[Any]
    signal_key: str | None  # the key the signals were found under, None if none
    now_key: str | None = None  # the key of the time in the file, None if it has none


@dataclass
class Decision:
    act: bool
    reason: str  # "signal", "quiet hours" or "no signal", also written to the log
    message: str  # for the user when nothing is done
    signal: Any = None


# --- loading and reading the context --------------------------------------------------


def load_context(base_url: str) -> dict:
    """Read context.json. This happens on every run, nothing is cached."""
    url = f"{base_url}/context.json"
    try:
        resp = requests.get(url, timeout=10)
    except requests.RequestException as e:
        raise ContextError(f"Could not load the context: {e}") from e
    if resp.status_code == 404:
        raise ContextError(f"No context found at {url} (HTTP 404)")
    if not resp.ok:
        raise ContextError(f"HTTP {resp.status_code} while loading {url}")
    try:
        data = resp.json()
    except ValueError as e:
        raise ContextError(f"{url} is not valid JSON") from e
    if not isinstance(data, dict):
        raise ContextError(f"{url} must contain a JSON object")
    return data


def _first(raw: dict, keys: tuple[str, ...]) -> tuple[str | None, Any]:
    for key in keys:
        if key in raw:
            return key, raw[key]
    return None, None


def _parse_now(value: Any, label: str) -> datetime:
    """Parse e.g. 2026-10-29T23:10. Time zones are dropped: only the clock matters."""
    text = value.strip() if isinstance(value, str) else ""
    if not ("T" in text or " " in text):  # a date alone is not a point in time
        raise ContextError(f"Invalid {label} {value!r}, expected YYYY-MM-DDTHH:MM")
    try:
        return datetime.fromisoformat(text).replace(tzinfo=None)
    except ValueError as e:
        raise ContextError(
            f"Invalid {label} {value!r}, expected YYYY-MM-DDTHH:MM"
        ) from e


_TIME = re.compile(r"\s*([01]?\d|2[0-3]):([0-5]\d)(?::[0-5]\d)?\s*")
_RANGE = re.compile(r"(.+?)\s*(?:-|\u2013|\u2014|\bto\b|\bbis\b)\s*(.+)")


def _time_of_day(value: Any) -> time | None:
    match = _TIME.fullmatch(value) if isinstance(value, str) else None
    return time(int(match.group(1)), int(match.group(2))) if match else None


def _window(start: Any, end: Any) -> Window:
    first, last = _time_of_day(start), _time_of_day(end)
    # start == end would be an empty or a 24-hour window: too unclear to act on
    if first is None or last is None or first == last:
        raise ContextError(f"Cannot use the quiet hours {start!r} to {end!r}")
    return first, last


def _windows(value: Any) -> list[Window]:
    """Quiet hours as a list of (start, end). Understands {"start", "end"}, a pair
    ["22:00", "07:00"], a text "22:00-07:00" and a list of these."""
    if value is None or value in ("", [], {}):
        return []
    if isinstance(value, str):
        match = _RANGE.fullmatch(value.strip())
        if not match:
            raise ContextError(f"Cannot read the quiet hours {value!r}")
        return [_window(match.group(1), match.group(2))]
    if isinstance(value, dict):
        return [_window(_first(value, START_KEYS)[1], _first(value, END_KEYS)[1])]
    if isinstance(value, list):
        if len(value) == 2 and all(_time_of_day(item) for item in value):
            return [_window(value[0], value[1])]
        return [window for item in value for window in _windows(item)]
    raise ContextError(f"Cannot read the quiet hours {value!r}")


def _signals(value: Any) -> list[Any]:
    """The signals as a list. Missing, null, empty entries and [] mean: no signal."""
    if value is None:
        return []
    items = value if isinstance(value, list) else [value]
    return [item for item in items if item not in (None, "", [], {})]


def parse_context(raw: Any, now_override: str | None = None) -> Context:
    if not isinstance(raw, dict):
        raise ContextError("The context must be a JSON object")
    now_key, now_value = _first(raw, NOW_KEYS)
    if now_override:  # NOW replaces the time from the context
        now, source = _parse_now(now_override, "NOW"), "NOW"
    elif now_key is None:
        raise ContextError(
            "No current time in the context (looked for "
            f"{', '.join(NOW_KEYS)}; found: {', '.join(raw) or 'nothing'}). "
            "NOW can replace it."
        )
    else:
        now, source = _parse_now(now_value, now_key), "context.json"

    key, value = _first(raw, QUIET_KEYS)
    if key is None:
        # Not knowing the quiet hours must never mean "no quiet hours"
        raise ContextError(
            "No quiet hours in the context (looked for "
            f"{', '.join(QUIET_KEYS)}; found: {', '.join(raw) or 'nothing'})"
        )
    quiet_hours = _windows(value)

    signal_key, value = _first(raw, SIGNAL_KEYS)
    return Context(raw, now, source, quiet_hours, _signals(value), signal_key, now_key)


# --- the rule: decided in code, not by the model ----------------------------------------


def active_window(at: time, windows: list[Window]) -> Window | None:
    """The quiet window that contains `at`, if any. Start counts, end does not.
    A window like 22:00-07:00 runs over midnight."""
    for start, end in windows:
        inside = start <= at < end if start < end else (at >= start or at < end)
        if inside:
            return start, end
    return None


def decide(ctx: Context) -> Decision:
    stamp = f"{ctx.now:%Y-%m-%d %H:%M}"
    window = active_window(ctx.now.time(), ctx.quiet_hours)
    if window:
        start, end = window
        return Decision(
            False,
            "quiet hours",
            f"Quiet hours ({start:%H:%M}-{end:%H:%M}): it is {stamp}, so I do nothing.",
        )
    if not ctx.signals:
        return Decision(
            False,
            "no signal",
            f"No signal in the context at {stamp}, so I do nothing.",
        )
    return Decision(True, "signal", "", ctx.signals[0])  # one run handles one signal


def build_task(ctx: Context, signal: Any) -> str:
    """Turn the signal into the task for the model. It never mentions the condition."""
    # The time of the run is named once, in "Current time". A time in the file would
    # contradict it when NOW replaces it, so it is left out of the rest.
    rest = {k: v for k, v in ctx.raw.items() if k not in (ctx.signal_key, ctx.now_key)}
    kind = signal.get("type") if isinstance(signal, dict) else None
    hint = HINTS.get(kind, "") if isinstance(kind, str) else ""
    return (
        "A signal appeared in your context. Nobody asked you anything, so work out "
        "yourself what it requires.\n"
        f"Current time: {ctx.now:%Y-%m-%dT%H:%M}\n"
        f"Signal: {json.dumps(signal, ensure_ascii=False)}\n"
        f"Rest of the context: {json.dumps(rest, ensure_ascii=False)}\n"
        "Turn the signal into a concrete task and work on it with your tools: check "
        "the facts first (calendar, weather, train connections). If there is a "
        "feasible solution, carry it out, for example by creating an appointment. "
        "If there is no feasible solution, create nothing and say clearly that there "
        "is none and why. "
        f"{hint}"
        "Finish with a short statement of what you did or did not do."
    )


def run_trigger(cfg: dict, log) -> str:
    """One triggered run. Returns the text for standard output: the reason why
    nothing was done, or the answer of the model."""
    ctx = parse_context(load_context(cfg["DATA_BASE_URL"]), cfg.get("NOW"))
    decision = decide(ctx)
    log.log(
        "trigger",
        args={
            "signal": decision.signal,
            "other_signals": max(len(ctx.signals) - 1, 0) if decision.act else 0,
            "now": f"{ctx.now:%Y-%m-%dT%H:%M}",
            "now_source": ctx.now_source,
            "quiet_hours": [f"{s:%H:%M}-{e:%H:%M}" for s, e in ctx.quiet_hours],
        },
        detail=decision.reason,
    )
    if not decision.act:
        log.log("final", detail=decision.message)
        return decision.message
    return run(build_task(ctx, decision.signal), cfg, log, now=ctx.now)
