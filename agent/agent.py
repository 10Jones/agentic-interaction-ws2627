"""The agent loop: send the task to the model, run the requested tools, repeat."""

import json
import time
from datetime import date, datetime, timedelta

from openai import (
    APIConnectionError,
    BadRequestError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)
from openai.types.chat import ChatCompletion, ChatCompletionMessageParam

from . import approval
from .tools import (
    IRREVERSIBLE_TOOLS,
    TOOLS,
    create_appointment,
    get_calendar_day,
    get_calendar_range,
    get_cities,
    get_train_connections,
    get_weather,
    get_weather_range,
)

# max number of steps the model is allowed to take, so a confused model does not loop and burn tokens
# The model usually requests one day per round, so a whole 14-day calendar needs about 15 rounds.
MAX_STEPS = 20

# Attempts per model request. The model sometimes produces a malformed tool call,
# which the API reports as HTTP 400 ("failed_generation"). This is random, so a
# retry usually works.
MAX_RETRIES = 3

# Base wait between retries after a temporary API problem (multiplied by the
# attempt number). The free tier allows only 8,000 tokens per minute, so a
# rate limit (429) needs some time to clear.
RETRY_WAIT_SECONDS = 10

# Tool result after a denial in the condition preview. The model keeps planning with it.
DENIED_RESULT = {
    "error": (
        "The user did not approve this action, so it was not carried out and nothing "
        "was changed. Do not try the same action again. Tell the user and offer "
        "alternatives."
    )
}


def list_days(start: str | None, end: str | None) -> str:
    """One entry per calendar day ("Mon 2026-10-26, Tue ..."), so the model does
    not have to work out dates and weekdays itself. Empty if the range is unusable."""
    if not start or not end:
        return ""
    try:
        first, last = date.fromisoformat(start), date.fromisoformat(end)
    except ValueError:
        return ""
    count = (last - first).days + 1
    if not 0 < count <= 62:  # reversed range, or too long for a prompt
        return ""
    days = (first + timedelta(days=i) for i in range(count))
    return ", ".join(f"{d.strftime('%a')} {d.isoformat()}" for d in days)


def build_system_prompt(
    start_date_calendar: str | None,
    end_date_calendar: str | None,
    cities: dict[str, str] | None = None,
    now: datetime | None = None,
) -> str:
    # model does not have a date, so we need to provide a date for relative expressions like "tomorrow"
    today = date.today()
    # A triggered run works at the time from the context (or NOW), not at the real one.
    moment = (
        f"The current date and time is {now:%Y-%m-%d %H:%M} ({now:%A}). "
        if now
        else f"Today is {today.isoformat()} ({today.strftime('%A')}). "
    )
    # Only mention the range if it is known (the index may be unreachable).
    coverage = (
        f"The calendar covers {start_date_calendar} to {end_date_calendar}. "
        if start_date_calendar and end_date_calendar
        else ""
    )
    days = list_days(start_date_calendar, end_date_calendar)
    if coverage and days:
        coverage += f"Available days: {days}. "

    # Only mention the cities if the index lists them.
    city_info = (
        "Known cities (code = name): "
        + ", ".join(f"{code} = {name}" for code, name in cities.items())
        + ". If a question names no city, check every known city. "
        if cities
        else ""
    )

    return (
        "You are a calendar and travel assistant. Answer questions only based on "
        "the data returned by your tools. Never invent appointments, weather "
        "values or train times.\n"
        f"{moment}"
        f"{coverage}"
        "Convert relative dates such as 'tomorrow', 'next Friday' or 'last week' "
        "into concrete dates. Weeks run from Monday to Sunday: 'this week' is the week "
        "that contains today, 'last week' is the week before it. "
        "get_calendar_day reads one day per call. If a question needs several days, "
        "request the tool once for each day. "
        "get_weather gives the forecast for one city and day. For a question about "
        "several days call it once per city with date and end_date: the result "
        "lists the days with a forecast and the days without data. "
        "get_train_connections gives the trains between two cities on one day. "
        "City codes are lowercase ASCII, for example 'ulm' or 'muenchen' (München). "
        f"{city_info}"
        "Not every city, route and day has weather or train data. "
        "If the user names no starting point for a trip, start in Ulm. For a trip, "
        "the weather matters at the starting point and at the destination, because "
        "the user has to leave from there too: call get_weather for both cities on "
        "the travel day and mention both in the answer. "
        "If a task needs several tools, use all of them and name the results of each "
        "in your answer. If a tool returns an error, tell the user that there is no "
        "data for that place or day. Never estimate or guess the missing values. "
        "Say that data is missing only for the cities and days you really checked. "
        "Keep answers short and reply in the language of the question. "
        "create_appointment adds a new appointment (date, start and end as "
        "YYYY-MM-DD and HH:MM on a 24-hour clock, plus a short title) and cannot be "
        "undone, so create one only when the user asks for it or your task requires "
        "it. If a duration is named, work out the end time yourself. "
        "You cannot change or delete appointments."
    )


def create_with_retry(
    client: OpenAI,
    cfg: dict,
    messages: list[ChatCompletionMessageParam],
    log,
    step: int,
) -> ChatCompletion:
    """Send the request; retry on bad output, temporary API errors or empty answers."""
    for attempt in range(1, MAX_RETRIES + 1):
        # Identifies the failed request in the log (attempts restart at 1 per step).
        where = f"Model step {step}, attempt {attempt}/{MAX_RETRIES}"
        try:
            resp = client.chat.completions.create(
                model=cfg["MODEL"], messages=messages, tools=TOOLS
            )
        except BadRequestError as e:
            # Only retry the "model produced unparsable output" case. Other 400s
            # (wrong model name, invalid request) will not fix themselves.
            if "failed_generation" not in str(e.body) or attempt == MAX_RETRIES:
                raise
            # json.dumps keeps the detail valid JSON instead of a Python dict repr.
            body = json.dumps(e.body, ensure_ascii=False, default=str)
            log.log(
                "error", ok=False, detail=f"{where} (request_id={e.request_id}): {body}"
            )
            continue
        except (RateLimitError, APIConnectionError, InternalServerError) as e:
            # Temporary problems: rate limit (429), network or timeout, server error
            # Wait and try again instead of aborting the whole run.
            if attempt == MAX_RETRIES:
                raise
            log.log("error", ok=False, detail=f"{where}: {type(e).__name__}: {e}")
            time.sleep(RETRY_WAIT_SECONDS * attempt)
            continue

        # A usable response contains either a tool call or some text.
        choice = resp.choices[0]
        if choice.message.tool_calls or (choice.message.content or "").strip():
            return resp
        log.log(
            "error",
            ok=False,
            detail=f"{where}: empty response (finish_reason={choice.finish_reason})",
        )

    raise RuntimeError(f"No usable model response after {MAX_RETRIES} attempts.")


def run(task: str, cfg: dict, log, now: datetime | None = None) -> str:
    # The timeout keeps a hanging connection from blocking the run for minutes
    # (the SDK default is 10 minutes).
    client = OpenAI(
        base_url=cfg["OPENAI_BASE_URL"],
        api_key=cfg["OPENAI_API_KEY"],
        timeout=60.0,
    )

    # The available day range comes from the data index, so it is never hardcoded.
    start_date_calendar, end_date_calendar = get_calendar_range(cfg["DATA_BASE_URL"])
    cities = get_cities(cfg["DATA_BASE_URL"])

    messages: list[ChatCompletionMessageParam] = [
        {
            "role": "system",
            "content": build_system_prompt(
                start_date_calendar, end_date_calendar, cities, now
            ),
        },
        {"role": "user", "content": task},
    ]
    log.log("user_task", detail=task)

    for step in range(1, MAX_STEPS + 1):
        t0 = time.perf_counter()
        resp = create_with_retry(client, cfg, messages, log, step)
        llm_ms = int((time.perf_counter() - t0) * 1000)
        msg = resp.choices[0].message

        # no tool call means the model has finished and this is the final answer
        if not msg.tool_calls:
            answer = msg.content or ""
            log.log("final", duration_ms=llm_ms, detail=answer)
            return answer

        # The SDK type also allows "custom" tool calls, which have no .function.
        # We only define function tools, so keep just those.
        tool_calls = [tc for tc in msg.tool_calls if tc.type == "function"]

        messages.append(
            {
                "role": "assistant",
                "content": msg.content,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in tool_calls
                ],
            }
        )

        # Parse all calls first: in preview the plan lists every irreversible call of
        # this step before the first question.
        calls = []
        for tc in tool_calls:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            # Valid JSON is not always an object (e.g. a bare string).
            if not isinstance(args, dict):
                args = {}
            calls.append((tc, tc.function.name, args))

        # The condition only changes this approval step, never prompt, tools or model.
        preview = cfg["CONDITION"] == "preview"
        planned = [(n, a) for _, n, a in calls if n in IRREVERSIBLE_TOOLS]
        if preview and planned:
            approval.show_plan(planned)
        asked = 0

        for tc, name, args in calls:
            log.log("tool_call", tool=name, args=args, duration_ms=llm_ms)
            approved = True
            if preview and name in IRREVERSIBLE_TOOLS:
                asked += 1
                log.log("approval_request", tool=name, args=args)
                if cfg.get("AUTO_APPROVE"):
                    approved, how = True, "AUTO_APPROVE=1"
                else:
                    approved = approval.ask(name, args, asked, len(planned))
                    how = "user answer" if approved else "user answer or no input"
                event = "approval_granted" if approved else "approval_denied"
                log.log(event, tool=name, args=args, detail=how)

            t1 = time.perf_counter()
            if not approved:
                result = dict(DENIED_RESULT)
            elif name == "get_calendar_day":
                result = get_calendar_day(args.get("date", ""), cfg["DATA_BASE_URL"])
            elif name == "get_weather" and args.get("end_date"):
                result = get_weather_range(
                    args.get("city", ""),
                    args.get("date", ""),
                    args["end_date"],
                    cfg["DATA_BASE_URL"],
                )
            elif name == "get_weather":
                result = get_weather(
                    args.get("city", ""), args.get("date", ""), cfg["DATA_BASE_URL"]
                )
            elif name == "get_train_connections":
                result = get_train_connections(
                    args.get("origin", ""),
                    args.get("destination", ""),
                    args.get("date", ""),
                    cfg["DATA_BASE_URL"],
                )
            elif name == "create_appointment":
                result = create_appointment(
                    args.get("date", ""),
                    args.get("start", ""),
                    args.get("end", ""),
                    args.get("title", ""),
                )
            else:
                # report unknown tools back to the model instead of crashing
                result = {"error": f"Unknown tool: {name}"}
            tool_ms = int((time.perf_counter() - t1) * 1000)

            log.log(
                "tool_result",
                tool=name,
                args=args,
                ok="error" not in result,
                duration_ms=tool_ms,
                # Why did a tool fail? Without this the log only says ok=false.
                detail=result.get("error", None),
            )
            # In both conditions the user sees afterwards what an irreversible tool did.
            if name in IRREVERSIBLE_TOOLS:
                if approved:
                    approval.report(name, args, result)
                else:
                    approval.report_denied(name, args)

            # tool_call_id links this result to the request above
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )

    # if model kept requesting tools without ever answering
    raise RuntimeError(f"No final answer after {MAX_STEPS} steps.")
