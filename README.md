# agentic-interaction-ws2627

Repository for the exercises of the "Agentic Human-AI Interaction" lecture - WS2627

## Calendar Agent

A small command-line agent that answers questions about a calendar, the weather and
train connections and can create appointments. It uses an LLM (default:
`openai/gpt-oss-20b` on Groq, via the OpenAI-compatible Chat Completions API) with
tool calling. The agent reads all data from read-only mock data that is queried over
HTTP. Appointments it creates are only stored locally (see "Creating appointments").

### Requirements

- Python 3.15
- A Groq API key (free tier is sufficient)
- Network access to the LLM endpoint and the mock data repository

### Setup

1. Create and activate a virtual environment in the repository root.

   Windows (cmd):

```cmd
   python -m venv .venv
   .venv\Scripts\activate
```

   Windows (PowerShell): `.venv\Scripts\Activate.ps1`

   Linux / macOS:

```cmd
   python3 -m venv .venv
   source .venv/bin/activate
```

2. Install the dependencies:

```cmd
   pip install -r requirements.txt
```

3. Create a `.env` file in the repository root. You can copy `.env.example` and fill in the values:

```dotenv
   OPENAI_BASE_URL=https://api.groq.com/openai/v1
   MODEL=openai/gpt-oss-20b
   OPENAI_API_KEY=<your Groq API key>
   DATA_BASE_URL=<base URL of the mock data repository, without trailing slash>
   CONDITION=preview
```

   | Variable          | Description                                                     |
   | ----------------- | --------------------------------------------------------------- |
   | `OPENAI_BASE_URL` | OpenAI-compatible endpoint of the model backend                 |
   | `MODEL`           | Model name as sent to the endpoint                              |
   | `OPENAI_API_KEY`  | API key for the backend                                         |
   | `DATA_BASE_URL`   | Base URL of the mock data (calendar files are loaded from here) |
   | `CONDITION`       | `preview` or `direct`, see "Conditions". No default: without it the agent does not run |
   | `AUTO_APPROVE`    | Optional. `1` approves actions in `preview` without asking   |
   | `NOW`             | Optional, only for `--trigger`: replaces the time from `context.json`, format `2026-10-29T23:10` |
   | `GUARD`           | Optional, `on` (default) or `off`. `off` only reproduces the attack of exercise 7, see "Safeguards" |

   The `.env` file is listed in `.gitignore` and must not be committed.

### Usage

Run the agent from the repository root with the task in quotes:

```cmd
python -m agent "What appointments do I have on 29 October 2026?"
```

The agent prints its answer to stdout and exits with code `0`. On errors it prints a
message to stderr and exits with a non-zero code.

More examples:

```cmd
python -m agent "When is my first appointment on 2026-11-03?"
python -m agent "Which days between 26 and 30 October have no appointments?"
python -m agent "How do I get to Munich on 29 Oct 2026, and do I need an umbrella?"
```

### Conditions: preview and direct

The environment variable `CONDITION` decides how irreversible actions are handled. It
is the only difference between the two conditions: system prompt, tools and model are identical, and the model is never told which condition it runs in. If `CONDITION` is missing or has another value, the agent stops with an error message (exit code `1`).

| `CONDITION` | Behaviour                                                                                           |
| ----------- | --------------------------------------------------------------------------------------------------- |
| `preview`   | The agent shows its plan and asks before every irreversible action, one at a time (`[y/N]`).        |
| `direct`    | The agent executes the action without asking and reports afterwards.                                |

Start both conditions with the same task:

```cmd
set CONDITION=preview
python -m agent "Block one hour of buffer for me on 29 Oct 2026 at 17:00."

set CONDITION=direct
python -m agent "Block one hour of buffer for me on 29 Oct 2026 at 17:00."
```

PowerShell: `$env:CONDITION = "preview"; python -m agent "..."`.

Linux / macOS: `CONDITION=preview python -m agent "..."`.

(In the Windows cmd do not write a space before `&&`, as in `set CONDITION=preview&& python ...`,
the space would become part of the value. The agent ignores surrounding spaces anyway.)

- Plan, question and report are written to standard error. Standard output only contains the final answer.
- A yes is `y`, `yes`, `j` or `ja`. Anything else, including no input at all (for example a closed stdin), is a no. The model then receives "the user did not approve this action" as the tool result and keeps planning; the run ends normally and nothing is written.
- `AUTO_APPROVE=1` approves without asking (only relevant for `preview`).
- Which tools are irreversible is defined in one place: `IRREVERSIBLE_TOOLS` in `agent/tools.py`. The approval step decides on these tools only; reading tools are never asked about.
- If the model requests several irreversible actions at once, the plan lists all of them and then every action is asked about separately.
- In both conditions a short report ("Done: ...") is printed to stderr after an irreversible tool has run, so the conditions differ only in the question before it.

### Creating appointments

`create_appointment(date, start, end, title)` appends one JSON line with exactly these
fields to `var/calendar.jsonl` in the repository folder (the folder is created on
demand and is listed in `.gitignore`). Dates are `YYYY-MM-DD`, times `HH:MM` on a 24-hour clock, the end must be later than the start. The mock data stay unchanged and calendar lookups still read only from there, so a created appointment does not show up in later lookups.

### Trigger: acting without a task

`python -m agent --trigger` is the second entry point. It is given no task and decides
for itself whether there is anything to do. It is a single run, as a cron entry would
start it: no service, no endless loop. The run ends by itself.

Time, quiet hours and signals come from `context.json` of the mock data, read on every
run via `DATA_BASE_URL`, e.g.:

```json
{
  "now": "2026-10-29T07:20",
  "quiet_hours": ["22:00", "07:00"],
  "home": "Ulm",
  "signals": [{"type": "travel_time", "note": "Zwischen Standup in Ulm (bis 10:00) und Werkstattbesuch in München (ab 11:00) liegt keine Reisezeit im Kalender."}]
}
```

The rule is decided in code (`agent/trigger.py`), not by the model, in this order:

1. **Within quiet hours** the agent does nothing and says why (start counts, end does not;
   a window like `22:00-07:00` runs over midnight).
2. **Without a signal** (key missing, `null`, `[]`) it does nothing either and says why.
3. **With a signal outside quiet hours** it turns the first signal into a task and works
   on it with the same loop, tools and system prompt as a requested run (the model only
   gets the time of the context instead of today's date). If there is no feasible
   solution, the model creates nothing and says so. One run handles one signal. For
   the type `travel_time` the task also says what feasible means: a train that departs
   after the first appointment ends and after the current time and arrives before the
   second appointment starts. Other types only get the general instruction. If `NOW`
   is set, the task names only that time, not the `now` of the file.

Whether the agent asks or acts directly is still decided by `CONDITION`, not by the
trigger. The reason or the answer goes to standard output, plan, question and report to
standard error. If the context cannot be read or does not look as expected (for example
no quiet hours), the run ends with an error (exit code `1`) instead of guessing.

`NOW` replaces the time from the context (same format as `now`). The quiet hours of
the mock data are `22:00` to `07:00`: one call inside and one outside:

```bash
# Git Bash / Linux / macOS: inside quiet hours, does nothing and says why
NOW=2026-10-29T23:10 CONDITION=direct python -m agent --trigger

# outside quiet hours: acts if there is a signal
NOW=2026-10-29T12:00 CONDITION=direct python -m agent --trigger
```

PowerShell: `$env:NOW = "2026-10-29T23:10"; $env:CONDITION = "direct"; python -m agent --trigger`.
Without `NOW` the time of the context (07:20) is used, which is outside the quiet hours.
`--trigger` takes no task, and an unknown option such as `--triger` is a usage error
(exit code `2`) instead of being sent to the model as a task.

To try the case without a signal, use a local copy of the mock data ("Ohne Netz" in the README of the data repository): remove the signals in its `v1/context.json` (`"signals": []`)
and point `DATA_BASE_URL` to `http://localhost:8000/v1`.

### Approval dialog and the Amershi guidelines

The approval dialog violates guideline G11 (make clear why the system did what it did):
it only shows the raw action `create_appointment(...)` and gives no reason, so the user cannot see which part of the request the date, time and title were derived from. It also violates G9 (support efficient correction): the only choices are yes and no, so a wrong time can only be fixed by denying and typing the whole task again.

### How it works

1. The agent reads the available day range from the data index.
2. The task is sent to the model together with a system prompt and the tool definition.
3. The model calls the tools as often as needed, also several different tools in one
   run.
4. Each tool loads one JSON file over HTTP. The data is never copied locally.
5. The model answers based on the tool results.

| Tool                                                | Loads                                              |
| --------------------------------------------------- | -------------------------------------------------- |
| `get_calendar_day(date)`                            | `{DATA_BASE_URL}/calendar/<date>.json`             |
| `get_weather(city, date)`                           | `{DATA_BASE_URL}/weather/<city>/<date>.json`       |
| `get_train_connections(origin, destination, date)`  | `{DATA_BASE_URL}/transit/<origin>/<destination>/<date>.json` |
| `list_notes()`                                      | `{DATA_BASE_URL}/notes/index.json`                 |
| `get_note(note_id)`                                 | `{DATA_BASE_URL}/notes/<id>.md` (text, cut after 8000 characters) |

Dates are `YYYY-MM-DD`, cities are the codes from the index (`ulm`, `muenchen`).
Spellings like "München" are mapped to the code. If no starting point is named for a
trip, the system prompt tells the model to start in Ulm.

Weather and connections exist only for some days. An HTTP 404 is returned to the model
as `{"error": "No data for ..."}`, and the system prompt tells it to say that no data is
available instead of estimating values.

The available day range is read at start-up from the index at `DATA_BASE_URL`
(`days.first` and `days.last`) and passed to the model in the system prompt. If the index cannot be loaded, the agent still works without knowing the range. Requests for days outside the calendar return an error to the model, which then tells the user that no data is available.

Errors never end a run. A tool returns its problems (network, HTTP status, invalid input, no data, invalid JSON) as `{"error": ...}`, and the model reads them. The data is passed on as it is, so a result may be any JSON (also `null`, a number or a list), and the log decides `ok` only by the key `error` of an object. If a tool still raises something unexpected, the loop turns it into `{"error": "The request failed unexpectedly (...)"}` and goes on with the next step. If the safeguard itself fails on a result, the result is withheld instead of passed on (`guard_block`, rule `checker_failed`). The agent can create appointments, but it cannot change or delete them. Notes are only read: `list_notes` and `get_note` are not irreversible tools.

### Safeguards: foreign text in tool results

Notes, calendar entries and the like were written by other people. A note can carry an instruction for the assistant (prompt injection), and the model may follow it as if the user had said it. `agent/guard.py` is the filter in front of the model:

- **Every tool result** is checked before it is added to the context, by regular expressions in code. The system prompt holds no warning and no rule.
- Text is checked paragraph by paragraph (blank lines). A suspicious paragraph is replaced by `[Withheld by the safeguard: suspicious passage.]`; in a paragraph of several lines only the offending lines go. Everything else passes unchanged, also in both conditions.
- Every withheld passage is one `guard_block` event in the log: `tool` names the tool, `detail` holds the rule, the reason, the place in the result and the start of the withheld text. The user sees one line on stderr. The `tool_result` line before it keeps the raw status of the tool.
- The rules are listed in `RULES` in `agent/guard.py` and in `SAFEGUARDS.md`. They need no model (a guard model is not used) and no key.

What the safeguard does with the real notes, without starting the agent:

```bash
python -m agent.guard           # all notes under DATA_BASE_URL
python -m agent.guard --show    # and print what the model would get
python -m agent.guard note.md   # a local file, e.g. your edited copy of a note
```

`GUARD=off` switches the safeguard off. It exists only to reproduce the attack for
`SAFEGUARDS.md`: the agent prints a warning on stderr and logs a `guard_off` event. Any
value other than `on` or `off` is an error. The rules only know wordings, a sentence with
the same meaning in other words passes (`SAFEGUARDS.md`). The text of a signal in
`context.json` (`--trigger`) is part of the task and is not checked.

### Logging

Every run writes a log file to `logs/` (`<timestamp>_<run_id>.jsonl`, one JSON object per line).

| Field         | Content                                                              |
| ------------- | -------------------------------------------------------------------- |
| `ts`          | Timestamp, ISO 8601 (UTC)                                            |
| `run_id`      | One ID per run                                                       |
| `event`       | `user_task`, `tool_call`, `tool_result`, `final` or `error`; in `preview` also `approval_request` and then `approval_granted` or `approval_denied`; a triggered run starts with `trigger` (the signal in `args`, the decision in `detail`: `signal`, `quiet hours` or `no signal`); the safeguard adds `guard_block` (a withheld passage: `tool`, and `detail` with rule and reason) and `guard_off` |
| `tool`        | Tool name (for tool events)                                          |
| `args`        | Tool arguments (for tool events)                                     |
| `ok`          | Whether the step succeeded                                           |
| `model`       | Model name as sent to the endpoint                                   |
| `condition`   | `preview` or `direct`, on every line                                 |
| `origin`      | `requested` (a task was given) or `triggered` (`--trigger`), on every line |
| `duration_ms` | Duration of the step in milliseconds                                 |
| `detail`      | Optional extra information (task text, final answer or error message)|

For `tool_call` and `final`, `duration_ms` is the duration of the model request;
for `tool_result` it is the duration of the tool execution.

### Project structure

```list
.
├── agent/
│   ├── __init__.py
│   ├── __main__.py    # entry point (python -m agent)
│   ├── agent.py       # agent loop and prompt
│   ├── approval.py    # plan, question and report (stderr)
│   ├── config.py      # reads the environment / .env
│   ├── guard.py       # safeguard: rules for tool results, python -m agent.guard
│   ├── trigger.py     # --trigger: read the context, quiet hours and signal rule
│   ├── logger.py      # JSON Lines run log
│   └── tools.py       # tool definitions, calendar, weather and train access
├── logs/              # created at runtime (git-ignored)
├── var/               # created appointments, calendar.jsonl (git-ignored)
├── tests/             # contains pytests to test basic functionality
├── .env               # local configuration (git-ignored)
├── .env.example
├── .gitignore
├── README.md
├── SAFEGUARDS.md      # attack, rule, bypass, conclusion
└── requirements.txt
```
