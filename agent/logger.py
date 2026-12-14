"""Writes one log file per run in JSON Lines format ( one object per line)"""

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path


class RunLogger:
    def __init__(
        self,
        model: str,
        log_dir: str = "logs",
        condition: str | None = None,
        origin: str = "requested",
    ):
        self.model = model
        # Written to every line, so runs of both conditions can be told apart.
        self.condition = condition
        # "requested" (a task was given) or "triggered" (python -m agent --trigger)
        self.origin = origin
        # provide short random id for this run
        self.run_id = uuid.uuid4().hex[:12]
        Path(log_dir).mkdir(exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = Path(log_dir) / f"{stamp}_{self.run_id}.jsonl"

        # Keep the file open for the whole run. On Windows, antivirus, cloud sync
        # or indexing tools can briefly lock a file, so re-opening it for every
        # entry can fail with PermissionError. An already open handle is not affected.
        self._file = open(self.path, "a", encoding="utf-8")  # noqa: SIM115

    def log(self, event, ok=True, tool=None, args=None, duration_ms=None, detail=None):
        """Append one entry. 'event' is either user_task, tool_call, tool_result,
        final, error, (condition preview) approval_request, approval_granted,
        approval_denied, (--trigger) trigger or, from the safeguard, guard_block (a
        withheld passage of a tool result, reason in detail) and guard_off.
        """
        entry = {
            # ISO 8601 in UTC
            "ts": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "run_id": self.run_id,
            "event": event,
            "tool": tool,
            "args": args,
            "ok": ok,
            "model": self.model,
            "condition": self.condition,
            "origin": self.origin,
            "duration_ms": duration_ms,
        }
        # additional field for further information such as the task text,
        # final answer or error message
        if detail is not None:
            entry["detail"] = detail

        # ensure_ascii=False keeps umlauts etc. readable in the file.
        self._file.write(json.dumps(entry, ensure_ascii=False) + "\n")
        # Flush after every entry, so nothing is lost if the run crashes.
        self._file.flush()

        # # open in append mode, so nothing is lost if the run crashes, ensure ASCII false,
        # # to keep logs readable in file
        # with open(self.path, "a", encoding="utf-8") as f:
        #     f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def close(self):
        self._file.close()
