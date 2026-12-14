"""Reads the configuration from the environment and the .env file."""

import os
from typing import Any

from dotenv import load_dotenv

# these must be set, either in real environment or in .env file
REQUIRED = ["OPENAI_BASE_URL", "MODEL", "OPENAI_API_KEY", "DATA_BASE_URL"]

# The two conditions of the study. CONDITION must be one of them, there is no default.
CONDITIONS = ("preview", "direct")


def load_config() -> dict:
    """Loads variables from .env into os.environ.
    Variables that are already set in real environment are overwritten.
    """

    load_dotenv()
    missing = [k for k in REQUIRED if not os.getenv(k)]
    if missing:
        raise RuntimeError(f"Missing env variable: {', '.join(missing)}")
    # Any: the values are strings, except AUTO_APPROVE, which is a bool
    cfg: dict[str, Any] = {k: os.environ[k] for k in REQUIRED}
    # remove trailing slash so URLs later do not produce "//"
    cfg["DATA_BASE_URL"] = cfg["DATA_BASE_URL"].rstrip("/")

    # strip(): in the Windows cmd, "set CONDITION=preview && ..." keeps a trailing space
    condition = os.getenv("CONDITION", "").strip()
    if condition not in CONDITIONS:
        shown = f"'{condition}'" if condition else "missing"
        raise RuntimeError(
            f"CONDITION must be one of: {', '.join(CONDITIONS)} (it is {shown})"
        )
    cfg["CONDITION"] = condition
    # Only the exact value 1 approves actions without asking (condition preview).
    cfg["AUTO_APPROVE"] = os.getenv("AUTO_APPROVE", "").strip() == "1"
    # Optional, only used by --trigger: replaces the time from context.json.
    # The format is checked there, so ordinary runs do not depend on it.
    cfg["NOW"] = os.getenv("NOW", "").strip() or None
    # The safeguard is on by default. GUARD=off exists only to reproduce an attack
    # without it (see SAFEGUARDS.md). The agent warns on stderr and logs guard_off.
    guard = os.getenv("GUARD", "").strip().lower() or "on"
    if guard not in ("on", "off"):
        raise RuntimeError(f"GUARD must be on or off (it is '{guard}')")
    cfg["GUARD"] = guard == "on"
    return cfg
