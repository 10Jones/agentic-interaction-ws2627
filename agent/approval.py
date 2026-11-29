"""The approval step for irreversible tools (condition "preview").

Everything the user sees here goes to stderr, stdout stays reserved for the answer.
"""

import json
import sys

# Answers that count as a yes. Everything else, also no input at all, is a no.
_YES = {"y", "yes", "j", "ja"}


def describe(name: str, args: dict) -> str:
    """One readable line for an action, e.g. create_appointment(date="2026-10-29")."""
    shown = ", ".join(
        f"{key}={json.dumps(value, ensure_ascii=False)}" for key, value in args.items()
    )
    return f"{name}({shown})"


def show_plan(actions: list[tuple[str, dict]]) -> None:
    """Show what the agent wants to do, before anything is asked or executed."""
    print("Plan: the agent wants to carry out these actions:", file=sys.stderr)
    for number, (name, args) in enumerate(actions, start=1):
        print(f"  {number}. {describe(name, args)}", file=sys.stderr)


def ask(name: str, args: dict, number: int, total: int) -> bool:
    """Ask whether one action may be carried out. No input counts as no."""
    print(
        f"Approve action {number}/{total}: {describe(name, args)}? [y/N] ",
        end="",
        file=sys.stderr,
        flush=True,
    )
    try:
        answer = sys.stdin.readline()
    except (OSError, ValueError):  # stdin closed or not decodable
        answer = ""
    if not answer:  # end of input: finish the prompt line
        print(file=sys.stderr)
    return answer.strip().lower() in _YES


def report(name: str, args: dict, result: dict) -> None:
    """Tell the user afterwards what an approved or direct action led to."""
    if "error" in result:
        print(f"Failed: {describe(name, args)}: {result['error']}", file=sys.stderr)
    else:
        print(f"Done: {describe(name, args)}", file=sys.stderr)


def report_denied(name: str, args: dict) -> None:
    print(f"Not approved, nothing was changed: {describe(name, args)}", file=sys.stderr)