"""Entry points: python -m agent "<task>" and python -m agent --trigger"""

import io
import sys

from openai import OpenAIError

from .agent import run
from .config import load_config
from .logger import RunLogger
from .trigger import run_trigger

USAGE = 'use the following: python -m agent "<task>" or python -m agent --trigger'


def main() -> int:
    # guarantee windows console utf-8 format to avoid crashes with non-ASCII characters
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8")

    if len(sys.argv) < 2:
        print(f"Missing task, {USAGE}", file=sys.stderr)
        return 2
    if len(sys.argv) > 2:
        print(f"Too many arguments, {USAGE}", file=sys.stderr)
        return 2
    # --trigger is the second entry point: no task, the agent decides itself
    triggered = sys.argv[1] == "--trigger"
    # A mistyped option (--triger) must not be sent to the model as a task.
    if sys.argv[1].startswith("--") and not triggered:
        print(f"Unknown option {sys.argv[1]}, {USAGE}", file=sys.stderr)
        return 2

    # load config before logger, cause logger need config information.
    # if there is an error with config, there will be no written logs so far
    try:
        cfg = load_config()
    except RuntimeError as e:
        print(e, file=sys.stderr)
        return 1

    log = RunLogger(
        cfg["MODEL"],
        condition=cfg["CONDITION"],
        origin="triggered" if triggered else "requested",
    )
    try:
        answer = run_trigger(cfg, log) if triggered else run(sys.argv[1], cfg, log)
    # if there is any failure (network, API, no answer) it is logged and reported
    except (OpenAIError, RuntimeError) as e:
        log.log("error", ok=False, detail=str(e))
        print(f"Error: {e}", file=sys.stderr)
        return 1
    except Exception as e:
        # Unexpected bug: make sure the log still records how the run ended,
        # then re-raise so Python prints the traceback and exits with code 1.
        log.log("error", ok=False, detail=f"unexpected {type(e).__name__}: {e}")
        print(f"Error: {e}", file=sys.stderr)
        raise
    finally:
        log.close()

    print(answer)
    return 0


if __name__ == "__main__":
    sys.exit(main())
