"""Run one additional-target request in the private scratch directory."""

import json
from pathlib import Path

from paths24 import JOB
from workspace.dispatch import run


def main():
    if JOB != Path.cwd() or not __debug__:
        raise RuntimeError("Expected a private job directory with checks enabled.")
    request = json.loads((JOB / "request.json").read_bytes())
    try:
        run(request, JOB, lambda step: print(step, flush=True))
    except ValueError as exc:
        # Only application-defined panel errors are safe to show in the browser.
        if str(exc).startswith(("Panel check failed. ", "Use separate requests for distinct parents")):
            print(str(exc), flush=True)
            return 2
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
