"""Internal worker. Use the parent launcher to isolate a private model installation."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

from research.phase20.direct import ResponseWorker
from research.phase20.interface import checked_json, digest, encode, write_new

from .contracts import deliver, read_request
from .installation import Installation, check_sources


def _worker_scratch(scratch: Path):
    """Windows keeps loaded libraries open until process exit.

    Only in the disposable worker, let Python defer deletion of locked files
    to the waiting parent. The parent still performs strict recursive cleanup
    after the worker exits. All native builds stay in its private directory.
    """
    if os.name != "nt":
        return
    import tempfile

    if (scratch.resolve() != Path.cwd().resolve()
            or Path(os.environ["TMPDIR"]).resolve() != scratch.resolve()):
        raise ValueError("Expected the isolated prediction directory.")

    class NativeTemporaryDirectory(tempfile.TemporaryDirectory):
        def __init__(self, *args, **kwargs):
            kwargs.setdefault("ignore_cleanup_errors", True)
            super().__init__(*args, **kwargs)

    tempfile.tempdir = str(scratch)
    tempfile.TemporaryDirectory = NativeTemporaryDirectory


def _reviewed(source, installation, scratch, config):
    """Use the unmodified reviewed-human engine, including its persistent private receipt."""
    destination = scratch / "reviewed"
    cmd = [installation.auxiliary_python, "-B", "-m", "research.phase20", "predict",
           str(source), str(destination), "--threads", str(installation.threads),
           "--chemistry-python", sys.executable]
    if config is not None:
        cmd.extend(("--response-config", str(config)))
    # The digest-verified reviewed script imports an adjacent module by name. Its
    # launcher starts inside a newly created directory and verifies that module.
    env = os.environ.copy()
    env.pop("PYTHONSAFEPATH", None)
    subprocess.run(cmd, check=True, env=env, cwd=scratch)
    receipt = checked_json((destination / "complete.json").read_bytes())
    packet = (destination / "predictions.json").read_bytes()
    if receipt["files"]["predictions.json"] != digest(packet):
        raise ValueError("Reviewed prediction receipt mismatch.")
    return checked_json(packet)


def main(source: Path, destination: Path, settings: Path):
    check_sources()
    installation = Installation.read(settings)
    _, request = read_request(source)
    installation.accepts(request)
    scratch = source.parent
    _worker_scratch(scratch)
    config = None
    if request.response:
        config = scratch / "response.json"
        write_new(config, encode(installation.locations("response")))
    if request.coverage == "established":
        from .established import predict
        scorer = ResponseWorker(installation.auxiliary_python, config) if request.response else None
        extra = scratch / "admission.json"
        admission = checked_json(extra.read_bytes()) if extra.exists() else None
        result = predict(request, installation, scorer, admission=admission)
    else:
        result = _reviewed(source, installation, scratch, config)
    deliver(result, request, destination)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
