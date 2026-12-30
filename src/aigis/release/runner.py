"""Launch isolated, CPU-only inference, then recheck the committed downloads."""
from __future__ import annotations

from pathlib import Path
import os
import signal
import subprocess
import sys
import tempfile

from research.phase20.interface import encode, write_new

from .contracts import read_request, verify
from .installation import Installation, check_sources


def predict(request_path: Path, output: Path, installation_path: Path, *,
            timeout: float | None = None, quiet: bool = False, admission=None) -> dict:
    if output.is_symlink() or output.exists():
        raise FileExistsError("Use a new output directory.")
    check_sources()
    installation = Installation.read(installation_path)
    payload, req = read_request(request_path)
    installation.accepts(req)
    if req.coverage == "reviewed" and not os.environ.get("PBS_JOBID"):
        raise RuntimeError("The reviewed release requires its scheduled PBS worker.")
    with tempfile.TemporaryDirectory(prefix="aigis-job-") as work:
        scratch = Path(work).resolve()
        env = installation.worker_env(scratch)
        # Snapshot the validated inputs in a private directory. Never invoke the
        # interpreter on a mutable caller-owned request or on SMILES arguments.
        source, settings = scratch / "request.json", scratch / "installation.json"
        write_new(source, encode(payload))
        installation.save(settings)
        if admission is not None:
            if req.coverage != "established":
                raise ValueError("Invalid admission axis.")
            write_new(scratch / "admission.json", encode(admission))
        cmd = [sys.executable, "-B", "-m", "aigis.release.worker",
               str(source), str(output.absolute()), str(settings)]
        proc = subprocess.Popen(cmd, env=env, cwd=scratch, stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL if quiet else sys.stderr,
                                stderr=subprocess.DEVNULL if quiet else None,
                                start_new_session=os.name == "posix")
        try:
            status = proc.wait(timeout=timeout)
        except BaseException:
            if os.name == "posix":
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                proc.kill()
            proc.wait()
            raise
        if status:
            raise RuntimeError(f"The inference worker exited with status {status}.")
    return verify(output, req)
