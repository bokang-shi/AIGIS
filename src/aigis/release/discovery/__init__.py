"""Optional private Additional targets bank for the normal AIGIS workspace.

Only an operator file can select assets. The ordinary prediction process never
loads the history engine or changes its compound-overlap policy.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from research.phase20.interface import checked_json
from .validation import validate

HERE = Path(__file__).resolve().parent
ENGINE = HERE / "engine"
MANIFEST = "d2937af8ea4d860fa3b1ed69587a938afd9fbcf5553c6140f4dee6d96a86da3c"
STAGES = frozenset({
    "Resolving historical identities",
    "Running the installed Agreement scorer",
    "Ranking eligible Established targets",
    "Checking exclusions and the Established comparison",
    "Ranking full human proteome targets",
    "Checking target exclusions and evidence",
})


class PanelError(ValueError):
    """A controlled explanation from the measured-panel eligibility checks."""


def _digest(file):
    with file.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def _index():
    file = HERE / "sources.json"
    if _digest(file) != MANIFEST:
        raise ValueError("Additional targets manifest mismatch.")
    return checked_json(file.read_bytes())


def _check(folder, entries):
    for name, expected in entries.items():
        if _digest(folder / name) != expected:
            raise ValueError("Additional targets source or bank mismatch.")


def configured(config):
    """Return the optional bank bound to the normal private installation."""
    if config is None:
        return None
    path = Path(config).expanduser().absolute()
    data = checked_json(path.read_bytes())
    if "discovery" not in data:
        return None
    if os.name != "nt" or os.getenv("PBS_JOBID") or not __debug__:
        raise ValueError("This history bank requires the checked Windows desktop runtime.")
    names = ("installation", "admission", "runtime")
    supported = ({*names, "discovery"}, {*names, "discovery", "evidence"},
                 {*names, "discovery", "evidence", "deployment"})
    if set(data) not in supported or not all(
        type(v) is str and v for v in data.values()
    ):
        raise ValueError("Use the full desktop descriptor with a history bank.")
    files = tuple((path.parent / data[k]).resolve(strict=True) for k in names)
    home = files[0].parent
    if files != tuple(home / k for k in ("both.json", "specialist.json", "runtime.json")):
        raise ValueError("The history engine needs the matching desktop model bundle.")
    root = (path.parent / data["discovery"]).resolve(strict=True)
    evidence = (path.parent / data["evidence"]) if "evidence" in data else root / "evidence"
    if not (evidence / "receipt.json").is_file():
        raise ValueError("The Additional targets task requires the matching 1.2.1 evidence supplement. Check the operator file.")
    deployment = (path.parent / data["deployment"]).resolve(strict=True) if "deployment" in data else None
    if deployment is None:
        raise ValueError("Additional targets requires the v1.3.0 deployment supplement. Update the operator file.")
    bank = Bank(root, home, evidence.resolve(strict=True), deployment)
    bank.check()
    return bank


def _result(folder, request, limit):
    """Accept only the sealed, final response associated with this request."""
    hashes = checked_json((folder / "sealed.json").read_bytes())["files"]
    result = folder / "result.json"
    if result.stat().st_size > limit:
        raise ValueError("Additional targets response exceeds the workspace limit.")
    raw = result.read_bytes()
    if (hashes["request.json"] != hashlib.sha256(request).hexdigest()
            or hashes["result.json"] != hashlib.sha256(raw).hexdigest()):
        raise ValueError("Unverified additional targets response.")
    return raw


@dataclass(frozen=True)
class Bank:
    root: Path
    home: Path
    evidence: Path
    deployment: Path | None = None

    def check(self):
        pins = _index()
        _check(ENGINE, pins["engine"])
        _check(self.root, pins["bank"])
        _check(self.evidence, pins["evidence"])
        if self.deployment is not None:
            folder = self.deployment.resolve(strict=True)
            if not all((folder / name).resolve(strict=True).is_relative_to(folder)
                       for name in pins["deployment"]):
                raise ValueError("Additional targets deployment files must remain inside the selected folder.")
            _check(folder, pins["deployment"])

    def predict(self, installation, payload, progress, limit):
        self.check()
        request = json.dumps(validate(payload), allow_nan=False).encode("utf8")
        with tempfile.TemporaryDirectory(prefix="aigis-history-") as scratch:
            folder = Path(scratch).resolve()
            (folder / "request.json").write_bytes(request)
            env = installation.worker_env(folder)
            env.update(AIGIS_DISCOVERY_DATA=str(self.root),
                       AIGIS_DISCOVERY_INSTALLATION=str(self.home),
                       AIGIS_DISCOVERY_EVIDENCE=str(self.evidence),
                       AIGIS_DISCOVERY_JOB=str(folder),
                       PYTHONPATH=str(ENGINE) + os.pathsep + env["PYTHONPATH"])
            # Deployment-only identities are never selected from inherited variables or a client request.
            env.pop("AIGIS_DISCOVERY_DEPLOYMENT", None)
            if self.deployment is not None:
                env.update(AIGIS_DISCOVERY_DEPLOYMENT=str(self.deployment),
                           AIGIS_DISCOVERY_EVIDENCE=str(self.deployment / "ranges"))
            cmd = [sys.executable, "-B", "-P", "-u", str(ENGINE / "worker.py")]
            # Each native stage has its own timeout. Keep input, intermediate
            # scores and diagnostics out of HTTP responses and server logs.
            with subprocess.Popen(cmd, cwd=folder, env=env, stdin=subprocess.DEVNULL,
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                  encoding="utf8", errors="replace") as worker:
                issue = None
                for line in worker.stdout:
                    message = line.strip()
                    if message in STAGES:
                        progress(message)
                    elif message.startswith(("Panel check failed. ", "Use separate requests for distinct parents")):
                        issue = message
                code = worker.wait()
            if code == 2 and issue:
                raise PanelError(issue)
            if code:
                raise RuntimeError("The history worker could not complete this request.")
            return _result(folder, request, limit)
