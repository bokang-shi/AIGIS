"""Run a sequence of reviewed-human requests with a single CPU model load.

Use the normal installation configuration and a private scheduled Linux worker.
Use --verify to check the requests and their completed exports offline.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

from aigis.release import __version__
from aigis.release.contracts import deliver, read_request, verify
from aigis.release.installation import Installation, check_sources, file_sha, implementation
from research.phase20 import reviewed
from research.phase20.interface import JOINT, checked_json, digest, encode, write_new

SCHEMA = "aigis-reviewed-batch-v1"
WORKER = Path(__file__).resolve().with_name("_reviewed_worker.py")
WORKER_SHA = "be494b244167c6f78b6e13968de3930d91c8c76409575d80221196c07bd9d423"


def script_sha(path: Path) -> str:
    return digest(path.read_bytes().replace(b"\r\n", b"\n"))


def load_cases(paths, installation=None):
    """Keep the graph of each library separate, validating every input before setup."""
    if not 1 <= len(paths) <= 512:
        raise ValueError("Supply 1 to 512 requests.")
    for path in paths:
        payload, req = read_request(path)
        if req.coverage != "reviewed":
            raise ValueError("This worker accepts reviewed-human requests only.")
        if installation is not None:
            installation.accepts(req)
        yield payload, req


def describe(req, folder):
    receipt = verify(folder, req)
    if receipt["kind"] != "predictions" or receipt["coverage"] != "reviewed":
        raise ValueError("Expected the completed reviewed predictions.")
    return dict(folder=folder.name, submitted=req.size, mode=req.mode, objective=req.objective,
                response=req.response, request_sha256=req.raw_sha256,
                receipt_sha256=file_sha(folder / "complete.json"))


def inspection(paths, output):
    """Read the whole batch manifest, then verify every request and its four files."""
    record = output / "batch.json"
    if record.is_symlink() or not record.is_file():
        raise ValueError("Missing or indirect batch receipt.")
    batch = checked_json(record.read_bytes())
    if (batch["schema"] != SCHEMA or batch["release"] != __version__
            or batch["program_sha256"] != reviewed.PROGRAM or batch["engine_sha256"] != reviewed.CHECKS
            or batch["worker_sha256"] != WORKER_SHA or batch["backend"] != "shared-cpu"
            or not isinstance(batch["requests"], list) or len(batch["requests"]) != len(paths)):
        raise ValueError("Wrong batch or reviewed implementation.")
    records = batch["requests"]
    for i, (_, req) in enumerate(load_cases(paths), 1):
        folder = output / f"{i:04d}"
        if folder.is_symlink() or not folder.is_dir():
            raise ValueError("Missing or indirect prediction folder.")
        observed = describe(req, folder)
        if any(records[i - 1][k] != v for k, v in observed.items()):
            raise ValueError("A request, result or receipt changed.")
    return dict(requests=len(records), molecules=sum(row["submitted"] for row in records),
                batch_sha256=file_sha(record))


def environment(config, scratch):
    if (sys.platform != "linux" or not __debug__ or not os.environ.get("PBS_JOBID")
            or not os.environ.get("TMPDIR")):
        raise RuntimeError("Use a scheduled Linux worker with private temporary space and checks enabled.")
    if not config.reviewed or not config.auxiliary_python:
        raise ValueError("Configure reviewed support and its auxiliary interpreter.")
    if not os.access(config.auxiliary_python, os.X_OK):
        raise ValueError("The configured auxiliary Python is unavailable.")
    check_sources()
    if script_sha(WORKER) != WORKER_SHA:
        raise ValueError("Unexpected reviewed worker. Restore both scripts from the same revision.")
    root = Path(config.roots["XVIII"]).resolve(strict=True)
    release = root / "releases" / reviewed.RELEASE
    if (file_sha(release / "SHA256SUMS") != reviewed.CHECKS
            or file_sha(release / "community" / "predict18.py") != reviewed.PROGRAM):
        raise RuntimeError("The private reviewed installation does not match the package.")
    subprocess.run(["sha256sum", "--check", "--quiet", "SHA256SUMS"],
                   cwd=release, check=True, stdin=subprocess.DEVNULL)
    env = config.worker_env(scratch)
    # The historical parent must be the first user of the original "aigis" modules.
    paths = (release / "community", release, release / "engine", implementation(),
             implementation() / "research" / "phase20")
    env.update(PYTHONPATH=os.pathsep.join(map(str, paths)), AIGIS_X18_SCOPE="publication",
               RUN=str(root), SRC=str(release), REL=reviewed.RELEASE,
               SIGNED_SITE=str(implementation()), FIT_PY=sys.executable)
    return env


@contextmanager
def process(config, scratch):
    """Use one private control pipe. Logs on stderr are separate from completion bytes."""
    env = environment(config, scratch)
    command = [config.auxiliary_python, "-B", "-P", str(WORKER)]
    with subprocess.Popen(command, cwd=scratch, env=env, stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE, start_new_session=True) as proc:
        try:
            yield proc
            if proc.stdout.read(1) or proc.wait():
                raise RuntimeError("Reviewed worker exited abnormally. Check the private log.")
        finally:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()


def execute(paths, output, settings):
    config = Installation.read(settings)
    if not os.environ.get("TMPDIR") or not os.environ.get("PBS_JOBID"):
        raise RuntimeError("Use the scheduled worker, or --verify for a completed run.")
    if output.is_symlink() or output.exists():
        raise FileExistsError("Choose a new output folder.")
    cases = list(load_cases(paths, config))
    if not config.reviewed:
        raise ValueError("The installation does not cover the reviewed catalogue.")
    started = time.monotonic()
    receipts = []
    with tempfile.TemporaryDirectory(prefix="reviewed-", dir=os.environ["TMPDIR"]) as tmp:
        scratch = Path(tmp).resolve()
        for i, (payload, _) in enumerate(cases, 1):
            write_new(scratch / f"input-{i:04d}.json", encode(payload))
        workload = dict(with_joint=any(req.mode == JOINT for _, req in cases),
                        requests=[req.raw_sha256 for _, req in cases],
                        response=config.locations("response") if any(req.response for _, req in cases) else None)
        write_new(scratch / "plan.json", encode(workload))
        output.mkdir(mode=0o700, exist_ok=False)
        with process(config, scratch) as proc:
            for i, (_, req) in enumerate(cases, 1):
                if proc.stdout.read(1) != b"+":
                    raise RuntimeError(f"Reviewed worker failed on request {i}. Check the private log.")
                stamp = checked_json((scratch / f"result-{i:04d}.json").read_bytes())
                packet = (scratch / f"forecast-{i:04d}.json").read_bytes()
                if req.raw_sha256 != stamp["request"] or digest(packet) != stamp["forecast"]:
                    raise ValueError("Worker and prepared request disagree.")
                folder = output / f"{i:04d}"
                deliver(checked_json(packet), req, folder)
                receipt = describe(req, folder)
                receipts.append({**receipt, "worker_seconds": stamp["seconds"],
                                 "raw_sha256": stamp["raw"]})
                print(f"Checked {i}/{len(cases)}, {req.size} molecules.", flush=True)
        setup = checked_json((scratch / "setup.json").read_bytes())
        batch = dict(schema=SCHEMA, release=__version__, worker_sha256=WORKER_SHA,
                     engine_sha256=reviewed.CHECKS, program_sha256=reviewed.PROGRAM,
                     backend="shared-cpu", threads=config.threads, requests=receipts,
                     setup=setup, elapsed_seconds=round(time.monotonic() - started, 3))
        write_new(output / "batch.json", encode(batch))
    return inspection(paths, output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--installation", type=Path, help="Operator-owned reviewed installation")
    choice.add_argument("--verify", action="store_true", help="Verify a completed batch without inference")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("requests", type=Path, nargs="+", help="Separate JSON request files, in order")
    args = parser.parse_args(argv)
    if args.verify:
        result = inspection(args.requests, args.output)
    else:
        result = execute(args.requests, args.output, args.installation)
    print(encode(result).decode("utf8").rstrip())


if __name__ == "__main__":
    main()
