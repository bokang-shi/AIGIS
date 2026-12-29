"""Run a sequence of reviewed-human requests with a single CPU model load.

Use the normal installation configuration and a private scheduled Linux worker.
Use --accelerated to select the checked Linux AVX2 implementation.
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
ACCELERATED = WORKER.with_name("_reviewed_acceleration.py")
KERNEL = WORKER.with_name("_reviewed_acceleration.cpp")
ACCELERATED_SHA = "37b18e7ff37014796fa7a0fd9fbf46c62d02175feb12c9b97f424d296a9d5bdd"
KERNEL_SHA = "01c5280c1e718b7dc940bf03cea6abbdbb86e1f13895ccac7e92596faa2c1b66"
FAST_BACKEND = "shared-cpu-avx2-v1"


def entrypoint(accelerated):
    if script_sha(WORKER) != WORKER_SHA:
        raise ValueError("Unexpected reviewed worker. Restore the scripts from the same revision.")
    if not accelerated:
        return WORKER
    if script_sha(ACCELERATED) != ACCELERATED_SHA or script_sha(KERNEL) != KERNEL_SHA:
        raise ValueError("Unexpected reviewed acceleration source.")
    return ACCELERATED


def backend(record):
    """Accept earlier CPU receipts. Check the optional worker and its numerical checks separately."""
    if record["backend"] == "shared-cpu" and "acceleration" not in record:
        return
    info = record.get("acceleration")
    if (record["backend"] != FAST_BACKEND or not isinstance(info, dict)
            or info.get("script_sha256") != ACCELERATED_SHA or info.get("kernel_sha256") != KERNEL_SHA
            or not isinstance(info.get("checked"), dict) or not isinstance(info.get("calls"), dict)
            or not info["calls"] or set(info["calls"]) != set(info["checked"])
            or not {"field", "evidence_index", "evidence_focus", "evidence_sim"} <= set(info["calls"])
            or not all(type(v) is int and v > 0 for v in info["calls"].values())
            or not all(type(v) is int and v > 0 for v in info["checked"].values())):
        raise ValueError("Missing or inconsistent reviewed acceleration receipt.")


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
            or batch["worker_sha256"] != WORKER_SHA
            or not isinstance(batch["requests"], list) or len(batch["requests"]) != len(paths)):
        raise ValueError("Wrong batch or reviewed implementation.")
    backend(batch)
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
def process(config, scratch, accelerated=False):
    """Use one private control pipe. Logs on stderr are separate from completion bytes."""
    program = entrypoint(accelerated)
    env = environment(config, scratch)
    command = [config.auxiliary_python, "-B", "-P", str(program)]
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


def execute(paths, output, settings, *, accelerated=False):
    config = Installation.read(settings)
    if not os.environ.get("TMPDIR") or not os.environ.get("PBS_JOBID"):
        raise RuntimeError("Use the scheduled worker, or --verify for a completed run.")
    if output.is_symlink() or output.exists():
        raise FileExistsError("Choose a new output folder.")
    cases = list(load_cases(paths, config))
    if accelerated and any(request.size > 39 for _, request in cases):
        raise ValueError("Use the default backend above 39 rows per request.")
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
        with process(config, scratch, accelerated=accelerated) as proc:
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
        if accelerated:
            info = checked_json((scratch / "acceleration.json").read_bytes())
            batch.update(backend=FAST_BACKEND, acceleration=dict(info, script_sha256=ACCELERATED_SHA))
        backend(batch)
        write_new(output / "batch.json", encode(batch))
    return inspection(paths, output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--installation", type=Path, help="Operator-owned reviewed installation")
    choice.add_argument("--verify", action="store_true", help="Verify a completed batch without inference")
    parser.add_argument("--accelerated", action="store_true",
                        help="Use the checked Linux CPU kernels with a provisioned installation")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("requests", type=Path, nargs="+", help="Separate JSON request files, in order")
    args = parser.parse_args(argv)
    if args.verify and args.accelerated:
        parser.error("--verify detects the backend from the receipt. Omit --accelerated.")
    if args.verify:
        result = inspection(args.requests, args.output)
    else:
        result = execute(args.requests, args.output, args.installation, accelerated=args.accelerated)
    print(encode(result).decode("utf8").rstrip())


if __name__ == "__main__":
    main()
