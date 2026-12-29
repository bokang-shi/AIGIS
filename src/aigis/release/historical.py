"""Optional historical acquisition H. Offline reconstruction only, never a web route."""
from __future__ import annotations

import argparse
import json
import shutil
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from research.phase20.interface import (
    INDEPENDENT, JOINT, Request, checked_json, digest, download, encode, write_new,
)
from research.phase20.runtime import RESIDENT, RESIDENT_MANIFEST, acquisition, installation

from .contracts import read_request
from .installation import SHA, check_sources, file_sha, implementation, index

CATALOG = "7b2a6d1543e1032cbc37dc4b96be4ab9be6216922833f1c4598c998f3adc062a"
PRIOR = "inputs/native/acquireA"
REFERENCE = "results/native/nAcquireGP/66d65f2e7fa53b25/344084.pbs-8"
NOTICE = ("Historical acquisition H, frozen fresh-input path. Includes development-selected "
          "calibration. Separate from the recommended guarded predictor and from held-role F.")


RUNTIME = "historical-runtime.json"
PORTABILITY = ("CUDA device changes can alter the historical candidate lists and ranking. "
               "Retain the original E prefix for repeat comparisons.")


def _versions(data, names):
    if (not isinstance(data, dict) or set(data) != set(names)
            or any(not isinstance(v, str) or not 1 <= len(v) <= 120 or not v.isprintable()
                   for v in data.values())):
        raise ValueError("Incomplete historical runtime identity.")
    return data


def _encoding(book):
    versions = _versions(book["versions"], ("device", "cuda", "numpy", "torch"))
    return dict(versions, rdkit=book["key"]["resources"]["rdkit"])


def _backend(args, env, temporary):
    # Collect only software and platform names from the exact ranking interpreter.
    # Exclude host identifiers, file paths, scheduler details and user inputs.
    code = (
        "import json, platform, numpy, torch\n"
        "print(json.dumps(dict(system=platform.system(), machine=platform.machine(), "
        "python=platform.python_version(), numpy=numpy.__version__, torch=str(torch.__version__))))"
    )
    raw = subprocess.check_output(
        [str(args.torch_python), "-B", "-c", code], cwd=temporary,
        env=env, stdin=subprocess.DEVNULL, timeout=120,
    )
    versions = _versions(checked_json(raw), ("system", "machine", "python", "numpy", "torch"))
    return dict(versions, threads=args.threads)


def _runtime(folder, result, encoder, receiver):
    return {
        "schema": "aigis.historical.runtime.v1",
        "mode": result["mode"],
        "request_sha256": result["request_sha256"],
        "predictions_sha256": file_sha(folder / "predictions.json"),
        "complete_sha256": file_sha(folder / "complete.json"),
        "receipt_sha256": result["provenance"]["packet"],
        "resident_sha256": RESIDENT_MANIFEST,
        "encoding": encoder, "ranking": receiver, "portability": PORTABILITY,
    }


def _read_runtime(folder, result, pin=None):
    path = folder / RUNTIME
    if pin is None and not path.exists():
        return {}  # Earlier packages wrote the Phase XX result contract alone.
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 8192:
        raise ValueError("Missing or invalid historical runtime receipt.")
    raw = path.read_bytes()
    if pin is not None and (not SHA.fullmatch(pin) or digest(raw) != pin):
        raise ValueError("The historical runtime digest does not match.")
    item = checked_json(raw)
    encoder = _versions(item["encoding"], ("device", "cuda", "numpy", "torch", "rdkit"))
    receiver = dict(item["ranking"])
    threads = receiver.pop("threads")
    _versions(receiver, ("system", "machine", "python", "numpy", "torch"))
    if (type(threads) is not int or not 1 <= threads <= 24
            or item != _runtime(folder, result, encoder, item["ranking"])):
        raise ValueError("Historical runtime receipt belongs to a different output.")
    return dict(runtime_sha256=digest(raw), encoding=encoder, ranking=item["ranking"],
                portability=PORTABILITY)


def _request(path):
    data, parsed = read_request(path)
    if (parsed.coverage != "established" or parsed.objective != "balanced" or parsed.response
            or parsed.mode not in (INDEPENDENT, JOINT)):
        raise ValueError("H accepts established Balanced requests with response false.")
    # The historical encoder has its own narrower input bound.
    return data, Request.parse(data)


def _environment(threads):
    env = os.environ.copy()
    for key in ("PYTHONOPTIMIZE", "PYTHONHOME", "PYTHONSAFEPATH", "AIGIS_STAGING_TOKEN"):
        env.pop(key, None)
    roots = dict.fromkeys([str(Path(__file__).resolve().parents[2]), str(implementation())])
    env.update(PYTHONPATH=os.pathsep.join(roots), PYTHONNOUSERSITE="1",
               PYTHONDONTWRITEBYTECODE="1", CUBLAS_WORKSPACE_CONFIG=":4096:8",
               OPENBLAS_NUM_THREADS="1")
    for key in ("THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = str(threads)
    return env


def _run(python, operation, request, out, temporary, env, *extra):
    cmd = [str(python), "-B", "-m", "research.phase20", operation, str(request), str(out),
           "--chemistry-python", sys.executable, "--molecular-engine", RESIDENT, *extra]
    subprocess.run(cmd, check=True, cwd=temporary, env=env, stdin=subprocess.DEVNULL,
                   stdout=sys.stderr)


def _check_receipt(req, folder, pin):
    raw = (folder / "receipt.json").read_bytes()
    if not SHA.fullmatch(pin) or digest(raw) != pin:
        raise ValueError("The supplied historical E receipt digest does not match.")
    book = checked_json(raw)
    if (book["labels"] != 0 or book["molecules"] != req.size
            or book["key"]["source"] != digest(req.molecules())
            or book["key"]["held_role"] is not None or book["key"]["paired"] is not False
            or set(book["roles"]) != {"frozen"}):
        raise ValueError("Expected a fresh frozen E prefix for these exact molecules.")
    return book


def _encode(args, req, source, tmp, output, env):
    if not args.molecular_config:
        raise ValueError("Provide the operator-owned E molecular config.")
    options = checked_json(args.molecular_config.read_bytes())
    if options.get("mode", "frozen") != "frozen" or options.get("fold") is not None:
        raise ValueError("This launcher only uses the frozen fresh-input configuration.")
    # Use the exact installed code. The resource stamp (if specified) binds each
    # legacy file. The Linux full-check configuration hashes its entire asset list.
    # Legacy nomination deliberately strips PYTHONPATH unless the installed
    # source directory is named 'src'. Re-create that layout from the wheel's
    # exact small public source files. No private asset or venv is copied.
    local_source = tmp / "src"
    shutil.copytree(Path(__file__).resolve().parents[1], local_source / "aigis",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"))
    options["source"] = str(local_source)
    options["threads"] = args.threads
    config = tmp / "molecular.json"
    write_new(config, encode(options))
    _run(args.torch_python, "encode", source, output, tmp, env, "--molecular-config", str(config))
    pin = file_sha(output / "receipt.json")
    _check_receipt(req, output, pin)
    return pin


def _finish(args, req, source, tmp, bridge, pin, env):
    if not os.environ.get("PBS_JOBID"):
        raise RuntimeError("Historical H requires the provisioned PBS CPU environment.")
    for key in ("WORK", "XIX", "XX", "LAST", "REL", "TMPDIR"):
        if not os.environ.get(key):
            raise RuntimeError(f"The PBS driver must supply {key}.")
    encoder = _encoding(_check_receipt(req, bridge, pin))
    home = Path(env["XX"])
    env.update(CUDA_VISIBLE_DEVICES="-1",
               AIGIS_NATIVE_PRIOR=str(home / PRIOR), AIGIS_NATIVE_REFERENCE=str(home / REFERENCE))
    receiver = _backend(args, env, tmp)
    _run(args.torch_python, "predict", source, args.output.absolute(), tmp, env,
         "--threads", str(args.threads), "--bridge", str(bridge), "--receipt-sha256", pin)
    result = verify(args.output, req)
    if result["provenance"]["packet"] != pin:
        raise ValueError("The ranking worker did not attest the supplied prefix.")
    runtime = encode(_runtime(args.output, result, encoder, receiver))
    write_new(args.output / RUNTIME, runtime)
    return {**_read_runtime(args.output, result, digest(runtime)),
            "notice": NOTICE, "input_sha256": req.raw_sha256, "receipt_sha256": pin,
            "ranked": len(result["results"]), "resident_sha256": RESIDENT_MANIFEST,
            "predictions_sha256": file_sha(args.output / "predictions.json")}


def verify(folder, req):
    """Revalidate the distinct Phase XX result contract, never an RC score export."""
    names = ("targets.tsv", "predictions.json")
    receipt = checked_json((folder / "complete.json").read_bytes())
    data = {name: (folder / name).read_bytes() for name in names}
    if (receipt["request_sha256"] != req.raw_sha256 or
            receipt["files"] != {k: digest(v) for k, v in data.items()}):
        raise ValueError("The historical result does not match its recorded inputs.")
    result = checked_json(data["predictions.json"])
    stamp = result["provenance"]
    if (result["request_sha256"] != req.raw_sha256 or result["canonical_input_sha256"] != digest(req.tsv())
            or result["mode"] != req.mode or result["coverage"] != "established"
            or result["objective"] != "balanced" or result["response_model"] is not None
            or result["catalogue"] != 2117 or result["architecture"] != "1.0"
            or stamp["resident"] != RESIDENT_MANIFEST or stamp["cpu_method"] != "acquisition-resident-donors"
            or stamp["population"] != "expert448" or download(result) != data["targets.tsv"]):
        raise ValueError("The result is not the frozen historical H output for this request.")
    for name, row in zip(req.ids, result["results"], strict=True):
        values = row["targets"]
        policy = "previous_prefix" if req.mode == JOINT else "registered_dominance_admitted"
        if (row["query_id"] != name or row["applied"] != policy
                or [t["rank"] for t in values] != list(range(1, 11))
                or len(set(t["accession"] for t in values)) != 10):
            raise ValueError("Invalid historical order, policy or query association.")
    return result


def execute(args):
    sources = check_sources()
    index("historical_assets.json", CATALOG)
    with installation(RESIDENT):
        acquisition(RESIDENT)
    if args.operation == "check":
        return dict(sources, resident_sha256=RESIDENT_MANIFEST, notice=NOTICE)
    data, req = _request(args.request)
    if args.operation == "verify":
        result = verify(args.output, req)
        return dict(rows=len(result["results"]), notice=NOTICE,
                    **_read_runtime(args.output, result, args.runtime_sha256))
    if args.output.is_symlink() or args.output.exists():
        raise FileExistsError("Use a new directory.")
    if not args.torch_python.is_absolute() or not args.torch_python.is_file():
        raise ValueError("Provide the absolute path of the Torch interpreter.")
    if not 1 <= args.threads <= min(24, int(os.environ.get("THREADS", "24"))):
        raise ValueError("Use 1 to 24 threads within the allocation.")
    if args.operation in ("finish", "predict") and not os.environ.get("PBS_JOBID"):
        raise RuntimeError("Historical H requires the provisioned PBS environment.")
    env = _environment(args.threads)
    with tempfile.TemporaryDirectory(prefix="historical-h-") as name:
        tmp = Path(name).resolve()
        source = tmp / "request.json"
        write_new(source, encode(data))
        if args.operation == "encode":
            pin = _encode(args, req, source, tmp, args.output.absolute(), env)
            book = _check_receipt(req, args.output, pin)
            return dict(notice=NOTICE, receipt_sha256=pin, molecules=req.size,
                        encoding=_encoding(book), threads=args.threads, portability=PORTABILITY)
        if args.operation == "predict":
            bridge = tmp / "bridge"
            pin = _encode(args, req, source, tmp, bridge, env)
        else:
            bridge, pin = args.bridge.resolve(strict=True), args.receipt_sha256
        return _finish(args, req, source, tmp, bridge, pin, env)


def main(argv=None):
    cmd = argparse.ArgumentParser(prog="aigis-historical", description=__doc__)
    sub = cmd.add_subparsers(dest="operation", required=True)
    sub.add_parser("check", help="verify and reconstruct engine source files only")
    for name, note in (("encode", "run the CUDA molecular prefix"),
                       ("finish", "complete historical H on a scheduled CPU worker"),
                       ("predict", "run both stages in a scheduled GPU allocation"),
                       ("verify", "verify a completed historical result")):
        unit = sub.add_parser(name, help=note)
        unit.add_argument("request", type=Path)
        unit.add_argument("output", type=Path)
        if name != "verify":
            unit.add_argument("--torch-python", type=Path, required=True)
            unit.add_argument("--threads", type=int, default=3)
        if name in ("encode", "predict"):
            unit.add_argument("--molecular-config", type=Path, required=True)
        if name == "finish":
            unit.add_argument("--bridge", type=Path, required=True)
            unit.add_argument("--receipt-sha256", required=True)
        if name == "verify":
            unit.add_argument("--runtime-sha256", help="require the supplied historical runtime digest")
    args = cmd.parse_args(argv)
    try:
        print(json.dumps(execute(args), sort_keys=True))
    except (ValueError, OSError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"aigis-historical: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
