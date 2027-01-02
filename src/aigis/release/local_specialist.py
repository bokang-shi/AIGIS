"""Opt-in, local-only E → H specialist for the verified Windows installation.

The model roots and interpreters are set by the operator at server startup.
Requests contain only the ordinary molecular input fields.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

from research.phase20.interface import checked_json, encode, write_new

from .contracts import read_request, deliver, verify
from .installation import check_sources, file_sha, implementation
from .provider import historical_result, method


INVENTORY = "2288513c9b76e816bfb36840cd20667d77165e7c237a86d073947a3a0ef4a3f2"
HISTORY = "8ece33c3e916b17dcbffc28f8af22f2b77bf83f988b28b75d6369531ea86cbfc"
HISTORY_PATH = "WORK/resources/phase15_promotion_2026-12-20/witness/full/history.npz"
SOURCES = {
    "15b8e3219a07a54a": "15b8e3219a07a54a2b0147fe944281d402210b3ea5c87ae80904c54aa4b3ea61",
    "fa772f52e5e8548a": "fa772f52e5e8548ad091d5ea21a5fbc171322a6c88212f1a5c6aa2de26619bfe",
}


class SpecialistProblem(RuntimeError):
    """Only these fixed messages are suitable for the browser."""


def overlap(words, history):
    """Check the receiver's exact Morgan alias rule before reserving GPU time."""
    import numpy as np
    from rdkit import Chem, DataStructs, rdBase
    from rdkit.Chem import rdFingerprintGenerator as fg
    if rdBase.rdkitVersion != "2024.03.4" or file_sha(history) != HISTORY:
        raise ValueError("Unexpected H identity registry or chemistry version.")
    with np.load(history, allow_pickle=False) as data:
        values = data["fp"]
    if values.shape != (21856, 5, 256) or values.dtype != np.uint8:
        raise ValueError("Unknown identity registry.")
    known = values[:, 0].copy().view("V256").ravel()
    make = fg.GetMorganGenerator(radius=2, fpSize=2048)
    packed = [DataStructs.BitVectToBinaryText(make.GetFingerprint(Chem.MolFromSmiles(w)))
              for w in words]
    return (np.flatnonzero(np.isin(np.asarray(packed, dtype="V256"), known)) + 1).tolist()


def stamp(path):
    st = path.stat()
    return [st.st_size, st.st_mtime_ns, st.st_ino]


def inventory(home, root):
    """Collect trusted digests for the actual inference subset, plus Windows kernels."""
    original = home / "inventory.json"
    if file_sha(original) != INVENTORY:
        raise ValueError("Unknown private specialist inventory.")
    roles = {"h_prior", "h_prepare", "h_supply", "h_finish", "helpers", "worker", "driver"}
    original_files = checked_json(original.read_bytes())["files"]
    expected = {k: v["sha256"] for k, v in original_files.items()
                if roles.intersection(v["roles"]) or
                (k.startswith("XXII/releases/a7712c17ad80d8a1/engineering/operator26b/")
                 and k.endswith(".py"))}
    expected["BIO/inputs/biology.npz"] = "5bad6af12d4965073929c858e9571dfa5f0401496032dd3c948118ae2d5524cf"
    # Relative paths are part of the original portable Phase XVII manifests.
    for key, entry in original_files.items():
        if ("h_prepare" in entry["roles"]
                and key.startswith(("WORK/phase17/input/", "WORK/phase17/output/pilot/views/",
                                    "WORK/phase17/molecular/full/"))):
            expected["phase17-cx3-20261221/" + key[5:]] = entry["sha256"]
    panel = "LAST/checkpoint/fold0/panels.json"
    if file_sha(root / panel) != expected[panel]:
        raise ValueError("Unrecognized historical panel index.")
    for item in checked_json((root / panel).read_bytes())["files"].values():
        target = ((root / panel).parent / item["file"]).resolve()
        key = target.relative_to(root).as_posix()
        if key.startswith("overnight-20261221/models/"):
            expected[key] = item["sha256"]
        elif expected.get(key) != item["sha256"]:
            raise ValueError("Unknown private panel reference.")
    supplement = checked_json((home / "supplement.json").read_bytes())
    for k, item in supplement.items():
        if k.startswith(("ORDER/", "WORK/native/")):
            expected[k] = item["sha256"]
    for name in ("scan", "contrast", "rapid", "policy_eval", "series", "moments", "dose", "bits", "counts"):
        if "WORK/native/" + name + ".dll" not in expected:
            raise ValueError("Missing Windows kernel.")
    tree = "XVIII/releases/d288c614fc213c51/"
    pack = root / tree / "SHA256SUMS"
    if file_sha(pack) != expected[tree + "SHA256SUMS"]:
        raise ValueError("Unknown Phase XVIII module inventory.")
    for line in pack.read_text(encoding="utf8").splitlines():
        digest, name = line.split("  ", 1)
        expected[tree + name] = digest
    for tag, pin in SOURCES.items():
        prefix = "XXII/releases/" + tag + "/"
        path = root / prefix / "SHA256SUMS"
        if file_sha(path) != pin:
            raise ValueError("Unrecognized specialist program.")
        expected[prefix + "SHA256SUMS"] = pin
        for line in path.read_text(encoding="utf8").splitlines():
            h, rel = line.split("  ", 1)
            if rel.startswith(("engineering/fresh92/", "engineering/rival112/")) and rel.endswith(".py"):
                expected[prefix + rel] = h
    return expected


def seal_installation(config, outfile):
    """Initial full verification, for an operator-owned installation, outside HTTP."""
    home = config.resolve().parent
    root = Path(checked_json(config.read_bytes())["assets"]).resolve(strict=True)
    record = {}
    verified = {}
    for key, digest in inventory(home, root).items():
        path = root / key
        if path.is_symlink() or not path.resolve(strict=True).is_relative_to(root):
            raise ValueError("Invalid specialist path.")
        state = stamp(path)
        inode = tuple(state)
        if inode not in verified:
            verified[inode] = file_sha(path)
        if verified[inode] != digest or stamp(path) != state:
            raise ValueError("Incorrect specialist file " + key)
        record[key] = dict(sha256=digest, stat=state)
    write_new(outfile, encode(dict(schema=1, files=record)))
    return dict(files=len(record), bytes=sum(row["stat"][0] for row in record.values()),
                sha256=file_sha(outfile))


def _env(threads):
    env = os.environ.copy()
    for key in ("AIGIS_STAGING_TOKEN", "PYTHONHOME", "PYTHONOPTIMIZE", "PYTHONSTARTUP",
                "PBS_JOBID", "PYTHONINSPECT"):
        env.pop(key, None)
    paths = [str(Path(__file__).resolve().parents[2]), str(implementation())]
    env.update(PYTHONPATH=os.pathsep.join(dict.fromkeys(paths)), PYTHONNOUSERSITE="1",
               PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1",
               THREADS=str(threads), OMP_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS=str(threads), NUMEXPR_NUM_THREADS=str(threads),
               CUBLAS_WORKSPACE_CONFIG=":4096:8", HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1")
    return env


def _progress(line, count):
    m = re.match(r"ENCODE [0-9.]+ (proposed|ranked) ([0-9]+)\b", line)
    if m and 1 <= int(m[2]) <= count:
        what = "Selecting candidates" if m[1] == "proposed" else "Scoring candidates"
        return f"{what} · {m[2]} of {count}"
    labels = {"scanned": "Generating molecular candidates",
              "historical bank validated": "Reading reference molecules",
              "on-demand memory maps enabled": "Searching molecular neighbours",
              "Validated frozen molecular bridge": "Opening reference data",
              "Native stack": "Loading molecular evidence",
              "Historical transfer": "Loading protein relationships",
              "Second stack": "Loading the second candidate model",
              "Candidate and graph model": "Preparing reference comparisons",
              "Opened historical ranking models": "Ranking targets with Learned admission",
              "Scored molecular candidates": "Combining specialist scores",
              "signed historical donors": "Comparing related targets"}
    for pattern, status in labels.items():
        if pattern in line:
            return status
    return None


class DesktopSpecialist:
    routes = ("historical",)
    local = True

    def __init__(self, config):
        self.path = Path(config).resolve(strict=True)
        self.options = checked_json(self.path.read_bytes())
        self.config_hash = file_sha(self.path)
        self.root = Path(self.options["assets"]).resolve(strict=True)
        self.gpu = Path(self.options["torch_python"])
        self.chemistry = Path(self.options["chemistry_python"])
        self.threads = self.options.get("threads", 4)
        if (os.name != "nt" or os.getenv("PBS_JOBID") or not __debug__
                or not self.gpu.is_absolute() or not self.gpu.is_file()
                or not self.chemistry.samefile(sys.executable)
                or not 1 <= self.threads <= 12 or not shutil.which("g++")
                or not shutil.which("sha256sum")):
            raise ValueError("The local Learned admission runtime requires its installed Windows interpreters, compiler and sha256sum.")
        check_sources()
        sealed = self.path.parent / "verified.json"
        if file_sha(sealed) != self.options["verified_sha256"]:
            raise ValueError("The local specialist file manifest has changed.")
        self.files = checked_json(sealed.read_bytes())["files"]
        if {k: v["sha256"] for k, v in self.files.items()} != inventory(self.path.parent, self.root):
            raise ValueError("Incomplete verified specialist inventory.")
        self.check()

    def check(self):
        if file_sha(self.path) != self.config_hash:
            raise ValueError("The local specialist configuration changed.")
        for key, item in self.files.items():
            path = self.root / key
            if path.is_symlink() or stamp(path) != item["stat"]:
                raise ValueError("Specialist assets changed. Run the local installation check.")

    def accepts(self, request):
        if method(request) == "reviewed":
            raise ValueError("Learned admission requires Established coverage.")

    def _call(self, command, folder, stage, count, notify, env):
        # Only routine progress is exposed to the web app. Diagnostics are local
        # and ephemeral. Never persist the raw worker stream or the query.
        began = time.monotonic()
        last = ""
        code = None
        problem = None
        with subprocess.Popen(command, cwd=folder, env=env, stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf8", errors="replace") as child:
            try:
                for line in child.stdout:
                    message = _progress(line, count)
                    if message and message != last:
                        notify(message)
                        last = message
                    if any(text in line for text in ("Insufficient RAM", "Headroom before", "Insufficient free RAM",
                                                    "Insufficient memory before CUDA",
                                                    "MemoryError", "WinError 1455", "not enough memory")):
                        problem = "Free some memory, then restart the workspace."
                    if "atom22 needs" in line or "Insufficient chemical owners" in line:
                        problem = "This library has too few distinct eligible structures for the selected Joint rule."
                    if "requires CUDA" in line or "Insufficient graph memory" in line:
                        problem = "Learned admission needs the local NVIDIA GPU. Close other GPU workloads and retry."
                code = child.wait()
            finally:
                if child.poll() is None:
                    child.terminate()
        print(f"Learned admission · {stage} · exit {code} · {time.monotonic() - began:.1f} s",
              file=sys.stderr, flush=True)
        if code:
            raise SpecialistProblem(problem or ("Learned admission stopped during " + stage +
                                                ". No alternate model was used."))

    def predict(self, source, output, *, notify=lambda message: None):
        """Replay the standalone 1.0 order for archived compatibility checks only."""
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        payload, req = read_request(source)
        result = self.propose(payload, req, notify=notify)
        deliver(result, req, output)
        return verify(output, req)

    def propose(self, payload, req, *, notify=lambda message: None, allow_overlap=False):
        """Generate a verified proposal in memory. No standalone result is published."""
        self.accepts(req)
        self.check()
        if hashlib.sha256(encode(payload)).hexdigest() != req.raw_sha256:
            raise ValueError("The encoded admission request changed.")
        notify("Checking historical identities")
        hits = overlap(req.smiles, self.root / HISTORY_PATH)
        if hits and allow_overlap:
            # Overlap is a refusal to contribute an order, never a model bypass.
            return None
        if hits:
            examples = ", ".join(map(str, hits[:6])) + ("…" if len(hits) > 6 else "")
            raise SpecialistProblem("Historical reference overlap at input " + examples +
                                    ". Remove the overlapping rows or check the reference overlap.")
        return self._compute(payload, req, notify,
                             integrated=allow_overlap and req.mode == "Joint Prediction")

    def _compute(self, payload, req, notify, *, integrated=False):
        env = _env(self.threads)
        with tempfile.TemporaryDirectory(prefix="aigis-h-") as temp:
            folder = Path(temp)
            # Every file derived from the current request is confined to this directory.
            source = folder / "request.json"
            write_new(source, encode(payload))
            mol = folder / "molecular.json"
            work = self.root / "WORK"
            cfg = dict(mode="frozen", fold=None, verification="full", device="cuda:0",
                       assets=str(work / "resources"), native=str(work / "native"),
                       graph_cache=str(work / "phase17/input/graph_cache"),
                       nomination_python=str(self.chemistry),
                       python_extra=[str(self.chemistry.parents[1] / "Lib/site-packages")])
            write_new(mol, encode(cfg))
            notify("Loading the molecular encoder on the GPU")
            self._call([sys.executable, "-B", "-P", "-m", "aigis.release.historical", "encode",
                        str(source), str(folder / "prefix"), "--torch-python", str(self.gpu),
                        "--molecular-config", str(mol), "--threads", str(self.threads)],
                       folder, "molecular encoding", req.size, notify, env)
            seal = file_sha(folder / "prefix/receipt.json")
            # Legacy CPU nomination spawns a second NumPy 1.26 interpreter.
            # Like the molecular launcher, give it an isolated src/ import path.
            local_source = folder / "src"
            shutil.copytree(Path(__file__).resolve().parents[1], local_source / "aigis",
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"))
            env["PYTHONPATH"] = str(local_source) + os.pathsep + env["PYTHONPATH"]
            commands = [("prepare", "molecular ranking")]
            if method(req) != "independent":
                commands.append(("joint", "Joint Prediction"))
            commands.append(("admit" if integrated else "finish", "accession ordering"))
            entry = ("import sys;sys.path.append(sys.argv.pop(1));"
                     "from aigis.release._specialist_cpu import _run;_run()")
            for action, stage in commands:
                notify("Running " + stage)
                self._call([str(self.gpu), "-B", "-P", "-c", entry, cfg["python_extra"][0],
                            action, str(self.path), str(folder), seal, str(self.threads)],
                           folder, stage, req.size, notify, env)
            return self._reply(folder, req, seal, integrated=integrated)

    @staticmethod
    def _reply(folder, req, seal, *, integrated=False):
        reply = checked_json((folder / "reply.json").read_bytes())
        proof = folder / "proof.json"
        if file_sha(proof) != reply["proof_sha256"]:
            raise ValueError("Specialist proof mismatch.")
        record = checked_json(proof.read_bytes())
        if (record["input"] != req.raw_sha256 or record["bridge"] != seal
                or record["labels"] != 0 or record["role"] != "fresh"
                or record["parent_and_order_sha256"] != hashlib.sha256(
                    json.dumps(reply["results"], sort_keys=True).encode()).hexdigest()):
            raise ValueError("Mismatched specialist ranking.")
        if ("approved_voters" in record) != integrated or record.get("method") != reply["method"]:
            raise ValueError("Unexpected specialist policy receipt.")
        result = historical_result(req, reply, voters=record.get("approved_voters"))
        result.update(response=False, submitted=req.size)
        return result
