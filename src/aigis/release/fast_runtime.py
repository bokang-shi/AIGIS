"""Local Windows execution plan for the unified six-stage predictor.

The operator binds the fitted installations and machine-specific artifacts at
startup. A private workspace owns every child, one active job and a bounded
admission ledger. No user-supplied path is ever interpreted as a component.
"""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
import ctypes
from importlib.util import find_spec
from dataclasses import dataclass
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
from time import monotonic, perf_counter

from research.phase20.interface import checked_json, encode, write_new
from .admission import Admission, REUSE_SECONDS, model_input
from .contracts import deliver, read_request, verify
from .installation import Installation, file_sha
from .local_specialist import DesktopSpecialist, SpecialistProblem, _env
from .session import _completion, _stop

SCHEMA = "aigis-local-runtime-v1"
MEMBERS = {"encoder": "manifest.json", "receiver": "tables/manifest.json",
           "panel": "manifest.json", "projection": "", "reviewed": "reviewed.json"}
STAGES = {"encoder": "molecular encoding", "receiver": "molecular ranking",
          "order": "learned admission and ordering", "panel": "calibrated scoring"}


def headroom():
    """Available machine RAM and process commit headroom, in GiB."""
    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
            (name, ctypes.c_uint64) for name in ("total", "ram", "page", "commit",
                                                 "virtual", "remaining", "reserved")]
    state = Status()
    state.length = ctypes.sizeof(state)
    if os.name != "nt" or not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)):
        raise OSError("Could not determine Windows memory headroom.")
    return state.ram / 2**30, state.commit / 2**30


def _resolve(parent, value):
    if not isinstance(value, str) or not value:
        raise ValueError("Expected an operator path.")
    return (parent / value).resolve(strict=True)


@dataclass(frozen=True)
class Cache:
    path: Path
    sha256: str
    records: dict

    @classmethod
    def load(cls, path, settings, admission):
        path = Path(path).resolve(strict=True)
        pin = file_sha(path)
        data = checked_json(path.read_bytes())
        if (set(data) != {"schema", "installation_sha256", "admission_sha256", "cache"}
                or data.get("schema") != SCHEMA or set(data["cache"]) not in (set(MEMBERS), set(MEMBERS) - {"reviewed"})
                or data["installation_sha256"] != file_sha(settings)
                or data["admission_sha256"] != file_sha(admission)):
            raise ValueError("Rebuild the private cache for these installed models.")
        bindings = {}
        for name, record in data["cache"].items():
            member = MEMBERS[name]
            keys = {"path", "sha256"}
            if name == "receiver" and record.get("history") is True:
                member = "history/manifest.json"
                keys.add("history")
            if set(record) != keys or not re.fullmatch("[a-f0-9]{64}", record["sha256"]):
                raise ValueError("Invalid private cache binding.")
            loc = _resolve(path.parent, record["path"])
            target = loc / member if member else loc
            if target.is_symlink() or not target.is_file() or file_sha(target) != record["sha256"]:
                raise ValueError("Changed local cache index for " + name + ".")
            bindings[name] = dict(path=str(loc), sha256=record["sha256"], member=member)
        return cls(path, pin, bindings)

    def reviewed_options(self):
        data = self.records.get("reviewed")
        if not data:
            return {"optimized": True}
        return dict(optimized=True, cache=Path(data["path"]), cache_sha256=data["sha256"])

    def check(self):
        if file_sha(self.path) != self.sha256:
            raise ValueError("The private model cache manifest changed. Restart the workspace.")
        for key, meta in self.records.items():
            path = Path(meta["path"])
            if meta["member"]:
                path = path / meta["member"]
            if file_sha(path) != meta["sha256"]:
                raise ValueError("Unexpected change to the private model cache.")


class _Process:
    """Private pipes, no open sockets or per-user daemon. Stop on EOF or error."""
    def __init__(self, owner, kind):
        self.owner = owner
        self.kind = kind
        self.proc = None
        self.work = owner.root_dir / kind

    def start(self):
        if self.proc is not None:
            if self.proc.poll() is None:
                return
            self.close()
        owner, kind, work = self.owner, self.kind, self.work
        began = perf_counter()
        work.mkdir(mode=0o700)
        config = dict(admission=str(owner.path), admission_sha256=owner.config_hash,
                      cache=owner.cache.records, compact=owner.compact)
        write_new(work / "runtime.json", encode(config))
        if kind == "panel":
            env = owner.installation.worker_env(work)
            owner.installation.save(work / "operator.json")
            python = sys.executable
        else:
            env = _env(owner.threads)
            env.update(TEMP=str(work), TMP=str(work), TMPDIR=str(work))
            python = str(owner.gpu)
        # An operator may use an isolated wheel target for LightGBM. Keep
        # the checked sources first and never pass through PYTHONPATH wholesale.
        lightgbm = find_spec("lightgbm")
        if lightgbm is None or lightgbm.origin is None:
            raise ImportError("Install the fitted release's LightGBM dependency.")
        directories = env["PYTHONPATH"].split(os.pathsep)
        directories.append(str(Path(lightgbm.origin).resolve().parents[1]))
        env.update(PYTHONPATH=os.pathsep.join(dict.fromkeys(directories)),
                   PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
        env.pop("AIGIS_STAGING_TOKEN", None)
        command = [python, "-B", "-P"]
        if kind == "panel":
            command += ["-m", "aigis.release.fast_worker", kind]
        else:
            # Torch's NumPy comes first. Bind the chemistry environment only
            # after its site packages and before importing the public package.
            entry = ("import sys;sys.path.append(sys.argv.pop(1));"
                     "from aigis.release.fast_worker import main;main()")
            command += ["-c", entry, str(owner.chemistry.parents[1] / "Lib/site-packages"), kind]
        try:
            self.proc = subprocess.Popen(command,
                                         cwd=work, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=subprocess.DEVNULL if owner.quiet else None)
            self._receive()
            stats = checked_json((work / "ready.json").read_bytes())
            owner.timings["load_" + kind] = dict(wall=perf_counter() - began, **stats)
        except BaseException:
            self.close()
            raise

    def _receive(self):
        if not _completion(self.proc.stdout, self.owner.timeout):
            raise SpecialistProblem("The local worker stopped during " + STAGES[self.kind] +
                                    ". No alternate model was used.")

    def request(self, job, action="run"):
        if job.parent != self.owner.root_dir or not re.fullmatch(r"request-[a-f0-9]{32}", job.name):
            raise ValueError("Invalid private job.")
        self.start()
        start = perf_counter()
        try:
            self.proc.stdin.write(f"{action} {job.name}\n".encode("ascii"))
            self.proc.stdin.flush()
            self._receive()
            if action == "trim":
                self.owner.timings.setdefault("trim", []).append(
                    dict(worker=self.kind, wall=perf_counter() - start))
                return
            result = checked_json((job / f"{self.kind}-{action}.json").read_bytes())
            self.owner.timings[self.kind if action == "run" else action] = dict(
                wall=perf_counter() - start, stages=result.get("stages", {}))
            return result
        except BaseException:
            self.close()
            raise

    def close(self):
        p, self.proc = self.proc, None
        try:
            if p is not None:
                with suppress(OSError):
                    p.stdin.close()
                try:
                    p.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    _stop(p)
                finally:
                    p.stdout.close()
        finally:
            if self.work.is_dir():
                shutil.rmtree(self.work)


class _Recent(Admission):
    """Bounded, in-memory ledger for an operator with several active libraries."""
    LIMIT = 8

    def __init__(self, model):
        super().__init__(model)
        self.recent = OrderedDict()

    def expire(self):
        super().expire()
        now = monotonic()
        for key, item in list(self.recent.items()):
            if now - item[0] >= REUSE_SECONDS:
                del self.recent[key]

    def clear(self):
        self.last = None
        self.recent.clear()

    def __call__(self, payload, req, notify=lambda _: None):
        from research.phase20.interface import digest
        self.expire()
        key = digest(encode(model_input(payload)))
        # The model, settings and compiled artifacts are pinned once per
        # workspace and checked at entry, in Admission and at delivery.
        self.last = self.recent.get(key)
        packet = super().__call__(payload, req, notify)
        if self.last and self.last[1] == key and packet["basis"] == "learned":
            self.recent[key] = self.last
            self.recent.move_to_end(key)
            if len(self.recent) > self.LIMIT:
                self.recent.popitem(last=False)
        return packet


class Runtime(DesktopSpecialist):
    """Trusted workstation implementation. The original admission policy is unchanged."""
    resident = True

    def __init__(self, settings, admission, cache, *, quiet=True, timeout=3600):
        super().__init__(admission)
        self.cache = Cache.load(cache, settings, self.path)
        self.settings = Path(settings)
        self.settings_hash = file_sha(self.settings)
        self.installation = Installation.read(self.settings)
        if self.installation.threads != self.threads or not 1 <= self.threads <= 8:
            raise ValueError("Use the same CPU allocation for both models and the fitted cache.")
        self.quiet = quiet
        self.timeout = timeout
        self._lock = threading.Lock()
        self._private = None
        self._jobs = {}
        self._used = 0.0
        self.timings = {}
        self.admission = _Recent(self)
        ram, commit = headroom()
        self.compact = ram < 12.5 or commit < 27
        self._closed = False

    def _open(self):
        if self._closed:
            raise RuntimeError("Closed private session.")
        if self._private is None:
            self._private = tempfile.TemporaryDirectory(prefix="aigis-local-")
            self.root_dir = Path(self._private.name).resolve()
            self._jobs = {key: _Process(self, key) for key in STAGES}

    def _unload(self):
        errors = []
        for worker in self._jobs.values():
            try:
                worker.close()
            except Exception as e:
                errors.append(e)
        self._jobs.clear()
        self.admission.clear()
        if self._private is not None:
            self._private.cleanup()
            self._private = None
        if errors:
            raise RuntimeError("Failed to release private workers.") from errors[0]

    def unload(self):
        with self._lock:
            self._unload()

    def expire(self):
        if self._lock.acquire(blocking=False):
            try:
                if self._private is not None and monotonic() - self._used >= REUSE_SECONDS:
                    self._unload()
            finally:
                self._lock.release()

    def close(self):
        with self._lock:
            self._closed = True
            self._unload()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    @contextmanager
    def _request(self):
        self._open()
        folder = self.root_dir / ("request-" + secrets.token_hex(16))
        folder.mkdir(mode=0o700)
        self._job, self._scan = folder, None
        try:
            yield folder
        finally:
            self._job = self._scan = None
            shutil.rmtree(folder)

    def _reclaim(self, minimum, *idle):
        """Rebalance the workspace under physical pressure, between serial stages.

        The Windows memory manager can otherwise leave inactive, re-readable
        gallery pages resident until after the next stage checks its budget.
        Never trim another application or loosen the eligibility decision.
        """
        for name in idle:
            worker = self._jobs[name]
            if worker.proc is not None and worker.proc.poll() is None:
                if headroom()[0] >= minimum:
                    break
                worker.request(self._job, "trim")

    def _compute(self, payload, req, notify, *, integrated=False):
        folder = self._job
        write_new(folder / "request.json", encode(payload))
        workers = self._jobs
        notify("Encoding molecular evidence")
        self._reclaim(3.8, "panel", "order")
        self._reclaim(2.8, "receiver")
        ram, commit = headroom()
        cold = workers["encoder"].proc is None and workers["receiver"].proc is None
        # Limit overlapping initializers to short encodes where the CPU
        # worker cannot displace the graph upload before nomination.
        if cold and req.size <= 16 and ram >= 18 and commit >= 28:
            with ThreadPoolExecutor(max_workers=1) as pool:
                loading = pool.submit(workers["receiver"].start)
                encoded = workers["encoder"].request(folder)
                loading.result()
            self.timings["parallel_load"] = True
        elif (workers["receiver"].proc is not None and workers["receiver"].proc.poll() is None
              and ram >= 6.5 and commit > (8 if self.compact else 3)):
            with ThreadPoolExecutor(max_workers=1) as pool:
                loading = pool.submit(workers["receiver"].request, folder,
                                      "prefetch_all" if ram >= 9.0 else "prefetch")
                encoded = workers["encoder"].request(folder)
                loading.result()
        else:
            encoded = workers["encoder"].request(folder)
        seal = file_sha(folder / "prefix/receipt.json")
        if seal != encoded["seal"]:
            raise ValueError("Molecular encoder receipt changed.")
        _, commit = headroom()
        if commit < (10 if workers["receiver"].proc is None else 3.5):
            workers["encoder"].request(folder, "shed")
        notify("Searching historical ligands and transferring evidence")
        # A cold receiver maps its historical arrays while opening the
        # models. Give it room before any of those reads begin. An idle
        # encoder retains its CUDA bank and fitted weights across this trim.
        self._reclaim(3.8, "panel", "order")
        self._reclaim(11.0 if cold else 2.5, "encoder")
        prepared = workers["receiver"].request(folder)
        write_new(folder / "parent.json", encode({"seal": prepared["seal"], "integrated": integrated}))
        notify("Applying learned admission and ordering")
        self._reclaim(1.75, "encoder")
        if workers["order"].proc is None:
            self._reclaim(2.25, "receiver")
        ram, commit = headroom()
        if workers["panel"].proc is None and ram >= 4.5 and commit >= 6:
            with ThreadPoolExecutor(max_workers=1) as pool:
                loading = pool.submit(workers["panel"].start)
                ordered = workers["order"].request(folder)
                loading.result()
            self.timings["parallel_panel"] = True
        else:
            ordered = workers["order"].request(folder)
        self._scan = ordered["scan"]
        return self._reply(folder, req, seal, integrated=integrated)

    def execute(self, source, output, *, notify=lambda _: None):
        """Run one complete request, then verify the ordinary v1.1 download receipt."""
        with self._lock:
            start = perf_counter()
            output = Path(output)
            if output.is_symlink() or output.exists():
                raise FileExistsError("Use a new output directory.")
            payload, req = read_request(Path(source))
            self.installation.accepts(req)
            if req.coverage != "established":
                raise ValueError("Use the full catalogue worker for reviewed requests.")
            if file_sha(self.settings) != self.settings_hash:
                raise ValueError("The private installation changed.")
            self.cache.check()
            self.timings = {}
            try:
                with self._request() as job:
                    write_new(job / "public.json", encode(payload))
                    ledger = self.admission(payload, req, notify)
                    self.timings["admission_hit"] = ledger["basis"] == "learned" and self._scan is None
                    self.timings["admission_basis"] = ledger["basis"]
                    notify("Combining molecular and protein evidence")
                    write_new(job / "admission.json", encode(dict(ledger=ledger, scan=self._scan)))
                    self._reclaim(1., "order", "encoder")
                    result = self._jobs["panel"].request(job)
                    forecast = job / "forecast.json"
                    if result["forecast"] != file_sha(forecast):
                        raise ValueError("The local forecast changed during delivery.")
                    commit = perf_counter()
                    self.check()
                    self.cache.check()
                    deliver(checked_json(forecast.read_bytes()), req, output)
                    receipt = verify(output, req)
                    self.timings["output"] = perf_counter() - commit
                self._used = monotonic()
                self.timings["total"] = perf_counter() - start
                return receipt
            except BaseException:
                self._unload()
                raise


def batch(requests, output, settings, admission, cache):
    """Run complete submitted libraries sequentially, preserving all job boundaries."""
    from . import __version__
    from .local_reviewed import ReviewedSession

    if not requests:
        raise ValueError("A batch requires at least one request.")
    checks = []
    reviewed = None
    with Runtime(settings, admission, cache) as runtime:
        output.mkdir(mode=0o700, exist_ok=False)
        try:
            for i, source in enumerate(requests, 1):
                dest = output / f"{i:04d}"
                started = monotonic()
                _, request = read_request(source)
                runtime.installation.accepts(request)
                if request.coverage == "reviewed":
                    runtime.unload()
                    if reviewed is None:
                        reviewed = ReviewedSession(runtime.installation, **runtime.cache.reviewed_options())
                    data = reviewed.predict(source, dest)
                else:
                    if reviewed is not None:
                        reviewed.unload()
                    data = runtime.execute(source, dest)
                checks.append(dict(folder=dest.name, submitted=data["submitted"], mode=data["mode"],
                                   objective=data["objective"], request_sha256=data["request_sha256"],
                                   receipt_sha256=file_sha(dest / "complete.json"),
                                   seconds=round(monotonic() - started, 3)))
        finally:
            if reviewed is not None:
                reviewed.unload()
    record = dict(release=__version__, schema="aigis-batch-v1", requests=checks)
    write_new(output / "batch.json", encode(record))
    return record
