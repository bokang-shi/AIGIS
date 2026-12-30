"""Opt-in Windows Reviewed inference. No cluster credentials, scheduler or remote calls."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from threading import Lock

from research.phase20 import reviewed
from research.phase20.interface import checked_json, encode, write_new

from .contracts import deliver, read_request, verify
from .installation import HERE, Installation, check_sources, file_sha, implementation
from .session import _completion, _stop


IDLE_SECONDS = 300
# The original batch worker is shared byte for byte with the verified Linux jobs.
BATCH_SHA = "be494b244167c6f78b6e13968de3930d91c8c76409575d80221196c07bd9d423"
SERIES = "publication/bundles/broad-a1e9de54bdcbae38/assets/series.dll"
SERIES_SHA = "a453fb9196f1395d10fd33a4a98a086e89f45da6ca43b18b248ab05973a56f04"


def batch_module() -> Path:
    program = HERE / "_reviewed_worker.py"
    if not program.exists():
        program = implementation() / "scripts" / program.name
    if not program.is_file() or file_sha(program) != BATCH_SHA:
        raise ValueError("Missing or changed Reviewed worker. Reinstall the desktop build.")
    return program


def supported(installation: Installation):
    if sys.platform != "win32" or not __debug__:
        raise RuntimeError("The local Reviewed worker requires Windows with assertions enabled.")
    if not installation.reviewed or not installation.auxiliary_python:
        raise ValueError("Use an installation with Reviewed weights and an auxiliary interpreter.")
    if os.environ.get("PBS_JOBID"):
        raise ValueError("Use the scheduled Reviewed worker inside a PBS allocation.")
    batch_module()
    root = Path(installation.roots["XVIII"]).resolve(strict=True)
    dll = root / SERIES
    if not dll.is_file() or dll.resolve() != dll or file_sha(dll) != SERIES_SHA:
        raise ValueError("The verified Windows series.dll is required for local Reviewed predictions.")


def _environment(installation, scratch):
    supported(installation)
    check_sources()
    site = implementation()
    root = Path(installation.roots["XVIII"]).resolve(strict=True)
    release = root / "releases" / reviewed.RELEASE
    env = installation.worker_env(scratch)
    # Let the original bundle install its own molecular modules before importing aigis.
    paths = (release / "community", release, release / "engine", site, site / "research/phase20")
    env.update(PYTHONPATH=os.pathsep.join(map(str, paths)),
               RUN=str(root), SRC=str(release), REL=reviewed.RELEASE, SIGNED_SITE=str(site),
               FIT_PY=sys.executable, AIGIS_X18_SCOPE="publication", HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
               TOKENIZERS_PARALLELISM="false", PYTHONUTF8="1")
    return env


class ReviewedSession:
    """Load on demand. Only a fresh request directory name crosses the control pipe."""

    def __init__(self, installation: Installation, *, quiet=False, timeout=3600, optimized=False,
                 cache: Path | None = None, cache_sha256: str | None = None):
        supported(installation)
        if type(optimized) is not bool:
            raise ValueError("Use a Boolean Reviewed optimization setting.")
        self.optimized = optimized
        self.cache = None
        if cache is not None or cache_sha256 is not None:
            if (not optimized or cache is None or not isinstance(cache_sha256, str)
                    or len(cache_sha256) != 64 or set(cache_sha256) - set("0123456789abcdef")):
                raise ValueError("Use a pinned Reviewed cache with the optimized worker.")
            self.cache = dict(directory=str(Path(cache).resolve(strict=True)), sha256=cache_sha256)
        self.timings = {}
        self.installation = installation
        self.quiet = quiet
        self.timeout = timeout
        self._lock = Lock()
        self._proc = None
        self._directory = None
        self._last_used = 0.0

    def _start(self):
        self._directory = tempfile.TemporaryDirectory(prefix="aigis-reviewed-")
        self._work = Path(self._directory.name).resolve()
        env = _environment(self.installation, self._work)
        config = self.installation
        write_new(self._work / "paths.json", encode(config.locations("response") if config.response else {}))
        cmd = [config.auxiliary_python, "-B", "-P", str(HERE / "_desktop_worker.py"),
               str(batch_module()), BATCH_SHA]
        if self.optimized:
            cmd.append("--optimized")
            if self.cache:
                write_new(self._work / "operators.json", encode(self.cache))
        self._proc = subprocess.Popen(cmd, cwd=self._work, env=env, stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if self.quiet else None)

    def _release(self):
        proc, self._proc = self._proc, None
        directory, self._directory = self._directory, None
        try:
            if proc is not None:
                try:
                    proc.stdin.close()
                except BrokenPipeError:
                    pass
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    _stop(proc)
                finally:
                    proc.stdout.close()
        finally:
            if directory is not None:
                directory.cleanup()

    def unload(self):
        with self._lock:
            self._release()

    def expire(self):
        # Called by the loopback server. Never evict an in-flight request or
        # block its progress checks while the model is busy.
        if not self._lock.acquire(blocking=False):
            return
        try:
            if self._proc is not None and time.monotonic() - self._last_used >= IDLE_SECONDS:
                self._release()
        finally:
            self._lock.release()

    def predict(self, source: Path, output: Path):
        if output.is_symlink() or output.exists():
            raise FileExistsError("Use a new output directory.")
        body, request = read_request(source)
        self.installation.accepts(request)
        if request.coverage != "reviewed":
            raise ValueError("Choose Reviewed coverage for this worker.")
        with self._lock:
            try:
                if self._proc is None:
                    self._start()
                proc = self._proc
                with tempfile.TemporaryDirectory(prefix="request-", dir=self._work) as folder:
                    job = Path(folder)
                    write_new(job / "request.json", encode(body))
                    proc.stdin.write(job.name.encode("ascii") + b"\n")
                    proc.stdin.flush()
                    if not _completion(proc.stdout, self.timeout):
                        raise RuntimeError("Local Reviewed prediction failed. Check the private installation.")
                    result = checked_json((job / "forecast.json").read_bytes())
                    if self.optimized:
                        self.timings = checked_json((job / "timings.json").read_bytes())
                    deliver(result, request, output)
                    receipt = verify(output, request)
                    self._last_used = time.monotonic()
                    return receipt
            except BaseException:
                self._release()
                raise


def predict(source: Path, output: Path, settings: Path):
    config = Installation.read(settings)
    supported(config)
    config.audit()
    worker = ReviewedSession(config)
    try:
        return worker.predict(source, output)
    finally:
        worker.unload()
