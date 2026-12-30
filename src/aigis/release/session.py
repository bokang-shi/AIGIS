"""Optional, single-operator reuse of the installed CPU model across separate requests.

The controller owns all files. A private pipe carries only the name of an
ephemeral job directory. Workers signal completion with a single byte.
"""
from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import re
import selectors
import signal
import subprocess
import sys
import tempfile
from threading import Lock, Thread
import time

from research.phase20.interface import encode, write_new

from . import __version__
from .contracts import read_request, verify
from .installation import Installation, accelerated_backend, check_sources, file_sha, index_backend, repetition_backend


def supported(installation: Installation):
    if os.name not in ("posix", "nt"):
        raise RuntimeError("Unsupported CPU worker platform.")
    if (installation.established not in ("kernel", "average", "agreement") or
            installation.response or installation.reviewed):
        raise ValueError("Use an established CPU-only installation for a warm session.")


def _stop(proc):
    try:
        if os.name == "nt":
            proc.kill()
        else:
            os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


@contextmanager
def _child(installation, work, quiet, accelerated=False, reuse_repeats=False, target_index=False):
    check_sources()
    installation.save(work / "operator.json")
    cmd = [sys.executable, "-B", "-m", "aigis.release.session"]
    if accelerated:
        cmd.append("--accelerated")
    if target_index:
        cmd.append("--target-index")
    if reuse_repeats:
        cmd.append("--reuse-repeats")
    with subprocess.Popen(cmd, env=installation.worker_env(work), cwd=work,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL if quiet else None, start_new_session=os.name == "posix") as proc:
        try:
            yield proc
        except BaseException:
            _stop(proc)
            raise
        finally:
            if proc.poll() is None:
                proc.stdin.close()
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    _stop(proc)


def _completion(pipe, timeout):
    if os.name == "nt":
        # Windows selectors accept sockets only. A timeout unwinds to _stop,
        # which closes the write end by terminating the private worker.
        reply = []
        reader = Thread(target=lambda: reply.append(os.read(pipe.fileno(), 1)), daemon=True)
        reader.start()
        reader.join(timeout)
        if reader.is_alive():
            raise TimeoutError("Warm prediction timed out.")
        return reply and reply[0] == b"+"
    with selectors.DefaultSelector() as monitor:
        monitor.register(pipe, selectors.EVENT_READ)
        if not monitor.select(timeout):
            raise TimeoutError("Warm prediction timed out.")
        return os.read(pipe.fileno(), 1) == b"+"


class Session:
    """Lazy, serial, bounded-lifetime model process. A failure discards the entire worker."""
    def __init__(self, installation: Installation, *, quiet=False, timeout=None, accelerated=False,
                 reuse_repeats=False, target_index=False):
        supported(installation)
        if type(accelerated) is not bool:
            raise ValueError("Choose a Boolean acceleration setting.")
        if type(target_index) is not bool or (target_index and not accelerated):
            raise ValueError("A target index requires --accelerated.")
        if type(reuse_repeats) is not bool or (reuse_repeats and not accelerated):
            raise ValueError("Repeated-row reuse requires --accelerated.")
        if accelerated:
            accelerated_backend().supported()
        if target_index:
            index_backend()
        self.target_index = target_index
        if reuse_repeats:
            repetition_backend()
        self.reuse_repeats = reuse_repeats
        self.accelerated = accelerated
        self.installation = installation
        self.quiet = quiet
        self.timeout = timeout
        self._lock = Lock()
        self._open = None
        self._closed = False

    @contextmanager
    def _process(self):
        with tempfile.TemporaryDirectory(prefix="aigis-warm-") as directory:
            work = Path(directory).resolve()
            with _child(self.installation, work, self.quiet, self.accelerated,
                        self.reuse_repeats, self.target_index) as proc:
                yield proc, work

    def predict(self, source: Path, output: Path):
        if output.is_symlink() or output.exists():
            raise FileExistsError("Use a new output directory.")
        body, request = read_request(source)
        self.installation.accepts(request)
        with self._lock:
            if self._closed:
                raise RuntimeError("The prediction session has ended.")
            if self._open is None:
                active = self._process()
                self._proc, self._work = active.__enter__()
                self._open = active
            proc = self._proc
            try:
                with tempfile.TemporaryDirectory(prefix="request-", dir=self._work) as folder:
                    tmp = Path(folder)
                    write_new(tmp / "source.json", encode(body))
                    write_new(tmp / "output", os.fsencode(output.absolute()))
                    proc.stdin.write(tmp.name.encode("ascii") + b"\n")
                    proc.stdin.flush()
                    if not _completion(proc.stdout, self.timeout):
                        raise RuntimeError("Warm prediction worker failed.")
                    return verify(output, request)
            except BaseException:
                active, self._open = self._open, None
                active.__exit__(*sys.exc_info())
                raise

    def unload(self):
        """Free the model now. A later request starts a fresh worker."""
        with self._lock:
            self._unload()

    def _unload(self):
        active, self._open = self._open, None
        if active is not None:
            active.__exit__(None, None, None)

    def close(self):
        with self._lock:
            self._closed = True
            self._unload()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def batch(requests: list[Path], output: Path, settings: Path, *, accelerated=False,
          reuse_repeats=False, target_index=False):
    """Reuse one CPU installation. Each request retains its own graph and overlap checks."""
    if not requests:
        raise ValueError("A batch requires at least one request.")
    installation = Installation.read(settings)
    checks = []
    with Session(installation, accelerated=accelerated, reuse_repeats=reuse_repeats,
                 target_index=target_index) as session:
        output.mkdir(exist_ok=False, mode=0o700)
        for i, source in enumerate(requests, 1):
            dest = output / f"{i:04d}"
            started = time.monotonic()
            data = session.predict(source, dest)
            checks.append(dict(folder=dest.name, submitted=data["submitted"],
                               mode=data["mode"], objective=data["objective"],
                               request_sha256=data["request_sha256"],
                               receipt_sha256=file_sha(dest / "complete.json"),
                               seconds=round(time.monotonic()-started, 3)))
    record = dict(release=__version__, schema="aigis-batch-v1", requests=checks)
    if accelerated:
        record["backend"] = "accelerated"
    if target_index:
        record["target_index"] = True
    if reuse_repeats:
        record["reuse_repeats"] = True
    write_new(output / "batch.json", encode(record))
    return record


def _worker():
    # Keep native diagnostic output separate from the completion pipe.
    channel = os.dup(sys.stdout.fileno())
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    from .contracts import deliver
    from .worker import _worker_scratch
    _worker_scratch(Path.cwd())
    from .established import Models, predict
    check_sources()
    operator = Installation.read(Path("operator.json"))
    supported(operator)
    models = Models(operator)
    options = set(sys.argv[1:])
    if (not options <= {"--accelerated", "--target-index", "--reuse-repeats"}
            or len(options) != len(sys.argv) - 1 or (options and "--accelerated" not in options)):
        raise ValueError("Unsupported warm worker option.")
    if "--accelerated" in options:
        accelerated_backend().enable(models)
    if "--target-index" in options:
        index_backend().enable(models)
    grouping = repetition_backend() if "--reuse-repeats" in options else None
    for row in sys.stdin.buffer:
        if not re.fullmatch(rb"request-[a-zA-Z0-9_-]+\n", row):
            raise RuntimeError("Invalid private worker message.")
        tmp = Path(row[:-1].decode("ascii"))
        _, req = read_request(tmp / "source.json")
        operator.accepts(req)
        path = Path(os.fsdecode((tmp / "output").read_bytes()))
        if not path.is_absolute():
            raise ValueError("Use an absolute private output path.")
        view = grouping.prepare(models, req) if grouping is not None else models
        deliver(predict(req, operator, models=view), req, path)
        del req, tmp, path, view
        os.write(channel, b"+")


if __name__ == "__main__":
    _worker()
