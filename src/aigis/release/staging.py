"""Single-operator, loopback-only research staging with an isolated prediction worker.

The WSGI application has no publishing, administration, filesystem or shell API.
Downloads are available only after the same verification as the batch CLI.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import csv
from dataclasses import dataclass, replace
import io
from http import HTTPStatus
import os
from pathlib import Path
import re
import secrets
import sys
import tempfile
from threading import Lock
import time
from wsgiref.simple_server import WSGIRequestHandler, WSGIServer, make_server

from research.phase20.interface import checked_json, digest, encode, write_new

from . import __version__
from .contracts import EVIDENCE, MAX_BYTES, MAX_QUERIES, MAX_SMILES, PROFILES, parse, verify
from .installation import ASSETS as MODEL_ASSETS, AXIS, HERE, Installation, check_sources, index
from .runner import predict

STAGE = HERE / "stage"
GUI = HERE.parent / "gui/static"
ASSETS = {
    "/": (STAGE / "index.html", "text/html; charset=utf-8"),
    "/assets/app.js": (STAGE / "app.js", "text/javascript; charset=utf-8"),
    "/assets/discovery.js": (STAGE / "discovery.js", "text/javascript; charset=utf-8"),
    "/assets/discovery.css": (STAGE / "discovery.css", "text/css; charset=utf-8"),
    "/assets/app.css": (STAGE / "app.css", "text/css; charset=utf-8"),
    "/assets/examples.json": (HERE / "examples.json", "application/json"),
    "/assets/design-tokens.css": (GUI / "design-tokens.css", "text/css; charset=utf-8"),
    "/assets/mark.svg": (GUI / "brand/aigis-mark.svg", "image/svg+xml"),
    "/favicon.svg": (GUI / "brand/favicon.svg", "image/svg+xml"),
}
DOWNLOADS = ("predictions.json", "targets.tsv", "status.tsv", "complete.json")
LIFETIME = 1800
MAX_JOBS = 32
MAX_RETAINED_BYTES = 64 * 1024**2
MAX_ACTIVE = 3
HARD_TIMEOUT = 3600
SECURITY_HEADERS = [
    ("Cache-Control", "no-store"),
    ("Content-Security-Policy", "default-src 'none'; script-src 'self'; style-src 'self'; "
     "font-src 'self'; connect-src 'self'; img-src 'self' blob:; frame-ancestors 'none'; "
     "object-src 'none'; base-uri 'none'; form-action 'none'"),
    ("X-Content-Type-Options", "nosniff"),
    ("X-Frame-Options", "DENY"),
    ("Referrer-Policy", "no-referrer"),
    ("Cross-Origin-Resource-Policy", "same-origin"),
]


@dataclass
class _Job:
    state: str = "queued"
    ended: float | None = None
    files: dict[str, bytes] | None = None
    symbols: dict[str, str] | None = None
    detail: str | None = None
    additional: bool = False
    started: float = 0.0


# Optional display metadata. This registry was aligned to all 20,429 accessions
# and sequence digests of the Reviewed model. It never contributes to ranking.
REVIEWED_SYMBOLS = "18eb5d08ae9461bdc82d5677cb3a6041928031693cdf99f1d05d6ecd7375d67b"


def _symbols(installation, raw):
    """Label only returned accessions. Keep the issued download unchanged."""
    try:
        packet = checked_json(raw)
        issued = {t["accession"] for row in packet["results"] for t in row["targets"]}
        sources = []
        if packet.get("coverage") == "reviewed" and installation.reviewed:
            sources.append(("XVIII/registry/full/reviewed.tsv", REVIEWED_SYMBOLS, "acc", "gene"))
        if installation.established:
            sources.append((AXIS, index("assets.json", MODEL_ASSETS)["established"]["files"][AXIS],
                            "accession", "symbol"))
        symbols = {}
        for name, expected, key, column in sources:
            path = installation.path(name)
            if not path.is_file():
                continue
            axis = path.read_bytes()
            if digest(axis) != expected:
                continue
            for row in csv.DictReader(io.StringIO(axis.decode("utf-8")), delimiter="\t"):
                if row[key] in issued and row[column]:
                    symbols.setdefault(row[key], row[column])
            if len(symbols) == len(issued):
                break
        return symbols
    except (OSError, ValueError, KeyError, csv.Error):
        return {}


def _cpu(installation, *, local_reviewed=False):
    if local_reviewed and installation.established:
        return replace(installation, reviewed=False, response=False, auxiliary_python=None)
    if installation.response and not installation.reviewed:
        return replace(installation, response=False, auxiliary_python=None)
    return installation


class Jobs:
    """One native process at a time. Keep a bounded set of verified downloads in memory."""
    def __init__(self, installation: Installation, *, warm=False, accelerated=False,
                 reuse_repeats=False, target_index=False, provider=None, local_reviewed=False, discovery=None):
        self.installation = installation
        self.discovery = discovery
        self.provider = provider
        self.local_h = bool(getattr(provider, "local", False))
        from .admission import Admission
        self.runtime = provider if getattr(provider, "resident", False) else None
        self.admission = (self.runtime.admission if self.runtime is not None else
                          Admission(provider) if self.local_h else None)
        self.remote = (ThreadPoolExecutor(max_workers=1, thread_name_prefix="provider")
                       if provider and not self.local_h else None)
        self.warm = warm
        self.reviewed = None
        if local_reviewed:
            from .local_reviewed import ReviewedSession
            self.reviewed = ReviewedSession(installation, quiet=True, timeout=HARD_TIMEOUT,
                                            **(self.runtime.cache.reviewed_options() if self.runtime else {}))
        self.session = None
        if warm and installation.established and self.runtime is None:
            from .session import Session
            self.session = Session(_cpu(installation, local_reviewed=local_reviewed), quiet=True,
                                   timeout=HARD_TIMEOUT,
                                   accelerated=accelerated, reuse_repeats=reuse_repeats,
                                   target_index=target_index)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="prediction")
        self.jobs = {}
        self.lock = Lock()

    def expire(self):
        if self.runtime is not None:
            self.runtime.expire()
        elif self.admission is not None:
            self.admission.expire()
        with self.lock:
            now = time.monotonic()
            for key, item in list(self.jobs.items()):
                if item.ended is not None and now - item.ended >= LIFETIME:
                    del self.jobs[key]

    def submit(self, payload, request, *, scheduled=False):
        runner = self.provider if scheduled else self.installation
        if runner is None:
            raise ValueError("Unavailable route.")
        runner.accepts(request)
        pool = self.remote if scheduled and not self.local_h else self.pool
        return self._enqueue(pool, self._run, payload, request, scheduled)

    def submit_discovery(self, payload):
        from .discovery import validate

        if self.discovery is None:
            raise ValueError("No additional targets bank.")
        validate(payload)
        return self._enqueue(self.pool, self._run_discovery, payload, additional=True)

    def _enqueue(self, pool, worker, *args, additional=False):
        self.expire()
        with self.lock:
            active = [job for job in self.jobs.values() if job.ended is None]
            # Retain earlier downloads for the full advertised lifetime.
            retained = sum(len(data) for job in self.jobs.values() for data in (job.files or {}).values())
            if (len(active) >= MAX_ACTIVE or len(self.jobs) >= MAX_JOBS or retained >= MAX_RETAINED_BYTES
                    or (additional and any(job.additional for job in active))):
                return None
            key = secrets.token_hex(16)
            job = self.jobs[key] = _Job(additional=additional, started=time.monotonic())
            pool.submit(worker, job, *args)
            return key

    def _run_discovery(self, job, payload):
        from .discovery import PanelError

        def progress(message):
            with self.lock:
                job.detail = message

        with self.lock:
            job.state, job.detail = "running", "Preparing the history bank"
        files = None
        try:
            # Ordinary desktop jobs use this same serial executor. Release
            # cached workers while the history engine needs the memory.
            for worker in (self.reviewed, self.session, self.runtime):
                if worker is not None:
                    worker.unload()
            raw = self.discovery.predict(self.installation, payload, progress, MAX_RETAINED_BYTES)
            files = {"result.json": raw}
            state, detail = "done", "Ready to save"
        except PanelError as exc:
            state, detail = "failed", str(exc)
        except Exception:
            state, detail = "failed", "Additional targets could not finish. Check the local installation."
        with self.lock:
            job.files, job.state, job.detail, job.ended = files, state, detail, time.monotonic()

    def get_discovery(self, key, result=False):
        self.expire()
        with self.lock:
            item = self.jobs.get(key)
            if not item or not item.additional:
                return None
            if result:
                return (item.files or {}).get("result.json")
            return dict(state=item.state, progress=item.detail or "Queued",
                        elapsed=round((item.ended or time.monotonic()) - item.started, 1))

    def _run(self, job, payload, request, scheduled):
        with self.lock:
            job.state = "running"
        try:
            with tempfile.TemporaryDirectory(prefix="aigis-stage-") as folder:
                tmp = Path(folder)
                settings, source, output = tmp / "operator.json", tmp / "request.json", tmp / "issued"
                write_new(source, encode(payload))
                if self.local_h and request.coverage == "established":
                    from .local_specialist import SpecialistProblem

                    def progress(message):
                        with self.lock:
                            job.detail = message

                    if self.session is not None:
                        self.session.unload()
                    if self.reviewed is not None:
                        self.reviewed.unload()
                    try:
                        if self.runtime is not None:
                            try:
                                self.runtime.execute(source, output, notify=progress)
                            finally:
                                if not self.warm:
                                    self.runtime.unload()
                        else:
                            ledger = self.admission(payload, request, progress)
                            progress("Combining molecular and protein evidence")
                            self.installation.save(settings)
                            predict(source, output, settings, timeout=HARD_TIMEOUT, quiet=True, admission=ledger)
                    except SpecialistProblem as problem:
                        progress(str(problem))
                        raise
                    except Exception:
                        progress("Prediction could not complete. Check the installation and available memory.")
                        raise
                    progress(None)
                elif scheduled:
                    self.provider.predict(source, output)
                elif self.reviewed is not None and request.coverage == "reviewed":
                    if self.runtime is not None:
                        self.runtime.unload()
                    if self.session is not None:
                        self.session.unload()
                    try:
                        self.reviewed.predict(source, output)
                    finally:
                        if not self.warm:
                            self.reviewed.unload()
                else:
                    if self.reviewed is not None:
                        self.reviewed.unload()
                    if self.session is not None and request.coverage == "established" and not request.response:
                        self.session.predict(source, output)
                    else:
                        if self.reviewed is not None and self.session is not None:
                            self.session.unload()
                        self.installation.save(settings)
                        predict(source, output, settings, timeout=HARD_TIMEOUT, quiet=True)
                verify(output, request)
                files = {name: (output / name).read_bytes() for name in DOWNLOADS}
            job.symbols = _symbols(self.installation, files["predictions.json"])
            state = "complete"
        except Exception:
            # No local paths, stack traces, private input or model output in HTTP responses.
            state, files = "failed", None
        with self.lock:
            job.files, job.state, job.ended = files, state, time.monotonic()

    def get(self, key, name):
        self.expire()
        with self.lock:
            item = self.jobs.get(key)
            if item is None or item.additional:
                return None
            if name:
                return (item.files or {}).get(name)
            return dict(state=item.state, downloads=list(item.files or {}),
                        **({"detail": item.detail} if item.detail else {}),
                        **({"symbols": item.symbols} if item.files and item.symbols else {}))

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
        if self.remote:
            self.remote.shutdown(wait=True, cancel_futures=True)
        if self.session is not None:
            self.session.close()
        if self.reviewed is not None:
            self.reviewed.unload()
        if self.runtime is not None:
            self.runtime.close()
        if self.admission is not None:
            self.admission.last = None
        with self.lock:
            self.jobs.clear()


def _structure(payload: dict) -> bytes:
    from rdkit import Chem
    from rdkit.Chem.Draw import rdMolDraw2D
    from research.phase20.molecules import canonical

    if (set(payload) != {"smiles"} or type(payload["smiles"]) is not str
            or len(payload["smiles"]) > MAX_SMILES):
        raise ValueError("Provide one parent SMILES string.")
    smiles = canonical([payload["smiles"]])[0]
    mol = Chem.MolFromSmiles(smiles)
    drawer = rdMolDraw2D.MolDraw2DCairo(560, 300)
    drawer.drawOptions().includeMetadata = False
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def _payload(env):
    if env.get("CONTENT_TYPE", "").partition(";")[0].lower() != "application/json":
        raise ValueError("Use application/json.")
    length = env.get("CONTENT_LENGTH", "")
    if (not length.isascii() or not length.isdigit() or len(length) > 8
            or not 1 <= int(length) <= MAX_BYTES):
        raise ValueError("Send a nonempty JSON request of at most 1 MiB.")
    return checked_json(env["wsgi.input"].read(int(length)))


def _reply(start, code, body, media="application/json", download=None):
    data = body if type(body) is bytes else encode(body)
    headers = [*SECURITY_HEADERS, ("Content-Type", media), ("Content-Length", str(len(data)))]
    if download:
        headers.append(("Content-Disposition", f'attachment; filename="{download}"'))
    start(f"{code} {HTTPStatus(code).phrase}", headers)
    return [data]


class Staging:
    def __init__(self, token: str, deployment: Installation | None, *, warm=False, accelerated=False,
                 reuse_repeats=False, target_index=False, provider=None, local_reviewed=False, discovery=None):
        if not re.fullmatch("[A-Za-z0-9_-]{32,160}", token):
            raise ValueError("Use a random URL-safe token of at least 32 characters.")
        self._auth = "Bearer " + token
        self.deployment = deployment
        self.local_reviewed = local_reviewed
        if local_reviewed and (deployment is None or not deployment.reviewed):
            raise ValueError("Local Reviewed predictions require a configured Reviewed installation.")
        self.provider = provider
        if provider and deployment is None:
            raise ValueError("Scheduled profiles require a configured installation.")
        if warm and deployment is None:
            raise ValueError("A warm session needs a CPU installation.")
        if accelerated and not warm:
            raise ValueError("Acceleration requires an explicit warm CPU session.")
        if type(reuse_repeats) is not bool or (reuse_repeats and not accelerated):
            raise ValueError("Repeated-row reuse requires --accelerated.")
        if type(target_index) is not bool or (target_index and not accelerated):
            raise ValueError("A target index requires --accelerated.")
        self.target_index = target_index
        self.reuse_repeats = reuse_repeats
        self.accelerated = accelerated
        self.warm = warm
        self.jobs = Jobs(deployment, provider=provider, warm=warm, accelerated=accelerated,
                         reuse_repeats=reuse_repeats, target_index=target_index, local_reviewed=local_reviewed,
                         discovery=discovery) if deployment else None

    def status(self):
        d = self.deployment
        axes = []
        if d and d.established:
            axes.append("established")
        if d and d.reviewed and (self.local_reviewed or os.getenv("PBS_JOBID")):
            axes.append("reviewed")
        routes = list(self.provider.routes) if self.provider else []
        offered = set(axes)
        if "reviewed" in routes:
            offered.add("reviewed")
        if "historical" in routes:
            offered.add("established")
        return dict(release=__version__, architecture="1.0", research=True, provider_routes=routes,
                    **({"admission_ready": self.jobs.admission.ready} if self.jobs and self.jobs.admission else {}),
                    **({"local_specialist": True} if getattr(self.provider, "local", False) else {}),
                    # The independently checked history bank binds both desktop rankers.
                    **({"additional_targets": True, "discovery_coverage": ["established", "reviewed"]}
                       if self.jobs and self.jobs.discovery else {}),
                    prepared_only=d is None, available=axes, warm=self.warm,
                    accelerated=self.accelerated or bool(self.jobs and self.jobs.runtime is not None),
                    **({"target_index": True} if self.target_index else {}),
                    **({"reuse_repeats": True} if self.reuse_repeats else {}),
                    established_model=d.established if d else None,
                    response=bool(d and d.response), max_queries=MAX_QUERIES,
                    retention_seconds=LIFETIME, scores=EVIDENCE,
                    profiles=[dict(coverage=c, mode=m, objective=o) for c, m, o in PROFILES
                              if d is None or c in offered])

    def __call__(self, env, start):
        path, host, method = env["PATH_INFO"], env.get("HTTP_HOST", ""), env["REQUEST_METHOD"]
        if (env.get("REMOTE_ADDR") != "127.0.0.1" or
                not re.fullmatch(r"(?:127\.0\.0\.1|localhost)(?::[0-9]{1,5})?", host)
                or env.get("HTTP_ORIGIN") not in (None, "http://" + host)
                or env.get("HTTP_SEC_FETCH_SITE") not in (None, "same-origin", "none")
                or env.get("QUERY_STRING") or env.get("HTTP_TRANSFER_ENCODING")):
            return _reply(start, 403, dict(error="Use the private loopback origin."))
        if method == "GET" and path in ASSETS:
            file, media = ASSETS[path]
            return _reply(start, 200, file.read_bytes(), media)
        auth = env.get("HTTP_AUTHORIZATION", "")
        if not auth.isascii() or not secrets.compare_digest(auth, self._auth):
            return _reply(start, 401, dict(error="Enter the private session token."))
        if path == "/api/status" and method == "GET":
            return _reply(start, 200, self.status())
        if path == "/api/discovery" and method == "POST":
            if not self.jobs or self.jobs.discovery is None:
                return _reply(start, 409, dict(error="Additional targets are unavailable here."))
            try:
                payload = _payload(env)
            except (ValueError, TypeError, RecursionError, OverflowError):
                return _reply(start, 400, dict(error="Send a valid JSON request."))
            try:
                key = self.jobs.submit_discovery(payload)
            except ValueError as exc:
                return _reply(start, 400, dict(error=str(exc)))
            if key is None:
                return _reply(start, 429, dict(error="The workspace is busy. Please try again later."))
            return _reply(start, 202, dict(job=key))
        match = re.fullmatch(r"/api/discovery/([0-9a-f]{32})(/result)?", path)
        if self.jobs and match and method == "GET":
            result = self.jobs.get_discovery(match[1], bool(match[2]))
            if result is not None:
                return _reply(start, 200, result)
        if method == "POST" and path in ("/api/structure", "/api/prepare", "/api/jobs", "/api/provider"):
            try:
                payload = _payload(env)
                if path == "/api/structure":
                    return _reply(start, 200, _structure(payload), "image/png")
                req = parse(payload)
                if path == "/api/prepare":
                    rows = [dict(query_id=k, smiles=s) for k, s in zip(req.ids, req.smiles, strict=True)]
                    return _reply(start, 200, dict(rows=rows, distinct=len(set(req.smiles))))
                scheduled = path == "/api/provider" and not getattr(self.provider, "local", False)
                if (not self.jobs or (scheduled and not self.provider)
                        or (not scheduled and req.coverage not in self.status()["available"])):
                    return _reply(start, 409, dict(error="This target catalogue is unavailable here."))
                job = self.jobs.submit(payload, req, scheduled=scheduled)
                if job is None:
                    return _reply(start, 429, dict(error="The workspace is busy or its download storage is full. Save results and retry after earlier jobs expire."))
                return _reply(start, 202, dict(id=job))
            except (ValueError, TypeError, RecursionError, OverflowError):
                return _reply(start, 400, dict(error="Check the profile, identifiers and parent SMILES."))
            except Exception:
                return _reply(start, 500, dict(error="Unable to process input."))
        match = re.fullmatch(r"/api/jobs/([0-9a-f]{32})(?:/([a-z.]+))?", path)
        if self.jobs and match and method == "GET":
            key, name = match.groups()
            if name is None or name in DOWNLOADS:
                result = self.jobs.get(key, name)
                if result is not None:
                    media = "text/tab-separated-values; charset=utf-8" if name and name.endswith(".tsv") else "application/json"
                    return _reply(start, 200, result, media, name)
        return _reply(start, 404, dict(error="Unknown, unavailable or expired result."))

    def close(self):
        if self.jobs:
            self.jobs.close()


class _LocalRequest(WSGIRequestHandler):
    timeout = 15

    def log_request(self, code="-", size="-"):
        # WSGI calls this hook after sending the reply. Leave access logs disabled.
        self._discard_rejected = str(code) in ("401", "403") or (
            str(code) == "409" and getattr(self, "path", None) == "/api/discovery"
        )

    def _discard_rejected_body(self):
        # On Windows a socket close with an unread POST body can erase the
        # rejection the server just wrote. Discard bytes only after rejection.
        if (not getattr(self, "_discard_rejected", False) or self.command != "POST"
                or self.client_address[0] != "127.0.0.1" or "Transfer-Encoding" in self.headers):
            return
        size = self.headers.get("Content-Length", "")
        if (len(self.headers.get_all("Content-Length", [])) != 1 or not re.fullmatch(r"[0-9]{1,8}", size)
                or not 0 < int(size) <= MAX_BYTES):
            return
        remaining = int(size)
        deadline = time.monotonic() + 0.05
        while remaining:
            interval = deadline - time.monotonic()
            if interval <= 0:
                return
            self.connection.settimeout(min(interval, 0.05))
            count = len(self.rfile.read1(min(remaining, 65536)))
            if not count:
                return
            remaining -= count

    def finish(self):
        try:
            self._discard_rejected_body()
        except OSError:
            # Timeout or peer disconnect. The reply has already been sent.
            pass
        finally:
            super().finish()

    def log_message(self, *args):
        # Even malformed URLs may include confidential material.
        pass


class _PrivateServer(WSGIServer):
    def service_actions(self):
        app = self.get_app()
        if app.jobs:
            app.jobs.expire()
            if app.jobs.reviewed is not None:
                app.jobs.reviewed.expire()

    def handle_error(self, request, client_address):
        print("The private staging request ended unexpectedly.", file=sys.stderr)


@contextmanager
def local_server(port, token, installation, *, warm=False, accelerated=False, reuse_repeats=False,
                 target_index=False, provider=None, local_reviewed=False, discovery=None):
    app = Staging(token, installation, provider=provider, discovery=discovery, warm=warm, accelerated=accelerated,
                  local_reviewed=local_reviewed,
                  reuse_repeats=reuse_repeats, target_index=target_index)
    try:
        with make_server("127.0.0.1", port, app, server_class=_PrivateServer,
                         handler_class=_LocalRequest) as server:
            yield server
    finally:
        app.close()


def serve(path: Path | None, port: int, *, warm=False, accelerated=False, reuse_repeats=False,
          target_index=False, provider_path=None, open_browser=False, local_reviewed=False, specialist_path=None):
    if not 1024 <= port <= 65535:
        raise ValueError("Use an unprivileged loopback port.")
    check_sources()
    if accelerated and not warm:
        raise ValueError("Use --warm with --accelerated.")
    if type(reuse_repeats) is not bool or (reuse_repeats and not accelerated):
        raise ValueError("Repeated-row reuse requires --accelerated.")
    if type(target_index) is not bool or (target_index and not accelerated):
        raise ValueError("A target index requires --accelerated.")
    from .prediction import configuration, onboard
    from .discovery import configured
    discovery = configured(path)
    runtime = None
    if path:
        path, embedded, runtime = configuration(path)
        if embedded and specialist_path:
            raise ValueError("Only one admission configuration can be bound.")
        specialist_path = embedded or specialist_path
        if runtime:
            warm = True
    deployment = Installation.read(path) if path else None
    local_reviewed = local_reviewed or onboard(deployment)
    if local_reviewed:
        if deployment is None:
            raise ValueError("Use --installation with --local-reviewed.")
        from .local_reviewed import supported as reviewed_supported
        reviewed_supported(deployment)
    if warm:
        if deployment is None:
            raise ValueError("A warm session needs a CPU installation.")
        from .session import supported
        if not runtime and (deployment.established or not local_reviewed):
            supported(_cpu(deployment, local_reviewed=local_reviewed))
        if accelerated:
            from .installation import accelerated_backend
            accelerated_backend().preflight()
    if deployment:
        if deployment.reviewed and not local_reviewed and not os.getenv("PBS_JOBID"):
            raise RuntimeError("The reviewed release requires its scheduled PBS worker.")
        deployment.audit()
    provider = None
    if specialist_path:
        if provider_path or not deployment or not deployment.established:
            raise ValueError("Local admission requires an Established installation without a remote provider.")
        if runtime:
            from .fast_runtime import Runtime
            provider = Runtime(path, specialist_path, runtime, timeout=HARD_TIMEOUT)
        else:
            from .local_specialist import DesktopSpecialist
            provider = DesktopSpecialist(specialist_path)
    if provider_path:
        from .provider import Provider
        provider = Provider.read(provider_path)
    token = os.environ.pop("AIGIS_STAGING_TOKEN", "")
    if not token:
        if not sys.stderr.isatty():
            raise RuntimeError("Supply AIGIS_STAGING_TOKEN privately for noninteractive staging.")
        token = secrets.token_urlsafe(32)
        print(f"Private session token {token}", file=sys.stderr)
    with local_server(port, token, deployment, provider=provider, warm=warm, accelerated=accelerated,
                      discovery=discovery,
                      reuse_repeats=reuse_repeats, target_index=target_index, local_reviewed=local_reviewed) as http:
        print(f"Private AIGIS staging on http://127.0.0.1:{port}/", file=sys.stderr, flush=True)
        if open_browser:
            import webbrowser
            webbrowser.open(f"http://127.0.0.1:{port}/")
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass
