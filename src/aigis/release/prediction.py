"""One scientific prediction interface. Paths and scheduling belong to the operator."""
from __future__ import annotations

import os
from pathlib import Path

from research.phase20.interface import checked_json

from .contracts import read_request
from .installation import Installation


def default_installation():
    """Resolve a trusted operator setting without searching the caller's directory."""
    from . import __version__

    configured = os.environ.get("AIGIS_INSTALLATION")
    if configured:
        path = Path(configured).expanduser()
        if not path.is_absolute():
            raise ValueError("Use an absolute path for AIGIS_INSTALLATION.")
        return path
    local = os.environ.get("LOCALAPPDATA")
    if os.name == "nt" and not os.environ.get("PBS_JOBID") and local and Path(local).is_absolute():
        path = Path(local) / "AIGIS" / __version__ / "aigis.json"
        if path.is_file():
            return path
    return None


def configuration(config=None):
    """Accept simple, paired and cache-bound private installations."""
    if config is None:
        config = default_installation()
    if config is None:
        raise ValueError("A fitted installation is required. Supply --installation or set AIGIS_INSTALLATION.")
    path = Path(config).expanduser().absolute()
    data = checked_json(path.read_bytes())
    if set(data) in ({"installation", "admission"}, {"installation", "admission", "runtime"},
                     {"installation", "admission", "runtime", "discovery"},
                     {"installation", "admission", "runtime", "discovery", "evidence"},
                     {"installation", "admission", "runtime", "discovery", "evidence", "deployment"}):
        # Only a trusted operator file may bind paths. Requests reject extra fields.
        return tuple((path.parent / data[k]).resolve(strict=True) if k in data else None
                     for k in ("installation", "admission", "runtime"))
    return path, None, None


def paths(config):
    return configuration(config)[:2]


def onboard(deployment):
    return bool(deployment and deployment.reviewed and os.name == "nt" and not os.getenv("PBS_JOBID"))


def predict(request, output, installation=None, *, local_reviewed=False, provider=None):
    """Rank one whole JSON request. Return the verified receipt in a new private directory.

    The operator configures fitted assets. Input fields are mode, coverage, objective,
    response and queries. No molecule can select an executable, fit or file path.
    """
    source, output = Path(request), Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError("Use a new output directory.")
    payload, query = read_request(source)
    if provider is not None:
        if installation is not None or local_reviewed:
            raise ValueError("Use a local installation or a configured provider.")
        from .provider import Provider
        return Provider.read(Path(provider)).predict(source, output)
    settings, prior, runtime = configuration(installation)
    deployment = Installation.read(settings)
    deployment.accepts(query)
    if runtime and not (local_reviewed and query.coverage != "reviewed"):
        if query.coverage == "established":
            from .fast_runtime import Runtime
            with Runtime(settings, prior, runtime) as session:
                return session.execute(source, output)
        if onboard(deployment):
            from .fast_runtime import Cache
            from .local_reviewed import ReviewedSession
            options = Cache.load(runtime, settings, prior).reviewed_options()
            deployment.audit()
            session = ReviewedSession(deployment, **options)
            try:
                return session.predict(source, output)
            finally:
                session.unload()
    if query.coverage == "reviewed" and (onboard(deployment) or local_reviewed):
        from .local_reviewed import predict as run
        return run(source, output, settings)
    if local_reviewed:
        raise ValueError("Local proteome inference requires reviewed coverage.")
    from .runner import predict as run
    ledger = None
    if query.coverage == "established" and prior:
        from .local_specialist import DesktopSpecialist
        from .admission import Admission
        ledger = Admission(DesktopSpecialist(prior))(payload, query)
    return run(source, output, settings, admission=ledger)
