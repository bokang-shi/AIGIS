"""One scientific prediction interface. Paths and scheduling belong to the operator."""
from __future__ import annotations

import os
from pathlib import Path

from research.phase20.interface import checked_json

from .contracts import read_request
from .installation import Installation


def paths(config):
    """Accept existing installation JSON or a private two-file deployment manifest."""
    path = Path(config).expanduser().absolute()
    data = checked_json(path.read_bytes())
    if set(data) == {"installation", "admission"}:
        # Only a trusted operator file may bind paths. Requests reject extra fields.
        return tuple((path.parent / data[k]).resolve(strict=True)
                     for k in ("installation", "admission"))
    return path, None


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
    if installation is None:
        raise ValueError("A fitted installation is required.")
    settings, prior = paths(installation)
    deployment = Installation.read(settings)
    deployment.accepts(query)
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
