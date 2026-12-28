"""Optional first-target prioritisation for established Independent Prediction."""
from __future__ import annotations

from .interface import INDEPENDENT

ALGORITHM = "registered-utility-share-v1"


def available(request):
    if request.coverage != "established" or request.mode != INDEPENDENT or request.route != "recovery":
        raise ValueError("Lead priority requires established Independent Prediction with recovery.")


def scores(native, utility, order, blocked):
    """Relative evidence within one molecule. No batch normalisation or outcome data."""
    import numpy as np

    ids, value, order, mask = map(np.asarray, (native, utility, order, blocked))
    n = len(ids)
    if (ids.shape != (n, 72) or value.shape != ids.shape or order.shape != (n, 10)
            or ids.dtype.kind not in "iu" or order.dtype.kind not in "iu"
            or value.dtype.kind not in "fiu" or mask.dtype.kind != "b" or mask.shape != (n,)):
        raise ValueError("Priority requires 72 nominees and ten ordered targets.")
    live = ids >= 0
    if (np.any(ids >= 2637) or np.any(order < 0) or np.any(order >= 2637)
            or not np.isfinite(value[live]).all() or np.any(live.sum(1) < 10)
            or np.any(np.diff(np.sort(order, axis=1), axis=1) == 0)):
        raise ValueError("Invalid historical target index, score or candidate count.")
    sorted_ids = np.sort(ids, axis=1)
    if np.any((sorted_ids[:, 1:] == sorted_ids[:, :-1]) & (sorted_ids[:, 1:] >= 0)):
        raise ValueError("Duplicate nominated target.")
    match = order[:, :1] == ids
    x = np.where(live, value, -np.inf).astype("float64")
    weights = np.exp(np.clip(x - x.max(1, keepdims=True), -70, 0)) * live
    concentration = (weights * match).sum(1) / weights.sum(1)
    return [("identity_alert", None) if omit else ("available", float(c)) if known
            else ("outside_nomination", None)
            for c, known, omit in zip(concentration, match.any(1), mask, strict=True)]


def attach(rows, packet, order, provenance):
    """Expose a research-only sorting key on the first row of both JSON and TSV."""
    import numpy as np

    alert = np.asarray([r["identity_alert"] for r in rows])
    if np.asarray(packet.blocked).shape != alert.shape or np.asarray(packet.blocked).dtype.kind != "b":
        raise ValueError("Missing historical identity protections.")
    _, utility = packet.components["registered"]
    result = scores(packet.native, utility, order, packet.blocked | alert)
    for row, (status, score) in zip(rows, result, strict=True):
        row["targets"][0]["evidence"].update(lead_priority=score, lead_priority_status=status)
    provenance["lead_priority"] = dict(
        algorithm=ALGORITHM, direction="higher first",
        use="Relative priority for follow-up. Uncalibrated. No change to target order.")
