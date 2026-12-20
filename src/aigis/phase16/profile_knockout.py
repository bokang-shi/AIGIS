"""Link-specific attribution of response evidence in an existing model.

Provide log scores from a single fixed classifier (or one fixed ensemble).
Withhold transferred sequence or annotation evidence by setting only those
donor inputs to zero. Keep the direct ligand and empirical relation fields
unchanged in every pass. This is an intervention on the model input.
"""

from __future__ import annotations

import numpy as np


def contribution(neither, protein, function, both):
    """Two-group Shapley contributions for scores, preserving the input shape."""
    x, a, b, u = tuple(
        np.asarray(v, dtype=np.float64) for v in (neither, protein, function, both)
    )
    if any(v.shape != x.shape or not np.isfinite(v).all() for v in (x, a, b, u)):
        raise ValueError("Expected four aligned finite score arrays.")
    return ((a - x) + (u - b)) * 0.5, ((b - x) + (u - a)) * 0.5


def vote(delta_protein, delta_function, linked_protein, linked_function):
    """Signed pair correction for evidence channels that link the two proteins."""
    p, f = np.asarray(delta_protein), np.asarray(delta_function)
    s, a = np.asarray(linked_protein), np.asarray(linked_function)
    if f.shape != p.shape or p.shape != s.shape or s.shape != a.shape:
        raise ValueError("Mismatched pair shapes.")
    if not np.isfinite(p).all() or not np.isfinite(f).all():
        raise ValueError("Non-finite score residual.")
    if s.dtype.kind != "b" or a.dtype.kind != "b":
        raise ValueError("Expected boolean relationship indicators.")
    return np.where(s, p, 0.0) + np.where(a, f, 0.0)
