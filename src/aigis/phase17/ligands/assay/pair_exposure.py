"""Historical availability of target pairs, separate from dose orientation.

Train on archived study/assay membership. Neither these row labels nor any
assay metadata for the incoming compound are required for inference.
"""

from __future__ import annotations

import numpy as np


def jointly_observed(parent, targets, events):
    """A pair is observed only in the same document, assay kind and endpoint.

    Return a boolean matrix in upper-triangular lexicographic order.
    Repeated observations of the same pair have the same weight as one.
    """
    if targets.ndim != 2 or parent.shape != (len(targets),) or targets.shape[1] < 2:
        raise ValueError("One parent identity per list of targets")
    if np.unique(parent[parent >= 0]).size != (parent >= 0).sum():
        raise ValueError("Provide at most one query for a given parent")
    if np.any(np.diff(np.sort(targets, axis=1), axis=1) == 0):
        raise ValueError("Target IDs must be distinct")
    wanted = ("parent", "target", "doc", "kind", "endpoint")
    if not set(wanted).issubset(events.dtype.names or ()):
        raise ValueError("Supply historical identity and assay fields")
    n, k = targets.shape
    a, b = np.triu_indices(k, 1)
    observed = np.zeros((n, len(a)), bool)
    if not len(events) or not n:
        return observed
    ix = np.argsort(parent)
    q = ix[np.searchsorted(parent[ix], events["parent"]).clip(max=n - 1)]
    ok = (events["parent"] == parent[q]) & (parent[q] >= 0)
    q = q[ok]
    metadata = events[ok]
    match = targets[q] == metadata["target"][:, None]
    kept = match.any(1)
    if not kept.any():
        return observed
    rows = np.column_stack((q[kept], *[metadata[c][kept] for c in wanted[2:]]))
    group, rev = np.unique(rows, axis=0, return_inverse=True)
    flags = np.zeros((len(group), k), bool)
    flags[rev.ravel(), match[kept].argmax(1)] = True
    i, j = np.nonzero(flags[:, a] & flags[:, b])
    observed[group[i, 0].astype(int), j] = True
    return observed


def features(slate, context, cooccurrence):
    """Symmetric features, with no target identity or dose preferences.

    slate contains one vector per molecule and candidate. context is aligned
    by molecule. cooccurrence rows follow np.triu_indices(width, 1).
    """
    if slate.ndim != 3 or context.ndim != 2 or cooccurrence.ndim != 3:
        raise ValueError("Expected candidate, query and unordered pair fields")
    n, k, _ = slate.shape
    i, j = np.triu_indices(k, 1)
    if k < 2 or cooccurrence.shape[:2] != (n, len(i)) or len(context) != n:
        raise ValueError("Misaligned context or pair fields")
    if not all(np.isfinite(x).all() for x in (slate, context, cooccurrence)):
        raise ValueError("Finite fields required")
    x = slate[:, i]
    y = slate[:, j]
    ctx = np.broadcast_to(context[:, None, :], (n, len(i), context.shape[1]))
    return np.concatenate(
        (np.minimum(x, y), np.maximum(x, y), np.abs(x - y), cooccurrence, ctx), axis=-1
    ).astype("f")


def exposure_weights(pair, query, reference, width, *, mode="both"):
    """Within-query relative availability and between-query reliability.

    Equal probabilities give uniform conditional weights. Clip ratios to
    keep support rare enough to measure from being washed out.
    """
    a, b = np.triu_indices(width, 1)
    if mode not in ("both", "query", "pair", "reverse", "none") or width < 2:
        raise ValueError("Unknown allocation policy or invalid width")
    if (
        pair.shape != (len(query), len(a))
        or query.ndim != 1
        or not 0.0 < reference <= 1.0
    ):
        raise ValueError("Use probabilities on the current pair axis")
    if any(not np.all((v >= 0.0) & (v <= 1.0)) for v in (query, pair)):
        raise ValueError("Invalid exposure estimates")
    freq = np.asarray(pair, dtype="d")
    relative = (freq + 0.002) / (freq.mean(1, keepdims=True) + 0.002)
    weight = np.sqrt(np.clip(relative, 0.04, 25.0))
    if mode == "reverse":
        weight = 1.0 / weight
    if mode in ("none", "query"):
        weight.fill(1.0)
    weight /= weight.mean(1, keepdims=True)
    sym = np.zeros((len(query), width, width), "d")
    sym[:, a, b] = weight
    sym[:, b, a] = weight
    scale = np.ones(len(query))
    if mode in ("both", "query", "reverse"):
        scale = np.sqrt(np.clip(query / reference, 0.125, 4.0))
    return sym, scale


def orientation(local, ordinal, confidence, pair, scale):
    """A normalised, antisymmetric preference map.

    Local scores are signed, historical-only quantities. Ordinal scores
    receive support from both targets. The pair opportunity is symmetric
    and does not determine the direction of the predicted ordering.
    """
    n, k = local.shape
    if (
        local.shape != ordinal.shape
        or confidence.shape != local.shape
        or pair.shape != (n, k, k)
    ):
        raise ValueError("Misaligned target axis")
    if not np.allclose(pair, pair.transpose(0, 2, 1)) or (pair < 0.0).any():
        raise ValueError("Pair weights must be nonnegative and symmetric")
    if (
        scale.shape != (n,)
        or np.any(scale < 0.0)
        or not np.all((confidence >= 0.0) & (confidence <= 1.0))
    ):
        raise ValueError("Invalid scale or confidence")
    if not all(np.isfinite(v).all() for v in (local, ordinal, scale, pair)):
        raise ValueError("Expected finite values")

    def diff(x):
        return np.tanh(0.5 * (x[:, :, None] - x[:, None, :]))

    evidence = np.sqrt(confidence[:, :, None] * confidence[:, None, :])
    margin = 0.5 * (diff(local) + evidence * diff(ordinal))
    z = pair * margin
    mass = 1.0 + 0.5 * np.abs(z).sum((1, 2))
    return z * (0.5 * scale / mass)[:, None, None]
