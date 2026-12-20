"""Transfer the distribution of previously tested ligands to unmeasured proteins.

The caller supplies a historical-only receptor graph, a ligand-incidence matrix,
and normalisation statistics estimated on historical ligands. No bioactivity
label is an input to these functions. The output is a relative score for the
chemistry usually tested on each protein, not a calibrated activity probability.
"""

from __future__ import annotations

import numpy as np


def alignment(query, reference):
    """Aligned character matrices of shape [proteins, positions].

    Return two float arrays of shape [query proteins, reference proteins].
    Count identical residues and residues with the same broad side-chain class.
    Both fractions use the number of positions with at least one known residue.
    Empty or unknown positions contribute no matches.
    """
    x, y = (np.asarray(v, dtype=str) for v in (query, reference))
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1]:
        raise ValueError("provide two residue matrices on the same positions")
    groups = ("AVLIM", "FYW", "KRH", "DE", "NQ", "ST", "GP", "C")
    table = {v: i + 1 for i, chars in enumerate(groups) for v in chars}

    def encode(z):
        return np.array([table.get(v, 0) for v in z.ravel()], dtype=np.uint8).reshape(
            z.shape
        )

    a, b = encode(x), encode(y)
    identical = np.zeros((len(a), len(b)), dtype=np.float32)
    conservative = np.zeros_like(identical)
    for i, row in enumerate(a):
        ok = (row > 0) & (b > 0)
        denom = ((row > 0) | (b > 0)).sum(-1).clip(1)
        identical[i] = ((x[i] == y) & ok).sum(-1) / denom
        conservative[i] = ((row == b) & ok).sum(-1) / denom
    return identical, conservative


def donor_weights(
    esm, sequence, family, function, identity, side_chain, records, limit=20
):
    """Return a row-normalised, support-adjusted matrix from donors to recipients.

    Similarities have shape [recipients, eligible donors]. Set the two alignment
    channels to zero outside their applicable protein families. The top-k
    neighbourhood is chosen before correcting for historical record counts.
    """
    channels = [
        np.asarray(a, dtype=np.float32)
        for a in (esm, sequence, family, function, identity, side_chain)
    ]
    e, q, f, m, a, b = channels
    n = np.asarray(records, dtype=np.float64)
    if e.ndim != 2 or any(
        v.shape != e.shape or not np.isfinite(v).all() for v in channels
    ):
        raise ValueError("six finite recipient-by-donor arrays required")
    if n.shape != (e.shape[1],) or not (np.isfinite(n) & (n > 0)).all():
        raise ValueError("supply positive record counts for all eligible donors")
    if not isinstance(limit, (int, np.integer)) or limit <= 0 or not n.size:
        raise ValueError("at least one donor is required")
    base = 9 * e + 4 * f + 10 * q + 1.75 * m
    evidence = (0.1 * base + 1.75 * m) + (18 * a + 4 * b)
    # With tied scores at the cutoff, keep the selected indices for exact replay.
    if limit < len(n):
        keep = np.argpartition(-evidence, limit, axis=1)[:, :limit]
    else:
        keep = np.broadcast_to(np.arange(len(n)), evidence.shape)
    rows = np.arange(len(e))[:, None]
    logits = evidence[rows, keep] + np.log(np.sqrt(n / (n + 12.0)))[keep]
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    result = np.zeros_like(evidence)
    result[rows, keep] = weights / weights.sum(axis=1, keepdims=True)
    return result


def record_weights(group_size, ligand_count):
    """Reweight each record for its study/target/endpoint size and ligand coverage."""
    a, b = [np.asarray(v, dtype=np.float64) for v in (group_size, ligand_count)]
    if (
        a.ndim != 1
        or b.shape != a.shape
        or not len(a)
        or not (np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)).all()
    ):
        raise ValueError("expected positive finite counts for each historical record")
    w = ((a / 10.0) ** (-0.29) * b ** (-0.35)).astype(np.float32)
    return w / w.mean()


def ligand_kernel(similarity, view, normalizer=None, reference=False):
    """Exponential ligand affinities. Supply cosine or the mixed Tanimoto score.

    Rows index query or reference ligands. Columns index historical ligands.
    With no normalizer, fit the per-column reference mean after removing exact
    matches. At calibration time use reference=True to replace self matches by
    1. At prediction time use the historical normalizer and reference=False.
    """
    x = np.asarray(similarity, dtype=np.float32)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("expected a finite query-by-ligand similarity matrix")
    if view not in ("mix", "graph"):
        raise ValueError("choose mix or graph")
    strength, shift = (16.0, 0.22) if view == "mix" else (7.0, 0.0)
    m = x > 0.99999
    k = np.exp(np.clip((x - shift) * strength, -12.0, 6.0))
    if normalizer is None:
        n = (~m).sum(axis=0)
        if (n == 0).any():
            raise ValueError(
                "each ligand requires a nonidentical calibration reference"
            )
        k[m] = 0.0
        return (k.sum(axis=0, dtype=np.float64) / n).astype(np.float32)
    v = np.asarray(normalizer, dtype=np.float32)
    if v.shape != (x.shape[1],) or not (np.isfinite(v) & (v > 0)).all():
        raise ValueError("a positive historical normalizer is required for each ligand")
    k /= v
    if reference:
        k[m] = 1.0
    return k


def ligand_density(kernel, incidence, count):
    """Produce [queries, two endpoints, donors] log ligand density.

    Incidence is a dense or sparse [2*donors, ligands] matrix summing historical
    record weights, with all affinity rows followed by all inhibition rows.
    Count is its vector of row sums. An endpoint without support returns zero.
    """
    k = np.asarray(kernel, dtype=np.float32)
    c = np.asarray(count, dtype=np.float32)
    if (
        k.ndim != 2
        or c.ndim != 1
        or len(c) % 2
        or incidence.shape != (len(c), k.shape[1])
        or not np.isfinite(c).all()
        or (c < 0).any()
        or not np.isfinite(k).all()
        or (k < 0).any()
    ):
        raise ValueError("incompatible weighted incidence, count or ligand kernel")
    mass = (incidence @ np.ascontiguousarray(k.T)).T
    adjustment = 0.25 * c + 0.25
    return np.log((mass + adjustment) / (c + adjustment)).reshape(
        len(k), 2, len(c) // 2
    )


def project(density, weights, endpoint_mix=0.8, beta=0.0):
    """Transport donor density to recipients, retaining both endpoints.

    beta=0 gives the original weighted average. A nonzero beta optionally
    integrates query-conditioned donor attention by the log partition function.
    Subtract each recipient's historical reference mean before averaging views.
    """
    x = np.asarray(density, dtype=np.float32)
    w = np.asarray(weights, dtype=np.float32)
    if (
        x.ndim != 3
        or x.shape[1] != 2
        or w.ndim != 2
        or w.shape[1] != x.shape[2]
        or not np.isfinite(x).all()
        or (w < 0).any()
        or not np.allclose(w.sum(axis=1), 1.0, atol=1.0e-5)
    ):
        raise ValueError("expected two donor endpoints and row-normalised weights")
    if not 0.0 <= endpoint_mix <= 1.0 or not np.isfinite(beta):
        raise ValueError("invalid mixing or temperature")
    y = (endpoint_mix * x + (1.0 - endpoint_mix) * x[:, ::-1]).reshape(-1, x.shape[-1])
    if beta:
        v = np.expm1(np.clip(y * beta, -10.0, 10.0)) @ w.T
        z = np.log1p(v.clip(-0.99997)) / beta
    else:
        z = y @ w.T
    return z.reshape(len(x), 2, len(w))
