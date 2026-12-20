"""Within-study molecular selectivity from two-way dose residuals.

Each edge is one deduplicated donor ligand, target, paper, endpoint and assay
kind. All projections are local to a paper, endpoint and assay kind. At no
point is an untested pair entered as a weak response.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse.linalg import LinearOperator, cg


def _codes(keys):
    if not keys or not len(keys[0]):
        raise ValueError("Some labels are required")
    for x in keys:
        if x.ndim != 1 or len(x) != len(keys[0]) or x.dtype.kind not in "iu":
            raise ValueError("Aligned integer key columns required")
    idx = np.lexsort(tuple(keys[::-1]))
    step = np.zeros(len(idx), bool)
    for a in keys:
        y = a[idx]
        step[1:] |= y[1:] != y[:-1]
    out = np.empty_like(idx, dtype="i4")
    out[idx] = np.cumsum(step)
    return out


def _mean(col, x):
    return np.bincount(col, x)[col] / np.bincount(col)[col]


def _core(row, col):
    live = np.ones(len(row), bool)
    while live.any():
        before = live.sum()
        for part in (row, col):
            live &= np.bincount(part, weights=live)[part] > 1.0
        if before == live.sum():
            break
    return live


def orthogonal(row, col, value, *, tol=1.0e-9):
    """Remove additive row and column effects, retaining only interactions.

    Solve the singular normal equations in the subspace induced by
    subtracting the row means. The unique edge residual is independent
    of any choice of intercept for a disconnected component. Tree appendages
    carry no residual and are removed exactly before solving.
    """
    if not np.isfinite(tol) or not 0.0 < tol < 0.05:
        raise ValueError("Require a positive solver tolerance below .05")
    y = np.asarray(value, dtype="d")
    if y.ndim != 1 or len(y) != len(row) or not np.isfinite(y).all():
        raise ValueError("Provide one finite number per observed edge")
    if _codes([row, col]).max() + 1 != len(y):
        raise ValueError("Collapse repeated records first")
    u = _codes([row])
    v = _codes([col])
    live = _core(u, v)
    result = np.zeros_like(y)
    if not np.any(live):
        return result, live
    u = _codes([u[live]])
    v = _codes([v[live]])
    z = y[live]
    n = np.bincount(u).astype("d")
    d = np.sqrt(np.bincount(v))

    def centre(s):
        return s - (np.bincount(u, s) / n)[u]

    def compress(s):
        return np.bincount(v, s) / d

    def project(s):
        return compress(centre((s / d)[v]))

    gram = LinearOperator((len(d), len(d)), matvec=project, dtype="d")
    rhs = compress(centre(z))
    if np.linalg.norm(rhs) <= tol:
        residual = centre(z)
    else:
        coef, err = cg(gram, rhs, atol=tol, rtol=tol * 0.1, maxiter=2000)
        residual = centre(z - (coef / d)[v])
        if err != 0:
            raise ArithmeticError("Unconverged projection")
    result[live] = residual
    bound = 100.0 * tol * max(1.0, abs(y).max())
    if max(abs(_mean(u, residual)).max(), abs(_mean(v, residual)).max()) > bound:
        raise ArithmeticError("Residual target or ligand margin remains")
    return result, live


COLUMNS = (
    "mass",
    "raw",
    "ligand",
    "target",
    "common",
    "core",
    "core_raw",
    "core_ligand",
    "core_target",
    "interaction",
    "magnitude",
    "permuted",
    "interaction_binary",
    "scaled",
    "scaled_abs",
    "balanced",
    "balanced_core",
)


def response_bank(group, donor, target, activity, dose, *, seed=453):
    """Make matched local controls and two-way response estimates.

    group identifies the joint paper, assay kind and endpoint. activity is
    a conservative ordinal score. dose is a second contrast, usually the
    binary active/weak sign. Weighted interactions use a common support
    weight per study to preserve both zero margins.
    """
    row = _codes([group, donor])
    col = _codes([group, target])
    ordinal = np.asarray(activity, dtype="d")
    residual, keep = orthogonal(row, col, ordinal)
    binary, _ = orthogonal(row, col, dose)
    codes = _codes([group])
    strength = 1.0 / np.sqrt(1.0 + np.bincount(codes)[codes] / 32.0)
    lr = ordinal - _mean(row, ordinal)
    tr = ordinal - _mean(col, ordinal)
    cl = np.zeros_like(lr)
    ct = cl.copy()
    if np.any(keep):
        cl[keep] = ordinal[keep] - _mean(row[keep], ordinal[keep])
        ct[keep] = ordinal[keep] - _mean(col[keep], ordinal[keep])
    # A per-study sign inversion retains absolute support and both margins.
    coin = np.random.default_rng(seed).choice([-1.0, 1.0], 1 + codes.max())
    known = np.ones(len(donor))
    block = np.stack(
        (
            known,
            ordinal,
            lr,
            tr,
            lr - residual,
            keep,
            ordinal * keep,
            cl,
            ct,
            residual,
            abs(residual),
            residual * coin[codes],
            binary,
            residual * strength,
            abs(residual) * strength,
            strength,
            strength * keep,
        ),
        axis=1,
    )
    return np.ascontiguousarray(block, "f")
