"""Fit and search two frozen molecular representations on aligned data.

features(rows) returns graph or transformer embeddings for training molecules.
All-zero rows mean unavailable. Fit the text metric on a training-only reference.
When adding rows for inference, retain that metric and estimate the centring
moments on the eligible expanded reference, as in the original experiment.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy import linalg
from scipy.sparse import csr_matrix
from torch.nn import functional as F

from ..geometry17 import retrieve


def series_groups(connectivity, scaffold):
    """Group empty scaffolds by connectivity instead of making an artificial giant series."""
    code = np.asarray(connectivity)
    groups = np.asarray(scaffold)
    if code.shape != groups.shape or groups.ndim != 1:
        raise ValueError("Use one scaffold and chemistry code per donor.")
    empty = groups == (b"" if groups.dtype.kind == "S" else "")
    combined = np.rec.fromarrays([empty, np.where(empty, code, groups)])
    return np.unique(combined, return_inverse=True)[1].ravel().astype("i4")


def sequence(n, axis):
    ref = np.arange(n) if axis is None else np.asarray(axis)
    if ref.shape != (n,) or ref.dtype.kind not in "iu" or (ref < 0).any():
        raise ValueError("Supply one nonnegative embedding storage index per donor.")
    return ref, np.argsort(ref, kind="stable")


def moments(features, size, *, axis=None):
    """Estimate training-only per-coordinate moments, skipping unavailable records."""
    ref, order = sequence(size, axis)
    key = ref[order] // 8192
    count = 0
    total, second = 0.0, 0.0
    for ids in np.split(order, np.flatnonzero(np.diff(key)) + 1):
        x = np.asarray(features(ids), "f")
        count += np.count_nonzero((x != 0).any(1))
        total += x.sum(0, dtype="d")
        second += np.square(x).sum(0, dtype="d")
    if not count:
        raise ValueError("No observed embedding vectors.")
    mean = total / count
    sd = np.sqrt(np.maximum(0.0, second / count - np.square(mean)))
    return mean.astype("f"), sd.astype("f")


def _unit(features, ix, mean, denom, floor):
    x = np.array(features(ix), dtype="f", copy=True)
    missing = ~(x != 0).any(1)
    x -= mean
    x /= denom
    x[missing] = 0.0
    x /= np.maximum(floor, np.linalg.norm(x, axis=1))[:, None]
    return x, ~missing


def _scatter(features, y, series, order, mean, denom, rng):
    n, targets = y.shape
    codes = np.asarray(series)
    if codes.shape != (n,) or codes.dtype.kind not in "iu" or not y.has_canonical_format:
        raise ValueError("Provide an aligned training CSR and one series ID per molecule.")
    group = np.unique(codes, return_inverse=True)[1].ravel()
    fold = np.random.default_rng(37926).integers(0, 4, int(group.max()) + 1, dtype="i4")[group]
    donor = np.repeat(np.arange(n), np.diff(y.indptr))
    pair = y.indices + targets * group[donor].astype("i8")
    _, loc, count = np.unique(pair, return_inverse=True, return_counts=True)
    weights = 1.0 / count[loc.ravel()].astype("f")
    del donor, pair, loc, count
    d = len(mean)
    sums = np.zeros((4 * targets, d), "f")
    totals = np.zeros(4 * targets, "d")
    for start in range(0, n, 4096):
        rows = order[start : start + 4096]
        r, valid = _unit(features, rows, mean, denom, 1.0e-9)
        offset = y.indptr[rows]
        length = y.indptr[rows + 1] - offset
        q = np.repeat(np.arange(len(rows)), length)
        pos = np.arange(len(q)) + (offset + length - length.cumsum())[q]
        cell = fold[rows[q]] * targets + y.indices[pos]
        chosen, inverse = np.unique(cell, return_inverse=True)
        sparse = csr_matrix(
            (weights[pos], (inverse.ravel(), q)), shape=(len(chosen), len(rows))
        )
        sums[chosen] += sparse @ r
        totals += np.bincount(cell, weights[pos] * valid[q], minlength=len(totals))
    totals = totals.reshape(4, targets)
    sizes = totals.sum(0)
    pairs = np.maximum(sizes**2 - (totals**2).sum(0), 0.0)
    mass = sizes**0.60 * (pairs > 0.5)
    if mass.sum() == 0:
        raise ValueError("No target has observations from separate scaffold folds.")
    mass /= mass.sum()
    scale = mass / (pairs + 1.0e-7)

    def gram(x):
        v = x * np.sqrt(scale).astype("f")[:, None]
        return v.T @ v

    groups = sums.reshape(4, targets, d)
    scatter = gram(groups.sum(0))
    for x in groups:
        scatter -= gram(x)
    # Test the identity on random directions and match the covariance sampling seed.
    probe = rng.standard_normal((d, 8)).astype("f")
    g = (sums @ probe).reshape(4, targets, -1)
    exact = sum(
        ((g[i] * g[j]) * scale[:, None]).sum(0) for i in range(4) for j in range(4) if i != j
    )
    np.testing.assert_allclose(
        exact, (probe * (scatter @ probe)).sum(0), atol=2.0e-5, rtol=0.0005
    )
    return scatter


def projection(key, features, y, series, mean, sd, *, axis=None):
    """Whitening for graph activations or cross-scaffold covariance for text."""
    if key not in ("graph", "text"):
        raise ValueError("Expected graph or text.")
    ref, order = sequence(y.shape[0], axis)
    d = len(mean)
    denom = sd + sd.mean() * 0.055 + 1.0e-6
    rng = np.random.default_rng(19426)
    if key == "text":
        scatter = _scatter(features, y, series, order, mean, denom, rng)
    else:
        rng.standard_normal((d, 8))  # Match the sampled covariance rows of both routes.
    size = min(49152, len(ref))
    sample = rng.choice(len(ref), size, replace=False)
    sample = sample[np.argsort(ref[sample], kind="stable")]
    c = np.zeros((d, d), "f")
    for at in range(0, size, 6144):
        h, _ = _unit(features, sample[at : at + 6144], mean, denom, 1.0e-7)
        c += h.T @ h
    c /= float(size)
    c.flat[:: d + 1] += 0.40 * c.diagonal().mean()
    ch = linalg.cholesky(c, lower=True)
    if key == "graph":
        return linalg.solve_triangular(ch.T, np.eye(d, dtype="f"), lower=False)
    center = linalg.solve_triangular(ch, scatter, lower=True)
    b = linalg.solve_triangular(ch, center.T, lower=True)
    value, vectors = linalg.eigh((b + b.T) * 0.5)
    keep = value > 1.0e-5
    if not keep.any():
        raise ValueError("No informative positive cross-fold covariance directions.")
    positive = value[keep][::-1]
    bounded = np.sqrt(positive / (1.0 + positive))
    w = linalg.solve_triangular(ch.T, vectors[:, keep][:, ::-1] * bounded[None, :], lower=False)
    return np.ascontiguousarray(w, dtype="f")


@torch.inference_mode()
def partial(
    query, features, degree, mean, sd, *, device="cpu", axis=None, chunk=768, block=24576
):
    """The earlier molecular route uses partial standardisation and pure cosine similarity."""
    ref, order = sequence(len(degree), axis)
    bounds = ref[order] // block
    tensor = lambda x: torch.as_tensor(x, device=device)
    mu, scale = tensor(mean), tensor(sd)
    denom = (scale + scale.mean() * 0.07 + 1.0e-6) ** 0.5

    def standard(x):
        x = tensor(x)
        z = F.normalize((x - mu) / denom, dim=-1)
        return z * (x != 0).any(1)[:, None]

    q = standard(query)
    windows = {"all": 192, "panel": 64}
    pool = {
        key: (
            torch.full((len(q), k), -2.0, device=device),
            torch.zeros((len(q), k), device=device, dtype=torch.int32),
        )
        for key, k in windows.items()
    }

    def merge(key, section, sim, ids):
        k = windows[key]
        scores, donors = pool[key]
        local, j = sim.topk(min(k, len(ids)), dim=1)
        joined = torch.cat([scores[section], local], dim=1)
        ix = torch.cat([donors[section], ids[j].int()], dim=1)
        value, position = joined.topk(k, dim=1)
        scores[section] = value
        donors[section] = ix.gather(1, position)

    for rows in np.split(order, np.flatnonzero(np.diff(bounds)) + 1):
        points = standard(features(rows))
        missing = points.abs().sum(1) == 0
        all_ids, panel = tensor(rows), tensor(np.flatnonzero(np.asarray(degree)[rows] >= 5))
        for at in range(0, len(q), chunk):
            part = slice(at, at + chunk)
            sim = q[part] @ points.T
            sim[:, missing] = -2.0
            merge("all", part, sim, all_ids)
            if len(panel):
                merge("panel", part, sim.index_select(1, panel), all_ids[panel])
    out = {"valid": (q.abs().sum(1) > 0).cpu().numpy()}
    for key, (scores, donors) in pool.items():
        if scores.min() < -1.01 or not torch.isfinite(scores).all():
            raise ValueError("Insufficient usable embedding rows or invalid activations.")
        out[key] = scores.cpu().numpy()
        out[key + "_i"] = donors.cpu().numpy()
    return out


def evidence(queries, banks, stats, projections, degree, *, axis=None, device="cpu"):
    """Supply partial windows to tree ranking and fine windows to the profile model."""
    _, order = sequence(len(degree), axis)
    coarse, fine = {}, {}
    for name in ("graph", "text"):
        mean, sd = stats[name]
        coarse[name] = partial(
            queries[name], banks[name], degree, mean, sd, axis=axis, device=device
        )
        fine[name] = retrieve(
            queries[name],
            banks[name],
            mean,
            sd,
            projections[name],
            degree,
            device=device,
            sequence=order,
        )
    return coarse, fine
