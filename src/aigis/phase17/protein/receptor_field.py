"""Read a trained donor field for previously unlabelled receptors.

Only the donor count arrays are training evidence. Columns of each link view are
the same ordered donor list. Rows can be any new proteins, including a single one.
"""

from __future__ import annotations

import numpy as np
import torch

VIEWS = ("seq", "esm", "family", "mf", "physical", "pathway")


def _views(links):
    rows = [np.asarray(links[k], dtype=np.float32) for k in VIEWS]
    if any(
        x.ndim != 2 or x.shape != rows[0].shape or not np.isfinite(x).all()
        for x in rows
    ):
        raise ValueError(
            "Expected finite [new proteins, donors] arrays with a shared shape"
        )
    return rows


def receptor_neighbours(links, count, positive, negative, k=48):
    """Propose donors from sequence, function and domain matches, then describe each link."""
    s, e, f, m, a, g = _views(links)
    n = s.shape[1]
    weight, active, weak = (
        np.asarray(h, dtype="f") for h in (count, positive, negative)
    )
    if any(
        v.shape != (n,) or np.any(v < 0) or not np.isfinite(v).all()
        for v in (weight, active, weak)
    ):
        raise ValueError("Donor evidence must have one nonnegative entry per column")
    k = min(n, k)
    if k < 1:
        raise ValueError("At least one proposed donor is required")
    mask = (s < 0.8) & (weight[None, :] > 0)
    combined = 13 * s + 7 * e + 3 * f + 1.75 * m
    strength = np.maximum.reduce(
        [11 * e, 26 * s, combined, 6 * f + 3 * m + 4 * a + 2 * g]
    )
    col = np.argpartition(-np.where(mask, strength, -1.0e8), k - 1, axis=1)[:, :k]
    s, e, f, m, a, g, valid = (
        np.take_along_axis(x, col, axis=1) for x in (s, e, f, m, a, g, mask)
    )
    d = weight[col]
    features = np.stack(
        [
            s * 5,
            np.sqrt(s.clip(0.0)) * 3,
            e * 3,
            f * 3,
            m * 4,
            a * 3,
            g * 3,
            s * f * 10,
            e * f * 4,
            np.log1p(d) / 4.0,
            np.sqrt(d / (d + 8.0)),
            np.log((d + 1) / (d + 12)) * 0.5,
            (active[col] + 0.1) / (d + 0.2),
            np.minimum(weak, active)[col] / (d + 1.0),
        ],
        axis=-1,
    ).astype("f")
    prior = (
        12 * s + 4 * e + 1.5 * f + m + 0.5 * np.log((d + 0.1) / (d + 12.1))
    ).astype("f")
    return features, prior, valid, col


@torch.no_grad()
def induced_weights(field, links, count, positive, negative):
    """Compute ranked donor evidence with attenuation for uncertain recipients."""
    x, s, valid, idx = receptor_neighbours(links, count, positive, negative)
    device = next(field.parameters()).device
    alpha, confidence, response = field(
        *(torch.from_numpy(t).to(device) for t in (x, s, valid))
    )
    p = np.zeros(np.asarray(links["seq"]).shape, dtype="f")
    np.put_along_axis(p, idx, alpha.cpu().numpy(), axis=1)
    return p * confidence.cpu().numpy()[:, None], response.cpu().numpy()


def fixed_weights(links, counts, method="relation", k=20):
    """The static sequence and multi-view controls use the same donor ordering."""
    seq, esm, fam, mf, _, _ = _views(links)
    if method == "sequence":
        values = 28 * seq
    elif method == "relation":
        values = 9 * esm + 4 * fam + 10 * seq + 1.75 * mf
    else:
        raise ValueError(method)
    n = np.asarray(counts, dtype=float)
    if n.shape != (values.shape[1],) or not len(n) or np.any(n <= 0):
        raise ValueError("Missing donor support")
    k = min(k, len(n))
    if k < 1:
        raise ValueError("Expected a positive neighbour count")
    idx = np.argpartition(-values, k - 1, axis=1)[:, :k]
    z = np.take_along_axis(
        values + 0.5 * np.log((n + 0.01) / (n + 12.01))[None, :], idx, axis=1
    )
    z = np.exp(z - z.max(axis=1, keepdims=True))
    out = np.zeros_like(values)
    np.put_along_axis(out, idx, z / z.sum(1, keepdims=True), axis=1)
    return out


def projected_inputs(embedding, center, scale):
    """Standardize the two raw chemical projection blocks using training moments only."""
    x = np.asarray(embedding, dtype="f")
    if x.ndim != 2 or x.shape[1] != 384:
        raise ValueError("Expected 256 graph and 128 language features")
    if not np.isfinite(x).all() or np.any(np.asarray(scale) <= 0):
        raise ValueError("Invalid molecular inputs")
    z = (x - np.asarray(center, "f")) / np.asarray(scale, "f")
    for sl, amplitude in [(slice(0, 256), 16.0), (slice(256, None), 11.3137)]:
        v = z[:, sl]
        v[:] = (
            amplitude
            * (v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1.0e-8))
            * np.any(x[:, sl] != 0, axis=1)[:, None]
        )
    return z


def rank_scores(query_codes, donor_codes, weights):
    """Score every submitted pair. Larger values indicate more plausible recorded targets."""
    q = np.asarray(query_codes, dtype="f")
    d = np.asarray(donor_codes, dtype="f")
    w = np.asarray(weights, dtype="f")
    if (
        q.ndim != 2
        or d.ndim != 2
        or w.ndim != 2
        or q.shape[1] != d.shape[1]
        or w.shape[1] != len(d)
    ):
        raise ValueError("Incompatible embedding or support dimensions")
    return q @ (w @ d).T
