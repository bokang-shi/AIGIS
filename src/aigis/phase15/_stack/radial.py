"""Molecular radial evidence for arbitrary q,t rows. Pure NumPy, no experiment dependencies."""

import numpy as np


def split_field(v, counts):
    # All shape (pairs,2,3); axis 1 is positive vs weak.
    h = np.log1p(counts.sum(1, dtype="f"))
    lo = np.logaddexp(v[:, :, 1], (h - 15.08)[:, None])
    hi = np.logaddexp(v[:, :, 2], (h - 29.16)[:, None])
    a = hi[:, 0] - lo[:, 0]
    d = np.logaddexp(hi[:, 0], hi[:, 1]) - np.logaddexp(lo[:, 0], lo[:, 1])
    ps = hi[:, 0] - np.logaddexp(hi[:, 0], hi[:, 1])
    gap = hi[:, 0] - hi[:, 1]
    corr = 0.42 * (
        np.log1p(counts[:, 0].astype("f")) - np.log1p(counts[:, 1].astype("f"))
    )
    valid = (counts[:, 0] > 0) & (counts[:, 1] > 0)
    return dict(
        A=a,
        D=d,
        S=a - d,
        Q=ps,
        F=np.where(valid, -np.logaddexp(0.0, corr - gap), -0.69314718),
        X=v[:, 0, 0] * 16.0,
        M=hi[:, 0] - 0.48 * np.log1p(counts[:, 0].astype("f")),
        R=np.where(valid, gap - corr, 0.0).clip(-5.0, 5.0),
        Z=h,
        V=np.where(valid, v[:, 0, 0] - v[:, 1, 0], 0.0) * 16.0,
    )


def components(cp, w, cc, wc, q, t, prob, fields=None, begin_w_early=None):
    """cc has shape (4,2637); wc is (2,2637) all, or (2,2,2637) for development.
    prob is the nquery x 3 source-model probability (patent, article, broad) from softmax with unit temperature.
    q,t are unshifted query and protein indices for the given chunk. No query labels required.
    """
    c = np.stack(
        [
            np.maximum(cp[:, :2, 0], cp[:, 2:, 0]),
            np.logaddexp(cp[:, :2, 1], cp[:, 2:, 1]),
            np.logaddexp(cp[:, :2, 2], cp[:, 2:, 2]),
        ],
        2,
    )
    nc = (cc[:2] + cc[2:]).T[t]
    nw = (
        wc.T[t]
        if begin_w_early is None
        else wc[(q >= begin_w_early).astype("i4"), :, t]
    )
    a, b = split_field(c, nc), split_field(w, nw)
    p = prob[q]
    g = p[:, 0] + 0.68 * p[:, 1]
    u = 0.75
    out = {}
    for k in fields or ["A", "D", "S", "Q", "F", "M", "X", "R", "V", "Z"]:
        v = u * a[k] + (1.0 - u) * b[k]
        out[k] = v
        out["g" + k] = g * v
        out["h" + k] = g * g * v
        out["c" + k] = g * a[k]
        out["w" + k] = g * b[k]
    return out


def radial(cp, w, cc, wc, q, t, prob, names, begin_w_early=None, chunk=65536):
    result = {k: np.empty(len(q), "f") for k in names}
    for start in range(0, len(q), chunk):
        sl = slice(start, start + chunk)
        item = components(
            cp[sl],
            w[sl],
            cc,
            wc,
            q[sl],
            t[sl],
            prob,
            {k[-1] for k in names},
            begin_w_early,
        )
        for k in names:
            result[k][sl] = item[k]
    return result
