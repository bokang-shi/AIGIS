"""Molecule-only donor summaries for reciprocal validation.

Four 24-ligand windows sample the 96 closest ligands. Two more cover
the 48 closest with at least five recorded targets. All windows come
from the same fixed, filtered reference table.
"""

from __future__ import annotations

import numpy as np

WIDTH = 28


def features(y, score, degree, valid, freq):
    """Return 28 target and 12 witness fields without any query outcomes.

    y has shape [batch, 144, 64], score, degree and valid each [batch,144]
    and freq has shape [batch,64]. Scores must be sorted by decreasing
    similarity within each of the two banks.
    """
    y = np.asarray(y, dtype="f") * valid[:, :, None]
    n = len(y)
    if y.shape != (n, 144, 64) or not (degree[valid] > 0).all():
        raise ValueError("Bad reference")
    witness = np.zeros((n, 144, 12), "f")
    targets = [np.log1p(freq)]
    votes = []
    for start, end, scale in [(0, 96, 0.8), (96, 144, 0.2)]:
        sl = slice(start, end)
        sim = score[:, sl].astype("f")
        d = degree[:, sl].astype("f")
        use = valid[:, sl]
        m = y[:, sl]
        nearest = sim[:, :1].clip(min=0.0)
        pos = np.arange(end - start)[None, :]
        gap = sim - nearest
        width = np.maximum(1.0, m.sum(axis=1))
        maximum = (m * sim[:, :, None]).max(axis=1)
        broad = (m * np.log(d)[:, :, None]).sum(axis=1) / width
        targets.extend([np.log1p(m.sum(1)), maximum, (maximum - nearest), broad])
        for beta, penalty in [(10.0, 0.0), (22.0, 0.45), (48.0, 0.7)]:
            w = use * np.exp(beta * gap) * (d ** (-penalty))
            t = (w[:, :, None] * m).sum(axis=1)
            pivot = t / np.maximum(w.sum(1, keepdims=True), 1.0e-8)
            targets.extend([pivot, np.log1p(40.0 * t)])
            if beta == 22.0:
                votes.append(pivot * scale)
        hits = m.sum(2)
        repeated = (m * (m.sum(1)[:, None, :] - 1.0)).sum(2) / np.maximum(hits, 1.0)
        f = np.stack(
            np.broadcast_arrays(
                3.0 * sim,
                10.0 * gap,
                -np.log1p(pos),
                np.log(d),
                10.0 * (sim - nearest),
                np.log1p(hits),
                hits / d,
                np.log1p(repeated),
                np.minimum(repeated, 4.0),
                d >= 5,
                d >= 10,
                d >= 30,
            ),
            axis=2,
        )
        witness[:, sl, :] = np.where(use[:, :, None], f, 0.0)
    q = sum(votes)
    targets.extend(
        [
            q,
            np.log1p(100.0 * q),
            np.abs(votes[0] - 0.8 * votes[1] / 0.2),
            np.log1p(y.sum(1)),
            np.maximum(targets[2], targets[12]),
            np.log1p(freq) * q,
            np.exp(-np.log1p(freq) * 0.5),
        ]
    )
    x = np.stack(targets, axis=-1).astype("f")
    assert (
        x.shape == (n, 64, WIDTH)
        and np.isfinite(x).all()
        and np.isfinite(witness).all()
    )
    return x, witness, q.astype("f")
