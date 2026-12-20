"""Apply the historical ligand-only conditional baseline to rare-target evidence."""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix

from ._graph import family, structural
from ._resources import N, TAGS, fitted, read
from ._retrieval import fingerprints, popcounts
from ._sparse import bins, send


def moments(five):
    v = np.log1p(popcounts(fingerprints(five)))
    return np.column_stack([v, v * v, v.mean(1) ** 2, v.std(1)])


def _normalize(x, count):
    z = np.zeros_like(x)
    for j in bins(count, 30):
        v = x[:, j]
        z[:, j] = (v - v.mean(1, keepdims=True)) / v.std(1, keepdims=True).clip(0.018)
    return z.clip(-3.0, 10.0)


def _kernel(root, targets):
    # Unlike the first graph stage, its normalisation is restricted to sparse recipients.
    graph = structural(root, targets)
    w = family(graph)
    np.fill_diagonal(w, 0.0)
    w = w * w
    z = w / (1.5 + w.sum(0, keepdims=True)) ** 0.48 + 0.08 * graph["homo"]
    if np.any(np.diag(z)):
        raise ValueError("Self links are forbidden in the calibration kernel.")
    return np.ascontiguousarray(z, dtype="f")


class SparseCalibration:
    """Use the stored 3,072-anchor regression and sparse 32-neighbour residual."""

    def __init__(self, root, era="all"):
        if era not in TAGS:
            raise ValueError("Unknown W reference horizon.")
        c = self.cfg = read(fitted(root) / f"anchor_{TAGS[era]}.npz")
        self.t = c["t"]
        n = len(self.t)
        self.back = np.full(N, -1, "i2")
        self.back[self.t] = np.arange(n)
        self.K = _kernel(root, self.t)
        if not (
            np.all((c["sel"] >= 0) & (c["sel"] < n)) and c["sel"].shape == c["v"].shape
        ):
            raise ValueError("Invalid fitted calibration neighbourhood.")
        self.coef = csr_matrix(
            (c["v"].ravel(), c["sel"].ravel(), np.arange(0, n + 1) * c["sel"].shape[1]),
            shape=(n, n),
        )
        self.coef.sort_indices()

    def calibrated(self, chemical, raw, key):
        c = self.cfg
        good = (c["cn"] if key == "weak" else c["cp"]) > 0
        x = raw[:, good]
        a = np.column_stack([chemical, x.mean(1), x.std(1)])
        cov = np.column_stack(
            [np.ones(len(x), "f"), (a - c[key + "_avg"]) / c[key + "_mag"]]
        )
        expected = cov @ c[key + "_beta"]
        return ((raw - expected) / c[key + "_scale"]).clip(-5.0, 13.0)

    def signals(self, positive, weak, five):
        c = self.cfg["cp"]
        x = moments(five)
        hi, mol = positive[:, :, 0], positive[:, :, 2]
        m = 0.76 * hi + 0.10 * positive[:, :, 1] + 0.14 * mol
        z, zmax, zm = (_normalize(v, c) for v in (m, hi, mol))
        op = 0.56 * (0.60 * z + 0.30 * zmax + 0.10 * zm) + 0.27 * z + 0.17 * zmax
        r = self.calibrated(x, m, "mix")
        residual = (r - self.coef.dot(r.T).T) / self.cfg["scale0"]
        avg = 0.55 * r + 0.25 * self.calibrated(x, hi, "hi") + 0.2 * residual
        neg = self.calibrated(x, weak, "weak")
        clear = avg - 0.33 * np.clip(neg - r, 0.0, 3.0)
        chem = 0.46 * op + 0.54 * clear
        protein = send(self.K, chem)
        score = chem + 1.3 * protein
        return dict(
            ac_op=op,
            ac_innov=residual,
            ac_weak=neg,
            ac_chem=chem,
            ac_protein=protein,
            ac_score=score,
            ac_relative=score - score.max(1, keepdims=True),
        )

    def predict(self, raw, five, q, t):
        """Return seven ordered channels, with zeros outside the sparse target set."""
        for name, key in (("t", "t"), ("cp", "W_support"), ("cn", "-W_support")):
            if not np.array_equal(self.cfg[name], raw[key]):
                raise ValueError(f"Sparse calibration reference mismatch for {key}.")
        if len(raw["W"]) != len(five) or len(raw["-W"]) != len(five):
            raise ValueError("Molecule and sparse evidence rows disagree.")
        if (
            q.shape != t.shape
            or q.ndim != 1
            or np.any((q < 0) | (q >= len(five)))
            or np.any((t < 0) | (t >= N))
        ):
            raise ValueError("Invalid candidate layout.")
        result = {}
        local = self.back[t]
        for i in range(0, len(five), 256):
            sl = slice(i, i + 256)
            signals = self.signals(raw["W"][sl], raw["-W"][sl, :, 0], five[sl])
            ok = (q >= i) & (q < i + 256) & (local >= 0)
            r, c = q[ok] - i, local[ok]
            for key, value in signals.items():
                if key not in result:
                    result[key] = np.zeros(len(q), "f")
                result[key][ok] = value[r, c]
        return result
