"""Count-conditioned sparse chemistry and graph proposals in the Phase XV order."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from ._resources import N


def choose(x, k):
    row = np.arange(len(x))[:, None]
    pos = np.argpartition(-x, k - 1, axis=1)[:, :k]
    return pos[row, np.argsort(-x[row, pos], axis=1, kind="stable")]


def newnominate(raw, sl):
    """Nine chemical fields used in the initial 14 sparse proposals."""
    best = np.zeros_like(raw["W"][sl, :, 0])
    alt, ec, adj, contrast, chem, dense, pen, low = (best.copy() for _ in range(8))
    for key in ("W", "C", "P23", "B"):
        v = raw[key][sl]
        count = raw[key + "_support"].astype("f")
        x, y, s = v[:, :, 0], v[:, :, 1], v[:, :, 2]
        best = np.maximum(best, x)
        alt = np.maximum(alt, x + 0.22 * (np.where(y > 0, y, x - 0.15) - x))
        ec = np.maximum(ec, s)
        adj = np.maximum(adj, x - 0.022 * np.log(1 + count))
        if key == "B":
            continue
        w = raw["-" + key][sl, :, 0]
        matched = (w > 0) & (x > 0)
        bonus = np.clip(x - w, -0.28, 0.20) * matched
        adjust = np.log((1 + count) / (1 + raw["-" + key + "_support"])).astype("f")
        b = np.clip(x - w - 0.028 * adjust, -0.28, 0.2) * matched
        pen = np.maximum(pen, w)
        contrast = np.maximum(contrast, x + 0.36 * b)
        low = np.maximum(low, x + 0.35 * b - 0.018 * np.log(1 + count))
        dense = np.maximum(dense, x + 0.15 * (y - x) + 0.16 * bonus)
        if key in ("C", "P23"):
            chem = np.maximum(chem, x + 0.20 * bonus)
    mix = 0.28 * best + 0.14 * alt + 0.26 * contrast + 0.1 * ec + 0.1 * adj + 0.12 * low
    return dict(
        mix=mix,
        level=best,
        reliable=dense,
        select=low,
        peak=contrast,
        weak=pen,
        pub=chem,
        specific=adj,
        morgan=ec,
    )


def compressed(raw, q, t, i0=0, k=14):
    """Return new global target IDs and fields on the old-then-new candidate layout."""
    # i0 preserves the original batch-offset call signature. All coordinates here are local.
    del i0
    target = raw["t"]
    n = len(raw["W"])
    if q.shape != t.shape or q.ndim != 1 or np.any(np.diff(q) < 0):
        raise ValueError("Candidates must be sorted by local query row.")
    if np.any((q < 0) | (q >= n)) or np.any((t < 0) | (t >= N)):
        raise ValueError("Invalid sparse candidate coordinates.")
    off = np.r_[0, np.cumsum(np.bincount(q, minlength=n))]
    back = np.full(N, -1, "i2")
    back[target] = np.arange(len(target))
    votes, keep, fields = [], [], defaultdict(list)
    for i in range(0, n, 512):
        sl = slice(i, min(n, i + 512))
        feat = newnominate(raw, sl)
        ix = slice(off[i], off[sl.stop])
        bq, bt = q[ix] - i, back[t[ix]]
        pool = np.stack(
            [choose(v, 20) for name, v in feat.items() if name != "weak"], axis=2
        )
        score = feat["mix"].copy()
        score -= 0.40
        rows = np.arange(len(score))[:, None, None]
        np.add.at(score, (rows, pool), 0.055 / (np.arange(1, 21)[None, :, None] + 0.35))
        ok = bt >= 0
        score[bq[ok], bt[ok]] = -20.0
        ext = choose(score, k)
        keep.append(target[ext])

        def append(key, values):
            old = values[bq, bt.clip(0)] * (bt >= 0)
            extra = values[np.arange(len(ext))[:, None], ext]
            fields[key].append(np.r_[old, extra.ravel()].astype("f"))

        for key, value in feat.items():
            append(key, value)
            append(key + "Rel", value - value.max(1, keepdims=True))
        for key in ("W", "C", "P23", "B"):
            s = raw[key][sl]
            append(key + "0", s[:, :, 0])
            append(key + "1", s[:, :, 1])
            if key != "B":
                append(key + "Neg", raw["-" + key][sl, :, 0])
        votes.append(
            np.r_[
                np.arange(ix.start, ix.stop), len(q) + i * k + np.arange(len(ext) * k)
            ]
        )
    order = np.argsort(np.concatenate(votes))
    return np.concatenate(keep), {
        name: np.concatenate(v)[order] for name, v in fields.items()
    }


def bins(support, minimum):
    ids = np.flatnonzero(support > 0)
    order = ids[np.argsort(support[ids], kind="stable")]
    cutoff = np.searchsorted(support[order], [2, 4, 8, 16, 32, 64, 128])
    bounds = np.unique(np.r_[0, cutoff, len(order)])
    if len(bounds) > 2 and bounds[-1] - bounds[-2] < minimum:
        bounds = np.delete(bounds, -2)
    for start, end in zip(bounds[:-1], bounds[1:]):
        yield order[start:end]


def _conditional(raw, sl):
    shape = (len(raw["W"][sl]), len(raw["t"]))
    names = "peak gain votes weakgain weakpeak gap atom view cleared level banks simple"
    f = {name: np.zeros(shape, "f") for name in names.split()}
    for key in ("W", "C", "P23", "B", "-W", "-C", "-P23"):
        v = raw[key][sl]
        support = np.asarray(raw[key + "_support"])
        active = not key.startswith("-")
        base = v[:, :, 0]
        if active:
            z = 0.76 * base + 0.10 * v[:, :, 1] + 0.14 * v[:, :, 2]
            np.maximum(f["peak"], z, out=f["peak"])
            np.maximum(f["simple"], base, out=f["simple"])
            f["banks"] += (support > 0)[None, :]
        else:
            z = base
            np.maximum(f["weakpeak"], base, out=f["weakpeak"])
        for who in bins(support, 32):

            def stand(values):
                s = values[:, who]
                return (
                    (s - s.mean(1, keepdims=True)) / s.std(1, keepdims=True).clip(0.018)
                ).clip(0.0, 9.0)

            r = stand(z)
            if active:
                level = stand(base)
                morgan = stand(v[:, :, 2])
                f["gain"][:, who] = np.maximum(f["gain"][:, who], r)
                f["votes"][:, who] += (r - 1.1).clip(0.0, 2.5)
                f["atom"][:, who] = np.maximum(f["atom"][:, who], morgan)
                f["level"][:, who] = np.maximum(f["level"][:, who], level)
                f["view"][:, who] = np.maximum(
                    f["view"][:, who], 0.60 * r + 0.30 * level + 0.10 * morgan
                )
                if key != "B":
                    w = raw["-" + key][sl][:, who, 0]
                    rival = np.where(w > 0, np.maximum(0.0, w - base[:, who]), 0.0)
                    f["cleared"][:, who] = np.maximum(
                        f["cleared"][:, who], r - 4.0 * rival
                    )
            else:
                f["weakgain"][:, who] = np.maximum(f["weakgain"][:, who], r)
    f["gap"] = f["weakgain"] - f["gain"]
    f["chem"] = (
        f["gain"]
        + 0.14 * f["votes"]
        + 4.0 * f["peak"]
        - 0.38 * f["gap"].clip(0, 3)
        - 3.0 * (f["weakpeak"] - f["peak"]).clip(0, 0.3)
    )
    f["opportunity"] = (
        0.56 * f["view"]
        + 0.27 * f["gain"]
        + 0.17 * f["level"]
        - 0.34 * np.log(f["banks"].clip(1))
    )
    return f


def send(kernel, x, centre=2.0):
    """Normalise donation across possible recipients before applying donor rank decay."""
    chosen = choose(x, 10)
    weights = np.arange(1, 11, dtype="f") ** -1.44
    weights /= weights.sum()
    prior = np.exp((0.69 * (x - centre)).clip(-1.5, 4.5)) + 0.3
    z = kernel[chosen] * prior[:, None, :]
    z /= z.sum(2, keepdims=True) + 0.27
    return np.log1p(40 * (z * weights[None, :, None]).sum(1))


class SparseNominator:
    """Second sparse nomination stage. Fusion admits the first eight after overlap checks."""

    def __init__(self, g, t):
        self.t = np.asarray(t, "i2")
        if self.t.ndim != 1 or np.any((self.t < 0) | (self.t >= N)) or len(self.t) < 20:
            raise ValueError("The sparse bank must contain at least 20 valid targets.")
        self.rev = np.full(N, -1, "i4")
        self.rev[self.t] = np.arange(len(self.t))
        ix = g.reverse[self.t]
        if np.any(ix < 0) or len(np.unique(ix)) != len(ix):
            raise ValueError(
                "Sparse targets must be unique and in the shared universe."
            )
        self.kernel = np.ascontiguousarray(
            (g.links["specific"] + 0.08 * g.links["homo"])[np.ix_(ix, ix)]
        )
        if np.any(np.diag(self.kernel)):
            raise ValueError("Self links are forbidden for sparse nominations.")

    def fields(self, raw, sl):
        if not np.array_equal(self.t, raw["t"]):
            raise ValueError("Unexpected sparse target order.")
        f = _conditional(raw, sl)
        f["chem_protein"] = send(self.kernel, f["chem"], 3.0)
        f["opportunity_protein"] = send(self.kernel, f["opportunity"])
        f["pool"] = f["chem"] + 2 * f["chem_protein"]
        f["conditional"] = f["opportunity"] + 1.35 * f["opportunity_protein"]
        return f

    def predict(self, raw, sl, q, t, slots=20):
        if not 1 <= slots <= 20:
            raise ValueError("The sparse stage reserves 1 to 20 nominees.")
        z = self.fields(raw, sl)
        names = sorted(z)
        n = len(z["pool"])
        rows = np.arange(n)[:, None]
        if len(q) != len(t) or np.any((q < 0) | (q >= n)) or np.any((t < 0) | (t >= N)):
            raise ValueError(
                "Use local query rows and global target indices for previous nominees."
            )
        key = self.rev[t]
        valid = key >= 0
        skip = q[valid], key[valid]
        use = []
        for name, budget in (("conditional", 12), ("peak", 8)):
            score = z[name].copy()
            score[skip] = -np.inf
            ranked = choose(score, 20)
            if use:
                repeated = (ranked[:, :, None] == np.column_stack(use)[:, None, :]).any(
                    axis=2
                )
                rank = np.argsort(repeated, axis=1, kind="stable")[:, :budget]
                ranked = ranked[rows, rank]
            use.append(ranked[:, :budget])
        ix = np.column_stack(use)[:, :slots]
        x = np.stack([z[name][rows, ix] for name in names], 2)
        extra = np.zeros((len(t), len(names)), "f")
        for j, name in enumerate(names):
            extra[valid, j] = z[name][skip]
        return dict(ids=self.t[ix], names=names, x=x, features=extra)
