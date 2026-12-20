"""Build the 290,706 additional neural/conditional nominees, plus true prior-adjusted rare-target competition."""

from .base15 import K
from .space14 import read
import numpy as np

EX = K / "more"


def layout_extend():
    a, b = [read(K / f, ["q", "t", "head"]) for f in ["pool.npz", "dev_extra.npz"]]
    lab = {}
    for k in a:
        u = np.r_[a[k], b[k]]
        if k == "q":
            ord = np.argsort(u, kind="stable")
        lab[k] = u[ord]
    return lab


def rare_design(sp, raw, q, t):
    n = len(raw["W"])
    tot = np.r_[0, np.cumsum(np.bincount(q, minlength=n))]
    h = sp.rev[t]
    G = None
    for i in range(0, n, 448):
        j = min(n, i + 448)
        p = slice(tot[i], tot[j])
        f = sp.fields(raw, slice(i, j))
        names = sorted(f)
        if G is None:
            G = np.zeros((len(q), len(names)), "f")
        ok = h[p] >= 0
        aa = q[p][ok] - i
        ix = h[p][ok]
        for k, key in enumerate(names):
            G[p, k][ok] = f[key][aa, ix]
    return names, G
