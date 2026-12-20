"""Score targets by class-conditional retrieval and ligand-vs-assay evidence, regardless of nomination rank."""

from .bridge14 import layout
from .combine import BN
from .combine import BO
from .combine import GN
from .combine import GO
import numpy as np


def extend(d, q, t):
    # Construct candidates in layers so each model receives exactly the same initial order for ties.
    n = len(d[GO])
    off, j = layout(q)
    assert len(off) == n
    a = np.zeros((n, 2637), "i2")
    a[q, t] = 1

    def add(v, token):
        base = a[np.arange(n)[:, None], v]
        qq, kk = np.where(base == 0)
        a[qq, v[qq, kk]] = token

    for v in (d[BO][:, 18:30], d[GO][:, 18:30]):
        add(v, 2)
    for v in BN + GN:
        add(d[v][:, :7], 3)
    iq, it = np.where(a > 1)
    x = np.r_[t, it]
    r = np.r_[q, iq]
    code = np.r_[np.ones(len(t), "i2"), a[iq, it]]
    order = np.argsort(r, kind="stable")
    return r[order].astype("i4"), x[order].astype("i2"), code[order]
