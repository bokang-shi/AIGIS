"""From the same historical drug evidence, separate co-observation, positive overlap and response."""

from .broadbank import PUB
from .broadbank import T
from .broadbank import table0
from .datafiles import X
from .portbank import read0
from functools import lru_cache
import numpy as np
import pandas as pd


@lru_cache(None)
def meta():
    z = table0()
    d = pd.read_table(X / "17628968/TARGETCLASSIFICATION_2nd.txt", na_filter=False)
    d = d.set_index("CHEMBL_ID").loc[z["ids"]].reset_index()
    assert len(d) == T and d.CHEMBL_ID.is_unique
    return d


@lru_cache(1)
def resources(era):
    x = read0(PUB / era / "links.npz")
    mat = np.zeros(T * T, "i4")
    edge = x.pop("e")
    mat[edge] = np.arange(len(edge), dtype="i4") + 1
    rel = np.pad(x.pop("features"), ((1, 0), (0, 0)))
    info = meta()

    def group(column):
        return pd.factorize(info[column])[0].astype("i4")

    return x, mat.reshape(T, T), rel, group("CLASS"), group("ORGANISM"), group("TYPE")


def transfer(era, ix, hints):
    x, edge, links, group, org, kind = resources(era)
    n, k = ix.shape
    out = {}
    recipient = ix[:, :, None]
    for mode, (donors, weights) in hints.items():
        dy = donors[:, None, :]
        same = recipient == dy
        valid = ~same
        coef = weights[:, None, :] * valid
        total = coef.sum(2)
        out[mode + "_other"] = total
        imp = coef / (total[:, :, None] + 0.005)
        idx = edge[dy, recipient]
        rel = links[idx]
        for j, m in enumerate(
            ["activity", "observed", "excess", "switch", "propensity", "confidence"]
        ):
            v = rel[:, :, :, j]
            out[mode + "_" + m] = (imp * v).sum(2)
            if j <= 3:
                out[mode + "_peak_" + m] = (imp * v).max(2)
            if j == 3 or j == 2:
                out[mode + "_min_" + m] = (imp * v).min(2)
        for nm, typ in [("class", group), ("organism", org), ("type", kind)]:
            out[mode + "_" + nm] = np.sum((typ[dy] == typ[recipient]) * imp, 2)
    return out
