"""Full research features for molecular, historical protein graph and observed-response-aware nomination."""

from ._location import _molecular
from .base15 import K
from .bridge14 import layout
from .learned15 import mcolumns
from .poolview15 import PVIEW
from .space14 import read
import json
import numpy as np

dense = _molecular.dense


def state(z, k, graph):
    f = K.parent / "molecular/dense/dev_graph.npz"
    info = read(K / "mol.npz")
    if graph:
        g = read(f)
        assert np.array_equal(z["t"], g["t"]) and np.array_equal(z["q"], g["q"])
    else:
        g = None
    return info, g


def staticextra(info, g, q, t, i, j, offset):
    a = mcolumns(info["value"][i:j], info["rank"][i:j], layout(q)[0], q)
    if g is not None:
        a.update(dense(g["x"][i:j], t, g["count"]))
    return a


def features(mode):
    lab = read(K / "pool.npz", ["q", "t", "head"])
    q, x = lab["q"], lab["t"]
    graph = "nobio" not in mode
    both = "nomol" not in mode
    cache, geo = state(lab, mode, "dense" in mode)
    g = read(K / "arbitrary_graph.npz") if graph else None
    v = None
    for filename in json.loads((PVIEW / "index.json").read_text()):
        d = read(PVIEW / filename)
        i = int(d["lo"])
        j = int(d["hi"])
        sub = q[i:j] - q[i]
        s = staticextra(cache, geo, sub, x[i:j], i, j, q[i])
        if not both:
            s = {k: f for k, f in s.items() if k.startswith("ligand_")}
        if graph:
            s.update(
                {
                    "graph_" + n: g["x"][i:j, p]
                    for p, n in enumerate(g["names"].tolist())
                }
            )
        terms = d["names"].tolist() + list(s)
        if v is None:
            v = np.empty((len(x), len(terms)), "f")
            nn = terms
            assert len(set(terms)) == len(nn)
        assert nn == terms
        b = d["x"].shape[1]
        v[i:j, :b] = d["x"]
        v[i:j, b:] = np.stack(list(s.values()), axis=1)
        assert np.isfinite(v[i:j]).all()
    return v, nn, lab
