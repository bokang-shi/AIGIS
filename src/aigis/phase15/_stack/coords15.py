"""Independent of labels: select development extensions and public query candidates."""

from ._location import _biology
from .bridge14 import roles
from .combine import GO
from .space14 import ax
from .special15 import extend
import numpy as np

newnominate = _biology.newnominate

compressed = _biology.compressed


def persist(p, **values):
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        raise FileExistsError(p)
    temp = p.with_suffix(".building")
    with temp.open("xb") as output:
        np.savez_compressed(output, **values)
    temp.rename(p)


def add(q, t, head, ids, code, filter=False):
    n = len(ids)
    qq = np.arange(n)[:, None]
    a = np.zeros((n, 2637), "?")
    a[q, t] = True
    ok = (~a[qq, ids]) & (ids >= 0) & ax.both.to_numpy()[ids]
    q2, j = np.where(ok)
    t2 = ids[q2, j]
    order = np.argsort(np.r_[q, q2], kind="stable")
    return (
        np.r_[q, q2][order].astype("i4"),
        np.r_[t, t2][order].astype("i2"),
        np.r_[head, np.full(len(q2), code, "u1")][order].astype("u1"),
    )


def extra(q, t, h, mol, sp):
    q, t, h = add(q, t, h, mol, 6)
    q, t, h = add(q, t, h, sp[:, :8], 7)
    assert np.bincount(q).max() < 160
    return q, t, h


def sparsefeat(raw, q, t):
    d = raw["t"]
    n = len(raw["W"])
    off = np.r_[0, np.cumsum(np.bincount(q, minlength=n))]
    back = np.full(2637, -1, "i2")
    back[d] = np.arange(len(d))
    out = {}
    for j in range(0, n, 512):
        sl = slice(j, min(n, j + 512))
        feat = newnominate(raw, sl)
        ix = slice(off[j], off[sl.stop])
        qq = q[ix] - j
        tt = back[t[ix]]
        a = {}
        for key, v in feat.items():
            a[key] = v
            if key in ["mix", "level"]:
                a[key + "Rel"] = v - v.max(1, keepdims=True)
        for tag in ["W", "C", "P23", "B"]:
            a[tag + "0"] = raw[tag][sl, :, 0]
            a[tag + "1"] = raw[tag][sl, :, 1]
            if tag != "B":
                a[tag + "Neg"] = raw["-" + tag][sl, :, 0]
        for key, v in a.items():
            if key not in out:
                out[key] = np.zeros(len(t), "f")
            out[key][ix] = v[qq, tt] * (tt >= 0)
    return out


def propose(g, sp, m, mol, raw):
    n = len(m[GO])
    r, s, d = roles(m)
    del d
    r, s, h = extend(m, r, s)
    r, s, h = add(r, s, h, g.predict(m)["ids"], 4)
    ids, _ = compressed(raw, r, s)
    r, s, h = add(r, s, h, ids, 5)
    extraid = []
    for i in range(0, n, 448):
        j = min(n, i + 448)
        sl = slice(*np.searchsorted(r, [i, j]))
        a = sp.predict(raw, slice(i, j), r[sl] - i, s[sl])
        extraid.append(a["ids"])
    return extra(r, s, h, mol, np.concatenate(extraid))
