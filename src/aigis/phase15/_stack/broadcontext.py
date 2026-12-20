"""Characterise the donors rather than treating every vote equally."""

from .broadbank import SPLIT
from .broadbank import T
from .broadbank import both
from .broadbank import table0
from functools import lru_cache
import numpy as np


@lru_cache(None)
def profile(era):
    a, b = both(era)
    ref = np.load(SPLIT)[era]
    d = table0()
    recent = d["y1"][ref].astype("i4")
    present = recent > 0
    # Use the last reasonably represented publication year as the time origin.
    cut = int(np.quantile(recent[present], 0.995))
    age = np.where(present, np.maximum(0, cut - recent), 20)
    one = np.diff(a.indptr).astype("f")
    obs = one + np.diff(b.indptr)
    total = np.asarray(a.sum(0)).ravel()

    def agg(v):
        return np.asarray(a.T @ np.asarray(v, "f")).ravel() / (2.0 + total)

    recent0 = agg(np.exp(-0.35 * age))
    tr = dict(
        uni=agg(one == 1),
        promis=agg(one >= 10),
        sum_mass=agg(1 / one),
        rescued=agg(obs > one),
        broad_panel=agg(obs >= 10),
        compact=agg((one == 1) & (obs >= 2)),
        recent=recent0,
        trend=recent0 - agg(np.exp(-0.07 * age)),
        last=agg(age <= 1),
        characterised=agg(present),
    )
    return tr, age, one, obs


def more(era, idx, pair, s, r, g, w, net, local):
    tr, age, one, obs = profile(era)
    n, k = idx.shape
    # Keep all donor proteins for estimating the compatibility of the other proteins.
    row = s // T
    parent = pair["index"][row, r]
    score = net.ravel()[s]
    mass = local.ravel()[s]
    block = row * 192 + r

    def remainder(y):
        tot = np.bincount(block, y, minlength=n * 192)
        return (tot[block] - y).clip(0).astype("f")

    near = remainder(score)
    localrest = remainder(mass)
    m = np.full(n * T, -1, "i4")
    m[(np.arange(n) * T)[:, None] + idx] = np.arange(n * k).reshape(n, k)
    c = m[s]
    keep = c >= 0
    q = c[keep].astype("i8")
    age = age[parent[keep]]
    ne = near[keep]
    la = localrest[keep]
    pos = one[parent[keep]]
    panel = obs[parent[keep]]
    sim = g[keep]
    wg = np.exp(18 * w[keep])
    weight = wg / pos

    def total(y):
        return np.bincount(q, y, minlength=n * k).reshape(n, k).astype("f")

    def best(y):
        u = np.zeros(n * k, "f")
        np.maximum.at(u, q, y)
        return u.reshape(n, k)

    res = {"era_" + key: v[idx] for key, v in tr.items()}
    z = total(weight)
    v = total(wg)
    res.update(
        {
            "support_mass": z,
            "support_remainder": z - best(weight),
            "support_corrob": total(weight * ne) / (z + 0.002),
            "support_linked": best(sim * np.sqrt(ne)),
            "support_trajectory": total(weight * la) / (z + 0.002),
            "support_contrast": total(wg * (ne - la)) / (v + 0.002),
            "scope_unique": total(wg * (pos == 1)) / (v + 0.002),
            "scope_probes": best(sim * (pos == 1)),
            "scope_panel": total(wg * (panel >= 10)) / (v + 0.002),
            "scope_conf": best(sim * ((pos == 1) & (panel >= 2))),
            "scope_dose": total(weight * pos / panel) / (z + 0.002),
            "scope_eff": z / (v + 0.002),
            "era_support": total(weight * np.exp(-0.35 * age)) / (z + 0.002),
            "era_best": best(sim * np.exp(-0.085 * age)),
            "era_match": best(sim * (age <= 3)),
            "era_old": best(sim * (age >= 8)),
        }
    )
    return res
