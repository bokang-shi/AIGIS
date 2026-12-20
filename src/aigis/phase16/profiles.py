"""Compare two ordered target lists from predicted chemical and receptor profiles.

The selector sees neither molecule nor protein identifiers. Joins use protein indices,
with no distinction between user-supplied library names or assay identifiers.
"""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import expit, softmax

from .series import TARGETS


def profiles(z):
    ids = z["ids"]

    def emit(t, x):
        g = t >= 0
        rows, _cols = np.nonzero(g)
        p = csr_matrix((x[g], (rows, t[g])), shape=(len(ids), TARGETS))
        p.eliminate_zeros()
        return p

    u, score = z["history_ids"], z["history_logits"]
    if u.shape != (len(ids), 46) or score.shape != (*u.shape, 2):
        raise ValueError("Expected the fitted historical evidence panel")
    raw = z["prior"]
    vals = {
        "assay": emit(ids, expit(z["record"])),
        "response": emit(ids, expit(z["record"]) * expit(z["measured"])),
        "prob": emit(ids, softmax(z["initial"] * 0.88, 1)),
        "score": emit(u, softmax(np.where(u >= 0, score[:, :, 1], -50.0) * 0.88, 1)),
        "historical": emit(u, expit(score[:, :, 0])),
        "chosen": emit(u, np.ones(u.shape, "f")),
    }
    dens = np.sort(-score[:, :32, 1], axis=1)
    shared = {
        "peak": z["dist"].max(1),
        "mean": z["dist"].mean(1),
        "moment": z["dist"].std(1),
        "gap": dens[:, 1] - dens[:, 0],
        "spread": dens[:, 7] - dens[:, 0],
        "strongest": score[:, :, 0].max(1),
        "maxprior": raw.max(1),
        "agreement": score[:, :, 0].argmax(1) == score[:, :, 1].argmax(1),
    }
    # No population or time indicators. Values are molecular quantities only.
    return vals, shared


def graph_table(graph, bank):
    adj, s = graph
    n, r = adj.shape
    valid = adj >= 0
    if (
        r != 48
        or s.shape != adj.shape
        or adj.max() >= n
        or adj.min() < -1
        or not np.isfinite(s).all()
    ):
        raise ValueError("Invalid candidate graph")
    # Padded neighbours never receive votes. Summary quantiles saturate
    # at the most distant available neighbour for a very small series.
    original = np.where(valid, s, -100.0)
    last = s[np.arange(n), np.maximum(valid.sum(1) - 1, 0)]
    s = np.where(valid, s, last[:, None])
    rows, cols = np.where(valid)
    adj = adj.clip(min=0)

    def link(x):
        return csr_matrix((x[rows, cols], (rows, adj[rows, cols])), shape=(n, n))

    weights = softmax(9.0 * original, 1) * valid
    d = {
        "close": s[:, 0],
        "median": s[:, 23],
        "minimum": s[:, -1],
        "sdev": s.std(1),
        "break4": s[:, 0] - s[:, 3],
        "break16": s[:, 0] - s[:, 15],
        "close6": s[:, :6].mean(1),
        "slope4": s[:, 3] - s[:, 15],
    }
    a = link(weights)
    rev = a.T.tocsr()
    mutual = a.multiply(rev)
    d["ret"] = np.asarray(mutual.sum(1)).ravel()
    d["indegree"] = np.asarray(rev.sum(1)).ravel()
    d["eff"] = 1.0 / np.asarray(a.multiply(a).sum(1)).ravel().clip(1.0e-7)
    d["return6"] = ((s[:, :6] >= 0.60) & valid[:, :6]).mean(1)
    d["return24"] = ((s[:, :24] >= 0.51) & valid[:, :24]).mean(1)
    d["incoming"] = np.sum(weights * s[adj, 0], axis=1)
    views = {}
    for k, xb in bank.items():
        if k == "chosen":
            continue
        yc = a @ xb
        views[k] = yc

        def norm(x):
            return np.sqrt(np.asarray(x.multiply(x).sum(1)).ravel().clip(1.0e-6))

        d["agreement_" + k] = np.asarray(yc.multiply(xb).sum(1)).ravel() / (
            norm(xb) * norm(yc)
        )
        d["concentration_" + k] = norm(yc) / np.asarray(yc.sum(1)).ravel().clip(1.0e-6)
    return d, views


def table(first, last, bank, views):
    n = len(first)
    delta = first != last
    j = delta.argmax(1)
    k = np.arange(n)
    v0, v1 = first[k, j], last[k, j]
    co = first[:, :, None] == last[:, None, :]
    same = co.any(2)
    d = {
        "common": same.sum(1),
        "common3": co[:, :3, :3].sum((1, 2)),
        "same": (~delta).sum(1),
        "change": j,
        "old_stays": (last == v0[:, None]).any(1),
        "new_before": (first == v1[:, None]).any(1),
    }
    for s, p in [("self", bank), ("peer", views)]:
        for k, t in p.items():

            def extract(order, t=t):
                v = t[np.arange(n).repeat(10), order.ravel()]
                return np.asarray(v).reshape(n, 10)

            x = extract(first)
            y = extract(last)
            dif = y - x
            d[s + k + "new"] = y[np.arange(n), j]
            d[s + k + "old"] = x[np.arange(n), j]
            d[s + k + "gap"] = dif[np.arange(n), j]
            d[s + k + "discount"] = (dif / np.arange(1, 11)).sum(1)
            d[s + k + "tail"] = dif.sum(1)
    d["changed"] = delta.any(1)
    return d


def comparison_inputs(z, graph, orders):
    """Yield a feature matrix and names for each of six paired decisions."""
    from itertools import combinations

    n = len(z["ids"])
    if (
        orders.shape != (n, 4, 10)
        or orders.min() < 0
        or orders.max() >= TARGETS
        or np.any(np.diff(np.sort(orders, axis=2), axis=2) == 0)
    ):
        raise ValueError("Expected four valid, unique ten-target orders per molecule")
    bank, shared = profiles(z)
    common, views = graph_table(graph, bank)
    for i, j in combinations(range(4), 2):
        extra = table(orders[:, i], orders[:, j], bank, views)
        raw = {**shared, **common, **extra}
        values = np.vstack(list(raw.values())).astype("f").T
        if not np.isfinite(values).all():
            raise ValueError("Non-finite policy features")
        yield (i, j), list(raw), values
