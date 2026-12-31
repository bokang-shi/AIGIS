"""Endpoint and potency contrasts using only earlier observations."""

import pandas as pd
import numpy as np
from ranking import protein


def lookup(z):
    q = pd.Index(z["g"]).get_indexer(z["hist_g"])
    t = z["hist_t"]
    f = q >= 0
    row = q[f]
    g = dict(
        row=row,
        t=t[f],
        y=z["hist_y"][f],
        px=z["hist_strength"][f],
        ep=z["hist_ep"][f],
        age=z["cut"] - z["hist_upper"][f],
        studies=z["hist_count"][f],
    )
    # Query-level robust reference strength. An unknown numeric value is neutral.
    raw = np.nan_to_num(g["px"], nan=6.0).clip(2, 11)
    g["valid"] = np.isfinite(g["px"])
    g["response"] = np.where(g["y"] == 1, np.maximum(0.5, raw - 5.4), np.minimum(-0.5, raw - 6.6)).astype(
        "f"
    )
    g["continuous"] = np.where(g["valid"], raw, 6.0).astype("f")
    return g


def contrasts(z, targets):
    """Separate point estimates, endpoint-specific sign, recency and amount assayed."""
    h = lookup(z)
    j = z["eligible"][targets]
    q = h["row"]
    t = h["t"]
    y = h["y"] == 1
    ptr = np.r_[0, np.bincount(q, minlength=len(j)).cumsum()]
    assert (np.diff(q) >= 0).all() and (np.diff(ptr) > 0).all()
    out = {}
    for name, power in [("seq", 3.0), ("pocket", 3.0), ("esm", 6.0), ("structure", 5.0), ("family", 1.0)]:
        v = protein(name)
        result = np.zeros((len(j), 13, j.shape[1]), "f")
        for i, a in enumerate(j):
            x = slice(ptr[i], ptr[i + 1])
            m = v[t[x]][:, a].toarray().astype("f").clip(0, 1)
            weight = m**power
            pos = y[x][:, None]
            signs = h["response"][x][:, None]
            raw = h["continuous"][x][:, None]
            observed = h["valid"][x][:, None]
            trend = np.exp(-0.35 * h["age"][x][:, None])
            conf = np.minimum(2.0, np.log1p(h["studies"][x][:, None]) + 0.31)
            ep = h["ep"][x][:, None]
            num = weight.sum(0)
            expected = np.clip(signs, -3.5, 3.5)
            vote = weight * expected
            strongest = vote.max(0)
            against = np.minimum(0.0, vote.min(0))
            result[i] = np.stack(
                [
                    strongest,
                    against,
                    strongest + against,
                    vote.sum(0) / (0.02 + num),
                    (vote * trend).sum(0) / (0.02 + num),
                    (vote * conf).sum(0) / (0.02 + num),
                    (vote * (ep < 2)).sum(0) / (0.02 + num),
                    (vote * (ep == 2)).sum(0) / (0.02 + num),
                    (weight * (raw >= 8.0) * observed).sum(0) / (0.02 + num),
                    (weight * (raw <= 5.0) * observed).sum(0) / (0.02 + num),
                    ((raw - raw.mean()) * weight * observed).sum(0) / (0.02 + num),
                    np.log1p(num),
                    (weight * pos).sum(0) / (0.02 + num),
                ]
            )
        for i, term in enumerate(
            "high low balance mean recent conf affinity assay potent bottom centered amount fraction".split()
        ):
            out["x_" + name + "_" + term] = result[:, i]
    return out
