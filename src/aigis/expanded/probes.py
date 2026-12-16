"""Select contrasting kinase assays using identity at jointly observed pocket sites."""

import numpy as np


def select(pockets, pair, available):
    ids = pockets["targets"]
    index = {int(t): j for j, t in enumerate(ids)}
    if len(set(pair)) != 2 or any(i not in index for i in pair):
        raise ValueError("Choose two different members of the supported kinase panel.")
    a, b = [index[t] for t in pair]
    if pockets["family"][a] != pockets["family"][b]:
        raise ValueError("Choose two kinases from the same family.")
    if available is None:
        available = ids
    if any(t not in index for t in available):
        raise ValueError("The supplied panel contains an unsupported kinase.")
    common = pockets["shared"][[a, b]]
    same = pockets["same"][[a, b]]
    ok = np.isin(ids, list(available)) & (common >= 65).all(axis=0)
    ok[[a, b]] = False
    n = int(ok.sum())
    if n < 2:
        raise ValueError("At least two other kinases need 65 shared pocket positions with both candidates.")
    u, v = same / np.maximum(common, 1)
    delta = u - v
    left = int(np.argmax(np.where(ok, delta, -np.inf)))
    right = int(np.argmin(np.where(ok, delta, np.inf)))
    if left == right or delta[left] <= 0 or delta[right] >= 0:
        raise ValueError("This panel has no pair of probes favouring opposite candidates.")
    return [(j, u[j], v[j]) for j in (left, right)], n
