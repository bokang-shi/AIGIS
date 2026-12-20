"""Two tasks from one candidate table. Rank observed actives vs other proposals, separately fit conditional response."""

from .portbank import PORT
import lightgbm as lgb
import numpy as np


def folders(k, arm):
    d = PORT / k / "models" / arm
    return d


def subset(cols, arm):
    match = dict(
        chem="mp",
        solo="mpxqBCPl",
        no_neg="mxqlpBCPhf",
        prior="mpx",
        human="mpxqBCPlhf",
        ligand="lqBCP",
        dropprior="mxqBCPlhf",
    )
    group = arm.split("-")[0]
    ok = np.isin(np.array([c[0] for c in cols]), list(match[group]))
    if group == "no_neg":
        # Exclude direct information about weak or measured labels including graph channels.
        ok &= ~np.array(
            [
                any(
                    t in c
                    for t in (
                        "weak",
                        "low",
                        "adv",
                        "pos",
                        "neg",
                        "contrast",
                        "ki",
                        "ic",
                        "pressure",
                        "m_w",
                        "m_o",
                        "m_r",
                        "m_num",
                        "agree",
                        "conflict",
                        "_w",
                        "p_",
                        "x_weak",
                    )
                )
                for c in cols
            ]
        )
    return np.where(ok)[0]


def path0(arm, code, seed, k):
    return folders(k, arm) / (code + "_" + str(seed) + ".txt")


def grab(m, x, j):
    y = x.reshape(-1, x.shape[-1])
    if len(j) == y.shape[-1] and np.array_equal(j, np.arange(len(j))):
        return y
    return np.ascontiguousarray(y[:, j])


def loadmodel(k, arm, code, seed, cols):
    tree = lgb.Booster(model_file=str(path0(arm, code, seed, k)))
    j = subset(cols, arm)
    assert np.array_equal(cols[j], tree.feature_name())
    return tree, j


def estimate(m, x, iters):
    tree, j = m
    if not len(x):
        return np.zeros((len(iters),) + x.shape[:-1], "f")
    y = grab(tree, x, j)
    seg = []
    low = 0
    tot = 0
    for high in iters:
        if low < tree.current_iteration():
            pred = tree.predict(
                y,
                raw_score=True,
                num_iteration=high - low,
                start_iteration=low,
                num_threads=2,
            )
            tot = tot + pred
        seg.append(tot.astype("f"))
        low = high
    return np.stack(seg).reshape((len(iters),) + x.shape[:-1])
