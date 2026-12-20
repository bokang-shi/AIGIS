"""Early molecular selection and dev-set baselines for the public broad challenge."""

import numpy as np


def controls(fields):
    n = fields["neural"]
    q = fields["knn_local"]
    t = fields["prior_count"]
    gate = fields["similar_0"]
    m = fields["similar_192"]
    a = fields["knn_support"]
    b = fields["knn_sharp"]
    mix = fields["knn_hybrid"]
    out = dict(
        deep=n,
        geometric=fields["neural_geo"],
        direct=fields["neural_direct"],
        analogy=q,
        active=a,
        sharp=b,
        rank=fields["knn_rank"],
        morgan=fields["knn_morgan"],
        hybrid=mix,
        corrected=mix / (1 + t) ** 0.16,
        rate=fields["margin"],
        observation=fields["occ"],
    )
    for g in [0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.97]:
        out["weighted_" + str(round(100 * g))] = g * n + (1 - g) * q
    for cut in [0.45, 0.55, 0.65, 0.75, 0.85]:
        w = 0.1 + 0.8 / (1.0 + np.exp(20.0 * (gate - cut)))
        out["conditional_" + str(round(100 * cut))] = w * n + (1 - w) * q
    x = fields["neural_avg"]
    y = fields["neural_geo"]
    for e in [0.65, 1.0, 1.6]:
        for k, p in [("n", n), ("mean", x), ("geo", y)]:
            z = p**e
            z /= z.sum(1, keepdims=True).clip(1.0e-24)
            for w in [0.25, 0.6, 0.9]:
                out[f"sharp_{k}_{int(e * 100)}_{int(w * 100)}"] = w * z + (1.0 - w) * q
    return out
