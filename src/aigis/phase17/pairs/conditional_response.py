"""Estimate the response of an observation's alternatives within one axis.

Known compound and receptor repeats are used only in the training rows.
No test-time panel information is required.
"""

import numpy as np
import torch


def paired_reference(ids, counter_id, similarity, response, temperatures=(1.0, -1.0)):
    """Return shared, leave-one-out and counter-axis means per reference row.

    ids specify the common axis, counter_id indexes the alternative entities.
    response must be centred on the reference observations. The extrapolated
    means use weighted empirical salience with degree-dependent shrinkage.
    """
    n = len(response)
    if n < 2 or len(ids) != n or len(counter_id) != n or response.ndim != 1:
        raise ValueError("Expected reference-only observations")
    groups, order = np.unique(np.asarray(ids), return_inverse=True)
    order = order.reshape(-1)
    m = np.bincount(order)
    ranked = np.argsort(order, kind="stable")
    start = (m.cumsum() - m)[order]
    size = m[order]
    source = np.repeat(np.arange(n), size)
    dest = ranked[
        start[source] + np.arange(len(source)) - (size.cumsum() - size)[source]
    ]
    idx = lambda a: torch.as_tensor(a, device=response.device, dtype=torch.long)
    valid = source != dest
    a, b = idx(source[valid]), idx(dest[valid])
    count = response.new_tensor(size)
    pool = response.new_zeros(len(groups))
    g = idx(order)
    sums = pool.index_add_(0, g, response)[g]
    prev = sums - response
    result = {
        "raw": sums / (count + 4.0),
        "average": prev / (count - 1.0).clamp_min(1.0),
        "loo": prev / (count + 3.0),
        "coverage": count.log(),
        "singleton": (count == 1.0).to(response.dtype),
        "reliability": response / count.sqrt(),
    }
    sim = similarity[counter_id[a], counter_id[b]]
    reduce = lambda x: response.new_zeros(n).index_add_(0, a, x)
    mean = reduce(sim) / (count - 1.0).clamp_min(1.0)
    residual = sim - mean[a]
    std = (reduce(residual.square()) / (count - 1.0).clamp_min(1.0)).sqrt()
    result.update(spread=std, agreement=mean)
    for temp in temperatures:
        weight = (temp * (residual / std[a].clamp_min(0.01)).clamp(-4.0, 4.0)).exp()
        mass = reduce(weight).clamp_min(1.0e-7)
        precision = mass.square() / reduce(weight.square()).clamp_min(1.0e-7)
        h = reduce(weight * response[b]) / mass
        name = f"{temp:g}"
        result["tilt" + name] = h
        result["trust" + name] = h * (precision / (precision + 2.0))
    return result
