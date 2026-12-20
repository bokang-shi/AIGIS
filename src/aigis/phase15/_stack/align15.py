"""Label-free alignment on the public protocol. Exact same order, transforms, sources and graph as the development blocks."""

from .bridge14 import layout
from .bridge14 import roles
from .heads15 import basedata
from .heads15 import matcols
from .heads15 import srcfeatures
from .learned15 import mcolumns
from .poolview15 import view
from .receptor15 import dense
from scipy.special import softmax
import numpy as np


def base_feats(m, q, t, h, raw, sp, graph, gnames, mm, rank, cp, counts):
    v, names = view(m, q, t, False, raw, sp)
    extra = mcolumns(mm, rank, layout(q)[0], q)
    extra.update(dense(cp, t, counts))
    extra.update({"graph_" + n: graph[:, i] for i, n in enumerate(gnames)})
    a = np.column_stack([v, *extra.values()]).astype("f", copy=False)
    assert np.isfinite(a).all()
    return a, names + list(extra)


def prefix(d, mask):
    return {k: v[mask] for k, v in d.items()}


def origin(m, raw, old, t0, models, prior):
    q, x, u = roles(m)
    assert np.array_equal(x, t0)
    views = basedata(q, x, u, prefix(raw, old))
    feature = srcfeatures(q, views)
    a = matcols(feature, list(feature))
    assert list(feature) == models[0].feature_name()
    pred = np.mean(
        [
            bo.predict(a, num_threads=1, raw_score=True) - p
            for bo, p in zip(models, prior)
        ],
        axis=0,
    )
    return softmax(pred, axis=1).astype("f")
