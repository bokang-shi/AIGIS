from base import T
from graphs import scale, empty_diagonal
from scipy import sparse as sp
import numpy as np


def dated_edges(data, X):
    """Each edge joins two records of one drug at strictly separated observation years.

    Each source gets unit total outbound mass within that drug. A multiply reported
    source must have a last reported year before the destination's first report.
    """
    first = data["hist_year"]
    last = data["hist_upper"]
    doc = data["hist_doc"]
    t = data["hist_t"]
    y = data["hist_y"]
    lo = np.maximum.reduceat(first, X.indptr[:-1])
    hi = np.minimum.reduceat(last, X.indptr[:-1])
    q = np.flatnonzero(lo > hi)
    ss = []
    tt = []
    vals = []
    positive = []
    for i in q:
        ix = np.arange(X.indptr[i], X.indptr[i + 1])
        keep = (last[ix, None] < first[ix][None, :]) & (doc[ix, None] != doc[ix][None, :])
        row, col = np.nonzero(keep)
        src, dst = ix[row], ix[col]
        ss.append(t[src].astype("i4") + T * (1 - y[src].astype("i4")))
        tt.append(t[dst])
        positive.append(y[dst])
        vals.append(1.0 / keep.sum(1)[row])
    if not ss:
        z = sp.csr_matrix((2 * T, T), dtype="f")
        return z, z, dict(drugs=0, paths=0)
    ix = np.concatenate(ss)
    j = np.concatenate(tt)
    value = np.concatenate(vals).astype("f")
    positives = np.concatenate(positive)
    M = sp.csr_matrix((value, (ix, j)), shape=(2 * T, T))
    A = sp.csr_matrix((value * positives, (ix, j)), shape=(2 * T, T))
    A.eliminate_zeros()
    return M, A, dict(drugs=len(q), paths=len(ix), positive_paths=int(positives.sum()))


def nonself(z):
    return sp.vstack([empty_diagonal(z[:T]), empty_diagonal(z[T:])], format="csr")


def weighted_average(positive, weak):
    """Active anchor mass 1, observed weak anchor mass at most 1/2 when present."""

    def mean(X):
        return scale(X, 1.0 / np.maximum(np.diff(X.indptr), 1).astype("f"))

    both = sp.hstack([mean(positive), 0.5 * mean(weak)], format="csr")
    return scale(both, 1.0 / np.asarray(both.sum(1)).ravel()).astype("f")
