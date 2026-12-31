from paths24 import N, read
from features import T
import numpy as np
from scipy import sparse as sp


def protein(name):
    z = read(N / "inputs/links" / f"{name}.npz", "data", "indices", "indptr")
    return sp.csr_matrix((z["data"], z["indices"].astype("i4"), z["indptr"]), shape=(T, T))


def short(x):
    return x / np.maximum(1e-9, x.max(1, keepdims=True))


def probability(x):
    x = x.clip(min=0)
    return x / np.maximum(1e-12, x.sum(1, keepdims=True))


def scale(x, mask, expo=1):
    return probability(np.where(mask, 0.0, x).clip(min=0) ** expo)


def support(z, kind=1):
    m = z["hist_y"] == kind if kind is not None else (z["hist_y"] >= 0)
    return np.bincount(z["hist_t"][m], minlength=T).astype("f")


def ties(z):
    return support(z)[z["eligible"]]


def top(x, blocked, prior_, K=100):
    # A fixed historical-popularity fallback resolves all ties. No future support used.
    order = np.argsort(-prior_, kind="stable")
    v = np.where(blocked[:, order], -np.inf, x[:, order])
    if not np.isfinite(x).all():
        raise ValueError("NaN or infinity in scores")
    s = order[np.argsort(-v, axis=1, kind="stable")[:, :K]]
    s[np.take_along_axis(blocked, s, axis=1)] = -1
    return s.astype("i2")


def coactive(z):
    h = z["hist_t"]
    groups, ptr = np.unique(z["hist_g"], return_inverse=True)
    ptr = ptr.ravel()
    p = z["hist_y"] == 1
    x = sp.csr_matrix((np.ones(int(p.sum()), "f"), (ptr[p], h[p])), (len(groups), T))
    m = sp.csr_matrix((np.ones(len(h), "f"), (ptr, h)), (len(groups), T))
    a = sp.csr_matrix(z["prior_active"], dtype="f")
    axis = z["eligible"]
    s = support(z)
    joint = (x.T @ x).toarray()
    measured = (x.T @ m).toarray()
    scale_ = np.maximum(s[:, None], 1)
    yield "co_count", a @ joint[:, axis]
    yield "co_prob", a @ (joint / scale_)[:, axis]
    yield "co_cos", a @ (joint / np.sqrt(scale_ * scale_.T))[:, axis]
    yield "co_pos_measured", a @ (measured / scale_)[:, axis]
    yield "co_adjusted", a @ ((joint + 0.5) / (measured + 1.5) * (joint / (joint + 4)))[:, axis]
    # Historical drug profile cosine collaborative filtering, with query excluded.
    hit = (a @ x.T).tocsr()
    r = hit.tocoo()
    valid = groups[r.col] != z["g"][r.row]
    degrees = x.getnnz(1)
    score = r.data[valid] / np.sqrt(degrees[r.col[valid]] * a.getnnz(1)[r.row[valid]])
    profile = sp.csr_matrix((score.astype("f"), (r.row[valid], r.col[valid])), hit.shape)
    score = profile.power(2)
    yield "profile_knn", (score @ x[:, axis]).toarray()
    yield "profile_knn_weak", (score @ (m - x)[:, axis]).toarray()
