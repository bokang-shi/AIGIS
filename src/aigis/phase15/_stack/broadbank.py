"""Public multi-species benchmark. Store each reusable fingerprint once in blocked order."""

from .portbank import O
from .portbank import read0
from functools import lru_cache
from scipy.sparse import csr_matrix
import numpy as np

PUB = O / "breadth"

SPLIT = PUB / "parts.npz"

T = 7546


@lru_cache(None)
def table0():
    return read0(PUB / "table.npz")


def matrix(q, t, n):
    return csr_matrix((np.ones(len(q), "f"), (q, t)), shape=(n, T))


def both(era):
    z = table0()
    v = read0(PUB / "weak.npz")
    ref = np.load(SPLIT)[era]
    n = len(z["m"])
    a = matrix(z["q"], z["t"], n)[ref]
    b = matrix(v["q"], v["t"], n)[ref]
    assert a.multiply(b).nnz == 0 and np.diff(a.indptr).min() > 0
    return a, b
