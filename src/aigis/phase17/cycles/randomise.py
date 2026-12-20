"""Matched controls that preserve every observed edge and both sets of hit counts."""

from __future__ import annotations

import ctypes as ct

import numpy as np

from .model import Support


def _native(path, a, b, y, n, seed, burn, gap):
    # Pass only a local library built from native/alternating.cpp.
    result = np.empty((n, len(y)), np.int32)
    library = ct.CDLL(str(path))
    fn = library.cycle_draws
    ptr = ct.POINTER(ct.c_int)
    fn.argtypes = [
        ct.c_int,
        ct.c_int,
        ptr,
        ptr,
        ptr,
        ct.c_int,
        ct.c_int,
        ct.c_int,
        ct.c_uint64,
        ptr,
    ]
    fn.restype = ct.c_int
    code = fn(
        len(y),
        int(b.max()) + 1,
        a.ctypes.data_as(ptr),
        b.ctypes.data_as(ptr),
        y.ctypes.data_as(ptr),
        n,
        burn,
        gap,
        seed,
        result.ctypes.data_as(ptr),
    )
    if code:
        raise ValueError(f"Invalid native graph input (code {code})")
    return result


def _walk(a, b, original, n, seed, burn, gap):
    y = original.copy()
    outgoing = [[] for _ in range(int(b.max()) + 1)]
    for e, node in enumerate(np.where(y, a, b)):
        outgoing[node].append(e)
    if any(not edges for edges in outgoing):
        raise ValueError("Controls require alternating cycles")
    rng = np.random.default_rng(seed)

    def step():
        if rng.integers(5) == 0:
            return
        node = int(rng.integers(len(outgoing)))
        order = {}
        route = []
        while node not in order:
            order[node] = len(route)
            k = int(rng.integers(len(outgoing[node])))
            e = outgoing[node][k]
            route.append((node, k, e))
            node = int(b[e] if y[e] else a[e])
        cycle = route[order[node] :]
        for j, (u, k, e) in enumerate(cycle):
            outgoing[u][k] = cycle[j - 1][2]
            y[e] = 1 - y[e]

    for _ in range(burn):
        step()
    records = np.empty((n, len(y)), np.int32)
    for j in range(n):
        for _ in range(gap):
            step()
        records[j] = y
    return records


def matched(
    support: Support, draws=32, *, seed=11717, burn=None, gap=None, library=None
):
    """Sample controls by reversing the first loop of a directed random walk.

    The walk is reversible under the uniform law on compatible assignments.
    Draws are from a finite Markov chain, not independent exact draws.
    With a compiled native library the same algorithm runs with a different RNG.
    """
    n = len(support.y)
    if not n or draws < 1:
        raise ValueError("Need retained edges and a positive number of controls")

    def index(x):
        return np.unique(x, return_inverse=True)[1].reshape(-1).astype(np.int32)

    a = index(support.left)
    b = index(support.right)
    b += int(a.max()) + 1
    y = np.ascontiguousarray(support.y, np.int32)
    if a.shape != b.shape or a.shape != y.shape or not np.isin(y, [0, 1]).all():
        raise ValueError("Invalid graph support")
    burn = int(burn) if burn is not None else max(128, 2 * n)
    gap = int(gap) if gap is not None else max(32, n // 2)
    if burn < 0 or gap < 1 or not (0 <= seed < 2**64):
        raise ValueError("Invalid sampler controls")
    if library is None:
        rows = _walk(a, b, y, draws, seed, burn, gap)
    else:
        rows = _native(library, a, b, y, draws, seed, burn, gap)
    for index_set in (a, b):
        target = np.bincount(index_set, y)
        if not all(np.array_equal(np.bincount(index_set, row), target) for row in rows):
            raise ArithmeticError("Conditional controls altered a margin")
    return rows.T
