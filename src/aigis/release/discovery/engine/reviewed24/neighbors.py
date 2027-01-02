import hashlib
import json
from pathlib import Path
import numpy as np
from paths24 import E, B, V, pin, sha, mark
from prepare import load

"""Frozen five-fingerprint historical neighbour retrieval. No benchmark outcomes."""
import ctypes as ct

KERNEL = "a453fb9196f1395d10fd33a4a98a086e89f45da6ca43b18b248ab05973a56f04"
VIEWS = ("r2", "feat", "path", "pairs", "torsion")
BITS = np.unpackbits(np.arange(256, dtype="u1")[:, None], axis=1).sum(1).astype("u1")


def fingerprints(addresses, ids):
    nc = int(ids["nc"])
    out = np.empty((len(addresses), 5, 256), "u1")
    ci = np.flatnonzero(addresses < nc)
    base = B / "phase11/2026-12-12/pursuit/pretrain"
    for j, v in enumerate(VIEWS):
        x = np.load(pin(base / f"packed_{v}.npy"), allow_pickle=False, mmap_mode="r")
        assert x.shape == (nc, 256)
        out[ci, j] = x[addresses[ci]]
        del x
    bi = np.flatnonzero(addresses >= nc)
    mids = ids["mid"][addresses[bi] - nc]
    chunks = mids // 4096
    for part in np.unique(chunks):
        a = np.flatnonzero(chunks == part)
        p = E / f"chem/{part * 4096:07d}.npz"
        z = load(p, "mid", "fp")
        j = np.searchsorted(z["mid"], mids[a])
        np.testing.assert_array_equal(mids[a], z["mid"][j])
        out[bi[a]] = z["fp"][j]
    digest = np.frombuffer(b"".join(hashlib.sha256(v).digest() for v in out[:, 0]), "V32")
    np.testing.assert_array_equal(digest, ids["fp"][addresses])
    return out


def pop(f):
    q = np.empty(f.shape[:2], "u2")
    for i in range(0, len(f), 4096):
        q[i : i + 4096] = BITS[f[i : i + 4096]].sum(2, dtype="u2")
    return q


def roles(z):
    order = np.lexsort((z["h_i"], z["h_year"], -z["h_y"], z["h_g"]))
    g = z["h_g"][order]
    addr = order[np.r_[True, g[1:] != g[:-1]]]
    groups = z["h_g"][addr]
    reps = z["h_i"][addr]
    where = np.searchsorted(groups, z["g"])
    np.testing.assert_array_equal(groups[where], z["g"])
    np.testing.assert_array_equal(reps[where], z["i"])
    return groups, reps, where


def kernel():
    deploy = json.loads((V / "both.json").read_text(encoding="utf-8-sig"))
    path = Path(deploy["roots"]["XVIII"]) / "publication/bundles/broad-a1e9de54bdcbae38/assets/series.dll"
    assert sha(path) == KERNEL
    lib = ct.CDLL(str(path.resolve()))
    lib.series_binary.argtypes = [ct.c_int] * 4 + [ct.c_void_p] * 6
    lib.series_binary.restype = ct.c_int
    return lib


def search(lib, z, ids, width=256, *, provided=None, queries=None):
    groups, reps, where = roles(z)
    virtual = "deployment_group" in z
    real = reps[:-1] if virtual else reps
    assert (real >= 0).all() and not ids["veto"][real].any()
    np.testing.assert_array_equal(ids["g"][real], groups[:len(real)])
    f = fingerprints(real, ids)
    if virtual:
        assert len(where) == 1 and where[0] == len(real) and reps[-1] == -1
        assert z["deployment_group"] == groups[-1] > ids["g"].max()
        query_fp = queries if queries is not None else provided[None]
        assert query_fp.dtype == np.uint8 and query_fp.shape == (1, 5, 256)
        f = np.concatenate([f, query_fp])
    if provided is not None:
        assert len(where) == 1 and queries is None
        f[where[0]] = provided
    p = pop(f)
    n = len(where)
    query = f[where]
    qpop = p[where]
    if queries is not None:
        # A submitted isomer may differ from its historical representative.
        # Leave the common donor bank unchanged for every other recipient.
        assert queries.dtype == np.uint8 and queries.shape == query.shape
        query = np.ascontiguousarray(queries)
        qpop = pop(query)
    ix = np.empty((n, 2, width + 1), "i4")
    sims = np.empty_like(ix, dtype="f4")
    for i in range(0, n, 320):
        stop = min(i + 320, n)
        arr = (query[i:stop], f, qpop[i:stop], p, ix[i:stop], sims[i:stop])
        assert all(x.flags.c_contiguous and x.ctypes.data % 8 == 0 for x in arr)
        rc = lib.series_binary(stop - i, len(f), width + 1, 4, *(x.ctypes.data for x in arr))
        assert rc == 0
        if i == 0:
            mark("first block", stop, "of", n)
    assert np.isfinite(sims).all() and (ix >= 0).all() and (ix < len(f)).all()
    assert (np.diff(sims, axis=2) <= 0).all()
    own = ix == where[:, None, None]
    # Remove current query as a donor even if perfect representation ties differ.
    active = (~own) & (np.cumsum(~own, axis=2) <= width)
    ix = ix[active].reshape(n, 2, width)
    sims = sims[active].reshape(ix.shape)
    assert not (ix == where[:, None, None]).any()
    # Validate emitted scores independently on a deterministic subset of neighbours.
    for i in np.unique(np.linspace(0, n - 1, 8, dtype=int)):
        for arm in [0, 1]:
            jj = ix[i, arm]
            d = BITS[f[jj] & query[i]].sum(2) * 2 / np.maximum(1, p[jj] + qpop[i])
            check = d.mean(1) if arm == 0 else 0.52 * d[:, 0] + 0.23 * d.max(1) + 0.25 * d.mean(1)
            np.testing.assert_allclose(check, sims[i, arm], atol=3e-7, rtol=2e-7)
    return dict(g=z["g"], i=z["i"], donor_groups=groups, donor_i=reps, idx=ix, sim=sims)
