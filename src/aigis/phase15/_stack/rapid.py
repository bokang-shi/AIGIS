"""AVX512 (or scalar) exact multi-view Tanimoto and ranked top-k library search on CPU."""

from ._location import NATIVE
import ctypes as ct
import numpy as np

LUT = np.unpackbits(np.arange(256, dtype="u1")[:, None], axis=1).sum(1).astype("u1")


def counts(b):
    return LUT[b].sum(axis=-1, dtype="i4").astype("f")


def layer(a):
    assert a.ndim == 3 and a.shape[2] == 256 and a.dtype == np.uint8
    return a


def round0(n, k):
    return (n + k - 1) // k * k


def view(a):
    return a.ctypes.data_as(ct.c_void_p)


def make(layout, n, m):
    k = round0(n, 16)
    if layout is None:
        return np.empty((m, k // 16, 32, 16), "u8"), np.empty((m, k), "f")
    layout.mkdir(parents=True, exist_ok=True)
    return (
        np.lib.format.open_memmap(
            layout / "matrix.partial", "w+", "u8", shape=(m, k // 16, 32, 16)
        ),
        np.empty((m, k), "f"),
    )


def pack(a, mask=None, layout=None):
    n = len(a) if mask is None else len(mask)
    m = layer(a).shape[1]
    if layout and (layout / "shape.npz").is_file():
        return restore(layout)
    buf, rc = make(layout, n, m)
    for i in range(0, n, 4096):
        sl = slice(i, min(n, i + 4096))
        block = np.ascontiguousarray(a[sl] if mask is None else a[mask[sl]])
        if len(block) % 16:
            block = np.pad(block, ((0, 16 - len(block) % 16), (0, 0), (0, 0)))
        rc[:, i : i + len(block)] = counts(block).T
        buf[:, i // 16 : (i + len(block)) // 16] = (
            block.view("u8").reshape(-1, 16, m, 32).transpose(2, 0, 3, 1)
        )
    if layout is not None:
        del buf
        (layout / "matrix.partial").replace(layout / "matrix.npy")
        with (layout / "shape.npz").open("xb") as h:
            np.savez(h, n=n, rc=rc)
        return restore(layout)
    return n, buf, rc


def restore(layout):
    z = np.load(layout / "shape.npz")
    return int(z["n"]), np.load(layout / "matrix.npy", mmap_mode="r"), z["rc"]


def search(ref, query, k=128, nt=3, each=True, dice=False):
    n, b, rc = ref
    assert n >= k and 0 < k <= 4096
    nq, m, _ = layer(query).shape
    assert (
        m == len(b) == len(rc)
        and b.shape == (m, round0(n, 16) // 16, 32, 16)
        and rc.shape == (m, round0(n, 16))
    )
    assert b.flags.c_contiguous and rc.flags.c_contiguous
    assert b.dtype == np.uint64 and rc.dtype == np.float32 and 0 < nt
    q = np.ascontiguousarray(np.pad(query, ((0, round0(nq, 32) - nq), (0, 0), (0, 0))))
    cq = counts(q)
    assert cq.flags.c_contiguous
    lib = ct.CDLL(str(NATIVE("rapid")))
    f = lib.neighbours
    f.argtypes = [ct.c_void_p] * 4 + [ct.c_int] * 7 + [ct.c_void_p] * 2
    f.restype = ct.c_int
    ids = np.empty((nq, m + 1 if each else 1, k), "i4")
    x = np.empty_like(ids, "f")
    error = f(
        view(q),
        view(b),
        view(cq),
        view(rc),
        nq,
        n,
        m,
        k,
        nt,
        int(each),
        int(dice),
        view(ids),
        view(x),
    )
    if error:
        raise ValueError(error)
    return ids, x
