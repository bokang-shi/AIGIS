"""AIGIS near15 computations."""

from ._location import NATIVE
from .base15 import K
import ctypes as ct
import numpy as np

FN = "peak diffuse single relative reciprocal exclusive unique opposition breadth count weighted alone concentrated weak wdiff wsharp reverse weakcount".split()


def library():
    call = ct.CDLL(str(NATIVE("contrast"))).transfer
    call.argtypes = [ct.c_int] * 5 + [ct.c_void_p] * 7
    call.restype = ct.c_int
    return call


def evidence(q, x, bk, hits):
    f = library()
    ref, sim = hits
    n, h = ref.shape
    ptr = np.r_[0, np.cumsum(np.bincount(q))].astype("i4")
    assert (
        len(ptr) == n + 1
        and ptr[-1] == len(x)
        and np.all(np.diff(q) >= 0)
        and len(q) == len(x)
    )
    v = np.ascontiguousarray(x, "i2")
    pp, keys = bk
    assert ref.max() + 1 < len(pp) and ref.min() >= 0 and pp[-1] == len(keys)
    assert ref.flags.c_contiguous and sim.flags.c_contiguous
    out = np.zeros((len(q), len(FN)), "f")
    ret = f(
        n,
        h,
        0,
        2637,
        len(FN),
        *(a.ctypes.data for a in (ptr, v, pp, keys, ref, sim, out)),
    )
    assert ret == 0 and np.isfinite(out).all(), ret
    return out


def enriched(q, x, raw):
    off = np.r_[0, np.where(np.diff(q))[0] + 1]
    a = {}
    for k, u in raw.items():
        zz = {n: u[:, j] for j, n in enumerate(FN)}
        for name, h in zz.items():
            if k == "B" and name in [
                "opposition",
                "weak",
                "wdiff",
                "wsharp",
                "reverse",
                "weakcount",
            ]:
                continue
            a[k + "_" + name] = h
        for j in ["peak", "single", "diffuse"]:
            v = zz[j]
            a[k + "_deficit" + j] = v - np.maximum.reduceat(v, off)[q]
        if k in ("C", "P23", "W"):
            a[k + "_effect"] = zz["peak"] - zz["weak"]
            a[k + "_odds"] = np.log((zz["diffuse"] + 0.006) / (zz["wdiff"] + 0.006))
            a[k + "_exposure"] = zz["diffuse"] + zz["wdiff"]
    for n in [
        "peak",
        "diffuse",
        "single",
        "exclusive",
        "weak",
        "opposition",
        "reverse",
        "effect",
        "odds",
        "exposure",
    ]:
        sub = [a[k + "_" + n] for k in raw if k + "_" + n in a and k not in ["M", "W"]]
        if len(sub) < 1:
            continue
        v = np.maximum.reduce(sub)
        a["rest_" + n] = v
        a["bridge_" + n] = v - a["W_" + n]
        a["all_" + n] = np.maximum(v, a["W_" + n])
    for name in ["peak", "single", "exclusive", "unique", "reciprocal"]:
        z = np.stack([a[k + "_" + name] for k in ["W", "B", "C", "P23"]])
        am = np.maximum.reduce(z, axis=0)
        a["sum_" + name] = z.sum(0)
        a["votes_" + name] = (
            ((z > 0) & (z == np.maximum.reduceat(z, off, axis=1)[:, q]))
            .sum(0)
            .astype("f")
        )
        a["add_" + name] = z.sum(0) - am
        a["agree_" + name] = (z > 0).sum(0).astype("f")
    return a


def readnear():
    return {k: np.load(K / f"dev_{k}.npz")["z"] for k in ["W", "M", "C", "P23", "B"]}
