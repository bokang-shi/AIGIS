"""Build chemical neighbours and pool their predictions. No query outcomes enter this module."""

import ctypes as c
import os
from pathlib import Path

import numpy as np
from scipy.special import expit, softmax

TARGETS = 2637
DEPTH = 48


def a(x, t):
    return np.ascontiguousarray(x, dtype=t)


def _ptr(*values):
    if any(not x.flags.c_contiguous for x in values):
        raise ValueError("A native argument is not contiguous")
    return [x.ctypes.data for x in values]


def _catalogue(ids):
    t = np.asarray(ids)
    if (
        t.ndim != 2
        or not len(t)
        or not 1 <= t.shape[1] <= TARGETS
        or t.dtype.kind not in "iu"
        or t.min() < -1
        or t.max() >= TARGETS
    ):
        raise ValueError("Invalid target indices")
    return a(t, "i2")


def neighbours(packed, hidden, *, device="cuda", block=320, chunk=30144):
    """Centred cosine neighbours in the user-supplied series. Suppress Morgan duplicates.

    The series is the unit of prediction. The two block sizes only limit temporary memory.
    """
    import torch

    fp = np.asarray(packed)
    if fp.dtype != np.uint8 or fp.ndim != 3 or fp.shape[1:] != (5, 256) or not len(fp):
        raise ValueError("Expected nonempty packed query fingerprints")
    n = len(fp)
    emb = np.asarray(hidden, dtype="f2").reshape(n, -1)
    if not np.isfinite(emb).all() or min(block, chunk) < 1:
        raise ValueError("Invalid molecular representations or block sizes")
    key = np.ascontiguousarray(fp[:, 0, :]).view("V256").reshape(-1)
    _, identity = np.unique(key, return_inverse=True)
    with torch.inference_mode():
        cls = torch.as_tensor(identity.ravel(), device=device)
        rep = torch.as_tensor(emb, device=device).float()
        rep = torch.nn.functional.normalize(rep - rep.mean(0), dim=1).half()
        val = torch.full((n, DEPTH), -100.0, device=device)
        ix = torch.full((n, DEPTH), -1, dtype=torch.int32, device=device)
        for j in range(0, n, chunk):
            dst = slice(j, min(j + chunk, n))
            for i in range(0, n, block):
                src = slice(i, min(i + block, n))
                gram = (rep[src] @ rep[dst].T).float()
                gram.masked_fill_(cls[src, None] == cls[dst][None, :], -1000.0)
                local, idx = gram.topk(min(DEPTH, gram.size(1)), dim=1)
                v, p = torch.cat((val[src], local), 1).topk(DEPTH, 1)
                ix[src] = torch.gather(torch.cat((ix[src], (j + idx).int()), 1), 1, p)
                val[src] = v
    return ix.cpu().numpy(), val.cpu().numpy()


def donor(ids, base, power=0.92):
    e = np.where(ids < 0, -60, base[:, :, 0])
    f = np.where(ids < 0, -60, base[:, :, 1])
    good = ids >= 0
    values = np.stack(
        (expit(e * power), softmax(power * f, axis=1), expit(power * 0.5 * (e + f))),
        axis=2,
    )
    return np.r_[0, good.sum(1).cumsum()], ids[good], values[good]


def pad(base, ids, n, ref=10, extra=0.0):
    z = -np.sort(-np.where(ids[:, :, None] >= 0, base, -1.0e3), 1)
    scores = np.broadcast_to(z[:, ref - 1, None], (len(ids), n, 2)).copy()
    scores += np.array(extra, "f")
    return a(np.concatenate((base, scores), 1), "f")


def pair_table(z, fg, graph):
    adj, sim = graph
    ids = _catalogue(z["ids"])
    x = a(
        np.stack(
            (
                expit(z["prior"]),
                softmax(z["initial"] * 0.88, axis=1),
                expit(z["measured"]),
                expit(z["record"]),
                softmax(z["front"] * 0.88, axis=1),
            ),
            axis=-1,
        ),
        "f",
    )
    fp = a(fg, "u1")
    count0 = np.array([int(i).bit_count() for i in range(256)], "u1")
    count = np.empty((len(fp), 5), "i4")
    for i in range(0, len(fp), 2048):
        count[i : i + 2048] = count0[fp[i : i + 2048]].sum(-1)
    summary = np.stack(
        [
            z["src"][:, 1],
            z["src"][:, 2],
            z["dist"].max(1),
            x[:, :, 0].sum(1),
            x[:, :, 1].max(1),
            x[:, :, 3].sum(1),
        ],
        -1,
    )
    if (
        np.shape(adj) != np.shape(sim)
        or np.shape(adj) != (len(ids), DEPTH)
        or fp.shape != (len(ids), 5, 256)
        or x.shape != (*ids.shape, 5)
    ):
        raise ValueError("Unaligned peer attributes")
    return a(adj, "i4"), a(sim, "f"), fp, count, ids, x, summary


class SeriesKernel:
    """Native sparse accumulation over predicted targets, with deterministic catalogue tie-breaking."""

    def __init__(self, directory, threads=2):
        if threads < 1:
            raise ValueError("threads must be positive")
        self.threads = threads
        suffix = ".dll" if os.name == "nt" else ".so"
        self.lib = c.CDLL(str(Path(directory).resolve() / ("series" + suffix)))
        self.lib.propose.argtypes = [c.c_int] * 7 + [c.c_void_p] * 11
        self.lib.propose.restype = None
        self.lib.dyad.argtypes = [c.c_int] * 8 + [c.c_void_p] * 7
        self.lib.dyad.restype = None

    def propose(
        self, ids, ref, graph, cond=(48, 8.0, -3.0), k=24, weight=(1.0, 0.65, 0.1)
    ):
        ids = _catalogue(ids)
        p, t, v = ref
        p = a(p, "i4")
        t = a(t, "i4")
        v = a(v, "f")
        d, s = graph
        d = a(d, "i4")
        s = a(s, "f")
        n, w = ids.shape
        cond = a(cond, "f")
        weight = a(weight, "f")
        if not (
            0 <= k <= TARGETS
            and v.ndim == 2
            and v.shape[1] == 3
            and weight.shape == (3,)
            and cond.shape == (3,)
            and d.shape == s.shape == (n, DEPTH)
        ):
            raise ValueError("Invalid neighbourhood configuration")
        if (
            p.ndim != 1
            or len(p) < 2
            or p[0] != 0
            or t.shape != (len(v),)
            or p[-1] != len(t)
            or np.any(p[1:] < p[:-1])
            or d.max() >= len(p) - 1
            or d.min() < -1
            or np.any(t < 0)
            or np.any(t >= TARGETS)
            or not np.isfinite(cond).all()
            or not np.isfinite(s).all()
            or not np.isfinite(v).all()
        ):
            raise ValueError("Invalid donor index")
        out = np.full((n, k), -1, "i2")
        output = np.zeros((n, w + k, 3), "f")
        mass = np.empty((n, 3), "f")
        self.lib.propose(
            n,
            TARGETS,
            w,
            DEPTH,
            3,
            k,
            self.threads,
            *_ptr(ids, p, t, v, d, s, cond, weight, out, output, mass),
        )
        return a(np.column_stack([ids, out]), "i2"), output, mass

    def pairs(self, data, lo, hi):
        adj, sim, fp, count, ids, x, extra = data
        n = len(ids)
        if not (
            0 <= lo < hi <= n
            and adj.shape == sim.shape == (n, DEPTH)
            and fp.shape == (n, 5, 256)
            and count.shape == (n, 5)
            and x.shape == (*ids.shape, 5)
            and extra.shape == (n, 6)
            and adj.min() >= -1
            and adj.max() < n
            and ids.min() >= -1
            and ids.max() < TARGETS
            and [z.dtype for z in (adj, sim, fp, count, ids, x)]
            == [np.dtype(s) for s in ("i4", "f", "u1", "i4", "i2", "f")]
        ):
            raise ValueError("Invalid pair table")
        y = np.zeros((hi - lo, DEPTH, 52), "f")
        self.lib.dyad(
            lo,
            hi,
            n,
            TARGETS,
            ids.shape[1],
            DEPTH,
            self.threads,
            52,
            *_ptr(adj, sim, fp, count, ids, x, y),
        )
        y[:, :, 40:46] = extra[lo:hi, None]
        y[:, :, 46:] = extra[adj[lo:hi].clip(min=0)]
        return y

    def message(self, aug, ref, graph, edge, reliance=1.0, gate="sqrt", mass=420.0):
        adj, sim = graph
        edge = np.clip(edge, 0.001, 1.0)
        col = sim * 7.0 + reliance * np.log(edge)
        col = col - np.max(col, 1, keepdims=True)
        _, xx, st = self.propose(aug, ref, (adj, col), (48, 1.0, -100.0), 0)
        base = expit(13.0 * (sim[:, 0] - 0.58)) * np.minimum(1.0, st[:, 2] / 2.7) ** 0.4
        trust = np.sum(softmax(sim * 8.0, 1) * edge, 1)
        confidence = base * np.sqrt(trust) if gate == "sqrt" else np.sqrt(base * trust)
        return a(np.log1p(mass * xx[:, :, :2]) * confidence[:, None, None], "f")
