"""Source-matched historical potency evidence and exact ordering of ten candidates.

All candidates must be known before this operation. A new ligand requires only the five
packed query fingerprints. The caller supplies both the selected proteins and order logits.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import expit

from .assets import TARGETS, Assets, read

_LEFT, _RIGHT = np.triu_indices(10, 1)
_POP = (
    np.unpackbits(
        np.arange(65536, dtype=np.uint16).view(np.uint8).reshape(-1, 2), axis=1
    )
    .sum(1)
    .astype(np.uint8)
)


def _weight(fp):
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(fp.view(np.uint64)).sum(2, dtype="f")
    return _POP[fp.view(np.uint16)].sum(2, dtype="f")


def _pairs(data, endpoint):
    """Return exact same-molecule, source-document and assay-lane contrasts."""
    ligand, target, paper = data["lig"], data["t"], data["doc"]
    good = np.flatnonzero((data["e"] == endpoint) & np.isfinite(data["px"]))
    idx = good[np.lexsort((target[good], paper[good], ligand[good]))]
    start = np.flatnonzero(
        np.r_[True, (np.diff(ligand[idx]) != 0) | (np.diff(paper[idx]) != 0)]
    )
    count = np.diff(np.r_[start, len(idx)])
    left = []
    right = []
    size = []
    for n in np.unique(count[count > 1]):
        block = start[count == n, None]
        i, j = np.triu_indices(n, 1)
        left.append(idx[(block + i).ravel()])
        right.append(idx[(block + j).ravel()])
        size.append(np.full(block.size * len(i), n, np.int32))
    if not left:
        return (np.empty(0, np.int64),) * 4 + (np.empty(0, np.float32),)
    i = np.concatenate(left)
    j = np.concatenate(right)
    if np.any(target[i] >= target[j]):
        raise ValueError("Duplicate protein in a historical measurement panel")
    code = target[i].astype("i8") * TARGETS + target[j]
    return (
        code,
        paper[i],
        ligand[i],
        np.concatenate(size),
        data["px"][i] - data["px"][j],
    )


class _Lane:
    def __init__(self, assets, endpoint):
        chunks = []
        # The two independent namespaces are separated exactly as in the training registry.
        for lane, name in enumerate(("C", "P23")):
            data = read(
                assets.outputs / f"study_context/{name}.npz",
                "lig",
                "t",
                "doc",
                "e",
                "px",
            )
            pair, paper, ligand, size, dose = _pairs(data, endpoint)
            chunks.append(
                (
                    pair,
                    paper.astype("i8") + 20000000 * lane,
                    ligand.astype("i8") + lane * (1 << 32),
                    size,
                    dose,
                )
            )
        pair, paper, ligand, size, dose = (
            np.concatenate(parts) for parts in zip(*chunks, strict=True)
        )
        ix = np.lexsort((ligand, paper, pair))
        self.pair = pair[ix]
        order, self.lookup = np.unique(ligand[ix], return_inverse=True)
        self.packed = np.empty((len(order), 5, 256), np.uint8)
        for lane, name in enumerate(("C", "P23")):
            loc = np.flatnonzero((order >> 32) == lane)
            ids = order[loc] % (1 << 32)
            src = np.load(
                assets.outputs / f"local/{name}/matrix.npy",
                mmap_mode="r",
                allow_pickle=False,
            )
            if (
                src.dtype.itemsize != 8
                or src.shape[0] != 5
                or src.shape[2:] != (32, 16)
            ):
                raise ValueError(f"Unexpected {name} fingerprint storage")
            for j in range(0, len(ids), 8192):
                sl = slice(j, j + 8192)
                row = ids[sl]
                for k in range(5):
                    self.packed[loc[sl], k, :] = (
                        src[k, row // 16, :, row % 16].copy().view(np.uint8)
                    )
            del src
        self.counts = _weight(self.packed)
        papers = paper[ix]
        block = (
            np.r_[True, (np.diff(self.pair) != 0) | (np.diff(papers) != 0)].cumsum() - 1
        )
        n = np.bincount(block)
        self.dose = dose[ix].astype("f")
        mean = np.bincount(block, weights=self.dose) / n
        self.centred = (self.dose - mean[block]).astype("f")
        self.weight = ((size[ix] - 1.0) ** -0.5).astype("f")
        freq = n[block]
        self.series = np.where(
            freq > 1, (freq * np.maximum(freq - 1, 1)) ** -0.5, 0
        ).astype("f")

    def votes(self, packed, pair, variant):
        packed = np.ascontiguousarray(packed)
        counts = _weight(packed)
        out = np.zeros((2, pair.size), "f")
        # Sorting only the lookup keys never changes the order of the ten nominees.
        start = np.searchsorted(self.pair, pair.ravel())
        length = np.searchsorted(self.pair, pair.ravel(), side="right") - start
        used = np.flatnonzero(length)
        offsets = np.r_[0, length[used].cumsum()]
        a = 0
        while a < len(used):
            b = max(a + 1, np.searchsorted(offsets, offsets[a] + 16384, "right") - 1)
            keys = used[a:b]
            n = length[keys]
            row = np.repeat(np.arange(len(keys)), n)
            begin = offsets[a:b] - offsets[a]
            match = start[keys][row] + np.arange(len(row)) - begin[row]
            q = keys[row] // 45
            code = self.lookup[match]
            shared = _weight(packed[q] & self.packed[code])
            union = counts[q] + self.counts[code] - shared
            tan = shared / np.maximum(union, 1.0)
            peak = np.maximum.reduceat(tan[:, 0], begin)
            sim = 0.5 * (tan[:, 0] + 0.2 * tan.sum(1))
            kernel = np.exp(24.0 * (sim.astype("d") - 0.30)) * self.weight[match]

            def agg(z):
                return np.add.reduceat(z, begin)

            mass = agg(kernel)
            raw = (agg(kernel * self.dose[match]) / mass).astype("f")
            if variant == "mixed":
                w = kernel * self.series[match]
                total = agg(w)
                norm = np.where(total > 0, total, 1.0)
                level = (agg(w * self.dose[match]) / norm).astype("f")
                novelty = (agg(w * self.centred[match]) / norm).astype("f")
                score = np.tanh(0.65 * raw + 0.35 * level + novelty)
            else:
                score = np.tanh(raw)
            gate = expit((peak - 0.42) * 14.0) * (peak >= np.float32(0.35))
            term = gate * score
            if variant == "count":
                effective = (mass**2 / agg(kernel * kernel)).astype("f")
                term = term * np.sqrt((effective + 0.5) / (effective + 2.7)) * 1.2
            out[0, keys] = term
            out[1, keys] = gate
            a = b
        return out


@lru_cache(maxsize=1)
def _reference(root):
    assets = Assets(root)
    return tuple(_Lane(assets, i) for i in range(2))


def votes(root, packed, target_ids, variant="count"):
    if variant not in {"count", "raw", "mixed"}:
        raise ValueError("Unknown dose rule")
    t = np.asarray(target_ids)
    fp = np.asarray(packed)
    if t.ndim != 2 or t.shape[1] != 10 or t.dtype.kind not in "ui":
        raise ValueError("Ten integer protein indices per row required")
    if fp.shape != (len(t), 5, 256) or fp.dtype != np.uint8:
        raise ValueError(
            "Packed fingerprints must have shape [N,5,256] and dtype uint8"
        )
    t = t.astype(np.int64)
    if np.any((t < 0) | (t >= TARGETS)) or np.any(
        np.diff(np.sort(t, axis=1), axis=1) == 0
    ):
        raise ValueError("The ten candidate protein indices must be valid and unique")
    lo, h = t[:, _LEFT], t[:, _RIGHT]
    pairs = np.minimum(lo, h) * TARGETS + np.maximum(lo, h)
    value = sum(
        lane.votes(fp, pairs, variant) for lane in _reference(Path(root).resolve())
    )
    sign = np.where(lo < h, np.float32(1), np.float32(-1))
    return sign * (value[0] / np.maximum(1.0, value[1])).reshape(pairs.shape)


def solve(gaps):
    """Minimum signed inversion cost by subsets, using original order to break ties."""
    g = np.asarray(gaps, dtype=np.float32)
    if g.ndim != 2 or g.shape[1] != 45 or not np.isfinite(g).all():
        raise ValueError("Expected finite costs for each of 45 pairs per query")
    perm = np.tile(np.arange(10), (len(g), 1))
    rows = np.flatnonzero((g < 0).any(1))
    for i in range(0, len(rows), 2048):
        use = rows[i : i + 2048]
        y = np.zeros((10, 10, len(use)), np.float64)
        y[_LEFT, _RIGHT] = g[use].T
        # If item k is placed last, its inversion cost is the sum of y[k,j]
        # over larger indices j already in the subset.
        suffix = []
        for k in range(10):
            table = np.zeros((1 << (9 - k), len(use)), np.float64)
            for sub in range(1, len(table)):
                bit = (sub & -sub).bit_length() - 1
                table[sub] = table[sub & (sub - 1)] + y[k, k + 1 + bit]
            suffix.append(table)
        score = np.zeros((1024, len(use)), np.float64)
        last = np.zeros((1024, len(use)), np.int16)
        for mask in range(1, 1024):
            score[mask] = np.inf
            bits = mask
            while bits:
                k = (bits & -bits).bit_length() - 1
                bits &= bits - 1
                new = score[mask ^ (1 << k)] + suffix[k][mask >> (k + 1)]
                replace = new <= score[mask]
                score[mask] = np.where(replace, new, score[mask])
                last[mask] = np.where(replace, k, last[mask])
        mask = np.full(len(use), 1023)
        for j in range(9, -1, -1):
            k = last[mask, np.arange(len(use))]
            perm[use, j] = k
            mask ^= 1 << k
    return perm


def order(root, packed, target_ids, scores, cohort="23", *, variant="count", beta=None):
    """Return a permutation of the ten selected protein IDs for each query."""
    if cohort not in {"23", "new", "all"}:
        raise ValueError(
            "Dose references are for the full-era and 23 development routes"
        )
    t = np.asarray(target_ids)
    s = np.asarray(scores, dtype=np.float32)
    if (
        s.shape != t.shape
        or s.ndim != 2
        or not np.isfinite(s).all()
        or np.any(np.diff(s, axis=1) > 1.0e-5)
    ):
        raise ValueError(
            "Supply descending finite ranking scores aligned to the ten target IDs"
        )
    if beta is None:
        beta = {"raw": 4.0, "mixed": 1.0, "count": 5.0}[variant]
    if not np.isfinite(beta) or beta < 0:
        raise ValueError("Invalid dose strength")
    evidence = votes(root, packed, t, variant)
    gap = s[:, _LEFT] - s[:, _RIGHT]
    return np.take_along_axis(t, solve(gap + beta * evidence), axis=1)
