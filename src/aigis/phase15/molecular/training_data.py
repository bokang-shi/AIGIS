"""Frozen training arrays with explicit crosswalks. No evaluation queries or outcome files."""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.sparse import csr_matrix

from .assets import TARGETS, VIEWS, read
from .encoders import load_graph, matmul
from .engine import normalise
from .evidence import broad_graphs, measured_graphs
from .objectives import Task, scales


@dataclass
class Registry:
    measured: dict
    broad: dict

    @classmethod
    def load(cls, assets):
        measured = read(
            assets.mol / "mapping.npz",
            "raw",
            "pat",
            "patid",
            "cidx",
            "graph",
            "language",
            "y",
            "count",
        )
        broad = read(assets.w_graph / "observations.npz", "raw", "early", "y")
        result = cls(measured, broad)
        if (
            result.split != 658360
            or result.n != 1401655
            or measured["y"].shape != (1453140, 4)
        ):
            raise ValueError("Unexpected training registry")
        if len(measured["cidx"]) + len(measured["pat"]) != 481044:
            raise ValueError("Misaligned masked endpoint banks")
        return result

    @property
    def split(self):
        return len(self.measured["raw"]) + len(self.measured["pat"])

    @property
    def n(self):
        return self.split + len(self.broad["raw"])

    def records(self):
        source, target, weak = self.broad["y"].T
        combined = np.column_stack(
            [source + self.split, np.full_like(source, 3), target, 1 - weak]
        )
        y = np.concatenate([self.measured["y"], combined]).astype("i4", copy=False)
        if y.shape != (3188201, 4) or np.any(np.diff(y[:, 0]) < 0):
            raise ValueError("Expected ordered B, C, P23 and W observations")
        return y


def _store(dst, indices, values):
    if isinstance(indices, np.ndarray):
        indices = torch.as_tensor(indices, device=dst.device, dtype=torch.long)
    dst[indices] = torch.as_tensor(values, dtype=dst.dtype, device=dst.device)


def _packed_measured(assets, m, dst):
    base = len(m["raw"])
    for j, name in enumerate(VIEWS):
        x = np.load(assets.pursuit / f"pretrain/packed_{name}.npy", mmap_mode="r")
        for lo in range(0, base, 4096):
            sl = slice(lo, min(base, lo + 4096))
            _store(dst[:, j], sl, x[m["raw"][sl]])
        del x
    ids = m["patid"]
    order = np.argsort(ids)
    pos = ids[order]
    for j in np.unique(pos // 4096) * 4096:
        i, k = np.searchsorted(pos, [j, j + 4096])
        part = read(assets.expansion / f"chem/{j:07d}.npz", "mid", "fp")
        sub = np.searchsorted(part["mid"], pos[i:k])
        np.testing.assert_array_equal(part["mid"][sub], pos[i:k])
        _store(dst, base + order[i:k], part["fp"][sub])


def _packed_broad(assets, b, dst):
    raw = b["raw"]
    for j in np.unique(raw // 8192) * 8192:
        lo, hi = np.searchsorted(raw, [j, j + 8192])
        data = read(assets.w / f"blocks/{j:07d}.npz", "x", "valid")
        ix = raw[lo:hi] - j
        if not data["valid"][ix].all():
            raise ValueError("Invalid ligand in W training registry")
        _store(dst, slice(lo, hi), data["x"][ix])


def _language(assets, m, dst):
    source = np.load(assets.language / "extension/layer11.npy", mmap_mode="r")
    for i in range(0, len(m["cidx"]), 2048):
        sl = slice(i, i + 2048)
        _store(dst, m["cidx"][sl], source[m["language"][sl]])
    del source
    base = len(m["raw"])
    order = np.argsort(m["pat"])
    loc = m["pat"][order]
    for j in np.unique(loc // 2048) * 2048:
        a, b = np.searchsorted(loc, [j, j + 2048])
        v = read(assets.vectors / f"{j:06d}.npz", "language", "index")
        pick = loc[a:b] - j
        np.testing.assert_array_equal(v["index"][pick], loc[a:b])
        _store(dst, base + order[a:b], v["language"][pick])


def _measured_ids(m):
    return np.r_[m["cidx"], len(m["raw"]) + np.arange(len(m["pat"]))]


def _fill_w(assets, tensor, cache):
    if cache is not None:
        from .precompute import open_cache

        ref = open_cache(assets, cache)
        for start in range(0, len(ref), 2048):
            sl = slice(start, start + 2048)
            _store(tensor, sl, ref[sl].copy())
        return
    with matmul("highest"), torch.no_grad():
        weights = load_graph(assets, tensor.device)
        for rows, x in broad_graphs(assets, np.arange(len(tensor)), weights):
            _store(tensor, rows, x)


class FusionTraining:
    def __init__(self, assets, registry, device):
        m = registry.measured
        n = registry.split
        self.tasks = [Task(m["y"][m["y"][:, 1] == e], device) for e in range(3)]
        self.count = m["count"]
        self.packed = torch.empty((n, 5, 256), dtype=torch.uint8, device=device)
        _packed_measured(assets, m, self.packed)
        self.graph = torch.zeros((n, 2048), device=device)
        self.text = torch.zeros((n, 768), device=device)
        for ids, x in measured_graphs(assets, m, _measured_ids(m)):
            _store(self.graph, ids, x)
        _language(assets, m, self.text)
        self.state = {}
        for key, x in [("graph", self.graph), ("language", self.text)]:
            state = self.state[key] = scales(x, n)
            for block in x.split(4096):
                block.copy_(normalise(block, state))


class JointTraining:
    def __init__(self, assets, registry, device, cache=None):
        m = registry.measured
        n = registry.n
        split = registry.split
        self.device = device
        self.packed = torch.empty((n, 5, 256), dtype=torch.uint8, device=device)
        _packed_measured(assets, m, self.packed[:split])
        _packed_broad(assets, registry.broad, self.packed[split:])
        ids = _measured_ids(m)
        self.gindex = np.full(n, -1, "i4")
        rows = np.r_[ids, np.arange(split, n)]
        self.gindex[rows] = np.arange(len(rows))
        self.graph = torch.empty((len(rows), 2048), device=device)
        for i, z in measured_graphs(assets, m, ids):
            _store(self.graph, self.gindex[i], z)
        _fill_w(assets, self.graph[len(ids) :], cache)
        self.lookup = torch.as_tensor(self.gindex, device=device)
        self.sign = torch.as_tensor(
            np.where(np.arange(n) < split, -1.0, 1.0).astype("f"), device=device
        )
        self.records = registry.records()
        self.labels = torch.as_tensor(self.records[:, [2, 1, 3]], device=device)
        self.count = np.bincount(self.records[:, 0], minlength=n)
        self.start = np.r_[0, self.count.cumsum()]
        self.early = np.r_[np.ones(split, bool), registry.broad["early"]]

    def selection(self, era):
        ids = np.flatnonzero(self.count)
        mask = self.records[:, 3] > 0
        if era == "early":
            ids = ids[self.early[ids]]
            mask &= self.early[self.records[:, 0]]
        counts = np.bincount(self.records[mask, 2], minlength=TARGETS).astype("f")
        return ids, counts

    def centre(self, ids, seed):
        indices = self.gindex[ids]
        valid = indices[indices >= 0]
        rng = np.random.default_rng(seed)
        sampled = rng.choice(valid, size=min(len(valid), 85000), replace=False)
        mu = torch.zeros(2048, device=self.device)
        for i in range(0, len(sampled), 4096):
            mu += self.graph[
                torch.as_tensor(sampled[i : i + 4096], device=self.device)
            ].sum(0)
        return mu / len(sampled)

    def batches(self, order, batch):
        size = self.count[order]
        ptr = np.r_[0, size.cumsum()]
        pos = np.repeat(np.arange(len(order), dtype=np.int32), size)
        index = np.arange(len(pos), dtype=np.int32)
        index += np.repeat((self.start[order] - ptr[:-1]).astype("i4"), size)
        row = torch.as_tensor(pos % batch, device=self.device)
        order_t = torch.as_tensor(order.astype("i4"), device=self.device)
        ix = torch.as_tensor(index, device=self.device)
        for i in range(0, len(order), batch):
            j = min(len(order), i + batch)
            if j - i < 2:
                continue
            sl = slice(ptr[i], ptr[j])
            q = order_t[i:j]
            loc = self.lookup[q]
            records = torch.column_stack([row[sl], self.labels[ix[sl]]]).long()
            yield self.packed[q], self.graph[loc], loc >= 0, self.sign[q], records


class AdapterTraining:
    def __init__(self, assets, registry, device, cache=None):
        b = registry.broad
        n = len(b["raw"])
        self.packed = torch.empty((n, 5, 256), dtype=torch.uint8, device=device)
        self.graph = torch.empty((n, 2048), device=device)
        _packed_broad(assets, b, self.packed)
        _fill_w(assets, self.graph, cache)
        self.early = b["early"]
        q, t, weak = b["y"].T

        def binary(lane):
            ok = weak == lane
            return csr_matrix(
                (np.ones(ok.sum(), "i1"), (q[ok], t[ok])), shape=(n, TARGETS)
            )

        self.active = binary(0)
        self.weak = binary(1)
        if self.active.multiply(self.weak).nnz:
            raise ValueError("W panel contains contradictory labels")
        self.arrays = [
            (
                torch.as_tensor(x.indptr, device=device, dtype=torch.long),
                torch.as_tensor(x.indices, device=device, dtype=torch.long),
            )
            for x in (self.active, self.weak)
        ]

    def coords(self, rows, idx):
        ptr, target = self.arrays[idx]
        start = ptr[rows]
        n = ptr[rows + 1] - start
        group = torch.repeat_interleave(n)
        col = target[
            torch.arange(len(group), device=ptr.device)
            + (start - n.cumsum(0) + n)[group]
        ]
        return group, col, n
