"""On-demand molecular inference. No dependency on a development query or candidate archive."""

import numpy as np
import torch
from torch.nn import functional as F

from .assets import TARGETS, Assets, read, sha256
from .encoders import Encoders, Features, graph_block, load_graph, matmul
from .models import (
    Chemical,
    Network,
    TwoView,
    activate,
    adapter_outputs,
    projected_teacher,
)
from .scores import Molecular


def fingerprint_input(x):
    """Per-view normalisation from the molecular branch, including the empty-view guard."""
    bits = (
        ((x[..., None] >> torch.arange(8, device=x.device, dtype=torch.uint8)) & 1)
        .flatten(-2)
        .float()
    )
    scales = (32.0 / np.sqrt(5)) * bits.sum(-1, keepdim=True).clamp_min(1).rsqrt()
    return (bits * scales).flatten(1)


def normalise(x, state):
    mu, gain, _ = state
    valid = x.ne(0).any(-1, keepdim=True)
    z = (x - mu) * gain
    return z * (32.0 / z.norm(dim=-1, keepdim=True).clamp_min(1.0e-8)) * valid


def transformed(head):
    weights = head.weight.detach().cpu().numpy().reshape(7, TARGETS, -1).copy()
    bias = head.bias.detach().cpu().numpy().reshape(7, TARGETS)
    return weights, bias


def readout(net):
    weights, bias = transformed(net.head)
    for k in range(4):
        share = net.p["share"] if k < 2 else net.p.get("shareobs", 0.0)
        weights[k] = weights[k] * np.sqrt(1.0 - share**2) + weights[6] * share
    return weights, bias


def distribution(z, counts):
    active, seen = counts[:, 0] > 0, counts.sum(1) > 0
    a = z[:, :2].masked_fill(~active[:2], -100.0)
    o = z[:, 2:4].masked_fill(~seen[:2], -100.0)
    r = z[:, 4:6].masked_fill(~seen[:2], 0.0)
    g = z[:, 6].masked_fill(~seen[2], -100.0)
    b = 0.6 * a + 0.4 * (o + F.logsigmoid(r))
    norm = torch.column_stack([g.logsumexp(1), b.logsumexp(2), o.logsumexp(2)])
    return (F.softmax(b, dim=2).sum(1) + F.softmax(g, dim=1)) / 3.0, norm


def _ids(v, n):
    x = np.asarray(v)
    if x.ndim != 2 or x.shape[0] != n or x.shape[1] < 30 or x.dtype.kind not in "ui":
        raise ValueError("Expected at least 30 parent nominations per query")
    x = x[:, :30]
    if ((x < 0) | (x >= TARGETS)).any():
        raise ValueError("Parent target index outside the 2,637-protein axis")
    return x.astype(np.int64, copy=False)


def _coordinates(q, t, n):
    q, t = np.broadcast_arrays(np.asarray(q), np.asarray(t))
    if q.ndim != 1 or q.dtype.kind not in "ui" or t.dtype.kind not in "ui":
        raise ValueError("Expected integer vectors for q and t")
    if np.any((q < 0) | (q >= n) | (t < 0) | (t >= TARGETS)):
        raise IndexError("Invalid molecular query or target coordinate")
    return q.astype(np.int64, copy=False), t.astype(np.int64, copy=False)


class Predictions(Molecular):
    """Full-precision late projections over arbitrary nominated targets."""

    def __init__(self, engine, features, broad, general, early):
        self.engine = engine
        self.features = features
        self.early = early
        self.n = len(features)
        self.d = engine.net.p["hidden"]
        self.w, self.b = engine.head
        self.ct = engine.count
        self.original = self.j = np.arange(self.n)
        self.assets = engine.assets
        cols = engine._project(features, broad, general)
        self.h, self.norm, self.top, self.novel, self.s = cols
        self.table = np.column_stack([broad, general, self.novel])

    def joint(self, q, t, *, adapt="coupled"):
        q, t = _coordinates(q, t, self.n)
        return self.engine.joint(self.features, q, t, early=self.early, adapt=adapt)

    def evidence(self, q, t):
        from .evidence import aggregate

        q, t = _coordinates(q, t, self.n)
        return aggregate(self.engine, self.features.graph, q, t, early=self.early)


class MolecularEngine:
    """Lazily load the private encoder and prediction checkpoints once per service instance."""

    def __init__(self, root, device="cpu", *, w_cache=None, model_dir=None):
        self.assets = Assets(root, model_dir=model_dir)
        self.w_cache = w_cache
        self.device = torch.device(device)
        self.encoders = None
        self._heads = {}
        self.count = read(self.assets.mol / "mapping.npz", "count")["count"]
        self.count_tensor = torch.as_tensor(self.count, device=self.device)
        shared, keep, _ = self.assets.axis()
        self.shared = torch.as_tensor(shared, device=self.device)
        self.keep = torch.as_tensor(keep, device=self.device)
        checkpoint = torch.load(
            self.assets.frozen / "model.pt", map_location="cpu", weights_only=True
        )
        if (
            checkpoint["name"] != "fusion01"
            or checkpoint["epoch"] != checkpoint["options"]["epochs"]
        ):
            raise ValueError("Incomplete fusion01 checkpoint")
        self.net = Network(checkpoint["options"])
        self.net.load_state_dict(checkpoint["weights"])
        self.net.to(self.device).eval()
        self.head = readout(self.net)
        self.normalisation = {
            k: (mu.to(self.device), gain.to(self.device), n)
            for k, (mu, gain, n) in checkpoint["normalisation"].items()
        }

    def encode(self, smiles):
        if self.encoders is None:
            self.encoders = Encoders(self.assets.root, self.device)
        return self.encoders(smiles)

    def predict(self, smiles, broad, general, *, early=False):
        features = smiles if isinstance(smiles, Features) else self.encode(smiles)
        n = len(features)
        return Predictions(self, features, _ids(broad, n), _ids(general, n), early)

    def as_tensor(self, x):
        return torch.as_tensor(x, device=self.device)

    @torch.inference_mode()
    def _project(self, features, broad, general):
        net = self.net
        results = []
        with matmul("highest"):
            for i in range(0, len(features), 256):
                sub = slice(i, i + 256)
                x = fingerprint_input(self.as_tensor(features.packed[sub]))
                g = normalise(
                    self.as_tensor(features.graph[sub]), self.normalisation["graph"]
                )
                language = normalise(
                    self.as_tensor(features.text[sub]), self.normalisation["language"]
                )
                v = (x, g, language)
                h = net.hidden(v, 0)
                hb = net.hidden(v, 2)
                aa = net.predict(h, 0)
                bb = net.predict(h, 1)
                z = torch.stack(
                    [aa[0], bb[0], aa[1], bb[1], aa[2], bb[2], net.predict(hb, 2)], 1
                )
                score, norm = distribution(z, self.count_tensor)
                rank = torch.argsort(
                    score[:, self.keep], dim=1, descending=True, stable=True
                )[:, :64]
                top = self.keep[rank]
                shortlist = self.as_tensor(np.c_[broad[sub, :18], general[sub, :18]])
                absent = (top[:, :, None] != shortlist[:, None, :]).all(-1)
                add = top[absent & (absent.cumsum(1) <= 8)].reshape(len(x), 8)
                indices = torch.cat(
                    [self.as_tensor(broad[sub]), self.as_tensor(general[sub]), add], 1
                ).long()
                masks = torch.stack(
                    [
                        distribution(net(v, m), self.count_tensor)[0].gather(1, indices)
                        for m in ("fp", "graph", "text")
                    ]
                )
                spread = masks.clamp_min(1.0e-15).log().std(0, correction=0)
                results.append(
                    [
                        a.cpu().numpy()
                        for a in (torch.stack([h, hb], 1), norm, top, add, spread)
                    ]
                )
        return tuple(np.concatenate(cols) for cols in zip(*results, strict=True))

    @torch.inference_mode()
    def blind_joint(self, q, t, original, *, adapt="coupled"):
        """Recompute selected blind joint rows from label-free packed inputs, never outcome files."""
        q, t = _coordinates(q, t, len(original))
        if not len(q):
            raise ValueError("No joint coordinates")
        outputs = [{}, None, None] if not adapt else [{}, {}, {}]
        if not hasattr(self, "_blind_graph"):
            self._blind_graph = load_graph(self.assets, self.device)
        folder = self.assets.mol / "representation/blind"
        for start in np.unique(q // 2048) * 2048:
            mask = (q >= start) & (q < start + 2048)
            select, rev = np.unique(q[mask], return_inverse=True)
            rows = select - start
            meta = read(folder / f"inputs{start:06d}.npz", "original", "valid")
            ids = original[select]
            np.testing.assert_array_equal(meta["original"][rows], ids)
            packed = np.empty((len(ids), 5, 256), np.uint8)
            for offset in np.unique(ids // 1024) * 1024:
                wanted = ids // 1024 == offset // 1024
                block = read(
                    self.assets.outputs / f"ppb36/features/{offset:06d}.npz",
                    "q",
                    "five",
                )
                np.testing.assert_array_equal(
                    block["q"][ids[wanted] - offset], ids[wanted]
                )
                packed[wanted] = block["five"][ids[wanted] - offset]
            with matmul("highest"):
                graph = (
                    torch.cat(
                        [
                            z
                            for _, z in graph_block(
                                folder / f"graph{start:06d}.npz",
                                rows,
                                self._blind_graph,
                            )
                        ]
                    )
                    .cpu()
                    .numpy()
                )
            valid = meta["valid"][rows]
            graph[~valid] = 0.0
            # These heads consume graph features and fingerprints only.
            feat = Features(packed, graph, np.zeros((len(ids), 768), "f"), valid)
            cols = self.joint(feat, rev.reshape(-1), t[mask], adapt=adapt)
            for target, part in zip(outputs, cols, strict=True):
                if part is None:
                    continue
                for key, x in part.items():
                    if key not in target:
                        target[key] = np.empty(len(q), "f")
                    target[key][mask] = x
        return tuple(outputs)

    def _joint_models(self, era, adapt):
        if era not in self._heads:
            z = torch.load(
                self.assets.joint(era), map_location="cpu", weights_only=True
            )
            if z["era"] != era or z["cycle"] != 1 or z["cfg"]["name"] != "shared":
                raise ValueError("Unexpected shared molecular model")
            model = Chemical(z["cfg"])
            model.load_state_dict(z["state"])
            self._heads[era] = {"shared": model.to(self.device).eval()}
        result = self._heads[era]
        if adapt and "hard" not in result:
            teacher = projected_teacher(self.assets, era, self.device)
            digest = sha256(self.assets.teacher(era))
            adapters = {}
            for tag in ("coupled", "hard"):
                z = torch.load(
                    self.assets.adapter(era, tag), map_location="cpu", weights_only=True
                )
                if (
                    z["era"] != era
                    or z["cfg"]["tag"] != tag
                    or z["base_hash"] != digest
                ):
                    raise ValueError(
                        "TwoView and its frozen Broad teacher are not aligned"
                    )
                model = TwoView(z["cfg"])
                model.load_state_dict(z["state"])
                adapters[tag] = model.to(self.device).eval()
            result.update(adapters, teacher=teacher)
        return result

    @torch.inference_mode()
    def joint(self, features, q, t, *, early=False, adapt="coupled"):
        """Shared and two guided molecular branches. Preserve the supplied coordinate order."""
        if adapt not in ("coupled", True, False, None):
            raise ValueError("Select coupled (and hard) or disable adaptation")
        q, t = _coordinates(q, t, len(features))
        models = self._joint_models("early" if early else "all", adapt)
        out = [{}, None, None] if not adapt else [{}, {}, {}]
        with matmul("high" if self.device.type == "cuda" else "highest"):
            for i in range(0, len(features), 768):
                sub = slice(i, i + 768)
                rows = np.flatnonzero((q >= i) & (q < i + 768))
                x = self.as_tensor(features.packed[sub])
                z = self.as_tensor(features.graph[sub])
                valid = self.as_tensor(features.valid[sub])
                y, gate = models["shared"](x, z, valid)
                values = [activate(y, gate, self.shared)]
                if adapt:
                    teacher, avail = models["teacher"]
                    h, b = teacher(x)
                    for tag in ("coupled", "hard"):
                        values.append(
                            adapter_outputs(models[tag], z, h, b, avail, self.shared)
                        )
                qr = self.as_tensor(q[rows] - i)
                tt = self.as_tensor(t[rows])
                for result, batch in zip(out, values):
                    for key, val in batch.items():
                        if key not in result:
                            result[key] = np.empty(len(t), np.float32)
                        result[key][rows] = val[qr, tt].cpu().numpy()
        return tuple(out)
