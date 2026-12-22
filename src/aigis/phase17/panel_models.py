"""Read a verified, fold-specific collection of fitted candidate models.

This optional inference module needs the full research dependencies. It never
retrains a model or reads outcomes from a supplied query.
"""

import hashlib
import json
import math
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .primary import RootModel, contributions, marginals
from .refinement import Evidence, _center, _ids, _locate, _matrix, _take


def digest(path):
    with Path(path).open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


class _Attention(nn.Module):
    """Attention over candidate and molecular views for the fitted leader model."""

    def __init__(self, names, cfg, size):
        super().__init__()
        self.cfg = cfg
        self.entry = names.index("incumbent")
        self.display = names.index("display")
        self.register_buffer("mean", torch.zeros(len(names)))
        self.register_buffer("std", torch.ones(len(names)))
        h = cfg["width"]
        p = cfg["drop"]
        self.first = nn.Sequential(
            nn.Linear(len(names), h), nn.LayerNorm(h), nn.SiLU(), nn.Dropout(p), nn.Linear(h, h)
        )
        self.gene = nn.Embedding(size, h)
        self.rel = nn.Linear(8, 4, bias=False)
        self.key = nn.Linear(h, h * 3)
        self.merge = nn.Sequential(
            nn.Linear(2 * h, h), nn.LayerNorm(h), nn.SiLU(), nn.Dropout(p), nn.Linear(h, h)
        )
        self.tail = nn.Sequential(
            nn.LayerNorm(h), nn.Linear(h, h), nn.SiLU(), nn.Dropout(p), nn.Linear(h, 4)
        )
        if cfg["views"] != "fingerprints" or cfg["rel"] != "none":
            raise ValueError("Expected fingerprint-conditioned attention without graph edges")
        self.views = nn.ModuleList(
            nn.Sequential(nn.Linear(s, h, bias=False), nn.LayerNorm(h), nn.SiLU())
            for s in [2048] * 6 + [768]
        )
        self.sel = nn.Linear(h, h)
        self.condition = nn.Linear(h, h)
        self.view_drop = nn.Dropout(p)

    def forward(self, x, ids, fingerprints):
        h = self.cfg["width"]
        a = self.first(((x - self.mean) / self.std).clamp(-5, 5))
        a = a + self.cfg["protein"] * self.gene(ids)
        # Last two channels were masked in this fit. Retain their slots and
        # state dictionary so that a mismatched checkpoint cannot load.
        raw = list(fingerprints.unbind(1)) + [x.new_zeros(len(x), k) for k in (2048, 768)]
        tokens = torch.stack([layer(r) for layer, r in zip(self.views, raw, strict=True)], 1)
        exists = torch.stack([r.abs().sum(1) > 0 for r in raw], 1)
        logits = (self.sel(a) @ tokens.transpose(1, 2)) / math.sqrt(h)
        ctx = logits.masked_fill(~exists[:, None, :], -1.0e4).softmax(2) @ self.view_drop(tokens)
        a = a + self.condition(ctx)
        for _ in range(self.cfg["depth"]):
            q, k, v = self.key(a).reshape(len(x), 48, 3, 4, h // 4).permute(2, 0, 3, 1, 4).unbind(0)
            logits = (q @ k.transpose(2, 3)) / math.sqrt(h // 4)
            mix = (logits.softmax(3) @ v).transpose(1, 2).reshape(len(x), 48, h)
            a = a + self.merge(torch.cat([a, mix], 2))
        anchor = 0.62 * x[:, :, self.entry] + 0.38 * x[:, :, self.display]
        prior = (anchor - anchor[:, 9:10]).clamp(-8, 8)
        active, measured, conditional, rank = self.tail(a).unbind(2)
        return active + 0.65 * prior - 3, measured + 0.42 * prior - 2, conditional, rank + 0.68 * prior


def _aligned(adapted, full, ids, full_ids, fields):
    """Join the second feature panel by ID and mark missing counterparts."""
    lookup = _locate(ids, full_ids)
    shared = lookup >= 0
    values = dict(
        adapted,
        shared=shared,
        other_position=lookup.clip(min=0),
        position=np.broadcast_to(np.arange(ids.shape[1]), ids.shape),
        overlap=np.broadcast_to(shared.mean(1)[:, None], ids.shape),
    )
    for name in fields:
        if name in values:
            continue
        prefix, key = name.split("_", 1)
        if prefix not in ("change", "other"):
            raise ValueError("Unrecognised fitted column")
        other = np.where(shared, _take(full[key], lookup), adapted[key])
        values[name] = other if prefix == "other" else (other - adapted[key]).clip(-10, 10)
    return values


def _stack(columns, names):
    return np.stack([columns[n] for n in names], axis=2).astype(np.float32, copy=False)


def _pairwise(model, x, landmarks, threads):
    """Antisymmetric logit difference against the same three references."""
    n, width, size = x.shape
    a = np.broadcast_to(x[:, :, None, :], (n, width, 3, size))
    b = np.broadcast_to(x[:, None, list(landmarks), :], a.shape)
    mid = (a + b) / 2

    def raw(diff):
        z = np.concatenate((diff, mid), 3).reshape(-1, 2 * size)
        return model.predict(z, raw_score=True, num_threads=threads)

    margin = 0.5 * (raw(a - b) - raw(b - a))
    return margin.reshape(n, width, 3).astype("f").mean(2)


class PanelModels:
    """A single held-out fold. Load trusted private assets via a SHA-256 index."""

    SETS = ("set", "coverage", "tail", "recall", "admission", "attention")
    TREES = ("adapted", "full", "distance")
    HEADS = ("active", "observed", "response", "weak", "rank", "selective", "lower")

    def __init__(self, index, *, fold, device="cpu", threads=2):
        root = Path(index).resolve().parent
        spec = json.loads(Path(index).read_text(encoding="utf8"))
        if spec["version"] != 1 or spec["fold"] != fold or threads < 1:
            raise ValueError("Check panel version, excluded fold and thread count")
        self.fold = fold
        self.threads = threads
        self.device = torch.device(device)
        self.paths = {}
        for name, record in spec["files"].items():
            file = Path(record["file"])
            if file.is_absolute() or digest(root / file) != record["sha256"]:
                raise ValueError("Check private asset index for " + name)
            self.paths[name] = root / file
        self.pair_fields = spec["pair_fields"]
        self.mix = spec["tree_mix"]
        with np.load(self.paths["graph"], allow_pickle=False) as data:
            graph = data["graph"]
        self.size = len(graph)
        if graph.shape != (self.size, self.size, 8) or not np.isfinite(graph).all():
            raise ValueError("Invalid protein relation tensor")
        self.graph = torch.as_tensor(graph, device=self.device, dtype=torch.float32)
        self.networks = {}
        self.names = None
        for key in self.SETS:
            ck = torch.load(self.paths[key], map_location="cpu", weights_only=True)
            cfg, names = ck["cfg"], ck["names"]
            if self.names is None:
                self.names = names
            bank = "full_views" if key in ("set", "admission") else "adapt_views"
            if ck["fold"] != fold or cfg["bank"] != bank or names != self.names:
                raise ValueError("Inconsistent fold, bank or panel columns")
            if key == "attention":
                model = _Attention(names, cfg, self.size)
            else:
                model = RootModel(
                    names, 8, hidden=cfg["width"], drop=cfg["drop"],
                    interaction=cfg["latent"], mode=cfg["rel"],
                )
            model.load_state_dict(ck["state"], strict=True)
            self.networks[key] = model.to(self.device).eval(), cfg
        keys = [side + "_" + k for side in self.TREES for k in ("reported", "weak")]
        keys += ["fusion_" + k for k in self.HEADS] + ["pair_first", "pair_tail"]
        self.trees = {k: lgb.Booster(model_file=str(self.paths[k])) for k in keys}

    @torch.inference_mode()
    def _neural(self, key, inputs, ids, fp):
        net, cfg = self.networks[key]
        mix = cfg["mix"]
        if key == "attention":
            active, measured, cond, rank = net(inputs, ids, fp)
            score = mix * rank + (1 - mix) * (0.55 * active + 0.45 * (measured + F.logsigmoid(cond)))
            penalty = torch.log1p(6 * measured.sigmoid() * (-cond).sigmoid())
        else:
            g = None if cfg["rel"] == "none" else self.graph[ids[:, :, None], ids[:, None, :]]
            output = net(inputs, g)
            active, weak = marginals(*output)
            credit = contributions(*output)
            score = (1 - mix) * active.clamp_min(1.0e-7).log() + mix * credit.clamp_min(1.0e-7).log()
            penalty = torch.log1p(6 * weak)
        return _center((score - cfg["penalty"] * penalty).float().cpu().numpy())

    def _margin(self, name, fields):
        model = self.trees[name]
        x = _stack(fields, model.feature_name())
        y = model.predict(x.reshape(-1, x.shape[-1]), raw_score=True, num_threads=self.threads)
        return y.reshape(x.shape[:2]).astype("f")

    def score(self, *, ids, full_ids, adapted, full, packed, eligible):
        """Convert two 48-candidate feature dictionaries into aligned evidence."""
        n = len(ids)
        mask = np.asarray(eligible)
        if mask.shape != (self.size,) or mask.dtype != bool:
            raise ValueError("Wrong eligibility axis")
        ids = _ids(ids, mask, n, 48)
        full_ids = _ids(full_ids, mask, n, 48)
        if packed.shape != (n, 5, 256) or packed.dtype != np.uint8:
            raise ValueError("Expected five packed 2048-bit fingerprints")
        fp = torch.as_tensor(np.unpackbits(packed, axis=2), dtype=torch.float32, device=self.device)
        a = {}
        b = {}
        for output, bank, axis, keys in (
            (a, adapted, ids, ("attention", "coverage", "tail", "recall")),
            (b, full, full_ids, ("set", "admission")),
        ):
            x = _matrix(_stack(bank, self.names), (n, 48, len(self.names)))
            features = torch.as_tensor(x, device=self.device)
            targets = torch.as_tensor(axis, dtype=torch.long, device=self.device)
            for key in keys:
                output[key] = self._neural(key, features, targets, fp)
        for key in self.TREES:
            side, output = (adapted, a) if key == "adapted" else (full, b)
            reported = self._margin(key + "_reported", side)
            weak = self._margin(key + "_weak", side)
            value = _center(_center(reported) - self.mix[key] * 0.42 * _center(weak))
            if key == "distance":
                output["distance"] = value
            else:
                output.update(selectivity=value, weak_margin=weak)
        fields = self.trees["fusion_active"].feature_name()
        aligned = _aligned(adapted, full, ids, full_ids, fields)
        scores = {k: self._margin("fusion_" + k, aligned) for k in self.HEADS}
        pairs = _stack(aligned, self.pair_fields)
        contrast = {
            k: _pairwise(self.trees["pair_" + k], pairs, positions, self.threads)
            for k, positions in (("first", (0, 1, 3)), ("tail", (4, 8, 12)))
        }
        nearest = np.maximum(adapted["simW"][:, :1], adapted["simG"][:, :1])
        return Evidence.from_scores(
            eligible=mask, ids=ids, full_ids=full_ids, adapted=a, full=b,
            fusion=scores, pairs=contrast, similarity=nearest,
        )
