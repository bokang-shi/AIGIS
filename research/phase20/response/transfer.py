"""Inference for two measured-response objectives using early and late checkpoint features."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from research.phase19.response import HERE as BASE, ResponseScorer, checked, chemistry
from research.phase19.response.model import MoleculeResponse

HERE = Path(__file__).resolve().parent
PIN = "50cb4b5f8131f203bc909be4069c219b6caa267b3b3e832e70ee8104896af03e"


def packet(net, packed):
    """Compute the receptor and molecular fields without expanding all pairs."""
    axis = (net.confidence * net.target + net.share * net.protein(net.rel)).chunk(2, -1)[1]
    bits = (net.bit[packed.long()].flatten(2) - net.mean) * net.inverse
    view = net.tower(torch.bmm(bits.transpose(0, 1), net.stem).transpose(0, 1))
    joined = net.mixed(view.flatten(1))
    joined = joined + net.refine(joined)
    local = net.per_view(view + .4 * net.adapt(joined)[:, None, :]).chunk(2, -1)[1]
    local = (net.allocation(view).softmax(1) * local).sum(1)
    factors = net.shared(joined).reshape(len(bits), 8, 64) + net.mix * local[:, None, :]
    return SimpleNamespace(axis=axis, factor=factors, compound=joined.half(), bias=net.bias[0].T,
                           modifier=net.potency(joined), width=net.width)


def decode(bank, i, t):
    score = (bank.factor[i] * bank.axis[t, None, :]).sum(2) + bank.bias[t]
    modifier = bank.modifier[i]
    base = score[:, 2] + .36 * modifier[:, 0]
    mu = base[:, None] + .72 * score[:, 3:7] + .28 * modifier[:, 1:5]
    sd = .13 + 1.18 * torch.sigmoid(score[:, 7:8] + bank.width - .61)
    odds = (torch.logsumexp(F.logsigmoid((mu - .5) / sd), 1)
            - torch.logsumexp(F.logsigmoid((-.5 - mu) / sd), 1))
    return torch.cat((base[:, None], mu, sd, odds[:, None], score[:, :2]), 1)


class Preference(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = nn.Sequential(nn.LayerNorm(896), nn.Linear(896, 192), nn.SiLU(),
                               nn.Dropout(.18), nn.Linear(192, 96))
        self.p = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 144), nn.SiLU(),
                               nn.Dropout(.12), nn.Linear(144, 96))
        self.value = nn.Sequential(nn.Linear(24, 64), nn.SiLU(), nn.Linear(64, 1))
        self.mix = nn.Sequential(nn.LayerNorm(288), nn.Linear(288, 96), nn.SiLU(),
                                 nn.Dropout(.16), nn.Linear(96, 1))
        self.a = nn.Linear(96, 1)
        self.b = nn.Linear(96, 1)
        self.strength = nn.Parameter(torch.tensor(.45))

    def forward(self, early, late, i, t):
        if self.training:
            raise RuntimeError("An evaluation-mode model is required.")
        first, second = (decode(bank, i, t) for bank in (early, late))
        base = .5 * (first[:, 0] + second[:, 0])
        theory = self.value(torch.cat((first, second), 1)).flatten()
        # Each embedding depends on only one axis. Evaluate it once, then gather.
        q = self.q(torch.cat((early.compound, late.compound), 1).float())[i]
        p = self.p(torch.cat((early.axis, late.axis), 1))[t]
        common = self.a(q).flatten() + self.b(p).flatten()
        cross = self.mix(torch.cat((q, p, 2 * q * p), 1)).flatten()
        return self.strength * base + (theory + common + cross)


def load_state(root, info, key):
    filename = (root / info[key]).resolve(strict=True)
    if not filename.is_relative_to(root) or filename.stat().st_size != info["bytes"]:
        raise ValueError("Unexpected checkpoint path or size.")
    checked(filename, info["sha256"])
    return torch.load(filename, weights_only=True, map_location="cpu")


class TransferScorer(ResponseScorer):
    """Use choice for comparisons within one drug, paired for comparisons within one receptor.

    Both score measured response. Neither score has affinity units. Library size
    and the results of the retrieval model have no influence on these margins.
    """

    def __init__(self, original_weights, heads, axis, *, arm="choice", chemistry_python=None):
        if arm not in ("choice", "paired"):
            raise ValueError("Unknown transfer objective.")
        spec = json.loads(checked(HERE / "transfer.json", PIN).read_bytes())
        base = json.loads(checked(BASE / "weights.json", spec["base_index_sha256"]).read_bytes())
        self.accessions = tuple(json.loads(checked(Path(axis), spec["axis"]).read_bytes()))
        self.index = {name: i for i, name in enumerate(self.accessions)}
        if len(self.index) != 2607 or len(self.accessions) != len(self.index):
            raise ValueError("Invalid receptor map.")
        if tuple(base["views"]) != chemistry.VIEWS:
            raise ValueError("Molecular channel mismatch.")
        self.chemistry_python = chemistry_python
        self.arm = arm
        first, second = Path(original_weights).resolve(strict=True), Path(heads).resolve(strict=True)
        self.models = []
        with torch.random.fork_rng(devices=[]):
            for seed in spec["seeds"]:
                models = []
                for step in (6, 18):
                    record, = [g for g in spec["backbones"] if g["epoch"] == step and g["seed"] == seed]
                    state = load_state(first, record, "name")
                    config = state["spec"]
                    if (state["epoch"] != step or config["seed"] != seed or config["model"] != "moleculeV"
                            or config["training"] != base["training_sha256"]
                            or config["axis"] != base["basis_sha256"]):
                        raise ValueError("Incorrect molecular model.")
                    net = MoleculeResponse()
                    net.load_state_dict(state["model"], strict=True)
                    models.append(net.eval())
                record, = [g for g in spec["heads"] if g["arm"] == arm and g["seed"] == seed]
                net = Preference()
                net.load_state_dict(load_state(second, record, "file"), strict=True)
                self.models.append((*models, net.eval()))

    def score_packed(self, packed, *, batch_size=32):
        if type(batch_size) is not int or not 1 <= batch_size <= 160:
            raise ValueError("Expected a molecular batch size of 1 to 160.")
        if not isinstance(packed, np.ndarray) or packed.dtype != np.uint8 or packed.ndim != 3:
            raise ValueError("Invalid packed fingerprints.")
        if packed.shape != (len(packed), 5, 256) or not len(packed):
            raise ValueError("Invalid fingerprint shape.")
        scores = []
        with torch.inference_mode():
            for block in torch.from_numpy(np.ascontiguousarray(packed)).split(batch_size):
                matrix = torch.zeros(len(block) * len(self.index), dtype=torch.float64)
                for early, late, read in self.models:
                    start, end = packet(early, block), packet(late, block)
                    for k in torch.arange(len(matrix)).split(8192):
                        matrix[k] += read(start, end, k // len(self.index), k % len(self.index)).double()
                scores.append((matrix / len(self.models)).view(len(block), -1).numpy())
        result = np.concatenate(scores)
        if not np.isfinite(result).all():
            raise RuntimeError("Non-finite measured-response margin.")
        return result
