"""Train the seven-output General experts used by the Phase XV selector.

The masked private registry supplies the *same* ordered per-endpoint records as
the source-audited CB, CBP23 and fixed-sharing contrastive training recipes.
For fastdecision the sharing matrix is materialised only at export.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .assets import TARGETS, Assets, read, sha256
from .encoders import matmul
from .engine import fingerprint_input
from .objectives import Task
from .training_data import _packed_measured

_NAMES = {
    "cb": "dm_clean_CB",
    "expanded": "dm_clean_CBP",
    "fastdecision": "route_fastdecision",
    "early": "panel_clean_CBP21",
    "earlier_fastdecision": "route_earlier_fastdecision",
}
EARLY = ("early", "earlier_fastdecision")
SEEDS = (3401, 3402, 3403)


def recipe(name, seed):
    if seed not in SEEDS or name not in _NAMES:
        raise ValueError("Unknown General expert or seed")
    config = dict(
        name=f"{_NAMES[name]}_{seed}",
        seed=seed,
        parts="CB" if name == "cb" else "CBP23",
        network=dict(width=1024, inner=512, drop=0.36, general=True),
        epochs=15,
    )
    if name in EARLY:
        config["parts"] = "CBP21"
    if not name.endswith("fastdecision"):
        config.update(fit="grouped_endpoint", bs=1024, lr=0.003, alpha=1.8)
    else:
        share = dict(mode="fixed", b=0.7, amplitude=0.75, tasks=[0, 1, 2, 3])
        training = dict(
            **share,
            ordinal=0.5,
            drug=65536,
            assay=0,
            pub=0.0,
            mix=0.35,
            boost=0.0,
            flip=False,
            sign="within",
            bs=2048,
            lr=0.004,
            alpha=1.8,
            drop=0.36,
            epochs=15,
            width=1024,
            inner=512,
            decay=0.025,
            pressure=1.0,
            source=0.0,
            obs=0.55,
            gap=0.5,
            ord_step=2.0,
            mixrank=0.5,
            swap=0.0,
            couple=0.0,
            actual=0.5,
            kind="same_assays",
            identify=0.0,
        )
        config.update(
            fit="phase13_prior" if name in EARLY else "phase13_shared",
            sharing=share,
            training=training,
        )
    return config


class Direct(nn.Module):
    """Two hidden layers and seven blocks, each indexed by the same protein ID."""

    def __init__(self, shared=False):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(10240, 1024, bias=False),
            nn.BatchNorm1d(1024),
            nn.SiLU(),
            nn.Dropout(0.36),
            nn.Linear(1024, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.SiLU(),
            nn.Dropout(0.36 * 0.72),
        )
        self.head = nn.Linear(512, TARGETS * 7)
        self.shared = shared

    def weights(self, j):
        bank = self.head.weight.view(7, TARGETS, -1)
        if self.shared and j < 4:
            return torch.add(bank[j] * math.sqrt(1.0 - 0.7**2), bank[6], alpha=0.7)
        return bank[j]

    def task(self, h, j):
        return F.linear(h, self.weights(j), self.head.bias.view(7, TARGETS)[j])

    def predict_h(self, h):
        if not self.shared:
            return self.head(h).view(len(h), 7, TARGETS)
        active_observed = torch.stack([self.task(h, j) for j in range(4)], dim=1)
        other = F.linear(
            h, self.head.weight[4 * TARGETS :], self.head.bias[4 * TARGETS :]
        )
        return torch.cat([active_observed, other.view(len(h), 3, TARGETS)], dim=1)

    def forward(self, x):
        return self.predict_h(self.body(fingerprint_input(x)))

    @torch.no_grad()
    def export(self, materialise=True):
        state = {
            key: value.detach().cpu().numpy()
            for key, value in self.state_dict().items()
        }
        if self.shared and materialise:
            state["head.weight"] = (
                torch.cat([self.weights(j) for j in range(7)]).cpu().numpy()
            )
        return state


def registry(assets, name):
    if name in EARLY:
        # Keep the through-2021 ordinals and contrasts on their own aliases.
        path = assets.outputs.parent.parent / "reference21/inputs.npz"
        early = read(path, "ref", "pat", "ledger", "questions")
        patent = read(assets.expansion / "library_P21.npz", "id")["id"][early["pat"]]
        y = early["ledger"]
        if y.shape != (1369772, 4) or len(patent) != 174020:
            raise ValueError("Unexpected calibration reference")
        return dict(
            raw=early["ref"],
            patid=patent,
            y=y[np.argsort(y[:, 0], kind="stable")],
            alias=y[y[:, 1] < 2],
            questions=early["questions"],
            refhash=sha256(path),
        )
    data = read(assets.mol / "mapping.npz", "raw", "patid", "y")
    base = len(data["raw"])
    if (
        base != 423887
        or len(data["patid"]) != 234473
        or data["y"].shape != (1453140, 4)
    ):
        raise ValueError("Wrong masked ligand registry")
    if name == "cb":
        data["y"] = data["y"][data["y"][:, 0] < base]
        data["patid"] = data["patid"][:0]
    y = data["y"]
    if len(y) != (1138449 if name == "cb" else 1453140) or (np.diff(y[:, 0]) < 0).any():
        raise ValueError("General training masks differ from the selected panel")
    return data


def contrast_inputs(assets, data):
    """Restore alias order for pair sampling and ligand order for ordinal supervision."""
    if "alias" in data:
        y = data["alias"]
        pairs = read(
            assets.outputs.parent.parent / "reference21/molecule.npz",
            "hi",
            "lo",
            "mixed",
            "thresholds",
            "block",
        )
        if len(pairs["hi"]) != 303525:
            raise ValueError("Unexpected through-2021 contrast count")
        np.testing.assert_array_equal(y[pairs["hi"], :2], y[pairs["lo"], :2])
        np.testing.assert_array_equal(y[:, 3], data["questions"][:, 3])
        order = np.argsort(y[:, 0], kind="stable")
        np.testing.assert_array_equal(y[order], data["y"][data["y"][:, 1] < 2])
        ordinal = [
            data["questions"][order[y[order, 1] == i]].astype("f") for i in range(2)
        ]
        return y[:, :3].astype("i8"), ordinal, pairs
    ledger = read(
        assets.expansion / "assay_evidence/thresholds.npz",
        "alias",
        "threshold",
        "questions",
    )
    np.testing.assert_array_equal(ledger["threshold"], 10.0 ** np.arange(6))
    y = ledger["alias"]
    questions = ledger["questions"]
    np.testing.assert_array_equal(questions[:, 3], y[:, 3])
    c = read(assets.expansion / "library_C.npz", "id")["id"]
    pp = read(assets.expansion / "library_P23.npz", "id")["id"]
    mask = read(assets.expansion / "drugmatrix/allowP.npz", "far")["far"]
    patent = np.flatnonzero(mask)
    np.testing.assert_array_equal(pp[patent], data["patid"])
    first = y[:, 0] < 1000000
    mol = c[y[first, 0]]
    y[first, 0] = np.searchsorted(data["raw"], mol)
    np.testing.assert_array_equal(data["raw"][y[first, 0]], mol)
    mol = y[~first, 0] - 1000000
    loc = np.searchsorted(patent, mol)
    np.testing.assert_array_equal(patent[loc], mol)
    y[~first, 0] = loc + len(data["raw"])
    order = np.argsort(y[:, 0], kind="stable")
    np.testing.assert_array_equal(y[order], data["y"][data["y"][:, 1] != 2])
    ordinal = [questions[order[y[order, 1] == i]].astype("f") for i in range(2)]
    pairs = read(
        assets.outputs.parent.parent / "contrast/molecule.npz",
        "hi",
        "lo",
        "mixed",
        "thresholds",
        "block",
    )
    if len(pairs["hi"]) != 322315:
        raise ValueError("Unexpected within-compound contrast count")
    np.testing.assert_array_equal(y[pairs["hi"], :2], y[pairs["lo"], :2])
    return y[:, :3], ordinal, pairs


def sample_contrasts(nums, pairs, seed, epoch, device):
    """65,536 train-only comparisons, with replacement, on a separate RNG stream."""
    rng = np.random.default_rng(seed * 931117 + epoch * 13 + len("molecule"))
    w = np.bincount(pairs["block"])[pairs["block"]].astype(float) ** -0.65
    n = round(65536 * 0.35)
    selected = []
    for size, mixed in ((65536 - n, True), (n, False)):
        p = w * (pairs["mixed"] == mixed)
        selected.append(rng.choice(len(p), size=size, replace=True, p=p / p.sum()))
    index = np.concatenate(selected)
    rng.shuffle(index)
    high = nums[pairs["hi"][index]]
    low = nums[pairs["lo"][index]]
    weight = 1.0 + 0.5 * (np.minimum(pairs["thresholds"][index], 3).astype("f") - 1.0)
    weight /= weight.mean()
    x = [
        torch.as_tensor(a, device=device)
        for a in (high[:, 0], high[:, 1], high[:, 2], low[:, 2], weight)
    ]
    for start in range(0, len(index), 2048):
        yield tuple(t[start : start + 2048] for t in x)


def ordinary_loss(model, h, endpoint, batch, ordinal=None):
    row, t, y, w, aw, ix = batch

    def nll(j, weight):
        logp = F.log_softmax(model.task(h, j), dim=1, dtype=torch.float32)
        return -(logp[row, t] * weight).sum()

    active = nll(6 if endpoint == 2 else endpoint, aw)
    if endpoint == 2:
        return active / len(h)
    observed = nll(2 + endpoint, w)
    j = (4 + endpoint) * TARGETS + t
    z = (h.index_select(0, row) * model.head.weight.index_select(0, j)).sum(
        1
    ) + model.head.bias.index_select(0, j)
    cost = F.binary_cross_entropy_with_logits(z.float(), y, reduction="none")
    if ordinal is not None:
        v = ordinal[ix]
        shift = 2.0 * (torch.arange(6, device=h.device, dtype=torch.float32) - 3.0)
        penalties = F.binary_cross_entropy_with_logits(
            z.float()[:, None] + shift, v.clamp_min(0), reduction="none"
        )
        valid = (v >= 0).float()
        cost = cost + 0.5 * ((penalties * valid).sum(1) / valid.sum(1) - cost)
    values = torch.stack((active, observed, (cost * w).sum())) / len(h)
    return values[0] + 0.55 * values[1] + 1.8 * values[2]


def comparison_loss(model, h, batch, counts):
    endpoint, left, right, weight = batch
    i = (endpoint + 4) * TARGETS + left
    j = (endpoint + 4) * TARGETS + right
    p = model.head
    difference = (
        (h * p.weight.index_select(0, i)).sum(1)
        - (h * p.weight.index_select(0, j)).sum(1)
        + p.bias[i]
        - p.bias[j]
    ).float()
    scores = model.predict_h(h).float()
    available = counts[:, 0] > 0
    observed = counts.sum(1) > 0
    a = scores[:, :2].masked_fill(~available[:2], -100.0)
    o = scores[:, 2:4].masked_fill(~observed[:2], -100.0)
    y = scores[:, 4:6].masked_fill(~observed[:2], 0.0)
    g = scores[:, 6].masked_fill(~observed[2], -100.0)
    ep = F.log_softmax(0.6 * a + 0.4 * (o + F.logsigmoid(y)), dim=2)
    general = torch.logsumexp(
        torch.cat([ep, F.log_softmax(g, dim=1)[:, None]], dim=1), dim=1
    ) - math.log(3.0)
    row = torch.arange(len(h), device=h.device)
    general_loss = F.softplus(general[row, right] - general[row, left])
    ep_loss = F.softplus(ep[row, endpoint, right] - ep[row, endpoint, left])
    valid = available[endpoint, left] & available[endpoint, right]
    extra = general_loss + 0.5 * valid.float() * (ep_loss - general_loss)
    return 1.8 * ((F.softplus(-difference) + 0.5 * extra) * weight).mean()


def fit(root, destination, name, seed, device):
    with matmul("high" if torch.device(device).type == "cuda" else "highest"):
        _fit(root, destination, name, seed, device)


def _fit(root, destination, name, seed, device):
    cfg = recipe(name, seed)
    opt_cfg = cfg.get("training", cfg)
    shared = name.endswith("fastdecision")
    bs, lr = opt_cfg["bs"], opt_cfg["lr"]
    assets = Assets(root)
    data = registry(assets, name)
    y = data["y"]
    count = np.zeros((3, 2, TARGETS), np.int32)
    np.add.at(count, (y[:, 1], 1 - y[:, 3], y[:, 2]), 1)
    counts = torch.as_tensor(count, device=device)
    tasks = [Task(y[y[:, 1] == i], dev=device) for i in range(3)]
    if shared:
        nums, questions, pairs = contrast_inputs(assets, data)
        ordinal = [torch.as_tensor(a, device=device) for a in questions] + [None]
        for task in tasks[:2]:
            task.extras[4] = torch.arange(len(task.extras[0]), device=device)
    else:
        ordinal = [None] * 3
    n = len(data["raw"]) + len(data["patid"])
    bits = torch.empty((n, 5, 256), dtype=torch.uint8, device=device)
    _packed_measured(assets, data, bits)
    steps = sum(math.ceil(t.n / bs) for t in tasks) + (32 if shared else 0)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Direct(shared).to(device)
    opt = torch.optim.AdamW(
        net.parameters(), lr=lr, weight_decay=0.025, fused=bits.is_cuda
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=lr,
        epochs=15,
        steps_per_epoch=steps,
        pct_start=0.09,
        div_factor=8.0,
        final_div_factor=15.0,
    )
    for epoch in range(1, 16):
        batches = [
            (e, b) for e, task in enumerate(tasks) for b in task.batches(bs, rng)
        ]
        if shared:
            batches.extend(
                (3, b) for b in sample_contrasts(nums, pairs, seed, epoch, device)
            )
        if len(batches) != steps:
            raise ValueError("Unexpected number of training batches")
        rng.shuffle(batches)
        avg = torch.zeros((), device=device)
        for e, batch in batches:
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bits.is_cuda):
                h = net.body(fingerprint_input(bits.index_select(0, batch[0])))
                if e == 3:
                    loss = comparison_loss(net, h, batch[1:], counts)
                else:
                    loss = ordinary_loss(net, h, e, batch[1:], ordinal[e])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            scheduler.step()
            avg.add_(loss.detach() / steps)
        if not torch.isfinite(avg):
            raise FloatingPointError(f"Non-finite training loss at epoch {epoch}")
        print(cfg["name"], epoch, float(avg), flush=True)
    if shared:
        cfg["materialised"] = name == "fastdecision"
        if name in EARLY:
            cfg["reference_sha256"] = data["refhash"]
    cfg["completed"] = cfg["epochs"]
    out = destination / "final.npz"
    with out.open("xb") as stream:
        np.savez(
            stream,
            **net.export(materialise=name == "fastdecision"),
            _cfg=np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), np.uint8),
        )
    print(out, flush=True)


def checkpoint(root, name, seed):
    a = Assets(root)
    phase = a.outputs.parent.parent if name.endswith("fastdecision") else a.expansion
    return phase / "fits" / recipe(name, seed)["name"] / "final.npz"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument(
        "output", type=Path, help="New parent directory for refitted experts"
    )
    p.add_argument("name", choices=list(_NAMES))
    p.add_argument("--seed", required=True, type=int, choices=SEEDS)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    if args.output.resolve().is_relative_to(args.root.resolve()):
        raise ValueError("Supply a new output directory outside the reference tree")
    destination = checkpoint(args.output, args.name, args.seed).parent
    destination.mkdir(parents=True, exist_ok=False)
    with (
        torch.cuda.device(args.device)
        if torch.device(args.device).type == "cuda"
        else torch.device("cpu")
    ):
        fit(args.root, destination, args.name, args.seed, args.device)


if __name__ == "__main__":
    main()
