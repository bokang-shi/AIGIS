"""Gated ranking over ragged candidate sets. Only training panels supervise within-assay response."""

from .base15 import K
from .base15 import classes
from .base15 import targets
from .bridge14 import layout
from .combine import BN
from .combine import BO
from .combine import GN
from .combine import GO
from .evaluate15 import panelids
from .poolview15 import PVIEW
from .receptor15 import state
from .receptor15 import staticextra
from .routes import input_data
from .space14 import D0
from .space14 import read
from torch import nn
from torch.nn import functional as fn
import json
import math
import numpy as np
import pandas as pd
import torch

SN = K / "setnet"


def configs(tag):
    a = dict(
        tag=tag,
        hidden=160,
        bs=128,
        depth=1,
        lr=0.0028,
        epochs=16,
        seed=14082,
        drop=0.18,
        source=[1.0, 3.25, 3.5],
        aux=1.0,
        list=0.95,
        obs=0.30,
        resp=0.55,
        weak=1.0,
        slope=0.48,
        mix=True,
        pair=0.12,
        top=0.0,
        decay=0.045,
        rare=0.0,
        span=0.98,
        noisy=0.022,
        kind="dense",
    )
    if tag == "linear":
        a.update(depth=0, mix=False, resp=0.38, epochs=13, seed=366)
    elif tag == "attend":
        pass
    elif tag == "focused":
        a.update(
            seed=7212,
            drop=0.21,
            top=0.68,
            list=0.42,
            epochs=13,
            weak=2.5,
            pair=0.55,
            resp=0.68,
            source=[1.0, 5.0, 3.75],
            slope=0.80,
        )
    elif tag == "generalise":
        a.update(
            seed=565,
            drop=0.29,
            depth=2,
            hidden=192,
            epochs=18,
            lr=0.0019,
            source=[1.0, 2.5, 7.5],
            slope=0.1,
            span=0.8,
            pair=0.05,
            rare=0.26,
        )
    elif tag == "joint":
        a.update(
            seed=677,
            drop=0.17,
            depth=1,
            hidden=192,
            epochs=17,
            mix=False,
            weak=1.5,
            source=[1.0, 3.75, 4.0],
            rare=0.14,
            lr=0.0023,
            span=0.8,
        )
    elif tag == "pharm":
        a.update(
            depth=1,
            seed=292,
            drop=0.25,
            list=0.5,
            aux=0.7,
            obs=0.6,
            resp=1.45,
            weak=2.0,
            pair=0.79,
            epochs=17,
            source=[1.0, 4.0, 2.0],
        )
    elif tag == "strict":
        a.update(
            depth=1,
            seed=3815,
            drop=0.28,
            epochs=18,
            lr=0.0023,
            obs=0.1,
            resp=0.2,
            pair=0.05,
            list=1.5,
            source=[0.18, 1.0, 6.0],
            slope=0.05,
        )
    else:
        raise ValueError(tag)
    return a


def gpu(v):
    return torch.as_tensor(v, device="cuda")


def preprocess(z, nn):
    # Log transform all rank inputs. Retain both between-expert disagreement and inverse rank gaps.
    z = z.float()
    ar = [
        nn.index(k)
        for k in BN + GN + ["W_min", "W_median", "G_min", "G_median", "best", "m_rank"]
    ]
    z[:, ar] = z[:, ar].clamp_min(1.0).log()
    # log masses for non-available ligands have a sentinel
    ar = [i for i, n in enumerate(nn) if n.startswith("ligand_")]
    z[:, ar] = z[:, ar].clamp(-45.0, 45.0)
    ix = [nn.index(u) for u in [BO, GO, "wide_deep", "expand_local", "m_rank", "best"]]
    b = z[:, ix]
    return torch.cat(
        [z, torch.exp(-b), (b == 0).float(), (0.14 - b).clamp(max=0.0, min=-1.8)], 1
    )


def columns(lab, device=True):
    cache, geo = state(lab, None, True)
    q = lab["q"]
    x = lab["t"]
    g = read(K / "arbitrary_graph.npz")
    z = None
    for filename in json.loads((PVIEW / "index.json").read_text()):
        d = read(PVIEW / filename)
        i = int(d["lo"])
        j = int(d["hi"])
        sub = q[i:j] - q[i]
        s = staticextra(cache, geo, sub, x[i:j], i, j, q[i])
        s.update(
            {"graph_" + n: g["x"][i:j, p] for p, n in enumerate(g["names"].tolist())}
        )
        names = d["names"].tolist() + list(s)
        zz = preprocess(gpu(np.column_stack([d["x"], *s.values()])), names)
        if z is None:
            z = zz.new_empty((len(q), zz.shape[1]))
            nn = names
        assert names == nn
        z[i:j] = zz
    assert z.isfinite().all()
    return z, nn


def pointer(q):
    off, l = layout(q)
    h = np.arange(l.max() + 1)[None, :]
    ix = off[:, None] + h
    ok = h < np.diff(np.r_[off, len(q)])[:, None]
    ix[~ok] = 0
    return gpu(ix.astype("i4")), gpu(ok)


def training(lab):
    m, t = input_data()
    q, x, h = lab["q"], lab["t"], lab["head"]
    y, w, cnt, rare, nlow = targets(q, x, t)
    a = classes(t)
    idx = read(D0 / "oof_series.npz", ["folds"])["folds"]
    v, mask = pointer(q)
    # Use a fixed random subset of up to 24 observed active-over-weak contrasts for large panels.
    pairs, l, r = panelids(q, x)
    order = np.random.default_rng(421).permutation(len(pairs))
    pq = pairs.q.to_numpy()[order]
    dd = pd.Series(pq).groupby(pq, sort=False).cumcount().values
    on = dd < 24
    u = np.zeros((3, len(cnt), 24), "i4")
    u[0, pq[on], dd[on]] = l[order[on]]
    u[1, pq[on], dd[on]] = r[order[on]]
    u[2, pq[on], dd[on]] = 1
    return idx, dict(
        q=gpu(q),
        idx=v,
        ok=mask,
        y=gpu(y.astype("f")),
        w=gpu(w.astype("f")),
        cnt=gpu(cnt.astype("f")),
        a=gpu(a),
        rare=gpu(rare.astype("f")),
        pairs=gpu(u).long(),
        dist=gpu(m["distW"]),
    )


class Attentive(nn.Module):
    def __init__(self, h, drop):
        super().__init__()
        self.pre = nn.LayerNorm(h)
        self.qkv = nn.Linear(h, 3 * h)
        self.ff = nn.Sequential(nn.Linear(h, h), nn.Dropout(drop * 0.68))
        self.res = nn.Sequential(
            nn.LayerNorm(h),
            nn.Linear(h, 2 * h),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(2 * h, h),
        )

    def forward(self, h, ok):
        B, N, D = h.shape
        q, k, v = (
            self.qkv(self.pre(h))
            .view(B, N, 3, 4, D // 4)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        att = fn.scaled_dot_product_attention(q, k, v, attn_mask=ok[:, None, None, :])
        u = h + self.ff(att.transpose(1, 2).reshape(B, N, D))
        return u + self.res(u) * 0.6


class SetNet(nn.Module):
    outputs = ["score", "response", "observation", "conditional", "weight", "direct"]

    def __init__(self, names, mu, sd, c):
        super().__init__()
        self.register_buffer("mu", mu)
        self.register_buffer("sd", sd)
        self.names = names
        self.width = h = c["hidden"]
        self.cfg = c
        self.gi = names.index(GO)
        self.bi = names.index(BO)
        self.stem = nn.Sequential(
            nn.Linear(len(mu), h),
            nn.LayerNorm(h),
            nn.SiLU(),
            nn.Dropout(c["drop"] * 0.53),
            nn.Linear(h, h),
        )
        self.blocks = nn.ModuleList(Attentive(h, c["drop"]) for _ in range(c["depth"]))
        self.read = nn.Sequential(
            nn.LayerNorm(h),
            nn.Linear(h, h),
            nn.SiLU(),
            nn.Dropout(c["drop"]),
            nn.Linear(h, 11),
        )

    def forward(self, x, ok):
        z = ((x - self.mu) / self.sd).clamp(-6.0, 6.0)
        if self.training and self.cfg["noisy"] > 0:
            z = z + self.cfg["noisy"] * torch.randn_like(z)
        h = self.stem(z)
        for block in self.blocks:
            h = block(h, ok)
        out = self.read(h)
        direct, obs, r, b, g, d = out[..., :6].unbind(-1)
        m = x[..., self.bi]
        n = x[..., self.gi]
        base = -1.42 * torch.minimum(m, n)
        obs = obs + 0.68 * base - 1.45
        conditional = obs + fn.logsigmoid(r)
        direct = direct + 0.62 * base - 1.95
        if self.cfg["mix"]:
            # Competing priors plus reporting times conditional response. Reliability varies by candidate and molecule.
            experts = torch.stack(
                [
                    b * 0.7 - 1.44 * m - 1.48,
                    g * 0.7 - 1.44 * n - 1.48,
                    direct,
                    conditional,
                ],
                -1,
            )
            gate = out[..., 6:10].log_softmax(-1)
            theta = gate[..., 0].exp() / (
                gate[..., 0].exp() + gate[..., 1].exp() + 1.0e-8
            )
            score = torch.logsumexp(gate + experts, -1) + 0.5 * d
        else:
            theta = m * 0.0 + 0.5
            score = direct + 0.35 * d
        return torch.stack([score, r, obs, conditional, theta, direct], -1)


def train_loss(out, ii, b, c):
    idx = b["idx"][ii]
    ok = b["ok"][ii]
    y = b["y"][idx] * ok
    w = b["w"][idx] * ok * (1 - y)
    ismeas = y + w
    cnt = b["cnt"][ii].clamp_min(1.0)
    a = b["a"][ii]
    z = out[..., 0]
    r = out[..., 1]
    obs = out[..., 2]
    z0 = z.masked_fill(~ok, -1.0e4)
    wq = b["wt"][ii]
    zpos = y.sum(1).clamp_min(1.0)
    nobs = ismeas.sum(1).clamp_min(1.0)
    # Correct for missing activity only in measured response, never assign "unknown" to the weak class.
    loss_rec = (
        fn.binary_cross_entropy_with_logits(z, y, reduction="none")
        * ok
        * (1.0 + w * (c["weak"] - 1.0))
        * (1.0 + c["rare"] * b["rare"][idx])
    ).sum(1)
    loss_obs = (
        fn.binary_cross_entropy_with_logits(obs, ismeas, reduction="none") * ok
    ).sum(1)
    loss_resp = (
        fn.binary_cross_entropy_with_logits(r, y, reduction="none") * ismeas
    ).sum(1)
    listwise = -(y * fn.log_softmax(z0, -1)).sum(1)
    rr = torch.logsumexp(z0.masked_fill(y > 0, -1.0e4) / 0.54, 1) - torch.logsumexp(
        z0.masked_fill(y == 0, -1.0e4) / 0.54, 1
    )
    front = torch.where(y.sum(1) > 0, fn.softplus(rr), 0.0)
    p = b["pairs"][:, ii]
    rank = z * 0.35 + r
    diff = rank.gather(1, p[0]) - rank.gather(1, p[1])
    pair = (fn.softplus(-diff) * p[2]).sum(1) / p[2].sum(1).clamp_min(1)
    main = (loss_rec * c["aux"] + listwise * c["list"] + c["top"] * front) * (
        b["cnt"][ii] > 0
    )
    aux = c["resp"] * loss_resp + c["obs"] * loss_obs + c["pair"] * pair
    return ((main + aux) * wq).mean()


def scaler(z, tr, fold, b):
    # Sample only training queries for the per-field transformation.
    rng = np.random.default_rng(10729 + fold)
    mask = b["ok"][tr]
    ii = b["idx"][tr][mask]
    subset = ii[gpu(rng.integers(0, len(ii), size=92000))]
    sd, mu = torch.std_mean(z[subset], dim=0)
    return mu, sd.clamp_min(0.04)


@torch.no_grad()
def predict(net, z, pointer, mask, g):
    net.eval()
    return torch.cat([net(z[pointer[i]], mask[i])[mask[i]] for i in g.split(384)])


def fit(c, j, idx, b, z, names, path):
    train = gpu(np.flatnonzero(idx != j))
    test = gpu(np.flatnonzero(idx == j))
    torch.manual_seed(c["seed"] + j * 73)
    b["wt"] = gpu(np.array(c["source"], "f"))[b["a"]] / b["cnt"].clamp_min(1.0).pow(
        c["slope"]
    )
    mu, sd = scaler(z, train, j, b)
    model = SetNet(names, mu, sd, c).cuda()
    if path.exists():
        model.load_state_dict(
            torch.load(path, map_location="cuda", weights_only=True)["state"]
        )
    else:
        opt = torch.optim.AdamW(
            model.parameters(), lr=c["lr"], weight_decay=c["decay"], fused=True
        )
        count = math.ceil(len(train) / c["bs"])
        schedule = torch.optim.lr_scheduler.OneCycleLR(
            opt,
            c["lr"],
            pct_start=0.14,
            total_steps=c["epochs"] * count,
            div_factor=6.0,
            final_div_factor=15.0,
            cycle_momentum=False,
        )
        for e in range(c["epochs"]):
            model.train()
            for i in train[torch.randperm(len(train), device="cuda")].split(c["bs"]):
                out = model(z[b["idx"][i]], b["ok"][i])
                L = train_loss(out, i, b, c)
                opt.zero_grad(set_to_none=True)
                L.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.5)
                opt.step()
                schedule.step()
            if e % 4 == 0 or e == c["epochs"] - 1:
                print(
                    "fold",
                    j,
                    "epoch",
                    e,
                    "loss",
                    float(L.detach()),
                    round(torch.cuda.max_memory_allocated() / 1.0e9, 2),
                    flush=True,
                )
                assert torch.isfinite(L)
        tmp = path.with_suffix(".tmp")
        torch.save(dict(state=model.state_dict(), cfg=c, names=names, fold=j), tmp)
        tmp.rename(path)
    return predict(model, z, b["idx"], b["ok"], test).cpu().numpy()
