"""For each query, let candidates compare evidence along biological and pharmacological relations."""

from . import graph15 as graph
from .base15 import K
from .base15 import classes
from .base15 import targets
from .bridge14 import layout
from .context15 import relations
from .context15 import shared
from .evaluate15 import panelids
from .setnet15 import gpu
from .space14 import read
from torch import nn
from torch.nn import functional as fn
import math
import numpy as np
import pandas as pd
import torch

ROOT = K / "message"

KEYS = ["fold", "homo", "function", "pathway", "activity", "seen", "success", "sign"]

N = 32


def config(tag):
    c = dict(
        tag=tag,
        heads=4,
        d=64,
        drop=0.31,
        lr=0.003,
        wd=0.08,
        pairs=0.46,
        ordering=1.0,
        entry=0.65,
        observed=0.15,
        cutoff=0.45,
        measured=0.27,
        h1=0.25,
        list=0.48,
        steps=9,
        bs=160,
        bio="real",
        anchor=0.0,
        joint=True,
        offset=True,
        score=0.62,
        rare=0.34,
        seed=74625,
    )
    if tag == "complete":
        pass
    elif tag == "fixed":
        c.update(bio="zero")
    elif tag == "shuffle":
        c.update(bio="perm")
    elif tag == "probe":
        c.update(joint=False, offset=False, steps=6)
    elif tag == "respond":
        c.update(
            d=96,
            drop=0.26,
            steps=14,
            pairs=1.45,
            measured=0.65,
            entry=0.28,
            observed=0.12,
            ordering=0.55,
            cutoff=0.15,
            seed=369811,
            score=1.0,
        )
    elif tag == "first":
        c.update(
            d=80,
            steps=11,
            h1=1.10,
            pairs=0.18,
            entry=0.25,
            measured=0.10,
            ordering=1.28,
            cutoff=0.08,
            list=0.85,
            seed=195692,
            drop=0.25,
        )
    elif tag == "entry":
        c.update(
            d=80,
            steps=10,
            entry=1.1,
            ordering=0.32,
            cutoff=1.85,
            observed=0.22,
            rare=0.75,
            seed=1946,
            drop=0.35,
        )
    elif tag == "budget":
        c.update(
            d=64,
            steps=9,
            entry=0.75,
            ordering=0.58,
            cutoff=1.12,
            measured=0.17,
            score=0.06,
            rare=0.15,
            seed=22415,
        )
    elif tag == "reset":
        c.update(
            steps=12, d=96, drop=0.28, anchor=0.42, pairs=0.40, score=0.35, seed=846131
        )
    else:
        raise KeyError(tag)
    return c


def graphbank(eras=("all", "early")):
    out = []
    for era in eras:
        r = relations(era)
        M = gpu(np.stack([r[k] for k in KEYS], -1).astype("f", copy=False))
        # Bounded variance stabilisation for very sparse biological evidence.
        M[..., 4:6] = torch.sqrt(M[..., 4:6].clamp_min(0.0))
        M[..., 6:] *= 2.0
        out.append(M)
    x = torch.stack(out)
    relations.cache_clear()
    shared.cache_clear()
    return x


def molecular_top(tag, ix):
    a = []
    for era in ("all", "early"):
        z = read(K / "joint" / tag / era / "pred1.npz", ["score", "names"])
        a.append(z["score"])
    return dict(zip(z["names"], np.concatenate(a)[ix].transpose(2, 0, 1)))


def additions(X, J, B):
    if J is not None:
        for k, f in J.items():
            X["co_" + k] = f
            if k in ("common", "select", "medicinal", "broad", "focus", "conditional"):
                X["co_" + k + "_gap"] = f - f.max(axis=1)[:, None]
        X["incongruent"] = J["focus"] - X["D_best"]
        X["unclear"] = J["response"] - X["H_selectivity"]
    if B is not None:
        for j, key in enumerate(("admit", "rank", "possibility", "against")):
            X["bio_" + key] = B[..., j]
    return X


def annotation(v, ix, y, fold):
    q, t = v["q"], v["t"]
    yy, weak, cnt, rare, _ = targets(q, t, y)
    t0 = t[ix]
    p = panelids(q, t)
    r, a, b = p
    ip = np.full(len(t), -1, "i2")
    ip[ix] = np.arange(ix.shape[1])
    first = layout(q)[0][r.q]
    aa = ip[first + a]
    bb = ip[first + b]
    use = (aa >= 0) & (bb >= 0)
    pairs = np.zeros((len(ix), 3, 48), "i4")
    pq = r.q.to_numpy()[use]
    ii = np.random.default_rng(6251).permutation(len(pq))
    pq = pq[ii]
    border = pd.Series(pq).groupby(pq, sort=False).cumcount().to_numpy()
    sel = border < 48
    pairs[pq[sel], 0, border[sel]] = aa[use][ii][sel]
    pairs[pq[sel], 1, border[sel]] = bb[use][ii][sel]
    pairs[pq[sel], 2, border[sel]] = 1
    print("ordered measured constraints", int(pairs[:, 2].sum()))
    src = classes(y)
    return dict(
        fold=gpu(fold.astype("i4")),
        target=gpu(graph.global_to_shared[t0].astype("i8")),
        pairs=gpu(pairs).long(),
        era=gpu((src == 2).astype("i8")),
        balance=gpu(np.choose(src, [1.0, 3.3, 2.95]).astype("f")),
        y=gpu(yy[ix]).float(),
        w=gpu(weak[ix]).float(),
        cnt=gpu(cnt.astype("f")),
        rare=gpu(rare[ix]).float(),
    )


class Arbitration(nn.Module):
    def __init__(self, names, mu, sd, c):
        super().__init__()
        d = c["d"]
        h = c["heads"]
        self.c = c
        self.h = h
        self.register_buffer("mu", mu)
        self.register_buffer("sd", sd)
        self.register_buffer("offdiag", ~torch.eye(N, dtype=torch.bool))
        self.names = names
        self.register_buffer(
            "perm",
            torch.tensor(
                np.random.default_rng(31457).permutation(graph.T), dtype=torch.long
            ),
        )
        self.base = nn.Sequential(
            nn.Linear(len(names), d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Dropout(c["drop"] * 0.52),
            nn.Linear(d, d),
            nn.SiLU(),
        )
        self.qkv = nn.Linear(d, d * 3, bias=False)
        self.bias = nn.Linear(len(KEYS), h, bias=False)
        self.aff = nn.Linear(len(KEYS), h)
        self.query = nn.Linear(d, h)
        self.boost = nn.Parameter(torch.tensor([0.62, 0.46, 0.92, 0.58]))
        self.gate = nn.Sequential(
            nn.Linear(2 * d + 3 * h + 4, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Dropout(c["drop"]),
            nn.Linear(d, 12),
        )
        self.gate[-1].weight.data.mul_(0.32)
        self.gate[-1].bias.data.zero_()

    def forward(self, x, t, era, edges):
        def val(s):
            return x[:, :, self.names.index(s)]

        c = self.c
        h = self.h
        loc = val("budget")
        rank = val("front")
        raw = val("H_selectivity")
        seen = val("D_recorded")
        z = self.base(((x - self.mu) / self.sd).clamp(-6, 6))
        B, L, D = z.shape
        if c["bio"] == "perm":
            t = self.perm[t]
        if c["bio"] == "zero":
            e = z.new_zeros((B, L, L, len(KEYS)))
        else:
            e = edges[era[:, None, None], t[:, None, :], t[:, :, None]]
        q, k, v = [
            a.view(B, L, h, D // h).transpose(1, 2) for a in self.qkv(z).chunk(3, -1)
        ]
        votes = torch.stack((rank, loc, seen, seen + fn.logsigmoid(raw)), dim=1)
        votes = votes - votes.amax(2, keepdim=True)
        wq = torch.sigmoid(self.query(z)).transpose(1, 2)[:, :, :, None]
        interaction = (q @ k.transpose(2, 3)) / math.sqrt(D // h)
        evidence = self.bias(e).permute(0, 3, 1, 2)
        msg = (interaction + (0.5 + 2.0 * wq) * evidence) + self.boost[
            None, :, None, None
        ] * votes[:, :, None, :]
        attn = torch.softmax(msg.masked_fill(~self.offdiag, -1.0e4), dim=-1)
        result = (attn @ v).transpose(1, 2).reshape(B, L, D)
        rel = (attn * evidence).sum(-1).transpose(1, 2)
        certainty = attn.amax(-1).transpose(1, 2)
        sign = (
            (attn * torch.tanh(self.aff(e).permute(0, 3, 1, 2))).sum(-1).transpose(1, 2)
        )
        residuals = torch.stack(
            (rank - loc, raw - seen, val("D_measured") - raw, val("expected") - rank),
            dim=2,
        )
        p = self.gate(torch.cat([z, result, rel, certainty, sign, residuals * 0.25], 2))
        response = raw + p[:, :, 2]
        obs = seen + p[:, :, 3]
        crit = obs + fn.logsigmoid(response)

        def adjust(x, delta, extra):
            xx = torch.stack(extra, 2)
            diff = xx - x[:, :, None]
            return (
                x
                + delta
                + 0.48
                * (
                    (diff - diff.mean(1, keepdim=True)).clamp(-5.0, 5.0)
                    * torch.tanh(
                        p[:, :, 4 if x is rank else 8 : 8 if x is rank else 12]
                    )
                ).sum(2)
            )

        inner = val("co_select") if c["joint"] else val("mix")
        anchor = c["anchor"]
        m = adjust(loc, p[:, :, 0], (rank, crit, val("D_best"), inner))
        b = adjust(rank, p[:, :, 1], (loc, crit, val("D_first"), inner))
        if anchor:
            m = (1.0 - anchor) * m + anchor * crit
        return m, b, response, obs


def cost(net, index, h, graph):
    c = net.c
    d = {k: z[index] for k, z in h.items() if k != "fold"}
    m, b, r, o = net(d["X"], d["target"], d["era"], graph)
    y, w = d["y"], d["w"] * (1.0 - d["y"])
    obs = y + w
    n = y.sum(1)
    p = n.clamp_min(1)
    a = obs.sum(1).clamp_min(1)

    def binary(z, x):
        return fn.binary_cross_entropy_with_logits(z, x, reduction="none")

    need = (n > 0).float()
    activity = (binary(m, y) * (1 + c["rare"] * d["rare"] + c["score"] * w)).sum(1)
    ordered = -(fn.log_softmax(b, dim=1) * y).sum(1) / p
    hi = torch.logsumexp(b.masked_fill(y < 0.5, -1.0e4) * 2.0, 1) - torch.logsumexp(
        b.masked_fill(y > 0.5, -1.0e4) * 2.0, 1
    )
    first = fn.softplus(-hi)
    unassigned = m.masked_fill(y > 0.5, -1.0e4)
    tenth = torch.topk(unassigned, 10, 1).values[:, 9]
    # Move positive entries from either side of the selection boundary with a broad gradient.
    cutoff = (fn.softplus(1.0 + tenth[:, None] - m) * y).sum(1) / p
    mass = (binary(r, y) * obs).sum(1) / a
    observable = binary(o, obs).sum(1) / a
    j, k, ok = d["pairs"].unbind(1)
    val = 0.29 * b + 0.71 * r
    v = fn.softplus(val.gather(1, k) - val.gather(1, j))
    local = (v * ok).sum(1) / ok.sum(1).clamp_min(1)
    z = (
        c["entry"] * activity / p
        + c["ordering"] * (c["h1"] * first + c["list"] * ordered)
        + c["cutoff"] * cutoff
    ) * need
    z = z + c["pairs"] * local + c["measured"] * mass + c["observed"] * observable
    return (z * d["balance"]).mean()


@torch.no_grad()
def infer(model, h, matrix, ids):
    model.eval()
    out = []
    for i in ids.split(384):
        y = model(h["X"][i], h["target"][i], h["era"][i], matrix)
        out.append(torch.stack(y, 2).cpu())
    return torch.cat(out).numpy()


def fit(c, names, h, matrix, j, folder):
    seed = c["seed"] + 301 * j
    torch.manual_seed(seed)
    tr = torch.where(h["fold"] != j)[0]
    te = torch.where(h["fold"] == j)[0]
    path = folder / f"fold{j}.pt"
    sub = h["X"][tr]
    sd, mu = torch.std_mean(sub, (0, 1))
    del sub
    net = Arbitration(names, mu, sd.clamp_min(0.03), c).cuda()
    if path.exists():
        save = torch.load(path, map_location="cuda", weights_only=True)
        assert save["names"] == names and save["cfg"] == c
        net.load_state_dict(save["state"])
    else:
        opt = torch.optim.AdamW(
            net.parameters(), lr=c["lr"], weight_decay=c["wd"], fused=True
        )
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt,
            c["lr"],
            epochs=c["steps"],
            steps_per_epoch=math.ceil(len(tr) / c["bs"]),
            pct_start=0.16,
            cycle_momentum=False,
        )
        for e in range(c["steps"]):
            net.train()
            for z in tr[torch.randperm(len(tr), device="cuda")].split(c["bs"]):
                loss = cost(net, z, h, matrix)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                sched.step()
        print(c["tag"], j, "loss", float(loss.detach()))
        assert torch.isfinite(loss)
        tmp = path.with_suffix(".partial")
        torch.save(dict(state=net.state_dict(), names=names, cfg=c), tmp)
        tmp.rename(path)
    return te.cpu().numpy(), infer(net, h, matrix, te)
