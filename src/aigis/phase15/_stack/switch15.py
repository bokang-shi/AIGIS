"""Conditional rank arbitration with differentiable precisions and mass at ten."""

from .base15 import K
from .relset15 import infer
from torch import nn
from torch.nn import functional as fn
import math
import torch

SW = K / "switch"


def config(tag):
    c = dict(
        tag=tag,
        d=128,
        heads=8,
        steps=10,
        drop=0.28,
        bs=168,
        seed=75584,
        lr=0.0021,
        wd=0.080,
        ap=1.15,
        ce=0.53,
        first=0.51,
        reset=0.35,
        budget=0.52,
        pair=0.36,
        sel=0.26,
        obs=0.18,
        gamma=0.46,
        rare=0.50,
        scale=0.58,
        bio=True,
        joint=True,
        offset=True,
        depth=1,
        temp=0.48,
        weight=0.27,
    )
    if tag == "precision":
        pass
    elif tag == "wide":
        c.update(
            d=176,
            steps=14,
            bs=192,
            drop=0.32,
            seed=85240,
            lr=0.0015,
            ap=0.84,
            ce=0.61,
            first=0.79,
            pair=0.61,
            budget=0.40,
            reset=0.20,
            depth=2,
            weight=0.35,
            rare=0.22,
            scale=0.68,
        )
    elif tag == "threshold":
        c.update(
            seed=83591,
            rare=0.86,
            ap=0.45,
            ce=0.15,
            first=0.24,
            sel=0.12,
            pair=0.31,
            budget=1.65,
            temp=0.72,
            weight=0.76,
            wd=0.13,
            lr=0.0027,
            steps=11,
            scale=0.48,
            reset=0.80,
        )
    elif tag == "conditional":
        c.update(
            d=112,
            seed=847153,
            drop=0.25,
            lr=0.0019,
            ap=0.37,
            ce=0.21,
            first=0.31,
            sel=1.15,
            pair=2.85,
            obs=0.55,
            budget=0.34,
            rare=0.18,
            weight=0.78,
            steps=16,
            reset=0.05,
            gamma=0.18,
            scale=0.43,
        )
    elif tag == "cold":
        c.update(
            d=112,
            lr=0.00252,
            seed=42187,
            ap=0.79,
            ce=0.50,
            first=0.49,
            reset=0.50,
            rare=1.75,
            gamma=0.81,
            weight=0.38,
            budget=0.84,
            steps=11,
            drop=0.36,
            scale=0.65,
        )
    elif tag == "unlinked":
        c.update(bio=False)
    elif tag == "pilot":
        c.update(steps=1)
    else:
        raise KeyError(tag)
    return c


class Exchange(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c["d"]
        h = c["heads"]
        self.h = h
        self.query = nn.Linear(d, 3 * d, bias=False)
        self.relation = nn.Linear(8, h * 2, bias=False)
        self.importance = nn.Linear(d, h)
        self.relative = nn.Sequential(
            nn.Linear(2 * d + 3 * h, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Dropout(c["drop"] * 0.78),
            nn.Linear(d, d),
        )
        self.norm = nn.LayerNorm(d)

    def forward(self, z, e, votes, off):
        b, n, d = z.shape
        h = self.h
        q, k, v = [
            w.reshape(b, n, h, d // h).transpose(1, 2)
            for w in self.query(z).chunk(3, 2)
        ]
        r, m = [a.permute(0, 3, 1, 2) for a in self.relation(e).chunk(2, 3)]
        s = self.importance(z).transpose(1, 2).sigmoid().unsqueeze(3)
        score = q @ k.transpose(-2, -1) / math.sqrt(d // h)
        score = score + (1.0 + 2.0 * s) * r + 0.7 * votes.transpose(1, 2).unsqueeze(2)
        a = torch.softmax(score.masked_fill(~off, -1.0e4), dim=3)
        x = (a @ v).transpose(1, 2).reshape(b, n, d)
        per = torch.cat(
            [(a * r).sum(3), (a * torch.tanh(m)).sum(3), a.amax(3)], dim=1
        ).transpose(1, 2)
        return self.norm(z + self.relative(torch.cat([z, x, per], 2)))


class Switcher(nn.Module):
    def __init__(self, names, mu, sd, c):
        super().__init__()
        self.c = c
        self.names = names
        d = c["d"]
        self.register_buffer("mu", mu)
        self.register_buffer("sd", sd)
        self.register_buffer("offdiag", ~torch.eye(32, dtype=torch.bool))
        self.trunk = nn.Sequential(
            nn.Linear(len(names), d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Dropout(c["drop"] * 0.50),
            nn.Linear(d, d),
            nn.LayerNorm(d),
            nn.SiLU(),
        )
        self.net = nn.ModuleList([Exchange(c) for _ in range(c["depth"])])
        self.panel = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, 16))
        self.head = nn.Sequential(
            nn.Linear(2 * d + 16, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Dropout(c["drop"]),
            nn.Linear(d, 24),
        )
        self.head[-1].weight.data.mul_(0.21)
        self.head[-1].bias.data.zero_()
        self.register_buffer(
            "prior",
            torch.tensor(
                [
                    1.25,
                    0.35,
                    0.0,
                    0.0,
                    0.48,
                    0.17,
                    -0.66,
                    -0.18,
                    0.2,
                    1.30,
                    0.32,
                    0.15,
                    0.42,
                    0.37,
                    -0.67,
                    -0.48,
                ]
            ),
        )

    def forward(self, x, t, era, edges):
        def val(name):
            return x[:, :, self.names.index(name)]

        b = val("budget")
        r = val("front")
        o = val("D_recorded")
        cond = val("D_measured")
        u = val("H_selectivity")
        z0 = self.trunk(((x - self.mu) / self.sd).clamp(-5.0, 5.0))
        # Absolute logit temperature and intercept are distinct for these eight learners.
        a = torch.stack(
            (
                b,
                r,
                val("H_broad"),
                val("D_paper"),
                val("D_first"),
                o + fn.logsigmoid(cond),
                val("co_select"),
                b + val("bio_admit"),
            ),
            2,
        )
        a0 = a - a.mean(1, keepdim=True)
        scaled = a0 / (a0.square().mean(1, keepdim=True) + 0.45).sqrt()
        if self.c["bio"]:
            e = edges[era[:, None, None], t[:, None, :], t[:, :, None]]
        else:
            e = x.new_zeros((len(t), 32, 32, 8))
        z = z0
        for block in self.net:
            z = block(z, e, scaled, self.offdiag)
        q = self.panel(torch.cat((z.mean(1), z.amax(1)), 1))[:, None, :]
        g = self.head(
            torch.cat((z, z0, scaled, (a0 - a0.mean(2, keepdim=True)) * 0.43), 2)
        )
        bmix, rmix = (g[:, :, :16] + q + self.prior).chunk(2, 2)
        B = torch.softmax(bmix, 2)
        R = torch.softmax(rmix, 2)
        br = b - b.mean(1, keepdim=True)
        rr = r - r.mean(1, keepdim=True)
        resp = u + g[:, :, 18] + torch.sigmoid(g[:, :, 20]) * (cond - u)
        measure = (
            o + g[:, :, 19] + torch.sigmoid(g[:, :, 21]) * (val("H_observation") - o)
        )
        prob = measure + fn.logsigmoid(resp)
        innovation = (prob - prob.mean(1, keepdim=True) - rr).clamp(-3.0, 3.0)
        k = self.c["scale"]
        admit = (
            b
            + k * (B * (a0 - br[:, :, None]).clamp(-4.0, 4.0)).sum(2)
            + g[:, :, 16]
            + 0.45 * torch.tanh(g[:, :, 22]) * innovation
        )
        order = (
            r
            + k * (R * (a0 - rr[:, :, None]).clamp(-4.0, 4.0)).sum(2)
            + g[:, :, 17]
            + 0.45 * torch.tanh(g[:, :, 23]) * innovation
        )
        return admit, order, resp, measure


def cost(net, index, h, graph):
    c = net.c
    f = {k: v[index] for k, v in h.items() if k != "fold"}
    m, b, r, o = net(f["X"], f["target"], f["era"], graph)
    y = f["y"]
    w = f["w"] * (1.0 - y)
    allm = y + w
    n = y.sum(1)
    p = n.clamp_min(1)
    a = allm.sum(1).clamp_min(1)
    ce = lambda z, x: fn.binary_cross_entropy_with_logits(z, x, reduction="none")
    tau = c["temp"]
    positive = (n > 0).float()
    # Pairwise rank relaxation. Ignore unknowns in the conditional and measured heads.
    with torch.no_grad():
        bd = m.topk(11, 1).values[:, 9:11].mean(1)
    g = torch.sigmoid((m - bd[:, None]) / tau)
    z = fn.softplus((bd[:, None] + 0.86 - m) / (0.9 * tau))
    budget = (z * y * (1.0 + c["rare"] * f["rare"])).sum(1) / p
    active = (ce(m, y) * (1.0 + c["weight"] * w + c["rare"] * f["rare"])).sum(1) / p
    I = torch.sigmoid((b[:, None, :] - b[:, :, None]) / tau) * net.offdiag
    I = I * (0.12 + 0.88 * g[:, None, :])
    prec = (1.0 + (I * y[:, None, :]).sum(2)) / (1.0 + I.sum(2))
    soft = (prec * y * (0.2 + 0.8 * g)).sum(1) / p
    first = torch.logsumexp(b.masked_fill(y == 0, -1.0e4) * 1.28, 1) - torch.logsumexp(
        b * 1.28, 1
    )
    listloss = -(fn.log_softmax(b, 1) * y).sum(1) / p
    cap = c["ap"] * (1.0 - soft) + c["ce"] * listloss - c["first"] * first
    act = (ce(r, y) * allm).sum(1) / a
    seen = ce(o, allm).sum(1) / a
    j, k, use = f["pairs"].unbind(1)
    rr = 0.32 * b + 0.68 * r
    study = (fn.softplus(rr.gather(1, k) - rr.gather(1, j)) * use).sum(1) / use.sum(
        1
    ).clamp_min(1)
    spread = c["budget"] * budget + c["reset"] * active + cap
    reg = c["pair"] * study + c["sel"] * act + c["obs"] * seen
    wt = f["balance"]
    if c["tag"] == "cold":
        mx = torch.stack(
            [
                f["X"][:, 0, net.names.index("closest" + s)]
                for s in ("C", "B", "W", "P23")
            ],
            1,
        ).amax(1)
        wt = wt * (0.50 + 1.3 * torch.sigmoid((0.49 - mx) * 18.0))
    return ((positive * spread + reg) * (wt ** (0.5 + c["gamma"]))).mean()


def fit(c, names, h, matrix, j, folder):
    seed = c["seed"] + 301 * j
    torch.manual_seed(seed)
    tr = torch.where(h["fold"] != j)[0]
    te = torch.where(h["fold"] == j)[0]
    path = folder / f"fold{j}.pt"
    sub = h["X"][tr]
    sd, mu = torch.std_mean(sub, (0, 1))
    del sub
    net = Switcher(names, mu, sd.clamp_min(0.03), c).cuda()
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
