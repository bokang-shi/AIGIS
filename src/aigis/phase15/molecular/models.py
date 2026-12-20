"""Phase XV trainable heads. Submodule names are part of the original checkpoint format."""

import torch
from torch import nn
from torch.nn import functional as F

from .assets import TARGETS as T


def fusion_settings():
    return {
        "width": 1536,
        "hidden": 512,
        "drop": 0.34,
        "mode": "adaptive",
        "mask": 0.17,
        "gain": 1,
        "skip": 0.34,
        "share": 0.25,
        "noise": 0.04,
        "feature_dropout": 0.11,
        "mass": 0.08,
        "margin": 0.56,
        "reverse": 0.19,
        "pair": 0.7,
        "gap": 0.85,
        "observation": 0.56,
        "response": 1.75,
        "union": 0.16,
        "powers": 0.065,
        "bs": 1536,
        "epochs": 19,
        "lr": 0.0028,
        "decay": 0.025,
        "seed": 1501,
    }


def stem(ind, a, d, drop):
    return nn.Sequential(
        nn.Linear(ind, a, bias=False),
        nn.BatchNorm1d(a),
        nn.SiLU(),
        nn.Dropout(drop),
        nn.Linear(a, d, bias=False),
        nn.BatchNorm1d(d),
        nn.SiLU(),
        nn.Dropout(drop * 0.68),
    )


class Network(nn.Module):
    def __init__(self, p):
        super().__init__()
        self.p = p
        w = p["width"]
        d = p["hidden"]
        drop = p["drop"]
        mode = p["mode"]
        self.fp = stem(10240, w, d, drop)
        if mode != "adaptive":
            raise ValueError("Expected fusion01")
        self.graph = stem(2048, 768, d, drop * 0.88)
        self.text = stem(768, 448, d, drop * 0.83)
        self.router = nn.Sequential(
            nn.Linear(3 * d, 144), nn.SiLU(), nn.Linear(144, 2 * d)
        )
        self.norm = nn.LayerNorm(d)
        self.short = nn.Sequential(
            nn.Linear(d, d, bias=False),
            nn.BatchNorm1d(d),
            nn.SiLU(),
            nn.Dropout(drop * 0.7),
            nn.Linear(d, d, bias=False),
            nn.BatchNorm1d(d),
        )
        self.head = nn.Linear(d, T * 7)

    def hidden(self, inputs, endpoint=0, mask="all"):
        x, g, language = inputs
        p = self.p
        if self.training and p["feature_dropout"] > 0:
            # Morgan remains present.
            m = torch.rand((len(x), 5, 1), device=x.device) > p["feature_dropout"]
            m[:, 0] = True
            x = F.normalize((x.view(len(x), 5, -1) * m).flatten(1), dim=-1) * 32
        if self.training and p["noise"]:
            x = F.dropout(x, p["noise"])
        a = self.fp(x)
        if endpoint != 2:
            b = self.graph(g)
            c = self.text(language)
            gate = self.router(torch.cat([a, b, c], 1))
            gb, gl = torch.sigmoid(gate).chunk(2, dim=-1)
            if self.training:
                gb = gb * (torch.rand((len(x), 1), device=x.device) > p["mask"])
                gl = gl * (torch.rand((len(x), 1), device=x.device) > p["mask"])
            if mask in ("fp", "text"):
                gb = 0.0
            if mask in ("fp", "graph"):
                gl = 0.0
            a = a + p["gain"] * (gb * b + gl * c)
            a = self.norm(a)
        return a + p["skip"] * self.short(a) if p["skip"] else a

    def predict(self, h, e):
        wt = self.head.weight.view(7, T, -1)
        b = self.head.bias.view(7, T)
        lam = self.p["share"]
        if e == 2:
            return F.linear(h, wt[6], b[6]).float()
        a = F.linear(h, wt[e] * (1 - lam**2) ** 0.5 + wt[6] * lam, b[e])
        lo = self.p.get("shareobs", 0.0)
        o = F.linear(h, wt[2 + e] * (1 - lo**2) ** 0.5 + wt[6] * lo, b[2 + e])
        r = F.linear(h, wt[4 + e], b[4 + e])
        return a.float(), o.float(), r.float()

    def forward(self, inputs, mask="all"):
        ha = self.hidden(inputs, 0, mask)
        hb = self.hidden(inputs, 2, mask)
        z = self.predict(ha, 0)
        v = self.predict(ha, 1)
        return torch.stack([z[0], v[0], z[1], v[1], z[2], v[2], self.predict(hb, 2)], 1)


def joint_settings():
    name = "shared"
    c = dict(
        name=name,
        main=1536,
        gwidth=896,
        latent=512,
        drop=0.34,
        graphdrop=0.11,
        viewdrop=0.13,
        inputdrop=0.044,
        lr=0.00245,
        wd=0.026,
        cycles=[13, 6],
        batch=1152,
        seed=201175,
        inv=0.095,
        reverse=0.28,
        measured=0.32,
        within=0.32,
        prior=0.10,
        margin=0.48,
        penalty=0.08,
        domains=0.50,
        gradient=3.0,
    )
    return c


class Chemical(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        w, d, g = c["main"], c["latent"], c["gwidth"]

        def tower(k, u):
            return nn.Sequential(
                nn.Linear(k, u, bias=False),
                nn.BatchNorm1d(u),
                nn.SiLU(),
                nn.Dropout(c["drop"]),
                nn.Linear(u, d, bias=False),
                nn.BatchNorm1d(d),
            )

        self.fp = tower(10240, w)
        self.graph = tower(2048, g)
        self.register_buffer("mu", torch.zeros(2048))
        self.register_buffer("bit", torch.arange(8, dtype=torch.uint8))
        self.gate = nn.Sequential(
            nn.Linear(3 * d, 192), nn.SiLU(), nn.Dropout(0.16), nn.Linear(192, d)
        )
        self.residual = nn.Sequential(
            nn.Linear(d, d * 2, bias=False),
            nn.BatchNorm1d(d * 2),
            nn.SiLU(),
            nn.Dropout(c["drop"] * 0.8),
            nn.Linear(d * 2, d, bias=False),
            nn.BatchNorm1d(d),
        )
        self.final = nn.Sequential(
            nn.BatchNorm1d(d),
            nn.SiLU(),
            nn.Dropout(c["drop"] * 0.61),
            nn.Linear(d, 6 * T),
        )

    def forward(self, packed, graph, valid):
        c = self.c
        n = len(packed)
        bits = ((packed[..., None] >> self.bit) & 1).view(n, 5, 2048).float()
        if self.training:
            view = torch.rand(n, 5, 1, device=bits.device) > c["viewdrop"]
            view[:, 0] = True
            bits = bits * view
            valid = valid & (torch.rand(n, device=bits.device) > c["graphdrop"])
        inp = F.normalize(bits.flatten(1), dim=1) * 32.0
        z = F.normalize(graph - self.mu, dim=1) * 32.0 * valid[:, None]
        a = self.fp(F.dropout(inp, c["inputdrop"], self.training))
        b = self.graph(F.dropout(z, c["inputdrop"] * 1.6, self.training))
        gate = (
            torch.sigmoid(self.gate(torch.cat([a, b, (a - b).abs()], 1)) - 0.73)
            * valid[:, None]
        )
        h = a * (1.0 - gate) + b * gate
        y = self.final(h + 0.47 * self.residual(h))
        return y.view(n, 6, T), gate.mean(1)


def activate(y, gate, shared):
    d, o, r, domain, shift, lane = y.unbind(1)
    a = {}

    def norm(x):
        return F.log_softmax(x.masked_fill(~shared, -1.0e4), 1)

    a["common"] = norm(d)
    a["library"] = norm(d + domain)
    a["medicinal"] = norm(d - domain)
    a["exposure"] = norm(o)
    a["response"] = r
    a["Wresponse"] = r + shift
    a["Gresponse"] = r - shift
    a["Aff"] = r - shift + lane
    a["Inh"] = r - shift - lane
    a["select"] = norm(0.57 * d + 0.43 * (o + F.logsigmoid(r)))
    a["broad"] = norm(0.57 * (d + domain) + 0.43 * (o + F.logsigmoid(r + shift)))
    a["focus"] = norm(0.57 * (d - domain) + 0.43 * (o + F.logsigmoid(r - shift)))
    a["conditional"] = norm(o + F.logsigmoid(r))
    a["location"] = domain
    a["gate"] = gate[:, None].expand_as(r)
    return a


def adapter_settings(tag):
    c = dict(
        tag=tag,
        source="competitive",
        seed=7153,
        seed_fit=1917601,
        width=1024,
        d=512,
        drop=0.31,
        b=1344,
        steps=12,
        lr=0.00245,
        wd=0.031,
        tau=0.41,
        pair=0.45,
        reverse=0.21,
        active=0.86,
        graph=0.54,
        prop=0.32,
        preference=0.43,
        analogue=0.065,
        missing=0.18,
        lift=0.22,
        boost=0.10,
    )
    if tag == "coupled":
        pass
    elif tag == "hard":
        c.update(
            seed_fit=1961419,
            width=1280,
            d=640,
            drop=0.35,
            lr=0.0021,
            tau=0.65,
            missing=0.24,
            pair=0.93,
            active=0.67,
            graph=0.32,
            preference=0.55,
            boost=0.18,
            analogue=0.10,
            steps=13,
        )
    else:
        raise KeyError(tag)
    return c


class TwoView(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c["d"]
        w = c["width"]
        self.c = c
        self.register_buffer("mu", torch.zeros(2048))

        def tower(i):
            return nn.Sequential(
                nn.Linear(i, w, bias=False),
                nn.BatchNorm1d(w),
                nn.SiLU(),
                nn.Dropout(c["drop"]),
                nn.Linear(w, d, bias=False),
                nn.BatchNorm1d(d),
                nn.SiLU(),
                nn.Dropout(0.65 * c["drop"]),
            )

        self.graph = tower(2048)
        self.mol = tower(640)
        self.mix = nn.Sequential(
            nn.Linear(3 * d, d, bias=False),
            nn.BatchNorm1d(d),
            nn.SiLU(),
            nn.Dropout(0.55 * c["drop"]),
        )
        self.profile = nn.Linear(d, 2637 * 3)
        self.adapt = nn.Linear(d, 2637 * 3)
        self.gates = nn.Sequential(nn.Linear(d, 96), nn.SiLU(), nn.Linear(96, 2637 * 3))

    def forward(self, z, h, anchor, avail):
        graph = F.normalize(z - self.mu) * 32.0
        a = self.graph(F.dropout(graph, 0.042, self.training))
        b = self.mol(h)
        if self.training:
            use = torch.rand((len(z), 1), device=z.device) > 0.22
            b = b * use
        m = self.mix(torch.cat([a, b, (a - b).abs()], 1))
        raw = self.profile(a).view(-1, 3, 2637).float()
        update = self.adapt(m).view(-1, 3, 2637).float()
        alpha = torch.sigmoid(self.gates(m).view(-1, 3, 2637).float() - 0.75)
        helper = 0.68 * raw + 0.32 * update
        u = anchor.clip(-18.0, 15.0) * (1.0 - alpha) + alpha * helper
        hidden = anchor + self.c["lift"] * update
        joint = 0.8 * u + 0.2 * hidden
        return joint, raw, alpha


def outputs(y):
    a, o, r = y.unbind(1)
    return 0.60 * a + 0.40 * (o + F.logsigmoid(r))


class BroadTeacher(nn.Module):
    """Frozen competitive-7153 teacher, projected to the shared order after loading."""

    def __init__(self, cfg, n):
        super().__init__()
        w = cfg["width"]
        d = cfg["mid"]
        p = cfg["drop"]
        self.stem = nn.Sequential(
            nn.Linear(10240, w, bias=False),
            nn.BatchNorm1d(w),
            nn.SiLU(),
            nn.Dropout(p),
            nn.Linear(w, d, bias=False),
            nn.BatchNorm1d(d),
            nn.SiLU(),
            nn.Dropout(0.75 * p),
        )
        self.shortcut = nn.Sequential(
            nn.Linear(d, d, bias=False),
            nn.BatchNorm1d(d),
            nn.SiLU(),
            nn.Dropout(0.65 * p),
            nn.Linear(d, d, bias=False),
            nn.BatchNorm1d(d),
        )
        self.head = nn.Linear(d, 3 * n)

    def forward(self, x, config=None):
        bits = (
            ((x[..., None] >> torch.arange(8, device=x.device, dtype=torch.uint8)) & 1)
            .flatten(-2)
            .float()
        )
        v = F.normalize(bits, dim=2).flatten(1) * (32 / (5**0.5))
        if config is not None:
            v = F.dropout(v, config["analogue"], True)
            keep = torch.rand((len(x), 5, 1), device=x.device) > config["missing"]
            keep[:, 0] = True
            v = F.normalize((v.view(len(x), 5, 2048) * keep).flatten(1), dim=-1) * 32.0
        h = self.stem(v)
        h = h + 0.4 * self.shortcut(h)
        return h, self.head(h).float().reshape(len(x), 3, T)


def projected_teacher(assets, era, device):
    from .assets import read

    path = assets.teacher(era)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    names = read(assets.w / "table.npz", "ids")["ids"]
    teacher = BroadTeacher(saved["cfg"], len(names))
    teacher.load_state_dict(saved["weights"])
    del saved
    lookup = {name: i for i, name in enumerate(names)}
    shared, _, targets = assets.axis()
    ids = torch.tensor([lookup.get(t, -1) for t in targets])
    if (ids[torch.tensor(shared)] < 0).any():
        raise ValueError("Teacher catalogue mismatch")
    cnt = read(assets.w / era / "links.npz", "active")["active"]
    avail = (ids >= 0) & (torch.as_tensor(cnt)[ids.clamp_min(0)] > 0)
    select = ids.clamp_min(0)
    with torch.no_grad():
        w = teacher.head.weight.view(3, -1, teacher.head.in_features)[
            :, select
        ].flatten(0, 1)
        b = teacher.head.bias.view(3, -1)[:, select].flatten()
        teacher.head.weight = nn.Parameter(w, requires_grad=False)
        teacher.head.bias = nn.Parameter(b, requires_grad=False)
        teacher.head.out_features = 3 * T
    return teacher.requires_grad_(False).to(device).eval(), avail.to(device)


def adapter_outputs(adapter, graph, h, y, avail, shared):
    valid = shared & avail

    def marg(x):
        return F.log_softmax(x.masked_fill(~valid, -1.0e4), dim=1)

    new, g, a = adapter(graph, h, y, avail)
    return dict(
        original=marg(outputs(y)),
        adapt=marg(outputs(new)),
        graph=marg(outputs(g)),
        active=marg(new[:, 0]),
        observe=marg(new[:, 1]),
        response=new[:, 2],
        scale=a[:, 0],
        scaleR=a[:, 2],
        supported=marg(0.42 * outputs(y) + 0.58 * outputs(g)),
    )
