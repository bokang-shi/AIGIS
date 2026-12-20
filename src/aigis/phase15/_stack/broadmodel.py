"""Train broad-scope AIGIS variants on the public ChEMBL34 task."""

from .broadbank import PUB
from .broadbank import T
from .publicfit import wide
from torch import nn
from torch.nn import functional as F
import torch


class Model(nn.Module):
    def __init__(self, p):
        super().__init__()
        self.p = p
        w = p["width"]
        d = p["mid"]
        n = p["feature"] * 2048
        if p["scale"]:
            self.stem = nn.Sequential(
                nn.Linear(n, w, bias=False),
                nn.BatchNorm1d(w),
                nn.SiLU(),
                nn.Dropout(p["drop"]),
                nn.Linear(w, d, bias=False),
                nn.BatchNorm1d(d),
                nn.SiLU(),
                nn.Dropout(0.75 * p["drop"]),
            )
        else:
            self.stem = nn.Sequential(
                nn.Linear(n, w),
                nn.ReLU(),
                nn.Dropout(p["drop"]),
                nn.Linear(w, d),
                nn.ReLU(),
                nn.Dropout(p["drop"]),
            )
        if p.get("skip"):
            self.shortcut = nn.Sequential(
                nn.Linear(d, d, bias=False),
                nn.BatchNorm1d(d),
                nn.SiLU(),
                nn.Dropout(p["drop"] * 0.65),
                nn.Linear(d, d, bias=False),
                nn.BatchNorm1d(d),
            )
        self.head = nn.Linear(d, T * (3 if p["dual"] else 1))
        if not p["scale"]:
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        v = wide(x[:, : self.p["feature"]], self.p["scale"])
        if self.training and self.p["aug"]:
            v = F.dropout(v, self.p["aug"], True)
        if self.training and self.p.get("viewdrop"):
            # Preserve Morgan in every case. Train for failures in the other representations.
            mask = (
                torch.rand((len(v), self.p["feature"], 1), device=x.device)
                >= self.p["viewdrop"]
            )
            mask[:, 0] = True
            v = F.normalize((v.view(len(x), -1, 2048) * mask).flatten(1), dim=-1) * 32.0
        h = self.stem(v)
        if self.p.get("skip"):
            h = h + 0.4 * self.shortcut(h)
        return self.head(h).float().view(len(h), -1, T)


def score(z):
    if z.shape[1] == 1:
        return z[:, 0]
    a, o, r = z.unbind(1)
    return 0.60 * a + 0.40 * (o + F.logsigmoid(r))


def folder(era, key, seed):
    f = PUB / "models" / era / f"{key}_{seed}"
    return f


def load(era, key, seed):
    s = torch.load(
        folder(era, key, seed) / "model.pt", weights_only=True, map_location="cpu"
    )
    net = Model(s["cfg"])
    net.load_state_dict(s["weights"])
    return net.cuda().eval()
