"""Comparable broad-only neural baselines. These are architectural controls separate from released PPB3."""

from .portbank import O
from torch import nn
from torch.nn import functional as F
import math
import torch

FITS = O / "public_fits"


def ten(x):
    return torch.as_tensor(x, device="cuda")


def decode(x):
    return (
        ((x[..., None] >> torch.arange(8, device=x.device, dtype=torch.uint8)) & 1)
        .flatten(-2)
        .float()
    )


def wide(x, scale):
    b = decode(x)
    if scale:
        return F.normalize(b, dim=2).flatten(1) * (32 / math.sqrt(b.shape[1]))
    return b.flatten(1)


def make(cfg, t):
    k = cfg["n"]
    a = cfg["width"]
    b = cfg["inner"]
    d = cfg["drop"]
    if not cfg["scale"]:
        return nn.Sequential(
            nn.Linear(2048 * k, a),
            nn.ReLU(),
            nn.Dropout(d),
            nn.Linear(a, b),
            nn.ReLU(),
            nn.Dropout(d),
            nn.Linear(b, t),
        )
    return nn.Sequential(
        nn.Linear(2048 * k, a, bias=False),
        nn.BatchNorm1d(a),
        nn.SiLU(),
        nn.Dropout(d),
        nn.Linear(a, b, bias=False),
        nn.BatchNorm1d(b),
        nn.SiLU(),
        nn.Dropout(d),
        nn.Linear(b, t),
    )


def folder(tag, method, seed):
    p = FITS / tag / (method + "_" + str(seed))
    return p


@torch.no_grad()
def inference(net, features, n, scale):
    net.eval()
    preds = []
    for x in features.split(512):
        preds.append(net(wide(x[:, :n], scale)).float())
    return torch.cat(preds).cpu().numpy()


def recover(k, name, seed=8251, which="model"):
    a = torch.load(
        folder(k, name, seed) / (which + ".pt"), weights_only=True, map_location="cuda"
    )
    model = make(a["options"], a["t"]).cuda()
    model.load_state_dict(a["params"])
    return model.eval(), a
