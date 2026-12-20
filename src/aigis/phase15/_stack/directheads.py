"""Molecular AIGIS replay. Checkpoint sources and count masks must agree."""

from ._location import PH12
from ._location import PH13
from torch.nn import functional as F
import json
import math
import numpy as np
import torch

R = PH13

E = PH12

SEED = [3401, 3402, 3403]


def path(kind, seed):
    if kind == "early":
        return E / "fits" / ("panel_clean_CBP21_" + str(seed)) / "final.npz"
    if kind in ("cb", "expanded"):
        name = "dm_clean_" + ("CB" if kind == "cb" else "CBP") + "_" + str(seed)
        return E / "fits" / name / "final.npz"
    return R / "fits" / f"route_{kind}_{seed}" / "final.npz"


def member(kind, seed, device):
    s = path(kind, seed)
    z = np.load(s)
    cfg = json.loads(z["_cfg"].tobytes())
    assert cfg["parts"] == (
        "CB" if kind == "cb" else "CBP21" if kind.startswith("earl") else "CBP23"
    )
    ks = {
        k: torch.as_tensor(z[k], device=device)
        for k in z.files
        if not k.startswith("_")
    }
    assert (
        ks["body.0.weight"].shape[1] == 10240 and ks["head.weight"].shape[0] == 7 * 2637
    )
    if not cfg.get("materialised", True):
        b = cfg["sharing"]
        assert b["mode"] == "fixed" and kind == "earlier_fastdecision"
        w = ks["head.weight"].reshape(7, 2637, -1)
        for j in b["tasks"]:
            w[j] = torch.add(w[j] * np.sqrt(1.0 - b["b"] ** 2), w[6], alpha=b["b"])
    return ks


def decode(x):
    x = (
        ((x[..., None] >> torch.arange(8, device=x.device, dtype=torch.uint8)) & 1)
        .flatten(-2)
        .float()
    )
    return F.normalize(x, dim=2).flatten(1) * (32 / math.sqrt(x.shape[1]))


def predict(w, x):
    for a, b in [("body.0", "body.1"), ("body.4", "body.5")]:
        h = F.linear(x, w[a + ".weight"])
        x = F.silu(
            F.batch_norm(
                h,
                w[b + ".running_mean"],
                w[b + ".running_var"],
                w[b + ".weight"],
                w[b + ".bias"],
            )
        )
    return F.linear(x, w["head.weight"], w["head.bias"]).view(len(x), 7, 2637)


class Multi:
    def __init__(self, kinds, device="cuda"):
        self.views = {n: [member(n, i, device) for i in SEED] for n in kinds}
        self.device = device

    @torch.no_grad()
    def raw(self, inp):
        value = decode(torch.as_tensor(inp, device=self.device))
        return {
            n: torch.stack([predict(w, value) for w in weights]).mean(0).cpu().numpy()
            for n, weights in self.views.items()
        }
