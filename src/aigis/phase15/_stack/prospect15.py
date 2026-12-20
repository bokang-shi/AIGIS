"""Frozen, unlabelled out-of-source evaluation chain. No public reference targets or outcomes are read."""

from . import context15 as cr
from . import graph15 as graph
from . import relset15 as msgs
import torch

RADKEYS = "hA wQ gF gR hD gD gQ gS hF D S cD wD A wS gX".split()


class Message:
    def __init__(self, arms):
        torch.set_float32_matmul_precision("high")
        self.edges = msgs.graphbank(("all",))
        self.mods = {}
        for arm in arms:
            mods = []
            for j in range(4):
                a = torch.load(
                    msgs.ROOT / arm / f"fold{j}.pt",
                    map_location="cpu",
                    weights_only=True,
                )
                net = msgs.Arbitration(
                    a["names"], a["state"]["mu"], a["state"]["sd"], a["cfg"]
                )
                net.load_state_dict(a["state"])
                mods.append(net.cuda().eval())
            self.mods[arm] = mods

    @torch.inference_mode()
    def predict(self, X, t, raw, bio, ix):
        x = msgs.additions(dict(X), {k: v[ix] for k, v in raw.items()}, bio[ix])
        fields = list(x)
        V = msgs.gpu(cr.matrix(x, fields).reshape(*t.shape, -1))
        info = msgs.gpu(graph.global_to_shared[t].astype("i8"))
        era = torch.zeros(len(t), device="cuda", dtype=torch.long)
        out = {}
        for k, mods in self.mods.items():
            names = mods[0].names
            assert all(m.names == names for m in mods)
            a = V[:, :, [fields.index(n) for n in names]]
            y = 0.0
            for m in mods:
                h = dict(X=a, target=info, era=era)
                u = msgs.infer(m, h, self.edges, torch.arange(len(t), device="cuda"))
                y = y + u / len(mods)
            out[k] = y
        return out
