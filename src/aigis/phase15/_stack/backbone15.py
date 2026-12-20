"""Predict the public PPB-protocol molecules in batches with no access to reference answers."""

from . import boost15
from . import setnet15 as sf
from .base15 import K
from .boost15 import BOT
from .combine15 import previous
from .fuse15 import CUES
from .fuse15 import transformed
from .radial import radial
import lightgbm as lgb
import numpy as np


def boosting(arm, location):
    if location == "open":
        typ, model = arm.split("_", 1)
        files = [K / "open" / typ / f"{model}_{j}.lgb" for j in range(4)]
    else:
        files = [BOT / arm / f"fold{j}.lgb" for j in range(4)]
    return [lgb.Booster(model_file=str(f)) for f in files]


def boost_pred(nets, V, names, nt=4):
    assert all(n.feature_name() == list(names) for n in nets)
    return np.mean(
        [n.predict(V, raw_score=True, num_threads=nt) for n in nets], 0
    ).astype("f")


def linearize(v, names, models, nt):
    out = {}
    X = None
    for name, nets in models.items():
        columns = nets[0].feature_name()
        if names == columns:
            z = v
        else:
            if X is None:
                X = np.ascontiguousarray(v[:, [names.index(k) for k in columns]])
                ns = columns
            assert ns == columns
            z = X
        out[name] = boost_pred(nets, z, columns, nt)
    return out


def learned(V, names, models, nt):
    z = {}
    for h, f in models.items():
        v = boost_pred(f, V, names, nt)
        start = boost15.initial(h, lambda k: V[:, names.index(k)])
        z[h] = v if start is None else np.add(v, start, dtype="f")
    return z


def loadsets(tags):
    import torch

    out = {}
    torch.set_float32_matmul_precision("high")
    for name in tags:
        nets = []
        for j in range(4):
            s = torch.load(
                sf.SN / name / f"fold_{j}.pt", map_location="cpu", weights_only=True
            )
            net = sf.SetNet(s["names"], s["state"]["mu"], s["state"]["sd"], s["cfg"])
            net.load_state_dict(s["state"])
            nets.append(net.cuda().eval())
        out[name] = nets
    return out


def sets(q, V, names, models):
    import torch

    idx, mask = sf.pointer(q)
    z = sf.preprocess(sf.gpu(V), names)
    g = torch.arange(len(idx), device="cuda")
    out = {}
    for name, nets in models.items():
        assert nets[0].names == names
        scores = (
            torch.stack([sf.predict(net, z, idx, mask, g) for net in nets])
            .mean(0)
            .cpu()
            .numpy()
        )
        out.update(
            {
                name + "_" + key: scores[:, j]
                for j, key in enumerate(sf.SetNet.outputs)
                if key != "weight"
            }
        )
    return out


def get_old(q, t, h, light, net, cp, w, cc, wc, pr):
    ok = h <= 5
    vals = radial(cp[ok], w[ok], cc, wc, q[ok], t[ok], pr, CUES)
    s = transformed(q[ok], {**light, **net}, pr, vals)
    a = previous(s)
    for k in [
        "generalise_score",
        "generalise_direct",
        "generalise_observation",
        "generalise_response",
        "joint_score",
        "pharm_response",
        "focused_score",
        "linear_response",
        "attend_response",
        "attend_score",
        "stable",
        "dense_lead",
    ]:
        a["ol_" + k] = s[k]
    return a
