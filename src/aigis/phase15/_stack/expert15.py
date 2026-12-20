"""Read out continuous chemical evidence from the six complete Broad networks. No fitting."""

from . import broadmodel as broad
from .space14 import W
from .space14 import ax
from collections import OrderedDict
from torch.nn import functional as fn
import numpy as np
import pandas as pd
import torch

KEYS = (
    "wide_7105 margin_7105 prior_7105 reverse_7153 views_7153 competitive_7153".split()
)


def loadwide(era):
    nets = {}
    for key in KEYS:
        k, sd = key.rsplit("_", 1)
        p = W / "models" / era / key / "model.pt"
        assert p.is_file()
        nets[k] = broad.load(era, k, int(sd))
    wd = pd.Index(np.load(W / "table.npz")["ids"]).get_indexer(ax.target)
    seen = np.load(W / era / "links.npz")["active"] > 0
    mask = seen & (
        pd.Index(ax.target).get_indexer(np.load(W / "table.npz")["ids"]) >= 0
    )
    return (
        nets,
        wd,
        torch.as_tensor(seen, device="cuda"),
        torch.as_tensor(mask, device="cuda"),
    )


@torch.no_grad()
def scores_w(b, q, t, x, part=448):
    nets, wd, seen, both = b
    pt = wd[t]
    assert pt.min() >= 0
    r = []
    for i in range(0, len(x), part):
        j = min(i + part, len(x))
        sl = slice(*np.searchsorted(q, [i, j]))
        take = torch.tensor(pt[sl].astype("i8"), device="cuda")
        src = torch.tensor(q[sl] - i, device="cuda")
        v = torch.as_tensor(np.ascontiguousarray(x[i:j]), device="cuda")
        feats = OrderedDict()
        post = []
        raw = []
        bound = []
        obs = []
        cond = []
        for k, net in nets.items():
            z = net(v)
            mix = broad.score(z)
            total = fn.log_softmax(mix.masked_fill(~seen, -1.0e4), dim=-1)
            shared = fn.log_softmax(mix.masked_fill(~both, -1.0e4), dim=-1)

            def cap(a):
                return a[src, take].clamp(-26.0, 10.0)

            s = cap(shared)
            post.append(s)
            feats["network_" + k] = s
            if z.shape[1] == 3:
                a, o, f = z.unbind(1)
                positive = cap(fn.log_softmax(a.masked_fill(~both, -1.0e4), dim=-1))
                measured = cap(fn.log_softmax(o.masked_fill(~both, -1.0e4), dim=-1))
                resp = cap(f)
                raw.append(positive)
                obs.append(measured)
                cond.append(resp)
                feats["direct_" + k] = positive
                feats["seen_" + k] = measured
                feats["outcome_" + k] = resp
            bound.append(torch.logsumexp(total.masked_fill(~both, -1.0e4), dim=1)[src])
        p = torch.stack(post)
        m = torch.stack(obs)
        u = torch.stack(raw)
        c = torch.stack(cond)
        feats["logmean"] = torch.logsumexp(p, 0) - np.log(len(post))
        feats["avg"] = p.mean(0)
        feats["anchor"] = torch.stack(bound).mean(0)
        feats["uncertainty"] = p.std(0)
        feats["floor"] = p.min(0).values
        feats["ratio"] = feats["logmean"] - feats["avg"]
        feats["excess"] = (u - m).mean(0)
        feats["prediction"] = u.mean(0)
        feats["observed"] = m.mean(0)
        feats["preference"] = c.mean(0)
        feats["counter"] = c.std(0)
        feats["response"] = fn.logsigmoid(c).mean(0)
        feats["corrected"] = feats["observed"] + feats["response"]
        ny = list(feats)
        r.append(torch.stack(list(feats.values()), 1).cpu().numpy())
    a = np.concatenate(r)
    assert a.shape[0] == len(t) and np.isfinite(a).all()
    return a, ["net_" + k for k in ny]
