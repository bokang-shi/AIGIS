"""Unmodified Phase XV objective mathematics. Labels are (ligand, lane, target, active)."""

import numpy as np
import torch
from torch.nn import functional as F

from .models import outputs


class Task:
    """Group by molecule within endpoint. Each observed response enters exactly once."""

    def __init__(self, recs, dev="cpu"):
        idx, e, t, y = recs.T
        if (np.diff(idx) < 0).any():
            raise ValueError("Unsorted observation panel")
        names, off, inv, count = np.unique(
            idx, return_index=True, return_inverse=True, return_counts=True
        )
        self.ids = names
        self.n = len(names)
        self.off = off
        self.ct = count
        npos = np.bincount(inv, weights=y, minlength=self.n)
        self.npos = npos
        self.nneg = count - npos
        self.d = dev
        self.extras = [
            torch.as_tensor(x, device=dev)
            for x in [
                t.astype("i8"),
                y.astype("f"),
                (1 / count[inv]).astype("f"),
                (y / np.maximum(npos[inv], 1)).astype("f"),
                (1 / np.maximum(1, self.nneg[inv])).astype("f"),
            ]
        ]

    def batches(self, bs, rng):
        idx = rng.permutation(self.n)
        sz = self.ct[idx]
        beg = sz.cumsum() - sz
        ord = np.repeat(self.off[idx] - beg, sz) + np.arange(sz.sum())
        pick = torch.as_tensor(ord, device=self.d)
        q = torch.as_tensor(self.ids[idx].astype("i8"), device=self.d)
        r = torch.as_tensor(np.repeat(np.arange(len(idx)), sz), device=self.d)
        t, y, w, aw, nw = [x.index_select(0, pick) for x in self.extras]
        for lo in range(0, len(idx), bs):
            hi = min(lo + bs, len(idx))
            if hi - lo < 2:
                break
            sl = slice(beg[lo], beg[hi] if hi < len(idx) else None)
            yield q[lo:hi], r[sl] - lo, t[sl], y[sl], w[sl], aw[sl], nw[sl]


def scales(x, n):
    # Reduce rare-coordinate amplification using inverse square root of standard deviation.
    mu = torch.zeros(x.shape[1], device=x.device, dtype=torch.float64)
    sq = torch.zeros_like(mu)
    seen = mu.new_zeros(())
    for z in x[:n].split(4096):
        y = z.double()
        valid = (y != 0).any(-1)
        mu.add_(y.sum(0))
        sq.add_(y.square().sum(0))
        seen.add_(valid.sum())
    mean = mu / seen
    std = (sq / seen - mean.square()).clamp_min(0.0).sqrt()
    adj = std.clamp_min(0.05 * std[std > 0].median()).rsqrt()
    return mean.float(), adj.float(), int(seen)


def fusion_loss(net, e, x, batch, freq):
    q, i, t, y, w, aw, nw = batch
    n = len(q)
    p = net.p
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=q.is_cuda):
        h = net.hidden(x, e)
        result = net.predict(h, e)
    if e == 2:
        a = result
    else:
        a, o, r = result
    eps = p["mass"]
    pos = ((1 - eps) * aw + eps * y) * freq[e, t]
    b = a.clone()
    b[i, t] -= p["margin"] * y
    active = -F.log_softmax(b, 1)[i, t]
    val = active * pos
    if p["reverse"] > 0:
        val = val - p["reverse"] * F.log_softmax(a, 0)[i, t] * pos
    if e == 2:
        return val.sum() / n
    obs = -F.log_softmax(o, 1)[i, t] * w
    r0 = r[i, t]
    response = F.binary_cross_entropy_with_logits(r0, y, reduction="none") * w
    if p["pair"] > 0:

        def compare(delta):
            z = torch.zeros(n, device=i.device)
            z.index_add_(0, i, (1.0 - y) * torch.exp(delta.clamp(-18, 18)) * nw)
            return F.softplus(z[i].clamp_min(1e-18).log() - delta + p["gap"]) * aw

        contrast = compare(r0)
        if p.get("contrast_joint"):
            g = 0.6 * a[i, t] + 0.4 * (o[i, t] + F.logsigmoid(r0))
            contrast = contrast + p["contrast_joint"] * compare(g)
    else:
        contrast = 0.0
    if p["union"] > 0:
        joint = 0.6 * a + 0.4 * (o + F.logsigmoid(r))
        val = val - p["union"] * F.log_softmax(joint, 1)[i, t] * pos
    return (
        val + p["observation"] * obs + p["response"] * response + p["pair"] * contrast
    ).sum() / n


def joint_loss(y, sign, labels, w, c, step):
    d, o, r, domain, shift, lane = y.unbind(1)
    i, t, e, a = labels.unbind(1)
    n = d.shape[0]
    sign = sign[:, None]
    broad = d + sign * domain
    resp = r + sign * shift
    activity = 0.57 * d + 0.43 * (o + F.logsigmoid(resp))
    row = a.float()
    nt = torch.zeros(n, device=d.device)
    npos = nt.scatter_add(0, i, row)
    count = nt.scatter_add(0, i, torch.ones_like(row))
    qwt = (c["prior"] + (1.0 - c["prior"]) / npos[i].clamp_min(1)) * w[t] * row
    penalty = c["margin"] * row

    def record(x, weight=qwt):
        truth = x[i, t] - penalty
        # Includes measured and unknown competitors for recorded association only.
        return ((torch.logsumexp(x, 1)[i] - truth) * weight).mean() * (len(t) / n)

    test = d.clone()
    test.index_put_((i, t), -penalty, accumulate=True)
    modified = torch.logsumexp(test, 1)[i] - test[i, t]
    match = c["domains"]
    base = (1.0 - match) * (modified * qwt).sum() / n + match * record(broad)
    reverse = torch.logsumexp(d, 0)[t] - d[i, t]
    other = torch.logsumexp(o, 1)[i] - o[i, t]
    # The unrestricted observation term has no biological negative labels.
    interest = (other / count[i].clamp_min(1)).sum() / n
    # Source 2 has binding records but no eligible weak class.
    mask = e != 2
    rlog = resp[i, t] + lane[i, t] * ((e == 0).float() - (e == 1).float())
    z = F.binary_cross_entropy_with_logits(rlog, row, reduction="none") * mask
    balance = ((e == 0) | (e == 1)).float()
    lev = (1.0 + 0.3 * balance) / count[i].clamp_min(1)
    measured = (z * lev).sum() / n
    # Compare within a particular ligand and endpoint. Undefined for single-colour groups.
    zone = i * 4 + e
    weak = torch.zeros(n * 4, device=d.device).scatter_add_(
        0, zone, torch.exp(rlog.clamp(-19.0, 19.0)) * (1 - row) * mask
    )
    cmp = (
        F.softplus(torch.log(weak[zone].clamp_min(1.0e-15)) - rlog)
        * row
        * mask
        / npos[i].clamp_min(1)
    ).sum() / n
    reg = (
        c["penalty"]
        * (
            shift[i, t].square() + lane[i, t].square() + 0.5 * domain[i, t].square()
        ).mean()
    )
    return (
        base
        + 0.24 * record(activity)
        + c["reverse"] * (reverse * qwt).sum() / n
        + 0.29 * interest
        + c["measured"] * measured
        + c["within"] * (1.0 + step * 0.55) * cmp
        + reg
    )


def adapter_loss(x, ok, iy, iw, wt, c, full):
    a, o, r = x.unbind(1)
    j, t, n = iy
    negative_row, v, w = iw
    norm = 1.0 / len(a)
    agg = (n + w).clamp_min(1)
    mass = (0.11 + 0.89 / n[j].clamp_min(1)) * wt[t]

    def logloss(u):
        d = u.masked_fill(~ok, -1.0e4)
        if full:
            d[j, t] -= c["tau"]
        return -(F.log_softmax(d, 1)[j, t] * mass).sum() * norm

    # Weak, unknown and active are distinct. Only observed labels enter the response head.
    observed = F.log_softmax(o, 1)
    observation = (
        -(observed[j, t] / agg[j]).sum()
        - (observed[negative_row, v] / agg[negative_row]).sum()
    ) * norm
    response = (
        (F.softplus(-r[j, t]) / agg[j]).sum()
        + (F.softplus(r[negative_row, v]) / agg[negative_row]).sum()
    ) * norm
    # Conditional preference within a ligand, among targets with a measured active or weak value.
    negative = torch.zeros(len(a), device=a.device).scatter_add_(
        0, negative_row, torch.exp(r[negative_row, v].clamp(-20, 20))
    )
    pair = (
        F.softplus((negative[j] + 1.0e-17).log() - r[j, t]) / n[j].clamp_min(1)
    ).sum() * norm
    rec = 0.55 * logloss(a) + 0.45 * logloss(outputs(x))
    val = (
        c["active"] * rec
        + c["prop"] * observation
        + c["preference"] * response
        + c["pair"] * pair
    )
    if full:
        val = val - c["reverse"] * (F.log_softmax(a, 0)[j, t] * mass).sum() * norm
    return val
