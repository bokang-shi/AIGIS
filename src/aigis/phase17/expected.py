"""Conditional utilities for a distribution of active sets.

Each positive root is included in the set. Other members are conditionally independent.
The null root contributes no true positives. The denominator is the full number of
active members in the candidate pool, including members below the displayed cut.
"""

import numpy as np
import torch
from torch.nn import functional as F


def credits(root, observations, responses):
    """E[Yj / N] and E[Yj Yk / N] integrated over all latent active roots."""
    n, _, t = observations.shape
    if (
        not t
        or observations.shape != (n, t + 1, t)
        or responses.shape != observations.shape
        or root.shape != (n, t + 1)
    ):
        raise ValueError("Shapes do not match")
    p = F.softmax(root, 1)[:, :t]
    mask = torch.eye(t, device=p.device, dtype=torch.bool)
    succ = (observations[:, :t].sigmoid() * responses[:, :t].sigmoid()).masked_fill(
        mask, 1.0
    )
    first = torch.zeros_like(p)
    pair = torch.zeros_like(succ)
    if p.dtype not in (torch.float64, torch.float32):
        raise ValueError("Use single or double precision")
    # Terms of the integrand have degree at most t-1 including deterministic roots.
    nodes, weights = np.polynomial.legendre.leggauss((t + 1) // 2)
    for x, w in zip(0.5 * (nodes + 1.0), 0.5 * weights):
        a = x * succ
        f = (1.0 - succ) + a
        prob = a / f
        density = p * f.prod(2) * (w / x)
        weighted = density[:, :, None] * prob
        first += weighted.sum(1)
        pair.baddbmm_(prob.transpose(1, 2), weighted)
    pair.masked_fill_(mask, 0.0)
    return first, pair


def greedy(first, pair, k=10, *, active=None, weak=None, recovery=0.0, cost=0.0):
    """Choose each next member by its expected AP increment and explicit exposure prices."""
    n, t = first.shape
    if pair.shape != (n, t, t) or not 1 <= k <= t or min(cost, recovery) < 0:
        raise ValueError("Invalid slate")
    if (cost and weak is None) or (recovery and active is None):
        raise ValueError("Missing rates")
    delta = first.clone()
    extra = torch.zeros_like(first)
    if cost:
        extra -= cost * weak
    if recovery:
        extra += recovery * active
    idx = torch.arange(n, device=first.device)
    seq = []
    for rank in range(1, k + 1):
        key = (delta / rank + extra).argmax(1)
        seq.append(key)
        delta += pair[idx, key]
        delta[idx, key] = -torch.inf
    return torch.stack(seq, 1)


def expected(order, first, pair):
    """Expected AP conditional on the scored candidate set for a given prediction order."""
    idx = torch.arange(len(first), device=first.device)[:, None]
    x = first[idx, order]
    y = pair[idx[:, :, None], order[:, :, None], order[:, None]]
    ranks = torch.arange(1, 1 + x.shape[1], device=x.device)
    return ((x + y.tril(diagonal=-1).sum(2)) / ranks).sum(1)


def improve(
    order,
    first,
    pair,
    sweeps=3,
    *,
    active=None,
    weak=None,
    recovery=0.0,
    cost=0.0,
    protect=0,
):
    """Exact best single replacement for a position, considering all effects on later ranks."""
    n, t = first.shape
    if (
        order.ndim != 2
        or len(order) != n
        or order.min() < 0
        or order.max() >= t
        or order.dtype != torch.long
        or pair.shape != (n, t, t)
    ):
        raise ValueError("Bad initial ranking")
    if (
        cost < 0
        or recovery < 0
        or (cost and weak is None)
        or (recovery and active is None)
    ):
        raise ValueError("Supply nonnegative costs and their probabilities")
    if not 0 <= protect < order.shape[1] <= t or sweeps < 1:
        raise ValueError("Invalid exchange parameters")
    extra = torch.zeros_like(first)
    if cost:
        extra -= cost * weak
    if recovery:
        extra += recovery * active
    order = order.clone()
    idx = torch.arange(n, device=first.device)
    r = torch.arange(1, order.shape[1] + 1, device=first.device)
    used = torch.zeros_like(first, dtype=torch.bool).scatter_(1, order, True)
    if not (used.sum(1) == len(r)).all():
        raise ValueError("Repeated proposals in a set")
    for turn in range(sweeps):
        seq = range(protect, len(r)) if turn % 2 else range(len(r) - 1, protect - 1, -1)
        for j in seq:
            orig = order[:, j]
            # An earlier member affects each downstream true member at that later rank.
            w = 1.0 / r.to(first.dtype).clamp(min=j + 1)
            w[j] = 0.0
            utility = (
                first / (j + 1)
                + extra
                + torch.einsum(
                    "nkt,k->nt", pair[idx[:, None], order], w.to(first.dtype)
                )
            )
            used[idx, orig] = False
            order[:, j] = utility.masked_fill(used, -torch.inf).argmax(1)
            used[idx, order[:, j]] = True
    return order
