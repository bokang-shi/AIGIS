"""Bounded ligand transfer with separate gates for reporting and pharmacological signs.

For one molecule, each receptor has chemical and exposure-profile neighbour
votes. Each vote separates testing, active evidence and a conditional residual
from the donor's historical fraction of active records. The shared gate uses
molecular familiarity, the receptor representation and its donor neighbourhood.
No protein identity appears as an input or parameter.
"""

from __future__ import annotations

import torch
from torch import nn

from .inductive_order import within_loss


class TransferGate(nn.Module):
    def __init__(self, width=16, dropout=0.18, mode="context", cap=2.0):
        super().__init__()
        if mode not in (
            "context",
            "query",
            "candidate",
            "stratum",
            "source",
            "constant",
        ):
            raise ValueError("Unrecognized conditioning mode")
        self.mode = mode
        self.limit = cap
        self.shared = nn.Sequential(
            nn.Linear(16, width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, 6),
        )
        self.coef = nn.Parameter(torch.zeros(6))
        self.temper = nn.Parameter(torch.zeros(3))
        nn.init.zeros_(self.shared[-1].weight)
        nn.init.zeros_(self.shared[-1].bias)

    def design(self, raw, meta, proximity):
        shape = raw.shape[:3] + (6,)
        x = proximity.clone()
        x[:, ::2] = (x[:, ::2] - 0.55) * 5.0
        x[:, 1::2] = x[:, 1::2] * 10.0
        query = x[:, None, None, :].expand(shape)
        s, _direct, act, _transfer, _seq, _rel, c, p, _a, _l, _ec, _ep = raw.unbind(-1)
        (
            _so,
            _ss,
            _go,
            _gs,
            _mu,
            _sd,
            _dmu,
            _mass,
            con,
            seqpeak,
            esmpeak,
            _freq,
            _rate,
            _uncertain,
            n,
            overlap,
        ) = meta.unbind(-1)
        warm = (n > 0.0).to(s.dtype)
        receptor = torch.stack(
            [warm, overlap, seqpeak * 3.0, esmpeak * 2.0, con, torch.log1p(n) / 4.0], -1
        )
        pair = torch.stack(
            [torch.log1p(20.0 * c), torch.log1p(20.0 * p), s * 0.2, act * 0.3], -1
        )
        if self.mode in ("candidate", "stratum", "source", "constant"):
            query = torch.zeros_like(query)
        if self.mode in ("query", "constant"):
            receptor = torch.zeros_like(receptor)
        if self.mode in ("query", "stratum", "source", "constant"):
            pair = torch.zeros_like(pair)
        if self.mode in ("stratum", "source"):
            receptor = receptor.clone()
            receptor[..., 2:] = 0.0
        return torch.cat([query, receptor, pair], -1).clamp(-5.0, 5.0)

    def forward(self, raw, meta, proximity):
        features = self.design(raw, meta, proximity)
        logits = self.coef + self.shared(features)
        s, _direct, act, transfer, _seq, _rel, c, p, a, l, ec, ep = raw.unbind(-1)
        warm = (meta[..., 14] > 0.0).to(s.dtype)
        usage = 1.2 * (1.0 + warm)
        w = logits[..., 0].sigmoid()
        positive = logits[..., 1].sigmoid()
        strength = usage * torch.exp(self.limit * 0.5 * torch.tanh(logits[..., 2]))
        change = 1.15 * torch.tanh(logits[..., 3])
        conditional = 0.55 * torch.tanh(logits[..., 4])
        neighbour = 0.35 * torch.tanh(logits[..., 5])
        observed = w * c + (1.0 - w) * p
        known = w * a + (1.0 - w) * l
        corrected = (w * ec + (1.0 - w) * ep) / (0.05 + observed)
        evidence = (1.0 - positive) * observed + positive * known
        bonus = strength * torch.log1p(20.0 * evidence)
        if self.mode == "source":
            change = change * 0.0
            conditional = conditional * 0.0
            neighbour = neighbour * 0.0
        y = s + bonus + change * corrected + conditional * act + neighbour * transfer
        return y, logits

    def loss(
        self,
        raw,
        meta,
        proximity,
        label,
        *,
        weak=0.15,
        regularization=0.02,
        ranking=0.0,
    ):
        y, logits = self(raw, meta, proximity)
        scaled = y * torch.exp(0.8 * torch.tanh(self.temper))[None, :, None]
        loss = within_loss(scaled, label, weak)
        if ranking:
            p = label > 0
            mask = p.any(-1)
            candidate = scaled[mask]
            pos = p[mask]
            # Differentiable reciprocal-rank surrogate ignoring other active positions.
            gap = candidate[:, None, :] - candidate[:, :, None]
            rank = 1.0 + (torch.sigmoid(3.0 * gap) * (~pos[:, None, :])).sum(-1)
            rr = ((pos / rank).sum(1) / pos.sum(1)).mean()
            loss = loss - ranking * rr
        return loss + regularization * logits.square().mean()


def fit_transfer(
    raw,
    meta,
    proximity,
    labels,
    *,
    mode="context",
    width=16,
    dropout=0.18,
    cap=2.0,
    epochs=8,
    seed=41,
    lr=0.007,
    batch=160,
    weak=0.15,
    regularization=0.02,
    ranking=0.0,
    weight_decay=0.02,
):
    """Only training-side pseudo-query candidate sets and measured marks are used."""
    torch.manual_seed(seed)
    model = TransferGate(width=width, dropout=dropout, mode=mode, cap=cap).to(
        raw.device
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    rows = (labels > 0).any(2).any(1).nonzero().ravel()
    if not len(rows):
        raise ValueError("No historical positives on proposal lists")
    history = []
    for _ in range(epochs):
        model.train()
        seq = rows[torch.randperm(len(rows), device=rows.device)]
        total = 0.0
        for ix in seq.split(batch):
            opt.zero_grad(set_to_none=True)
            loss = model.loss(
                raw[ix],
                meta[ix],
                proximity[ix],
                labels[ix],
                weak=weak,
                regularization=regularization,
                ranking=ranking,
            )
            if not torch.isfinite(loss):
                raise ArithmeticError("Non-finite training objective")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += len(ix) * float(loss.detach().item())
        history.append(total / len(rows))
    return model.eval(), history
