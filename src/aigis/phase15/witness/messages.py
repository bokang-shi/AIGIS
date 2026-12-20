"""Messages from up to twelve measured donor ligands to each candidate."""

from __future__ import annotations

import numpy as np
import torch

from .history import TARGETS, BITCOUNT, fp_counts


def feature_order(panel):
    keys = (
        "nearest simW simG broad general support leader front prior initial first sort "
        "measured record bio guard chem drug leaderpos priorpos source anchor order"
    ).split()
    keys += [k for k in panel.base_names if k.endswith(("_gap", "_strong"))]
    return keys + [k for k in panel.base_names if k not in keys], len(keys)


class MessageBank:
    """Materialise only the queried donors on small requests, or cache them for fitting."""

    def __init__(self, history, device, donors=None):
        self.device = torch.device(device)
        if donors is not None:
            keep = np.unique(donors)
        else:
            keep = np.arange(len(history))
        self.local = np.full(len(history), -1, np.int32)
        self.local[keep] = np.arange(len(keep))

        def dense(sparse):
            m = sparse[keep].tocoo()
            a = torch.zeros((len(keep), TARGETS), device=device, dtype=torch.half)
            a[self.on(m.row).long(), self.on(m.col).long()] = self.on(m.data).half()
            return a

        self.active = dense(history.pos)
        self.weak = dense(history.neg)
        self.broad = dense(history.bc)
        self.general = dense(history.gc)
        self.heads = dense(history.headmass)
        self.pos = self.active.sum(1).float()
        self.neg = self.weak.sum(1).float()
        self.fp = self.on(history.fp[keep])
        self.counts = self.on(history.counts[keep])
        self.bits = self.on(BITCOUNT)
        self.rows = self.on(keep).long()
        self.key = self.on(history.key)
        self.leader = self.on(history.leader)
        self.front = self.on(history.front)

    def on(self, array):
        return torch.as_tensor(np.ascontiguousarray(array), device=self.device)

    def _agreement(self, donors, heads):
        value = self.heads[donors[:, :, None], heads[:, None, :]].float()
        d = torch.arange(1, 11, device=self.device, dtype=torch.float).sqrt()
        mass = (value / d).sum(-1) / 2.929
        return torch.stack(
            (mass, value[:, :, 0], value.amax(-1), (value > 0).float().mean(-1)), dim=-1
        )

    def _channels(self, packed, count, rows):
        # Work on the selected links only. The five Tanimoto scores are not dose scores.
        query = packed[:, None, None]
        x = self.fp[rows]
        cross = self.bits[(x & query).long()].sum(-1, dtype=torch.float)
        return cross / (count[:, None, None] + self.counts[rows] - cross).clamp_min(1.0)

    @torch.no_grad()
    def messages(self, batch, panel, top=12):
        bank = panel.neighbors[0]
        ix = self.local[bank.ids]
        if (ix < 0).any():
            raise ValueError("Requested donor missing from local message cache")
        donors = self.on(ix).long()
        targets = self.on(panel.ids).long()
        active = self.active[donors[:, None, :], targets[:, :, None]]
        weak = self.weak[donors[:, None, :], targets[:, :, None]]
        allowed = self.on(panel.allowed[0])
        valid = allowed[:, None, :] & (targets[:, :, None] >= 0) & (active + weak > 0)
        sim, avg = self.on(bank.morgan), self.on(bank.views)
        value = 0.68 * avg + 0.32 * sim
        best, ix = (
            value[:, None, :]
            .expand_as(valid)
            .masked_fill(~valid, -1.0)
            .topk(top, dim=-1)
        )
        ok = best >= 0.0
        r = torch.arange(len(batch), device=self.device)[:, None, None]
        ne = donors[r, ix]
        t = targets[:, :, None]
        pair = self.rows[ne] * TARGETS + t
        ptr = torch.searchsorted(self.key, pair).clip(max=len(self.key) - 1)
        present = pair == self.key[ptr]
        rate = torch.where(present, self.leader[ptr], -9.0)
        first = torch.where(present, self.front[ptr], -8.0)
        y, w = self.active[ne, t].float(), self.weak[ne, t].float()
        head = targets[:, 0, None, None]
        lead, contra = self.active[ne, head].float(), self.weak[ne, head].float()
        broad, general = self.broad[ne, t].float(), self.general[ne, t].float()
        agree = self._agreement(donors, targets[:, :10])[r, ix]
        peak = torch.where(allowed, value, 0.0).amax(1)[:, None, None]
        payload = torch.stack(
            (
                y,
                w,
                y - w,
                lead,
                contra,
                torch.ones_like(y),
                rate * 0.24,
                first * 0.25,
                rate.sigmoid(),
                y - rate.sigmoid(),
                w - (-rate).sigmoid(),
                broad,
                general,
                y - broad,
                y - general,
                torch.log1p(self.pos[ne]) * 0.6,
                torch.log1p(self.neg[ne]) * 0.6,
                (sim[r, ix] - 0.38) * 4.0,
                (avg[r, ix] - 0.47) * 4.0,
                (best - peak) * 6.0,
                torch.exp(10.0 * (best - peak)),
                torch.log1p(ix.float()) * 0.25,
                present.float(),
            ),
            dim=-1,
        )
        packed = self.on(batch.fp)
        count = self.on(fp_counts(batch.fp))
        # Five similarities need to be evaluated only once per retrieved compound.
        channels = []
        for start in range(0, len(batch), 32):
            s = slice(start, start + 32)
            channels.append(self._channels(packed[s], count[s], donors[s, None])[:, 0])
        sim5 = torch.cat(channels)[r, ix]
        features = torch.cat((payload, agree, (sim5 - 0.35) * 3.0), dim=-1)
        return torch.where(ok[..., None], features, 0.0).half()
