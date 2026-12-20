"""Multi-view target predictor with role-specific attention and cross-view transfer.

The five fingerprint channels, the molecular graph and the chemical language
view never receive a target or a study index. Learned pooling is different for
retrieval, observation and measured activity. The optional contrastive term
uses paired views of the same molecule as positives, not shared target labels.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


def view_settings(*, language=True, align=True):
    """Model settings. Load the checkpoint's own config when restoring weights."""
    return {
        "width": 2048,
        "graph": 1280,
        "latent": 640,
        "depth": 2,
        "drop": 0.32,
        "view": 0.15,
        "mask": 0.12,
        "input": 0.047,
        "token": 256,
        "heads": 8,
        "attdrop": 0.12,
        "roles": True,
        "mixdepth": 2,
        "residual": 0.67,
        "language": language,
        "align": 0.15 if align else 0.0,
        "textmask": 0.28,
    }


class Mixer(nn.Module):
    def __init__(self, dim, heads, drop):
        super().__init__()
        self.heads = heads
        self.dropout = drop
        self.self_view = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, 3 * dim, bias=False)
        )
        self.proj = nn.Linear(dim, dim)
        self.ff = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, 3 * dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(dim * 3, dim),
        )

    def forward(self, x, ok):
        n, s, d = x.shape
        q, k, v = (
            self.self_view(x)
            .reshape(n, s, 3, self.heads, -1)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        e = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=ok[:, None, None, :],
            dropout_p=self.dropout if self.training else 0.0,
        )
        y = x + 0.6 * self.proj(e.transpose(1, 2).reshape(n, s, d))
        return y + 0.45 * self.ff(y)


class ViewModel(nn.Module):
    """Encode five fingerprint views, graph vectors, and optional language vectors.

    Forward returns (six output tensors stacked over targets, alignment loss).
    With details=True it also returns token weights and a shared representation.
    With context=True return logits, alignment, common representation,
    the final contextual tokens and the corresponding presence mask.
    Preserve each fitted normalisation buffer and the training target order.
    Use in evaluation mode for inference.
    """

    def __init__(self, c, targets):
        super().__init__()
        if c["token"] % c["heads"] or targets < 1:
            raise ValueError("Check attention dimensions and number of targets")
        self.c = c
        k = c["token"]
        d = c["latent"]
        self.register_buffer("bit", torch.arange(8, dtype=torch.uint8))
        self.register_buffer("mu", torch.zeros(2048))
        self.register_buffer("text_mean", torch.zeros(768))
        self.register_buffer("text_std", torch.ones(768))
        self.raw = nn.Sequential(
            nn.Linear(10240, c["width"], bias=False),
            nn.BatchNorm1d(c["width"]),
            nn.SiLU(),
            nn.Dropout(c["drop"]),
            nn.Linear(c["width"], d, bias=False),
            nn.BatchNorm1d(d),
        )
        self.channels = nn.Parameter(torch.randn(5, 2048, k) * 0.026)

        def token_view(features, hidden):
            return nn.Sequential(
                nn.Linear(features, hidden, bias=False),
                nn.BatchNorm1d(hidden),
                nn.SiLU(),
                nn.Dropout(c["drop"] * 0.74),
                nn.Linear(hidden, k, bias=False),
                nn.BatchNorm1d(k),
            )

        self.graph = token_view(2048, c["graph"])
        self.language = token_view(768, 1024)
        self.front = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, k))
        self.identities = nn.Parameter(torch.randn(1, 8, k) * 0.17)
        self.standardize = nn.LayerNorm(k)
        self.encoders = nn.ModuleList(
            [Mixer(k, c["heads"], c["attdrop"]) for _ in range(c["mixdepth"])]
        )
        self.role = nn.Sequential(nn.LayerNorm(k), nn.Linear(k, 6))
        self.view = nn.Sequential(
            nn.LayerNorm(k),
            nn.Linear(k, d),
            nn.SiLU(),
            nn.Dropout(c["drop"] * 0.61),
            nn.Linear(d, d),
        )
        self.bridge = nn.Sequential(
            nn.LayerNorm(2 * d), nn.Linear(2 * d, d), nn.Sigmoid()
        )
        self.shared = nn.ModuleList(
            [
                nn.Sequential(
                    nn.BatchNorm1d(d),
                    nn.Linear(d, 2 * d, bias=False),
                    nn.BatchNorm1d(2 * d),
                    nn.SiLU(),
                    nn.Dropout(c["drop"] * 0.7),
                    nn.Linear(2 * d, d, bias=False),
                )
                for _ in range(c["depth"])
            ]
        )
        self.local = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.SiLU())
        self.heads = nn.Parameter(torch.randn(3, d, 2 * targets) / math.sqrt(d))
        self.bias = nn.Parameter(torch.zeros(3, 2 * targets))
        self.finish = nn.Sequential(
            nn.BatchNorm1d(d), nn.SiLU(), nn.Dropout(c["drop"] * 0.56)
        )
        self.probe = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(k, k), nn.LayerNorm(k), nn.SiLU(), nn.Linear(k, 144)
                )
                for _ in range(3)
            ]
        )

    def align(self, views, both):
        # Before cross-view mixing. Mask missing views symmetrically, including as negatives.
        loss = views.new_zeros((), dtype=torch.float32)
        q = views.shape[0]
        loc = torch.arange(q, device=views.device)
        features = [
            F.normalize(self.probe[j](views[:, i]).float(), dim=-1)
            for j, i in enumerate([0, 6, 7])
        ]
        for a, b, m in [(0, 1, both[:, 0]), (0, 2, both[:, 1]), (1, 2, both.all(1))]:
            sim = (features[a] @ features[b].T).float() / 0.116
            for score in (sim, sim.T):
                z = score.masked_fill(~m[None], -1.0e4)
                loss = loss + ((z.logsumexp(1) - z[loc, loc]) * m).sum() / q
        return loss / 6.0

    def encode_views(self, packed, g, valid, text, has_text):
        """Compute the shared representation and tokens before any target readout."""
        n = len(packed)
        c = self.c
        if (
            packed.shape != (n, 5, 256)
            or packed.dtype != torch.uint8
            or g.shape != (n, 2048)
            or text.shape != (n, 768)
            or valid.shape != (n,)
            or has_text.shape != (n,)
            or valid.dtype != torch.bool
            or has_text.dtype != torch.bool
        ):
            raise ValueError(
                "Check packed bytes, graph and language vectors, and validity masks"
            )
        fp = ((packed[..., None] >> self.bit) & 1).reshape(n, 5, 2048).float()
        use = torch.ones((n, 8), dtype=torch.bool, device=g.device)
        use[:, 6] = valid
        use[:, 7] = has_text if c["language"] else False
        available = use[:, 6:].clone()
        if self.training:
            use[:, 2:6] = torch.rand(n, 4, device=g.device) > c["view"]
            use[:, 6] = use[:, 6] & (torch.rand(n, device=g.device) > c["mask"])
            use[:, 7] = use[:, 7] & (torch.rand(n, device=g.device) > c["textmask"])
        fp = (
            F.dropout(
                F.normalize(fp, dim=-1) * (32.0 / math.sqrt(5)),
                c["input"],
                self.training,
            )
            * use[:, 1:6, None]
        )
        g = F.normalize(g.float() - self.mu, dim=1) * (32.0 * valid[:, None])
        t = ((text.float() - self.text_mean) / self.text_std).clamp(-5, 5)
        t = F.normalize(t, dim=1) * (26.0 * available[:, 1, None])
        a = self.raw(fp.flatten(1))
        v = self.front(a)
        z = torch.bmm(fp.transpose(0, 1), self.channels).transpose(0, 1)
        b = self.graph(F.dropout(g, 0.075, self.training))
        h = self.language(F.dropout(t, 0.14, self.training))
        x = torch.cat((v[:, None], z, b[:, None], h[:, None]), 1)
        extra = (
            self.align(x, available)
            if self.training and c["align"] > 0
            else a.new_zeros(())
        )
        x = self.standardize(x) + self.identities
        for enc in self.encoders:
            x = enc(x, use)
        w = self.role(x).float()
        if not c["roles"]:
            w = w.mean(-1, keepdim=True).expand_as(w)
        w = w.masked_fill(~use[:, :, None], -1.0e4).softmax(1)
        slots = torch.bmm(w.transpose(1, 2), self.view(x))
        # Each channel can devote capacity to several views via two pooled components.
        v = slots[:, :3] + 0.45 * slots[:, 3:]
        mean = v.mean(1)
        rate = self.bridge(torch.cat([a, mean], 1))
        m = a + rate * mean
        for layer in self.shared:
            m = m + 0.55 * layer(m)
        common = self.finish(m)
        return common, v, mean, extra, x, use, w

    def forward(self, packed, g, valid, text, has_text, details=False, *, context=False):
        c = self.c
        common, v, mean, extra, x, use, w = self.encode_views(
            packed, g, valid, text, has_text
        )
        delta = self.local(v - mean[:, None])
        heads = common[:, None] + c["residual"] * delta
        y = (
            torch.bmm(heads.transpose(0, 1), self.heads).transpose(0, 1).float()
            + self.bias
        )
        main, offset = y.chunk(2, 2)
        y = torch.cat((main, offset), 1)
        if context:
            return y, extra, common, x, use
        if details:
            return y, extra, w, common
        return y, extra
