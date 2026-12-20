"""Molecular views with a mixture of assay programmes and a receptor encoder.

The study latent variable is drawn once for a molecule. A response is defined
only conditional on recording that target. Unobserved pairs incur observation
loss only. The receptor route maps arbitrary rows of protein descriptors into
a common set of response and visibility coordinates.
"""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from aigis.phase16.molecular_views import ViewModel


@dataclass
class Programmes:
    log_probability: torch.Tensor
    exposure: torch.Tensor
    response: torch.Tensor
    auxiliary: torch.Tensor

    def marginal(self):
        """Marginalise before reporting a contrast against the measured weak class."""
        weight = self.log_probability.unsqueeze(2)
        evidence = weight + F.logsigmoid(self.exposure)
        active = torch.logsumexp(evidence + F.logsigmoid(self.response), 1)
        weak = torch.logsumexp(evidence + F.logsigmoid(-self.response), 1)
        seen = torch.logsumexp(evidence, 1)
        unseen = torch.logsumexp(weight + F.logsigmoid(-self.exposure), 1)
        observed = seen - unseen
        return torch.cat(
            (torch.stack((active, observed, active - weak), 1), self.auxiliary), 1
        )

    def expected_share(self, quadrature=False):
        """Contribution to a molecule's recall when selected, under the joint model.

        Conditional on a programme, recorded active calls are independent.
        The integral for E[1/(1+other hits)] is approximated by quadrature
        when quadrature=True. The default uses a first-moment denominator.
        """
        logp = F.logsigmoid(self.exposure) + F.logsigmoid(self.response)
        p = logp.exp()
        if quadrature:
            import numpy as np

            t, w = np.polynomial.legendre.leggauss(12)
            contribution = torch.zeros_like(p)
            for node, weight in zip(t, w, strict=True):
                a = torch.log1p(-p * ((float(node) + 1) * 0.5))
                contribution = contribution + float(0.5 * weight) * torch.exp(
                    a.sum(-1, keepdim=True) - a
                )
            log_offset = contribution.clamp_min(1.0e-30).log()
        else:
            log_offset = -(p.sum(-1, keepdim=True) - p).clamp_min(0.0).log1p()
        return torch.logsumexp(self.log_probability[:, :, None] + logp + log_offset, 1)


def programme_loss(
    state, sign, labels, *, feedback=False, independent=False, power=0.82
):
    """Return molecule-weighted losses for panel membership and observed response.

    Each receptor enters the observed set once, even when measured on several
    endpoints. Each measured endpoint gets a response term. Source 2 lacks
    a weak comparator. Its positive-only rows cannot imply a measured negative.
    """
    obs, resp, aux = state.exposure, state.response, state.auxiliary
    n, k, t = obs.shape
    q, j, e, y = labels.T
    w = obs.new_ones(len(q))
    present = obs.new_zeros(n * t).scatter_add_(0, t * q + j, w)
    norm = present[t * q + j].reciprocal()
    count = obs.new_zeros(n).scatter_add_(0, q, norm)
    use = (e != 2).to(obs.dtype)
    samples = obs.new_zeros(n).scatter_add_(0, q, use)
    observed = obs[q, :, j]
    response = resp[q, :, j]
    predictor = aux[q, 1, j] * sign[q] + aux[q, 2, j] * (
        (e == 0).float() - (e == 1).float()
    )
    binary = F.logsigmoid(
        (response + predictor[:, None]) * (2.0 * y.float() - 1.0)[:, None]
    )
    prob = state.log_probability

    def rows(x):
        return x.new_zeros(n, k).index_add_(0, q, x)

    if independent:
        logyes = (prob[:, :, None] + F.logsigmoid(obs)).logsumexp(1)
        logno = (prob[:, :, None] + F.logsigmoid(-obs)).logsumexp(1)
        likelihood = logno.sum(1) + obs.new_zeros(n).scatter_add_(
            0, q, norm * (logyes[q, j] - logno[q, j])
        )
        post = (prob[q] + F.logsigmoid(observed)).log_softmax(1)
        if not feedback:
            post = post.detach()
        conditional = obs.new_zeros(n).scatter_add_(
            0, q, (post + binary).logsumexp(1) * use
        )
    else:
        log_panel = rows(observed * norm[:, None]) - F.softplus(obs).sum(-1)
        likelihood = (prob + log_panel).logsumexp(1)
        post = (prob + log_panel).log_softmax(1)
        if not feedback:
            post = post.detach()
        conditional = (post + rows(binary * use[:, None])).logsumexp(1)
    return -(likelihood / count.clamp_min(1.0).pow(power)).mean(), -(
        conditional / samples.clamp_min(1.0).pow(0.8)
    ).mean()


def panel_defaults(**kw):
    out = {
        "programmes": 4,
        "latent_rank": 128,
        "protein_width": 640,
        "protein_drop": 0.18,
        "direct_weight": 0.46,
        "shared_weight": 0.30,
        "mixture_weight": 0.52,
        "observation_weight": 0.19,
        "activity_weight": 0.47,
        "independent": False,
        "feedback": False,
        "fixed_dropout": 0.09,
        "pooled_views": True,
    }
    out.update(kw)
    return out


class ProgrammeHead(nn.Module):
    """Observation and pharmacological attention have different molecular tokens.

    Each head evaluates all proteins with a matrix product. No fitted parameter
    is keyed by protein ID. The support variable is needed only for the optional
    blend with the previous fixed-catalogue predictor.
    """

    def __init__(self, c, protein_dim):
        super().__init__()
        self.k = k = c["programmes"]
        self.rank = d = c["latent_rank"]
        w = c["protein_width"]
        token = c["token"]
        hidden = c["latent"]
        self.pooled = c["pooled_views"]
        self.register_buffer("mean", torch.zeros(protein_dim))
        self.register_buffer("scale", torch.ones(protein_dim))
        self.receptor = nn.Sequential(
            nn.Linear(protein_dim, w, bias=False),
            nn.LayerNorm(w),
            nn.SiLU(),
            nn.Dropout(c["protein_drop"]),
            nn.Linear(w, w),
            nn.LayerNorm(w),
            nn.SiLU(),
        )
        self.prevalence = nn.Linear(w, 2 * k + 3)
        self.basis = nn.Linear(w, 5 * d)
        self.view_attention = nn.Sequential(
            nn.LayerNorm(token), nn.Linear(token, 2 * k)
        )
        self.view_value = nn.Sequential(
            nn.LayerNorm(token), nn.Linear(token, 2 * d), nn.SiLU()
        )
        self.phase = nn.Linear(2 * d, d)
        self.mixture = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, 384),
            nn.SiLU(),
            nn.Dropout(0.16),
            nn.Linear(384, k * 2),
        )
        self.context = nn.Sequential(
            nn.LayerNorm(hidden), nn.Linear(hidden, (2 * k + 3) * d)
        )
        self.scale_output = nn.Parameter(torch.tensor([1.8, 1.0, 0.8, 0.63, 0.38]))
        self.breadth = nn.Parameter(torch.linspace(-0.8, 0.82, k))
        # One gate for ranking and one for measured response. No batch statistics.
        self.route = nn.Parameter(
            torch.tensor(
                [[0.14, -0.27, 0.16, -0.12, 0.05], [-0.36, -0.12, 0.10, -0.1, 0.05]]
            )
        )

    @torch.no_grad()
    def calibrate(self, train):
        if (
            len(train) < 2
            or train.ndim != 2
            or train.shape[1] != len(self.mean)
            or not torch.isfinite(train).all()
        ):
            raise ValueError("Expected finite receptor training rows")
        sd, mu = torch.std_mean(train.float(), 0, unbiased=False)
        self.mean.copy_(mu)
        self.scale.copy_(sd.clamp_min(1.0e-5))

    def encode(self, desc):
        if desc.ndim != 2 or desc.shape[1] != len(self.mean):
            raise ValueError("Protein descriptors do not match the training schema")
        p = self.receptor(((desc.float() - self.mean) / self.scale).clamp(-6.0, 6.0))
        return self.basis(p).view(len(p), 5, -1), self.prevalence(p)

    def forward(self, common, tokens, mask, descriptors):
        n = len(common)
        p, bias = self.encode(descriptors)
        x = self.context(common).reshape(n, 2 * self.k + 3, -1)
        logit, breadth = self.mixture(common).float().chunk(2, 1)
        if self.pooled:
            w = (
                self.view_attention(tokens)
                .float()
                .masked_fill(~mask[:, :, None], -1.0e4)
                .softmax(1)
            )
            s = torch.bmm(w.transpose(1, 2), self.view_value(tokens))
            states = x[:, :-3] + 0.72 * self.phase(s)
        else:
            states = x[:, :-3]
        offsets = bias.float().T

        def state_channel(h):
            block = slice(h * self.k, (h + 1) * self.k)
            y = states[:, block].reshape(-1, self.rank) @ p[:, h].T
            return (
                y.reshape(n, self.k, -1).float()
                * (self.scale_output[h] / math.sqrt(self.rank))
                + offsets[None, block]
            )

        exposure = (
            state_channel(0) + breadth[:, :, None] + self.breadth[None, :, None] - 7.15
        )
        response = state_channel(1)
        domain = torch.bmm(
            x[:, -3:].transpose(0, 1), p[:, 2:].permute(1, 2, 0)
        ).transpose(0, 1)
        aux = (
            domain.float()
            * (self.scale_output[2:] / math.sqrt(self.rank))[None, :, None]
            + offsets[None, -3:]
        )
        return Programmes(logit.log_softmax(1), exposure, response, aux)

    def combine(self, direct, shared, support, drop_mask=None):
        def align(x):
            return x - x.logsumexp(2, keepdim=True)

        tilted = align(shared[:, :2])
        initial = align(direct[:, :2])
        contrast = (tilted - initial).detach().abs().clamp(max=5.0)
        agreement = (
            torch.tanh(direct[:, 2] / 2.0) * torch.tanh(shared[:, 2] / 2.0)
        ).detach()
        abundance = support.float().log1p().clamp(max=10.0)[None, None, :]
        coef = self.route
        delta = tilted.detach().amax(2, keepdim=True) - tilted.detach()
        u = (
            coef[:, 0][None, :, None]
            + coef[:, 1][None, :, None] * abundance
            + coef[:, 2][None, :, None] * agreement[:, None]
            + coef[:, 3][None, :, None] * contrast
            - coef[:, 4][None, :, None] * delta.clamp(max=7.0)
        )
        fraction = u.sigmoid()
        if drop_mask is not None:
            fraction = torch.where(drop_mask, 1.0, fraction)
        mix = torch.cat((fraction[:, :1], fraction[:, :1], fraction[:, 1:]), 1).repeat(
            1, 2, 1
        )
        offset = torch.cat((tilted - initial, shared[:, 2:] - direct[:, 2:]), 1)
        return direct + mix * offset, fraction


class PanelViews(ViewModel):
    """A multiview trunk plus a variable-length receptor readout and an optional catalogue head."""

    def __init__(self, c, targets, protein_dim):
        super().__init__(c, targets)
        self.programme = ProgrammeHead(c, protein_dim)

    def forward(self, packed, g, valid, text, has_text, *, descriptors, support=None):
        """Score the supplied proteins. With support, preserve the trained catalogue order."""
        if support is None:
            return self.score_external((packed, g, valid, text, has_text), descriptors)
        return self.components(
            (packed, g, valid, text, has_text), descriptors, support
        )[0]

    def components(self, inputs, descriptors, support=None):
        direct, aux, features, tokens, valid = super().forward(*inputs, context=True)
        state = self.programme(features, tokens, valid, descriptors)
        shared = state.marginal()
        if support is None:
            return state, shared
        if len(descriptors) != direct.shape[-1] or support.shape != (len(descriptors),):
            raise ValueError("Fixed prediction requires the training protein axis")
        drop = None
        if self.training and self.c["fixed_dropout"]:
            drop = (
                torch.rand((1, 1, len(support)), device=direct.device)
                < self.c["fixed_dropout"]
            )
        blended, frac = self.programme.combine(direct, shared, support, drop)
        return blended, direct, shared, state, frac, aux

    def score_external(self, inputs, descriptors, block=1024):
        """No fixed output neurons are used for the supplied receptor rows."""
        if self.training or not len(descriptors) or block <= 0:
            raise ValueError("Use evaluation mode with one or more receptors")
        common, _, _, _, tokens, valid, _ = self.encode_views(*inputs)
        return torch.cat(
            [
                self.programme(common, tokens, valid, p).marginal()
                for p in descriptors.split(block)
            ],
            2,
        )
