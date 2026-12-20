"""Target-conditioned interpretation of the AIGIS molecular views.

The shared route consumes protein representations, never receptor indices.
Its outputs use the same channel order as the AIGIS multi-source objective.
The fixed head is optional when scoring additional proteins.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from aigis.phase16.molecular_views import ViewModel


class ReceptorAttention(nn.Module):
    """Construct protein-specific readouts over the molecular channels.

    With R protein representations, L molecules and V view tokens, the
    intermediate compatibility matrix has shape L x V x R. No L x V x R x D
    materialisation is required. Each receptor attends to views independently.
    """

    def __init__(
        self,
        molecular_dim,
        token_dim,
        receptor_dim,
        width=512,
        rank=144,
        drop=0.17,
        conditional=True,
        cross=64,
    ):
        super().__init__()
        self.conditional = conditional
        self.rank = rank
        self.cross = cross
        self.register_buffer("mean", torch.zeros(receptor_dim))
        self.register_buffer("scale", torch.ones(receptor_dim))
        self.protein = nn.Sequential(
            nn.Linear(receptor_dim, width, bias=False),
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(width, width),
            nn.LayerNorm(width),
            nn.SiLU(),
        )
        self.shared = nn.Sequential(
            nn.LayerNorm(molecular_dim), nn.Linear(molecular_dim, 6 * rank)
        )
        self.panel = nn.Linear(width, 6 * rank)
        self.prior = nn.Linear(width, 6)
        if conditional:
            self.read = nn.Sequential(
                nn.LayerNorm(token_dim), nn.Linear(token_dim, 4 * cross)
            )
            self.bank = nn.Linear(width, 4 * cross)
            self.baseline = nn.Linear(width, 8)
            self.factor = nn.Parameter(torch.full((3,), 0.35))
        self.gain = nn.Parameter(torch.tensor([2.0, 2.0, 1.0, 0.65, 0.55, 0.45]))

    @torch.no_grad()
    def calibrate(self, known_proteins):
        if known_proteins.shape[0] < 2:
            raise ValueError("At least two training proteins are required")
        std, mean = torch.std_mean(known_proteins.float(), dim=0, unbiased=False)
        self.mean.copy_(mean)
        self.scale.copy_(std.clamp_min(1.0e-5))

    def context(self, receptors):
        x = ((receptors - self.mean) / self.scale).clamp(-6.0, 6.0)
        return self.protein(x)

    def forward(self, shared, tokens, present, receptors, explain=False):
        batch, views, _ = tokens.shape
        if self.conditional and (
            views != 8 or present is None or present.shape != (batch, views)
        ):
            raise ValueError(
                "Cross-attention expects the eight molecular tokens and their mask"
            )
        rec = self.context(receptors)
        m = self.shared(shared).unflatten(1, (6, self.rank))
        p = self.panel(rec).unflatten(1, (6, self.rank))
        z = torch.bmm(m.transpose(0, 1), p.permute(1, 2, 0)).transpose(0, 1)
        y = (
            z.float() * (self.gain / math.sqrt(self.rank))[None, :, None]
            + self.prior(rec).float().T
        )
        allocation = None
        if self.conditional:
            x = self.read(tokens).view(batch * views, 4, self.cross).transpose(0, 1)
            e = self.bank(rec).view(len(rec), 4, self.cross).permute(1, 2, 0)

            def score(i):
                v = torch.mm(x[i], e[i]).view(batch, views, len(rec))
                return v / math.sqrt(self.cross)

            raw = score(0).float() + self.baseline(rec).float().T
            allocation = raw.masked_fill(~present[..., None], -1.0e4).softmax(dim=1)
            added = torch.stack(
                [(score(i + 1) * allocation).sum(1) for i in range(3)], 1
            )
            y = torch.cat((y[:, :3] + added * self.factor[None, :, None], y[:, 3:]), 1)
        if explain:
            return y, allocation
        return y


class ConditionedViews(nn.Module):
    """Score the catalogue through fixed and receptor-conditioned branches.

    Use score_unseen for a different receptor axis. The caller must supply the
    same sequence representation and ordering of features used during fitting.
    """

    def __init__(self, config, targets, receptor_dim):
        super().__init__()
        self.c = config
        self.molecule = ViewModel(config, targets)
        self.receptor = ReceptorAttention(
            config["latent"],
            config["token"],
            receptor_dim,
            width=config.get("receptor_width", 512),
            rank=config.get("receptor_rank", 144),
            drop=config.get("receptor_drop", 0.17),
            conditional=config.get("cross_attention", True),
            cross=config.get("cross_width", 64),
        )
        self.confidence = nn.Sequential(nn.Linear(14, 24), nn.SiLU(), nn.Linear(24, 3))
        nn.init.zeros_(self.confidence[-1].weight)
        nn.init.constant_(self.confidence[-1].bias, -0.8)

    def score_unseen(self, inputs, receptor_features, explain=False):
        common, _, _, _, x, use, _ = self.molecule.encode_views(*inputs)
        return self.receptor(common, x, use, receptor_features, explain=explain)

    def score_blocks(self, inputs, receptor_features, block_size=512):
        """Yield raw logits in target order, encoding the molecule batch once.

        Apply target-axis probability normalization only after all blocks have
        been concatenated. Training dropout must be disabled for inference.
        """
        if self.training or block_size < 1 or receptor_features.shape[0] == 0:
            raise ValueError(
                "Use eval mode and a positive block size for at least one protein"
            )
        common, _, _, _, x, use, _ = self.molecule.encode_views(*inputs)
        for block in receptor_features.split(block_size):
            yield self.receptor(common, x, use, block)

    def forward(self, inputs, receptor_features, support, use_inductive_only=None):
        base, auxiliary, common, x, use = self.molecule(*inputs, context=True)
        share = self.receptor(common, x, use, receptor_features)
        if base.shape != share.shape or support.shape != (base.shape[-1], 2):
            raise ValueError("The joint route requires the trained protein ordering")

        def contrast(z):
            first = F.log_softmax(z[:, :2].float(), dim=2).clamp_min(-24.0) / 6.0
            final = z[:, 2:3].float().tanh()
            return torch.cat((first, final), 1).transpose(1, 2)

        a, b = contrast(base.detach()), contrast(share.detach())
        strength = support.unsqueeze(0).expand(len(base), -1, -1)
        features = torch.cat([a, b, a - b, (a - b).abs(), strength], 2)
        trust = self.confidence(features).float().sigmoid().transpose(1, 2)
        if use_inductive_only is not None:
            trust = torch.where(use_inductive_only, 1.0, trust)
        mixed = base + trust.repeat(1, 2, 1) * (share - base)
        return mixed, base, share, auxiliary, trust
