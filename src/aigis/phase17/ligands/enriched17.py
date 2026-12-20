"""Enable extra target channels without changing the initial function.

A zero-initialised extension of the molecular input preserves the starting
network, parameterisation of all prior features and random stream at step 0.
"""

import torch
from torch import nn

from .profile_kernel17 import WitnessProfiles


class EnrichedProfiles(WitnessProfiles):
    def __init__(self, extra, **kwargs):
        super().__init__(**kwargs)
        lead = self.chem[0][0]
        with torch.random.fork_rng(devices=[]):
            projected = nn.Linear(lead.in_features + extra, lead.out_features)
        with torch.no_grad():
            projected.weight.zero_()
            projected.weight[:, : lead.in_features].copy_(lead.weight)
            projected.bias.copy_(lead.bias)
        self.chem[0][0] = projected
