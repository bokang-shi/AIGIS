"""Scale extra feature channels at the final stage of the chemistry stem."""

from functools import lru_cache

import torch

from .conditional17 import transform

WIDTH = {"response": 12, "deletion": 16, "united": 28, "historical": 16}


def channels(kind):
    extras = []
    if kind in ("response", "united"):
        extras.append("conditional")
    if kind in ("deletion", "united", "historical"):
        extras.append("coverage")
    return extras


@lru_cache(None)
def _scale(dtype, device):
    return torch.tensor(
        [10.0, 20.0, 10.0, 1.0, 20.0, 5.0, 2.0, 30.0] * 2, device=device, dtype=dtype
    )


def coverage(x):
    # Conditional support among proximal witnesses spans several orders
    # of magnitude. Exact signed fields are preserved by the asinh mapping.
    return torch.asinh(x * _scale(x.dtype, x.device))


def extra_features(bank, row, idx, kind):
    maps = {"conditional": transform, "coverage": coverage}
    return [maps[key](bank[key][row][idx]) for key in channels(kind)]
