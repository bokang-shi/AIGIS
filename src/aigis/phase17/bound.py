"""Bind a frozen receptor table to a molecular programme checkpoint.

The catalogue-specific route is intentionally separate from the shared
receptor-only route. The latter can score a new descriptor matrix.
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .programmes import PanelViews


def descriptors(path, key="global_mean"):
    if Path(path).suffix == ".npz":
        with np.load(path, allow_pickle=False) as z:
            x = z[key]
    else:
        x = np.load(path, allow_pickle=False)
    if x.ndim < 2 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("Expected finite descriptor rows")
    return np.ascontiguousarray(x.reshape(len(x), -1), dtype="f")


@dataclass
class Bound:
    model: PanelViews
    axis: torch.Tensor
    support: torch.Tensor

    @classmethod
    def from_checkpoint(cls, item, features, device, *, fold=None, targets=None):
        spec = item["programme"]
        c = spec["config"]
        if spec["schema"] != 1 or item["epoch"] != c["epochs"]:
            raise ValueError("Expected a completed programme fit")
        n = spec["targets"]
        if targets is not None and n != targets:
            raise ValueError("Does not cover the specified catalogue")
        if (
            spec["regime"] != ("history" if fold is None else "full")
            or spec["inputs"].get("fold") != fold
        ):
            raise ValueError("Programme was fitted for another partition")
        x = np.ascontiguousarray(features, dtype="f")
        if (
            x.shape != (n, spec["width"])
            or not np.isfinite(x).all()
            or spec["features"] != hashlib.sha256(x.view("u1")).hexdigest()
        ):
            raise ValueError("Descriptor rows differ from training")
        z = item["support"]
        if z.shape != (n,) or not torch.isfinite(z).all() or (z < 0).any():
            raise ValueError("Incorrect count vector")
        with torch.device("meta"):
            net = PanelViews(c, n, x.shape[1])
        net.load_state_dict(item["state"], strict=True, assign=True)
        return cls(
            net.to(device).eval(), torch.as_tensor(x, device=device), z.to(device)
        )

    def readouts(self, *args):
        fusion, direct, shared, state, frac, _ = self.model.components(
            args, self.axis, self.support
        )
        return fusion, direct, shared, state, frac

    def __call__(self, *args):
        return self.model(*args, descriptors=self.axis, support=self.support)
