"""Save fixed policies and quantify headroom, including removal of a dominant patent series."""

from .bridge14 import layout
import numpy as np


def order10(q, t, member, order, k=10):
    start, x = layout(q)
    n = len(start)
    s = np.full((n, x.max() + 1), -np.inf, "f")
    s[q, x] = member
    keep = np.argsort(-s, axis=1, kind="stable")[:, :k] + start[:, None]
    return t[
        np.take_along_axis(
            keep, np.argsort(-order[keep], axis=1, kind="stable"), axis=1
        )
    ]
