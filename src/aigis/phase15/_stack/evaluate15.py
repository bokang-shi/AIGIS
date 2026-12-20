"""AIGIS evaluate15 computations."""

from .bridge14 import layout
from .space14 import R
import numpy as np
import pandas as pd


def panelids(q, x):
    # For the conditional diagnostic use measured pairs with both candidates available in the reference union.
    d = pd.read_table(
        R / "banks/mask_23/records.tsv.gz",
        usecols=["mixed", "panel", "doc", "q", "t", "y"],
    )
    a = d[d.mixed].drop_duplicates(["panel", "q", "doc", "t", "y"])
    pairs = (
        a[a.y == 1]
        .merge(a[a.y == 0], on=["panel", "q", "doc"])
        .query("t_x!=t_y")
        .sort_values("q")
    )
    off, j = layout(q)
    idx = np.full((len(off), 2637), -1, "i2")
    idx[q, x] = j
    l = idx[pairs.q, pairs.t_x]
    r = idx[pairs.q, pairs.t_y]
    both = (l >= 0) & (r >= 0)
    d = pairs[both].copy().reset_index(drop=True)
    return d, l[both].astype("u1"), r[both].astype("u1")
