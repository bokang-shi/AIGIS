"""Immutable references to Phase XIII chemistry and the current release workspace."""

from ._location import PH13
from ._location import PH14
import numpy as np
import pandas as pd

D = PH14

R = PH13

O = R / "competition/outputs"

P = O / "ppb36"

W = O / "breadth"

F = O / "forward34"

D0 = D / "fusion"

ax = pd.read_table(P / "axes.tsv")

u0 = ax.t.to_numpy()

two = u0[ax.both]


def read(p, names=None):
    with np.load(p) as f:
        return {k: f[k] for k in (names or f.files)}


def common():
    z = np.load(W / "table.npz")
    tt = pd.Index(z["ids"]).get_indexer(ax.target)
    cnt = np.load(W / "all/links.npz")["active"]
    return np.where(tt >= 0, cnt[tt], 0)
