"""Fuse the Broad and General teacher rankings. Keep association priority and top ten selection separate."""

from .combine import BO
from .combine import GO
from .combine import fields
import numpy as np


def roles(m):
    q, x, u = fields(m)
    y = u[BO]
    g = u[GO]
    u["parent_gap"] = np.log((y + 0.5) / (g + 0.5))
    u["series"] = np.maximum(u["distC"], u["distB"]) - u["distW"]
    u["expanded"] = u["distP23"] - u["distW"]
    u["rescue"] = np.minimum(g, y)
    u["local_evidence"] = np.log((u["expand_local"] + 1) / (u["wide_hybrid"] + 1))
    u["local_relative"] = np.log((u["expand_local"] + 1) / (g + 1))
    u["agreement_strength"] = np.log((u["W_mean"] + 0.01) / (u["G_mean"] + 0.01))
    u["deep_relative"] = np.log((u["wide_deep"] + 0.5) / (y + 0.5))
    u["chemical_relative"] = np.log((u["aigis_cb"] + 0.5) / (g + 0.5))
    return q, x, u


def layout(q):
    edges = np.r_[0, np.flatnonzero(np.diff(q)) + 1]
    assert np.array_equal(q[edges], np.arange(len(edges)))
    return edges, np.arange(len(q)) - edges[q]
