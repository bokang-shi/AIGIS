"""Conditional candidate ordering from response-separated historical votes."""

from __future__ import annotations

import numpy as np
import torch

from .ligand_transfer import evidence, memberships
from .query_support import neighbour_features


def observed_library(n_ligands, n_donors, i, t, y):
    """Observation, active and donor-centred active labels as sparse matrices."""
    marked = np.asarray(y).astype(bool)
    i = np.asarray(i)
    t = np.asarray(t)
    if marked.shape != i.shape:
        raise ValueError("Need a binary mark per measured record")
    obs = memberships(n_ligands, n_donors, i, t)
    yes = memberships(n_ligands, n_donors, i[marked], t[marked])
    count = np.bincount(t, minlength=n_donors)
    active = np.bincount(t[marked], minlength=n_donors)
    pi = (active + 0.5) / (count + 1.0)
    hits = yes.copy()
    hits.data[:] = 1.0
    rel = (obs.multiply(hits) - obs.multiply(pi[None, :])).tocsr()
    return obs, yes, rel.astype("f")


def labelled_votes(support, knn, projection):
    """Votes on donors first, then transport into each new receptor representation."""
    needed = ("chemical", "profile", "response")

    def similarity(k):
        return knn[k]

    near = np.column_stack([neighbour_features(similarity(k)) for k in needed]).astype(
        "f"
    )
    votes = []
    for table in support:
        for k in needed[:2]:
            z = evidence(knn[k + "_ids"], similarity(k), table) @ projection.T
            votes.append(
                (z.toarray() if hasattr(z, "toarray") else np.asarray(z)).astype("f")
            )
    return near, votes


def available_groups(groups):
    result = []
    for g in range(3):
        t = np.flatnonzero(groups == g)
        if len(t) < 20:
            raise ValueError(
                "At least twenty receptors per evidence group are required"
            )
        result.append(t)
    return result


def top(mat, index, k):
    exact = mat.to(torch.float64) - index * 1.0e-14
    return exact.topk(k, dim=1).indices


def proposals(raw, vote, groups):
    """Top ten raw candidates, then ten additional candidates by raw score plus ligand support."""
    out = []
    for g in groups:
        t = torch.as_tensor(g, device=raw.device)
        s = raw[:, t]
        j = top(s, t, 10)
        y = s + 2.0 * torch.log1p(20.0 * vote[:, t])
        y.scatter_(1, j, -float("inf"))
        out.append(t[torch.cat([j, top(y, t, 10)], dim=1)])
    return torch.stack(out, dim=1)


def rearrange(template, local):
    """Assign original slot values by learned score rank without changing the slot pool."""
    order = local.argsort(dim=-1, descending=True, stable=True)
    values = template.sort(dim=-1, descending=True).values
    return torch.zeros_like(values).scatter_(-1, order, values)


def rerank(template, idx, local):
    """A fixed stratum retains all its original positions across the full catalogue."""
    val = template.gather(1, idx.flatten(1)).reshape(idx.shape)
    ordered = rearrange(val, local)
    return template.scatter(1, idx.flatten(1), ordered.flatten(1))


def raw_inputs(field, response, neighbour_response, votes):
    """Create the fields used by the trained six-output conditional gate.

    Slots 1, 4 and 5 are unused by this particular gate.
    """
    n, t = field.shape
    raw = torch.zeros((n, t, 12), dtype=torch.float32)
    raw[..., 0] = field
    raw[..., 2] = response
    raw[..., 3] = neighbour_response
    for j, value in enumerate(votes):
        raw[..., 6 + j] = torch.as_tensor(value)
    return raw
