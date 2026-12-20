"""Batched covariance and regularised transport from a library of reference ligands.

The first entry is the query. All other entries are training molecules.
"""

import torch


def covariance(packed, weights, power=1.0):
    """Tanimoto covariance. packed is (molecules,neighbours+1,views,bytes)."""
    if (
        packed.ndim != 4
        or packed.dtype != torch.uint8
        or packed.shape[2] != len(weights)
    ):
        raise ValueError("Provide a nonnegative weight per packed fingerprint.")
    if min(weights) < 0 or sum(weights) <= 0:
        raise ValueError("Require nonnegative weights with positive sum.")
    if power not in (1, 2, 3, 4):
        raise ValueError("Use a positive integer kernel power.")
    n, k, _nv, d = packed.shape
    shifts = torch.arange(8, dtype=torch.uint8, device=packed.device)
    out = torch.zeros((n, k, k), device=packed.device, dtype=torch.float32)
    for j, w in enumerate(weights):
        if not w:
            continue
        x = ((packed[:, :, j, :, None] >> shifts) & 1).reshape(n, k, -1)
        x = x.to(torch.float16 if x.is_cuda and d <= 256 else torch.float32)
        count = x.sum(-1, keepdim=True, dtype=torch.float32)
        both = torch.bmm(x, x.transpose(1, 2)).float()
        union = count + count.transpose(1, 2) - both
        out.addcdiv_(both, union.clamp_min_(1.0), value=w / sum(weights))
    out.diagonal(dim1=-2, dim2=-1).fill_(1.0)
    return out.pow_(power)


def weights_for_query(k, ridge):
    """Return KRR coefficients and the conditional variance, using training rows only."""
    if ridge <= 0:
        raise ValueError("Ridge must be positive.")
    c = k[:, 1:, 0:1]
    gram = k[:, 1:, 1:].clone()
    gram.diagonal(dim1=-2, dim2=-1).add_(ridge)
    L = torch.linalg.cholesky(gram)
    u = torch.cholesky_solve(c, L)[:, :, 0]
    return u, (k[:, 0, 0] - (u * c[:, :, 0]).sum(1)).clamp_min(0.0)


def agreement(k, semantic, temperature=13.0):
    """Retain excess similarity to the learned view over chemical expectation."""
    if semantic.shape != k[:, 1:, 0].shape:
        raise ValueError("Expect one semantic similarity for every reference molecule.")
    z = k[:, 1:, 0]
    return (temperature * (semantic + z) * 0.5).softmax(-1)
