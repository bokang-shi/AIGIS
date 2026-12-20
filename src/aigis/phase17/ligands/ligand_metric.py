"""Condition retrieval geometry on recorded multi-target profiles.

Only reference labels are needed. A query is represented by its structure.
The nuisance model predicts the *latent state* of a training molecule from
its normalised association vector, which prevents each target in a panel
from being treated as an independent ligand in the covariance estimate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F


@torch.no_grad()
def states(encoder, bank, *, batch=1024, dest="cpu"):
    """Capture the exact input of the trained target readout, in evaluation mode."""
    if encoder.training or batch < 1:
        raise ValueError("Use an evaluation-mode encoder and a positive batch size")
    width = encoder.output.in_features
    out = torch.empty((len(bank), width), dtype=torch.float32, device=dest)
    for start in range(0, len(bank), batch):
        sl = slice(start, start + batch)
        collected = []

        def record(_mod, args, collected=collected):
            collected.append(args[0])

        handle = encoder.output.register_forward_pre_hook(record)
        try:
            encoder(*bank.inputs(sl))
        finally:
            handle.remove()
        if len(collected) != 1 or collected[0].shape != out[sl].shape:
            raise ValueError("Unexpected readout layout")
        out[sl].copy_(F.normalize(collected[0].float(), dim=1))
    return out


@torch.no_grad()
def merged(components, device):
    """The inner product is the mean cosine over equally weighted trained encoders."""
    if not components or any(
        len(x) != len(components[0]) or x.ndim != 2 for x in components
    ):
        raise ValueError("Use aligned ligand embeddings")
    n = len(components[0])
    width = sum(x.shape[1] for x in components)
    output = torch.empty((n, width), device=device, dtype=torch.float32)
    off = 0
    for x in components:
        end = off + x.shape[1]
        output[:, off:end].copy_(x)
        off = end
    output *= len(components) ** (-0.5)
    return output


def fractions(y):
    """Each reference structure receives one unit of total loading across its targets."""
    if y.format != "csr" or not y.has_canonical_format or not np.all(y.data == 1):
        raise ValueError("Provide binary reference incidence as canonical CSR")
    degree = np.diff(y.indptr)
    if np.any(degree < 1):
        raise ValueError("All reference molecules need an association")
    z = y.astype(np.float32, copy=True)
    z.data = 1.0 / np.repeat(degree.astype("f"), degree)
    return z


@dataclass(frozen=True)
class ProfileMetric:
    mean: torch.Tensor
    total: torch.Tensor
    noise: torch.Tensor
    prototypes: torch.Tensor

    def rotation(self, which, ridge=0.25):
        """The returned matrix T obeys TT'=(C+lambda I)^(-1)."""
        if ridge <= 0 or which not in ("global", "within"):
            raise ValueError("Bad metric")
        empirical = self.total if which == "global" else self.noise
        m = empirical.clone()
        m.diagonal().add_(ridge * self.total.diagonal().mean().clamp_min(1.0e-9))
        chol = torch.linalg.cholesky(m)
        ident = torch.eye(len(chol), device=m.device, dtype=m.dtype)
        return torch.linalg.solve_triangular(chol.T, ident, upper=True)


def _incidence(z, device):
    return (
        torch.as_tensor(
            np.repeat(np.arange(z.shape[0]), np.diff(z.indptr)), device=device
        ),
        torch.as_tensor(z.indices, device=device, dtype=torch.long),
        torch.as_tensor(z.data, device=device, dtype=torch.float32),
    )


@torch.no_grad()
def fit_metric(reference, labels, *, strength=8.0, limit=32768):
    """Fit the profile regression and total/conditional covariance on references.

    Let U be the centred features, Z the row-normalised incidence, and
    A=(Z'Z+strength I)^(-1)Z'U. The conditional metric uses the regularised
    residual moment ((U-ZA)'(U-ZA)+strength A'A)/n. The implementation uses
    its algebraic equivalent (U'U-U'ZA)/n without a second full feature bank.
    """
    if (
        reference.ndim != 2
        or reference.dtype != torch.float32
        or len(reference) != len(labels.indptr) - 1
    ):
        raise ValueError("Reference axes do not align")
    if strength <= 0 or limit < 1:
        raise ValueError("Positive shrinkage and block sizes required")
    device = reference.device
    n, d = reference.shape
    mean = reference.mean(0)
    total = torch.zeros((d, d), device=device)
    for block in reference.split(limit):
        centred = block - mean
        total.addmm_(centred.T, centred)
    total /= n
    z = fractions(labels)
    i, j, mass = _incidence(z, device)
    idx = torch.argsort(j)
    keys = torch.stack((i[idx], j[idx])).T.contiguous()
    weights = mass[idx]
    del idx, i, j, mass
    cross = torch.zeros((z.shape[1], d), device=device)
    for start in range(0, len(weights), limit):
        sl = slice(start, start + limit)
        left, right = keys[sl].unbind(-1)
        values = reference.index_select(0, left)
        values.sub_(mean).mul_(weights[sl, None])
        cross.index_add_(0, right, values)
    gram = torch.as_tensor(
        (z.T @ z).toarray(order="C"), device=device, dtype=torch.float32
    )
    gram.diagonal().add_(strength)
    fitted = torch.cholesky_solve(cross, torch.linalg.cholesky(gram))
    noise = total - cross.T @ fitted / n
    result = ProfileMetric(
        mean, 0.5 * (total + total.T), 0.5 * (noise + noise.T), fitted
    )
    if not torch.isfinite(noise).all():
        raise FloatingPointError("Covariance not finite")
    return result


@torch.no_grad()
def neighbours(
    query,
    reference,
    k,
    *,
    metric=None,
    within=False,
    remove=None,
    qblock=1536,
    rblock=32768,
):
    """Batched exhaustive cosine neighbours on the chosen representation.

    For the residual-only diagnostic, remove the fitted *reference* profile
    component. No measured outcomes, assumed labels or profile predictions
    of any query enter this function. Equal-score ties follow torch.topk.
    """
    if query.ndim != 2 or reference.ndim != 2 or query.shape[1] != reference.shape[1]:
        raise ValueError("Check latent axes")
    if not 0 < k <= min(len(reference), rblock) or qblock < 1:
        raise ValueError("Invalid block dimensions")
    if (within or remove is not None) and metric is None:
        raise ValueError("A fitted metric is required")
    if remove is not None and remove.shape != (len(reference), len(metric.prototypes)):
        raise ValueError("Wrong reference labels")
    T = None if metric is None else metric.rotation("within" if within else "global")
    device = query.device
    q = F.normalize(query if T is None else (query - metric.mean) @ T, dim=1)
    sim = torch.full((len(q), k), -torch.inf, device=device, dtype=q.dtype)
    ids = torch.full((len(q), k), -1, device=device, dtype=torch.int64)
    work = fractions(remove) if remove is not None else None
    for start in range(0, len(reference), rblock):
        sl = slice(start, start + rblock)
        x = reference[sl]
        if T is not None:
            x = x - metric.mean
            if work is not None:
                i, j, mass = _incidence(work[sl], device)
                for p in range(0, len(i), rblock):
                    st = slice(p, p + rblock)
                    adjust = metric.prototypes.index_select(0, j[st])
                    adjust.mul_(mass[st, None])
                    x.index_add_(0, i[st], adjust, alpha=-1.0)
            x = x @ T
        x = F.normalize(x, dim=1).T.contiguous()
        for a in range(0, len(q), qblock):
            sq = slice(a, a + qblock)
            dots = q[sq] @ x
            hi, ix = torch.topk(dots, min(k, x.shape[1]), dim=1, sorted=False)
            del dots
            values, position = torch.topk(
                torch.cat((sim[sq], hi), dim=1), k, dim=1, sorted=True
            )
            bank = torch.cat((ids[sq], ix + start), dim=1)
            sim[sq] = values
            ids[sq] = bank.gather(1, position)
    if (ids < 0).any() or not torch.isfinite(sim).all():
        raise ArithmeticError("Invalid neighbours")
    return ids.to(torch.int32).cpu().numpy(), sim.cpu().numpy()


@torch.no_grad()
def prototypes(query, metric, *, within=True):
    T = metric.rotation("within" if within else "global")
    key = metric.prototypes @ T
    q = F.normalize((query - metric.mean) @ T, dim=1)
    w = F.normalize(key, dim=1)
    return q, w
