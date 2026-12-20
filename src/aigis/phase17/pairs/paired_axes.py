"""Whiten two sets of external features around their training means.

The learned linear map W turns feature rows x and p into x W páµ€.
Compute the paired axes under their external empirical feature covariances,
then return restricted embeddings for an arbitrary set of new inputs. No
centering operation or normalisation is fit on the new inputs.
"""

import torch


def precondition(train, ridge=1.0e-5):
    if ridge <= 0 or train.ndim != 2 or not len(train):
        raise ValueError("Require a feature matrix and a positive ridge")
    mean = train.mean(0)
    v = train - mean
    cov = v.T @ v / len(train)
    cov.diagonal().add_(ridge)
    return mean, torch.linalg.cholesky(cov)


def coupled_axes(left, right, w, rank):
    if not 1 <= rank <= min(w.shape):
        raise ValueError("Invalid rank")
    u = left[1]
    v = right[1]
    a, s, bt = torch.linalg.svd(u.T @ w @ v, full_matrices=False)
    root = s[:rank].sqrt()
    d = torch.linalg.solve_triangular(u.T, a[:, :rank] * root, upper=True)
    p = torch.linalg.solve_triangular(v.T, bt[:rank].T * root, upper=True)
    return d, p, s


def compose(left, right, mode="paired"):
    if left.shape != right.shape or left.ndim != 2:
        raise ValueError("Expected aligned feature pairs")
    if mode == "paired":
        return left * right
    if mode == "concat":
        return torch.cat((left, right), 1)
    c = left[:, :, None] * right[:, None, :]
    if mode == "tensor":
        return c.flatten(1)
    if mode == "symmetric":
        return 0.5 * (c + c.transpose(1, 2)).flatten(1)
    if mode == "alternating":
        return 0.5 * (c - c.transpose(1, 2)).flatten(1)
    raise KeyError(mode)
