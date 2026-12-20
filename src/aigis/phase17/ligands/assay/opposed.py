"""Train one structure-to-target function using opposed responses.

Two measurements on the same pair of proteins can show the opposite
preferences for two different ligands. Adding the margins for those two
ligands removes an arbitrary additive protein intercept.
"""

from __future__ import annotations

import itertools

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .paired_response import weights


def opposed(targets, pairs, *, same_study=False, condition=None):
    """Enumerate reversed orientations within matched endpoint and assay class.

    The optional conditioning vector can enforce any group assignment, such
    as a common evaluation fold for cross-fitted predictions.
    """
    left = targets[pairs["left"]]
    right = targets[pairs["right"]]
    if np.any(left == right):
        raise ValueError("Matched contrasts must have two proteins")
    keys = [np.minimum(left, right), np.maximum(left, right), pairs["endpoint"]]
    if "kind" in pairs:
        keys.append(pairs["kind"])
    if same_study:
        keys.append(pairs["doc"])
    if condition is not None:
        keys.append(condition)
    ix = np.lexsort(tuple(keys[::-1]))
    if not len(ix):
        return np.empty((3, 0), dtype=np.int64)
    shift = np.r_[True, np.zeros(len(ix) - 1, dtype=bool)]
    for k in keys:
        shift[1:] |= k[ix[1:]] != k[ix[:-1]]
    bound = np.r_[np.flatnonzero(shift), len(ix)]
    parts = []
    for i, j in itertools.pairwise(bound):
        if j - i == 1:
            continue
        group = ix[i:j]
        u = group[left[group] < right[group]]
        v = group[left[group] > right[group]]
        a = np.repeat(u, len(v))
        b = np.tile(v, len(u))
        ok = pairs["query"][a] != pairs["query"][b]
        if ok.any():
            parts.append(np.stack([a[ok], b[ok], np.full(ok.sum(), len(parts), dtype="i8")]))
    if parts:
        return np.concatenate(parts, axis=1)
    return np.empty((3, 0), dtype=np.int64)


def balanced(groups):
    if not len(groups):
        return np.empty(0)
    _, id, n = np.unique(groups, return_counts=True, return_inverse=True)
    return 1.0 / (len(n) * n[id])


def blocks(label):
    return (label[0] > 0) + 0.5 * (label[0] == 0), (label[1] > 0) + 0.5 * (label[1] == 0)


def reversal_score(pairs, triples, prediction):
    """Score change of orientation and simultaneous recovery of both orders."""
    a, b, k = triples
    if not len(a):
        raise ValueError("No opposed pairs")
    d = prediction[pairs["left"]] - prediction[pairs["right"]]
    u, v = blocks((d[a], d[b]))
    w = balanced(k)
    return {
        "groups": len(np.unique(k)),
        "combos": len(a),
        "direction": float(w @ (0.5 * (u + v))),
        "joint": float(w @ (u * v)),
        "switch": float(w @ ((d[a] + d[b] > 0) + 0.5 * (d[a] + d[b] == 0))),
    }


def paired_fit(x, targets, tasks, *, representation="independent", coef=0.0, ridge=0.015):
    """Ridge-regularised response and reversal losses with shared view weights.

    Input columns must be in six adjacent blocks, mean Dice first followed by
    the same features for the five constituent chemical fingerprints.
    """
    _n, p = x.shape
    if p % 6 or np.any(~np.isfinite(x)) or ridge <= 0 or coef < 0:
        raise ValueError("Invalid feature matrix")
    if representation not in ("independent", "shared", "exchangeable"):
        raise ValueError("Unknown parameterisation")
    delta = []
    w = []
    offset = 0
    coupled = []
    for pairs in tasks.values():
        d = x[pairs["left"]].astype("d") - x[pairs["right"]]
        a, b, g = opposed(targets, pairs)
        if len(a):
            coupled.append((a + offset, b + offset, balanced(g)))
        offset += len(d)
        delta.append(d)
        w.append(weights(pairs["doc"], pairs["query"]))
    delta = np.vstack(delta)
    w = np.concatenate(w) / len(tasks)
    scale = np.sqrt(w @ np.square(delta)).clip(0.05)
    delta /= scale
    if coef and not coupled:
        raise ValueError("No reversal support")
    more = []
    mass = []
    for u, v, z in coupled:
        if not coef:
            break
        more.extend([delta[u], delta[v], (delta[u] + delta[v]) / np.sqrt(2.0)])
        f = z * coef / len(coupled)
        mass.extend([0.25 * f, 0.25 * f, 0.5 * f])
    if more:
        delta = np.concatenate([delta] + more)
        w = np.concatenate([w] + mass) / (1.0 + coef)
    # For the constituent fingerprints, shrink departures from a shared
    # coefficient vector. A pure exchangeable model uses the mean response.
    d = p // 6
    if representation != "independent":
        atom = delta[:, d:].reshape(len(delta), 5, d)
        common = atom.mean(1)
        piece = [delta[:, :d], common]
        if representation == "shared":
            piece.append(0.25 * (atom - common[:, None]).reshape(len(delta), -1))
        delta = np.column_stack(piece)

    def loss(beta):
        margin = delta @ beta
        value = w @ np.logaddexp(0.0, -margin) + 0.5 * ridge * (beta @ beta)
        grad = ridge * beta - (w * expit(-margin)) @ delta
        return value, grad

    opt = minimize(
        loss,
        np.zeros(delta.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options={"gtol": 2.0e-7, "maxiter": 250, "ftol": 1.0e-11},
    )
    if not opt.success:
        raise ArithmeticError(opt.message)
    beta = opt.x
    if representation != "independent":
        common = np.tile(beta[d : 2 * d], (5, 1)) * 0.2
        if representation == "shared":
            varied = beta[2 * d :].reshape(5, d)
            common += 0.25 * (varied - varied.mean(0)[None])
        beta = np.r_[beta[:d], common.ravel()]
    return beta / scale
