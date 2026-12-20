"""Fit both regularisations without retaining multiple observation Grams.

Matrices D and T have one axis per distinct training ligand and receptor,
respectively. Use cross similarities in matching column order at prediction.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg.lapack import spotrf, spotrs
from scipy.special import softmax

from ...phase16.signed_response import _roles, signed_gradients


def _blocks(n, batch):
    return (slice(i, min(n, i + batch)) for i in range(0, n, batch))


def cross_agreement(ligand, receptor, D):
    """Mean similarity to other ligands measured at the same training target."""
    ids = np.asarray(receptor)
    other = np.asarray(ligand)
    out = np.zeros(len(ids), dtype="f")
    order = np.argsort(ids, kind="stable")
    for group in np.split(order, np.flatnonzero(np.diff(ids[order])) + 1):
        if len(group) > 1:
            p = other[group]
            x = D[np.ix_(p, p)]
            out[group] = (x.sum(1) - x.diagonal()) / (len(p) - 1)
    return out


def _factor(D, T, d, t, ridge, batch):
    n = len(d)
    G = np.empty((n, n), dtype="f")
    frequency = (0.7 / np.bincount(d)[d]).astype("f")
    for s in _blocks(n, batch):
        u = D[d[s, None], d]
        u *= T[t[s, None], t]
        u += (d[s, None] == d) * frequency
        G[s] = u
    G.flat[:: n + 1] += ridge
    L, info = spotrf(G.T, lower=1, overwrite_a=1, clean=0)
    if info or not np.shares_memory(L, G):
        raise ArithmeticError("Unable to factor the observation covariance in place")
    return L


def _solve(L, source):
    u, info = spotrs(L, np.asfortranarray(source, dtype="f"), lower=1)
    if info:
        raise ArithmeticError("Unable to solve the regression system")
    return u


def _coefficients(L, source):
    v = _solve(L, np.column_stack((np.ones(len(source), "f"), source)))
    one = v[:, :1]
    u = v[:, 1:]
    return u - one * (u.sum(0) / one.sum()), one / one.sum()


def _weight(L, fixed, cross):
    h = _solve(L, cross.T)
    h -= fixed * h.sum(axis=0)
    return h.T


class DonorRoles:
    """Unaugmented interpolator. No target or molecule is removed at prediction."""

    def __init__(self, d, t, y, dc, tc, D, T, *, batch=128, correction=True):
        self.d = np.asarray(d, int)
        self.t = np.asarray(t, int)
        d, t = self.d, self.t
        self.y = np.asarray(y, "f")
        nd, nt = len(dc), len(tc)
        if (
            d.shape != t.shape
            or self.y.shape != d.shape
            or len(d) < 2
            or set(self.y.tolist()) != {0, 1}
        ):
            raise ValueError("Expected aligned mixed binary observations")
        if not np.array_equal(np.unique(d), np.arange(nd)) or not np.array_equal(
            np.unique(t), np.arange(nt)
        ):
            raise ValueError("Use contiguous training entity IDs")
        self.D = np.asarray(D, "f")
        T = np.asarray(T, "f")
        if self.D.shape != (nd, nd) or T.shape != (nt, nt) or min(nd, nt) < 2:
            raise ValueError("Invalid training entity kernels")
        roles, confidence = _roles(self.y, d, t, np.asarray(dc), np.asarray(tc))
        self.role_names = list(roles)
        self.names = list(confidence)
        self.counters = np.column_stack(list(confidence.values())).astype("f")
        self.reference = np.asarray(roles["response"], "f")
        self.cluster_weights = -np.log(
            np.unique(dc, return_counts=True, return_inverse=True)[2][
                np.unique(dc, return_inverse=True)[1]
            ]
        ).astype("f")
        reliability = (self.y - self.y.mean()) / np.sqrt(np.bincount(t)[t])
        if correction:
            L = _factor(self.D, T, d, t, 0.65, batch)
            observed = np.column_stack((self.reference, reliability)).astype("f")
            self.strong, _ = _coefficients(L, observed)
            sd = (observed - 0.65 * self.strong).std(0, ddof=1)
            self.rel = float(sd[0] / max(0.02, sd[1]))
            del L
        self.factor = _factor(self.D, T, d, t, 0.002, batch)
        supplied = np.column_stack(
            [*roles.values(), cross_agreement(d, t, self.D)]
        ).astype("f")
        self.coeff, self.fixed = _coefficients(self.factor, supplied)
        sd = (supplied - 0.002 * self.coeff).std(0, ddof=1)
        self.geom = float(sd[0] / max(0.02, sd[-1]))

    def predict(self, X, P, fingerprint, *, batch=64):
        """Return role, observed-response and signed fields and correction terms.

        The correction terms are differences in raw units. Divide by the
        training standard deviation of the reference role score before adding.
        """
        X, P, F = [np.asarray(v, "f") for v in (X, P, fingerprint)]
        if (
            X.ndim != 2
            or F.shape != X.shape
            or X.shape[1] != len(self.D)
            or P.shape != (len(X), self.t.max() + 1)
        ):
            raise ValueError("Cross-kernels must match trained axes")
        if not len(X) or batch < 1:
            raise ValueError("Need a query and a positive batch size")
        d, t = self.d, self.t
        values = []
        for sl in _blocks(len(X), batch):
            side = X[sl]
            partner = P[sl]
            J = side[:, d] * partner[:, t]
            far = (softmax(-5.0 * side + self.cluster_weights, axis=1) @ self.D)[
                :, d
            ] * partner[:, t]
            near = J @ self.coeff
            back = far @ self.coeff
            projected = near + 0.7 * back
            q = {
                f"role.{name}": projected[:, j]
                for j, name in enumerate(self.role_names)
            }
            q["role.direct"] = near[:, 0]
            q["role.far"] = back[:, 0]
            w = _weight(self.factor, self.fixed, J)
            q["cred.norm"] = np.linalg.norm(w, axis=1)
            q["cred.coverage"] = (w * J).sum(1)
            q["cred.max"] = np.abs(w).max(1)
            q["cred.near"] = J.max(1)
            q["cred.d"] = side.max(1)
            q["cred.t"] = partner.max(1)
            q["cred.dsd"] = side.std(1, ddof=1)
            q["cred.tsd"] = partner.std(1, ddof=1)
            g = w * w
            g /= g.sum(1, keepdims=True).clip(1.0e-5)
            q["cred.concentrate"] = (g * g).sum(1)
            a = g @ self.counters
            for j, k in enumerate(self.names):
                q["cred." + k] = a[:, j]
            total = J + 0.70 * far
            w = _weight(self.factor, self.fixed, total)
            grad = signed_gradients(
                w,
                side[:, d],
                partner[:, t],
                F[sl][:, d],
                self.reference,
                self.counters[:, 2:],
            )
            for k, v in grad.items():
                q["gradient." + k] = v
            for name, z in [("d", side[:, d]), ("t", partner[:, t])]:
                q[f"resp.{name}_nearest"] = z[:, self.y == 1].max(1) - z[
                    :, self.y == 0
                ].max(1)
                z = (z - z.mean(1, keepdims=True)) / z.std(
                    1, ddof=1, keepdims=True
                ).clip(0.03)
                q[f"resp.{name}_mean"] = softmax(z, axis=1) @ (self.y - self.y.mean())
            if hasattr(self, "strong"):
                high = total @ self.strong
                q["extra.ridge"] = high[:, 0] - q["role.response"]
                q["extra.reliability"] = q["extra.ridge"] - 0.25 * self.rel * high[:, 1]
                q["extra.geometry"] = 0.25 * self.geom * projected[:, -1]
            values.append(q)
        return {k: np.concatenate([row[k] for row in values]) for k in values[0]}
