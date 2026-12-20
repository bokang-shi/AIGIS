"""Joint-cold interpolation, signed donor sensitivities and supervised calibration.

Use one row per measured training pair. The scored candidates need only
kernel cross-similarities and optional external scores. All kernels and
external scores must be fit without the held chemical and protein groups.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import expit, softmax

from .adaptive_bridge import _pairs

AUXILIARY = (
    "both",
    "adaptive_8",
    "shared_8",
    "gate",
    "measured",
    "visibility",
    "residual",
    "prefer_8",
)


def _index(source):
    return np.unique(source, return_inverse=True)[1]


def _roles(labels, ligand, protein, ligand_series, family):
    """Shrink the positive rate at each level. The reference may be sparse."""
    y = np.asarray(labels, dtype=float)
    y = y - y.mean()

    def estimates(axis, regularizer=4.0):
        n = np.bincount(axis)[axis]
        total = np.bincount(axis, weights=y)[axis]
        return (
            total / (n + regularizer),
            (total - y) / (n - 1 + regularizer),
            np.log1p(n),
        )

    u, lu, du = estimates(ligand)
    v, lv, dt = estimates(protein)
    roles = {
        "response": y - 0.6 * u - 0.4 * v,
        "molecule": u,
        "receptor": v,
        "series": estimates(_index(ligand_series)[ligand])[0],
        "family": estimates(_index(family)[protein])[0],
        "same_drug": y - estimates(ligand, 0.33)[0],
        "same_protein": y - estimates(protein, 0.33)[0],
        "conflict": y * (np.abs(y - lu) + np.abs(y - lv)),
    }
    confidence = {
        "d_error": np.abs(y - lu),
        "t_error": np.abs(y - lv),
        "d_count": du,
        "t_count": dt,
    }
    return roles, confidence


def signed_gradients(
    weights, chemical, protein, fingerprint, response, log_counts, k=32
):
    """Derivative of a fixed-mass, positive/negative donor reallocation.

    The four leading inputs are candidate by reference pair matrices.
    Response has one value per donor pair. log_counts has columns for
    log(1+ligand count) and log(1+protein count) on the same donor axis.
    """
    w = np.asarray(weights, dtype=np.float64)
    q = np.asarray(response, dtype=np.float64)
    counts = np.asarray(log_counts, dtype=np.float64)
    if w.ndim != 2 or w.shape[1:] != q.shape or counts.shape != (w.shape[1], 2):
        raise ValueError("Reference weights, responses and counts must agree.")
    if (
        k <= 0
        or not w.size
        or any(np.shape(x) != w.shape for x in (chemical, protein, fingerprint))
    ):
        raise ValueError("Expected a positive donor budget and matching matrices.")

    def top(x):
        return np.argsort(-x, axis=1, kind="stable")[:, :k]

    rows = np.arange(len(w))[:, None, None]
    idx = np.stack((top(w), top(-w)), axis=1)
    sign = np.array([1.0, -1.0])[None, :, None]
    mass = (w[rows, idx] * sign).clip(min=0.0)
    density = mass / mass.sum(2, keepdims=True).clip(min=1.0e-6)
    delta = q[idx] - (density * q[idx]).sum(2, keepdims=True)
    signed = mass * sign * delta
    a, b, c = (np.asarray(f)[rows, idx] for f in (chemical, protein, fingerprint))
    d = counts[idx, 0]
    t = counts[idx, 1]
    features = {
        "d": a,
        "t": b,
        "low": c,
        "k": a * b,
        "inverse": np.abs(a - b),
        "shape": np.log1p(50.0 * mass),
        "activity": d,
        "repeat": t,
        "d_pair": d * a,
        "t_pair": t * b,
        "hinge": sign * a * b,
        "squared": (a * b) ** 2,
    }
    return {key: (signed * x).sum((1, 2)) for key, x in features.items()}


def _arrays(*xs):
    out = [np.asarray(x, dtype=np.float64) for x in xs]
    if not all(np.isfinite(x).all() for x in out):
        raise ValueError("Inputs must be finite.")
    return out


def features(
    ligand_id,
    protein_id,
    active,
    ligand_cluster,
    protein_cluster,
    ligand_kernel,
    protein_kernel,
    ligand_cross,
    protein_cross,
    fingerprint_cross,
    *,
    reference_aux=None,
    query_aux=None,
    batch=128,
):
    """Generate candidate features in the exact source-kernel basis.

    Cluster vectors and training kernel axes follow the sorted unique
    reference IDs of their type. The three cross matrices have one row
    per candidate pair. Their widths are ligand, protein and ligand
    counts respectively. Fingerprint-only covariances use the same
    pre-multiplied weights as the full ligand kernel. Pass optional
    auxiliary scores in ordered dictionaries with matching names.
    """
    d, t = _index(ligand_id), _index(protein_id)
    y, D, T, X, P, F = _arrays(
        active,
        ligand_kernel,
        protein_kernel,
        ligand_cross,
        protein_cross,
        fingerprint_cross,
    )
    if set(y.tolist()) != {0.0, 1.0} or d.shape != t.shape or y.shape != d.shape:
        raise ValueError("Use aligned, binary reference rows containing both classes.")
    nd, nt = int(d.max() + 1), int(t.max() + 1)
    if (
        min(nd, nt) < 2
        or np.shape(ligand_cluster) != (nd,)
        or np.shape(protein_cluster) != (nt,)
    ):
        raise ValueError(
            "Require at least two unique reference molecules and proteins."
        )
    if D.shape != (nd, nd) or T.shape != (nt, nt) or not len(X) or batch < 1:
        raise ValueError("Invalid reference dimensions or empty candidate set.")
    if X.shape != (len(X), nd) or P.shape != (len(X), nt) or F.shape != X.shape:
        raise ValueError("Candidate cross-kernel axes do not match the reference.")

    roles, confidence = _roles(y, d, t, ligand_cluster, protein_cluster)
    counts = np.column_stack(list(confidence.values()))
    ref = {} if reference_aux is None else reference_aux
    qry = {} if query_aux is None else query_aux
    if ref.keys() != qry.keys():
        raise ValueError("Match external scores between reference and query.")
    aux, test = {}, {}
    for key in ref:
        train, novel = _arrays(ref[key], qry[key])
        if train.shape != y.shape or novel.shape != (len(X),):
            raise ValueError("One auxiliary value is required per row.")
        mu, sd = train.mean(), max(0.05, train.std())
        aux[key], test[key] = (train - mu) / sd, (novel - mu) / sd
    signals = np.column_stack([*roles.values(), *aux.values()])

    # A free intercept removes the common shift of the training programme.
    K = np.empty((len(y), len(y)))
    repeated = 0.7 / np.bincount(d)[d]
    for j in range(0, len(y), batch):
        sl = slice(j, j + batch)
        K[sl] = D[d[sl, None], d] * T[t[sl, None], t] + (d[sl, None] == d) * repeated
    K.flat[:: len(K) + 1] += 0.002
    factor = cho_factor(K, lower=True, overwrite_a=True, check_finite=False)
    one = cho_solve(factor, np.ones(len(y)))

    def solve(base):
        r = cho_solve(factor, base, check_finite=False)
        return r - np.outer(one, r.sum(0) / one.sum())

    beta = solve(signals)
    cluster = _index(ligand_cluster)
    log_weight = -np.log(np.bincount(cluster)[cluster])
    blocks = []
    for j in range(0, len(X), batch):
        sl = slice(j, j + batch)
        chem, target = X[sl], P[sl]
        base = chem[:, d] * target[:, t]
        remote = softmax(-5 * chem + log_weight, axis=1) @ D
        far = remote[:, d] * target[:, t]
        close_score, far_score = base @ beta, far @ beta
        prediction = close_score + 0.7 * far_score
        v = {"role." + k: prediction[:, c] for c, k in enumerate(roles)}
        v["role.direct"] = close_score[:, 0]
        v["role.far"] = far_score[:, 0]
        for c, key in enumerate(ref):
            v["prior." + key] = test[key][sl]
            v["estim." + key] = prediction[:, len(roles) + c]

        w = solve(base.T).T
        v["cred.norm"] = np.linalg.norm(w, axis=1)
        v["cred.coverage"] = (w * base).sum(1)
        v["cred.max"] = np.abs(w).max(1)
        v["cred.near"] = base.max(1)
        v["cred.d"], v["cred.t"] = chem.max(1), target.max(1)
        v["cred.dsd"] = chem.std(1, ddof=1)
        v["cred.tsd"] = target.std(1, ddof=1)
        mass = w * w / (w * w).sum(1, keepdims=True).clip(min=1.0e-5)
        v["cred.concentrate"] = (mass * mass).sum(1)
        support = mass @ counts
        for c, key in enumerate(confidence):
            v["cred." + key] = support[:, c]
        slope = signed_gradients(
            solve((base + 0.70 * far).T).T,
            chem[:, d],
            target[:, t],
            F[sl][:, d],
            signals[:, 0],
            counts[:, 2:],
        )
        for key, value in slope.items():
            v["gradient." + key] = value
        for key, axis in [("d", chem[:, d]), ("t", target[:, t])]:
            v[f"resp.{key}_nearest"] = axis[:, y == 1].max(1) - axis[:, y == 0].max(1)
            z = (axis - axis.mean(1, keepdims=True)) / axis.std(
                1, ddof=1, keepdims=True
            ).clip(0.03)
            v[f"resp.{key}_mean"] = softmax(z, axis=1) @ (y - y.mean())
        blocks.append(v)
    return {key: np.concatenate([h[key] for h in blocks]) for key in blocks[0]}


def _design(data, adaptive, gradients, external):
    """Assemble main effects and the preselected candidate-dependent products."""
    context = {
        "ligand": data["cred.d"],
        "protein": data["cred.t"],
        "uncertainty": 0.5 * (data["cred.norm"] - data["cred.coverage"]),
        "strength": 0.5 * (data["cred.max"] + data["cred.concentrate"]),
        "noise": 0.5 * (data["cred.d_error"] + data["cred.t_error"]),
        "repeat": 0.5 * (data["cred.d_count"] - data["cred.t_count"]),
    }
    fields = {}
    penalties = {}
    center = {}
    modulated = {}

    def add(key, x, penalty, adjustable, mean=0.0):
        fields[key] = x
        penalties[key] = penalty
        center[key] = mean
        if adjustable:
            modulated[key] = x

    for k, x in data.items():
        if not k.startswith(("role.", "resp.")) or k == "role.response":
            continue
        adjust = k in (
            "role.far",
            "role.receptor",
            "role.molecule",
            "role.same_drug",
            "role.family",
        )
        add(k, x, 2.6 if k.startswith("resp.") else 1.8, adjust)
    if gradients:
        for k, x in data.items():
            if k.startswith("gradient."):
                add(k, x, 1.45, k in ("gradient.d", "gradient.t", "gradient.shape"))
    if external:
        for k, x in data.items():
            if not k.startswith("prior.") or k in (
                "prior.adaptive_8",
                "prior.prefer_8",
            ):
                continue
            key = k[6:]
            add(k, x, 1.0, True, 0.15 if key == "both" else 0.0)
            add("estimated." + key, data["estim." + key], 2.5, True)
    if adaptive:
        for name, v in modulated.items():
            for key, q in context.items():
                add(name + "@" + key, v * q, 5.0, False)
    return (
        np.column_stack(list(fields.values())),
        tuple(fields),
        np.array(list(penalties.values())),
        np.array(list(center.values())),
    )


@dataclass(frozen=True)
class Calibration:
    """The fitted per-record score, with a baseline-removing update for a larger model."""

    input_names: tuple
    feature_names: tuple
    mean: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray
    adaptive: bool
    gradients: bool
    external: bool

    def predict(self, candidate_features, baseline=None):
        """With no baseline, return the entire score. Otherwise add its fitted residual."""
        x = np.column_stack([candidate_features[k] for k in self.input_names])
        if not np.isfinite(x).all():
            raise ValueError("All candidate features must be finite.")
        normalized = ((x - self.mean) / self.scale).clip(-4.0, 4.0)
        data = dict(zip(self.input_names, normalized.T))
        mat, names, _, initial = _design(
            data, self.adaptive, self.gradients, self.external
        )
        if names != self.feature_names:
            raise ValueError("Training and inference features differ.")
        if baseline is None:
            return data["role.response"] + mat @ self.coefficients
        baseline = np.asarray(baseline, float)
        if baseline.shape != (len(x),) or not np.isfinite(baseline).all():
            raise ValueError("Provide one finite baseline score per candidate.")
        return baseline + mat @ (self.coefficients - initial)


def fit(
    training_features,
    labels,
    ligand_id,
    protein_id,
    episode_id,
    *,
    penalty=0.15,
    adaptive=True,
    gradients=True,
    external=True,
    weights=(0.65, 0.2, 0.15),
):
    """Fit on cross-fitted training features only.

    One episode is an inner held chemical cluster by held protein cluster cell.
    Build each row's features from the complement of both held axes. Train on
    reference rows only. Evaluate with a fresh feature matrix for new pairs.
    """
    names = tuple(training_features)
    x = np.column_stack([training_features[k] for k in names]).astype(float)
    y = np.asarray(labels, float)
    if (
        x.shape[0] != len(y)
        or not np.isfinite(x).all()
        or set(y.tolist()) != {0.0, 1.0}
    ):
        raise ValueError(
            "Use finite, aligned training examples containing both classes."
        )
    if any(np.shape(v) != y.shape for v in (ligand_id, protein_id, episode_id)):
        raise ValueError("Row identifiers must align with training labels.")
    if not np.isfinite(penalty) or penalty <= 0.0:
        raise ValueError("A positive finite penalty is required.")
    if (
        np.shape(weights) != (3,)
        or np.min(weights) < 0
        or not np.isclose(sum(weights), 1.0)
    ):
        raise ValueError("Provide three nonnegative objective weights summing to one.")
    mean = x.mean(0)
    sd = x.std(0).clip(min=0.0001)
    data = dict(zip(names, ((x - mean) / sd).clip(-4.0, 4.0).T))
    mat, terms, regularization, start = _design(data, adaptive, gradients, external)
    mat = np.ascontiguousarray(mat)
    anchor = data["role.response"]
    episode = _index(episode_id)
    n = len(y)
    intercept = np.log((y.sum() + 0.5) / (n - y.sum() + 0.5))
    mass = np.bincount(episode)[episode] ** -0.55
    mass *= weights[0] / mass.sum()
    pairs = []
    for axis, w in zip((ligand_id, protein_id), weights[1:]):
        groups = _index(axis) * (episode.max() + 1) + episode
        result = _pairs(groups, y, 96)
        if result is not None:
            pos, neg, value = result
            pairs.append((pos, neg, w * value))

    def objective(beta):
        score = anchor + mat @ beta
        u = score + intercept
        loss = mass @ (np.logaddexp(0.0, u) - y * u)
        derivative = mass * (expit(u) - y)
        for positive, negative, w in pairs:
            margin = score[positive] - score[negative]
            loss += w @ np.logaddexp(0.0, -margin)
            shift = w * expit(-margin)
            derivative += np.bincount(
                negative, weights=shift, minlength=n
            ) - np.bincount(positive, weights=shift, minlength=n)
        reg = penalty * regularization * (beta - start)
        return loss + 0.5 * reg @ (beta - start), mat.T @ derivative + reg

    result = minimize(
        objective,
        start,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 45, "ftol": 2.0e-9, "gtol": 2.0e-6},
    )
    if not np.isfinite(result.x).all() or (
        not result.success and np.max(np.abs(result.jac)) > 0.001
    ):
        raise RuntimeError(result.message)
    return Calibration(names, terms, mean, sd, result.x, adaptive, gradients, external)
