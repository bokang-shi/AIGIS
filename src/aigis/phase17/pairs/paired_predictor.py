"""An inductive pair classifier for an unseen compound and protein.

Train with nested cross-fit donor features computed while omitting both
the compound cluster and the protein cluster. Predictions for a pair do
not require any other candidate or a laboratory measurement schedule.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.special import logit
from torch.nn import functional as F

from .cold_readout import design, train
from .interaction_field import InteractionField, interaction_features


def _contrast(index, y, rng):
    order = index.argsort(kind="stable")
    splits = np.split(order, 1 + np.flatnonzero(np.diff(index[order])))
    both = [
        (g[y[g] == 1], g[y[g] == 0])
        for g in splits
        if len(g) > 1 and y[g].min() != y[g].max()
    ]
    if not both:
        raise ValueError("No mixed activity groups to train on")
    group = rng.integers(0, len(both), (144, 48))
    result = []
    for side in zip(*both):
        counts = np.array([len(s) for s in side])
        ids = np.r_[0, counts.cumsum()][group] + rng.integers(0, counts[group])
        result.append(np.concatenate(side)[ids])
    return result


def _inputs(roles, x, keys):
    d, t, p = interaction_features(np.asarray(x, dtype="f"))
    # Receptor band 1 (and its steep counterpart 5) is intentionally blank.
    # All other fields are computed solely over the reference population.
    t[..., [1, 5]] = 0.0
    p[..., [1, 5]] = 0.0
    return [d, t, p, np.column_stack([roles[k] for k in keys]).astype("f")]


def _tensor(x):
    return torch.as_tensor(np.ascontiguousarray(x, dtype="f"))


def _standardise(x, stats):
    return [
        _tensor(((v - stats[f"m{j}"]) / stats[f"s{j}"]).clip(-4.0, 4.0))
        for j, v in enumerate(x)
    ]


def _network(mode, n):
    return InteractionField(
        n, width=18, drop=0.25, variant="both" if mode == "measured" else "field"
    )


def fit(
    roles,
    moments,
    activity,
    drug,
    target,
    chemical_cluster,
    receptor_cluster,
    episode,
    *,
    mode="measured",
    seeds=(1709, 4417),
):
    """Return a weight and normalisation archive of plain NumPy arrays.

    mode='measured' distinguishes active from measured weak. Use mode='catalogue'
    for recorded versus sampled unreported pairs. Inner episode IDs must be
    contiguous 0 to 8 from a crossed three-by-three source split. Each of
    the four identifier columns is aligned with the training observations.
    """
    if mode not in ("measured", "catalogue") or not seeds:
        raise ValueError("Invalid fit")
    y = np.asarray(activity, dtype=int)
    ep = np.asarray(episode, int)
    n = len(y)
    if set(y.tolist()) != {0, 1} or not np.array_equal(np.unique(ep), np.arange(9)):
        raise ValueError("Invalid training data")
    if not all(
        np.shape(a) == y.shape
        for a in [ep, drug, target, chemical_cluster, receptor_cluster]
    ):
        raise ValueError("Use observation-aligned integer IDs")
    measured = mode == "measured"
    penalty = 2.4 if measured else 0.15
    state = {"mode": np.array(mode), "seeds": np.array(seeds)}
    for key, gate in [("control", False), ("main", measured)]:
        a, b, w, metadata = design(roles, n, gate)
        state[key] = train(a, b, y, drug, target, ep, penalty * w)
        state[key + "_names"] = metadata["names"]
    state.update({k: metadata[k] for k in ("mu", "sd", "keys")})
    state["role_scale"] = np.array(
        max(0.01, np.asarray(roles["role.response"], "f").std())
    )
    inputs = _inputs(roles, moments, metadata["keys"])
    for j, v in enumerate(inputs):
        state[f"m{j}"] = v.mean(0)
        state[f"s{j}"] = v.std(0).clip(1.0e-5)
    x = _standardise(inputs, state)
    weights = np.ones(n)
    if measured:
        for h in [chemical_cluster, receptor_cluster]:
            ind = np.unique(h, return_inverse=True)[1].reshape(-1)
            weights *= np.bincount(ind)[ind] ** (-0.1)
    weights *= np.bincount(ep)[ep] ** (-0.5)
    weights /= weights.sum()
    rng = np.random.default_rng(seeds[0])
    ids = [rng.choice(n, (144, 160), p=weights)]
    for axis in [drug, target]:
        group = np.unique(axis, return_inverse=True)[1].reshape(-1)
        ids.extend(_contrast(group * 10 + ep, y, rng))
    batch = np.concatenate(ids, axis=1)[:6]
    data = [v[batch] for v in x]
    labels = _tensor(y)[batch[:, :160]]
    bias = float(logit(np.average(y, weights=weights)))
    v = np.asarray(roles["role.response"], dtype="f")
    offset = _tensor(((v - v.mean()) / v.std().clip(0.00001)).clip(-5.0, 5.0))[batch]
    for seed in seeds:
        torch.manual_seed(int(seed))
        net = _network(mode, len(metadata["keys"]))
        opt = torch.optim.AdamW(net.parameters(), lr=0.005, weight_decay=0.08)
        for j in range(6):
            opt.zero_grad(set_to_none=True)
            delta = net(*[z[j] for z in data])
            score = offset[j] + delta + bias
            point = F.binary_cross_entropy_with_logits(score[:160], labels[j])
            p, q, u, w = score[160:].reshape(4, -1)
            loss = (
                0.65 * point
                + 0.20 * F.softplus(q - p).mean()
                + 0.15 * F.softplus(w - u).mean()
                + 0.022 * delta.square().mean()
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5)
            opt.step()
        state.update(
            {
                f"{seed}.{k}": v.detach().numpy().copy()
                for k, v in net.state_dict().items()
            }
        )
    return state


def predict(state, roles, moments, *, components=False):
    """Predict scores for queries, preserving the training scale and feature order."""
    mode = str(state["mode"])
    measured = mode == "measured"
    out = {}
    for key, gate in [("control", False), ("main", measured)]:
        a, b, _, meta = design(roles, None, gate, frozen=state)
        if not np.array_equal(meta["names"], state[key + "_names"]):
            raise ValueError("Role order changed")
        out[key] = b + a @ state[key]
    inputs = _standardise(_inputs(roles, moments, state["keys"]), state)
    results = []
    net = _network(mode, len(state["keys"]))
    for seed in state["seeds"]:
        net.load_state_dict(
            {k: torch.as_tensor(state[f"{seed}.{k}"]) for k in net.state_dict()}
        )
        net.eval()
        with torch.inference_mode():
            results.append(net(*inputs).numpy().astype(float))
    out["field"] = np.mean(results, 0)
    delta = (
        roles["extra.reliability"] + roles["extra.geometry"]
        if measured
        else roles["extra.ridge"]
    )
    out["shift"] = 0.5 * delta / float(state["role_scale"])
    out["primary"] = (
        out["main"] + out["shift"] + (0.5 if measured else 1.0) * out["field"]
    )
    return out if components else out["primary"]
