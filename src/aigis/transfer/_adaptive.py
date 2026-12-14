"""Molecular predictions with a separate route for underrepresented proteins."""

from __future__ import annotations

import numpy as np
from scipy.special import expit, log_expit, log_softmax, softmax

from ._precision import _bf16, _silu


def encode(fps):
    """Only active bits contribute to the first linear layer."""
    indices = [np.asarray(f.GetOnBits(), dtype=int) for f in fps]
    used = sum(bool(len(x)) for x in indices)
    if not used:
        raise ValueError("The molecule has no fingerprint features.")
    scale = np.float32(32) / np.sqrt(np.float32(used))
    rows, values = [], []
    for j, active in enumerate(indices):
        if len(active):
            base = np.float16(1 / np.sqrt(np.float32(len(active))))
            v = np.float16(np.float32(base) * scale)
            rows.append(active + 2048 * j)
            values.append(np.full(len(active), v, np.float32))
    return np.concatenate(rows), _bf16(np.concatenate(values))


def _unpack(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


class Classifier:
    """Read numerical weights only. Keep the sparse first layer packed."""

    def __init__(self, path, members, counts):
        self.counts = np.asarray(counts, np.float32)
        self.members = []
        with np.load(path, allow_pickle=False) as f:
            for prefix in members:
                w = {}
                for key in f.files:
                    tag, name = key.split("__")
                    if tag == prefix:
                        v = f[key]
                        if v.dtype == np.uint16 and name != "0.weight":
                            v = _unpack(v)
                        w[name] = v
                self.members.append(w)

    def __call__(self, fps):
        rows, v = encode(fps)
        logits = np.mean([_network(rows, v, w) for w in self.members], axis=0)
        logits[self.counts[0] == 0, 0] = -100.0
        logits[self.counts.sum(0) == 0, 1] = -100.0
        if not np.isfinite(logits).all():
            raise ValueError("Nonfinite molecular scores.")
        return logits


def _network(rows, values, w):
    def norm(x, layer):
        scale = w[layer + ".weight"] / np.sqrt(w[layer + ".running_var"] + 1e-5)
        z = (x - w[layer + ".running_mean"]) * scale + w[layer + ".bias"]
        return _silu(_bf16(z))

    first = values @ _unpack(w["0.weight"][rows]) + w["0.bias"]
    h = norm(_bf16(first), "1")
    h = norm(_bf16(w["4.weight"] @ h + w["4.bias"]), "5")
    return _bf16(w["8.weight"] @ h + w["8.bias"]).reshape(-1, 3)


def _keep_mass(base, joint, support):
    """Reassign only the supported fraction of a distribution."""
    e = softmax(base)
    usable = support > 0
    if not usable.any():
        return e
    mixed = softmax(joint[usable] + np.log(support[usable]))
    result = e * (1.0 - support)
    result[usable] += (e @ support) * mixed
    return result


def distributions(raw):
    active, observed, response = raw.T
    reported = 0.6 * active + 0.4 * (observed + log_expit(response))
    return np.column_stack((log_softmax(reported), log_softmax(observed), response))


def adapt(raw, molecular, counts, *, threshold, cost, coefficients):
    """Combine both models where the molecular classifier has training support.

    The two logits for reported activity and observation are normalised over
    targets. The conditional response logit is specific to each protein. The
    same seven parameters are used for the two endpoint tasks.
    """
    evidence = distributions(raw)
    direct = distributions(molecular)
    weight = expit(np.asarray(coefficients["intercept"], dtype="f"))
    scale = np.exp(np.clip(np.asarray(coefficients["scale"], dtype="f"), -1, 1))
    lo = np.array([-13, -13, -7], dtype="f")
    hi = np.array([0, 0, 7], dtype="f")
    d = np.clip(direct, lo, hi)
    e = np.clip(evidence, lo, hi)
    mixed = (d + weight * (e - d)) * scale
    mixed[:, 2] += coefficients["offset"][0]

    positive, weak = counts
    s = np.minimum(positive / threshold, 1.0)
    t = np.minimum((positive + weak) / threshold, 1.0)
    u = np.minimum(np.minimum(positive, weak) / threshold, 1.0)
    activity = _keep_mass(evidence[:, 0] * scale[0], mixed[:, 0], s)
    measured = _keep_mass(evidence[:, 1] * scale[1], mixed[:, 1], t)
    conditional = evidence[:, 2] + u * (mixed[:, 2] - evidence[:, 2])
    risk = measured * expit(-conditional)
    return activity, activity - cost * risk, float(cost)
