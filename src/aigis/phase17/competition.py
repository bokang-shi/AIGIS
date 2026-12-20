"""Learned competition for the lower positions of the standalone top ten.

Only training ligands contribute active and weak votes. During calibration use
reference lists computed without either the held fold or the case itself.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import log_expit

from .ligands.exchange_fit import predict
from .memory import prior


def nominate(slate, article):
    """Use 22 prior contenders and all 26 additional molecular nominees."""
    if (
        slate.ids.shape[1] != 72
        or (slate.valid[:, :46].sum(1) < 22).any()
        or not slate.valid[:, 46:].all()
    ):
        raise ValueError("Expected the 46 plus 26 molecular candidate architecture")
    entry, display, odds = prior(slate, article)
    score = np.where(slate.valid[:, :46], entry[:, :46], -np.inf)
    top = np.argsort(-score, axis=1, kind="stable")[:, :22]
    return np.column_stack((top, np.broadcast_to(np.arange(46, 72), (len(top), 26)))), {
        "incumbent": entry,
        "display": display,
        "acceptance": odds,
        "propensity": np.broadcast_to(article[:, None], entry.shape),
    }


def columns(slate, article, votes, study, names):
    """Build the training columns for a fixed, response-independent nominee set."""
    positions, raw = nominate(slate, article)
    rows = np.arange(len(positions))[:, None]
    for side, pair in votes.items():
        yes, no = pair
        raw["m_" + side + "_active"] = yes
        raw["m_" + side + "_weak"] = no
        raw["m_" + side + "_contrast"] = yes - 0.5 * no
    for side, v in zip(("same", "potency"), study, strict=True):
        raw["m_" + side] = np.arcsinh(28.0 * v)
    out = {}
    for field in names:
        a = raw[field] if field in raw else slate.field(field)
        if a.shape != slate.ids.shape:
            raise ValueError("Inconsistent candidate coordinates")
        out[field] = np.ascontiguousarray(a[rows, positions], dtype="f")
    return positions, out


def project(slate, predictions, positions, estimates):
    """Restore the row location using the nine original nominees around the cutoff."""
    mask = slate.valid

    def centre(values):
        off = np.sort(-np.where(mask, values, -1.0e6), axis=1)[:, 9:10]
        return (values + off).clip(-9.0, 12.0)

    p = predictions
    base = (
        0.31 * centre(p["active"])
        + 0.25 * centre(p["observed"] + log_expit(p["conditional"]))
        + 0.22 * centre(p["residual"])
        + 0.22 * centre(p["rank"])
    )
    rows = np.arange(len(positions))[:, None]
    conditional, reported, observed, active = estimates
    values = (
        0.36 * conditional + 0.35 * reported + 0.29 * (observed + log_expit(active))
    )
    offset = np.median(base[rows, positions[:, 5:14]], 1, keepdims=True)
    base[rows, positions] = (
        values - np.median(values[:, 5:14], 1, keepdims=True) + offset
    )
    return np.where(mask, base, -1.0e6)


def exchange(slots, scores, *, protect=4, cost=0.46, limit=3):
    """Keep the strongest positions and replace up to three later targets in place."""
    if (
        scores.ndim != 2
        or not len(scores)
        or slots.shape != (len(scores), 10)
        or not 1 <= limit <= min(10 - protect, scores.shape[1] - 10)
        or not 0 <= protect < 10
        or not np.isfinite(cost)
        or cost < 0
        or slots.dtype.kind not in "iu"
        or slots.min() < 0
        or slots.max() >= scores.shape[1]
        or np.any(np.diff(np.sort(slots.astype("i8"), 1), axis=1) == 0)
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Invalid challenge scores or selected targets")
    i = np.arange(len(scores))[:, None]
    used = np.zeros_like(scores, dtype=bool)
    used[i, slots] = True
    selected = scores[i, slots]
    losers = (
        protect + np.argsort(selected[:, protect:], axis=1, kind="stable")[:, :limit]
    )
    winners = np.argsort(-np.where(used, -np.inf, scores), axis=1, kind="stable")[
        :, :limit
    ]
    accept = scores[i, winners] - selected[i, losers] > cost
    # Best challenger receives the earliest newly available position.
    released = np.sort(np.where(accept, losers, 10), axis=1)
    z = slots.copy()
    q, j = np.where(released < 10)
    z[q, released[q, j]] = winners[q, j]
    return z


@dataclass
class Challenge:
    estimators: tuple
    mode: str

    @classmethod
    def load(cls, folder, mode="balanced"):
        import lightgbm as lgb

        if mode not in ("balanced", "conditioned"):
            raise ValueError("Expected a conditional model")
        names = (
            mode + "_reported",
            "binary_reported",
            "binary_probed",
            "binary_confirmed",
        )
        models = tuple(
            lgb.Booster(model_file=str(Path(folder) / (k + ".lgb"))) for k in names
        )
        if any(m.feature_name() != models[0].feature_name() for m in models):
            raise ValueError("Incompatible competition models")
        return cls(models, mode)

    def utility(self, slate, article, heads, votes, study):
        pos, x = columns(
            slate, article, votes, study, self.estimators[0].feature_name()
        )
        rows = np.arange(len(pos))
        values = [
            predict(m, x, rows, self.mode if not k else "binary")
            for k, m in enumerate(self.estimators)
        ]
        return project(slate, heads, pos, values)


def other_votes(encoded, reference, history, ids):
    """Chemical and conditional-response neighbourhoods on the training library."""
    import torch

    from .memory import support

    if len(reference) != 7 or len(encoded) != 7:
        raise ValueError("Missing auxiliary molecular views")
    with torch.inference_mode():
        s = {k: encoded[k] @ reference[k].T for k in (1, 2, 4, 5, 6)}
        selection = 0.31 * s[1] + 0.28 * s[4] + 0.16 * s[5] + 0.12 * s[2] + 0.13 * s[6]
        result = {}
        for key, v in (("chem", s[1]), ("select", selection)):
            score, ix = v.topk(32, dim=1)
            result[key] = support(
                ix.cpu().numpy(), score.cpu().numpy(), history.pos, history.neg, ids
            )
        return result
