"""Return the supported part of the fitted local pharmacology correction.

The base decisions belong to the historical witness on 46 candidates. The
seven local trees were fitted on just the original 32. Their output must
not be broadcast onto molecular additions. No query-query graph is needed.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from aigis.phase16.evidence import LOCAL, corrections, predict_locals

TERMS = (
    "sparseness",
    "purity",
    "risk",
    "switch",
    "active",
    "observed",
    "conditional",
    "other",
    "guard",
    "xe",
    "response",
    "leader shift",
    "leader rerank",
    "pharmacology",
)


def inputs(batch, source):
    """Recover the 32 before any new history or molecular targets are appended."""
    src = np.asarray(source, "f")
    if (
        src.shape != (len(batch.core), 3)
        or not np.isfinite(src).all()
        or np.any((src < 0) | (src > 1))
        or not np.allclose(src.sum(1), 1, atol=1.0e-5)
        or not np.allclose(src[:, 1], batch.article, atol=1.0e-5)
    ):
        raise ValueError("Three aligned source probabilities required")
    z = {key: values[batch.chosen].astype("f") for key, values in batch.raw.items()}
    z.update(
        ids=batch.core,
        src=src,
        broad=batch.broad,
        general=batch.general,
        dist=np.column_stack(
            [batch.distance["dist" + k] for k in ("B", "C", "P23", "W")]
        ).astype("f"),
    )
    return z


def design(z, ids, witness, margin, support, delta):
    """Rebuild 14 specified candidate terms from the original solo design."""
    n = len(ids)
    if ids.shape != (n, 46) or witness.shape != (n, 46, 2) or margin.shape != ids.shape:
        raise ValueError("Expected 46 historical witness candidates per query")
    if not np.array_equal(z["ids"], ids[:, :32]) or np.any(ids[:, :32] < 0):
        raise ValueError("Historical candidates do not match the core")
    support = np.asarray(support)
    if (
        ids.min() < -1
        or support.ndim != 1
        or len(support) <= ids.max()
        or np.any(support < 0)
        or not np.isfinite(support).all()
    ):
        raise ValueError("Supply counts on the same protein axis")
    x = np.zeros((n, 46, len(TERMS)), "f")
    x[:, :, 0] = np.log1p(support[np.maximum(ids, 0)]).clip(0.0, 24.0)
    for j, name in enumerate(TERMS[1:10], 1):
        x[:, :32, j] = np.clip(delta[name], -5, 5)
    x[:, :, 10] = margin.clip(-4, 4)
    x[:, :32, 11] = (z["leader"] - witness[:, :32, 0]).clip(-4, 4)
    x[:, :32, 12] = (z["front"] - witness[:, :32, 1]).clip(-4, 4)
    x[:, :32, 13] = np.maximum(0, -delta["risk"]) * z["src"][:, 1:2]
    x[ids < 0] = 0.0
    if not np.isfinite(x).all():
        raise ValueError("Non-finite evidence")
    return x


@dataclass
class Local:
    models: dict
    weights: np.ndarray
    threads: int
    policy: str = "supported"

    @classmethod
    def load(cls, directory, coefficients, *, fold=-1, threads=2, policy="supported"):
        """Use -1 only for fresh molecules. Supply an explicit outer fold for replay."""
        import lightgbm as lgb

        if policy not in ("both", "order", "supported"):
            raise ValueError("Unknown local scoring rule")
        if fold not in (-1, 0, 1, 2, 3) or threads < 1:
            raise ValueError("Invalid fold or thread count")
        with np.load(coefficients, allow_pickle=False) as d:
            if tuple(d["names"][12:26].tolist()) != TERMS:
                raise ValueError("Expected the fitted solo policy column order")
            w = d["chosen"][0, :, 12:26].astype("f")
            if w.shape != (2, len(TERMS)) or not np.isfinite(w).all():
                raise ValueError("Invalid solo coefficients")
        models = {
            k: lgb.Booster(model_file=str(Path(directory) / f"{k}{fold}.lgb"))
            for k in LOCAL
        }
        return cls(models, w, threads, policy)

    def proposal(self, z, ids, witness, margin, support):
        scores = predict_locals(z, support, self.models, self.threads)
        x = design(z, ids, witness, margin, support, corrections(z, scores))
        return np.einsum("ijk,rk->ijr", x, self.weights)

    def apply(self, batch, slate, history, source):
        from aigis.phase16.historical import witness_block

        if np.any(batch.fold >= 0):
            raise ValueError("Use the cross-fitted scores for grouped evaluation")
        ids, scores, margin = witness_block(
            batch, history, forced_ids=slate.ids[:, :46]
        )
        if not np.array_equal(ids, slate.ids[:, :46]):
            raise ValueError("Historical candidate order mismatch")
        delta = self.proposal(
            inputs(batch, source), ids, scores, margin, history.history.support
        )
        return scores, delta

    def anchor(self, slate, article, heads, ligands, study, scores, delta):
        from scipy.special import expit, log_expit

        from .anchored import anchor_votes

        def policy(s):
            return anchor_votes(slate, article, heads, ligands, study, s)

        if self.policy == "both":
            return policy(scores + delta)
        a0, b0 = policy(scores)
        if self.policy == "order":
            return a0, policy(scores + delta * np.array([0.0, 1.0], "f"))[1]
        a1, b1 = policy(scores + delta)
        # Give the correction less control over membership for poorly supported targets.
        trust = expit(1.4 * (slate.field("support") - 3.5))
        conditional = log_expit(heads["conditional"].clip(-6.0, 6.0))
        idx = np.argsort(-np.where(slate.valid, a0, -1.0e6), axis=1)[:, :12]
        deficit = (
            conditional - np.take_along_axis(conditional, idx, 1).mean(1, keepdims=True)
        ).clip(-3.0, 0.0)

        def change(x, y):
            def centered(a):
                return (a - np.take_along_axis(a, idx, 1).mean(1, keepdims=True)).clip(
                    -3.0, 3.0
                )

            return centered(y) - centered(x)

        return a0 + trust * (
            (a1 - a0).clip(-3.0, 3.0) + 0.34 * deficit
        ), b1 + 0.4 * change(b0, b1)
