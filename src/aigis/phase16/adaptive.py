"""Choose a ranked profile for each molecule in an explicitly supplied unlabelled series."""

from dataclasses import dataclass

import numpy as np

from .centred import Background
from .diffusion import Transfer
from .evidence import corrections, series_design
from .heads import pool_output
from .historical import read_policy
from .predictor import HistorySeriesPredictor
from .selection import ROUTES, Selector
from .series import donor, neighbours, pair_table


@dataclass
class Proposal:
    # Indices and logits are kept aligned before the final dose-based permutation.
    targets: np.ndarray
    logits: np.ndarray
    count: np.ndarray
    beta: float

    @classmethod
    def build(cls, ids, values, beta):
        return cls(*pool_output(ids, values), np.sum(ids >= 0, 1), beta)


def alternatives(
    features, packed, graph, heads, protection, *, chunk=1024, centred=False
):
    """Construct each candidate pool once. Relay weights only see predicted profiles."""
    ids = features["history_ids"]
    base = features["history_logits"]
    size = len(ids)
    if base.shape != (size, 46, 2) or not np.array_equal(ids[:, :32], features["ids"]):
        raise ValueError("Expected an aligned historical candidate panel")
    table = pair_table(features, packed, graph)
    refs = donor(ids, base)
    operator, local, edges = heads._exchange(
        table, features, packed, graph, ids, base, chunk
    )
    coefficients, beta = protection
    control = Background(graph) if centred else None
    for lo in range(0, size, chunk):
        sl = slice(lo, min(size, lo + chunk))
        x = {k: v[sl] for k, v in features.items()}
        links = {k: v[sl] for k, v in edges.items()}
        nodes = {k: v[sl] for k, v in local.items()}
        view = tuple(p[sl] for p in graph)
        aug = heads.kernel.propose(ids[sl], refs, view)[0]
        design = series_design(
            x, aug, refs, view, links, corrections(x, nodes), heads.graphs, heads.kernel
        )
        raw = np.einsum("ijc,rc->ijr", design, heads.weights["series"])
        protected = np.einsum("ijc,rc->ijr", design, coefficients)
        target = raw + operator.update(sl, aug, confidence="target")
        safe = protected + operator.update(sl, aug, confidence="dense")
        plans = (
            Proposal.build(ids[sl], base[sl], heads.dose["single"]),
            Proposal.build(aug, raw, heads.dose["series"]),
            Proposal.build(aug, target, heads.dose["series"]),
            Proposal.build(aug, safe, beta),
        )
        if control is not None:
            contrast, guard = control.corrections(operator, sl, aug)
            plans += (
                Proposal.build(aug, target + contrast, heads.dose["series"]),
                Proposal.build(aug, safe + guard, beta),
            )
        yield sl, plans


def rank_all(
    root, features, packed, graph, heads, protection, *, chunk=1024, centred=False
):
    from ..phase15.molecular.dose import order

    n = len(packed)
    width = 6 if centred else 4
    orders = np.empty((n, width, 10), dtype="i2")
    before = np.empty_like(orders)
    scores = np.empty((*orders.shape, 2), dtype="f")
    counts = np.empty((n, width), dtype="i2")
    for sl, plans in alternatives(
        features, packed, graph, heads, protection, chunk=chunk, centred=centred
    ):
        for j, plan in enumerate(plans):
            before[sl, j] = plan.targets
            scores[sl, j] = plan.logits
            counts[sl, j] = plan.count
            orders[sl, j] = order(
                root,
                packed[sl],
                plan.targets,
                plan.logits[:, :, 1],
                cohort="new",
                beta=plan.beta,
            )
    return orders, before, scores, counts


class AdaptiveSeriesPredictor(HistorySeriesPredictor):
    """Learn when to rely on historical predictions, direct neighbours or indirect evidence.

    The single-structure and independent batch methods remain unchanged. The
    decision mechanism runs only for the explicitly requested series method.
    """

    def __init__(self, root, *, protection_policy, selector, centred=True, **options):
        if "transfer" in options:
            raise ValueError(
                "The adaptive actions already specify their transfer settings"
            )
        super().__init__(root, transfer=Transfer(), **options)
        self.centred = centred
        self.protection = read_policy(protection_policy)
        self.selector = Selector(selector, threads=self.heads.threads)

    def predict_series(self, smiles, *, batch_size=128):
        blocks = [self._encode(b) for b in self._blocks(smiles, batch_size)]
        if not blocks:
            return
        z = {k: np.concatenate([x[k] for x, _, _ in blocks]) for k in blocks[0][0]}
        fp = np.concatenate([p for _, p, _ in blocks])
        hidden = np.concatenate([h for _, _, h in blocks])
        del blocks
        graph = neighbours(fp, hidden, device=self.device)
        if not (graph[0] >= 0).any():
            # Use the exact single-list calculation including its dose step.
            from ..phase15.molecular.dose import order

            one = Proposal.build(
                z["history_ids"], z["history_logits"], self.heads.dose["single"]
            )
            pred = order(
                self.root,
                fp,
                one.targets,
                one.logits[:, :, 1],
                cohort="new",
                beta=one.beta,
            )
            decision = np.zeros(len(fp), dtype=int)
            selected = one.targets
            values = one.logits
            n = one.count
        else:
            orders, ids, scores, counts = rank_all(
                self.root,
                z,
                fp,
                graph,
                self.heads,
                self.protection,
                centred=self.centred,
            )
            # Decisions use the same four routes as during training.
            decision = self.selector(z, graph, orders[:, :4])
            use = np.where((decision >= 2) & self.centred, decision + 2, decision)
            i = np.arange(len(fp))
            pred, selected, values, n = tuple(
                x[i, use] for x in (orders, ids, scores, counts)
            )
        if not self.axis.both.values[pred].all():
            raise ValueError("Prediction outside the shared catalogue")
        for i, row in enumerate(pred):
            result = []
            for r, t in enumerate(row):
                j = int(np.flatnonzero(selected[i] == t)[0])
                item = self.axis.iloc[int(t)]
                result.append(
                    {
                        "rank": r + 1,
                        "protein_index": int(t),
                        "chembl_target": item.target,
                        "uniprot": item.accession,
                        "gene": item.symbol,
                        "admission": float(values[i, j, 0]),
                        "priority": float(values[i, j, 1]),
                        "rank_before_dose": j + 1,
                    }
                )
            yield {
                "mode": "series" if decision[i] else "single",
                "route": ROUTES[decision[i]],
                "centred": bool(self.centred and decision[i] >= 2),
                "candidates": int(n[i]),
                "targets": result,
            }
