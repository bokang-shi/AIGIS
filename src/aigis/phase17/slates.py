"""Single-molecule proposal revision after molecular refitting.

This module accepts the Broad and General pre-pair candidates and a pool of
labelled historical ligands. No receptor labels are taken from input queries.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, softmax

from aigis.phase15.witness import features as prior
from aigis.phase15.witness.history import TARGETS
from aigis.phase15.witness.retrieval import search


def nominate(core, eligible, priority, width=26):
    """Round-robin additions from independent molecular distributions."""
    if width < 1 or not priority:
        raise ValueError("Supply scores and a positive number of additions")
    n = len(core)
    occupied = np.zeros((n, TARGETS + 1), dtype=bool)
    occupied[np.arange(n)[:, None], core] = True
    eligible = np.asarray(eligible, bool)
    if eligible.shape != (TARGETS,) or eligible.sum() < width + core.shape[1]:
        raise ValueError("Insufficient proteins in the shared catalogue")
    occupied[:, :-1] |= ~eligible
    top = []
    for values in priority:
        if values.shape != (n, TARGETS) or not np.isfinite(values).all():
            raise ValueError("Expected one row of catalogue scores per query")
        v = np.where(occupied[:, :-1], -np.inf, values)
        top.append(np.argsort(-v, axis=1, kind="stable")[:, :width])
    ix = np.arange(n)[:, None]
    all_ids = np.stack(top, 2).reshape(n, -1)
    first = np.full((n, TARGETS), all_ids.shape[1], dtype=np.int32)
    np.minimum.at(first, (ix, all_ids), np.arange(all_ids.shape[1]))
    pos = first[ix, all_ids] == np.arange(all_ids.shape[1])
    j = np.cumsum(pos, 1) - 1
    keep = pos & (j < width)
    answer = np.empty((n, width), dtype=np.int16)
    i, _ = np.nonzero(keep)
    answer[i, j[keep]] = all_ids[keep]
    return answer


def summarize(logits, eligible):
    """Average probabilities over models, keeping six separate response channels."""
    n = len(logits[0])
    mass = np.zeros((n, TARGETS), np.float32)
    avg = np.zeros((n, 6, TARGETS), np.float32)
    second = np.zeros((n, 2, TARGETS), np.float32)

    def normalized(v):
        return softmax(np.where(eligible, v, -1.0e4), axis=1)

    for y in logits:
        if y.shape != avg.shape or not np.isfinite(y).all():
            raise ValueError("Molecular logits must be finite")
        d, o, r, domain, shift, lane = np.moveaxis(y, 1, 0)
        direct = normalized(d)
        broad = normalized(
            0.57 * (d + domain) + 0.43 * (o - np.logaddexp(0.0, -r - shift))
        )
        focus = normalized(
            0.57 * (d - domain) + 0.43 * (o - np.logaddexp(0.0, -r + shift))
        )
        prob = (direct + broad + focus) / 3.0
        mass += prob
        avg[:, 0] += np.log(prob.clip(min=1.0e-16))
        avg[:, 1] += np.log(normalized(o).clip(min=1.0e-16))
        avg[:, 2] += r
        avg[:, 3] += np.log(focus.clip(min=1.0e-16)) - np.log(broad.clip(min=1.0e-16))
        avg[:, 4] += shift
        avg[:, 5] += lane
        second[:, 0] += np.log(prob.clip(min=1.0e-16)) ** 2
        second[:, 1] += r**2
    avg /= len(logits)
    deviation = np.sqrt(
        np.maximum(0.0, second / len(logits) - np.square(avg[:, [0, 2]]))
    )
    return mass / len(logits), avg, deviation


@dataclass
class Slate:
    ids: np.ndarray
    names: tuple
    x: np.ndarray

    @property
    def valid(self):
        return self.ids >= 0

    def field(self, name):
        return self.x[:, :, self.names.index(name)]


def stitched(batch, history, neighbors, versions, *, width=26, supply=None):
    """Recompute measured, unmeasured and receptor evidence for the expanded set."""
    if neighbors is None:
        neighbors = search(batch, history)
    bank = neighbors[0]
    freq = prior.window(
        bank,
        np.ones_like(bank.ids, bool),
        len(history),
        np.exp(12.0 * (bank.value - 0.5)),
    )
    historical = prior._supply(batch, history, freq, supply=supply)
    if not versions:
        raise ValueError("At least one molecular distribution required")
    masses = [v[0] for v in versions.values()]
    ensemble = np.mean(masses, 0)
    new = nominate(historical, history.eligible, [ensemble, *masses], width)
    panel = prior.families(
        prior.candidates(batch, history, neighbors, forced_ids=historical, extra=new),
        history,
    )
    ids = panel.ids
    f = panel.fields
    safe = ids.clip(min=0)
    valid = ids >= 0

    def gather(v):
        return np.take_along_axis(v, safe, axis=1)

    def add(name, v):
        if name in f:
            raise ValueError(f"Duplicate field {name}")
        f[name] = np.broadcast_to(np.asarray(v, "f"), ids.shape)

    def ranks(name, v):
        order = np.sort(-np.where(valid, v, -1.0e6), 1)
        add(name + "_best", v + order[:, :1])
        add(name + "_cut", v + order[:, 9:10])
        add(
            name + "_rank",
            np.argsort(
                np.argsort(-np.where(valid, v, -1.0e6), axis=1, kind="stable"),
                axis=1,
                kind="stable",
            ),
        )

    center = np.log(ensemble.clip(min=1.0e-16))
    add("mol_log", gather(center))
    ranks("mol", f["mol_log"])
    add(
        "mol_spread",
        np.std([gather(np.log(x.clip(min=1.0e-16))) for x in masses], axis=0),
    )
    add("mol_condensed", np.sum(ensemble**2, axis=1, keepdims=True))
    add("mol_support", f["mol_log"] - f["support"])
    add("mol_exchange", f["mol_cut"] - f["leader_gap"])
    add("mol_historical", f["mol_cut"] * np.tanh(f["distant_margin"]))
    add("mol_extension", np.arange(ids.shape[1])[None, :] >= historical.shape[1])
    observation = 0.0
    for key, (prob, values, sd) in versions.items():
        prefix = key + "_"
        chem = gather(np.log(prob.clip(min=1.0e-16)))
        add(prefix + "prob", chem)
        add(prefix + "excess", chem - f["mol_log"])
        for j, k in enumerate(("log", "obs", "dose", "domain", "shift", "lane")):
            add(prefix + k, gather(values[:, j]))
        add(prefix + "spread", gather(sd[:, 0]))
        add(prefix + "instability", gather(sd[:, 1]))
        add(prefix + "implied", f[prefix + "log"] - f[prefix + "obs"])
        add(prefix + "weak", f[prefix + "obs"] - np.logaddexp(0.0, f[prefix + "dose"]))
        add(prefix + "profile", f[prefix + "dose"] - 0.5 * f[prefix + "shift"])
        observation = observation + np.exp(values[:, 1]) / len(versions)
    # Recompute outgoing messages conditional on the new query distribution.
    response = np.mean([expit(v[1][:, 2]) for v in versions.values()], 0)
    for name, graph in history.graphs.items():

        def message(x, graph=graph):
            return np.log1p(500.0 * gather((graph.T @ x.T).T.clip(min=0)))

        add("graph_" + name + "_active", message(ensemble))
        add("graph_" + name + "_observed", message(observation))
        accept = message(observation * response)
        reject = message(observation * (1.0 - response))
        add("graph_" + name + "_response", accept - reject)
        add("graph_" + name + "_weak", reject)
    names = tuple(f)
    result = panel.matrix(names).astype("f")
    if result.shape[:2] != ids.shape or not np.isfinite(result).all():
        raise ArithmeticError("Invalid expanded panel")
    return Slate(ids, names, result)
