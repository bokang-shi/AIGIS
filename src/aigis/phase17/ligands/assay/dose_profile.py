"""Direct concentration evidence from historical molecules only.

No endpoint is assumed for a query. Per-target summaries combine all
eligible direct studies. Unknown receptor measurements never vote as weak.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .local_preference import expand


def collapse(events):
    """One evidence row per molecule, document, assay kind, endpoint and target.

    Concentrations are log10(nM). Bounds are coded =, <, <=, >, >=.
    Every usable measurement in a cell must agree at a particular threshold.
    The window controls use the same direct records and reference molecules.
    """
    keys = ("donor", "doc", "kind", "endpoint", "target")
    x = np.asarray(events["activity"], dtype="d")
    m = np.asarray(events["bound"])
    if not len(x) or not np.isfinite(x).all() or x.shape != m.shape:
        raise ValueError("Expected measured concentrations")
    if not np.all(np.isin(m, [0, 1, 2, 3, 4])):
        raise ValueError("Unrecognised relation")
    previous = np.ones(len(x) - 1, dtype=bool)
    for name in keys:
        if (
            not isinstance(events[name], np.ndarray)
            or events[name].dtype.kind not in "iu"
            or events[name].shape != x.shape
        ):
            raise ValueError("Integer event columns of equal length are required")
        seq = events[name]
        if np.any(seq < 0) or np.any((seq[1:] < seq[:-1]) & previous):
            raise ValueError(
                "Use nonnegative IDs and sort events by donor, doc, kind, endpoint, target"
            )
        previous &= seq[1:] == seq[:-1]
    if np.any(events["endpoint"] > 3):
        raise ValueError("Endpoint must encode Ki, Kd, IC50 or EC50")
    new = np.zeros(len(x), dtype=bool)
    new[0] = True
    for k in keys:
        new[1:] |= events[k][1:] != events[k][:-1]
    start = np.flatnonzero(new)
    compressed = {k: np.asarray(events[k])[start] for k in keys}

    def unanimous(mask):
        return np.minimum.reduceat(mask, start)

    # Compare historical endpoint inclusion with and without the lower floor.
    valid = (x <= 4.0) & (m == 0) & (events["endpoint"] != 1)
    c = [
        np.ones(len(start), dtype=bool),
        unanimous(valid & (x >= 1.0)),
        unanimous(valid),
        unanimous((x <= 3.0) & (m <= 2)),
        unanimous((x >= 4.0) & ((m == 0) | (m >= 3))),
    ]
    for level in range(5):
        lower = (x <= level) & (m <= 2)
        upper = ((x > level) & ((m == 0) | (m >= 3))) | ((m == 3) & (x == level))
        c.extend((unanimous(lower), unanimous(upper)))
    return compressed, np.stack(c, axis=1).astype("f")


def profile(counts):
    """Summaries for visibility, recorded membership, direction and dose."""
    x = np.log1p(counts)
    rows = {
        "measured": x[:, 0],
        "window": x[:, 1],
        "free": x[:, 2],
        "active": x[:, 3],
        "negative": x[:, 4],
        "signed": x[:, 3] - x[:, 4],
    }
    slope = x[:, 5::2] - x[:, 6::2]
    rows["ordinal"] = slope.mean(1)
    for k in range(5):
        rows["threshold" + str(k)] = slope[:, k]
    return rows


def scaled_document(cell, doc, weight):
    """Cap repeated support per receptor and document at one effective witness."""
    if not len(doc):
        return np.empty(0, dtype="d")
    token = cell.astype(np.int64) * (int(doc.max()) + 1) + doc
    _, group = np.unique(token, return_inverse=True)
    total = np.bincount(group, weight)
    return weight / np.maximum(1.0, total[group])


def sums(size, index, mass, signals):
    return np.stack([np.bincount(index, mass * x, minlength=size) for x in signals.T], axis=1)


@dataclass
class DoseProfile:
    events: dict
    n_donors: int
    n_targets: int

    def __post_init__(self):
        self.cells, self.evidence = collapse(self.events)
        donor = self.cells["donor"]
        if donor.min() < 0 or donor.max() >= self.n_donors or np.any(np.diff(donor) < 0):
            raise ValueError("Unsorted or unavailable donors")
        self.pointer = np.r_[0, np.cumsum(np.bincount(donor, minlength=self.n_donors))]
        ids = self.cells["target"]
        if ids.min() < 0 or ids.max() >= self.n_targets:
            raise ValueError("Invalid target")
        self.frequency = profile(sums(self.n_targets, ids, np.ones(len(ids)), self.evidence))

    def project(self, references, similarity, owners, targets):
        """Emit features on arbitrary pairs. Other proposed targets never enter.

        references and similarity index all available neighbours for each
        query. owners and targets identify the requested search coordinates.
        """
        if references.ndim != 2 or references.shape != similarity.shape:
            raise ValueError("Reference alignment")
        if references.min() < 0 or references.max() >= self.n_donors:
            raise ValueError("Missing reference identity")
        if (
            targets.shape != owners.shape
            or targets.ndim != 1
            or targets.min() < 0
            or targets.max() >= self.n_targets
        ):
            raise ValueError("Invalid query coordinates")
        if not np.isfinite(similarity).all() or np.any(
            (similarity < 0) | (similarity > 1.0001)
        ):
            raise ValueError("Expected Dice similarities")
        if owners.min() < 0 or owners.max() >= len(references):
            raise ValueError("Query missing")
        if np.any(np.diff(np.sort(references, axis=1), axis=1) == 0):
            raise ValueError("Repeated reference")
        grid = np.full((len(references), self.n_targets), -1, "i4")
        grid[owners, targets] = np.arange(len(owners))
        if not np.array_equal(grid[owners, targets], np.arange(len(owners))):
            raise ValueError("Repeated query pair")
        src = references.ravel()
        start = self.pointer[src]
        size = self.pointer[src + 1] - start
        donor, position = expand(size)
        event = start[donor] + position
        cell = grid[donor // references.shape[1], self.cells["target"][event]]
        take = cell >= 0
        cell = cell[take]
        event = event[take]
        sim = similarity.ravel()[donor[take]].astype("d")
        e = self.evidence[event]
        document = self.cells["doc"][event]
        n = len(targets)
        maxsim = np.zeros(n)
        np.maximum.at(maxsim, cell, sim)
        out = {"closest": maxsim, "density": similarity[owners, 0]}
        evidence = {"prior": {k: v[targets] for k, v in self.frequency.items()}}
        for name, sharp, limit in [("local", 16.0, 0.70), ("near", 32.0, 0.82)]:
            scale = np.exp(np.minimum(0.0, sharp * (sim - limit)))
            evidence[name] = profile(sums(n, cell, scale, e))
            fixed = scaled_document(cell, document, scale)
            evidence[name + "_doc"] = profile(sums(n, cell, fixed, e))
        for group, data in evidence.items():
            for field, value in data.items():
                out[group + "_" + field] = value
        return out


def matrices(scores):
    """Separate labelled concentration information from observation volume."""
    families = {}
    blocks = ("prior", "local", "local_doc", "near", "near_doc")
    exposure = ["closest", "density"] + [k + "_measured" for k in blocks]
    families["observed"] = exposure
    for name in ("window", "free", "active", "signed", "ordinal"):
        families[name] = exposure + [k + "_" + name for k in blocks]
    families["direct"] = exposure + [
        k + "_" + name for k in blocks for name in ("active", "negative")
    ]
    families["ladder"] = families["direct"] + [
        k + "_threshold" + str(j) for k in blocks for j in range(5)
    ]
    families["uncapped"] = [k for k in families["ladder"] if "_doc_" not in k]
    families["without_prior"] = [k for k in families["ladder"] if not k.startswith("prior_")]
    return {
        name: np.stack([scores[k] for k in fields], axis=1) for name, fields in families.items()
    }
