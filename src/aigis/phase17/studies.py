"""Historical study contrasts for standalone molecular target ranking.

A query retrieves reference ligands, not other submitted molecules. Correct study
size before combining relative response within each study and among targets
measured for the same molecule under the same endpoint.
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.special import expit


def _series(responses, key):
    _unique, code = np.unique(key, return_inverse=True)
    code = code.ravel()
    count = np.bincount(code).astype("f")
    sums = np.bincount(code, weights=responses).astype("f")
    return responses - sums[code] / count[code]


def _binary(x):
    x = x.tocsr()
    x.sum_duplicates()
    x.data.fill(1.0)
    return x


@dataclass
class StudyCentres:
    links: csr_matrix
    binary: csr_matrix
    potency: csr_matrix

    @classmethod
    def build(
        cls, documents, ligands, targets, endpoints, active, px, n_reference, n_targets
    ):
        g, l, t, e, y, dose = map(
            np.asarray, (documents, ligands, targets, endpoints, active, px)
        )
        if (
            g.ndim != 1
            or not len(g)
            or any(z.shape != g.shape for z in (l, t, e, y, dose))
        ):
            raise ValueError("Supply aligned observations")
        for z, total in ((l, n_reference), (t, n_targets), (e, 2), (y, 2)):
            if (
                z.min() < 0
                or z.max() >= total
                or not np.all(np.isin(z, [0, 1]))
                and total == 2
            ):
                raise ValueError("Out-of-range study code")
        if np.any(g < 0) or not all(z.dtype.kind in "iu" for z in (l, t, e, g)):
            raise ValueError(
                "Supply integer study, compound, target and endpoint indices"
            )
        # Empty study numbers need no allocated rows.
        _, g = np.unique(g, return_inverse=True)
        g = g.ravel()
        n = int(g.max()) + 1
        links = _binary(
            coo_matrix((np.ones(len(g), "f"), (l, g)), shape=(n_reference, n))
        )
        key, ix, count = np.unique(
            g.astype("i8") * n_targets + t, return_inverse=True, return_counts=True
        )
        ix = ix.ravel()
        doc = (key // n_targets).astype("i4")
        target = (key % n_targets).astype("i4")
        weight = count**0.72 / np.bincount(doc, weights=count**0.72)[doc] ** 0.55
        unit = (2 * g.astype("i8") + e) * n_reference + l
        sign = 2.0 * y.astype("f") - 1.0
        potency = np.where(
            np.isfinite(dose), np.tanh(0.975 * (dose - 6.5)), 0.62 * sign
        ).astype("f")

        def contrasts(raw, proportion):
            def centre(groups):
                residual = _series(raw, groups)
                avg = np.bincount(ix, weights=residual).astype("f") / (count + 1.0)
                return (weight * avg).astype("f")

            value = proportion * centre(g) + (1.0 - proportion) * centre(unit)
            z = csr_matrix((value, (doc, target)), shape=(n, n_targets))
            z.eliminate_zeros()
            return z

        return cls(links, contrasts(sign, 0.55), contrasts(potency, 0.50))

    def repeated(self, ids, similarities):
        """Overrepresentation among several nested nearest-neighbour sets.

        A large reference study must recur more often to carry the same weight.
        A ligand appearing in several studies has its vote shared between them.
        """
        n, m = self.links.shape
        k = ids.shape[1]
        if (
            ids.ndim != 2
            or not len(ids)
            or k < 1
            or similarities.shape != ids.shape
            or ids.dtype.kind not in "iu"
        ):
            raise ValueError("Expected one ordered list per query")
        if (
            not np.isfinite(similarities).all()
            or (np.diff(similarities, axis=1) > 0).any()
        ):
            raise ValueError("Order the ligands by decreasing similarity")
        if (
            ids.min() < 0
            or ids.max() >= n
            or (np.diff(np.sort(ids, axis=1), axis=1) == 0).any()
        ):
            raise ValueError("Invalid or repeated reference ligand")
        total = self.links.sum(0).A1
        denom = self.links.sum(1).A1.clip(min=1.0) ** 0.72
        corrected = self.links.multiply((1.0 / denom)[:, None]).tocsr()

        def pool(values, b):
            return csr_matrix(
                (
                    values[:, :b].ravel(),
                    ids[:, :b].ravel(),
                    np.arange(len(ids) + 1) * b,
                ),
                shape=(len(ids), n),
            )

        one = np.ones_like(similarities, dtype="f")
        burst = csr_matrix((len(ids), m), dtype="f")
        for b in sorted({min(u, k) for u in (6, 24, 96, k)}):
            counts = (pool(one, b) @ self.links).tocsr()
            expected = total[counts.indices] * b / float(n)
            h = counts.data
            deviance = 2.0 * (h * np.log(h / expected) - h + expected)
            counts.data = np.sqrt(np.maximum(0.0, deviance)) * (h >= expected)
            burst = burst.maximum(counts).tocsr()
        burst.data = np.expm1(0.95 * burst.data.clip(max=13.0))
        near = pool(np.exp(21.0 * (similarities - similarities[:, 0:1])), k) @ corrected
        near.data = np.log1p(near.data)
        w = near.multiply(burst).tocsr()
        normal = w.sum(1).A1.clip(min=1.0e-6)
        return w.multiply((1.0 / normal)[:, None]).tocsr()

    def contrasts(self, ids, similarities, targets):
        """Signed activity and dose evidence. Empty candidate slots receive zero."""
        if (
            targets.ndim != 2
            or len(ids) != len(targets)
            or targets.dtype.kind not in "iu"
            or targets.min() < -1
            or targets.max() >= self.binary.shape[1]
        ):
            raise ValueError("Invalid candidate coordinates")
        w = self.repeated(ids, similarities)

        def address(ref):
            x = (w @ ref).tocsr()
            i = np.repeat(np.arange(len(ids)), targets.shape[1])
            val = np.asarray(x[i, targets.clip(min=0).ravel()]).reshape(targets.shape)
            return np.where(targets >= 0, val, 0.0).astype("f")

        return address(self.binary), address(self.potency)


def advance(positive, quantitative, peak, entry, priority, valid, weight=0.44):
    """Return an additive boost only. Candidate membership remains unchanged."""
    if (
        entry.shape != priority.shape
        or valid.shape != entry.shape
        or entry.ndim != 2
        or valid.sum(1).min() < 10
    ):
        raise ValueError("At least ten valid candidates per query are required")
    if (
        positive.shape != entry.shape
        or quantitative.shape != entry.shape
        or peak.shape != (len(entry),)
    ):
        raise ValueError("Different candidate sets or query populations")
    top = np.argsort(-np.where(valid, entry, -np.inf), axis=1)[:, :14]
    accepted = np.take_along_axis(priority, top, 1)
    keep = np.take_along_axis(valid, top, 1)
    scale = np.std(accepted, axis=1, keepdims=True, where=keep).clip(0.15, 2.5)
    direction = 0.5 * np.arcsinh(28.0 * positive) + 0.5 * np.arcsinh(
        28.0 * quantitative
    )
    out = (
        weight
        * scale
        * expit(22.0 * (0.44 - peak[:, None]))
        * np.maximum(0.0, direction)
    )
    return np.where(valid, out, 0.0)


def measured_library(root, reference_size):
    """Construct the historical chemical and patent contrasts in the packed library order."""
    from aigis.phase15.molecular.assets import TARGETS, Assets

    a = Assets(root)
    with np.load(a.mol / "mapping.npz", allow_pickle=False) as d:
        chem = d["cidx"]
        patent = len(d["raw"]) + np.arange(len(d["pat"]))
    if reference_size != len(patent) + int(patent[0]):
        raise ValueError("Inconsistent historical ligand inventory")
    columns = []
    n = 0
    for name, axis in (("C", chem), ("P23", patent)):
        with np.load(
            a.outputs / "study_context" / (name + ".npz"), allow_pickle=False
        ) as x:
            columns.append(
                (x["doc"] + n, axis[x["lig"]], x["t"], x["e"], x["y"], x["px"])
            )
            n += int(x["doc"].max()) + 1
    return StudyCentres.build(
        *(np.concatenate(v) for v in zip(*columns)), reference_size, TARGETS
    )
