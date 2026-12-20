"""Streaming chemical evidence and ranked candidates for new protein rows.

Keep the ligand and donor indices immutable. Supply only previously unobserved
proteins to score_blocks or topk. An integer in topk refers to the zero-based
position in the caller-supplied stream, across all blocks.

The output for new proteins uses local score + 1.5 * measured-library excess.
It never uses a fitted output neuron or a held-out protein's assay history.
For a mixed roster with historical donors use a separately calibrated
allocation rule. Neither the raw ranking nor the excess is an affinity.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .inductive_head import dose_code, unit
from .receptor_field import VIEWS
from .stream_reference import RankAccumulator


def _retain(old_value, old_position, block, offset, k):
    if not np.isfinite(block).all():
        raise ValueError("All submitted scores must be finite")
    ids = np.broadcast_to(np.arange(offset, offset + block.shape[1]), block.shape)
    values = np.column_stack((old_value, block))
    where = np.column_stack((old_position, ids))
    order = np.argsort(-values, axis=1, kind="stable")[:, :k]
    return np.take_along_axis(values, order, axis=1), np.take_along_axis(
        where, order, axis=1
    )


@dataclass(frozen=True)
class RecipientBlock:
    """A block of external proteins aligned to a common historical donor order."""

    esm: np.ndarray
    links: dict
    overlap: np.ndarray

    @classmethod
    def sequence_only(cls, esm, sequence_cosine, esm_cosine):
        """Unannotated query; do not infer a domain match from high homology."""
        s = np.asarray(sequence_cosine, np.float32)
        h = np.asarray(esm_cosine, np.float32)
        if s.ndim != 2 or s.shape != h.shape or len(s) != len(esm):
            raise ValueError(
                "Expected one row per new protein and one column per donor"
            )
        d = {k: np.zeros_like(s) for k in VIEWS}
        d.update(seq=s, esm=h)
        return cls(esm, d, np.zeros(len(s), dtype=bool))


@dataclass(frozen=True)
class QueryEvidence:
    raw: np.ndarray
    nearest: dict
    donors: np.ndarray


class ExternalRanking:
    """Prepare a small query batch once, then scan external proteins in chunks.

    fit is UnseenCandidates, inventory is a NearestReference built only from
    the eligible, measured library, and moments contains graph_mean, graph_std,
    language_mean and language_std from the same training fit.
    """

    def __init__(self, fit, inventory, moments):
        if (
            fit.library[0].shape != (inventory.size, inventory.width)
            or len(fit.rep.donor) != inventory.width
        ):
            raise ValueError("The reference marks and donor axis must align")
        self.fit = fit
        self.inventory = inventory
        self.moments = {
            k: np.asarray(moments[k])
            for k in ("graph_mean", "graph_std", "language_mean", "language_std")
        }
        self.moments["dose_bias"] = 0.0

    def _views(self, x):
        a = np.asarray(x, np.float32)
        if a.ndim != 2 or a.shape[1] != 384 or not len(a) or not np.isfinite(a).all():
            raise ValueError("Expected projected query or reference features [n,384]")
        r = self.fit.rep.query(a)
        chem = dose_code(a, self.moments)[:, :-1]
        p, a = unit(r[:, 0]), unit(r[:, 1])
        hybrid = np.column_stack(
            (
                np.sqrt(np.float32(0.45)) * chem,
                np.sqrt(np.float32(0.40)) * p,
                np.sqrt(np.float32(0.15)) * a,
            )
        )
        # Match the comparison's half precision similarity inputs. The CPU
        # dot product sums in float32, and the rank histogram retains ties.
        return {
            k: v.astype(np.float16).astype(np.float32)
            for k, v in (
                ("chemical", chem),
                ("profile", p),
                ("response", a),
                ("hybrid", hybrid),
            )
        }

    def prepare(self, raw, ligands, neighbours=10):
        """One pass over enrolled ligand blocks in the inventory's exact row order."""
        if neighbours < 1 or neighbours > self.inventory.size:
            raise ValueError(
                "Expected enough measured library entries for neighbour selection"
            )
        query = self._views(raw)
        hist = {
            k: RankAccumulator(self.inventory, len(raw)) for k in ("chemical", "hybrid")
        }
        top = {
            k: (np.empty((len(raw), 0), "f"), np.empty((len(raw), 0), "i8"))
            for k in ("chemical", "profile", "response")
        }
        start = 0
        for chunk in ligands:
            ref = self._views(chunk)
            for k, x in query.items():
                sim = (x @ ref[k].T).astype(np.float16)
                if k in top:
                    top[k] = _retain(*top[k], sim, start, neighbours)
                if k in hist:
                    hist[k].add(sim)
            start += len(chunk)
        values = np.zeros((len(raw), self.inventory.width), np.float32)
        for counter in hist.values():
            mark = counter.finish()[:, :2]
            excess = (
                np.maximum(0.0, mark - np.log(20.0))
                .astype(np.float16)
                .astype(np.float32)
            )
            values += 0.25 * excess.sum(1)
        knn = {k: v[0] for k, v in top.items()}
        knn.update({k + "_ids": v[1] for k, v in top.items()})
        return QueryEvidence(np.asarray(raw, "f"), knn, values)

    def score_blocks(self, query, proteins):
        """Yield per-query scores and component scores for each incoming block."""
        for block in proteins:
            if len(block.esm) == 0:
                raise ValueError("Expected a nonempty receptor block")
            w = self.fit.rep.relation(block.links, block.overlap)
            z = query.donors @ w.T
            scores = self.fit.predict(
                query.raw, query.nearest, block.esm, block.links, block.overlap
            )
            scores["surprise"] = z
            scores["corrected"] = scores["local"] + 1.5 * z
            yield scores

    def topk(self, query, proteins, k=10, mode="corrected"):
        """Return absolute stream indices and descending scores; earlier index breaks ties."""
        if k < 1 or mode not in (
            "corrected",
            "local",
            "conditional",
            "field",
            "surprise",
        ):
            raise ValueError("Use a positive target budget and a scalar score")
        offset = 0
        value = np.empty((len(query.raw), 0), "f")
        position = np.empty((len(query.raw), 0), "i8")
        for scores in self.score_blocks(query, proteins):
            block = scores[mode]
            value, position = _retain(value, position, block, offset, k)
            offset += block.shape[1]
        if not offset:
            raise ValueError("No submitted proteins")
        return position, value
