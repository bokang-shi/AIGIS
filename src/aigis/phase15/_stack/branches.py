"""Phase XIII molecular and ligand experts used to nominate Phase XV candidates.

One row per molecule, in the input order. Only the union of the nominees is
passed up to the stack. Ligand retrieval depth differs from protein list size.
"""

import numpy as np
import torch

from . import (
    rapid,
    library36,
    portdeploy,
    broadbank,
    broadfields,
    broadlinks,
    broaddeploy,
)
from .space14 import ax, O, W
from .combine import BN, GN


class Branches:
    """Full-width research networks, in their original pre-fusion catalogues."""

    def __init__(self, threads=2):
        torch.set_float32_matmul_precision("high")
        self.threads = threads
        self.cb = portdeploy.neuralnet()
        self.rules, self.networks, self.trees, self.adjacency, self.sets = (
            broaddeploy.prepare()
        )
        ids = broadbank.table0()["ids"]
        self.support = broadlinks.resources("all")[0]["active"]
        self.wide = {"both": broaddeploy.masks(ids, self.support)["both"]}
        self.axis = np.flatnonzero(ax.both)
        self.axis = self.axis[np.argsort(ax.global_id.to_numpy()[self.axis])]
        self.refs = {
            name: rapid.restore(O / "local" / name) for name in ("B", "C", "P23")
        }
        self.reference = rapid.restore(W / "all")

    def retrieve(self, five):
        if (
            five.ndim != 3
            or five.shape[1:] != (5, 256)
            or five.dtype != np.uint8
            or not len(five)
        ):
            raise ValueError("Expected a non-empty uint8 matrix [molecules, 5, 256].")
        if not (five[:, 0] != 0).any(1).all():
            raise ValueError("Empty Morgan input")
        hits = {
            key: library36.hits(ref, five, self.threads)
            for key, ref in self.refs.items()
        }
        # Mean Dice neighbours plus a distinct Morgan-only list.
        ix, sim = rapid.search(self.reference, five, 192, self.threads, 2, True)
        wide = dict(
            index=np.concatenate([ix[:, -1], ix[:, 0, :32]], axis=1),
            sim=np.concatenate([sim[:, -1], sim[:, 0, :32]], axis=1),
            nearest=sim[:, 0, 0] / (2.0 - sim[:, 0, 0]),
        )
        return hits, wide

    def _general(self, five, hits):
        scores = portdeploy.table0(five, *self.cb(five), hits)
        m = {
            key: self.axis[
                np.argsort(-scores[key][:, self.axis], axis=1, kind="stable")[:, :30]
            ].astype("i2")
            for key in GN
        }
        return m

    def _broad(self, five, wide):
        ids, x, names, base = broadfields.candidates(
            "all", self.adjacency, self.networks, five, wide, True
        )
        wide_scores = broaddeploy.score0(
            x,
            names,
            self.trees,
            self.rules,
            self.threads,
            ids,
            self.sets,
            support=(self.adjacency[0], wide),
        )
        ranks = broaddeploy.orderbank(
            ids, base, wide_scores, self.wide, self.support > 0, False
        )
        return {key: ranks[key + "__both"] for key in BN}

    @torch.inference_mode()
    def nominate(self, five, hits, wide):
        """Honour the two archived neural tile sizes, including the final short tile."""
        torch.set_float32_matmul_precision("high")

        def gather(fn, width):
            tiles = [fn(slice(i, i + width)) for i in range(0, len(five), width)]
            return {
                key: np.concatenate([tile[key] for tile in tiles]) for key in tiles[0]
            }

        def general(sl):
            return self._general(
                five[sl],
                {
                    bank: {k: v[sl] for k, v in arr.items()}
                    for bank, arr in hits.items()
                },
            )

        def broad(sl):
            return self._broad(five[sl], {k: v[sl] for k, v in wide.items()})

        m = gather(general, 160)
        m.update(gather(broad, 192))
        for key in ("B", "C", "P23"):
            m["dist" + key] = hits[key]["tanimoto"]
        m["distW"] = wide["nearest"]
        return m

    def __call__(self, five):
        hits, wide = self.retrieve(five)
        m = self.nominate(five, hits, wide)

        def pair(data, sl):
            return (
                np.ascontiguousarray(data["index"][:, sl], dtype=np.int32),
                np.ascontiguousarray(data["sim"][:, sl], dtype=np.float32),
            )

        neighbours = {"W": pair(wide, slice(0, 192)), "M": pair(wide, slice(192, None))}
        neighbours.update({key: pair(x, slice(None)) for key, x in hits.items()})
        return m, neighbours
