"""The Reviewed signed chemical vote, independent of any query protein anchor.

The caller supplies the two existing five-view nearest-neighbour lists. Only
positive donor evidence can nominate a protein. A measurement for the query,
its aliases or a sequence equivalent always takes precedence over the vote.
"""
import numpy as np


class ChemicalEvidence:
    def __init__(self, history, groups, size):
        self.groups = groups
        self.size = size
        self.h = history
        self.g = history["h_g"]
        self.target = history["h_row"]
        self.y = history["h_y"]
        if not (np.array_equal(groups, np.unique(self.g)) and np.all(np.diff(self.g) >= 0)):
            raise ValueError("Misaligned chemical donors.")
        if (not np.isin(self.y, [0, 1]).all() or self.target.min() < 0
                or self.target.max() >= size or len(self.y) != len(self.target)
                or len(self.g) != len(self.target)):
            raise ValueError("Expected signed, in-catalogue donor history.")
        self.start = np.searchsorted(self.g, groups)
        self.stop = np.r_[self.start[1:], len(self.g)]
        self.active = np.bincount(self.target[self.y == 1], minlength=size)
        self.weak = np.bincount(self.target[self.y == 0], minlength=size)

    def score(self, group, blocked, index, similarity, *, controls=False):
        """Return positive evidence in descending order, with stable target ties."""
        if (index.shape != similarity.shape or index.ndim != 2 or len(index) != 2
                or index.shape[1] == 0 or index.min() < 0 or index.max() >= len(self.groups)
                or (self.groups[index] == group).any() or not np.isfinite(similarity).all()
                or (similarity < 0).any() or (similarity > 1.000001).any()
                or (np.diff(similarity, axis=1) > 0).any()):
            raise ValueError("Invalid or self-matched chemical neighbourhood.")
        left, right = np.searchsorted(self.g, [group, group + 1])
        blocked = np.asarray(blocked, dtype=np.int64)
        if (left == right or (self.y[left:right] != 0).any()
                or not np.isin(self.target[left:right], blocked).all()
                or (blocked < 0).any() or (blocked >= self.size).any()):
            raise ValueError("Expected a completely masked, weak-only query group.")
        hits = []
        for ids, scores in zip(index, similarity):
            if len(np.unique(ids)) != len(ids):
                raise ValueError("A chemical group cannot vote twice in one view.")
            lengths = self.stop[ids] - self.start[ids]
            ranks = np.repeat(np.arange(len(ids)), lengths)
            offsets = np.arange(len(ranks)) - np.repeat(lengths.cumsum() - lengths, lengths)
            pos = self.start[ids][ranks] + offsets
            row, sign = self.target[pos], self.y[pos]
            sim = scores[ranks].astype(np.float64)
            weight = (sim / max(float(scores[0]), 1.0e-5)) ** 8
            vote = np.bincount(row, weights=weight * sign, minlength=self.size)
            negative = np.bincount(row, weights=weight * (1 - sign), minlength=self.size)
            hits.append((vote, negative, row, sign, sim, pos))
        mean, focused = hits
        a, b, rows, signs, sims, _ = focused
        best = np.zeros(self.size)
        np.maximum.at(best, rows[signs == 1], sims[signs == 1])
        pooled = np.log1p(0.55 * a + 0.45 * mean[0])
        rate = (a + 0.1) / (a + b + 0.2)
        score = pooled * (0.3 + 0.7 * rate) * (0.3 + 0.7 * best**2)
        score[blocked] = 0
        recipes = {"chemical": score}
        if controls:
            recipes.update(popularity=self.active.astype(float), nearest=best, unsigned_vote=pooled)
            for values in recipes.values():
                values[blocked] = 0
        return recipes, hits

    @staticmethod
    def order(values, limit=10):
        if not np.isfinite(values).all():
            raise ValueError("Non-finite chemical vote.")
        supported = np.flatnonzero(values > 0)
        return supported[np.argsort(-values[supported], kind="stable")[:limit]]

    def witnesses(self, hits, target, docs):
        """Best supporting views by chemical group and sign, including the source."""
        out = {}
        for view, (_, _, row, sign, sim, pos) in zip(("mean", "focused"), hits):
            for k in np.flatnonzero((row == target) & (sim > 0)):
                i = pos[k]
                group = int(self.g[i])
                key = (group, int(sign[k]))
                if key in out and out[key]["similarity"] >= sim[k]:
                    continue
                source = docs.iloc[int(self.h["h_doc"][i])]
                out[key] = dict(
                    group=group,
                    similarity=float(sim[k]),
                    sign="active" if sign[k] else "weak",
                    reference=source.publication_id or source.doc,
                    year=int(self.h["h_year"][i]),
                    view=view,
                )
        return sorted(out.values(), key=lambda item: (-item["similarity"], item["group"]))
