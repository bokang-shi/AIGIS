"""Reuse invariant integer bit counts for repeated historical dose contrasts."""
from __future__ import annotations


def shared_votes(original, counters):
    """Keep the exact dose lookup order and original floating-point reductions.

    The calibrated policy asks for 45 selected protein pairs per query many
    times, changing only a few slots. Equal source, packed row, and unordered
    target pair identify the same consecutive historical fingerprint rows.
    Only their integer intersections are shared.
    """
    import numpy as np
    from scipy.special import expit
    from aigis.phase15.molecular.dose import _weight

    def votes(self, packed, pair, variant):
        if variant != "count" or len(packed) < 2 or pair.shape != (len(packed), 45):
            return original(self, packed, pair, variant)
        packed = np.ascontiguousarray(packed)
        seal = packed.tobytes()
        payload = counters.get(self)
        if payload is None or payload[0] != seal:
            payload = counters[self] = seal, _weight(packed), {}
        _, counts, groups = payload
        out = np.zeros((2, pair.size), "f")
        flat = pair.ravel()
        start = np.searchsorted(self.pair, flat)
        length = np.searchsorted(self.pair, flat, side="right") - start
        used = np.flatnonzero(length)
        offsets = np.r_[0, length[used].cumsum()]
        a = 0
        while a < len(used):
            b = max(a + 1, np.searchsorted(offsets, offsets[a] + 16384, "right") - 1)
            keys = used[a:b]
            n = length[keys]
            row = np.repeat(np.arange(len(keys)), n)
            begin = offsets[a:b] - offsets[a]
            match = start[keys][row] + np.arange(len(row)) - begin[row]
            q = keys[row] // 45
            code = self.lookup[match]
            shared = np.empty((len(code), 5), dtype=np.float32)
            missing = []
            fresh = np.zeros(len(keys), dtype=bool)
            for j, key in enumerate(keys):
                index = (int(key) // 45, int(flat[key]))
                value = groups.get(index)
                rows = slice(begin[j], begin[j] + n[j])
                if value is None:
                    missing.append((index, rows))
                    fresh[j] = True
                else:
                    shared[rows] = value
            if missing:
                part = fresh[row]
                shared[part] = _weight(packed[q[part]] & self.packed[code[part]])
                for index, rows in missing:
                    groups[index] = shared[rows].astype(np.uint16)
            union = counts[q] + self.counts[code] - shared
            tan = shared / np.maximum(union, 1.)
            peak = np.maximum.reduceat(tan[:, 0], begin)
            sim = .5 * (tan[:, 0] + .2 * tan.sum(1))
            kernel = np.exp(24. * (sim.astype("d") - .30)) * self.weight[match]

            def agg(z):
                return np.add.reduceat(z, begin)

            mass = agg(kernel)
            raw = (agg(kernel * self.dose[match]) / mass).astype("f")
            score = np.tanh(raw)
            gate = expit((peak - .42) * 14.) * (peak >= np.float32(.35))
            term = gate * score
            effective = (mass**2 / agg(kernel * kernel)).astype("f")
            term = term * np.sqrt((effective + .5) / (effective + 2.7)) * 1.2
            out[0, keys] = term
            out[1, keys] = gate
            a = b
        return out

    return votes
