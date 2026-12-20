"""Stream exact CheMeleon neighbourhood evidence for proposed protein coordinates.

The C/P23 and W banks have different observation schemas. Counts and per-molecule
weights are computed before selecting any target, so a change of candidate pool
cannot affect the features of the retained proteins.
"""

import numpy as np
import torch

from .assets import TARGETS, read
from .encoders import graph_block, load_graph, matmul
from .engine import normalise


def cp_rows(assets):
    mapping = read(assets.mol / "mapping.npz", "raw", "pat", "cidx", "graph", "y")
    obs = mapping.pop("y")
    obs = obs[obs[:, 1] < 2]
    lane = 2 * obs[:, 1] + 1 - obs[:, 3]
    return mapping, np.column_stack([obs[:, 0], obs[:, 2], lane]).astype(np.int32)


def broad_rows(assets, early):
    refs = read(assets.w_graph / "observations.npz", "y", "early")
    y = refs["y"]
    return y[refs["early"][y[:, 0]]] if early else y


def measured_graphs(assets, mapping, ids):
    """Yield C and P23 frozen activations in index blocks, with exact original row IDs."""
    split = len(mapping["raw"])
    cutoff = np.searchsorted(ids, split)
    base = ids[:cutoff]
    if len(base):
        ix = np.searchsorted(mapping["cidx"], base)
        if not np.array_equal(mapping["cidx"][ix], base):
            raise ValueError("Missing C ligand embedding")
        path = assets.graph / "encoded/layer6.npy"
        source = np.load(path, mmap_mode="r", allow_pickle=False)
        for start in range(0, len(ix), 2048):
            part = slice(start, start + 2048)
            yield base[part], source[mapping["graph"][ix[part]]]
        del source
    patent = ids[cutoff:]
    if len(patent):
        lookup = mapping["pat"][patent - split]
        order = np.argsort(lookup)
        loc = lookup[order]
        for start in np.unique(loc // 2048) * 2048:
            i, j = np.searchsorted(loc, [start, start + 2048])
            file = assets.vectors / f"{start:06d}.npz"
            z = read(file, "graph", "index")
            ix = loc[i:j] - start
            if not np.array_equal(z["index"][ix], loc[i:j]):
                raise ValueError("P23 vector crosswalk mismatch")
            yield patent[order[i:j]], z["graph"][ix]


def broad_graphs(assets, ids, weights):
    """Stream only the molecules with evidence for the requested candidates."""
    for start in np.unique(ids // 2048) * 2048:
        i, j = np.searchsorted(ids, [start, start + 2048])
        file = assets.w_graph / f"{start:06d}.npz"
        rows = ids[i:j] - start
        chunks = [z for _, z in graph_block(file, rows, weights)]
        yield ids[i:j], torch.cat(chunks)


def _prepare(rows, ntypes, t):
    ligand, target, lane = rows.T
    counts = np.bincount(target + lane * TARGETS, minlength=ntypes * TARGETS)
    freq = np.bincount(ligand)
    support = np.bincount(t, minlength=TARGETS)
    choose = np.flatnonzero(support[target] > 0)
    records = rows[choose]
    if len(records) and (np.diff(records[:, 0]) < 0).any():
        raise ValueError("Evidence must be grouped in order by ligand")
    unique, start, length = np.unique(
        records[:, 0], return_index=True, return_counts=True
    )
    weights = freq[unique].astype("f") ** -0.5
    return (
        records,
        unique,
        start,
        length,
        weights,
        counts.reshape(ntypes, TARGETS).astype(np.int32),
    )


def _aggregate(engine, query, q, t, rows, ntypes, graph_source):
    records, ids, start, length, weights, counts = _prepare(rows, ntypes, t)
    total = np.zeros((len(t) * ntypes, 3), np.float32)
    order = np.argsort(t, kind="stable")
    sizes = np.bincount(t, minlength=TARGETS)
    pos = sizes.cumsum() - sizes
    seen = 0
    for row, g in graph_source(ids):
        i = np.searchsorted(ids, row)
        if not np.array_equal(ids[i], row):
            raise ValueError("Unexpected reference row")
        seen += len(row)
        ref = normalise(engine.as_tensor(g), engine.normalisation["graph"])
        # These are unit directions scaled by 32, matching both archived reference transforms.
        sim = ((ref @ query.T) / 1024.0).cpu().numpy()
        rep = np.repeat(np.arange(len(i)), length[i])
        begin = length[i].cumsum() - length[i]
        choose = start[i][rep] + np.arange(len(rep)) - begin[rep]
        target, lane = records[choose, 1:].T
        multiplicity = sizes[target]
        head = np.r_[0, multiplicity.cumsum()]
        # Bound temporary arrays even when a ligand has a large measurement panel.
        a = 0
        while a < len(choose):
            b = max(a + 1, np.searchsorted(head, head[a] + 524288, "right") - 1)
            j = np.repeat(np.arange(a, b), multiplicity[a:b])
            hit = order[pos[target[j]] + np.arange(len(j)) + head[a] - head[j]]
            d = hit * ntypes + lane[j]
            v = sim[rep[j], q[hit]]
            z = weights[i[rep[j]]]
            k = np.exp(16.0 * (v - 1.0))
            np.maximum.at(total[:, 0], d, v)
            np.add.at(total[:, 1], d, k * z)
            np.add.at(total[:, 2], d, k * k * z)
            a = b
    if seen != len(ids):
        raise ValueError("Reference rows missing from graph stream")
    total[:, 1:] = np.log(np.maximum(total[:, 1:], 1.0e-20))
    return total.reshape(len(t), ntypes, 3), counts


@torch.inference_mode()
def aggregate(engine, raw_graph, q, t, *, early=False):
    """Return C/P active/weak [N,4,3], counts, W [N,2,3] and W counts."""
    a = engine.assets
    with matmul("highest"):
        query = normalise(engine.as_tensor(raw_graph), engine.normalisation["graph"])
        state, cp = cp_rows(a)
        u, count = _aggregate(
            engine, query, q, t, cp, 4, lambda ids: measured_graphs(a, state, ids)
        )
        del cp
        w = broad_rows(a, early)
        if engine.w_cache is None:
            net = (
                engine.encoders.graph
                if engine.encoders is not None
                else load_graph(a, engine.device)
            )

            def source(ids):
                yield from broad_graphs(a, ids, net)
        else:
            from .precompute import open_cache

            if not hasattr(engine, "_w_graph"):
                engine._w_graph = open_cache(a, engine.w_cache)

            def source(ids):
                for i in range(0, len(ids), 2048):
                    rows = ids[i : i + 2048]
                    yield rows, engine._w_graph[rows]

        graph, wcount = _aggregate(engine, query, q, t, w, 2, source)
        return u, count, graph, wcount
