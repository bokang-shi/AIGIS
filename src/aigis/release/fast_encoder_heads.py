"""Batch read-only fitted heads across independent nomination tables.

The original padded tiles are 384 (attention), 448 (wide) and 768 (joint).
Populate their otherwise duplicated rows only after query-local graph,
origin and historic features have been computed. Group the attention head
by padded width so an unusually long candidate table does not alter its
neighbours' geometry. The message heads still run singleton forwards.
"""
from __future__ import annotations

from copy import copy
from types import SimpleNamespace
import numpy as np

from .fast_encoder_replay import Messages


def _features(stage, item, store, rows):
    from aigis.phase15._stack import cascade as c
    from role_stages20 import population, grouped

    q, t, h, sp, rare, rn, bio = item.coords
    m, mol = item.m, item.mol
    if len(item.words) != 1 or mol.memo is not None or mol.early:
        raise ValueError("Expected one fresh frozen molecular query.")
    evidence = store.project(rows, item.x.graph, q, t)
    mol.memo = q.copy(), t.copy(), evidence
    cp, cc, ww, wc = evidence
    c.torch.set_float32_matmul_precision("high")
    old, ok = h == 1, h <= 5
    ix, local, base = population(q, t, old, stage.bank, item.hits, c.near15.evidence)
    if ix.tolist() != [0] or not np.array_equal(local, q[old]):
        raise ValueError("Missing original singleton source.")
    origin = c.align15.origin(m, base, np.ones(len(local), bool), t[old], stage.origin_models, stage.prior)
    raw, v, names = grouped(m, q, t, h, sp, stage.bank, item.hits, c.near15.evidence, c.poolview15.view)
    graph = stage.graph.predict(m, (q, t))
    gt, gn = graph["features"], graph["names"]
    mm, rank = c.molecular.molecular(mol, q, t)
    noise = mol.spread(q, t)
    base, bn = c.align15.base_feats(
        m, q[ok], t[ok], h[ok], raw, c.align15.prefix(sp, ok),
        gt[ok], gn, mm[ok], rank[ok], cp[ok], cc,
    )
    full, fn = c.hybrid15.combine_rows(
        v, names, gt, gn, mm, rank, q, t, cp, cc, ww, wc,
        rare[:, :18], rn[:18], noise, h,
    )
    full = np.column_stack((full, rare[:, 18:]))
    fn += rn[18:]
    return SimpleNamespace(item=item, q=q, t=t, h=h, base=base, bn=bn,
                           full=full, fn=fn, evidence=evidence, origin=origin, bio=bio)


def _select(columns, selection):
    return {key: val[selection].copy() for key, val in columns.items()}


def _offsets(features, key):
    lens = [len(getattr(r, key)) for r in features]
    return np.repeat(np.arange(len(lens), dtype=features[0].q.dtype), lens), np.r_[0, np.cumsum(lens)]


def _batch(entry, block):
    from aigis.phase15._stack import cascade as c
    from role_stages20 import fixed_sets
    from source_kernels20 import index

    stage = entry.proposal.head
    first = block[0]
    if any(r.bn != first.bn or r.fn != first.fn for r in block):
        raise ValueError("Incompatible historical head schemas.")
    a, ends = _offsets(block, "base")
    b, rows = _offsets(block, "full")
    targets = np.concatenate([r.t for r in block])
    base = np.concatenate([r.base for r in block])
    full = np.concatenate([r.full for r in block])
    pred = fixed_sets(c.backbone15, a, base, first.bn, stage.nns)
    light = c.backbone15.linearize(base, first.bn, stage.gbt, stage.threads)
    heavy = c.backbone15.learned(full, first.fn, stage.upper, stage.threads)
    x = _molecules(block)
    wt, wn = c.expert15.scores_w(stage.old, b, targets, x.packed[index(len(block), 448)])
    cols = ("observed", "avg", "corrected", "response", "logmean", "uncertainty", "ratio")
    wide = {"net_" + k: wt[:, wn.index("net_" + k)] for k in cols}
    adapt = entry.base.previous.spec["adapt"]
    joint = entry.encoder.joint(x.take(index(len(block), 768)), b, targets, adapt=adapt)
    for i, r in enumerate(block):
        sl = slice(*ends[i:i + 2])
        rr = slice(*rows[i:i + 2])
        cp, cc, ww, wc = r.evidence
        old = c.backbone15.get_old(r.q, r.t, r.h, _select(light, sl), _select(pred, sl),
                                   cp, ww, cc, wc, r.origin)
        r.data = dict(src=r.origin, **{"H_" + k: v[rr] for k, v in heavy.items()},
                      **old, **_select(wide, rr))
        r.outputs = tuple(_select(v, rr) if v is not None else None for v in joint)
        if not all(np.isfinite(x).all() for x in r.data.values()):
            raise ValueError("Non-finite calibrated estimate.")


def _molecules(items):
    from aigis.phase15.molecular.encoders import Features

    return Features(*(np.concatenate([getattr(r.item.x, k) for r in items])
                      for k in ("packed", "graph", "text", "valid")))


def _cat(items):
    return {k: np.concatenate([row[k] for row in items]) for k in items[0]}


def _package(smiles, x, values, primary, top14):
    from aigis.phase15.witness.history import Candidates
    from aigis.phase15._stack.development import response_inputs
    from aigis.phase15.molecular.dose import order
    from encode20 import codec

    slate = Candidates.build(response_inputs(values, primary, x.packed), cohort="23")
    return codec.Outbound(smiles).predict(
        slate, x.graph, x.text, supply=top14, dose_solver=order, source=values[6],
    )


def _place(rank, items, top14):
    from contract20 import select

    reference = items[0]
    q = np.repeat(np.arange(len(items), dtype=reference.q.dtype), [len(r.q) for r in items])
    t = np.concatenate([r.t for r in items])
    h = np.concatenate([r.h for r in items])
    bio = np.concatenate([r.bio for r in items])
    m = _cat([r.item.m for r in items])
    data = _cat([r.data for r in items])
    evidence = tuple(
        np.concatenate([r.evidence[i] for r in items]) if i % 2 == 0 else reference.evidence[i]
        for i in range(4)
    )
    outputs = tuple(
        _cat([r.outputs[i] for r in items]) if v is not None else None
        for i, v in enumerate(reference.outputs)
    )

    def joint(q0, t0, *, adapt):
        if not np.array_equal(q, q0) or not np.array_equal(t, t0) or adapt != rank.spec["adapt"]:
            raise ValueError("Mismatched molecular coordinates.")
        return outputs

    packet, primary = rank.rank(
        m, q, t, h, data, evidence, bio, SimpleNamespace(joint=joint), development=True,
    )
    payload = _package([r.item.words[0] for r in items], _molecules(items), packet, primary, top14)
    return [select(payload, [i]) for i in range(len(items))]


class Heads:
    """Stores fitted arbitration models only. Every feature table is request local."""

    def __init__(self, entry, event):
        from aigis.phase15._stack import cascade
        from contract20 import check
        from population_service20 import POPULATION
        from role_stages20 import CASCADE

        check(cascade.__file__, CASCADE, lf=True)
        if POPULATION != "expert448":
            raise ValueError("This scheduler requires the frozen 448-row expert.")
        self.rank = copy(entry.base.previous)
        self.rank.messages = Messages(self.rank.messages, event)
        self.rank.mixer = Messages(self.rank.mixer, event)

    def finish(self, entry, requests, archive, rows, top14):
        if not 1 <= len(requests) <= 32:
            raise ValueError("Invalid learned head tile.")
        groups = {}
        items = []
        for work in requests:
            item = _features(entry.proposal.head, work, archive, rows)
            items.append(item)
            groups.setdefault(max(102, len(item.base)), []).append(item)
        for group in groups.values():
            _batch(entry, group)
        return _place(self.rank, items, top14)
