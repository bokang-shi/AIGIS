"""Exact source heads with real-only CPU feature tables.

Keep the fixed neural, listwise and BLAS inputs at their original dimensions.
The sparse, per-query CPU feature and tree calculations no longer run on
copies of query 0. The archived functions are used directly with local
dependency bindings. Their module globals are never modified.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from types import CellType, FunctionType, SimpleNamespace
import numpy as np


def _bind(function, **dependencies):
    """Supply local dependencies while running the pinned implementation."""
    if not set(dependencies) <= set(function.__code__.co_names) & set(function.__globals__):
        raise ValueError("Incompatible historical source function.")
    scoped = FunctionType(
        function.__code__, {**function.__globals__, **dependencies},
        function.__name__, function.__defaults__, function.__closure__,
    )
    scoped.__kwdefaults__ = function.__kwdefaults__
    return scoped


def _split(callback, factory):
    """Separate the two independent return values of portdeploy.neuralnet().

    The historical callback always evaluated both heads on each of two
    differently shaped inputs. Drop only the unused output on each pass.
    Keep the original function body, captured models and inference options.
    """
    implementation = callback.__code__
    if (implementation not in factory.__code__.co_consts
            or not {"aux", "m"} <= set(implementation.co_freevars)):
        raise ValueError("Incompatible paired direct heads.")

    def replace(name, placeholder):
        cells = list(callback.__closure__)
        cells[implementation.co_freevars.index(name)] = CellType(placeholder)
        return FunctionType(
            implementation, callback.__globals__, callback.__name__,
            callback.__defaults__, tuple(cells),
        )

    return replace("aux", {}), replace("m", SimpleNamespace(raw=lambda _: {}))


def direct(core, five):
    """Retain the exact 384-row direct and 512-row auxiliary calls."""
    from aigis.phase15._stack import portdeploy
    from source_kernels20 import WIDTHS, index

    main, auxiliary = _split(core.cb, portdeploy.neuralnet)
    n = len(five)
    raw, _ = main(five[index(n, WIDTHS["direct"])])
    _, aux = auxiliary(five[index(n, WIDTHS["auxiliary"])])
    return ({k: v[:n] for k, v in raw.items()}, {k: v[:n] for k, v in aux.items()})


def _general(source, five, hits, early):
    from aigis.phase15._stack import branches as b
    from source_kernels20 import WIDTHS, index

    p = b.portdeploy
    n = len(five)
    pad = index(n, WIDTHS["general"])

    def applygate(x):
        return p.applygate(x[pad])[:n]

    def direct(score, context, weight):
        return p.direct(score[pad], context[pad], weight)[:n]

    raw, auxiliary = early if early is not None else source.direct(five)
    table = _bind(p.table0, applygate=applygate, direct=direct)
    scores = table(five, raw, auxiliary, hits)
    axis = source.core.axis
    return {
        key: axis[np.argsort(-scores[key][:, axis], axis=1, kind="stable")[:, :30]].astype("i2")
        for key in b.GN
    }


def _broad(core, five, wide):
    from aigis.phase15._stack import branches as b
    from source_kernels20 import WIDTHS, index

    n = len(five)
    pad = index(n, WIDTHS["broad"])

    def torchfields(x, models, count):
        fields, starts = b.broadfields.torchfields(x[pad], models, count)
        return ({k: a[:n].copy() for k, a in fields.items()},
                {k: a[:n] for k, a in starts.items()})

    def infer_sets(era, items, idx, matrix, names):
        result = b.broaddeploy.infer_sets(era, items, idx[pad], matrix[pad], names)
        return {k: a[:n] for k, a in result.items()}

    candidates = _bind(b.broadfields.candidates, torchfields=torchfields)
    score = _bind(b.broaddeploy.score0, infer_sets=infer_sets)
    ids, x, names, base = candidates("all", core.adjacency, core.networks, five, wide, True)
    values = score(
        x, names, core.trees, core.rules, core.threads, ids, core.sets,
        support=(core.adjacency[0], wide),
    )
    ranks = b.broaddeploy.orderbank(ids, base, values, core.wide, core.support > 0, False)
    return {key: ranks[key + "__both"] for key in b.BN}


def nominate(source, five, hits, wide, *, early=None):
    import torch

    torch.set_float32_matmul_precision("high")
    device = torch.cuda.current_device()

    def general():
        with torch.cuda.device(device), torch.inference_mode():
            return _general(source, five, hits, early)

    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(general)
        broad = _broad(source.core, five, wide)
        general_scores = pending.result()
    if set(general_scores) & set(broad):
        raise ValueError("Source panel field collision.")
    return {**general_scores, **broad}


def rank_stack(cascade, threads, device):
    """Keep the unmodified relation bank needed by the later attention pass.

    The message graph temporarily stacks eight of its channels. Its cleanup
    can discard that local reference while leaving context15's own cache
    available for all eleven-channel CPU attention reads. The subsidiary
    raw structural/empirical cache is still freed by the original function.
    """
    from aigis.phase15._stack import prospect15, relset15

    if relset15.relations is not cascade.ctx.relations:
        raise ValueError("Unexpected relation bank source.")
    local = lru_cache(1)(relset15.relations)
    graphbank = _bind(relset15.graphbank, relations=local)
    msgs = SimpleNamespace(graphbank=graphbank, ROOT=relset15.ROOT, Arbitration=relset15.Arbitration)

    class Message(prospect15.Message):
        __init__ = _bind(prospect15.Message.__init__, msgs=msgs)

    class Stack(cascade.RankStack):
        __init__ = _bind(cascade.RankStack.__init__, prospect15=SimpleNamespace(Message=Message))

    return Stack(threads, device=device, development=True)
