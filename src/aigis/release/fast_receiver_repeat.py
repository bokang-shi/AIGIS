"""Memoize repeated scientific functions only inside one molecular request."""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager, ExitStack

from .fast_receiver_shared import _patch


def _copy(candidate):
    if isinstance(candidate, tuple):
        return tuple(item.copy() for item in candidate)
    return candidate.copy()


def _key(a):
    return a.shape, a.strides, a.dtype.str, a.tobytes()


@contextmanager
def _programme(model):
    """Reuse a decoder output only for the same complete batch and module."""
    import sys
    import torch

    module = sys.modules[type(model).__module__]
    if model.net.training or not hasattr(module, "scores"):
        yield
        return
    forward = model.net.forward
    scores = module.scores
    inputs = {}

    def call(bits):
        if (model.net.training or not torch.is_inference_mode_enabled()
                or bits.device.type != "cpu" or bits.dtype != torch.uint8):
            return forward(bits)
        key = _key(bits.numpy())
        if key not in inputs:
            if len(inputs) >= 22:
                inputs.clear()
            inputs[key] = forward(bits)
        return inputs[key]

    # Hold the original head strongly so a recycled Python ID cannot match.
    cache = {}

    def score(head):
        if not any(v is head for v in inputs.values()):
            return scores(head)
        if head not in cache:
            if len(cache) >= 22:
                cache.clear()
            cache[head] = scores(head)
        return cache[head]

    with _patch(model.net, "forward", call), _patch(module, "scores", score):
        yield


def _votes(original):
    """Retain the three source neighbourhoods while recomputing both supports."""
    from aigis.phase17 import memory
    from panel_support20 import gather

    signature = None
    records = []

    def run(engine, ids, packed, graph, text):
        nonlocal signature
        key = (engine.net, tuple(map(id, engine.embeddings)), str(engine.device),
               *(_key(a) for a in (packed, graph, text)))
        support = memory.support
        if signature != key:
            signature = None
            records.clear()

            def remember(indices, sim, positive, weak, targets):
                records.append((indices.copy(), sim.copy()))
                return support(indices, sim, positive, weak, targets)

            with _patch(memory, "support", remember):
                first = original(engine, ids, packed, graph, text)
            if len(records) == 3 * len(ids) and tuple(first) == ("chem", "select", "multiview"):
                signature = key
            return first

        history = engine.history
        values = []
        for j in range(len(ids)):
            # The source panel calls the shared memory first, then the two
            # auxiliary neighbourhoods. Reconstruct its output key order.
            multiview, chemistry, selected = records[3 * j:3 * j + 3]

            def one(pair):
                return support(*pair, history.pos, history.neg, ids[j:j + 1])

            values.append(dict(chem=one(chemistry), select=one(selected), multiview=one(multiview)))
        return gather(values)

    return run


@contextmanager
def repeated(session):
    """Share identical molecular, assay and dose calls inside a single request.

    The chronological and historical forecasts use the same eight-molecule
    tiles. Each caller receives a private copy. All downstream calibrations,
    orderings and eligibility decisions still execute independently.
    """
    from aigis.phase15.molecular import dose
    from .fast_receiver_dose import shared_votes
    import panel_support20

    service = session.app.service

    def memoize(function, key, limit):
        cache = OrderedDict()

        def call(*args, **kwargs):
            k = key(*args, **kwargs)
            if k in cache:
                return _copy(cache[k])
            out = function(*args, **kwargs)
            if len(cache) >= limit:
                cache.popitem(last=False)
            cache[k] = _copy(out)
            return out
        return call

    def fingerprint(packed, native):
        return _key(packed), _key(native)

    def lane_key(self, packed, pair, variant):
        return self, variant, _key(packed), _key(pair)

    with ExitStack() as scope:
        scope.enter_context(_programme(service.model))
        scope.enter_context(_patch(panel_support20, "request_votes", _votes(panel_support20.request_votes)))
        scope.enter_context(_patch(dose._Lane, "votes", shared_votes(dose._Lane.votes, {})))
        for owner, name, key, limit in (
            (service, "chemistry", fingerprint, 20),
            (service, "activations", fingerprint, 22),
            (service.model, "molecular", fingerprint, 64),
            (dose._Lane, "votes", lane_key, 48)
        ):
            source = getattr(owner, name)
            scope.enter_context(_patch(owner, name, memoize(source, key, limit)))
        yield
