"""Share identical trained objects and repeated panel calculations in a CPU worker.

The two calibrated panels retain separate adjusters, candidate sets, fitted
trees and downstream evidence. Only matching source assets and identical
inputs can reuse a computation. Request-local state is released on every exit.
"""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter


@contextmanager
def _patch(owner, name, value):
    prior = vars(owner).get(name)
    had = name in vars(owner)
    setattr(owner, name, value)
    try:
        yield
    finally:
        if had:
            setattr(owner, name, prior)
        else:
            delattr(owner, name)


def _identity(path):
    stat = Path(path).stat()
    if stat.st_ino:
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns
    return str(Path(path).resolve()), stat.st_size, stat.st_mtime_ns


def _check_transfer(index, development, library):
    """Repeat the second panel's fold, training population and fingerprint guards."""
    import torch
    from aigis.phase17.memory import sha256
    index = Path(index)
    meta = json.loads(index.read_bytes())
    learner = index.parent / meta["learner"]["file"]
    settings = json.loads((learner.parent / "settings.json").read_bytes())
    fold = meta["excluded"]
    if (settings["fold"] != fold
            or settings["inputs"][str(fold + 6)]["panel"] != sha256(development)
            or meta["models"]["attention"][0]["pair"] is not None):
        raise ValueError("Unmatched secondary training panel.")
    adjusted = meta["models"].get("adjust", [])
    if adjusted:
        checkpoint = torch.load(index.parent / adjusted[0]["file"],
                                weights_only=True, map_location="cpu", mmap=True)
        expected = checkpoint["manifest"]["bank"].get("fingerprints")
        if expected and expected[0] != sha256(library):
            raise ValueError("Unmatched measured fingerprint library.")


@contextmanager
def shared_models(history=None, warm=None):
    """Construct both original stacks, sharing only file-identical CPU readers."""
    import numpy as np
    from aigis.phase15._stack import rapid
    from aigis.phase17 import ensemble, memory

    networks = {}
    transfers = {}
    pack = rapid.pack

    def skip_transpose(a, mask=None, layout=None):
        # The signed Packed reader consumes measured and broad matrices directly.
        # Their old transposed GPU lookup copies (1.7 GiB) would be unreachable.
        if (mask is None and layout is None and isinstance(a, np.memmap)
                and a.shape in ((658360, 5, 256), (743295, 5, 256))):
            return None
        return pack(a, mask=mask, layout=layout)

    from .fast_receiver_compact import frozen_weights

    def load_network(*args, **kwargs):
        with frozen_weights(warm):
            return original_network(*args, **kwargs)

    original_network = ensemble.network
    load_transfer = memory.Transfer.load

    def network(path, device, expected_fold=None, *, protein=None):
        key = (_identity(path), str(device), expected_fold, id(protein))
        if protein is not None or expected_fold is not None:
            return load_network(path, device, expected_fold, protein=protein)
        if key not in networks:
            networks[key] = load_network(path, device, expected_fold, protein=protein)
        return networks[key]

    def transfer(cls, stack, root, index, development, library, *, challenge=None):
        meta = json.loads(Path(index).read_bytes())
        net = stack.models["attention"][0]
        # Both Stack.load calls validate their own weights, history and excluded fold.
        key = (cls, str(Path(root).resolve()), str(stack.device), meta["excluded"],
               meta["history"]["sha256"], net, challenge is not None,
               _identity(development), _identity(library))
        if key not in transfers:
            if history is None:
                original = load_transfer(stack, root, index, development, library,
                                         challenge=challenge)
            else:
                original = history.replay(load_transfer, stack, root, index, development, library,
                                          challenge=challenge)
            transfers[key] = original
            return original
        original = transfers[key]
        _check_transfer(index, development, library)
        np.testing.assert_array_equal(stack.history.fold, original.history.fold)
        np.testing.assert_array_equal(stack.history.fp, original.history.fp)
        # The first panel attaches witness and local experts after construction.
        # The second panel must start without those two experts.
        return replace(original, history=stack.history, challenge=challenge,
                       witness=None, local=None)

    with ExitStack() as scope:
        scope.enter_context(_patch(ensemble, "network", network))
        scope.enter_context(_patch(memory.Transfer, "load", classmethod(transfer)))
        scope.enter_context(_patch(rapid, "pack", skip_transpose))
        yield


def _mapped_file(a):
    import numpy as np
    while isinstance(a, np.ndarray):
        if isinstance(a, np.memmap) and a.filename:
            return _identity(a.filename), a.offset, a.shape, a.strides, a.dtype.str
        a = a.base
    return None


def share_packed(session):
    """One measured search for both panel transfers and the later response vote."""
    import fixed_views20
    owner = fixed_views20.stage(session)
    if owner.library.fast != (None, None):
        raise ValueError("Expected the original packed matrices.")
    owner.library.fast = owner.memory.archive.fast = None
    owner.library.search = owner.memory.archive.search
    anchor = session.fast.anchor
    review = session.engine._refinement
    key = _mapped_file(anchor.packed)
    for stack in (review.primary, review.secondary):
        other = stack.transfer.index
        if (key is None or _mapped_file(other.packed) != key
                or anchor.threads != other.threads or anchor.kernels is not other.kernels):
            raise ValueError("The measured panel libraries differ.")
        stack.transfer = replace(stack.transfer, index=anchor)


@contextmanager
def _watch(obj, attr, clock, name):
    original = getattr(obj, attr)

    def timed(*args, **kwargs):
        start = perf_counter()
        try:
            return original(*args, **kwargs)
        finally:
            clock[name] = clock.get(name, 0.) + perf_counter() - start

    with _patch(obj, attr, timed):
        yield


def _packed_similarity(kernels, original, fp, other, count, ref_count):
    """Use the signed five-view counter; retain the original Dice accumulation."""
    import numpy as np
    if (fp.shape != (5, 256) or other.ndim != 3 or other.shape[1:] != fp.shape
            or fp.dtype != np.uint8 or other.dtype != np.uint8 or not 0 < len(other) <= 1024):
        return original(fp, other, count, ref_count)
    query = np.ascontiguousarray(fp)
    bank = np.ascontiguousarray(other)
    hits = np.empty((5, len(bank)), np.float32)
    kernels.counts(1, len(bank), query.ctypes.data, bank.ctypes.data,
                   None, None, hits.ctypes.data, None, 1)
    overlap = hits.T.copy()
    ratios = overlap / np.maximum(1., count + ref_count - overlap)
    total = np.zeros(ratios.shape[:-1], np.float32)
    for j in range(5):
        ratio = ratios[..., j].astype(np.float64)
        total += 2. * ratio / (1. + ratio)
    return ratios, .2 * total


def _overlapping_process(session, timings, tile=None):
    """Overlap the immutable donor scan with earlier, independent panel work."""
    from concurrent.futures import ThreadPoolExecutor
    import numpy as np
    import torch
    import fixed_views20

    original = session.process
    node = fixed_views20.stage(session)
    search = node.reference

    def process(ctx, *, role):
        if role is not None or torch.get_float32_matmul_precision() != "highest":
            return original(ctx, role=role)
        graph = np.array(ctx.graph, copy=True)
        text = np.array(ctx.text, copy=True)
        with ThreadPoolExecutor(2) as executor:
            prediction = executor.submit(search, graph, text)
            if tile is not None:
                tile.start(executor, ctx, graph, text)

            def consume(g, t, *, progress=None):
                start = perf_counter()
                result = prediction.result()
                timings["donor_wait"] = timings.get("donor_wait", 0.) + perf_counter() - start
                # The signed capture passes these same inputs to the donor reader.
                # If its inputs ever change, perform the exact call on those inputs.
                if (progress is None and g.dtype == graph.dtype and t.dtype == text.dtype
                        and g.shape == graph.shape and t.shape == text.shape
                        and g.tobytes() == graph.tobytes() and t.tobytes() == text.tobytes()):
                    return result
                return search(g, t, progress=progress)

            try:
                with _patch(node, "reference", consume):
                    return original(ctx, role=role)
            finally:
                if tile is not None:
                    tile.reset()

    return process


@contextmanager
def shared_request(session, timings, *, top14=None, gpu=None, overlap=False):
    """A single request, including any consecutive 128-row panel tiles."""
    import numpy as np
    from .fast_receiver_stream import finite_tile, spatial_prepare
    from .fast_receiver_compact import PackedBits
    from aigis.phase15.witness import retrieval
    from aigis.phase17 import slates
    import spatial_role18
    import panel_tiles20
    import acquisition_tile20
    import panel_support20
    import position_memory18
    import series_service18

    anchor = session.fast.anchor
    run = anchor.run
    one = panel_tiles20.one_at_a_time
    last_query = last_result = previous = None
    computed = {}
    memo = {}
    similarities = retrieval.similarities
    search = slates.search
    review = session.engine._refinement
    primary = review.primary.transfer.original
    secondary = review.secondary.transfer.original
    same_history = primary.embeddings[0] is secondary.embeddings[0]

    def packed_similarity(*args):
        return _packed_similarity(anchor.kernels, similarities, *args)

    def panel_search(batch, history):
        if not same_history or (history is not primary.history and history is not secondary.history):
            return search(batch, history)
        # Transfer reuse required identical history-file hashes and a single
        # excluded role. The query's two proposal lists complete the search key.
        key = tuple((a.shape, a.dtype.str, a.tobytes()) for a in (
            batch.fp, batch.broad, batch.general, batch.bank, batch.fold, batch.group))
        if key not in memo:
            memo.clear()
            memo[key] = search(batch, history)
        return tuple(value.take(np.arange(len(batch))) for value in memo[key])

    def measured(query, *, multiplication=True, score=False):
        nonlocal last_query, last_result
        if not multiplication:
            return run(query, multiplication=multiplication, score=score)
        if last_query is None or not np.array_equal(last_query, query):
            last_result = run(query, score=True)
            last_query = query.copy()
        # The response layer masks exact matches in place.
        return tuple(x.copy() for x in (last_result if score else last_result[:2]))

    def joint_panels(call, models, packed, graph, language, eligible, device):
        nonlocal previous
        # Use byte-exact keys so negative zero and different array types stay distinct.
        query = (call, str(device), *((a.dtype.str, a.shape, a.tobytes())
                                   for a in (packed, graph, language, eligible)))
        if previous != query:
            computed.clear()
            previous = query
        keys = {name: (name, tuple(map(id, members))) for name, members in models.items()}
        missing = {name: models[name] for name, key in keys.items() if key not in computed}
        if missing:
            fresh = one(call, missing, packed, graph, language, eligible, device)
            for name, values in fresh.items():
                computed[keys[name]] = values
        return {name: tuple(a.copy() for a in computed[key]) for name, key in keys.items()}

    from .fast_receiver_overlap import VectorTile
    pending = VectorTile(session.capture.excess, gpu, timings, finite_tile)
    with ExitStack() as scope:
        if overlap:
            scope.enter_context(_patch(session, "process", _overlapping_process(session, timings, pending)))
        if top14 is not None:
            from aigis.phase15._stack import nominations
            scope.enter_context(_patch(nominations, "top14", top14))
        scope.enter_context(_patch(PackedBits, "kernel", staticmethod(session.capture.excess.kernel)))
        scope.enter_context(_patch(retrieval, "similarities", packed_similarity))
        scope.enter_context(_patch(slates, "search", panel_search))
        scope.enter_context(_patch(spatial_role18.Geometry, "prepare", spatial_prepare))

        scope.enter_context(_patch(acquisition_tile20, "tile", pending.take))
        scope.enter_context(_patch(panel_tiles20, "one_at_a_time", joint_panels))
        scope.enter_context(_patch(anchor, "run", measured))
        for obj, name, label in (
                (spatial_role18.Geometry, "prepare", "spatial"),
                (slates, "search", "panel_search"),
                (panel_tiles20, "one_at_a_time", "panel_models"),
                (panel_support20, "request_votes", "panel_votes"),
                (anchor, "run", "measured_search"),
                (session.fast.extra, "run", "broad_search"),
                (session.capture.excess, "score", "finite_total"),
                (acquisition_tile20, "tile", "finite_vectors"),
                (position_memory18.Memory, "score", "position_total"),
                (series_service18.TemporalPanel, "construct", "series_features")):
            scope.enter_context(_watch(obj, name, timings, label))
        yield
