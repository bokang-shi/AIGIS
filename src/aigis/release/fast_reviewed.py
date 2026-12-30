"""Private accelerators for the checked Windows Reviewed worker.

The legacy model owns its package imports. This module is loaded by filename
after the frozen model is constructed, and never imports a different AIGIS
distribution into that interpreter.
"""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import importlib.util
from pathlib import Path
from time import perf_counter
from types import FunctionType, MethodType, SimpleNamespace

import numpy as np


def _intersections(bank, query):
    """All five exact shared-bit counts with bounded scratch space."""
    n = len(bank)
    if (bank.shape != (n, 5, 256) or bank.dtype != np.uint8
            or query.shape != (5, 256) or query.dtype != np.uint8):
        raise ValueError("Incorrect Reviewed fingerprint layout.")
    values = np.empty((n, 5), dtype="i4")
    q = np.ascontiguousarray(query).view("u8")
    # NumPy 2 exposes packed bit counts. Older chemistry installations have
    # an equivalent byte lookup, useful for portable parity checks.
    count = getattr(np, "bitwise_count", None)
    if count is None:
        lut = np.unpackbits(np.arange(256, dtype="u1")[:, None], axis=1).sum(1, dtype="u1")
    for lo in range(0, n, 2048):
        sl = slice(lo, lo + 2048)
        if count is None:
            counts = lut[bank[sl] & query]
        else:
            counts = count(np.ascontiguousarray(bank[sl]).view("u8") & q)
        values[sl] = counts.sum(2, dtype="i4")
    return values


class _Ligands:
    """One exact molecular search supplies both the original prefix and the full field."""

    def __init__(self, chemistry, surface):
        if (chemistry.fp is not surface.fp or str(chemistry.device) != "cpu"
                or str(surface.dev) != "cpu" or chemistry.pop.shape != (len(chemistry.fp), 5)):
            raise ValueError("The Reviewed readouts require an identical CPU ligand bank.")
        self.fp = chemistry.fp
        self.pop = chemistry.pop.astype("f4", copy=False)
        self.clear()

    def clear(self):
        self._scores = {}
        self.scans = self.shared = 0

    def similarities(self, query):
        if query.dtype != np.uint8 or query.shape != (5, 256):
            raise ValueError("Expected five packed molecular fingerprints.")
        key = query.tobytes()
        if key not in self._scores:
            common = _intersections(self.fp, query).astype("f4")
            count = np.unpackbits(query, axis=1).sum(1, dtype="i4").astype("f4")
            # Bound the working set. Each full field is about 4.6 MiB.
            if len(self._scores) >= 24:
                del self._scores[next(iter(self._scores))]
            self._scores[key] = common / (count + self.pop - common).clip(1)
            self.scans += 1
        else:
            self.shared += 1
        return self._scores[key]

    def prefix(self, query):
        import torch

        if query.shape != (1, 5, 256) or query.dtype != np.uint8:
            raise ValueError("Expected one Reviewed molecular query.")
        with torch.inference_mode():
            sim = torch.from_numpy(self.similarities(query[0]))
            total = sim[:, 0].clone()
            for j in range(1, 5):
                total.add_(sim[:, j])
            # topk(192) is intentional. The 128-wide prefix inherits the
            # original CPU tie ordering and the original two half casts.
            value, idx = (total * .20).topk(192)
            order = idx[:128].numpy()
            v = sim[idx[:128]].numpy().astype("f2").astype("f4")
            near = (.45 * v[:, 0] + .30 * v.max(1) + .25 * v.mean(1)).astype("f2")
            return dict(index=order[None, :].astype("i4"),
                        sim=value[:128].numpy()[None, :].astype("f2"), focus=near[None, :])

    def jaccard(self, packed):
        import torch

        values = np.empty((5, len(packed), len(self.fp)), "f4")
        for i, row in enumerate(packed):
            values[:, i] = self.similarities(row).T
        return torch.from_numpy(values)


def _bound(function, **names):
    """Use private bindings for a checked function, without editing its module."""
    owner = getattr(function, "__self__", None)
    fn = function.__func__ if owner is not None else function
    if not names.keys() <= fn.__globals__.keys():
        raise ValueError("Unexpected Reviewed inference bindings.")
    copied = FunctionType(fn.__code__, dict(fn.__globals__, **names), fn.__name__,
                          fn.__defaults__, fn.__closure__)
    copied.__kwdefaults__ = fn.__kwdefaults__
    return copied if owner is None else MethodType(copied, owner)


class _Graph:
    """Skip exact zeros in the checked CPU half-precision graph product.

    The Windows Torch 2.9.1 CPU half kernel accumulates four strided lanes
    in float before its final half cast. Preserve the original donor order
    *within* each lane, the order of the four sums and the final half
    cast. Ordinary ascending compaction can change the result at half ties.
    No graph edges are pruned. Unknown kernels use the original dense call.
    """

    def __init__(self, edges):
        import torch

        self.edges = edges
        self.torch = torch
        self.active = (torch.__version__.split("+")[0] == "2.9.1"
                       and torch.backends.cpu.get_cpu_capability() == "AVX512"
                       and edges.device.type == "cpu" and edges.dtype == torch.float16
                       and tuple(edges.shape) == (8, 1593, 18836) and edges.is_contiguous())
        if self.active:
            # A skipped 0 * NaN must never turn into a valid result.
            for block in edges.view(-1).split(1 << 21):
                if not torch.isfinite(block).all():
                    raise ValueError("Non-finite Reviewed receptor relation.")
            self.active = self._check()

    def _check(self):
        torch = self.torch
        rng = torch.Generator().manual_seed(8031621)
        test = torch.randn((2, 1593, 1024), generator=rng).half()
        ix = torch.rand((7, 1593), generator=rng).argsort(1)[:, :64]
        weight = torch.zeros(2, 7, 1593)
        weight.scatter_(2, ix[None].expand(2, -1, -1), torch.randn((2, 7, 64), generator=rng))
        weight = weight.half()
        return torch.equal(torch.bmm(weight, test), self.product(weight, test))

    def product(self, weights, edges):
        torch = self.torch
        out = torch.empty((len(edges), weights.shape[1], edges.shape[2]), dtype=edges.dtype)
        lanes = torch.empty((4, len(edges), edges.shape[2]), dtype=torch.float32)
        for i in range(weights.shape[1]):
            lane = lanes.zero_()
            row = weights[:, i, :].float().unsqueeze(-1)
            # Products of two binary16 values are exact in binary32.
            # Keep channels vectorized, skipping only donors with zero
            # weight on every channel of this particular molecular row.
            for j in np.flatnonzero(row.numpy().any(axis=(0, 2))).tolist():
                lane[j % 4].addcmul_(row[:, j], edges[:, j].float())
            out[:, i] = (lane[0] + lane[1] + lane[2] + lane[3]).half()
        return out

    def bind(self, votes):
        from torch.overrides import TorchFunctionMode

        graph = self
        torch = self.torch

        class Products(TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                if (func is torch.bmm and len(args) == 2 and args[1] is graph.edges and not kwargs
                        and args[0].dtype == torch.float16 and args[0].is_contiguous()
                        and 1 <= args[0].shape[1] <= 16):
                    return graph.product(*args)
                return func(*args, **(kwargs or {}))

        def compute(*args, **kwargs):
            with Products():
                return votes(*args, **kwargs)

        return compute if self.active else votes


class _FingerprintIndex:
    """Exact 2,048-bit duplicate checks. Digest collisions are resolved bytewise."""

    def __init__(self, bank, subset=None):
        self.bank = bank
        self.rows = []
        for k in range(5):
            source = bank[:, k] if subset is None else bank[subset, k]
            keys = self._keys(source)
            order = np.argsort(keys)
            if subset is None:
                positions = order
            elif subset.dtype == np.bool_:
                positions = np.flatnonzero(subset)[order]
            else:
                positions = subset[order]
            self.rows.append((keys[order], positions))

    @staticmethod
    def _keys(channel):
        words = np.ascontiguousarray(channel).view("u8")
        return np.bitwise_xor.reduce(words, axis=1)

    def flags(self, packed):
        out = np.zeros((len(packed), 5), dtype=bool)
        for k, (keys, positions) in enumerate(self.rows):
            row = packed[:, k]
            q = self._keys(row)
            start, stop = keys.searchsorted(q), keys.searchsorted(q, side="right")
            for i in np.flatnonzero(row.any(1) & (stop != start)):
                ix = positions[start[i]:stop[i]]
                out[i, k] = np.any(np.all(row[i] == self.bank[ix, k], axis=1))
        return out


class _Spatial:
    """Use the installed 16-row spatial kernel without repeated copies of each row.

    Both heads normalize by row. Each original method already pads the last
    block to 16 independently of library size. Changing the matrix shape can
    change float32 results, so keep the entire method and its native shape.
    """

    def __init__(self, source):
        self.featurize = source.spatial.featurize
        self.heads = (source.spatial.score, source.projected.score)
        self.answers = {}
        self.active = None
        source.spatial.score = self._head(0)
        source.projected.score = self._head(1)

    @staticmethod
    def _key(bits, physical):
        return bits.tobytes(), physical.tobytes()

    def _head(self, index):
        def score(bits, physical):
            if self.answers and bits.shape == (1, 5, 256) and physical.shape == (1, 32):
                found = self.answers.get(self._key(bits, physical))
                if found is not None:
                    return found[index].copy()
            return self.heads[index](bits, physical)

        return score

    def _prepare(self, smiles):
        if self.active is False or len(smiles) < 2:
            return
        for start in range(0, len(smiles), 16):
            block = smiles[start:start + 16]
            if len(block) == 1:
                break
            bits, physical, _ = self.featurize(block, proximity=False)
            fields = [head(bits, physical) for head in self.heads]
            if self.active is None:
                self.active = all(np.array_equal(head(bits[-1:], physical[-1:]), field[-1:])
                                  for head, field in zip(self.heads, fields, strict=True))
                if not self.active:
                    return
            for i in range(len(block)):
                key = self._key(bits[i], physical[i])
                self.answers[key] = tuple(field[i:i+1] for field in fields)

    def bind(self, library):
        def run(items):
            rows = list(items)
            try:
                self._prepare([smiles for _, smiles in rows])
                return library(rows)
            finally:
                self.answers.clear()

        return run


def _share_receiver(prepare):
    """Three checked heads call the same receptor model for one molecular row."""
    last = None
    value = None

    def run(raw):
        nonlocal last, value
        matrix = np.asarray(raw)
        key = matrix.shape, matrix.strides, matrix.dtype.str, sha256(matrix.tobytes()).digest()
        if key != last:
            value = prepare(raw)
            last = key
        # Downstream evidence heads may normalize their own copies.
        return deepcopy(value)

    def clear():
        nonlocal last, value
        last = value = None

    run.clear = clear
    return run


def _share_metric(predict, library):
    """Share an identical full molecular dot product between the specialist and field heads."""
    import torch
    from torch.overrides import TorchFunctionMode

    reference = library.T

    class Metric(TorchFunctionMode):
        key = scores = None

        def __torch_function__(self, func, types, args=(), kwargs=None):
            if (func in (torch.Tensor.matmul, torch.matmul) and len(args) == 2 and not kwargs
                    and args[1].shape == reference.shape and args[1].dtype == reference.dtype
                    and args[1].stride() == reference.stride() and args[1].data_ptr() == reference.data_ptr()
                    and args[0].shape == (1, reference.shape[0]) and args[0].dtype == reference.dtype):
                key = args[0].stride(), args[0].numpy().tobytes()
                if key != self.key:
                    self.scores = func(*args)
                    self.key = key
                return self.scores.clone()
            return func(*args, **(kwargs or {}))

    def run(*args, **kwargs):
        with Metric():
            return predict(*args, **kwargs)

    return run


def _single_projections(project, *, series=False):
    """Avoid multiplying 191 padding rows per field when scoring one molecule.

    Only the original fixed six-field, 192-slot workspace uses the compact
    product. Keep each complete donor row, all 384 recipient columns, and
    the alignment module's checks, centering, feature assembly and control.
    Verify the first real projection against the installed BLAS.
    """
    class Padded(np.ndarray):
        def __matmul__(self, right):
            matrix = np.asarray(self)
            if (series and matrix.shape == (192, 704) and right.shape == (704, 20392)
                    and matrix.dtype == np.float32 and right.dtype == np.float32):
                # A second padded row keeps the matrix-product kernel. A
                # one-row vector product changes the accumulation order.
                scores = np.zeros((192, 20392), dtype=np.float32)
                scores[:2] = matrix[:2] @ right
                return scores
            if (matrix.shape != (6 * 192, 1590) or right.shape != (1590, 384)
                    or matrix.dtype != np.float32 or right.dtype != np.float32):
                return matrix @ right
            scores = np.zeros((6 * 192, 384), dtype=np.float32)
            scores[::192] = np.ascontiguousarray(matrix[::192]) @ right
            return scores

    class Arrays:
        def __getattr__(self, name):
            return getattr(np, name)

        def zeros(self, shape, *args, **kwargs):
            values = np.zeros(shape, *args, **kwargs)
            shape = (192, 704) if series else (6, 192, 1590)
            return values.view(Padded) if values.shape == shape else values

    compact = _bound(project, np=Arrays())
    verified = None

    def score(raw, *args):
        nonlocal verified
        if verified is False or len(raw if series else raw[0]) != 1:
            return project(raw, *args)
        result = compact(raw, *args)
        if verified is None:
            original = project(raw, *args)
            verified = np.array_equal(result, original)
            return original
        return result

    return score


def _static_series_weights(panel):
    """The vocabulary and document frequencies are fixed for this installation."""
    namespace = panel.construct.__func__.__globals__
    observe, normalize, n = namespace["observe"], namespace["fn"].norm, namespace["N"]
    tables = {}
    for name, ref in panel.terms.items():
        df = ref["df"]
        weights = (np.minimum(10., np.log((n + 1.) / (df + .5))) ** 1.12).astype("f")
        use = df >= 3 if name != "core" else None
        coef = (np.log((n + 1.) / (df[use] + .5)).clip(0., 10.).astype("f")
                if use is not None else None)
        tables[name] = weights, use, coef

    def views(raw, ref, j, name):
        if ref is not panel.terms[name]:
            raise ValueError("Changed temporal vocabulary.")
        matrix, coverage = observe(raw, name, j, ref)
        weights, use, coef = tables[name]
        query = matrix.astype("f")
        query.data = (1. + .25 * np.log(query.data)) * weights[query.indices]
        query.eliminate_zeros()
        query.sort_indices()
        profile = None
        if use is not None:
            x = matrix[:, use].astype("f")
            x.data = (1. + .25 * np.log(x.data)) * coef[x.indices]
            frac = (np.diff(x.indptr) / coverage.clip(1)).astype("f")
            profile = normalize(x), ref["marginal"], frac
        return query, profile

    return _bound(panel.construct, views=views)


class _PackedUpdate:
    """Use the dated update's integer bit intersections without expanding to fp64.

    For the frozen all-row, real-label production path, reproduce the exact
    target and label grouping. Leave all subsequent reductions, thresholds,
    nomination and sorting with the checked kernel18 module.
    """

    def __init__(self, pack):
        import torch

        self.pack = pack
        self.fp = pack["packed"]
        targets, groups = np.unique(pack["targets"], return_inverse=True)
        groups = groups.ravel()
        idx = pack["reference"]
        if (not (pack["assignment"] == 0).all() or len(targets) != 214
                or idx.min() < 0 or idx.max() >= len(self.fp)):
            raise ValueError("Unexpected Reviewed update roster.")

        def long(arr):
            return torch.as_tensor(arr, dtype=torch.long)

        def counts(rows):
            return torch.as_tensor(np.bincount(rows, minlength=len(targets)), dtype=torch.float64)

        def select(mask):
            return long(np.flatnonzero(mask)), counts(groups[mask])

        self.bank = SimpleNamespace(
            group=long(groups), row=long(idx), ids=long(targets), count=counts(groups),
            labels=[select(pack["labels"] > 0), select(pack["labels"] < 0)],
            backend="cpu", n=len(targets),
        )
        lut = np.unpackbits(np.arange(256, dtype="u1")[:, None], axis=1).sum(1, dtype="u1")
        self.population = torch.from_numpy(lut[self.fp].sum(2, dtype="i4").astype("f4"))

    def prepare(self, pack, fold, backend):
        if pack is not self.pack or fold != -1 or backend != "cpu":
            raise ValueError("Reviewed update is pinned to its full CPU evidence bank.")
        return self.bank

    def kernels(self, features, bank):
        if bank is not self.bank:
            raise ValueError("Mismatched Reviewed update bank.")
        return _mixture(features, self.fp, self.population)

    def attach(self, adapter):
        kernel = adapter.apply.__func__.__globals__["kernel18"]
        run = _bound(kernel.apply, prepare=self.prepare, kernels=self.kernels)

        def apply(*args, **kwargs):
            if kwargs.get("modes") != ("real",):
                raise ValueError("Only real-label Reviewed inference is supported.")
            return run(*args, **kwargs)

        adapter.apply = _bound(adapter.apply, kernel18=SimpleNamespace(apply=apply))


def _alias_checks(worker):
    screen, service = worker.adapter.screen, worker.service
    recent = _FingerprintIndex(screen["packed"])
    earlier = _FingerprintIndex(service.sources["earlier"], service.catalog["earlier_all"])
    aliases = screen["aliases"]

    def collision(packed, keys, neutral, evidence):
        if evidence is not screen:
            raise ValueError("Unexpected Reviewed collision screen.")
        raw = np.isin(keys, aliases) | np.isin(neutral, aliases)
        return np.column_stack((raw, recent.flags(packed)))

    backend = worker.backend
    worker.backend = SimpleNamespace(
        rank=_bound(backend.rank, collision=collision), live=backend.live,
        SIGNED=backend.SIGNED, PACK=backend.PACK,
    )
    service.aliases = lambda packed: earlier.flags(packed).any(1)


def _mixture(features, fp, population):
    """Exact integer intersections followed by the original five-weight reduction."""
    import torch

    count = torch.from_numpy(np.unpackbits(features, axis=2).sum(2, dtype="i4").astype("f4"))
    common = torch.from_numpy(np.stack([_intersections(fp, row) for row in features])).float()
    for k, weight in enumerate((.36, .18, .18, .14, .14)):
        shared = common[:, :, k]
        den = count[:, k, None] + population[:, k] - shared
        value = shared / den.clamp_min(1)
        if k == 0:
            radius = maximum = value
            filt = weight * value
        else:
            maximum = torch.maximum(maximum, value)
            filt.add_(value, alpha=weight)
    if not torch.isfinite(filt).all():
        raise ValueError("Invalid Reviewed update similarity.")
    return filt, radius, maximum


def _response_surface(service, parent):
    """Keep the complete historical surface and Joint Prediction cache, in packed form."""
    import torch

    lut = np.unpackbits(np.arange(256, dtype="u1")[:, None], axis=1).sum(1, dtype="u1")

    def project(queries, fp):
        population = torch.from_numpy(lut[fp].sum(2, dtype="i4").astype("f4"))
        return _mixture(queries, fp, population)[0]

    raw = SimpleNamespace(catalog=service.catalog, sources=service.sources,
                          backend=service.backend, bits=lambda rows: rows)
    calculate = _bound(parent.surface.__wrapped__, project=project)

    @torch.inference_mode()
    def surface(packed, targets, bank):
        result = calculate(raw, packed, targets, bank)
        if bank == "earlier":
            service.cache = {}
        service.cache[bank] = result
        return result

    return surface


def _response(paths):
    from research.phase20.response import MixedResponseScorer

    path = Path(__file__).with_name("fast_panel_response.py")
    spec = importlib.util.spec_from_file_location("_aigis_desktop_response", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    scorer = MixedResponseScorer(**paths)
    module._prepare(scorer)
    return scorer


class ReviewedEngine:
    """Accelerate one private serial worker, bound to a single verified installation."""

    def __init__(self, batch, worker):
        self.batch = batch
        self.worker = worker
        self.timings = {}
        self._input = None
        self._memo = {}
        self._output = None
        service = worker.app.parent.service
        model = service.direct.library.model
        chemistry = model.base.calibrated.chem
        surface = model.ranking.surface
        ligands = self.ligands = _Ligands(chemistry, surface)
        if service.reference.fp is not ligands.fp:
            raise ValueError("The Reviewed reference bank must match the ranking bank.")
        chemistry.search = ligands.prefix
        surface.jaccard = service.reference.jaccard = ligands.jaccard
        receiver = model.base.calibrated.model
        receiver.prepare = self.receiver = _share_receiver(receiver.prepare)
        library = _share_metric(worker.app.library, model.parent.specialist.library)
        self.spatial = _Spatial(model.parent.bio.sources)
        library = self.spatial.bind(library)
        geo = model.alignment.geo
        geo.project = _single_projections(geo.project)
        series = model.alignment.series
        series.raw = _single_projections(series.raw, series=True)
        model.temporal.construct = _static_series_weights(model.temporal)
        self.graph = _Graph(service.study.g.edges)
        service.study.votes = self._stage("graph", self.graph.bind(service.study.votes))
        worker.service.surface = _response_surface(worker.service, worker.backend.response.Response)
        _alias_checks(worker)
        _PackedUpdate(worker.adapter.db).attach(worker.adapter)
        if worker.engine is not None:
            # Joint Prediction has its own dated labels. Never reuse the
            # Independent Prediction adapter or its signed labels here.
            other = worker.engine.adapter
            _PackedUpdate(other.db).attach(other)
            worker.engine.apply = self._stage("joint", worker.engine.apply, reuse=True)
        worker.app.library = self._stage("library", library, reuse=True)
        worker.app.forecast = self._stage("forecast", worker.app.forecast, reuse=True)
        worker.adapter.apply = self._stage("update", worker.adapter.apply, reuse=True)
        independent = self._stage("residual", worker.service.rerank, reuse=True)
        peers = self._stage("residual", worker.service.rerank)

        def residual(*args, **kwargs):
            # The Joint engine consumes signed surfaces from service.cache,
            # which the batch worker empties after every request. Recompute
            # them on fresh Joint graphs even if independent results exist.
            return (peers if self._joint else independent)(*args, **kwargs)

        worker.service.rerank = residual

    def _stage(self, name, function, *, reuse=False):
        def call(*args, **kwargs):
            start = perf_counter()
            if reuse and name in self._memo:
                value = self._memo[name]
            else:
                value = function(*args, **kwargs)
                if reuse:
                    self._memo[name] = value
            self.timings[name] = self.timings.get(name, 0.) + perf_counter() - start
            return value

        return call

    def compute(self, request):
        # All reused stages precede route selection. The complete ordered
        # library, including row IDs, is part of the key for either strategy.
        start = perf_counter()
        self.timings = {}
        self._joint = request.mode == self.batch.JOINT
        key = sha256(request.tsv()).digest()
        if key != self._input:
            self._memo.clear()
            self._input = key
            self._output = None
        if self._output is not None and self._output[0] == request.raw_sha256:
            self.timings["repeat"] = perf_counter() - start
            return self._output[1]
        try:
            if request.response and self.worker.annotator is None:
                self.worker.annotator = _response(self.worker.paths)
                self.timings["response_setup"] = perf_counter() - start
            result = self.batch.compute(self.worker, request)
            self._output = request.raw_sha256, result
            self.timings["compute"] = perf_counter() - start
            return result
        except Exception:
            self._memo.clear()
            self._output = None
            raise
        finally:
            self.ligands.clear()
            self.receiver.clear()
