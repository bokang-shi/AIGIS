"""Bounded overlap of the first immutable vector tile with independent CPU work."""
from __future__ import annotations

from time import perf_counter


class VectorTile:
    def __init__(self, model, gpu, timings, compute):
        self.model, self.gpu = model, gpu
        self.timings, self.compute = timings, compute
        self.pending = None
        self.cached = {}

    def start(self, executor, ctx, graph, text):
        if self.gpu is None or self.gpu.kernel is None:
            return
        from acquisition_tile20 import OFFER
        n = min(OFFER, len(graph))
        if not n or OFFER != 32:
            return
        packed = ctx.batch.fp[:n].copy()
        self.pending = executor.submit(self._read, packed, graph[:n], text[:n])

    def _read(self, packed, graph, text):
        import torch
        start = perf_counter()
        results = {}
        with torch.inference_mode():
            # Keep the exact row-isolated encoder and its signed padding.
            rows = [slice(j, j + 1) for j in range(len(packed))]
            vectors = [self.model.encode(packed[sl], graph[sl], text[sl]) for sl in rows]
            for i, name in ((1, "learn"), (0, "graph")):
                matrix = self.model.library[name]
                q = torch.cat([v[i] for v in vectors])
                values = self.compute(q, matrix, gpu=self.gpu)
                results[id(matrix)] = (matrix, q, values)
        return perf_counter() - start, results

    def take(self, query, matrix):
        import torch
        if self.pending is not None:
            start = perf_counter()
            elapsed, self.cached = self.pending.result()
            self.pending = None
            clock = self.timings
            clock["finite_prefetch"] = clock.get("finite_prefetch", 0.) + elapsed
            clock["finite_wait"] = clock.get("finite_wait", 0.) + perf_counter() - start
        hit = self.cached.pop(id(matrix), None)
        if hit is not None:
            expected, q, values = hit
            # The original model still produces each live query. Use the
            # speculative scan only if its inputs match down to the sign bits.
            if (matrix is expected and q.dtype == query.dtype and q.shape == query.shape
                    and torch.equal(q.view(torch.uint8), query.view(torch.uint8))):
                return values
            self.timings["finite_replays"] = self.timings.get("finite_replays", 0) + 1
        return self.compute(query, matrix, gpu=self.gpu)

    def reset(self):
        self.pending = None
        self.cached.clear()
