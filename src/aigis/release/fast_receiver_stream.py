"""Bounded sequential reads for the two large, immutable comparison banks."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os


def stream(path, offset, sizes):
    """Avoid evicting the resident fitted models during a large one-pass scan."""
    if os.name == "nt" and offset % 64 == 0 and sum(sizes) >= (512 << 20):
        from .fast_receiver_io import reads
        chunks = reads(path, offset, sizes)
        try:
            first = next(chunks)
        except OSError:
            # A file system may not support unbuffered I/O. Commit to the
            # standard reader before exposing a single block to the consumer.
            pass
        else:
            yield first
            yield from chunks
            return
    yield from _buffered(path, offset, sizes)


def _buffered(path, offset, sizes):
    """Overlap sequential input with one block of arithmetic.

    Each view is valid until the consumer advances the iterator. A fixed pair
    of aligned buffers bounds working memory, even for a 10000 MiB bank.
    """
    import numpy as np
    if not sizes or offset < 0 or min(sizes) < 1 or max(sizes) > (128 << 20):
        raise ValueError("Invalid data block.")
    width = max(sizes)
    scratch = []
    for _ in range(2):
        block = np.empty(width + 64, np.uint8)
        start = (-block.ctypes.data) % 64
        scratch.append(block[start:start + width])

    def read(i):
        buf = scratch[i % 2][:sizes[i]]
        position = 0
        while position < len(buf):
            count = handle.readinto(buf[position:])
            if not count:
                raise ValueError("Truncated comparison bank.")
            position += count
        return buf

    with Path(path).open("rb", buffering=0) as handle, ThreadPoolExecutor(1) as pool:
        handle.seek(offset)
        pending = pool.submit(read, 0)
        for i in range(len(sizes)):
            current = pending.result()
            if i + 1 < len(sizes):
                pending = pool.submit(read, i + 1)
            yield current


def finite_tile(query, matrix, *, gpu=None):
    """Same isolated products, binary16 storage and block sizes as acquisition_tile20."""
    import numpy as np
    import torch
    import acquisition_tile20 as source
    n = len(query)
    if (not isinstance(matrix, np.memmap) or matrix.dtype != np.float16
            or not matrix.flags.c_contiguous or matrix.flags.writeable
            or query.ndim != 2 or matrix.ndim != 2 or matrix.shape[1] != query.shape[1]
            or query.device.type != "cpu" or not 0 < n <= source.OFFER
            or matrix.nbytes + matrix.offset != Path(matrix.filename).stat().st_size):
        raise ValueError("Expected the original historical vector bank.")
    try:
        return _products(query, matrix, source.DONORS, gpu)
    except (OSError, RuntimeError):
        # An optional accelerator may run out of memory between tiles. Never
        # mix partial or unverified scores into the issued CPU result.
        if gpu is None or gpu.kernel is None:
            raise
        gpu.disable("replayed_on_cpu")
        return _products(query, matrix, source.DONORS, None)


def _products(query, matrix, rows, gpu):
    import numpy as np
    import torch
    n = len(query)
    scores = torch.empty((n, len(matrix)), dtype=torch.float16)
    q = query.float().contiguous()
    device_query = None if gpu is None or query.dtype != torch.float16 else gpu.begin(q)
    sizes = [min(rows, len(matrix) - lo) * matrix.strides[0] for lo in range(0, len(matrix), rows)]
    for i, chunk in enumerate(stream(matrix.filename, matrix.offset, sizes)):
        sl = slice(i * rows, (i + 1) * rows)
        raw = torch.from_numpy(chunk.view(np.float16).reshape(-1, matrix.shape[1]))
        if device_query is not None and len(raw) == 8192:
            scores[:, sl] = gpu.checked_product(device_query, q, raw)
        else:
            ref = raw.float()
            for j in range(n):
                scores[j:j + 1, sl] = q[j:j + 1] @ ref.T
    return scores


def _spatial_scores(reference, q, similarity):
    """Tile binary64 products with an explicit exact-accumulation bound.

    Each coordinate is an integer multiple of 2**-19. The absolute sum of
    integer products is bounded below 2**53. Every reduction order therefore
    gives the same binary64 value, including the original whole-bank GEMM.
    """
    import numpy as np
    scale = 524288.
    integers = q * scale
    if (not isinstance(reference, np.memmap) or reference.dtype != np.int32
            or not reference.flags.c_contiguous or reference.flags.writeable
            or q.ndim != 2 or q.shape[1] != reference.shape[1]
            or not np.array_equal(integers, np.rint(integers))):
        raise ValueError("Unexpected spatial coordinates.")
    rows = 8192
    sizes = [min(rows, len(reference) - lo) * reference.strides[0]
             for lo in range(0, len(reference), rows)]
    limit = int(np.abs(integers).max()) * q.shape[1]
    scores = np.empty((len(q), len(reference)), dtype=np.float32)
    for i, chunk in enumerate(stream(reference.filename, reference.offset, sizes)):
        block = chunk.view(np.int32).reshape(-1, reference.shape[1])
        if limit * max(-int(block.min()), int(block.max())) >= 2**53:
            raise ValueError("Spatial coordinate sum exceeds exact binary64 range.")
        x = block.astype(np.float64)
        x /= scale
        scores[:, i * rows: (i + 1) * rows] = similarity(q, x)
    return scores


def spatial_prepare(self, z, ids, *, coordinates=None):
    """Original per-view geometry and empirical tails with bounded conversion."""
    import numpy as np
    import spatial_role18 as ref
    w = ref.witness
    n = len(ids)
    ref.require(len(z["status"]) == n and n > 0, "query rows")
    features = ref.features(n, len(w.KEYS))
    keep = np.flatnonzero(z["status"] == 1)
    info = dict(support=self.support, present=z["status"] == 1, physical=ref.physical_view(z),
                context=np.zeros((n, len(w.KEYS), len(w.CUES)), "f"))
    if len(keep):
        if coordinates is None:
            coordinates = self.project(ref.views.subset(z, keep))
        for name in ref.SEARCH:
            col = w.KEYS.index(name)
            ref.require(coordinates[name].shape == (len(keep), w.C), "query coordinate axes")
            for lo in range(0, len(keep), w.STEP):
                sl = slice(lo, lo + w.STEP)
                selected = keep[sl]
                products = _spatial_scores(self.refs[name], coordinates[name][sl], w.similarity)
                values, _, _, ctx = w.resolve(self.accumulate, products, self.records)
                features[selected, :, col] = ref.mapping.project(ids[selected], self.lookup,
                                                                 values.astype("f2"))
                info["context"][selected, col] = ctx
                del values, products
    return info, features
