"""Keep immutable CPU weights and historical fingerprints compact."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from pathlib import Path
import sys
import tempfile
import warnings

from .fast_receiver_shared import _patch
from .fast_receiver_views import _stat


class PackedBits:
    """Exact binary inner products in the historical OtherStudies reader."""
    def __init__(self, packed):
        import numpy as np
        self.rows = np.ascontiguousarray(packed)
        self.count = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1, dtype="u1")

    def sum(self, dim):
        import torch
        if dim != 1:
            raise ValueError("Unexpected binary support axis.")
        return torch.from_numpy(self.count[self.rows].sum(1, dtype="f"))

    @property
    def T(self):
        return self

    def __rmatmul__(self, q):
        import numpy as np
        import torch
        raw = q.numpy()
        if raw.shape != (1, 2048) or not ((raw == 0) | (raw == 1)).all():
            raise ValueError("Expected one binary Morgan query.")
        packed = np.packbits(raw.astype("u1"), axis=1)
        values = np.empty((1, len(self.rows)), np.uint16)
        if self.kernel(1, len(self.rows), 1, packed.ctypes.data, self.rows.ctypes.data,
                       values.ctypes.data):
            raise RuntimeError("Packed fingerprint comparison failed.")
        return torch.from_numpy(values.astype("f"))


@contextmanager
def frozen_weights(warm=None):
    """Read-only storage for immutable mmap'ed state dictionaries on Windows.

    The signed model loader still opens every checkpoint using weights_only.
    Only the backing store of its CPU tensors changes. This context is scoped to
    ensemble.network for existing, evaluation-only networks.
    """
    import numpy as np
    import torch

    def read(file, shared, size):
        if shared or Path(file).stat().st_size != size:
            raise ValueError("Expected private CPU weights.")
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The given NumPy array is not writable.*",
                                    category=UserWarning)
            mapped = np.memmap(file, mode="r", dtype=np.uint8)
            if warm:
                warm(file, mapped)
            return torch.from_numpy(mapped).untyped_storage()

    with _patch(torch.UntypedStorage, "from_file", staticmethod(read)):
        yield


@contextmanager
def authorized_sources(root, verified, work, tables=None):
    """Use the prior installer's hashes only for its unchanged file identities."""
    import contract20
    import raw_finish19
    import fresh_donors20
    import capture_search20
    from aigis.phase17 import memory, stacked

    root = Path(root).resolve(strict=True)

    def adapt(original):
        def digest(path):
            path = Path(path)
            if ".." in path.parts:
                path = path.resolve(strict=True)
            if not path.is_absolute() or not path.is_relative_to(root):
                return original(path)
            key = path.relative_to(root).as_posix()
            item = verified.get(key)
            if item is None or item["stat"][0] < 1 << 20:
                return original(path)
            if path.is_symlink() or _stat(path) != item["stat"]:
                raise ValueError("Historical asset changed during worker startup.")
            return item["sha256"]
        return digest

    def cards(packed):
        if packed.shape != (18324, 5, 256):
            return original_cards(packed)
        return tuple(PackedBits(packed[:, i]) for i in range(5))

    original_fp = capture_search20.fingerprint_bank

    def fingerbank(base):
        return _working_copy(original_fp(base), work)

    original_cards = fresh_donors20.views
    stages = raw_finish19.stages

    def checked_stages(*args, **kwargs):
        with ExitStack() as active:
            for name in ("recognition18", "recognition_search18", "position_memory18",
                         "live_inputs18", "spatial_role18", "series_service18", "bench"):
                module = sys.modules.get(name)
                if module is not None and hasattr(module, "sha"):
                    active.enter_context(_patch(module, "sha", adapt(module.sha)))
            return stages(*args, **kwargs)

    with ExitStack() as scope:
        scope.enter_context(_patch(fresh_donors20, "views", cards))
        scope.enter_context(_patch(capture_search20, "fingerprint_bank", fingerbank))
        scope.enter_context(_patch(raw_finish19, "stages", checked_stages))
        from .fast_receiver_preload import ready
        warm = scope.enter_context(ready(root, verified, work, adapt, tables))
        for owner, name in ((contract20, "sha"), (memory, "sha256"), (stacked, "sha256")):
            scope.enter_context(_patch(owner, name, adapt(getattr(owner, name))))
        yield warm


def _working_copy(values, work, start=0):
    import numpy as np
    # TemporaryFile keeps these arrays out of the Windows pagefile. The OS
    # discards the private working copy when the worker's mappings close.
    with tempfile.TemporaryFile(dir=work) as tmp:
        storage = np.memmap(tmp, dtype=values.dtype, shape=values.shape, mode="w+")
        storage[:start] = 0
        storage[start:] = values[start:]
    return storage


def compact_graphs(session, work):
    """Bound the worker's private commit while keeping contiguous native workspaces."""
    import numpy as np
    import torch
    import fixed_views20

    service = session.app.service
    graph = service.skeleton
    if np.array_equal(graph.fp, service.temporal.fp):
        service.temporal.fp = graph.fp
    else:
        service.temporal.fp = _working_copy(service.temporal.fp, work)

    # Native searches prepend a small writable query tile to the signed
    # historical rows. Clear the prefix before the first request.
    for stage in (graph, graph.w):
        values = stage.buffers["channels"]
        start = len(values) - stage.n
        if start <= 0:
            raise ValueError("Unexpected topology workspace size.")
        stage.buffers["channels"] = _working_copy(values, work, start)

    # These two channels have a second representation in the position stage.
    # Test actual byte equivalence before sharing. The other five channels
    # were projected with different batch shapes and retain their own values.
    refs = fixed_views20.stage(session).memory.refs
    review = session.engine._refinement
    for stack in (review.primary, review.secondary):
        memory = stack.transfer.original
        values = list(memory.embeddings)
        for i, key in ((1, "chem"), (2, "language")):
            a, b = values[i], refs[key]
            if (a.dtype == b.dtype and a.stride() == b.stride()
                    and torch.equal(a.view(torch.uint8), b.view(torch.uint8))):
                values[i] = b
        memory.embeddings = tuple(values)
