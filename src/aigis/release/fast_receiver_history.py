"""Optional offline panel projections tied to an existing verified cache.

Use the same private installation, release source and CPU interpreter as
the desktop worker. The original transfer loader still validates the entire
training panel, fold, ranker, model and measured fingerprint matrix.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import mkdtemp

from .fast_receiver_views import _need, _sha, _stat

_TOPOLOGY = (
    "XIX/results/independent/skeleton/service/forests.npz",
    "XIX/results/independent/widereg/service/forests.npz",
    "WORK/phase17/input/development.npz",
)
_DATA = _TOPOLOGY[2]
_MODEL = "WORK/phase17/input/views_6523.pt"
_SCHEMA = "aigis-frozen-history-v1"
_COLUMNS = (640, 2048, 768, 2637, 640, 640, 256)
_N = 13742
_STEP = 384


def _runtime():
    import numpy as np
    import torch
    from aigis.phase17 import memory
    return dict(torch=str(torch.__version__), numpy=np.__version__, platform=sys.platform,
                cpu=torch.backends.cpu.get_cpu_capability(), threads=torch.get_num_threads(),
                layout=sys.byteorder, reader=hashlib.sha256(
                    Path(memory.__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest())


def _seal(*arrays):
    digest = hashlib.sha256()
    for x in arrays:
        digest.update(repr((x.dtype.str, x.shape, x.strides)).encode())
        digest.update(memoryview(x).cast("B"))
    return digest.hexdigest()


def _views(storage):
    import numpy as np
    offset = 0
    for d in _COLUMNS:
        yield np.ndarray((_N, d), np.float32, offset=offset, buffer=storage)
        offset = (offset + _N * d * 4 + 63) // 64 * 64


def _bytes():
    return sum((_N * d * 4 + 63) // 64 * 64 for d in _COLUMNS)


def _write(root, files, target):
    import numpy as np
    from aigis.phase17 import ensemble, memory
    from .fast_receiver_store import _source

    for key in (_MODEL, _DATA):
        _need(_sha(_source(root, files, key)) == files[key]["sha256"], "Different panel source.")
    net = ensemble.network(root / _MODEL, "cpu")
    with np.load(root / _DATA, allow_pickle=False) as data:
        indices = np.flatnonzero(data["fold"] != 0)
        _need(len(indices) == _N, "Unexpected training axis.")
        fp, graph, language = (data[k][indices] for k in ("packed", "graph", "language"))
    tracked = np.memmap(target, mode="w+", shape=(_bytes(),), dtype=np.uint8)
    stack = tuple(_views(tracked))
    partitions = []
    for start in range(0, _N, _STEP):
        sl = slice(start, start + _STEP)
        args = (fp[sl], graph[sl], language[sl])
        partitions.append(_seal(*args))
        output = memory.molecular_views(net, *args, "cpu", extra=True)
        for channel, tensor in zip(stack, output, strict=True):
            x = tensor.numpy()
            _need(x.dtype == np.float32 and x.shape == channel[sl].shape, "Unexpected view width.")
            channel[sl] = x
    tracked.flush()
    return partitions


def install_history(config, cache, cache_sha256):
    """Add a cache generation offline. The original pin remains usable."""
    from .fast_receiver_store import _write_arrays

    config, cache = Path(config).resolve(strict=True), Path(cache).resolve(strict=True)
    _need(_sha(cache / "tables/manifest.json") == cache_sha256, "Different base table manifest.")
    setup = json.loads(config.read_bytes())
    root = Path(setup["assets"]).resolve(strict=True)
    metadata = (config.parent / "verified.json").read_bytes()
    _need(hashlib.sha256(metadata).hexdigest() == setup["verified_sha256"],
          "Unverified private installation.")
    files = json.loads(metadata)["files"]
    if os.name == "nt":
        sys.path.append(str(Path(setup["chemistry_python"]).parents[1] / "Lib/site-packages"))
    import torch
    from threadpoolctl import threadpool_limits
    if (cache / "history").exists():
        raise FileExistsError(cache / "history")
    if shutil.disk_usage(cache).free < 3 << 30:
        raise OSError("Insufficient room for the historical projection archive.")
    folder = Path(mkdtemp(prefix="build-history-", dir=cache))
    try:
        torch.set_num_threads(setup["threads"])
        with threadpool_limits(1, user_api="blas"):
            path = folder / "history.bin"
            chunks = _write(root, files, path)
            _need(path.stat().st_size == _bytes(), "Incomplete historical archive.")
            arrays = folder / "topology.bin"
            sources, pin = _write_arrays(root, files, arrays, archives=_TOPOLOGY)
            _need(_sha(arrays) == pin, "Historical topology mismatch.")
            record = dict(schema=_SCHEMA, tables=cache_sha256, runtime=_runtime(),
                          topology=dict(stat=_stat(arrays), sha256=pin, sources=sources),
                          weights=files[_MODEL]["sha256"], partitions=chunks,
                          stat=_stat(path), sha256=_sha(path))
        manifest = folder / "manifest.json"
        manifest.write_bytes(json.dumps(record, sort_keys=True, separators=(",", ":")).encode())
        result = _sha(manifest)
        folder.rename(cache / "history")
        return result
    finally:
        if folder.exists():
            shutil.rmtree(folder)


class History:
    """Read-only, optional acceleration of the original training-panel projections."""

    def __init__(self, cache, digest, base):
        import numpy as np
        folder = Path(cache) / "history"
        path = folder / "manifest.json"
        _need(folder.is_dir() and not folder.is_symlink() and not path.is_symlink()
              and path.is_file(), "Unexpected cache manifest.")
        encoded = path.read_bytes()
        _need(hashlib.sha256(encoded).hexdigest() == digest, "Unexpected cache manifest.")
        data = self.data = json.loads(encoded)
        _need(data["schema"] == _SCHEMA and data["tables"] == base
              and set(data["topology"]["sources"]) == set(_TOPOLOGY)
              and data["runtime"] == _runtime(), "Different frozen transfer archive.")
        self.stamps = {}

        def read(name, record):
            p = folder / name
            _need(not p.is_symlink(), "Expected an immutable archive file.")
            stat = self.stamps[p] = _stat(p)
            if stat != record["stat"]:
                _need(_sha(p) == record["sha256"], "Changed frozen transfer archive.")
            return np.memmap(p, mode="r", dtype=np.uint8)

        self.topology = read("topology.bin", data["topology"])
        self.history = read("history.bin", data)
        _need(self.history.nbytes == _bytes(), "Unexpected historical archive length.")
        self.arrays = tuple(_views(self.history))

    def check(self):
        for path, stamp in self.stamps.items():
            _need(_stat(path) == stamp, "Transfer archive changed after startup.")

    def replay(self, method, stack, root, index, development, library, *, challenge):
        import torch
        from aigis.phase17 import memory
        from .fast_receiver_shared import _patch

        meta = json.loads(Path(index).read_bytes())
        _need(meta["excluded"] == 0 and challenge is not None and str(stack.device) == "cpu"
              and meta["models"]["attention"][0]["sha256"] == self.data["weights"],
              "Historical retrieval encoder differs from the cache.")
        tensors = tuple(torch.from_numpy(x) for x in self.arrays)
        calls = 0

        def block(net, fp, graph, language, device, *, extra):
            nonlocal calls
            _need(net is stack.models["attention"][0] and extra and str(device) == "cpu"
                  and self.data["partitions"][calls] == _seal(fp, graph, language),
                  "Different training rows or projection inputs.")
            low = calls * _STEP
            calls += 1
            return tuple(v[low:low + len(fp)] for v in tensors)

        with _patch(memory, "molecular_views", block):
            original = method(stack, root, index, development, library, challenge=challenge)
        _need(calls == len(self.data["partitions"]), "Incomplete training replay.")
        original.embeddings = tensors
        return original


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="Verified private specialist setup")
    parser.add_argument("cache", type=Path, help="Existing private cache")
    parser.add_argument("cache_sha256", help="Base cache SHA-256")
    args = parser.parse_args()
    print("cache_sha256=" + install_history(args.config, args.cache, args.cache_sha256), flush=True)
