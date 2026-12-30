"""Lossless GPU storage of the immutable C, P23 and W donor graph matrices.

The encoder reads float32 rows in the archived 2,048-row blocks, in exactly
the original order. Each 32-word group has a bit mask and a starting offset.
Only literal zero bits are omitted. The CUDA kernel copies integer words into
the output tensor, leaving the original normalisation and projection intact.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import hashlib
import os
from pathlib import Path
import shutil
import sys

import numpy as np


_WIDTH = 2048
_BLOCK = 4096
_FORMAT = "aigis.graph.lossless-words.v1"
_KERNEL = b"""
extern "C" __global__ void unpack_rows(
    const unsigned long long* bases, const unsigned* layout,
    const unsigned* row, unsigned* out) {
    const unsigned i = row[blockIdx.x];
    const unsigned* input = reinterpret_cast<const unsigned*>(bases[i]);
    const unsigned lane = threadIdx.x & 31;
    const unsigned bit = 1u << lane;
    for (unsigned j = threadIdx.x; j < 2048; j += blockDim.x) {
        const unsigned addr = 128 * i + 2 * (j >> 5);
        const unsigned mask = layout[addr];
        const unsigned start = layout[addr + 1];
        const unsigned index = start + __popc(mask & (bit - 1u));
        out[blockIdx.x * 2048 + j] = (mask & bit) ? input[index] : 0u;
    }
}
"""


def _check(status):
    if status:
        raise RuntimeError(f"CUDA graph storage operation failed ({status}).")


def _compile(torch, device, *, source=_KERNEL, options=()):
    # Use only the runtime compiler distributed with this PyTorch installation.
    if sys.platform != "win32":
        raise OSError("The packed graph kernel requires the Windows CUDA installation.")
    folder = Path(torch.__file__).resolve().parent / "lib"
    paths = list(folder.glob("nvrtc64_*_0.dll"))
    if len(paths) != 1:
        raise OSError("No unique torch NVRTC library.")
    compiler = ct.WinDLL(str(paths[0]))
    major, minor = torch.cuda.get_device_capability(device)
    arch = f"--gpu-architecture=sm_{major}{minor}".encode("ascii")
    program = ct.c_void_p()
    flags = [arch, *(s.encode("ascii") if isinstance(s, str) else s for s in options)]
    _check(compiler.nvrtcCreateProgram(ct.byref(program), source, b"aigis.cu", 0, None, None))
    try:
        status = compiler.nvrtcCompileProgram(program, len(flags), (ct.c_char_p * len(flags))(*flags))
        if status:
            size = ct.c_size_t()
            _check(compiler.nvrtcGetProgramLogSize(program, ct.byref(size)))
            message = ct.create_string_buffer(size.value)
            _check(compiler.nvrtcGetProgramLog(program, message))
            raise RuntimeError(f"NVRTC failed ({status}): " + message.value.decode(errors="replace")[:2048])
        size = ct.c_size_t()
        _check(compiler.nvrtcGetCUBINSize(program, ct.byref(size)))
        data = ct.create_string_buffer(size.value)
        _check(compiler.nvrtcGetCUBIN(program, data))
        return data
    finally:
        compiler.nvrtcDestroyProgram(ct.byref(program))


class Kernel:
    """Compile a trusted package kernel and launch on PyTorch's current CUDA stream.

    Tensor arguments contribute their device pointers. Scalar arguments must
    specify their native type explicitly, e.g. ctypes.c_int(32).
    """

    def __init__(self, torch, device, *, source, name, options=()):
        self.torch, self.device = torch, device
        if isinstance(source, str):
            source = source.encode("utf8")
        if isinstance(name, str):
            name = name.encode("ascii")
        torch.cuda.current_stream(device)
        data = _compile(torch, device, source=source, options=options)
        self.driver = ct.WinDLL("nvcuda.dll", winmode=0x800)  # System32
        self.module, self.fn = ct.c_void_p(), ct.c_void_p()
        _check(self.driver.cuModuleLoadData(ct.byref(self.module), data))
        try:
            _check(self.driver.cuModuleGetFunction(ct.byref(self.fn), self.module, name))
        except BaseException:
            self.close()
            raise

    def launch(self, grid, block, *args, shared=0):
        def shape(dims):
            axes = (dims,) if isinstance(dims, int) else tuple(dims)
            if not 1 <= len(axes) <= 3 or any(not 0 < x < 2**31 for x in axes):
                raise ValueError("Invalid CUDA launch dimensions.")
            return (*map(int, axes), *(1,) * (3 - len(axes)))

        if not self.module:
            raise RuntimeError("CUDA kernel has been closed.")
        stream = self.torch.cuda.current_stream(self.device)
        values = []
        for arg in args:
            if self.torch.is_tensor(arg):
                if arg.device != stream.device:
                    raise ValueError("CUDA kernel received a tensor from another device.")
                arg = ct.c_void_p(arg.data_ptr())
            values.append(arg)
        params = (ct.c_void_p * len(args))(*(ct.addressof(v) for v in values))
        _check(self.driver.cuLaunchKernel(
            self.fn, *shape(grid), *shape(block), int(shared), ct.c_void_p(stream.cuda_stream), params, None,
        ))

    def close(self):
        if self.module:
            self.torch.cuda.synchronize(self.device)
            _check(self.driver.cuModuleUnload(self.module))
            self.module = None


class _Unpack(Kernel):
    def __init__(self, torch, device):
        super().__init__(torch, device, source=_KERNEL, name=b"unpack_rows")

    def __call__(self, bases, layout, indices):
        torch = self.torch
        selector = torch.as_tensor(indices, device=self.device)
        out = torch.empty((len(indices), _WIDTH), device=self.device, dtype=torch.float32)
        self.launch(len(indices), 256, bases, layout, selector, out)
        return out


def _sequential(path, expected, source_rows=None, ids=None):
    """Read contiguous runs rather than repeatedly mapping random 8 KiB records."""
    view = np.load(path, mmap_mode="r", allow_pickle=False)
    try:
        if (view.shape != (expected, _WIDTH) or view.dtype != np.float32
                or not view.flags.c_contiguous):
            raise ValueError("Unsupported reference graph layout.")
        offset = view.offset
    finally:
        view._mmap.close()
    if source_rows is not None:
        order = np.argsort(source_rows)
        source_rows = source_rows[order]
        ids = ids[order]
        if source_rows.min() < 0 or source_rows.max() >= expected:
            raise ValueError("Invalid C graph mapping.")
    with Path(path).open("rb") as stream:
        stream.seek(offset)
        for start in range(0, expected, _BLOCK):
            stop = min(expected, start + _BLOCK)
            tile = np.fromfile(stream, dtype="<f4", count=(stop - start) * _WIDTH)
            tile = tile.reshape(stop - start, _WIDTH)
            if source_rows is None:
                yield np.arange(start, stop, dtype="i4"), tile
            else:
                lo, hi = np.searchsorted(source_rows, [start, stop])
                if hi > lo:
                    yield ids[lo:hi], tile[source_rows[lo:hi] - start]


def _patents(assets, mapping, threads):
    """At most 'threads' independent compressed patent tiles are outstanding."""
    lookup = mapping["pat"]
    order = np.argsort(lookup)
    loc = lookup[order]
    split = len(mapping["raw"])

    def load(start):
        lo, hi = np.searchsorted(loc, [start, start + _WIDTH])
        ix = loc[lo:hi] - start
        with np.load(assets.vectors / f"{start:06d}.npz", allow_pickle=False) as z:
            if not np.array_equal(z["index"][ix], loc[lo:hi]):
                raise ValueError("P23 vector crosswalk mismatch.")
            return order[lo:hi] + split, z["graph"][ix]

    with ThreadPoolExecutor(max_workers=threads) as pool:
        queue = deque()
        for start in np.unique(loc // _WIDTH) * _WIDTH:
            queue.append(pool.submit(load, start))
            if len(queue) >= threads:
                yield queue.popleft().result()
        while queue:
            yield queue.popleft().result()


def _source_rows(assets, mapping, w_path, threads):
    def cp():
        path = assets.graph / "encoded/layer6.npy"
        yield from _sequential(path, 309394, mapping["graph"], mapping["cidx"])
        yield from _patents(assets, mapping, min(threads, 6))

    return cp(), _sequential(w_path, 743295)


def _pack(search, source):
    for ids, graph in source:
        layout, words = search.pack_graph(graph)
        yield np.ascontiguousarray(ids, dtype="i4"), layout, words


def build(seal, folder, search):
    """One offline pass, with no CUDA requirement. Keep the index beside the data."""
    from aigis.phase15.molecular.assets import Assets, read
    from research.phase20.interface import encode, write_new
    from .installation import file_sha
    from .local_specialist import stamp

    assets = Assets(seal.root / "WORK/resources")
    mapping = read(assets.mol / "mapping.npz", "raw", "pat", "graph", "cidx")
    path = seal.root / "WORK/phase17/input/graph_cache/w_graph.npy"
    source = _source_rows(assets, mapping, path, min(3, seal.options.get("threads", 4)))
    folder = Path(folder).absolute()
    if shutil.disk_usage(folder.parent).free < 7 * 2**30:
        raise OSError("Allow 7 GiB of free disk for the optional graph cache.")
    folder.mkdir(mode=0o700, exist_ok=False)
    data = folder / "donors.i32"
    sha = hashlib.sha256()
    counts = []
    with data.open("xb") as stream:
        for bank in source:
            blocks = []
            for ids, layout, words in _pack(search, bank):
                blocks.append([len(ids), len(words)])
                for array in (ids, layout, words):
                    view = memoryview(array).cast("B")
                    stream.write(view)
                    sha.update(view)
            counts.append(blocks)
        stream.flush()
        os.fsync(stream.fileno())
    seal.check()
    item = dict(schema=_FORMAT, installation=seal.options["verified_sha256"],
                blocks=counts, stat=stamp(data), sha256=sha.hexdigest())
    manifest = folder / "manifest.json"
    write_new(manifest, encode(item))
    return file_sha(manifest)


class GraphCache:
    """A configured local cache is bound to its original, sealed installation."""

    def __init__(self, seal, path, pin):
        from research.phase20.interface import checked_json
        from .installation import file_sha

        self.folder = Path(path).resolve(strict=True)
        self.path = self.folder / "donors.i32"
        index = self.folder / "manifest.json"
        if index.is_symlink() or file_sha(index) != pin:
            raise ValueError("Mismatched graph cache manifest.")
        item = checked_json(index.read_bytes())
        self.stamp = item["stat"]
        self.blocks = item["blocks"]
        self.pin = pin
        if (item["schema"] != _FORMAT or item["installation"] != seal.options["verified_sha256"]
                or [sum(n for n, _ in bank) for bank in self.blocks] != [481044, 743295]
                or any(not (0 < n <= 16384 and 0 <= m <= n * 2048) for bank in self.blocks for n, m in bank)
                or sum(4 * (129 * n + m) for bank in self.blocks for n, m in bank) != self.stamp[0]):
            raise ValueError("Incorrect graph cache installation or layout.")
        self.check()

    def check(self):
        from .local_specialist import stamp
        if self.path.is_symlink() or stamp(self.path) != self.stamp:
            raise ValueError("Graph cache changed. Rebuild the operator cache.")

    @staticmethod
    def validate(layout, count):
        # Even a corrupted offset must never be passed to a GPU pointer.
        starts = layout[..., 1]
        if starts.min() < 0 or starts.max() > count:
            raise ValueError("Invalid donor offset.")
        for mask, start in layout[(starts > count - 32) & (layout[..., 0] != 0)]:
            if int(start) + (int(mask) & 0xffffffff).bit_count() > count:
                raise ValueError("Donor offset outside tile.")

    def read(self, stream, bank):
        def load(n, count):
            data = np.fromfile(stream, dtype="i4", count=129 * n + count)
            if len(data) != 129 * n + count:
                raise ValueError("Truncated donor block.")
            layout = data[n:129 * n].reshape(n, 64, 2)
            self.validate(layout, count)
            return data[:n], layout, data[129 * n:]

        # Overlap the next contiguous read with this tile's host-to-device copy.
        # Bound the extra host allocation to exactly one physical tile.
        with ThreadPoolExecutor(max_workers=1) as pool:
            order = iter(self.blocks[bank])
            pending = pool.submit(load, *next(order))
            for dims in order:
                tile = pending.result()
                pending = pool.submit(load, *dims)
                yield tile
            yield pending.result()


def _subset(tiles, selected, size, search):
    """Keep complete packed rows only. Never recompute or truncate an embedding."""
    if (not len(selected) or selected.min() < 0 or selected.max() >= size
            or np.any(selected[1:] <= selected[:-1])):
        raise ValueError("Invalid graph selection.")
    wanted = np.zeros(size, bool)
    wanted[selected] = True
    for ids, layout, words in tiles:
        if ids.min() < 0 or ids.max() >= size:
            raise ValueError("Invalid graph tile.")
        pick = np.flatnonzero(wanted[ids])
        if not len(pick):
            continue
        first = layout[:, 0, 1]
        spans = np.diff(np.r_[first, np.int32(len(words))])
        if first[0] != 0 or spans.min() < 0 or spans.max() > _WIDTH:
            raise ValueError("Bad packed row extent.")
        positions = np.r_[np.int64(0), spans[pick].cumsum(dtype=np.int64)]
        starts = first[pick]
        meta = layout[pick]
        meta[..., 1] -= (starts - positions[:-1])[:, None]
        GraphCache.validate(meta, positions[-1])
        kept = search.gather_graph(words, starts, positions)
        yield ids[pick], meta, kept


class _Rows:
    def __init__(self, kernel, count, size, tiles, limit):
        torch, device = kernel.torch, kernel.device
        self.kernel = kernel
        self.lookup = np.full(size, -1, dtype="i4")
        self.layout = torch.empty((count, 64, 2), dtype=torch.int32, device=device)
        bases = np.empty(count, "i8")
        self.chunks = []
        self.nbytes = count * (64 * 8 + 8)
        end = 0
        for ids, meta, words in tiles:
            sl = slice(end, end + len(ids))
            if (end + len(ids) > count or len(ids) != len(meta)
                    or ids.min() < 0 or ids.max() >= size or np.any(self.lookup[ids] >= 0)
                    or np.unique(ids).size != len(ids)):
                raise ValueError("Invalid graph row crosswalk.")
            self.nbytes += words.nbytes
            if self.nbytes > limit:
                raise MemoryError("Insufficient GPU memory for lossless donor storage.")
            chunk = torch.as_tensor(words, device=device)
            self.chunks.append(chunk)  # Own the storage for every address in bases.
            self.layout[sl].copy_(torch.from_numpy(meta))
            bases[sl] = chunk.data_ptr()
            self.lookup[ids] = np.arange(sl.start, sl.stop, dtype="i4")
            end = sl.stop
        if end != count:
            raise ValueError("Incomplete molecular graph storage.")
        self.bases = torch.as_tensor(bases, device=device)

    def take(self, parts):
        for row in parts:
            if not (0 < len(row) <= _WIDTH and row.min() >= 0 and row.max() < len(self.lookup)):
                raise ValueError("Unexpected donor selector.")
            positions = self.lookup[row]
            if positions.min() < 0:
                raise ValueError("Missing donor graph.")
            yield row, self.kernel(self.bases, self.layout, positions)

    def similarities(self, engine, query, parts):
        from aigis.phase15.molecular.engine import normalise

        ids = np.concatenate(parts)
        if ids.min() < 0 or ids.max() >= len(self.lookup):
            raise ValueError("Unexpected donor selector.")
        positions = self.lookup[ids]
        if positions.min() < 0:
            raise ValueError("Missing donor graph.")
        device_rows = engine.as_tensor(positions)
        start = 0
        results = []
        for part in parts:
            stop = start + len(part)
            block = self.kernel(self.bases, self.layout, device_rows[start:stop])
            ref = normalise(block, engine.normalisation["graph"])
            results.append((ref @ query.T) / 1024.0)
            start = stop
        return self.kernel.torch.cat(results).cpu().numpy()[:, 0]


class PackedGraphs:
    """Worker-local immutable bank. No query data, labels or rounded values."""

    def __init__(self, worker, archive, search, limit, cache=None, selection=None):
        mapping = archive.mapping
        assets = archive.owner.assets
        reader = worker.reader
        if reader.stat() != reader.verified:
            raise ValueError("W cache changed.")
        self.kernel = _Unpack(worker.torch, worker.device)
        self.compact = selection is not None

        def load(cp, w):
            count = len(mapping["cidx"]) + len(mapping["pat"])
            size = len(mapping["raw"]) + len(mapping["pat"])
            count_w = size_w = reader.shape[0]
            if selection is not None:
                a, b = selection
                cp = _subset(cp, a, size, search)
                w = _subset(w, b, size_w, search)
                count, count_w = len(a), len(b)
            self.cp = _Rows(self.kernel, count, size, cp, limit)
            self.w = _Rows(self.kernel, count_w, size_w, w, limit - self.cp.nbytes)

        try:
            if cache is None:
                source = _source_rows(assets, mapping, reader.path, worker.config.threads)
                load(*(_pack(search, bank) for bank in source))
            else:
                cache.check()
                with cache.path.open("rb") as stream:
                    load(cache.read(stream, 0), cache.read(stream, 1))
                cache.check()
            self.nbytes = self.cp.nbytes + self.w.nbytes
            self.rows = self.cp, self.w
        except BaseException:
            self.kernel.close()
            raise

    def close(self):
        self.kernel.close()
        self.rows = self.cp = self.w = None
