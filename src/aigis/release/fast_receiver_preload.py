"""Prepare immutable libraries concurrently with the checked desktop model."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import os
import shutil
import subprocess
import sys

from .fast_receiver_shared import _patch
from .fast_receiver_views import _sha, _stat

_POP = ("-O3", "-ffp-contract=off", "-std=c++17", "-fopenmp", "-shared", "-static", "-mpopcnt")
_SHAPE = ("-O3", "-std=c++17", "-fopenmp", "-ffp-contract=off", "-shared", "-static")
_STUDY = ("-O3", "-fopenmp", "-std=c++17", "-shared", "-ffp-contract=off", "-march=native", "-static")
_CLOCK = ("-std=c++17", "-fopenmp", "-march=native", "-O3", "-fPIC", "-shared", "-ffp-contract=off")
_SOURCES = {
    "XIX/releases/bfc06e1d2ff77c9b/independent/tree_retrieve19.cpp": _POP,
    "XIX/releases/bfc06e1d2ff77c9b/independent/skeleton_seek19.cpp": _POP,
    "XIX/releases/bfc06e1d2ff77c9b/independent/tree_match19.cpp": _POP,
    "XIX/releases/2d09b765f7d9dd42/chronology/front19.cpp": _CLOCK,
    "XIX/releases/2d3752026daac012/series/study_sim19.cpp": _STUDY,
    "XVIII/releases/d288c614fc213c51/fixed/spatial_search18.cpp": _SHAPE,
    "XVIII/releases/d288c614fc213c51/fixed/spatial_views18.cpp": _SHAPE,
}


class Compiler:
    """Only the five signed source modules use this worker-local adapter."""

    def __init__(self, root, inventory, folder, pool):
        self.pending = {}
        cc = shutil.which("g++")
        if not cc:
            return
        self.binary = Path(cc).resolve(strict=True)
        for name in sorted(_SOURCES, key=lambda key: _SOURCES[key] not in (_STUDY, _CLOCK)):
            path = root / name
            record = inventory.get(name)
            if not record or path.is_symlink() or _stat(path) != record["stat"]:
                continue
            flags = _SOURCES[name]
            product = folder / (path.stem + ".dll")
            result = pool.submit(self.compile, path, record["sha256"], flags, product)
            self.pending[path] = record, flags, result

    def compile(self, source, digest, flags, output):
        if _sha(source) != digest:
            raise ValueError("Changed private kernel.")
        env = dict(os.environ, TMPDIR=str(output.parent), TMP=str(output.parent),
                   TEMP=str(output.parent), PATH=str(self.binary.parent) + os.pathsep + os.environ["PATH"])
        subprocess.run([str(self.binary), *flags, str(source), "-o", str(output)],
                       check=True, env=env, capture_output=True)
        return output

    def run(self, args, **kw):
        if isinstance(args, list) and len(args) >= 5 and args[-2] == "-o":
            source, target = Path(args[-3]), Path(args[-1])
            key = self.pending.get(source)
            if key is not None:
                record, flags, compiled = key
                command = shutil.which(args[0])
                if (command and Path(command).resolve() == self.binary and tuple(args[1:-3]) == flags
                        and not target.exists() and kw.get("check") is True
                        and _stat(source) == record["stat"]):
                    try:
                        output = compiled.result()
                    except (OSError, subprocess.CalledProcessError):
                        return subprocess.run(args, **kw)
                    with output.open("rb") as src, target.open("xb") as dest:
                        shutil.copyfileobj(src, dest)
                    return subprocess.CompletedProcess(args, 0)
        return subprocess.run(args, **kw)

    def __getattr__(self, key):
        return getattr(subprocess, key)


def _counts(v):
    """Bit counts on unsigned 64-bit words, preserving all original row boundaries."""
    import numpy as np
    if (v.dtype != np.uint8 or v.ndim < 2 or v.shape[-1] % 8 != 0
            or not 0 < v.shape[-1] <= 2048):
        raise ValueError("Unexpected packed support rows.")
    destination = np.empty(v.shape[:-1], dtype=np.int16)
    for i in range(0, len(v), 4096):
        block = np.ascontiguousarray(v[i:i + 4096])
        destination[i:i + 4096] = np.bitwise_count(block.view(np.uint64)).sum(-1, dtype=np.int16)
    return destination


def _count_banks(scope):
    import torch
    import numpy as np
    import capture_ordinal20 as reader
    import capture_search20 as search
    if not hasattr(np, "bitwise_count"):
        return
    source = search.vector_sum

    def vector_sum(packed):
        if packed.shape != (1401655, 256):
            return source(packed)
        return torch.from_numpy(_counts(packed).astype(np.float16))

    def setup(self, resources, packed, ordinal, *, fold=0, threads=6):
        reader.need(fold in (0, 1, 2, 3, None) and 1 <= threads <= 64, "Unsupported role")
        self.threads = threads
        self.fold = fold
        self.fn = reader.build()
        self.reference = np.load(reader.check(Path(packed), reader.MEASURED), mmap_mode="r")
        reader.need(self.reference.shape == (658360, 5, 256) and self.reference.dtype == np.uint8
                     and self.reference.flags.c_contiguous, "Wrong fingerprint register")
        self.size = _counts(self.reference).view(np.uint16)
        self.pointer, self.donor, self.bits, self.stats = reader.relations(
            Path(resources), len(self.reference))
        with np.load(reader.check(Path(ordinal), reader.ORDINAL)) as values:
            self.registry = values["record"]
            self.dose = values["ordinal"]
        reader.need(self.registry.shape == (4, 18) and self.dose.shape == (4, 144),
                     "Incompatible ordinal fit")

    scope.enter_context(_patch(search, "vector_sum", vector_sum))
    scope.enter_context(_patch(reader.Threshold, "__init__", setup))


def _payload(path, record):
    import numpy as np
    if _stat(path) != record["stat"]:
        raise ValueError("Changed historical fingerprints.")
    ref = np.load(path, mmap_mode="r", allow_pickle=False)
    if ref.dtype != np.uint8 or ref.shape[1:] != (5, 256) or not ref.flags.c_contiguous:
        raise ValueError("Unexpected packed archive.")
    return hashlib.sha256(memoryview(ref)).hexdigest(), ref.shape, ref.offset


@contextmanager
def ready(root, verified, work, adapt, tables=None):
    import raw_finish19
    import numpy as np

    with ExitStack() as scope:
        temp = Path(scope.enter_context(TemporaryDirectory(prefix="prepare-", dir=work)))
        pool = scope.enter_context(ThreadPoolExecutor(3))
        compiler = Compiler(root, verified, temp, pool)
        _count_banks(scope)
        payloads = {}
        for name in ("WORK/phase17/input/measured.npy", "WORK/phase17/input/broad.npy"):
            if name in verified:
                entry = verified[name]
                payloads[tuple(entry["stat"])] = pool.submit(_payload, root / name, entry)

        checks = []
        prepared = []

        def verify(mapped, checksum):
            if hashlib.sha256(memoryview(mapped)).hexdigest() != checksum:
                raise ValueError("Mapped fitted asset differs from the installed source.")

        def warm(file, data):
            path = Path(file).resolve(strict=True)
            if path.is_relative_to(root):
                item = verified.get(path.relative_to(root).as_posix())
                if item and item["stat"][0] >= 32 << 20:
                    checks.append(pool.submit(verify, data, item["sha256"]))

        if tables is not None and tables.history is not None:
            history = tables.history
            checks.append(pool.submit(verify, history.history, history.data["sha256"]))
            checks.append(pool.submit(verify, history.topology, history.data["topology"]["sha256"]))

        def bind_compile(modules):
            for key in modules:
                module = sys.modules.get(key)
                if module and getattr(module, "subprocess", None) is subprocess:
                    scope.enter_context(_patch(module, "subprocess", compiler))

        release = raw_finish19.load_release

        def load():
            reader = release()
            prepare = reader.prepare

            def plan():
                result = prepare()
                bind_compile(("skeleton_runtime19", "mine19", "study_service19"))
                graph = sys.modules.get("skeleton_runtime19")
                if graph is not None:
                    scope.enter_context(_patch(graph, "checksum", adapt(graph.checksum)))
                    if hasattr(np, "bitwise_count"):
                        pop = graph.k.pop

                        def support(v):
                            if (v.ndim == 4 and v.dtype == np.uint8 and v.shape[-1] == 256
                                    and len(v) > 256):
                                return _counts(v)
                            return pop(v)

                        scope.enter_context(_patch(graph.k, "pop", support))
                return result

            scope.enter_context(_patch(reader, "prepare", plan))
            return reader

        scope.enter_context(_patch(raw_finish19, "load_release", load))

        stages = raw_finish19.stages

        def start(*args, **kwargs):
            bind_compile(("spatial_search18", "spatial_views18"))
            module = sys.modules.get("live_inputs18")
            if module is not None:
                measured = module.measured_hash

                def fingerprint(data):
                    if (isinstance(data, np.memmap) and data.dtype == np.uint8
                            and not data.flags.writeable and data.flags.c_contiguous):
                        future = payloads.get(tuple(_stat(Path(data.filename))))
                        if future is not None:
                            digest, shape, offset = future.result()
                            if data.shape == shape and data.offset == offset:
                                return digest
                    return measured(data)

                scope.enter_context(_patch(module, "measured_hash", fingerprint))
            position = sys.modules.get("position_memory18")
            if position is not None and hasattr(position.fields, "prototypes"):
                # Use a single consumer so the sparse products and their
                # inputs have the same order and ownership as the source.
                products = scope.enter_context(ThreadPoolExecutor(1))
                original = position.fields.prototypes

                def submit(index, library):
                    destination = {}
                    prepared.append((destination, products.submit(original, index, library)))
                    return destination

                scope.enter_context(_patch(position.fields, "prototypes", submit))
            return stages(*args, **kwargs)

        scope.enter_context(_patch(raw_finish19, "stages", start))
        yield warm
        # Join both groups before any request may observe the resulting session.
        for result in checks:
            result.result()
        for destination, future in prepared:
            destination.update(future.result())


def prefetch(session, *, extra=False):
    """Request only mapped model pages, optionally adding the hot historical banks.

    This advisory hint is scoped to the current process. It never locks pages,
    writes a user query, retains a file mapping or changes the scoring path.
    Return the number of bytes requested, or zero if the hint was unavailable.
    """
    import ctypes
    if not hasattr(ctypes, "WinDLL"):
        return 0

    class Region(ctypes.Structure):
        _fields_ = [("address", ctypes.c_void_p), ("size", ctypes.c_size_t)]

    try:
        win = ctypes.WinDLL("kernel32", use_last_error=True)
        hint = win.PrefetchVirtualMemory
        hint.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(Region), ctypes.c_ulong)
        hint.restype = ctypes.c_int
        win.GetCurrentProcess.restype = ctypes.c_void_p
    except (AttributeError, OSError):
        return 0

    regions = {}
    hold = []

    def tensor(x):
        if x.device.type != "cpu":
            return
        storage = x.untyped_storage()
        if storage.nbytes() >= 512 << 10:
            regions[storage.data_ptr()] = storage.nbytes()
            hold.append(storage)

    review = session.engine._refinement
    for stack in (review.primary, review.secondary):
        for models in stack.models.values():
            for model in models:
                if hasattr(model, "parameters"):
                    for x in model.parameters():
                        tensor(x)
        if extra:
            for x in stack.transfer.original.embeddings:
                tensor(x)
    if extra:
        for bank in (session.fast.anchor, session.fast.extra):
            x = bank.packed
            if x.flags.c_contiguous:
                regions[x.ctypes.data] = x.nbytes
                hold.append(x)
    size = sum(regions.values())
    if not 0 < size <= 5 << 30:
        return 0
    pages = (Region * len(regions))(*(Region(p, n) for p, n in regions.items()))
    return size if hint(win.GetCurrentProcess(), len(pages), pages, 0) else 0
