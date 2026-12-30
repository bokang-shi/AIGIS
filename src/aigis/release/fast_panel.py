"""A resident, calibrated Established panel for the unified prediction worker.

Reuse the release's authenticated target index, probability calculations and
integer reductions. No alternate ranking or identity policy is defined here.
A single ordered molecular panel can be reused across requests in the same
private worker. Admission, Joint propagation, selection, annotation and output
always run against the current request.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import copy
import ctypes
from dataclasses import replace
from hashlib import file_digest, sha256
import os
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
from threading import Lock
from time import perf_counter
from types import SimpleNamespace
from zipfile import ZIP_STORED, ZipFile

import numpy as np

from .installation import INDEX_KERNEL, accelerated_backend, index_backend, repetition_backend
from .fast_panel_cache import _PROFILE, _open, build_cache, compiled_readers, gallery_cache


__all__ = ("FastPanel", "build_cache", "gallery_cache", "indexed_scanner")

_ac = accelerated_backend()
_BUILD = Lock()
_CACHE_BYTES = 96 << 20


def _compile(folder, work, *, additional=()):
    """Build all three checked native entry points into one private library."""
    if sys.platform == "win32":
        if (platform.machine().lower() not in ("amd64", "x86_64")
                or sys.byteorder != "little" or ctypes.sizeof(ctypes.c_void_p) != 8):
            raise RuntimeError("The accelerated panel requires 64-bit x86 Windows.")
        if np.lib.NumpyVersion(np.__version__) >= "2.0.0":
            from numpy._core._multiarray_umath import __cpu_features__
        else:
            from numpy.core._multiarray_umath import __cpu_features__
        if not all(__cpu_features__.get(key) for key in ("AVX2", "POPCNT")):
            raise RuntimeError("The accelerated panel requires AVX2 and POPCNT.")
        compiler = shutil.which("g++")
        if not compiler:
            raise RuntimeError("The accelerated panel requires g++ with C++17 and OpenMP.")
    else:
        compiler = _ac.supported()
    for name, pin in _ac._UPSTREAM.items():
        _ac._check(folder / name, pin)
    for name, pin in _ac._SOURCES.items():
        _ac._check(_ac._RUNTIME / name, pin)
    target = _ac._check(_ac._RUNTIME / "target_index.cpp", INDEX_KERNEL)
    # DLLs remain mapped until the Windows worker exits. The parent owns
    # and removes this scratch tree after the isolated process terminates.
    build = Path(tempfile.mkdtemp(prefix="panel-", dir=work))
    output = build / ("panel.dll" if sys.platform == "win32" else "panel.so")
    args = [compiler, "-std=c++17", "-O3", "-fopenmp", "-fno-fast-math",
            "-ffp-contract=off", "-march=native", "-shared"]
    if sys.platform != "win32":
        args.append("-fPIC")
    subprocess.run([*args, "-I", str(folder), str(target), str(_ac._RUNTIME / "reduction.cpp"),
                    *map(str, additional),
                    "-o", str(output)], cwd=build, check=True, stdin=subprocess.DEVNULL)
    return ctypes.CDLL(str(output))


@contextmanager
def _native(folder, work, bundle=None):
    """Bind one DLL for the stock readers' constructors in a serial worker."""
    lib = bundle.lib if bundle is not None else _compile(folder, work)

    def bind(name, include=None):
        if name == "reduction.cpp" and include is None:
            return lib
        if name in ("scan.cpp", "target_index.cpp") and include == folder:
            return lib
        raise ValueError("Unexpected native panel binding.")

    with _BUILD:
        original = _ac._compile
        try:
            _ac._compile = bind
            yield
        finally:
            _ac._compile = original


def _signature(census):
    """Bind cross-process evidence to the exact implementation and input data."""
    digest = sha256(INDEX_KERNEL.encode("ascii"))
    for pin in (*_ac._UPSTREAM.values(), *_ac._SOURCES.values()):
        digest.update(pin.encode("ascii"))
    for arr in census.arrays:
        digest.update(str((arr.shape, arr.dtype.str)).encode("ascii"))
        digest.update(memoryview(arr).cast("B"))
    return digest.hexdigest()


def _scanner(forecast, work, reduction, *, bundle=None, cache=None, cache_sha256=None):
    indexed = index_backend()
    carrier = forecast.dual.carrier
    folder = Path(sys.modules[type(carrier).__module__].__file__).resolve().parent
    if bundle is None:
        bundle = _open(cache, cache_sha256, folder)
    with _native(folder, work, bundle):
        dot = _ac._Reduction(forecast.threads) if reduction else None
        if dot is not None:
            dot.verify()
        census = _ac._Census(forecast)
        search = indexed._Indexed(census)
    search.verify()
    search.signature = _signature(census)
    return search, dot


def indexed_scanner(forecast, work=None, *, capture=None, cache=None, cache_sha256=None):
    """Use the same validated reader in the projection worker.

    Optional synchronous capture receives (signature, fp, summary, local)
    before the downstream feature builders consume these raw readouts. The
    private parent is responsible for authenticating each packet in transit.
    """
    search, _ = _scanner(forecast, work, False, cache=cache, cache_sha256=cache_sha256)
    if capture is not None:
        compute = search.compute

        def read(fp, threads, *, sample=False):
            summary, local, witness = compute(fp, threads, sample=sample)
            if not sample:
                capture(search.signature, fp, summary, local)
            return summary, local, witness

        search.compute = read
    return search


class _Reuse:
    """One authenticated exchange. Never persist query-dependent reader data."""

    def __init__(self, signature, scans):
        self.rows = {}
        self.hits = 0
        count = 0
        for pin, fp, summary, local in scans:
            n = len(fp)
            count += n
            if (pin != signature or not 1 <= n <= 48 or count > 512
                    or fp.shape != (n, 5, 256) or fp.dtype != np.uint8
                    or summary.shape != (n, 12, 2117, 11) or summary.dtype != np.float32
                    or local.shape != (n, 2117, 3, 15) or local.dtype != np.float32
                    or not np.isfinite(summary).all() or not np.isfinite(local).all()):
                raise ValueError("Incompatible historical scan transfer.")
            for x, a, b in zip(fp, summary, local, strict=True):
                key = x.tobytes()
                if key in self.rows:
                    old_a, old_b = self.rows[key]
                    if not (a.tobytes() == old_a.tobytes() and b.tobytes() == old_b.tobytes()):
                        raise ValueError("Conflicting historical scan results.")
                self.rows[key] = (a, b)

    def read(self, compute, fp, threads, *, sample=False):
        n = len(fp)
        if (sample or fp.shape != (n, 5, 256) or fp.dtype != np.uint8
                or not 1 <= n <= 48 or not 1 <= threads <= 8):
            return compute(fp, threads, sample=sample)
        hits = [self.rows.get(x.tobytes()) for x in fp]
        missing = [i for i, row in enumerate(hits) if row is None]
        if len(missing) == n:
            return compute(fp, threads)
        summary = np.empty((n, 12, 2117, 11), "f4")
        local = np.empty((n, 2117, 3, 15), "f4")
        for i, row in enumerate(hits):
            if row is not None:
                summary[i], local[i] = row
                self.hits += 1
        if missing:
            summary[missing], local[missing], _ = compute(fp[missing], threads)
        return summary, local, None


def _map_coefficients(stream, width):
    """Map the uncompressed, signed NumPy member using the same file handle."""
    with ZipFile(stream) as archive:
        member = archive.getinfo("coefficients.npy")
        if (member.compress_type != ZIP_STORED or member.flag_bits & 1
                or member.compress_size != member.file_size):
            raise ValueError("Expected a stored, unencrypted coefficient member.")
        stream.seek(member.header_offset)
        magic, name, extra = struct.unpack("<4s22xHH", stream.read(30))
        if magic != b"PK\x03\x04" or stream.read(name) != b"coefficients.npy":
            raise ValueError("Invalid local coefficient header.")
        stream.seek(extra, 1)
        start = stream.tell()
        if np.lib.format.read_magic(stream) != (1, 0):
            raise ValueError("Expected NumPy v1 coefficients.")
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
        offset = stream.tell()
        if (not 1 <= width < 10_000 or shape != (2117, 5, 2, width) or fortran
                or dtype != np.dtype("<i2") or offset % 2
                or offset - start + 2 * 2117 * 10 * width != member.file_size):
            raise ValueError("Invalid molecular coefficient dimensions or encoding.")
        return np.memmap(stream, mode="r", dtype=dtype, shape=shape, offset=offset)


def _stamp(state):
    return state.st_dev, state.st_ino, state.st_size, state.st_mtime_ns, state.st_ctime_ns


class _Mapped(_ac._Resident):
    """Use the original six files directly, with no second on-disk layout."""

    def __init__(self, model, dot, initial=None):
        self.model, self.dot = model, dot
        self.engine, self.threads = model.engine, model.threads
        self.pairs = []
        self.mapped_bytes = total = 0
        for source, digest in model.files:
            with Path(source).open("rb") as stream:
                # The original Calibrator just SHA-256 checked every file
                # against its signed manifest. Bind that validation to this
                # handle only while its identity and timestamps are stable.
                state = _stamp(os.fstat(stream.fileno()))
                if initial is None or not state[1]:
                    if file_digest(stream, "sha256").hexdigest() != digest:
                        raise ValueError("Changed molecular support bank.")
                elif initial.get(Path(source)) != state:
                    raise ValueError("Molecular support bank changed while loading.")
                stream.seek(0)
                with np.load(stream, allow_pickle=False) as data:
                    fp, prior, scale = (data[k] for k in ("fp", "moments", "scale"))
                coefficients = _map_coefficients(stream, len(fp))
                if _stamp(os.fstat(stream.fileno())) != state or _stamp(Path(source).stat()) != state:
                    raise ValueError("Molecular support bank changed while mapping.")
            if (fp.shape != (len(fp), 5, 256) or fp.dtype != np.uint8
                    or not _ac._layout(coefficients, "i2")
                    or prior.shape != (2117, 5, 2) or scale.shape != prior.shape
                    or not np.isfinite(prior).all() or not np.isfinite(scale).all()):
                raise ValueError("Unexpected fitted kernel dimensions or coefficients.")
            for a in (fp, coefficients, prior, scale):
                a.setflags(write=False)
                total += a.nbytes
            self.mapped_bytes += coefficients.nbytes
            weights = coefficients.reshape(-1, len(fp))
            self.pairs.append((self.engine.pack(fp), weights, dot.offset(weights), scale, prior))
        if len(self.pairs) != 6 or total != _ac._BYTES:
            raise ValueError("Unexpected molecular support bank.")


def _identity(request, fp, raw, neutral, clear):
    # The parent worker and its installation are fixed for this entry's
    # lifetime. Include the complete ordered input, right down to duplicates
    # and the fresh identity clearance, but no query IDs or presentation flags.
    key = sha256()
    for molecule in request.smiles:
        value = molecule.encode("ascii")
        key.update(len(value).to_bytes(4, "little"))
        key.update(value)
    for field in (fp, raw, neutral, clear):
        key.update(str((field.shape, field.dtype.str)).encode("ascii"))
        key.update(field.tobytes())
    return key.digest()


def _size(obj):
    if isinstance(obj, np.ndarray):
        return obj.nbytes
    if isinstance(obj, dict):
        return sum(_size(v) for v in obj.values())
    if isinstance(obj, (tuple, list)):
        return sum(_size(v) for v in obj)
    if isinstance(obj, SimpleNamespace):
        return _size(vars(obj))
    return 0


@contextmanager
def _geometry(models, request):
    # The original MinGW SIMD build faults during native_search's own
    # self-test on some Windows machines. Use the release's exact reference
    # geometry for large Windows libraries too. No peer or target is dropped.
    if sys.platform != "win32" or request.size <= 128 or request.mode != "Joint Prediction":
        yield
        return
    origin = models.app.origin
    with _BUILD:
        original = origin.geometry
        try:
            origin.geometry = lambda size, *, compiled=None: original(size, compiled=False)
            yield
        finally:
            origin.geometry = original


class FastPanel:
    """Serial calibrated panel. Invoke inside the release's private worker."""

    def __init__(self, installation, *, work=None, cache=None, cache_sha256=None):
        from . import established

        if installation.established not in ("agreement", "kernel"):
            raise ValueError("The mapped panel requires a calibrated Established installation.")
        self.installation = installation
        self.timings = {}
        self.clear_cache()
        self._repeated = repetition_backend()
        start = perf_counter()
        profile = Path(installation.roots["XX"]) / "releases" / _PROFILE / "admission"
        with gallery_cache(cache, cache_sha256, profile=profile) as bundle:
            models = self.models = established.Models(installation, joint=True)
        self.timings["models"] = perf_counter() - start
        start = perf_counter()
        search, dot = _scanner(models.molecule, work, True, bundle=bundle)
        self.signature = search.signature
        self.vector_bits = dot.bits
        self.timings["index"] = perf_counter() - start
        start = perf_counter()
        self._bundle = bundle
        with compiled_readers(bundle):
            # Only a fresh, hash-checking launch can share its first digest.
            initial = None
            if "primary" not in vars(models):
                support = established.candidate.kernel_paths(models.root)[1]
                initial = {p: _stamp(p.stat()) for p in support.glob("omit??.npz")}
            models.primary = _Mapped(models.primary, dot, initial)
        self.mapped_bytes = models.primary.mapped_bytes + (bundle.mapped_bytes if bundle else 0)
        self.timings["calibrator"] = perf_counter() - start
        # Keep the loaded release's offer implementation. Share both
        # historical readouts and record native work separately.
        self._search = search
        self.reused_rows = 0
        models.molecule.offer = search.offer

    def _timed(self, name, method):
        def timed(*args, **kwargs):
            start = perf_counter()
            result = method(*args, **kwargs)
            self.timings[name] = self.timings.get(name, 0.0) + (perf_counter() - start)
            return result
        return timed

    def clear_cache(self):
        self._cache = None
        self.cache_bytes = 0
        self.cache_hit = False

    def close(self):
        self.clear_cache()
        self._search = None
        self._bundle = None
        self.models = None

    def predict(self, request, *, admission=None, scorer=None, scans=None, posterior=None):
        from . import established

        if self.models is None:
            raise RuntimeError("Closed Established panel.")
        start = perf_counter()
        self.timings = {}
        self.cache_hit = False
        self.reused_rows = 0
        exchange = _Reuse(self.signature, scans) if scans is not None else None
        # Bind request-local timers and readouts without writing user data
        # into the resident, immutable model objects.
        models = copy(self.models)
        models.molecule = copy(self.models.molecule)
        search = copy(self._search)
        compute = self._search.compute

        def read(fp, threads, *, sample=False):
            if exchange is None:
                return compute(fp, threads, sample=sample)
            return exchange.read(compute, fp, threads, sample=sample)

        search.compute = self._timed("historical_search", read)
        reuse = {}
        if posterior and posterior[1]:
            from .fast_overlap import Posterior, signature
            if exchange is None or posterior[0] != signature(search.source.dual):
                raise ValueError("Mismatched four-role posterior.")
            search.source = copy(search.source)
            search.source.dual = Posterior(search.source.dual, posterior[1], reuse)
        models.molecule.offer = search.offer
        models.primary = copy(self.models.primary)
        models.primary.average = self._timed("ridge", self.models.primary.average)
        # The repetition helper receives only the chemistry subrequest.
        # The original request is forwarded intact for annotation and output.
        source = self._repeated.prepare(models, replace(request, response=False))
        view = copy(source)
        view.molecule = copy(source.molecule)
        pending = SimpleNamespace(key=None, packet=None, fields=None)

        def offer(fp, raw, neutral, clear, *, role, batch):
            self.timings["chemistry_clearance"] = perf_counter() - start
            if role != "mean" or batch != 16:
                raise ValueError("Unexpected molecular role or batch size.")
            pending.key = _identity(request, fp, raw, neutral, clear)
            if self._cache is not None and pending.key == self._cache.key:
                allowed = source.molecule.scanner.authorize(fp, clear)
                if (self._cache.packet.use & ~allowed).any():
                    raise ValueError("Identity clearance changed for the previous molecular panel.")
                self.cache_hit = True
                pending.packet, pending.fields = self._cache.packet, self._cache.fields
            else:
                self.clear_cache()
                pending.packet = source.molecule.offer(fp, raw, neutral, clear, role=role, batch=batch)
            return pending.packet

        def rank(*args):
            if pending.fields is None:
                pending.fields = source.primary.rank(*args)
            return pending.fields

        def similarities(fp, mask):
            if "scanner" not in vars(source):
                source.scanner = self.models.scanner
            return source.scanner.similarities(fp, mask)

        view.molecule.offer = self._timed("offer", offer)
        view.primary = SimpleNamespace(rank=self._timed("rank", rank))
        view.scanner = SimpleNamespace(similarities=self._timed("selective_search", similarities))
        if scorer is not None:
            scorer = SimpleNamespace(annotate=self._timed("response", scorer.annotate))
        with _geometry(models, request), compiled_readers(self._bundle):
            result = established.predict(request, self.installation, scorer, models=view, admission=admission)
        elapsed = perf_counter() - start
        if exchange is not None:
            self.reused_rows = exchange.hits
        sizes = _size(pending.packet) + _size(pending.fields)
        if pending.fields is not None and 0 < sizes <= _CACHE_BYTES:
            self._cache, self.cache_bytes = pending, sizes
        t = self.timings
        t["posterior"] = t.pop("offer") - t.get("historical_search", 0.0)
        t["calibration"] = t.pop("rank", 0.0) - t.get("ridge", 0.0)
        t["relay_admission_output"] = elapsed - sum(t.values())
        t.update(reuse)
        return result
