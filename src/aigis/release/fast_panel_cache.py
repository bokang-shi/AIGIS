"""Digest-bound, local derived data for the private CPU historical scanner.

An operator creates this cache from the verified release. It contains compiled
code and fitted data, never query or evaluation rows. The manifest digest
belongs in the private installation configuration, outside the cache itself.
"""
from __future__ import annotations

from contextlib import contextmanager
import ctypes
from hashlib import sha256
import importlib
import json
import os
from pathlib import Path
import platform
import shutil
import sys
from types import SimpleNamespace

import numpy as np

from .installation import ENGINE, INDEX_KERNEL, accelerated_backend, check_sources, file_sha, implementation, index

_PROFILE = "14d443fa42f9d1fe"
_BANK = "ee24bdd56652e2d8ea2f79a7f4859572fc878153acc282be56a490945304d311"
_MODULES = ("admit20", "curve20", "dual20", "wave20", "wave_live20", "dual_live20")
_DERIVED = ("z", "counts", "code", "support", "decoy", "kernels")
_DLL = "panel.dll" if sys.platform == "win32" else "panel.so"
_EXTENSIONS = ("research/phase20/native/chemical_matrix20.cpp", "research/phase20/closest20.cpp")


def _host():
    return [sys.platform, platform.machine(), platform.processor(), sys.byteorder, ctypes.sizeof(ctypes.c_void_p)]


def _sources(folder):
    ac = accelerated_backend()
    for name, digest in ac._UPSTREAM.items():
        ac._check(folder / name, digest)
    for name, digest in ac._SOURCES.items():
        ac._check(ac._RUNTIME / name, digest)
    ac._check(ac._RUNTIME / "target_index.cpp", INDEX_KERNEL)
    checks = index("engine.json", ENGINE)["files"]
    for name in _EXTENSIONS:
        ac._check(implementation() / name, checks[name])
    return {**ac._SOURCES, **ac._UPSTREAM, "target_index.cpp": INDEX_KERNEL,
            **{name: checks[name] for name in _EXTENSIONS},
            **{name: file_sha(folder / (name + ".py")) for name in _MODULES}}


def _member(root, name):
    path = (root / name).resolve(strict=True)
    if path.parent != root or not path.is_file():
        raise ValueError("Private panel files must reside inside the cache directory.")
    return path


class _Cache:
    def __init__(self, cache, pin, profile):
        self.path = Path(cache).resolve(strict=True)
        raw = _member(self.path, "manifest.json").read_bytes()
        if sha256(raw).hexdigest() != pin:
            raise ValueError("Invalid private panel cache receipt.")
        m = self.info = json.loads(raw)
        if (m["schema"] != 1 or m["host"] != _host() or m["bank"] != _BANK
                or m["sources"] != _sources(profile)
                or set(m["files"]) != {_DLL, *(n + ".npy" for n in _DERIVED)}):
            raise ValueError("Rebuild the private panel cache for this installation and CPU.")
        self.lib = ctypes.CDLL(str(self._verify(_DLL)))
        self.mapped_bytes = 0

    def _verify(self, name):
        path = _member(self.path, name)
        if file_sha(path) != self.info["files"][name]:
            raise ValueError("Changed private panel file " + name)
        return path

    def array(self, name, shape, dtype):
        x = np.load(self._verify(name + ".npy"), allow_pickle=False, mmap_mode="r")
        if (x.shape != shape or x.dtype != np.dtype(dtype)
                or not x.flags.c_contiguous or not x.flags.aligned or x.flags.writeable):
            raise ValueError("Incompatible private panel layout.")
        self.mapped_bytes += x.nbytes
        return x


def _open(cache, pin, profile):
    if cache is None and pin is None:
        return None
    if cache is None or not isinstance(pin, str) or len(pin) != 64:
        raise ValueError("Configure a panel cache and its independently retained SHA-256.")
    return _Cache(cache, pin, Path(profile).resolve(strict=True))


def build_cache(installation, cache):
    """Run once in the private chemistry worker, before handling any requests."""
    from . import established
    from .fast_panel import _compile

    check_sources()
    root = Path(cache)
    root.mkdir(parents=True, exist_ok=True)
    root = root.resolve(strict=True)
    if any(root.iterdir()):
        raise FileExistsError("Use an empty private directory for a new panel cache.")
    models = established.Models(installation, joint=True)
    forecast = models.molecule
    history = forecast.scanner
    sc = history.sc
    profile = Path(sys.modules[type(forecast.dual.carrier).__module__].__file__).resolve().parent
    if profile != (models.root / "releases" / _PROFILE / "admission").resolve():
        raise ValueError("Unexpected fitted scanner source.")
    source = _sources(profile)
    manifest = models.root / "models/admission/wave_live_A/manifest.json"
    if file_sha(manifest) != _BANK or json.loads(manifest.read_bytes()) != history.h:
        raise ValueError("Unexpected historical asset inventory.")
    lib = _compile(profile, None, additional=[implementation() / name for name in _EXTENSIONS])
    shutil.copyfile(lib._name, root / _DLL)
    data = (sc.z, sc.cnt, sc.obj.code, sc.obj.support, sc.obj.decoy, history.bank)
    for name, arr in zip(_DERIVED, data, strict=True):
        path = root / (name + ".npy")
        if name == "kernels":
            x = np.lib.format.open_memmap(path, mode="w+", dtype="f8", shape=(8, 2117, 2117))
            for i, kernel in enumerate(arr):
                x[i] = kernel
            x.flush()
            del x
        else:
            np.save(path, arr, allow_pickle=False)
    files = {_DLL: file_sha(root / _DLL)}
    files.update({name + ".npy": file_sha(root / (name + ".npy")) for name in _DERIVED})
    record = dict(schema=1, host=_host(), sources=source, files=files, bank=_BANK,
                  stats=sc.obj.stats, addresses=history.h["fields"]["address"])
    payload = json.dumps(record, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("utf-8")
    with (root / "manifest.json").open("xb") as handle:
        handle.write(payload)
    return sha256(payload).hexdigest()


@contextmanager
def compiled_readers(bundle):
    """Use the same signed affinity and Selective sources without another compiler process."""
    if bundle is None:
        yield
        return
    from research.phase20 import selectivity
    from . import windows

    lib = bundle.lib
    d, i = ctypes.c_void_p, ctypes.c_int

    def projection(source, expected):
        if expected != bundle.info["sources"][_EXTENSIONS[0]] or file_sha(source) != expected:
            raise ValueError("Unexpected affinity implementation.")
        lib.affinity.argtypes = i, i, d, d, d, d, d, i
        lib.sizes.argtypes = i, d, d, i
        lib.affinity.restype = lib.sizes.restype = None
        return lib

    def nearest():
        if selectivity.KERNEL != bundle.info["sources"][_EXTENSIONS[1]]:
            raise ValueError("Unexpected Selective implementation.")
        lib.closest.argtypes = [i] + [d] * 9
        lib.closest.restype = None
        return lib.closest

    old = windows.projection, selectivity.compile_kernel
    try:
        windows.projection, selectivity.compile_kernel = projection, nearest
        yield
    finally:
        windows.projection, selectivity.compile_kernel = old


def _modules(folder):
    # Only pre-import the four checked helpers. Their dependencies are the
    # standard library and the worker's installed numerical packages.
    sys.path.insert(0, str(folder))
    try:
        result = tuple(importlib.import_module(name) for name in _MODULES[:4])
        for module in result:
            if Path(module.__file__).resolve().parent != folder:
                raise ImportError("Conflicting historical scanner implementation.")
        return result
    finally:
        sys.path.pop(0)


@contextmanager
def gallery_cache(cache, cache_sha256, *, profile):
    """Bind verified derived arrays during Gallery construction in a serial worker.

    The release still verifies its service manifest, index and every field
    of library.npz, and still enforces all upstream eligibility decisions.
    """
    bundle = _open(cache, cache_sha256, profile)
    if bundle is None:
        yield None
        return
    contract, curve, dual, wave = _modules(Path(profile).resolve(strict=True))
    if (file_sha(contract.MODEL / "wave_live_A/manifest.json") != _BANK
            or file_sha(Path(os.environ["BIO"]) / "inputs/biology.npz") != wave.BIOLOGY):
        raise ValueError("Changed historical gallery or biological kernel.")
    lib = bundle.lib
    lib.pop20.restype = None
    lib.scan20.restype = lib.dual20.restype = ctypes.c_int

    def scanner_init(scanner):
        scanner.lib = lib

    def carrier_init(carrier, scanner):
        carrier.obj, carrier.z, carrier.cnt = scanner.obj, scanner.z, scanner.cnt
        carrier.lib = lib

    def bank(address):
        if contract.sig(address) != bundle.info["addresses"]:
            raise ValueError("Historical molecule addresses changed.")
        return bundle.array("z", (len(address), 5, 256), "u1")

    def bind(scanner, d, z, threads):
        if not 1 <= threads <= 64 or len(z) != len(d["ptr"]) - 1:
            raise ValueError("Invalid scanner input or thread count.")
        scanner.z = z
        scanner.cnt = bundle.array("counts", (len(z), 5), "i2")
        scanner.obj = SimpleNamespace(
            ptr=d["ptr"].astype("i4", copy=False), target=d["target"].astype("i2", copy=False),
            code=bundle.array("code", d["target"].shape, "u2"),
            support=bundle.array("support", (12, 2117), "i4"),
            decoy=bundle.array("decoy", (len(z),), "i4"), stats=bundle.info["stats"],
        )
        if contract.sig(scanner.obj.code) != scanner.obj.stats["assignment"]:
            raise ValueError("Invalid historical response assignment.")
        return scanner.obj

    def kernels(data):
        if len(data["eligible"]) != 2117:
            raise ValueError("Invalid historical target axis.")
        return tuple(bundle.array("kernels", (8, 2117, 2117), "f8")), {}

    original = curve.Scanner.__init__, curve.Scanner.bind, curve.bank, dual.Carrier.__init__, wave.kernels
    try:
        curve.Scanner.__init__, curve.Scanner.bind, curve.bank = scanner_init, bind, bank
        dual.Carrier.__init__, wave.kernels = carrier_init, kernels
        yield bundle
    finally:
        (curve.Scanner.__init__, curve.Scanner.bind, curve.bank,
         dual.Carrier.__init__, wave.kernels) = original
