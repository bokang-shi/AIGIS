"""Local opt-in static Reviewed precomputation, separate from the frozen bundle.

A new private directory contains only query-independent arrays produced by
the unmodified alignment and receptor constructors. The SHA-256 manifest
pin belongs in the operator configuration, outside that directory.
"""
from __future__ import annotations

from hashlib import file_digest
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from types import FunctionType

import numpy as np


_BROAD = "broad-a1e9de54bdcbae38/code/evaluation"
_INDEPENDENT = "independent-b510676ae657cfe9/code/registry"
_MODULES = {
    "alignment_runtime18": (
        _BROAD, "3bb4656bc0e751671d884598ac3eb0c75092e884660eca6c55691798784c4bd9"),
    "receiver18": (
        _INDEPENDENT, "383565da3e6549e0f97c57c34932beebce8196f9864db7575b8133004af0eb7f"),
}
_GEOMETRY = "895508ce9008f595143f107c5edf60c8b305d334bec2404ce7253e0947dd2208"
_FIELDS = frozenset(("weights", "links", "best", "chemical", "profile", "response", "hybrid"))
_MANIFEST = "reviewed.json"


def _sha(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def _checked(directory, name):
    path = directory / name
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError("Invalid file in the Reviewed operator cache.")
    return path


def _fingerprint():
    import scipy
    import torch

    return dict(version=1, numpy=np.__version__, scipy=scipy.__version__,
                torch=str(torch.__version__), kernel=torch.backends.cpu.get_cpu_capability(),
                modules={k: v[1] for k, v in _MODULES.items()}, geometry=_GEOMETRY)


class _Cache:
    def __init__(self, directory, pin, root):
        self.directory = directory.resolve()
        self.root = root.resolve(strict=True) / "publication/bundles"
        self.create = pin is None
        self.used = set()
        self.loaders = {}
        self.originals = []
        if self.create:
            self.directory.mkdir(parents=True, exist_ok=False)
            self.info = dict(files={})
        else:
            manifest = _checked(self.directory, _MANIFEST)
            if not re.fullmatch("[0-9a-f]{64}", pin) or _sha(manifest) != pin:
                raise ValueError("Invalid Reviewed cache manifest pin.")
            self.info = json.loads(manifest.read_bytes())
            if set(self.info["files"]) != _FIELDS:
                raise ValueError("Unexpected Reviewed operator array roster.")

    def _array(self, name, source=None):
        if name not in _FIELDS or name in self.used:
            raise ValueError("Unexpected or duplicate Reviewed operator array.")
        self.used.add(name)
        files = self.info["files"]
        if self.create:
            path = self.directory / (name + ".npy")
            with path.open("xb") as out:
                np.save(out, source, allow_pickle=False)
            files[name] = dict(shape=list(source.shape), dtype=source.dtype.str, sha256=_sha(path))
            return source
        meta = files[name]
        path = _checked(self.directory, name + ".npy")
        if _sha(path) != meta["sha256"]:
            raise ValueError("Changed Reviewed cache array " + name)
        arr = np.load(path, mmap_mode="r", allow_pickle=False)
        if list(arr.shape) != meta["shape"] or arr.dtype.str != meta["dtype"]:
            raise ValueError("Incorrect Reviewed cache array layout.")
        return arr

    def _identity(self, key, expected):
        if self.create:
            self.info[key] = expected
        elif self.info.get(key) != expected:
            raise ValueError("Incompatible Reviewed cache " + key)

    def _alignment(self, module, original):
        path = self.root / _BROAD / "alignment_geometry18.py"
        if (Path(sys.modules[module.Geometry.__module__].__file__).resolve() != path
                or _sha(path) != _GEOMETRY):
            raise ValueError("Reviewed geometry implementation mismatch.")

        def geometry(registry, transfer, projection, donors, recipients, require_digest):
            if module.digest(projection) != require_digest:
                raise ValueError("Reviewed alignment identity mismatch.")
            self._identity("alignment", dict(projection=require_digest, axis=module.AXIS,
                                             donors=module.residue(donors),
                                             recipients=module.residue(recipients)))
            if self.create:
                geo, signature = original(registry, transfer, projection, donors, recipients, require_digest)
                for name in ("weights", "links", "best"):
                    self._array(name, getattr(geo, name))
                self.info["signature"] = signature
                return geo, signature

            # Verify the same ten raw inputs at prediction start. Their
            # preprocessing and source-code checks ran at cache creation.
            book = module.meta(projection)
            if book["registry"] != module.AXIS:
                raise ValueError("Reviewed registry mismatch.")
            for name in ("transfer/index.npz", "transfer/seq.npz", "transfer/family.npz",
                         "transfer/pfam.npz", "transfer/mf.npz", "transfer/pathway.npz",
                         "transfer/physical.npz", "esm_regions.npz", "esm.npy", "esm_domain.npy"):
                path = (Path(transfer) / name.split("/", 1)[1] if name.startswith("transfer/")
                        else Path(registry) / name)
                if module.digest(path) != book["sources"][name]:
                    raise ValueError("Changed Reviewed geometry input " + name)
            geo = module.Geometry.__new__(module.Geometry)
            geo.d, geo.m = len(donors), len(recipients)
            for name in ("weights", "links", "best"):
                setattr(geo, name, self._array(name))
            if (geo.weights.shape != (3, 2, geo.m, geo.d) or geo.links.shape != (9, geo.d, geo.m)
                    or geo.best.shape != (3, geo.m)):
                raise ValueError("Incorrect Reviewed alignment dimensions.")
            return geo, self.info["signature"]

        return geometry

    def _receiver(self, module, original):
        def load(model, weights, verify):
            import torch

            if not verify or model.device.type != "cpu":
                raise ValueError("The Reviewed cache requires the verified CPU receptor model.")
            self._identity("receiver", dict(model=model.fingerprint, bank=model.bank_hash,
                                            views=list(module.VIEWS), size=len(model.library)))
            if self.create:
                original(model, weights, verify)
                for name, values in zip(module.VIEWS, model.refdata, strict=True):
                    self._array(name, values.numpy())
                return

            vectors = [self._array(name) for name in module.VIEWS]
            if any(v.ndim != 2 or len(v) != len(model.library) or v.dtype != np.float16
                   for v in vectors):
                raise ValueError("Invalid Reviewed receptor dimensions.")
            offset = 0

            def mapped(batch, arguments):
                nonlocal offset
                if arguments is not model.w:
                    raise ValueError("Changed receptor projection weights.")
                start, offset = offset, offset + len(batch)
                # Copy this small slice to keep the mapped pages strictly
                # read-only while the constructor calls torch.from_numpy.
                return None, [v[start:offset].copy() for v in vectors]

            # Retain membership assembly, receiver calibration, CPU tensor
            # construction and the original full ordered ligand digest.
            fn = original.__wrapped__
            indexed = FunctionType(fn.__code__, dict(fn.__globals__, _features=mapped),
                                   fn.__name__, fn.__defaults__, fn.__closure__)
            with torch.inference_mode():
                indexed(model, weights, verify)
            if offset != len(model.library):
                raise ValueError("Incomplete Reviewed receptor projection.")

        return load

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in _MODULES:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        subdir, digest = _MODULES[fullname]
        expected = self.root / subdir / (fullname + ".py")
        if spec is None or Path(spec.origin).resolve() != expected or _sha(expected) != digest:
            raise ImportError("Unexpected Reviewed static projection code.")
        self.loaders[fullname], spec.loader = spec.loader, self
        return spec

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        self.loaders[module.__name__].exec_module(module)
        if module.__name__ == "receiver18":
            owner, name, replace = module.Receiver, "_index", self._receiver
        else:
            owner, name, replace = module, "geometry", self._alignment
        original = getattr(owner, name)
        self.originals.append((owner, name, original))
        setattr(owner, name, replace(module, original))

    def build(self, builder, batch, paths):
        if set(_MODULES).intersection(sys.modules):
            raise RuntimeError("Initialize the Reviewed cache in a fresh worker.")
        sys.meta_path.insert(0, self)
        try:
            worker = builder(batch, paths)
        finally:
            sys.meta_path.remove(self)
            for owner, name, original in self.originals:
                setattr(owner, name, original)
        self._identity("runtime", _fingerprint())
        if self.used != _FIELDS:
            raise ValueError("Incomplete Reviewed operator cache.")
        if self.create:
            with (self.directory / _MANIFEST).open("x", encoding="utf-8") as f:
                json.dump(self.info, f, sort_keys=True)
        return worker


def build_worker(builder, batch, paths, directory: Path, pin: str | None):
    return _Cache(directory, pin, Path(os.environ["XVIII"])).build(builder, batch, paths)


def build_cache(installation, cache: Path) -> str:
    """Prepare an entirely new local operator cache using the checked auxiliary Python."""
    from . import local_reviewed

    target = Path(cache).resolve()
    if target.exists():
        raise FileExistsError(target)
    with tempfile.TemporaryDirectory(prefix="aigis-reviewed-prepare-") as directory:
        scratch = Path(directory).resolve()
        env = local_reviewed._environment(installation, scratch)
        (scratch / "target.json").write_text(json.dumps(str(target)), encoding="utf-8")
        subprocess.run([installation.auxiliary_python, "-B", "-P", str(Path(__file__).resolve()),
                        str(local_reviewed.batch_module()), local_reviewed.BATCH_SHA],
                       cwd=scratch, env=env, check=True)
    return _sha(target / _MANIFEST)


def _prepare():
    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    if (not __debug__ or sys.platform != "win32" or os.environ.get("PBS_JOBID")
            or Path.cwd().resolve() != Path(os.environ["TMPDIR"]).resolve()
            or os.environ.get("CUDA_VISIBLE_DEVICES") != "-1"
            or len(sys.argv) != 3 or _sha(Path(sys.argv[1])) != sys.argv[2]):
        raise RuntimeError("Expected the verified local Reviewed preparation environment.")
    engine = Path(os.environ["FIT_PY"]).resolve(strict=True)
    sys.path.append(str(engine.parents[1] / "Lib/site-packages"))
    directory = Path(json.loads(Path("target.json").read_bytes()))
    desktop = load("_aigis_desktop", Path(__file__).with_name("_desktop_worker.py"))
    batch = load("_aigis_reviewed_batch", Path(sys.argv[1]))
    build_worker(desktop._build, batch, {}, directory, None)


if __name__ == "__main__":
    _prepare()
