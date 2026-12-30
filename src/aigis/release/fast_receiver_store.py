"""Install immutable receiver caches from a verified local specialist installation.

Run this module using the release's torch interpreter. The destination must
be a new directory in private storage. Rebuilding means running the same
command with a new directory, then selecting its path and manifest digest.
To add the optional verified transfer views, run in the same interpreter:
    python -m aigis.release.fast_receiver_history CONFIG CACHE CACHE_SHA256
Select the resulting second digest to activate both layers. The original
digest continues to select the base cache alone.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import warnings

if __package__:
    from .fast_receiver_views import _need, _offline, _sha, _stat
else:
    from fast_receiver_views import _need, _offline, _sha, _stat

_SCHEMA = "aigis-immutable-receiver-v1"
_ARCHIVES = (
    "XVIII/models/fixed/series/original/service/historical.npz",
    "XVIII/models/fixed/series/original/service/stereo.npz",
    "XVIII/models/fixed/series/original/service/features.npz",
    "XVIII/models/fixed/series/original/service/core.npz",
    "XVIII/models/fixed/observed/service/historical.npz",
    "XVIII/inputs/fixed/live18_reference.npz",
    "XVIII/inputs/fixed/rare/stereo_postings.npz",
    "XVIII/inputs/fixed/rare/features_postings.npz",
    "XVIII/models/fixed/position/fold0/donors.npz",
)


def _source(root, verified, name):
    path = root / name
    _need(not path.is_symlink() and path.resolve(strict=True).is_relative_to(root)
          and _stat(path) == verified[name]["stat"], "Changed receiver inputs.")
    return path


def _write_arrays(root, verified, dest, *, archives=None):
    import numpy as np
    sources = {}
    digest = hashlib.sha256()
    with dest.open("xb", buffering=1 << 20) as out:
        def write(chunk):
            out.write(chunk)
            digest.update(chunk)

        for name in (_ARCHIVES if archives is None else archives):
            path = _source(root, verified, name)
            _need(_sha(path) == verified[name]["sha256"], "Historical archive mismatch.")
            fields = {}
            with np.load(path, allow_pickle=False) as original:
                for key in original.files:
                    value = original[key]
                    if value.nbytes < 1 << 19:
                        continue
                    _need(not value.dtype.hasobject and not value.dtype.fields,
                          "Expected simple numerical archive members.")
                    order = "F" if value.flags.f_contiguous and not value.flags.c_contiguous else "C"
                    write(bytes((-out.tell()) % 64))
                    fields[key] = [out.tell(), value.shape, value.dtype.str, order]
                    write(memoryview(value.ravel(order=order)).cast("B"))
                    del value
            _source(root, verified, name)
            sources[name] = dict(sha256=verified[name]["sha256"], fields=fields)
        out.flush()
        os.fsync(out.fileno())
    return sources, digest.hexdigest()


def _tables(config, cache, donors):
    config, cache = Path(config).resolve(strict=True), Path(cache).resolve(strict=True)
    _need(_sha(cache / "donors.json") == donors, "Unexpected donor build.")
    setup = json.loads(config.read_bytes())
    root = Path(setup["assets"]).resolve(strict=True)
    verified = (config.parent / "verified.json").read_bytes()
    _need(hashlib.sha256(verified).hexdigest() == setup["verified_sha256"],
          "Unverified private installation.")
    files = json.loads(verified)["files"]
    if (cache / "tables").exists():
        raise FileExistsError(cache / "tables")
    if shutil.disk_usage(cache).free < 5 << 30:
        raise OSError("Insufficient room for private numerical tables.")
    folder = Path(tempfile.mkdtemp(prefix="build-arrays-", dir=cache))
    try:
        target = folder / "arrays.bin"
        sources, pin = _write_arrays(root, files, target)
        stat = _stat(target)
        _need(_sha(target) == pin and _stat(target) == stat, "Corrupt historical table cache.")
        record = dict(schema=_SCHEMA, donors=donors, sources=sources, sha256=pin, stat=stat)
        info = folder / "manifest.json"
        info.write_bytes(json.dumps(record, sort_keys=True, separators=(",", ":")).encode())
        digest = _sha(info)
        folder.rename(cache / "tables")
        return digest
    finally:
        if folder.exists():
            shutil.rmtree(folder)


def install(config, cache):
    """Return the SHA-256 of the finished cache manifest."""
    return _tables(config, cache, _offline(config, cache))


class Tables:
    def __init__(self, root, cache, cache_sha256, verified):
        import numpy as np
        self.root = root = Path(root).resolve(strict=True)
        folder = Path(cache).resolve(strict=True) / "tables"
        self.path = folder / "arrays.bin"
        manifest = folder / "manifest.json"
        _need(not folder.is_symlink() and not self.path.is_symlink() and not manifest.is_symlink(),
              "Expected private local files.")
        encoded = manifest.read_bytes()
        self.history = None
        if cache_sha256 is not None:
            base = hashlib.sha256(encoded).hexdigest()
            if cache_sha256 != base:
                from .fast_receiver_history import History
                self.history = History(folder.parent, cache_sha256, base)
        data = json.loads(encoded)
        _need(data["schema"] == _SCHEMA and set(data["sources"]) == set(_ARCHIVES),
              "Unexpected archive manifest.")
        self.donors = data["donors"] if cache_sha256 is not None else None
        self.stat = _stat(self.path)
        if cache_sha256 is None or self.stat != data["stat"]:
            _need(_sha(self.path) == data["sha256"], "Unexpected historical tables.")
        self.arrays = np.memmap(self.path, dtype=np.uint8, mode="r")
        self.bank = {}
        self.mapped_bytes = 0
        self._index(verified, data["sources"], self.arrays)
        if self.history is not None:
            fields = self.history.data["topology"]["sources"]
            self._index(verified, fields, self.history.topology)
            # Some private installations use a second hard link to the same panel.
            first = "WORK/phase17/input/development.npz"
            alias = "phase17-cx3-20261221/phase17/input/development.npz"
            if first in fields and verified.get(alias) == verified[first]:
                self.bank[_source(root, verified, alias)] = self.bank[root / first]
        self.check()

    def _index(self, verified, sources, storage):
        import numpy as np
        root = self.root
        for name, record in sources.items():
            path = _source(root, verified, name)
            _need(verified[name]["sha256"] == record["sha256"], "Historical archive changed.")
            fields = self.bank[path] = {}
            for key, (offset, shape, dtype, order) in record["fields"].items():
                dtype = np.dtype(dtype)
                _need(not dtype.hasobject and not dtype.fields and order in ("C", "F")
                      and offset >= 0 and offset % 64 == 0, "Invalid table layout.")
                fields[key] = np.ndarray(shape, dtype=dtype, order=order, buffer=storage,
                                         offset=offset)

    def check(self):
        _need(_stat(self.path) == self.stat, "Historical tables changed after startup.")
        if self.history is not None:
            self.history.check()

    @contextmanager
    def reading(self):
        """Substitute byte-identical, immutable arrays during session setup only."""
        import numpy as np
        archive = np.lib.npyio.NpzFile
        previous = archive.__getitem__
        cache = self

        def read(file, key):
            # The full installation and the original signed code still check
            # the source archive. Only the repeated decompression is removed.
            if file.zip.filename:
                source = Path(file.zip.filename)
                fields = cache.bank.get(source)
                if fields is not None and key in fields:
                    result = fields[key]
                    cache.mapped_bytes += result.nbytes
                    return result
            return previous(file, key)

        archive.__getitem__ = read
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="The given NumPy array is not writable.*",
                                        category=UserWarning)
                yield
        finally:
            archive.__getitem__ = previous


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="Verified private specialist setup")
    parser.add_argument("cache", type=Path, help="New private directory")
    parser.add_argument("--donors-sha256", help="Resume with an already verified donor build")
    args = parser.parse_args()
    if args.donors_sha256:
        pin = _tables(args.config, args.cache, args.donors_sha256)
    else:
        pin = install(args.config, args.cache)
    print("cache_sha256=" + pin, flush=True)
