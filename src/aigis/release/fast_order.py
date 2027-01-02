"""Serial Windows worker for the frozen whole-library and final admission steps.

Only fitted state is carried across jobs. Each request supplies a fresh, sealed
molecular prefix, a checked ordering and an isolated output directory. The
worker is deliberately CPU-only, even on systems with a CUDA molecular encoder.
"""
from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

from . import _specialist_cpu as cpu


def context(config, work, *, prepare=False):
    """Set up one isolated interpreter. All private modules bind their worker once."""
    if os.name != "nt" or not __debug__ or os.environ.get("PBS_JOBID"):
        raise RuntimeError("Use an isolated Windows process with assertions enabled.")
    work = Path(work).resolve(strict=True)
    options = json.loads(Path(config).read_bytes())
    threads = options.get("threads", 4)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    root = cpu._environment(config, work, work, threads)
    if prepare:
        # Only the separately checked finite-vector helper may use CUDA.
        # The CPU models and the pure-CPU ordering process retain their roles.
        if visible is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = visible
    import torch

    torch.set_num_threads(threads)
    if not prepare:
        torch.set_num_interop_threads(1)
    t = cpu._bridge(root, work, work, threads)
    t.registry = lru_cache(maxsize=1)(t.registry)
    return t


@contextmanager
def bound(t, folder):
    from threadpoolctl import threadpool_limits

    path = Path(folder).resolve(strict=True)
    if path == t.TMP or t.DEST != t.TMP:
        raise ValueError("Expected a private input directory and an idle worker.")
    try:
        os.environ.update(EXCHANGE=str(path), DELIVERY=str(path))
        t.DEST = path
        with threadpool_limits(1, user_api="blas"):
            yield
    finally:
        t.DEST = t.TMP
        os.environ.update(EXCHANGE=str(t.TMP), DELIVERY=str(t.TMP))


class Order:
    """Keep one copy of the signed ligand gallery across the two ordering steps."""
    def __init__(self, t, *, verified=None, cache=None, cache_sha256=None, library=None):
        self.t = t
        self.verified = verified
        self.cache, self.pin = cache, cache_sha256
        self.library = library
        self.graph = self.search = self.gallery = None
        self.timings = {}
        self.rows = None
        self.loaded = self.joint_loaded = False
        self.expert = None
        self.scores = self.posterior = None

    def warm(self):
        """Open only fixed assets. No chemistry or rank is evaluated here."""
        from threadpoolctl import threadpool_limits
        with threadpool_limits(1, user_api="blas"):
            self._load()

    def _load(self):
        if self.loaded:
            return
        from contextlib import nullcontext
        from .fast_panel import gallery_cache, indexed_scanner
        from .fast_projection import mapped
        import finish26

        t = self.t
        start = perf_counter()
        finish26.helpers()
        finish26.full_screen()
        # The tail reader stages two compatible signed releases. Use its
        # verified merged directory as the only source of historical modules.
        import tail18
        original = tail18.sources
        modules = original()
        profile = Path(modules[0].__file__).resolve().parent
        try:
            tail18.sources = lambda: modules
            with (gallery_cache(self.cache, self.pin, profile=profile) if self.cache else nullcontext()):
                projected = finish26.installed()
        finally:
            tail18.sources = original
        mapped(projected, t, self.verified, library=self.library)
        app = projected.service
        self.gallery = app.post.loader
        self.threads = app.threads
        forecast = SimpleNamespace(dual=app.post, scanner=self.gallery, threads=self.threads)
        self.search = indexed_scanner(forecast, t.TMP, cache=self.cache, cache_sha256=self.pin)
        self._scan = self.search.compute
        self.search.compute = self._compute
        self.gallery.sc.predict = self._read
        projected.scanner = self.search
        from .fast_overlap import Capture
        self.posterior = Capture(projected)
        self._offer = self.gallery.offer
        self.gallery.offer = self._shared_offer
        self.loaded = True
        self.timings["load_projection"] = perf_counter() - start

    def _shared_offer(self, fp, clear, *, native=None, role="mean", rank=True, batch=12):
        """One four-fold gallery prediction for the expert and Joint readers.

        The first caller still gets its native context and mapping. The second
        asks only for molecular scores. Re-evaluate every identity check, keep
        the original positions and never reuse a Joint vote or a native slate.
        """
        import numpy as np
        enabled = (self.scores is not None and isinstance(role, str) and role == "mean"
                   and rank is True and 1 <= batch <= 64)
        if enabled and native is None and self.scores:
            use = self.gallery.authorize(fp, clear)
            indices = np.flatnonzero(use)
            hits = [self.scores.get(fp[i].tobytes()) for i in indices]
            if hits and all(x is not None for x in hits):
                self.timings["reused_gallery_rows"] = len(hits)
                return SimpleNamespace(use=use, positions=indices, raw=np.stack(hits),
                                       context=None, ids=None, eligible=self.gallery.eligible,
                                       names=self._score_names)
        result = self._offer(fp, clear, native=native, role=role, rank=rank, batch=batch)
        if enabled and native is not None:
            self._score_names = result.names
            for idx, score in zip(result.positions, result.raw, strict=True):
                key = fp[idx].tobytes()
                if key in self.scores and not np.array_equal(score, self.scores[key]):
                    raise ArithmeticError("Inconsistent molecular gallery scores.")
                self.scores[key] = score.copy()
        return result

    def _compute(self, fp, threads, *, sample=False):
        """Share only whole exact five-fingerprint reads within this request."""
        import numpy as np
        if sample or self.rows is None or threads != self.threads:
            return self._scan(fp, threads, sample=sample)
        n = len(fp)
        if not 1 <= n <= 48 or fp.shape != (n, 5, 256) or fp.dtype != np.uint8:
            raise ValueError("Unexpected ligand query dimensions.")
        keys = [x.tobytes() for x in fp]
        todo = {}
        for i, key in enumerate(keys):
            if key not in self.rows:
                todo.setdefault(key, i)
        if todo:
            start = perf_counter()
            a, b, _ = self._scan(fp[list(todo.values())], threads)
            for i, key in enumerate(todo):
                self.rows[key] = a[i], b[i]
            self.timings["search"] = self.timings.get("search", 0.) + perf_counter() - start
        self.timings["shared_rows"] = self.timings.get("shared_rows", 0) + n - len(todo)
        return (np.stack([self.rows[key][0] for key in keys]),
                np.stack([self.rows[key][1] for key in keys]), None)

    def _read(self, fp, threads):
        import numpy as np
        # The frozen library reader may issue batches of up to 64 molecules.
        return np.concatenate([self._compute(fp[i:i+48], threads)[0]
                               for i in range(0, len(fp), 48)])

    def _joint(self):
        """Open the fitted Joint dependencies once, with the same licensed gallery."""
        if self.joint_loaded:
            return
        start = perf_counter()
        import numpy as np
        import supply26
        import wave_live20

        # The deployment uses the identical Gallery class and manifest in both
        # consumers. The signed supply installer still checks its own dependency
        # hashes, fitted models, axes and thread settings before first use.
        saved = wave_live20.Gallery
        if type(self.gallery) is not saved:
            raise ValueError("The installed Joint and projection sources differ.")

        def shared(stamp, threads=1):
            if (stamp != sys.modules["dual_live20"].BASIS or self.threads != threads):
                raise ValueError("Incompatible historical gallery or thread allocation.")
            return self.gallery

        try:
            wave_live20.Gallery = shared
            _, service = supply26.module()
        finally:
            wave_live20.Gallery = saved
        if service.gallery is not self.gallery:
            raise ValueError("Joint reader is not bound to the checked panel.")
        self.gallery.sc.predict = self._read
        # On Windows the signed NumPy implementation is also the reference
        # used by the native self-test. Preserve the complete library.
        import forward_scan20
        supply26.full_graph = lambda: forward_scan20.serial.numpy_search
        source = self.t.ROOT / "releases/15b8e3219a07a54a/engineering/fresh92/worker52.py"
        self.graph = cpu._functions("desktop_graph", source, cpu.COHORT,
                                    ("graph",), dict(np=np, NS=SimpleNamespace)).graph
        self.joint_loaded = True
        self.timings["load_joint"] = perf_counter() - start

    def _export(self, folder):
        import numpy as np
        from research.phase20.interface import encode, write_new
        start = perf_counter()
        keys = list(self.rows)
        pins = []
        for offset in range(0, len(keys), 32):
            part = keys[offset:offset+32]
            path = folder / f"read-{len(pins)}.npz"
            with path.open("xb") as stream:
                np.savez(stream, fp=np.frombuffer(b"".join(part), dtype="u1").reshape(-1, 5, 256),
                         summary=np.stack([self.rows[k][0] for k in part]),
                         local=np.stack([self.rows[k][1] for k in part]),
                         **self.posterior.export(part))
            pins.append(cpu._sha(path))
        write_new(folder / "read.json", encode(dict(signature=self.search.signature,
                                                     posterior=self.posterior.signature,
                                                     phase=cpu._sha(folder / "phase.json"), parts=pins)))
        self.timings["export"] = perf_counter() - start
        self.timings["exported_rows"] = len(keys)

    def _admit(self, req, seal):
        """The original four-role expert operates on this request's verified packet."""
        from research.phase20 import extensions as ex
        import numpy as np

        t = self.t
        fields, meta = t.read_stage(t.sha(t.DEST / "molecular.json"), "molecular")
        if (meta["request_sha256"] != req.raw_sha256 or meta["mode"] != req.mode
                or meta["labels"] != 0 or meta["n"] != req.size or meta["role"] != "fresh"
                or meta["bridge"] != seal or meta["model"] != "historical"):
            raise ValueError("Mismatched receiver input.")
        t.eq(fields["smiles"], req.smiles)
        t.eq(fields["axis"], t.registry()["legacy_ok"].nonzero()[0])
        t.eq(fields["allowed"], ~fields["blocked"])
        self._load()
        if self.expert is None:
            start = perf_counter()
            import combine_live20 as co
            import dual_live20
            # The original expert and the projection release share all of the
            # expert sources byte for byte. Check this before sharing their bank.
            archive = ex.signed_code(t.XX)
            active = Path(co.__file__).resolve().parent
            if (dual_live20.BASIS != ex.GALLERY
                    or any(t.sha(p) != t.sha(active / p.name) for p in archive.glob("*.py"))):
                raise ValueError("Incompatible fitted admission sources.")
            self.expert = co.Agreement(self.gallery, t.XX / "workstation/admission/expert_A/trained",
                                       ex.REPORTING)
            self.timings["load_admission"] = perf_counter() - start
        start = perf_counter()
        t.eq(fields["axis"], self.gallery.eligible)
        current = fields["initial"]
        result = self.expert.predict(fp=fields["fp"], clear=fields["allowed"], native=fields["ids"],
                                     x=fields.pop("design"), names=fields.pop("names").tolist(),
                                     entry=fields.pop("entry"), utility=fields["utility"], current=current,
                                     role="mean", batch=24)
        ex.assert_order(current, self.gallery.eligible, fields["blocked"],
                        result.leader, result.order, result.use)
        if np.any(result.use & fields["blocked"]):
            raise ValueError("Historical identity exclusion failed.")
        # Preserve the frozen order of the uncompressed archive members, too.
        packet = dict(fp=fields.pop("fp"), smiles=fields.pop("smiles"), axis=fields.pop("axis"),
                      allowed=fields.pop("allowed"), expert=result.use,
                      blocked=fields.pop("blocked"), base=result.order, **fields)
        t.write_stage(packet, model="historical", mode=req.mode, n=req.size,
                      request_sha256=req.raw_sha256, labels=0, role="fresh", bridge=seal)
        self.timings["admission"] = perf_counter() - start

    def run(self, folder, req, seal, *, deferred=False, integrated=False):
        from research.phase20.interface import JOINT

        t = self.t
        self.timings = {}
        self.rows = {}
        self.scores = {} if deferred and req.mode == JOINT else None
        try:
            with bound(t, folder):
                if deferred:
                    self._admit(req, seal)
                # Verify identity, bridge, mode and eligibility before sharing any scan.
                cpu._read(t, req, seal)
                self._load()
                if req.mode == JOINT:
                    self._joint()
                    start = perf_counter()
                    cpu._joint(t, req, seal)
                    self.timings["joint"] = perf_counter() - start
                start = perf_counter()
                self.posterior.rows = {}
                cpu._finish(t, req, seal, t.ROOT.parent, graph_fn=self.graph, integrated=integrated)
                self.timings["posterior_rows"] = len(self.posterior.rows)
                self.timings["order"] = perf_counter() - start
                self._export(t.DEST)
            return self.timings
        finally:
            self.rows = self.scores = None
            if self.posterior is not None:
                self.posterior.rows = None
