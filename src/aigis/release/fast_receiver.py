"""Resident acquisition of the signed molecular stage in an isolated CPU worker."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import gc
import os
from pathlib import Path
from time import perf_counter

from . import _specialist_cpu as cpu
from .fast_receiver_shared import shared_models, shared_request, share_packed, _patch
from .fast_receiver_store import Tables
from .fast_receiver_repeat import repeated
from .fast_receiver_top import Partition
from .fast_receiver_compact import authorized_sources, compact_graphs
from .fast_receiver_views import ProjectedViews


@contextmanager
def _time(values, key):
    start = perf_counter()
    try:
        yield
    finally:
        values[key] = values.get(key, 0.) + perf_counter() - start


class Receiver:
    """One CPU consumer for consecutively verified, independent requests.

    Keep this object, its parent process and the original bridge work directory
    together. The bridge destination can be changed before each call.
    """
    def __init__(self, t, *, cache, cache_sha256, verified, top14=None, cuda_vectors=True, overlap=True):
        import prepare26
        if os.name != "nt" or not __debug__ or os.environ.get("PBS_JOBID"):
            raise RuntimeError("Use the checked isolated desktop CPU worker.")
        self._bridge = t
        self._root = t.XX.parent
        self.top14 = top14
        self.gpu = None
        self._overlap = overlap
        self._threads = t.THREADS
        self._life = ExitStack()
        self._closed = self._busy = False
        self._session = self._donors = self._tables = None
        self.timings = {}
        self.startup = {}
        try:
            with _time(self.startup, "total"):
                self._life.enter_context(prepare26.worker)
                if self.top14 is None:
                    self.top14 = self._life.enter_context(Partition(os.environ["AIGIS_NOMINATION_PYTHON"]))
                with _time(self.startup, "archive"):
                    self._service = service = prepare26.archive()
                    runtime = Path(service.__file__).resolve().parent
                    cpu._receiver(runtime)
                    import acquisition_tile20
                    import fixed_views20
                    import packed_service20
                    cpu._searches(runtime)
                    self._tables = Tables(self._root, cache, cache_sha256, verified)
                with (cpu._windows_kernels(self._root), self._tables.reading(),
                      authorized_sources(self._root, verified, t.TMP, self._tables) as warm,
                      shared_models(self._tables.history, warm=warm)):
                    with _time(self.startup, "session"):
                        self._session = session = acquisition_tile20.Session(
                            dict(mode="frozen", fold=None, threads=t.THREADS, local_policy="historical"))
                    with _time(self.startup, "compact"):
                        compact_graphs(session, t.TMP)
                    with _time(self.startup, "packed"):
                        def binary():
                            return cpu._counter(runtime / "packed_intersection20.cpp",
                                                packed_service20.SOURCE)

                        with _patch(packed_service20, "activate", binary):
                            session.fast = packed_service20.install(session, t.THREADS)
                        share_packed(session)
                    with _time(self.startup, "projected"):
                        active = fixed_views20.stage(session)
                        self._donors = ProjectedViews(active.reference, cache,
                                                     cache_sha256=self._tables.donors)
                        active.reference = self._donors
                gc.collect()
                if cuda_vectors:
                    from .fast_receiver_gpu import FiniteGPU
                    with _time(self.startup, "cuda_vectors"):
                        self.gpu = FiniteGPU()
                        self._life.callback(self.gpu.close)
                cpu._status("Opened historical ranking models", f"{self._tables.mapped_bytes} mapped bytes")
        except BaseException:
            self.close()
            raise

    def prewarm(self, *, extra=False):
        """Advise Windows about hot historical pages while the encoder works."""
        if self._closed or self._busy:
            raise RuntimeError("Expected an idle receiver.")
        from .fast_receiver_preload import prefetch
        return prefetch(self._session, extra=extra)

    def prepare(self, t, req, prefix, seal, *, defer=False):
        from .historical import _check_receipt
        from research.phase20.interface import digest
        import prepare26
        import serve20

        if (self._closed or self._busy or self._bridge is not t or t.XX.parent != self._root
                or t.THREADS != self._threads):
            raise RuntimeError("Expected an idle worker with its original specialist installation.")
        self._busy = True
        self.timings = clock = {}
        start = perf_counter()
        try:
            session = self._session
            with _time(clock, "bridge"):
                self._tables.check()
                _check_receipt(req, prefix, seal)
                x = self._service.bridge(prefix, seal, req.smiles, digest(req.molecules()))
                t.eq(x["input_smiles"], req.smiles)
            with (_time(clock, "molecular_total"), repeated(session),
                  shared_request(session, clock, top14=self.top14, gpu=self.gpu, overlap=self._overlap)):
                self._donors.elapsed = 0.
                packet, menus = session.predict(x)
                clock["donor_search"] = self._donors.elapsed
                t.eq(session.ok, t.registry()["legacy_ok"])
                t.eq(packet.fp, x["fp"])
                serve20.validate(packet, menus, session.ok)
            if not defer:
                with _time(clock, "expert_load"):
                    prepare26.expert()
                with _time(clock, "admission"):
                    expert = prepare26.decide(session, packet, menus)
                    if (expert.eligible & packet.blocked).any():
                        raise ValueError("Historical identity exclusion failed.")
            with _time(clock, "write"):
                fields = dict(fp=packet.fp, smiles=x["input_smiles"], axis=session.ok.nonzero()[0],
                              allowed=~packet.blocked, blocked=packet.blocked,
                              initial=menus["registered_dominance"],
                              admitted=menus["registered_dominance_admitted"],
                              native=menus["registered_dominance_native"], ids=packet.native,
                              utility=packet.components["registered"][1])
                if req.mode == "Joint Prediction":
                    fields.update(primary=packet.primary, distant=packet.distant,
                                  **{"raw__" + k: v for k, v in packet.raw.items()},
                                  **{"order__" + k: menus[k] for k in (
                                      "average_ordering", "graph", "paired_distant",
                                      "registered_dominance")})
                if defer:
                    # Carry the checked proposal inputs to the single worker
                    # owning this exact gallery, without transferring a model.
                    import numpy as np
                    if session.mode != "frozen" or session.fold is not None or packet.role is not None:
                        raise ValueError("Expected a fresh unlabelled molecular packet.")
                    fields.update(design=packet.x, names=np.asarray(packet.names, dtype="U"),
                                  entry=packet.components["registered"][0])
                else:
                    fields.update(expert=expert.eligible, base=expert.order)
                t.write_stage(fields, stage="molecular" if defer else "phase",
                              model="historical", mode=req.mode, n=req.size,
                              request_sha256=req.raw_sha256, labels=0, role="fresh", bridge=seal)
        finally:
            self._busy = False
            clock["total"] = perf_counter() - start

    def close(self):
        if not self._closed:
            import prepare26
            self._closed = True
            self._session = self._donors = self._tables = None
            prepare26.expert.cache_clear()
            self._life.close()
            gc.collect()
