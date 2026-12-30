"""Resident exact molecular prefix for the Windows learned prediction worker.

One trusted installation and one serialized client per worker. The fitted
weights, donor graphs and protein transforms persist, never a query's slate.
Initialise before any use of CUDA or of PyTorch's inter-op pool.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from copy import copy
from functools import partial
import gc
import os
from pathlib import Path
import shutil
import stat
import sys
import time
from types import SimpleNamespace

import numpy as np

from research.phase20.interface import checked_json, digest
from research.phase20.runtime import RESIDENT, installation
from .fast_encoder_graph import GraphCache, PackedGraphs
from .fast_encoder_cuda import Accelerator
from .fast_encoder_heads import Heads
from .fast_encoder_nomination import Nominations
from .fast_encoder_project import Projection
from .fast_encoder_search import DIGEST, SOURCES, Search
from .fast_encoder_sources import direct, nominate, rank_stack
from .historical import _request
from .installation import check_sources, file_sha
from .local_specialist import inventory


_GIB = 1 << 30


class _DesktopSeal:
    """Reuse the desktop full-hash inventory, checking identity on every use."""

    def __init__(self, path, *, offline=False):
        self.path = Path(path).resolve(strict=True)
        self.options = checked_json(self.path.read_bytes())
        self.config_hash = file_sha(self.path)
        self.root = Path(self.options["assets"]).resolve(strict=True)
        self.seal = self.path.parent / "verified.json"
        runtime = Path(self.options["torch_python"]).samefile(sys.executable)
        if offline:
            runtime |= Path(self.options["chemistry_python"]).samefile(sys.executable)
        if (not __debug__ or os.getenv("PBS_JOBID") or os.name != "nt" or not runtime
                or file_sha(self.seal) != self.options["verified_sha256"]):
            raise ValueError("Use the sealed local CUDA installation.")
        self.files = checked_json(self.seal.read_bytes())["files"]
        if {k: v["sha256"] for k, v in self.files.items()} != inventory(self.path.parent, self.root):
            raise ValueError("Incomplete specialist inventory.")
        self.observed = tuple((self.root / k, v["stat"]) for k, v in self.files.items())
        self.check()

    def check(self):
        if file_sha(self.path) != self.config_hash or file_sha(self.seal) != self.options["verified_sha256"]:
            raise ValueError("Changed specialist configuration.")
        for path, expected in self.observed:
            actual = path.lstat()
            if (not stat.S_ISREG(actual.st_mode)
                    or [actual.st_size, actual.st_mtime_ns, actual.st_ino] != expected):
                raise ValueError("Changed private specialist asset. Recheck the installation.")

    def proof(self, config):
        from contract20 import FILE, ORDER, META, check, need

        source = config.path("source")
        pack = checked_json(check(source / "aigis/phase15/configs/inference.json", FILE, lf=True).read_bytes())
        check(source / "aigis/phase17/stacked.py", ORDER, lf=True)
        cache = checked_json(check(config.path("graph_cache") / "manifest.json", META).read_bytes())
        seen = set()
        total = 0
        for row in pack["files"]:
            key = "WORK/resources/" + row["path"]
            item = self.files[key]
            need(key not in seen and item["sha256"] == row["sha256"]
                 and item["stat"][0] == row["bytes"], "Mismatched historical asset.")
            seen.add(key)
            total += row["bytes"]
        w = self.files["WORK/phase17/input/graph_cache/w_graph.npy"]
        need(pack["role"] == "inference" and len(seen) == 870 and total == 10187570480,
             "Incomplete fitted molecular bundle.")
        need(w["sha256"] == cache["sha256"] and w["stat"][0] == 6089072768, "Unexpected W bank.")
        return dict(manifest=FILE, order=ORDER, cache=cache["sha256"],
                    receipt="desktop-seal-v1", files=len(seen), bytes=total)


def build_cache(config, cache):
    """Build a private ~5.3 GiB lossless GPU upload cache and return its index SHA-256."""
    from .fast_encoder_graph import build

    seal = _DesktopSeal(config, offline=True)
    check_sources()
    library = Search()
    try:
        return build(seal, cache, library)
    finally:
        library.close()


class _Tree:
    """Skip only bit-identical copies of a padded query in a row-wise tree."""

    def __init__(self, tree, actual, width):
        self.tree, self.actual, self.width = tree, actual, width

    def feature_name(self):
        return self.tree.feature_name()

    def predict(self, x, **opts):
        n, width = self.actual, self.width
        if n < width and x.ndim == 2 and len(x) % width == 0 and x.flags.c_contiguous:
            step = len(x) // width
            rest = x[n * step:].view("u1").reshape(width - n, -1)
            first = x[:step].view("u1").reshape(1, -1)
            if np.all(rest == first):
                scores = self.tree.predict(x[:n * step], **opts)
                return np.concatenate([scores, np.tile(scores[:step], width - n)])
        return self.tree.predict(x, **opts)


class _Scans:
    """Place real molecules in the old fixed-width source tiles before padding.

    Source heads reduce over views, models, ligands or proteins within a
    query. The molecular encoder and proposal groups retain singleton calls.
    """

    def __init__(self, entry, packed, found, early=None):
        from source_kernels20 import Standard, WIDTHS

        hits, wide, self.groups = found
        self.packed = packed
        branch = copy(entry.branches)
        branch.retrieve = lambda _: (hits, wide)
        source = Standard(branch, exact=False, fixed=True)
        if len(packed) <= 32:
            source.nominate = partial(nominate, source, early=early)
        else:
            branch.trees = {k: _Tree(v, len(packed), WIDTHS["broad"]) for k, v in branch.trees.items()}
        self.panel, self.near = source(packed)

    def at(self, j, five):
        sl = slice(j, j + 1)
        np.testing.assert_array_equal(self.packed[sl], five)
        m = {k: a[sl].copy() for k, a in self.panel.items()}
        pairs = {k: (ids[sl].copy(), sim[sl].copy()) for k, (ids, sim) in self.near.items()}
        return m, pairs

    def evidence(self, j):
        return np.stack([self.groups[k][j] for k in SOURCES])


def _share_broad(torch, entry, keys):
    """Share immutable Broad state after exact checks, preserving each caller's key order.

    Both legacy loaders independently construct the same six all-era
    networks. Their keys and consumption order differ, as do the candidate
    axes and subsequent normalisations. Only the loaded module is shared.
    """
    donors = entry.branches.networks
    heads = entry.proposal.old[0]
    released = 0
    for full in keys:
        name = full.rsplit("_", 1)[0]
        if name not in heads or full not in donors:
            continue
        src, dst = donors[full], heads[name]
        if (src is dst or type(src) is not type(dst) or src.p != dst.p
                or any(m.training for net in (src, dst) for m in net.modules())):
            continue
        a, b = src.state_dict(), dst.state_dict()
        if a.keys() == b.keys() and all(
            x.shape == b[k].shape and x.dtype == b[k].dtype and x.device == b[k].device
            and x.stride() == b[k].stride()
            and torch.equal(x.reshape(-1).view(torch.uint8), b[k].reshape(-1).view(torch.uint8))
            for k, x in a.items()
        ):
            heads[name] = src
            released += sum(x.numel() * x.element_size() for x in b.values())
    return released


class FastEncoder:
    """Create once in the authenticated operator's CUDA process. Calls are serial."""

    def __init__(self, specialist_json_path, *, event=print, threads=None, native_dir=None,
                 scratch=None, cache=None, cache_sha256=None, compact=False):
        start = self._start = time.monotonic()
        self.event = event
        self.stack = ExitStack()
        self.search = self.helper = self.graphs = self.worker = self.archive = self.cache = None
        self.projection = self.heads = None
        self._try_graphs = True
        self.compact = compact
        self.last_stats = {}
        try:
            self.seal = _DesktopSeal(specialist_json_path)
            if (cache is None) != (cache_sha256 is None):
                raise ValueError("Supply both a trusted graph cache directory and its index SHA-256.")
            self.cache = GraphCache(self.seal, cache, cache_sha256) if cache is not None else None
            check_sources()
            if native_dir is None:
                native_dir = self.stack.enter_context(installation(RESIDENT))
            native_dir = Path(native_dir).resolve(strict=True)
            if str(native_dir) not in sys.path:
                sys.path.insert(0, str(native_dir))
                self.stack.callback(sys.path.remove, str(native_dir))
            import contract20
            import population_service20 as policy
            if any(Path(mod.__file__).resolve().parent != native_dir for mod in (policy, contract20)):
                raise ValueError("Ambiguous molecular engine installation.")
            policy.check_encoder()
            options = self.seal.options
            chem = Path(options["chemistry_python"]).resolve(strict=True)
            work = self.seal.root / "WORK"
            count = options.get("threads", 4) if threads is None else threads
            if type(count) is not int or not 1 <= count <= 12:
                raise ValueError("Invalid desktop thread count.")
            import aigis
            self.config = cfg = contract20.Config(
                mode="frozen", device="cuda:0", threads=count,
                assets=str(work / "resources"), native=str(work / "native"),
                graph_cache=str(work / "phase17/input/graph_cache"),
                nomination_python=str(chem), source=str(Path(aigis.__file__).resolve().parents[1]),
                python_extra=(str(chem.parents[1] / "Lib/site-packages"),),
            )
            cfg.install()
            self.proof = self.seal.proof(cfg)
            self.helper = Nominations(cfg)
            with ThreadPoolExecutor(max_workers=1) as pool:
                building = pool.submit(Search, scratch)
                try:
                    self._load(policy, building)
                finally:
                    self.search = building.result()
            self.helper.configure(self.worker.default.proposal.head.bank)
            self.search.device = Accelerator(self.worker.torch, self.device, self._trace)
            self.search.retain = not self.compact
            self.startup_seconds = round(time.monotonic() - start, 4)
            self._trace("ready")
        except BaseException:
            self.close()
            raise

    def _trace(self, *args):
        self.event(f"ENCODE {time.monotonic() - self._start:.3f} " + " ".join(map(str, args)))

    @contextmanager
    def _settings(self, *, initialize=False):
        import torch
        from threadpoolctl import threadpool_limits
        from encode20 import deterministic

        threads = torch.get_num_threads()
        deterministic_before = torch.are_deterministic_algorithms_enabled()
        warn = torch.is_deterministic_algorithms_warn_only_enabled()
        try:
            if initialize:
                _, self.device = deterministic(self.config)
                torch.cuda.set_per_process_memory_fraction(.75, self.device)
            else:
                torch.set_num_threads(1)
                torch.use_deterministic_algorithms(True, warn_only=False)
            with threadpool_limits(1, user_api="blas"), torch.cuda.device(self.device):
                yield
        finally:
            torch.set_num_threads(threads)
            torch.use_deterministic_algorithms(deterministic_before, warn_only=warn)

    def _load(self, policy, building):
        from contract20 import legacy_module, BLOCKS, need
        from rdkit import rdBase
        from aigis.phase15 import catalogue, molecular
        from aigis.phase15.predictor import bind
        from population_encode20 import _Proposals, _Placement
        from bounded20 import Search as Indexes

        cfg = self.config
        need(np.__version__ == "2.4.6" and os.getenv("NVIDIA_TF32_OVERRIDE") in (None, "1"),
             "Use the verified NumPy and CUDA policy.")
        self.metadata = policy.metadata(rdBase.rdkitVersion)
        root = bind(cfg.assets, cfg.native, cfg.nomination_python)
        with self._settings(initialize=True):
            import torch
            from aigis.phase15._stack import branches, cascade
            from aigis.phase15.molecular.encoders import Encoders, matmul
            from aigis.phase15.molecular.precompute import _source
            from history_vectors20 import Archive
            from .fast_runtime import headroom

            with matmul("high"):
                entry = SimpleNamespace(root=root, axis=catalogue(root), device=self.device)
                graph_dir = cfg.path("graph_cache")
                # These fitted inventories are independent. Only constructors
                # run concurrently, each on the same explicit device. Join
                # and synchronize before touching any shared prediction state.
                def construct(cls):
                    with torch.cuda.device(self.device):
                        result = cls(cfg.threads)
                        torch.cuda.current_stream(self.device).synchronize()
                        return result

                def vectors():
                    with torch.cuda.device(self.device), torch.inference_mode():
                        model = Encoders(entry.encoder.assets.root, self.device)
                        torch.cuda.current_stream(self.device).synchronize()
                        return model

                with ThreadPoolExecutor(max_workers=4) as pool:
                    branches_ready = pool.submit(construct, branches.Branches)
                    proposal_ready = pool.submit(construct, cascade.CandidateStack)
                    entry.encoder = molecular.MolecularEngine(root, device=self.device, w_cache=graph_dir)
                    self._trace("encoder")
                    info = checked_json((graph_dir / "manifest.json").read_bytes())
                    need(info["source"] == _source(entry.encoder.assets), "W cache registry mismatch.")
                    source = np.load(graph_dir / "w_graph.npy", mmap_mode="r", allow_pickle=False)
                    try:
                        reader = legacy_module("raw_rows19", BLOCKS).Blocks(source)
                    finally:
                        source._mmap.close()
                    need(reader.shape == (743295, 2048), "Wrong W graph shape.")
                    entry.encoder._w_graph = reader
                    self.worker = SimpleNamespace(default=entry, reader=reader, torch=torch, device=self.device,
                                                  config=cfg, matmul=matmul)
                    self.archive = Archive(entry.encoder)
                    self.search = building.result()
                    # Only the original constructors run concurrently. The
                    # precision policy remains unchanged throughout loading.
                    ram, commit = headroom()
                    vectors_ready = pool.submit(vectors) if ram >= 5 and commit >= 8 else None
                    pending = None
                    if self.cache is not None and not self.compact and ram >= 8 and commit >= 18:
                        pending = pool.submit(self._upload)
                    entry.base = rank_stack(cascade, cfg.threads, self.device)
                    self._trace("rank")
                    entry.branches = b = branches_ready.result()
                    self._trace("branches")
                    entry.proposal = proposal_ready.result()
                    if vectors_ready is not None:
                        entry.encoder.encoders = vectors_ready.result()
                    if pending is not None:
                        self._trace("donor preparation", pending.result())
                self._trace("models")
                self.shared_bytes = _share_broad(torch, entry, cascade.expert15.KEYS)
                torch.cuda.empty_cache()
                self._trace("shared Broad bytes", self.shared_bytes)
            entry.proposal, entry.base = _Proposals(entry), _Placement(entry)
            self.indexes = Indexes(b.refs, b.reference, b.threads)
            b.refs = b.reference = None
            self._trace("on-demand memory maps enabled")

    @contextmanager
    def _time(self, name):
        start = time.monotonic()
        yield
        self._stages[name] = round(time.monotonic() - start, 4)

    def _storage(self, selection=None):
        """Reserve space for the fixed-width rankers, including their first call."""
        import population_service20 as policy

        w = self.worker
        if self.graphs is None:
            cuda = w.torch.cuda
            cuda.empty_cache()
            free, total = cuda.mem_get_info()
            available = int(min(free, .75 * total - cuda.memory_allocated()) - 1.8 * _GIB)
            if self._try_graphs and available >= (1 if selection is not None else 5 * _GIB):
                try:
                    self.graphs = PackedGraphs(w, self.archive, self.search, available, self.cache, selection)
                except (MemoryError, OSError, RuntimeError) as error:
                    self._trace("Using original FP32 staging", type(error).__name__)
                    if selection is None:
                        self._try_graphs = False
                if self.graphs is None:
                    gc.collect()
                    cuda.empty_cache()
            if self.graphs is None:
                if available <= 0:
                    raise MemoryError("Insufficient graph memory.")
                return min(int(policy.GIB * _GIB), available)
        return int(policy.GIB * _GIB)

    def _upload(self):
        torch = self.worker.torch
        with torch.cuda.device(self.device), torch.inference_mode():
            stream = torch.cuda.Stream(device=self.device)
            start = time.monotonic()
            with torch.cuda.stream(stream):
                budget = self._storage()
                stream.synchronize()
            return budget, round(time.monotonic() - start, 4)

    def _check_space(self, minimum, message):
        from emit20 import available
        from contract20 import need
        if available() < minimum * _GIB:
            # Drop optional search mappings in this process before applying
            # the same safety threshold. No donor data or model is omitted.
            self.release_pages()
        need(available() >= minimum * _GIB, message)

    def _prepare(self, words, packed):
        from contract20 import need
        from history_encode20 import Request

        entry = copy(self.worker.default)
        entry.proposal = copy(entry.proposal)
        if self.helper is None:
            self.helper = Nominations(self.config)
        # Query chemistry and ligand search share no mutable buffers. In
        # particular, the old encoders retain their singleton matmul shapes.
        with ThreadPoolExecutor(max_workers=1) as pool:
            with self._time("search_and_encode"):
                future = pool.submit(self.search.retrieve, self.indexes, entry.proposal.head.bank, packed)
                features = [entry.encoder.encode([text]) for text in words]
                # A molecular forward temporarily selects the highest
                # precision. Start these independent high-precision-policy
                # heads only after the original setting has been restored.
                early = direct(entry.branches, packed) if len(words) <= 32 else None
                found = future.result()
                self._trace("scanned", len(words))
            upload = pool.submit(self._upload) if self.graphs is None and not self.compact else None
            with self._time("source_heads"):
                scans = _Scans(entry, packed, found, early)
            with self._time("nomination"):
                self.helper.configure(entry.proposal.head.bank)
                work = []
                predictor = entry.encoder.predict
                for j, text in enumerate(words):
                    # The original child reloaded all four donor banks. The
                    # resident helper has already allocated its fitted state
                    # and receives a single ~0.3 MiB maxima table per query.
                    headroom = 1.5 if self.helper.ready else 2.8
                    self._check_space(headroom, "Headroom before single proposal.")
                    entry.proposal.propose = partial(self.helper.propose, groups=scans.evidence(j))
                    entry.encoder = SimpleNamespace(
                        encode=lambda _words, x=features[j]: x, predict=predictor,
                    )
                    work.append(Request(entry, text, j, scans))
                self._trace("proposed", len(work))
            with self._time("graph_wait"):
                if self.compact:
                    # Ask the original archive for the complete dependency
                    # union after nomination. Only those rows need to reside
                    # on the GPU. Per-query reading and summation are unchanged.
                    ceiling = (len(self.archive.cp) + len(self.archive.w)) * 8192
                    [(left, right, a, b)] = self.archive.groups([row.targets for row in work], ceiling)
                    need(left == 0 and right == len(work), "Incomplete historical union.")
                    budget = self._storage((a, b))
                elif upload is None:
                    budget = self._storage()
                else:
                    budget, elapsed = upload.result()
                    self._upload_seconds = elapsed
                self._trace("historical bank validated")
        return work, budget

    def _groups(self, targets, budget):
        if self.graphs is None:
            yield from self.archive.groups(targets, budget)
            return
        # The full lossless bank is resident. Count the logical donor rows
        # once per head tile. No dense copy of that union is allocated.
        for left in range(0, len(targets), 32):
            block = targets[left:left + 32]
            ceiling = sum(len(bank.lookup) for bank in self.graphs.rows) * 8192
            for i, j, a, b in self.archive.groups(block, ceiling):
                yield left + i, left + j, a, b

    def _predict(self, words, packed):
        from contract20 import combine, need
        from emit20 import available

        entry = self.worker.default
        work, budget = self._prepare(words, packed)
        with self._time("evidence_and_ranking"):
            parts, info = [], []
            targets = [row.targets for row in work]
            if self.graphs is not None and self.projection is None:
                self.projection = Projection(self.archive)
                self.heads = Heads(entry, self._trace)
            for left, right, a, b in self._groups(targets, budget):
                # Once packed graphs are resident, no CPU copies of donor
                # matrices are made. Only query-local indices, similarities
                # and a maximum of 32 head rows share transient host space.
                headroom = 1.75 if self.graphs is not None else 2.5
                need(left == len(parts), "Missing historical group.")
                self._check_space(headroom, "Headroom before historical read.")
                mark = time.monotonic()
                rows = self.graphs.rows if self.graphs is not None else self.archive.stage(a, b)
                item = dict(start=left, end=right, C_P23=len(a), W=len(b),
                            bytes=int((len(a) + len(b)) * 8192),
                            read_seconds=round(time.monotonic() - mark, 4))
                if self.graphs is None:
                    for j in range(left, right):
                        need(available() >= 2 * _GIB, "Headroom before independent prediction.")
                        parts.append(work[j].finish(entry, self.archive, rows))
                else:
                    parts.extend(self.heads.finish(entry, work[left:right], self.projection, rows, self.helper.top14))
                del rows
                self._trace("ranked", right)
                item["group_seconds"] = round(time.monotonic() - mark, 4)
                info.append(item)
            need(len(parts) == len(words), "Incomplete molecular batch.")
        return combine(parts), dict(budget=budget, groups=info)

    def encode(self, request_json_path, prefix_directory):
        try:
            return self._encode(request_json_path, prefix_directory)
        finally:
            # A compact bank is query-specific. Retain the fitted models
            # but release that request's row selection even on exceptions.
            if self.compact and self.graphs is not None:
                self.graphs.close()
                self.graphs = None
                self.worker.torch.cuda.empty_cache()

    def _encode(self, request_json_path, prefix_directory):
        from contract20 import ident, durable, need, sha
        from emit20 import Headroom
        from population_encode20 import _repeats, issue
        from population_service20 import ALGORITHM, check_smiles
        from resolved20 import normalize
        from aigis.phase15.molecular.encoders import structures

        self._start = time.monotonic()
        self._stages = {}
        out = Path(prefix_directory)
        need(not out.exists() and not out.is_symlink() and out.parent.is_dir()
             and shutil.disk_usage(out.parent).free > _GIB, "Use a fresh molecular output directory.")
        with self._time("validation"):
            self.seal.check()
            if self.cache is not None:
                self.cache.check()
            _, req = _request(Path(request_json_path))
            words = normalize(req.smiles)
            check_smiles(words)
            need(words == list(req.smiles), "Noncanonical molecular input.")
            key = dict(resources=self.metadata, source=digest(req.molecules()), held_role=None, paired=False)
            self._trace("Verified", len(words))
        w = self.worker
        with self._settings(), Headroom() as peak, w.torch.inference_mode(), w.matmul("high"):
            w.torch.cuda.reset_peak_memory_stats()
            packed = structures(words)[0]
            before = w.reader.rows
            scans = self.search.device.calls
            self._upload_seconds = 0.0
            payload, staging = self._predict(words, packed)
            count = sum(x["W"] for x in staging["groups"])
            if self.graphs is None:
                need(w.reader.rows - before == count, "Incomplete W graph read.")
            np.testing.assert_array_equal(packed, payload["fp"])
            need(words == payload["input_smiles"].tolist(), "Request order changed.")
            duplicates = _repeats(words, payload)
            self.seal.check()
            elapsed = round(time.monotonic() - self._start, 4)
            target = out / "frozen"
            out.mkdir(mode=0o700)
            target.mkdir(mode=0o700)
            verified = dict(self.proof, algorithm=ALGORITHM, code=ident(self.metadata))
            card = issue(target, payload, self.config, verified, kind=ALGORITHM, seconds=elapsed)
            record = dict(request=sha(target / "request.json"), payload=card["packet"]["file"],
                          count=len(words), duplicates=duplicates)
            sources = {p.name: file_sha(p) for p in Path(__file__).parent.glob("fast_encoder*.py")}
            self.last_stats = dict(
                stages=dict(self._stages), startup_seconds=self.startup_seconds,
                graph_bytes=self.graphs.nbytes if self.graphs is not None else 0,
                graph_storage="lossless-words" if self.graphs is not None else "original-fp32",
                compact_graphs=self.compact,
                shared_model_bytes=self.shared_bytes,
                graph_cache_sha256=self.cache.pin if self.cache is not None else None,
                search_sha256=DIGEST, source_sha256=sources,
                gpu_scans=self.search.device.calls - scans,
                overlapped_upload_seconds=self._upload_seconds,
                captured_heads=(sum(x.capture is not None for x in (self.heads.rank.messages, self.heads.rank.mixer))
                                if self.heads is not None else 0),
            )
            manifest = dict(
                key=key, labels=0, molecules=len(words), seconds=elapsed,
                total=round(time.monotonic() - self._start, 4),
                minimum_free_host=peak.minimum, staging=staging,
                peak_cuda=int(w.torch.cuda.max_memory_allocated()), molecular_reads=count,
                versions=dict(numpy=np.__version__, torch=str(w.torch.__version__),
                              cuda=str(w.torch.version.cuda), device=str(w.torch.cuda.get_device_name())),
                roles=dict(frozen=record), acceleration=self.last_stats,
            )
            durable(out / "receipt.json", manifest)
            receipt = sha(out / "receipt.json")
            self._trace("Sealed", receipt, len(words), elapsed)
            return receipt

    def top14(self, mass):
        """Supply the receiver with the same NumPy 1.26.4 tie resolution."""
        if self.helper is not None:
            return self.helper.top14(mass)
        from aigis.phase15._stack.nominations import top14
        return top14(mass)

    def release_pages(self):
        """Drop optional file mappings without evicting models or the GPU bank."""
        if self.search is not None:
            self.search.release_references()

    def shed(self, *, graphs=False, helper=True):
        """Release auxiliary host state and, optionally, the lossless GPU donor bank."""
        self.release_pages()
        if helper and self.helper is not None:
            self.helper.close()
            self.helper = None
        if not graphs and not helper:
            return
        if self.worker is not None:
            if graphs:
                if self.graphs is not None:
                    self.graphs.close()
                    self.graphs = None
                self.projection = self.heads = None
            from aigis.phase15._stack import studywide
            studywide.load.cache_clear()
            gc.collect()
            self.worker.torch.cuda.empty_cache()

    def close(self):
        try:
            if self.helper is not None:
                self.helper.close()
                self.helper = None
            if self.graphs is not None:
                self.graphs.close()
                self.graphs = None
        finally:
            if self.search is not None:
                self.search.close()
            torch = self.worker.torch if self.worker is not None else None
            self.search = self.worker = self.archive = self.indexes = self.projection = self.heads = None
            if torch is not None:
                gc.collect()
                torch.cuda.empty_cache()
            self.stack.close()
