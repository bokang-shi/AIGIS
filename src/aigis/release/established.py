"""Raw established-catalogue inference with inspectable decision evidence.

Reuse the hash-bound kernels. The historical direct adapter emits only an
order. This adapter also preserves the fields from which each order was made.
"""
from __future__ import annotations

from functools import cached_property
import importlib
import os
from pathlib import Path

import numpy as np
from scipy.special import log_expit
from threadpoolctl import threadpool_limits

from research.phase20 import candidate, direct
from research.phase20.interface import JOINT
from research.phase20.joint import check
from research.phase20.selective_kernel import DEPTH, PREFIX, adjust
from research.phase20.selectivity import KERNEL, Neighbours

from .installation import AGREEMENT_ASSETS, AGREEMENT_SOURCE, AXIS, Installation


class _Search:
    """Keep the same historical similarities used by the pinned selector."""
    def __init__(self, scanner):
        self.scanner = scanner

    def similarities(self, fp, mask):
        self.active, self.weak = self.scanner.similarities(fp, mask)
        return self.active, self.weak


def _select(axis, fp, offers, logits, original, scanner):
    """Recover the actual Selective priority of each issued target without a second search."""
    search = _Search(scanner)
    selected = adjust(axis, fp, offers, logits, original, search)
    # Keep the original float32 arithmetic of selective_kernel.adjust. Casting
    # the similarities to Python floats before clipping changes low-order bits.
    rows = np.arange(len(selected))[:, None]
    cols = np.searchsorted(axis, selected)
    active, weak = search.active[rows, cols], search.weak[rows, cols]
    risk = np.minimum(np.clip((weak - .24) / .26, 0, 1),
                      np.clip((weak - active) / .15, 0, 1))
    penalty = 1.6 * risk
    out = []
    for i, ids in enumerate(selected):
        order = np.argsort(-logits[i], kind="stable")
        spacing = log_expit(logits[i, order[:DEPTH]].astype("f8"))
        first = original[i].tolist()
        panel = first + [t for t in offers[i, order] if t not in first][:DEPTH - len(first)]
        evidence = []
        for j, t in enumerate(ids):
            slot = panel.index(t)
            score = float(spacing[slot] - penalty[i, j]) if slot >= PREFIX else None
            evidence.append((score, dict(slot=slot + 1, protected=slot < PREFIX,
                                         active_similarity=float(active[i, j]),
                                         weak_similarity=float(weak[i, j]), risk=float(risk[i, j]))))
        out.append(evidence)
    return selected, out


class Models:
    """Reusable immutable training resources. Per-request fields and graphs stay local."""
    def __init__(self, installation: Installation, *, joint=True):
        self.installation = installation
        self.root = Path(installation.roots["XX"])
        self.threads = installation.threads
        check.check(Path(direct.__file__).parent / "joint", assets=True, instantiate=False)
        self.app = app = importlib.import_module("pair_service20")
        with threadpool_limits(1, user_api="blas"):
            self.library = app.Library(self.root, threads=self.threads) if joint else None
            if self.library is not None:
                if installation.established == "agreement":
                    from . import experimental
                    self.library.chooser = experimental.contacts(
                        self.library.chooser, Path(installation.roots["XXII"]))
                self.molecule = self.library.molecule
            else:
                bundle = app.bundle(self.root, app.DIRECT, app.FORECAST)
                self.molecule = app.origin.Forecasts(bundle, app.FORECAST, threads=self.threads)
            self.names = direct.axis(installation.path(AXIS), self.molecule.axis)
            self.history = direct.history()

    @cached_property
    def primary(self):
        if os.name == "nt":
            from .windows import calibrator
            primary = calibrator(self.root, self.threads)
        else:
            primary = candidate.new_calibrator(candidate.kernel_paths(self.root), self.threads, True)
        if self.installation.established == "agreement":
            from . import experimental
            primary = experimental.molecular(primary, Path(self.installation.roots["XXII"]))
        return primary

    @cached_property
    def secondary(self):
        dirs = self.installation.locations("average")
        paths = tuple(Path(dirs[key]) for key in candidate.PATHS)
        return candidate.new_calibrator(paths, self.threads, False)

    @cached_property
    def scanner(self):
        return Neighbours(self.molecule.scanner.sc)


def _rank(packet, library, scanner, models, *, request=None, admission=None):
    """Evaluate a single molecular panel and optionally one graph over the complete library."""
    f = packet
    installation = models.installation
    args = (f.fp, f.axis, f.head, f.names, f.posterior)
    fields = models.primary.rank(*args)
    offers, logits = fields.offers["assigned"], fields.logits["assigned"]
    folder, pins = candidate.relay_sources()
    blend = candidate.local_sources(folder, {**pins, "combined_calibrations20.py": candidate.COMBINATION},
                                    "combined_calibrations20")
    molecular = blend.molecular
    relay = molecular.relay
    average = installation.established == "average"
    if average:
        other = models.secondary.rank(*args)
        mass = blend.distribution(f, other, fields)
        initial = f.axis[relay.peers.ranked(mass)]
    else:
        mass, initial = molecular.payload(f, offers, logits)
        np.testing.assert_array_equal(initial, fields.orders["assigned"])
    posterior = relay.peers.controls.direct(f.head, f.names, f.posterior)["protein"]
    ranking, decisions = mass, initial
    voters = None
    row_info = [dict() for _ in initial]
    if library is not None:
        network = relay.network(f, library.chooser)
        if network is None:
            raise ValueError("A nonempty approved library requires a peer graph.")
        voters = len(network.graph.reference)
        front, transport = network.front, relay.transport
        message = transport.advance(mass, front, transport.route(front, front))
        ranking = transport.mix(mass, front.trust, message)
        decisions = f.axis[relay.peers.ranked(ranking)]
        decisions[front.trust == 0] = initial[front.trust == 0]
        for i, info in enumerate(row_info):
            info.update(peer_weight=float(front.trust[i]),
                        contributing_peers=int(front.op.indptr[i + 1] - front.op.indptr[i]),
                        shared=bool(front.trust[i] > 0))
    if admission is not None:
        from .admission import integrate
        decisions, ledger = integrate(request, f.positions, models.names, decisions, admission, voters=voters)
        for meta, detail in zip(row_info, ledger, strict=True):
            meta.update(detail)
    selected = decisions
    if scanner is not None:
        chunks, selection = [], []
        for lo in range(0, len(decisions), 160):
            part = slice(lo, lo + 160)
            ids, why = _select(f.axis, f.fp[part], offers[part], logits[part], decisions[part], scanner)
            chunks.append(ids)
            selection.extend(why)
        selected = np.concatenate(chunks)
    notes = []
    for i, order in enumerate(selected):
        row = []
        frozen = list(decisions[i])
        for rank, t in enumerate(order):
            col = np.searchsorted(f.axis, t)
            fields_for_target = dict(retrieval_score=float(posterior[i, col]),
                                     molecular_score=float(mass[i, col]),
                                     ranking_score=float(ranking[i, col]), selection_score=None)
            info = dict(kernel_offer=bool(t in offers[i]),
                        molecular_top_ten=bool(t in initial[i]), balanced_top_ten=bool(t in decisions[i]))
            if admission is not None:
                info["balanced_rank"] = frozen.index(t) + 1 if t in frozen else None
            if scanner is not None:
                fields_for_target["selection_score"], info["selective"] = selection[i][rank]
            row.append((fields_for_target, info))
        notes.append(row)
    return selected, voters, row_info, notes


def predict(request, installation: Installation, scorer=None, *, models=None, admission=None) -> dict:
    """Compute a new guarded request. No supplied candidate set or identity mask."""
    direct.check_profile(request, kernel=True)
    joint = request.mode == JOINT
    average = installation.established == "average"
    if models is None:
        models = Models(installation, joint=joint)
    if models.installation != installation or joint and models.library is None:
        raise ValueError("Incompatible prediction session.")
    app, molecule, names = models.app, models.molecule, models.names
    with threadpool_limits(1, user_api="blas"):
        library = models.library if joint else None
        fp = molecule.generator.chemistry(list(request.smiles))
        raw, neutral = app.origin.aliases.keys(request.smiles, fp)
        approved = direct.clearance(raw, neutral, fp, models.history)
        approved = candidate.screening(models.root, raw, neutral, fp, approved)
        packet = molecule.offer(fp, raw, neutral, approved, role="mean", batch=16)
        if ((packet.use & ~approved).any()
                or not np.array_equal(packet.positions, np.flatnonzero(packet.use))):
            raise ValueError("Invalid release decisions.")
        orders, voters, rows, targets = [], 0 if joint else None, [], []
        if len(packet.positions):
            scanner = models.scanner if request.objective == "selective" else None
            orders, voters, rows, targets = _rank(packet, library, scanner, models, request=request, admission=admission)
    stamp = dict(sources=check.SIGNATURE, mapping=direct.AXIS, history=direct.HISTORY,
                 guard=direct.GUARD, molecular=app.FORECAST, shared=app.BINDING if joint else None,
                 voters=voters, role="mean", submitted=request.size, approved=len(packet.positions),
                 procedure="candidate-average" if average else "candidate-kernel",
                 calibration=candidate.KERNEL_MODEL, support=candidate.KERNEL_INDEX,
                 training_screen=candidate.TRAINING, relay=candidate.CALIBRATED_RELAY if joint else None)
    if average:
        stamp.update(projection=candidate.CALIBRATOR, combination=candidate.COMBINATION)
    agreement = installation.established == "agreement"
    if agreement:
        stamp.update(procedure="candidate-agreement", agreement_source=AGREEMENT_SOURCE,
                     agreement_weights=AGREEMENT_ASSETS, conflict_discount=joint)
    if request.objective == "selective":
        stamp.update(search=dict(kernel=KERNEL, protected=PREFIX, contenders=DEPTH))
    if admission is not None:
        stamp["admission"] = {k: v for k, v in admission.items() if k != "orders"}
    result = direct.deliver_rows(request, packet.positions, orders, names, stamp, scorer)
    for row, extra, items in zip(result["results"], rows, targets, strict=True):
        row["evidence"].update(extra)
        if extra.get("admission") == "learned":
            route = "integrated_joint" if joint and voters > 1 else "integrated_independent"
            if request.objective == "selective":
                route += "_selective"
            row["applied"] = route
            for item in row["targets"]:
                item["evidence"]["ordering"] = route
        elif agreement:
            route = "agreement_relay" if joint and voters > 1 else "agreement_molecular"
            if request.objective == "selective":
                route += "_selective"
            row["applied"] = route
            for item in row["targets"]:
                item["evidence"]["ordering"] = route
        for target, (scores, reason) in zip(row["targets"], items, strict=True):
            target.update(scores)
            target["evidence"].update(reason)
    return result
