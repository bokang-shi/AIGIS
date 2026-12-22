"""Standalone inference with a refitted admission stage and an explicit donor panel.

No other queries or query labels are used. The caller specifies one fit rather
than silently averaging differently trained rotations or release models.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from aigis.phase15.molecular.assets import sha256
from aigis.phase15.witness.history import Candidates, History

from .calibration import Calibrator, blend, recipe, select
from .slates import stitched


@dataclass
class Ranking:
    ids: np.ndarray
    before: np.ndarray
    entry: np.ndarray
    priority: np.ndarray
    admission_slots: np.ndarray


def decide(slate, raw, *, policy, dose_solver=None):
    """Select ten by admission and then apply the optional within-ten dose ordering."""
    e, p = blend(slate, raw, *recipe(policy))
    return finish(slate, e, p, dose_solver)


def finish(slate, e, p, dose_solver=None):
    prior, ix, score = select(slate.ids, e, p)
    chosen = (
        prior if dose_solver is None else np.asarray(dose_solver(prior.copy(), score))
    )
    if chosen.shape != prior.shape or not np.array_equal(
        np.sort(prior, 1), np.sort(chosen, 1)
    ):
        raise ValueError("Dose correction must permute the admitted set")
    reindex = (chosen[:, :, None] == prior[:, None, :]).argmax(2)
    ix = np.take_along_axis(ix, reindex, 1)
    return Ranking(
        chosen, prior, np.take_along_axis(e, ix, 1), np.take_along_axis(p, ix, 1), ix
    )


def _review(slate, e, p, dose_solver, utility, challenger):
    result = finish(slate, e, p, dose_solver)
    if utility is None:
        return result
    from .competition import exchange

    loc = exchange(result.admission_slots, utility, cost=getattr(challenger, "cost", 0.46))
    return Ranking(
        np.take_along_axis(slate.ids, loc, 1),
        result.before,
        np.take_along_axis(e, loc, 1),
        np.take_along_axis(p, loc, 1),
        loc,
    )


class Stack:
    """A single fitted assessment route. Supply previous broad and general fields in memory."""

    def __init__(
        self, history, models, calibrator, *, device, policy="independent", threads=2
    ):
        self.history = history
        self.models = models
        self.calibrator = calibrator
        self.device = device
        self.threads = threads
        recipe(policy)
        self.policy = policy
        self.transfer = None

    @classmethod
    def load(cls, manifest, *, device="cuda", threads=2):
        """Open a private, portable resource index. Input paths are relative to the index."""
        from .ensemble import network

        path = Path(manifest)
        d = json.loads(path.read_text(encoding="utf8"))

        def verify(file):
            name = path.parent / file["file"]
            if sha256(name) != file["sha256"]:
                raise ValueError("Inconsistent private resource: " + name.name)
            return name

        if d["version"] != 1:
            raise ValueError("Unknown model format")
        hist = History.load(verify(d["history"]))
        if (
            len(hist) != d["n_donors"]
            or np.any(hist.fold == d["excluded"])
            or np.any(hist.bank != 0)
        ):
            raise ValueError("Incorrect reference cohort")
        protein = None
        if "protein" in d:
            from .bound import descriptors

            protein = descriptors(verify(d["protein"]), d["protein"]["key"])
        models = {}
        for family, values in d["models"].items():
            models[family] = []
            for v in values:
                key = v["pair"]
                if key is not None:
                    from .rotation import Allocation

                    if d["excluded"] not in Allocation.by_pair(key).pair:
                        raise ValueError("The trained expert saw the evaluation fold")
                models[family].append(
                    network(verify(v), device, expected_fold=key, protein=protein)
                )
        index = verify(d["learner"])
        for row in d["heads"]:
            if verify(row).parent.resolve() != index.parent.resolve():
                raise ValueError("The tree collection spans several folders")
        learner = Calibrator.load(index.parent)
        if [m["head"] for m in d["heads"]] != list(learner.models):
            raise ValueError("Different ranking models in the calibration manifest")
        return cls(
            hist, models, learner, device=device, policy=d["policy"], threads=threads
        )

    def _panel(self, batch, graph, language, *, supply=None, neighbors=None):
        from .ensemble import outputs

        if not isinstance(batch, Candidates):
            raise TypeError("Expected a Broad-General candidate table")
        if not np.all(self.history.eligible[batch.t]):
            raise ValueError("Target outside the shared selection axis")
        result = outputs(
            self.models, batch.fp, graph, language, self.history.eligible, self.device
        )
        slate = stitched(batch, self.history, neighbors, result, supply=supply)
        pred = self.calibrator.score(slate, threads=self.threads)
        return slate, pred

    def predict(
        self,
        batch,
        graph,
        language,
        *,
        supply=None,
        neighbors=None,
        dose_solver=None,
        source=None,
    ):
        """Given pre-pair candidates and frozen ligand vectors, regenerate the full panel."""
        slate, pred = self._panel(batch, graph, language, supply=supply, neighbors=neighbors)
        if self.transfer is not None:
            e, p, utility = self.transfer.compute(
                slate,
                batch,
                graph,
                language,
                pred,
                **({} if source is None else {"source": source}),
            )
            return _review(slate, e, p, dose_solver, utility, getattr(self.transfer, "challenge", None))
        return decide(slate, pred, policy=self.policy, dose_solver=dose_solver)


class Predictor:
    """A single-query GPU predictor for the nested research model."""

    def __init__(
        self,
        root,
        manifest,
        *,
        device="cuda:0",
        w_cache=None,
        native=None,
        nomination_python=None,
        threads=4,
    ):
        from aigis.phase15.predictor import bind

        if np.__version__ != "2.4.6":
            raise RuntimeError(
                "Run the Broad and General branches in the full NumPy 2.4.6 environment"
            )
        self.root = bind(root, native, nomination_python)
        import torch

        from aigis.phase15 import catalogue, molecular
        from aigis.phase15._stack import branches, cascade
        from aigis.phase15.molecular.encoders import matmul

        if torch.device(device).type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("The Broad and General input stage requires CUDA")
        self.device = torch.device(device)
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.axis = catalogue(self.root)
        with torch.cuda.device(self.device), matmul("high"):
            self.encoder = molecular.MolecularEngine(
                self.root, device=self.device, w_cache=w_cache
            )
            self.branches = branches.Branches(threads)
            self.proposal = cascade.CandidateStack(threads)
            self.base = cascade.RankStack(threads, device=self.device, development=True)
            self.manifest = Path(manifest).resolve()
            self.model = Stack.load(manifest, device=self.device, threads=threads)
            self._refinement = None
        if not np.array_equal(self.axis.both.values, self.model.history.eligible):
            raise ValueError("Wrong nomination catalogue")

    def with_memory(self, development, library, *, competition=None):
        """Enable ligand and study retrieval against the same history as the fitted model."""
        from .memory import Transfer

        self.model.transfer = Transfer.load(
            self.model,
            self.root,
            self.manifest,
            development,
            library,
            challenge=competition,
        )
        self._refinement = None
        return self

    def with_witness(self, directory):
        """Use the historical ensemble on new queries only, after enabling memory."""
        from aigis.phase15.witness.predict import Witness

        if self.model.transfer is None:
            raise ValueError("Enable the molecular donor library first")
        witness = Witness(self.root, directory=directory, device=self.device)
        if not np.array_equal(witness.history.eligible, self.model.history.eligible):
            raise ValueError("Training and witness prediction catalogues differ")
        self.model.transfer.witness = witness
        return self

    def with_local(self, directory, coefficients, *, policy="supported", fold=-1):
        """Use the seven local pharmacology models after the history scorer."""
        from .local import Local

        if self.model.transfer is None or self.model.transfer.witness is None:
            raise ValueError("Load memory and the historical witness first")
        self.model.transfer.local = Local.load(
            directory,
            coefficients,
            policy=policy,
            fold=fold,
            threads=self.model.threads,
        )
        return self

    def with_refinement(self, index, development, library, *, rerank=True):
        """Enable the two-bank review. Use rerank=False for lower-rank admission alone."""
        from .panel_review import PanelReview

        self._refinement = PanelReview(self, index, development, library, rerank=rerank)
        return self

    def without_refinement(self):
        """Return to the original single-bank predictor without reloading its assets."""
        self._refinement = None
        return self

    def _score(self, smiles):
        import torch

        from aigis.phase15._stack.development import response_inputs
        from aigis.phase15._stack.nominations import top14
        from aigis.phase15.molecular.dose import order
        from aigis.phase15.molecular.encoders import matmul

        with torch.cuda.device(self.device), torch.inference_mode(), matmul("high"):
            x = self.encoder.encode(smiles)
            five = x.packed
            m, hits = self.branches(five)
            mol = self.encoder.predict(x, m["wide_rank"], m["aigis_expand"])
            coords = self.proposal.propose(five, m, mol)
            q, t, h, *_, bio = coords
            data, evidence = self.proposal.first(five, m, hits, mol, coords)
            packet, primary = self.base.rank(
                m, q, t, h, data, evidence, bio, mol, development=True
            )
            batch = Candidates.build(
                response_inputs(packet, primary, five), cohort="23"
            )

            def dose(ids, score):
                return order(
                    self.root, five, ids, score, cohort="23", variant="count", beta=4.5
                )

            scorer = self.model if self._refinement is None else self._refinement
            return scorer.predict(
                batch, x.graph, x.text, supply=top14, dose_solver=dose, source=packet[6]
            )

    def predict(self, smiles):
        if not isinstance(smiles, str) or not smiles.strip():
            raise ValueError("Supply one SMILES string")
        rank = self._score([smiles])
        rows = []
        for j, t in enumerate(rank.ids[0]):
            label = self.axis.iloc[int(t)]
            previous = np.flatnonzero(rank.before[0] == t)
            rows.append(
                {
                    "rank": j + 1,
                    "protein_index": int(t),
                    "chembl_target": label.target,
                    "uniprot": label.accession,
                    "gene": label.symbol,
                    "before_dose": 1 + int(previous[0]) if previous.size else None,
                    "entry": float(rank.entry[0, j]),
                    "priority": float(rank.priority[0, j]),
                }
            )
        return rows
