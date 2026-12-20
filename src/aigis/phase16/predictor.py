"""Full research predictor from SMILES, with individual and explicit molecular-series policies."""

from pathlib import Path

import numpy as np


def selected_features(packet, primary, fingerprints, witness=None):
    """Recover the two rankers' common 32 anchored candidates before any peer input."""
    from ..phase15._stack.development import response_inputs
    from ..phase15.witness.history import Candidates

    inputs = response_inputs(packet, primary, fingerprints)
    table = Candidates.build(inputs, cohort="23")
    z = {key: values[table.chosen].astype("f") for key, values in table.raw.items()}
    z.update(
        ids=table.core.astype("i2"),
        src=packet[6].astype("f"),
        broad=table.broad,
        general=table.general,
        dist=np.column_stack(
            [inputs["dist" + k] for k in ("B", "C", "P23", "W")]
        ).astype("f"),
    )
    if witness is not None:
        from .historical import history_features

        z.update(history_features(table, witness))
    return z


class SeriesPredictor:
    """Construct a high-capacity predictor on a worker with the complete Phase XV environment.

    Call predict_many for independent predictions and predict_series to explicitly
    share predicted evidence across an unlabelled set of compounds.
    """

    def __init__(
        self,
        root,
        *,
        native,
        heads,
        nomination_python,
        series_native=None,
        w_cache=None,
        transfer=None,
        device="cuda:0",
        threads=2,
    ):
        from ..phase15.predictor import bind

        if np.__version__ != "2.4.6":
            raise RuntimeError(
                "Load the full Phase XV research environment with NumPy 2.4.6."
            )
        self.root = bind(root, native, nomination_python)
        import torch

        from ..phase15 import catalogue, molecular
        from ..phase15._stack import branches, cascade
        from ..phase15.molecular.encoders import matmul
        from .heads import EvidenceModel

        self.device = torch.device(device)
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("The full molecular stack needs CUDA")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.witness = None
        self.axis = catalogue(self.root)
        self.heads = EvidenceModel(
            Path(heads), series_native or native, threads=threads, transfer=transfer
        )
        with torch.cuda.device(self.device), matmul("high"):
            self.encoder = molecular.MolecularEngine(
                self.root, device=self.device, w_cache=w_cache
            )
            self.branches = branches.Branches(threads)
            self.candidates = cascade.CandidateStack(threads)
            self.stack = cascade.RankStack(
                threads, device=self.device, development=True
            )

    def _encode(self, smiles):
        import torch

        from ..phase15.molecular.encoders import matmul

        with torch.cuda.device(self.device), torch.inference_mode(), matmul("high"):
            features = self.encoder.encode(smiles)
            five = features.packed
            m, hits = self.branches(five)
            mol = self.encoder.predict(features, m["wide_rank"], m["aigis_expand"])
            coords = self.candidates.propose(five, m, mol)
            q, t, h, *_, bio = coords
            data, evidence = self.candidates.first(five, m, hits, mol, coords)
            packet, primary = self.stack.rank(
                m, q, t, h, data, evidence, bio, mol, development=True
            )
            selected = selected_features(packet, primary, five, self.witness)
            return (
                selected,
                five,
                np.ascontiguousarray(mol.h.reshape(len(smiles), -1), dtype="f2"),
            )

    def _predict(self, blocks, series):
        from ..phase15.molecular.dose import order
        from .heads import pool_output

        fragments = [self._encode(block) for block in blocks]
        if not fragments:
            return
        inputs = {
            k: np.concatenate([z[k] for z, _, _ in fragments]) for k in fragments[0][0]
        }
        x = np.concatenate([f for _, f, _ in fragments])
        h = np.concatenate([v for _, _, v in fragments])
        del fragments
        for sl, ids, values, peer in self.heads.scores(
            inputs, x, h, series=series, device=self.device
        ):
            before, logits = pool_output(ids, values)
            targets = before.copy()
            for name, mask in (("series", peer), ("single", ~peer)):
                if mask.any():
                    targets[mask] = order(
                        self.root,
                        x[sl][mask],
                        before[mask],
                        logits[mask, :, 1],
                        cohort="new",
                        beta=self.heads.dose[name],
                    )
            if not self.axis.both.values[targets].all():
                raise ValueError("A prediction left the common protein catalogue")
            for i, row in enumerate(targets):
                result = []
                for r, t in enumerate(row):
                    k = int(np.flatnonzero(before[i] == t)[0])
                    item = self.axis.iloc[int(t)]
                    result.append(
                        {
                            "rank": r + 1,
                            "protein_index": int(t),
                            "chembl_target": item.target,
                            "uniprot": item.accession,
                            "gene": item.symbol,
                            "admission": float(logits[i, k, 0]),
                            "priority": float(logits[i, k, 1]),
                            "rank_before_dose": k + 1,
                        }
                    )
                yield {
                    "mode": "series" if peer[i] else "single",
                    "candidates": int((ids[i] >= 0).sum()),
                    "targets": result,
                }

    @staticmethod
    def _blocks(smiles, batch_size):
        from itertools import islice

        if isinstance(smiles, str) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("Supply a sequence of SMILES and a positive batch size")
        it = iter(smiles)
        while row := list(islice(it, batch_size)):
            yield row

    def predict(self, smiles):
        if not isinstance(smiles, str):
            raise TypeError("Expected a SMILES string")
        return next(self.predict_many([smiles]))

    def predict_many(self, smiles, *, batch_size=128):
        """Predict independently. Other queries supply no additional evidence."""
        for block in self._blocks(smiles, batch_size):
            yield from self._predict([block], False)

    def predict_series(self, smiles, *, batch_size=128):
        """Predictions depend on the entire supplied series, independent of encoding chunks."""
        yield from self._predict(self._blocks(smiles, batch_size), True)


class HistorySeriesPredictor(SeriesPredictor):
    """Use the fitted historical reference library for both individual and series inputs.

    For a single structure this follows specific_witness exactly. Series inference adds
    up to 24 candidates from peer predictions and uses a separately fitted history policy.
    """

    def __init__(self, root, *, history_policy, witness_dir=None, **options):
        from .historical import read_policy

        coeff, beta = read_policy(history_policy)
        super().__init__(root, **options)

        from ..phase15._stack.nominations import top14
        from ..phase15.witness import Witness

        self.witness = Witness(
            self.root, device=self.device, directory=witness_dir, supply=top14
        )
        self.heads.use_history = True
        self.heads.weights["series"] = coeff
        self.heads.dose.update(single=5.0, series=beta)
