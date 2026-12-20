"""GPU prediction from SMILES with the two full research policies."""

from __future__ import annotations

import os
from pathlib import Path
import sys

import numpy as np

CONFIGURATIONS = ("leader", "specific_witness", "both")


def bind(root, native=None, nomination_python=None):
    """Configure one worker. Phase XIII and XV cache immutable bank tables."""
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled for the research model.")
    root = Path(root).expanduser().resolve(strict=True)
    old = sys.modules.get(__package__ + "._stack._location")
    if old is not None and old._DATA != root:
        raise ValueError(
            "This process has already opened another model root. Start a new worker."
        )
    os.environ["AIGIS_ROOT"] = str(root)
    for key, value in (
        ("AIGIS_NATIVE", native),
        ("AIGIS_NOMINATION_PYTHON", nomination_python),
    ):
        value = value or os.environ.get(key)
        if value is None:
            raise ValueError(f"Set {key} or supply it to Predictor.")
        # Resolve the parent but preserve a venv Python symlink on Linux.
        path = Path(value).expanduser().absolute()
        if (
            key == "AIGIS_NATIVE"
            and not path.is_dir()
            or key != "AIGIS_NATIVE"
            and not path.is_file()
        ):
            raise FileNotFoundError(path)
        os.environ[key] = str(path)
    return root


def stable_ten(q, t, admission, priority):
    """Resolve ties with the original proposal order, then with the admission order."""
    q, t = np.asarray(q), np.asarray(t)
    admission, priority = np.asarray(admission), np.asarray(priority)
    if (
        q.ndim != 1
        or not len(q)
        or q.dtype.kind not in "iu"
        or t.dtype.kind not in "iu"
        or not (q.shape == t.shape == admission.shape == priority.shape)
        or q[0] != 0
        or (q[1:] < q[:-1]).any()
        or (np.diff(q) > 1).any()
        or not np.isfinite(admission).all()
        or not np.isfinite(priority).all()
    ):
        raise ValueError("Invalid, non-finite or unsorted candidate panel")
    starts = np.r_[0, np.flatnonzero(np.diff(q)) + 1, len(q)]
    if np.min(np.diff(starts)) < 10:
        raise ValueError("Too few nominees")
    selected = []
    for a, b in zip(starts, starts[1:]):
        keep = a + np.argsort(-admission[a:b], kind="stable")[:10]
        selected.append(keep[np.argsort(-priority[keep], kind="stable")])
    rows = np.asarray(selected)
    return t[rows], admission[rows], priority[rows]


class Predictor:
    """One full-capacity predictor per visible GPU. All returned scores are relative."""

    def __init__(
        self,
        root,
        *,
        native=None,
        nomination_python=None,
        w_cache=None,
        configuration="specific_witness",
        threads=4,
        device="cuda:0",
        witness_dir=None,
    ):
        if configuration not in CONFIGURATIONS:
            raise ValueError(f"Expected one of {CONFIGURATIONS}")
        if not isinstance(threads, int) or threads < 1:
            raise ValueError("threads must be a positive integer")
        if np.__version__ != "2.4.6":
            raise RuntimeError(
                "The Broad and General research path requires NumPy 2.4.6."
            )
        self.root = bind(root, native, nomination_python)
        import torch
        from . import catalogue, molecular
        from .molecular.encoders import matmul
        from ._stack import branches, cascade

        if torch.device(device).type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("AIGIS Phase XV needs a CUDA-capable worker.")
        self.device = torch.device(device)
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.configuration = configuration
        self.axis = catalogue(self.root)
        self.has_witness = configuration != "leader"
        with torch.cuda.device(self.device), matmul("high"):
            self.encoder = molecular.MolecularEngine(
                self.root, device=self.device, w_cache=w_cache
            )
            self.branches = branches.Branches(threads)
            self.candidates = cascade.CandidateStack(threads)
            self.stack = cascade.RankStack(
                threads, device=self.device, development=self.has_witness
            )
            if self.has_witness:
                from .witness import Witness
                from ._stack.nominations import top14

                self.witness = Witness(
                    self.root, device=self.device, directory=witness_dir, supply=top14
                )

    def _targets(self, ids, entry, score, *, before=None, acceptance=None):
        if (
            len(ids) != 10
            or len(set(ids)) != 10
            or np.min(ids) < 0
            or np.max(ids) >= len(self.axis)
            or not self.axis.both.values[ids].all()
            or not np.isfinite([entry, score]).all()
        ):
            raise ValueError("Inconsistent final ten")
        items = []
        for i, x in enumerate(ids):
            row = self.axis.iloc[int(x)]
            item = dict(
                rank=i + 1,
                protein_index=int(x),
                chembl_target=row.target,
                uniprot=row.accession,
                gene=row.symbol,
                admission=float(entry[i]),
                priority=float(score[i]),
            )
            if before is not None:
                item["rank_before_dose"] = int(np.flatnonzero(before == x)[0]) + 1
                item["witness_acceptance"] = float(acceptance[i])
            items.append(item)
        return items

    def _batch(self, smiles):
        import torch
        from .molecular.encoders import matmul
        from ._stack.development import response_inputs

        with torch.cuda.device(self.device), torch.inference_mode(), matmul("high"):
            features = self.encoder.encode(smiles)
            five = features.packed
            m, hits = self.branches(five)
            mol = self.encoder.predict(features, m["wide_rank"], m["aigis_expand"])
            coords = self.candidates.propose(five, m, mol)
            q, t, h, *_, bio = coords
            data, evidence = self.candidates.first(five, m, hits, mol, coords)
            packet, primary = self.stack.rank(
                m, q, t, h, data, evidence, bio, mol, development=self.has_witness
            )
            ids, adm, prior = stable_ten(q, t, *packet[-1]["leader"])
            if self.has_witness:
                batch = response_inputs(packet, primary, five)
                # Historical source bank. Never use the separate early horizon for new molecules.
                witnessed = self.witness.predict_details(batch, cohort="23")
            counts = np.bincount(q)
            result = []
            for i in range(len(smiles)):
                hit = dict(n_candidates=int(counts[i]), configurations={})
                if self.configuration != "specific_witness":
                    hit["configurations"]["leader"] = self._targets(
                        ids[i], adm[i], prior[i]
                    )
                if self.has_witness:
                    chosen = witnessed.targets[i]
                    match = chosen[:, None] == witnessed.nominees[i, None, :]
                    if not np.all(match.sum(axis=1) == 1):
                        raise ValueError("Misaligned measured-response targets")
                    idx = match.argmax(axis=1)
                    hit["configurations"]["specific_witness"] = self._targets(
                        chosen,
                        witnessed.entry[i, idx],
                        witnessed.scores[i],
                        before=witnessed.before_dose[i],
                        acceptance=witnessed.acceptance[i, idx],
                    )
                result.append(hit)
        return result

    def predict(self, smiles):
        """Return one prediction. The dose step can change rank without changing the priority logit."""
        if not isinstance(smiles, str):
            raise TypeError("predict accepts one SMILES. Use predict_many for a batch.")
        return self._batch([smiles])[0]

    def predict_many(self, smiles, *, batch_size=128):
        """Yield results in input order. The model always chooses ten targets per input."""
        from itertools import islice

        if isinstance(smiles, str) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("Provide a sequence of SMILES and a positive batch size.")
        iterator = iter(smiles)
        while block := list(islice(iterator, batch_size)):
            yield from self._batch(block)
