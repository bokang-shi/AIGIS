"""Molecule input and the five RDKit views used for reference retrieval."""

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator as fg

KEYS = ["r2", "feat", "path", "pairs", "torsion"]


def clean_smiles(smiles: str) -> str:
    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError("Supply a nonempty SMILES string.")
    text = smiles.strip()
    if any(c.isspace() for c in text):
        raise ValueError("Use a single SMILES string without a name or spaces.")
    return text


def fingerprints(smiles):
    m = Chem.MolFromSmiles(smiles)
    if m is None or m.GetNumAtoms() == 0:
        raise ValueError("Invalid or empty SMILES")
    gen = [
        fg.GetMorganGenerator(radius=2, fpSize=2048),
        fg.GetMorganGenerator(
            radius=2,
            fpSize=2048,
            atomInvariantsGenerator=fg.GetMorganFeatureAtomInvGen(),
        ),
        fg.GetRDKitFPGenerator(maxPath=6, fpSize=2048),
        fg.GetAtomPairGenerator(fpSize=2048, includeChirality=True),
        fg.GetTopologicalTorsionGenerator(fpSize=2048, includeChirality=True),
    ]
    return [g.GetFingerprint(m) for g in gen]


def dice_scores(query, bank):
    """Zero overlap if the query fingerprint is empty."""
    vals = np.array(
        [
            DataStructs.BulkDiceSimilarity(m, r)
            for m, r in zip(query, bank, strict=True)
        ],
        dtype="f",
    )
    for row, fp in zip(vals, query, strict=True):
        if not fp.GetNumOnBits():
            row[:] = 0.0
    return vals
