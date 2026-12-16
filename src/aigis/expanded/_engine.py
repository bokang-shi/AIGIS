"""CPU forward pass for the three frozen multi-task heads. No training dependency."""

import numpy as np
from rdkit import Chem
from scipy.special import expit, log_expit, softmax

from .._molecule import clean_smiles, fingerprints

TASKS = ("general", "affinity", "inhibition")


def inputs(smiles):
    """Use one organic parent and the original five 2,048-bit views."""
    text = clean_smiles(smiles)
    mol = Chem.MolFromSmiles(text)
    if mol is None or not mol.GetNumAtoms():
        raise ValueError("Invalid or empty SMILES.")
    fragments = Chem.GetMolFrags(mol, asMols=True)
    parents = [m for m in fragments if any(a.GetAtomicNum() == 6 for a in m.GetAtoms())]
    if len(parents) != 1:
        raise ValueError("Supply exactly one carbon-containing molecule.")
    parent = parents[0]
    if not 5 <= parent.GetNumHeavyAtoms() <= 110:
        raise ValueError("The expanded model accepts 5 to 110 heavy atoms.")
    allowed = {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 33, 34, 35, 53}
    if any(a.GetAtomicNum() not in allowed for a in parent.GetAtoms()):
        raise ValueError("The parent contains an element outside the expanded model's scope.")
    canonical = Chem.MolToSmiles(parent)
    bits = np.zeros((5, 2048), np.float32)
    for row, fp in zip(bits, fingerprints(canonical), strict=True):
        row[list(fp.GetOnBits())] = 1
    counts = bits.sum(1, keepdims=True)
    bits *= np.float32(32 / np.sqrt(5)) / np.sqrt(np.maximum(counts, 1))
    return bits.ravel(), canonical, len(fragments) > 1


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def _operand(x):
    """Match the tensor-core operand rounding of the development runs, with float32 sums."""
    bits = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((bits + np.uint32(0x1000)) & np.uint32(0xFFFFE000)).view(np.float32)


def _member(path):
    # Only matrix multiplications used this convention. Archives keep the original float32 weights.
    w = load(path)
    for name in ("body.0.weight", "body.4.weight", "head.weight"):
        w[name] = _operand(w[name])
    return w


def forward(features, w):
    """Reproduce the saved linear, batch-normalisation and SiLU operations in evaluation mode."""
    h = features
    for linear, norm in (("body.0", "body.1"), ("body.4", "body.5")):
        h = _operand(h) @ w[linear + ".weight"].T
        h = (h - w[norm + ".running_mean"]) / np.sqrt(w[norm + ".running_var"] + 1e-5)
        h = h * w[norm + ".weight"] + w[norm + ".bias"]
        h = h * expit(h)
    logits = _operand(h) @ w["head.weight"].T + w["head.bias"]
    return logits.reshape(len(h), 7, -1)


def distributions(z, counts, broad):
    """Return probability masses for ordering, never absolute activity probabilities."""
    if not np.isfinite(z).all():
        raise ValueError("Invalid expanded model scores.")
    positive = counts[:, 0] > 0
    measured = counts.sum(1) > 0
    active = np.where(positive, z[:, :2], -100.0)
    observed = np.where(measured, z[:, 2:4], -100.0)
    response = np.where(measured, z[:, 4:6], 0.0)
    endpoints = softmax(0.6 * active + 0.4 * (observed + log_expit(response)), axis=2)
    broader = softmax(np.where(broad > 0, z[:, 6], -100.0), axis=1)
    return np.concatenate([endpoints, broader[:, None]], axis=1)


class Engine:
    def __init__(self, folder):
        self.axis = load(folder / "targets.npz")
        self.weights = [_member(folder / f"member-{i}.npz") for i in range(3)]
        self.counts = self.axis["chembl"] + self.axis["patent"]
        self.broad = self.axis["broad"]
        positive = self.counts[:, 0] > 0
        self.masks = {
            "general": positive.any(0) | (self.broad > 0),
            "affinity": positive[0],
            "inhibition": positive[1],
        }
        self.eligible = {k: int(mask.sum()) for k, mask in self.masks.items()}

    def predict(self, features):
        logits = np.mean([forward(features, w) for w in self.weights], axis=0)
        return distributions(logits, self.counts, self.broad)
