"""Pairwise induction from joint chemical and directional protein evidence.

The prediction for one candidate uses that candidate and the source data.
Reference assays determine the transfer coefficients. No other measurements
of the query compound or protein are required. This module takes molecular
encoder vectors and regional protein vectors, not downloaded checkpoints.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist


def _unit(x):
    x = np.asarray(x, dtype=np.float64)
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(min=1.0e-7)


def _standardize(x, refs, limit):
    x = np.asarray(x, dtype=np.float64)
    mean = x[refs].mean(0)
    sd = x[refs].std(0).clip(min=1.0e-4)
    return np.clip((x - mean) / sd, -limit, limit)


def _rbf(u, v):
    return np.exp(-0.5 * cdist(u, v, "sqeuclidean") / u.shape[1])


def _tanimoto(u, v):
    u = np.asarray(u, dtype=np.float32)
    v = np.asarray(v, dtype=np.float32)
    intersection = u @ v.T
    union = u.sum(1)[:, None] + v.sum(1)[None, :] - intersection
    return intersection / union.clip(min=1.0e-7)


@dataclass(frozen=True)
class Ligands:
    """Rows index molecules in a shared catalogue. Graph vectors are in layer order.

    Fingerprints have shape [molecules, 5, bits] with one element per bit.
    Graph embeddings have shape [molecules, 3, features]. The remaining
    inputs are two-dimensional arrays with one row per molecule.
    """

    fingerprints: np.ndarray
    graph: np.ndarray
    physical: np.ndarray
    maccs: np.ndarray
    autocorrelation: np.ndarray
    atom_summary: np.ndarray

    def __post_init__(self):
        n = len(self.graph)
        if self.fingerprints.ndim != 3 or self.fingerprints.shape[:2] != (n, 5):
            raise ValueError("Expected five unpacked fingerprint views per ligand")
        if self.graph.ndim != 3 or self.graph.shape[1] != 3:
            raise ValueError("Expected three graph-encoder layers per ligand")
        for x in (self.physical, self.maccs, self.autocorrelation, self.atom_summary):
            if x.ndim != 2 or len(x) != n:
                raise ValueError("Inconsistent ligand feature dimensions")


def rdkit_descriptors(smiles: str):
    """Return five bit vectors and four sets of scalar descriptors.

    The assay benchmark supplies standardized structures. This step does
    not perform additional salt removal, tautomerisation or charge changes.
    RDKit is optional for users with prepared features.
    """
    from rdkit import Chem
    from rdkit.Chem import (
        Crippen,
        Descriptors,
        EState,
        Lipinski,
        MACCSkeys,
        rdPartialCharges,
    )
    from rdkit.Chem import rdFingerprintGenerator as fg
    from rdkit.Chem import rdMolDescriptors as rd

    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not mol.GetNumAtoms():
        raise ValueError("Invalid or empty structure")
    generators = [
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
    fingerprints = np.stack([g.GetFingerprintAsNumPy(mol) for g in generators])
    physical = np.array(
        [
            Descriptors.MolWt(mol),
            Lipinski.HeavyAtomCount(mol),
            Crippen.MolLogP(mol),
            Crippen.MolMR(mol),
            rd.CalcTPSA(mol),
            rd.CalcFractionCSP3(mol),
            rd.CalcNumRings(mol),
            rd.CalcNumAromaticRings(mol),
            rd.CalcNumRotatableBonds(mol),
            rd.CalcNumHBD(mol),
            rd.CalcNumHBA(mol),
            rd.CalcNumHeteroatoms(mol),
            Chem.GetFormalCharge(mol),
            rd.CalcNumAmideBonds(mol),
        ],
        dtype=np.float32,
    )
    n_atoms = mol.GetNumAtoms()
    rdPartialCharges.ComputeGasteigerCharges(mol)
    atoms = list(mol.GetAtoms())
    q = np.array([a.GetDoubleProp("_GasteigerCharge") for a in atoms])
    q = np.nan_to_num(q, nan=0.0, posinf=0.5, neginf=-0.5).clip(-1.0, 1.0)
    types = np.array([a.GetAtomicNum() for a in atoms])
    formal = np.array([a.GetFormalCharge() for a in atoms])
    lp = np.array(Crippen._GetAtomContribs(mol))[:, 0]
    polar = np.asarray(rd._CalcTPSAContribs(mol)) / 20.0
    estate = EState.EStateIndices(mol)

    def indicator(fn):
        result = np.zeros(n_atoms)
        hits = fn(mol)
        if hits:
            result[np.array(hits, dtype=int).ravel()] = 1.0
        return result

    x = np.column_stack(
        (
            np.ones(n_atoms),
            types == 6,
            types == 7,
            types == 8,
            types == 16,
            np.isin(types, [9, 17, 35, 53]),
            [a.GetIsAromatic() for a in atoms],
            [a.IsInRing() for a in atoms],
            [a.GetHybridization() == Chem.HybridizationType.SP3 for a in atoms],
            np.maximum(q, 0),
            np.maximum(-q, 0),
            np.maximum(formal, 0),
            np.maximum(-formal, 0),
            np.maximum(lp, 0),
            np.maximum(-lp, 0),
            polar,
            np.maximum(estate, 0),
            np.maximum(-estate, 0),
            indicator(Lipinski._HAcceptors),
            indicator(Lipinski._HDonors),
        )
    )
    summary = np.r_[
        x.mean(0),
        x.max(0),
        x.std(0),
        x.sum(0) / np.sqrt(n_atoms),
        [
            Descriptors.FractionCSP3(mol),
            Descriptors.MolLogP(mol),
            Descriptors.TPSA(mol),
            Descriptors.RingCount(mol),
            Descriptors.HeavyAtomCount(mol),
            Descriptors.NumRotatableBonds(mol),
            Descriptors.NumHAcceptors(mol),
            Descriptors.NumHDonors(mol),
            Descriptors.MolWt(mol),
            Descriptors.Kappa1(mol),
            Descriptors.Kappa2(mol),
            Descriptors.Kappa3(mol),
        ],
    ]
    return (
        fingerprints,
        physical,
        np.asarray(MACCSkeys.GenMACCSKeys(mol), dtype=np.uint8),
        np.nan_to_num(rd.CalcAUTOCORR2D(mol), nan=0.0, posinf=0.0, neginf=0.0).astype(
            np.float32
        ),
        np.nan_to_num(summary, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32),
    )


def chemical_kernel(
    ligands: Ligands,
    source_ids,
    query_ids=None,
    descriptor_weight=0.32,
    autocorrelation_fraction=0.65,
    radial_scale=1.0,
):
    """Drug similarities against unique sorted source molecule IDs.

    All centring and scaling use the source IDs only. A query batch can
    therefore be split arbitrarily without changing the score for a pair.
    """
    r = np.unique(np.asarray(source_ids, dtype=int))
    q = r if query_ids is None else np.asarray(query_ids, dtype=int)
    if (
        not 0.0 <= descriptor_weight <= 1.0
        or not 0.0 <= autocorrelation_fraction <= 1.0
        or radial_scale <= 0.0
        or not len(r)
    ):
        raise ValueError("Invalid reference set, kernel weight or radial scale")
    total = np.zeros((len(q), len(r)), dtype=float)
    for j in range(5):
        view = ligands.fingerprints[:, j]
        total += (0.77 * 0.64 / 5.0) * _tanimoto(view[q], view[r])
    for j, weight in enumerate((0.27, 0.52, 0.21)):
        v = _unit(ligands.graph[:, j])
        v = _unit(v - v[r].mean(0))
        total += (0.77 * 0.36 * weight) * (v[q] @ v[r].T)
    p = _standardize(ligands.physical, r, 6.0)
    total += 0.23 * 0.56 * _rbf(p[q], p[r])
    total += 0.23 * 0.44 * _tanimoto(ligands.maccs[q], ligands.maccs[r])
    total *= 1.0 - descriptor_weight
    for view, weight in (
        (ligands.autocorrelation, autocorrelation_fraction),
        (ligands.atom_summary, 1.0 - autocorrelation_fraction),
    ):
        v = _standardize(view, r, 5.0)
        total += descriptor_weight * weight * _rbf(v[q], v[r]) ** radial_scale
    return total


def _signature(regions, mode):
    z = _unit(regions)
    deviation = z - z.mean(0)
    z = _unit(deviation)
    if mode == "adaptive":
        size = np.linalg.norm(deviation, axis=1, keepdims=True)
        z = z / np.sqrt(np.clip(size / (size.mean() + 1.0e-5), 0.12, 8.0))
    left, right = np.zeros_like(z), np.zeros_like(z)
    bands = [(1, 1.0)] if mode == "adjacent" else [(1, 1.0), (2, 0.5), (4, 0.25)]
    for gap, weight in bands:
        left[gap:] += weight * z[:-gap]
        right[:-gap] += weight * z[gap:]
    if mode == "tangent":
        left = _unit(left - z * (left * z).sum(1, keepdims=True))
        right = _unit(right - z * (right * z).sum(1, keepdims=True))
    return z, right - left


def directional_kernel(
    regions: Sequence[np.ndarray], *, adaptive_weight=0.0, octave_only=False
):
    """Compare ordered regional protein embeddings without forming huge outer products.

    A protein is represented by consecutive region vectors, for example
    pooled ESM states. For each view, the directional signature is the
    matrix Z.T @ (right - left). Reversal changes its sign. This routine
    evaluates the exact Frobenius inner product between signatures.
    """
    n = len(regions)
    result = np.zeros((n, n), dtype=float)
    if not 0.0 <= adaptive_weight <= 1.0:
        raise ValueError("adaptive_weight must lie in [0, 1]")
    modes = (
        [("octave", 1.0)]
        if octave_only
        else [("octave", 0.66), ("adjacent", 0.18), ("tangent", 0.16)]
    )
    modes = [(name, w * (1.0 - adaptive_weight)) for name, w in modes]
    modes.append(("adaptive", adaptive_weight))
    for mode, weight in modes:
        if not weight:
            continue
        terms = [_signature(z, mode) for z in regions]
        table = np.empty((n, n), dtype=float)
        for j, (u, v) in enumerate(terms):
            for k in range(j + 1):
                x, y = terms[k]
                table[k, j] = table[j, k] = ((u @ x.T) * (v @ y.T)).sum()
        scale = table.diagonal().copy()
        norm = np.zeros(n)
        ok = scale > 0.00008
        norm[ok] = 1.0 / np.sqrt(scale[ok])
        result += weight * table * norm[:, None] * norm[None, :]
    return result


def regional_means(states):
    """Pool one vector per residue into consecutive regions near 24 residues.

    Supply residue states after overlap averaging and special-token removal.
    """
    v = np.asarray(states, dtype=np.float64)
    if v.ndim != 2 or not len(v):
        raise ValueError("Expected a non-empty residue-by-feature matrix")
    n = max(1, round(len(v) / 24))
    group = np.arange(len(v)) * n // len(v)
    out = np.zeros((n, v.shape[1]), dtype=np.float64)
    np.add.at(out, group, v)
    return out / np.bincount(group)[:, None]


@dataclass(frozen=True)
class Posterior:
    drug_ids: np.ndarray
    protein_ids: np.ndarray
    rows_drug: np.ndarray
    rows_protein: np.ndarray
    beta: np.ndarray
    intercept: float

    def predict(self, drug_similarity, protein_similarity, batch=320):
        """Both inputs have one row per query and columns in the fitted ID order."""
        x, p = np.asarray(drug_similarity), np.asarray(protein_similarity)
        if (
            x.ndim != 2
            or p.ndim != 2
            or len(x) != len(p)
            or x.shape[1] != len(self.drug_ids)
            or p.shape[1] != len(self.protein_ids)
        ):
            raise ValueError(
                "Query-to-reference dimensions do not match the fitted catalogue"
            )
        out = np.empty(len(x), dtype=float)
        for j in range(0, len(x), batch):
            sl = slice(j, j + batch)
            kernel = x[sl][:, self.rows_drug] * p[sl][:, self.rows_protein]
            out[sl] = kernel @ self.beta + self.intercept
        return out

    def counterfactual(
        self,
        drug_similarity,
        protein_similarity,
        drug_kernel,
        protein_kernel,
        drug_clusters,
        protein_clusters,
        *,
        batch=192,
    ):
        """Compare each pair with training-entity replacements of either endpoint.

        Clusters and training kernels follow the sorted ID order in this object.
        No other test pairs are used. An intercept common to all pairs is
        removed to keep the decomposition independent of the outcome mean.
        """
        x = np.asarray(drug_similarity)
        p = np.asarray(protein_similarity)
        d, t = len(self.drug_ids), len(self.protein_ids)
        if (
            x.ndim != 2
            or p.ndim != 2
            or len(x) != len(p)
            or x.shape[1] != d
            or p.shape[1] != t
            or batch < 1
        ):
            raise ValueError("Expected query-to-source kernel matrices")
        U, V = np.asarray(drug_kernel), np.asarray(protein_kernel)
        if U.shape != (d, d) or V.shape != (t, t):
            raise ValueError("Incorrect training kernel shape")
        if len(drug_clusters) != d or len(protein_clusters) != t:
            raise ValueError("Incorrect source cluster vector length")
        A = np.zeros((d, t), dtype=self.beta.dtype)
        np.add.at(A, (self.rows_drug, self.rows_protein), self.beta)
        scores = {}
        for start in range(0, len(x), batch):
            sl = slice(start, start + batch)
            F, P = x[sl], p[sl]
            W = F @ A
            direct = np.sum(W * P, axis=1)
            values = {"f": direct}
            for side, refs, obs, cluster in (
                ("ligand", F, (P @ A.T) @ U, drug_clusters),
                ("protein", P, W @ V, protein_clusters),
            ):
                values.update(_statistics(side, direct, refs, obs, cluster))
            for key, value in values.items():
                scores.setdefault(key, np.zeros(len(x)))[sl] = value
        return scores


def _statistics(side, direct, similarity, values, cluster):
    from scipy.special import logsumexp, softmax

    _, index, counts = np.unique(cluster, return_inverse=True, return_counts=True)
    mass = 1.0 / counts[index]
    mass /= mass.sum()
    mean = values @ mass
    sd = np.sqrt(np.clip(((values - mean[:, None]) ** 2) @ mass, 0.00000025, None))
    output = {
        "global": values.mean(1),
        "balanced": mean,
        "std": sd,
        "max": values.max(1),
        "min": values.min(1),
        "distance": similarity.max(1),
        "density": similarity.mean(1),
        "exposure": logsumexp(12.0 * similarity, axis=1) - np.log(len(cluster)),
        "high": np.quantile(values, 0.95, axis=1),
        "low": np.quantile(values, 0.05, axis=1),
        "rank": (values < direct[:, None]) @ mass,
        "delta": direct - mean,
        "z": (direct - mean) / (0.045 + sd),
        "signal": direct / (0.045 + sd),
    }
    for name, scale in (("distant", -5.0), ("local", 7.0), ("near", 28.0)):
        weights = softmax(scale * similarity + np.log(mass), axis=1)
        output[name] = (values * weights).sum(1)
    return {side + "_" + k: v for k, v in output.items()}


def fit(
    drug,
    protein,
    labels,
    drug_kernel,
    protein_kernel,
    *,
    shrinkage=4.0,
    drug_correction=0.60,
    protein_correction=0.40,
    nuisance=0.30,
    protein_nuisance=0.0,
    ridge=0.002,
    batch=320,
    dtype=np.float64,
):
    """Fit on measured source pairs only. Unknown pairs create no training labels.

    Kernels must be square matrices indexed by sorted unique source IDs.
    The return value is a ranking score model, not a calibrated probability.
    """
    d_ids, d, n_d = np.unique(drug, return_inverse=True, return_counts=True)
    p_ids, p, n_p = np.unique(protein, return_inverse=True, return_counts=True)
    y = np.asarray(labels, dtype=dtype)
    n = len(y)
    if (
        not n
        or y.shape != d.shape
        or d.shape != p.shape
        or not np.isin(y, (0.0, 1.0)).all()
        or ridge <= 0
        or shrinkage < 0
        or nuisance < 0
        or protein_nuisance < 0
        or batch < 1
    ):
        raise ValueError("Invalid training data or regularisation")
    X = np.asarray(drug_kernel, dtype=dtype)
    T = np.asarray(protein_kernel, dtype=dtype)
    if X.shape != (len(d_ids),) * 2 or T.shape != (len(p_ids),) * 2:
        raise ValueError("Kernel dimensions do not match the source pairs")
    centred = y - y.mean()
    a = np.bincount(d, weights=centred) / (n_d + shrinkage)
    b = np.bincount(p, weights=centred) / (n_p + shrinkage)
    response = centred - drug_correction * a[d] - protein_correction * b[p]
    covariance = np.empty((n, n), dtype=dtype)
    for j in range(0, n, batch):
        sl = slice(j, j + batch)
        block = X[d[sl, None], d] * T[p[sl, None], p]
        block += (d[sl, None] == d) * (nuisance / n_d[d])
        if protein_nuisance:
            block += (p[sl, None] == p) * (protein_nuisance / n_p[p])
        covariance[sl] = block
    covariance.flat[:: n + 1] += ridge
    factor = cho_factor(covariance.T, lower=True, overwrite_a=True)
    rhs = np.column_stack((np.ones(n), response)).astype(dtype)
    coef = cho_solve(factor, rhs)
    intercept = float(coef[:, 1].sum() / coef[:, 0].sum())
    return Posterior(d_ids, p_ids, d, p, coef[:, 1] - intercept * coef[:, 0], intercept)
