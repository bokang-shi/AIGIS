"""Pair response, source-replacement and comparator channels.

The input arrays contain numerical features for the union of training
and query entities. Only source IDs determine centring constants.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix

from .joint_response import Ligands, chemical_kernel, directional_kernel, fit


@dataclass(frozen=True)
class Catalogue:
    ligands: Ligands
    regions: list[np.ndarray]
    language: np.ndarray
    sequences: list[str]
    chemical_cluster: np.ndarray
    protein_cluster: np.ndarray


def _sequence_similarity(sequences, k):
    """Cosine similarity between square-root counts of k-residue words."""
    vocabulary, column, value, rows = {}, [], [], [0]
    for sequence in sequences:
        counts = Counter(sequence[j : j + k] for j in range(len(sequence) - k + 1))
        for key, n in counts.items():
            column.append(vocabulary.setdefault(key, len(vocabulary)))
            value.append(np.sqrt(n))
        rows.append(len(column))
    x = csr_matrix((value, column, rows), shape=(len(sequences), len(vocabulary)))
    m = (x @ x.T).toarray()
    norm = np.sqrt(np.diag(m))
    m /= np.maximum(norm[:, None] * norm[None, :], 1.0e-20)
    np.fill_diagonal(m, 1.0)
    return m


def _centre(kernel, reference):
    mean = kernel[:, reference].mean(1)
    matrix = kernel - mean[:, None] - mean[None, :] + mean[reference].mean()
    scale = np.sqrt(np.maximum(matrix.diagonal(), 1.0e-6))
    return matrix / scale[:, None] / scale[None, :]


def _chemical_views(ligands, source):
    """Compute only cross kernels that include reference entities."""
    ids = np.arange(len(ligands.graph))
    old = chemical_kernel(ligands, source, ids, descriptor_weight=0.0)
    enriched = chemical_kernel(
        ligands,
        source,
        ids,
        descriptor_weight=0.52,
        autocorrelation_fraction=40.0 / 52.0,
        radial_scale=2.0,
    )
    column_mean = enriched[source].mean(0)
    row_mean = enriched.mean(1)
    grand_mean = row_mean[source].mean()
    # All valid, nondegenerate input vectors have unit self-similarity.
    self_sim = np.ones(len(ids))
    for j, weight in enumerate((0.27, 0.52, 0.21)):
        v = np.asarray(ligands.graph[:, j], dtype=float)
        v = v / np.linalg.norm(v, axis=1, keepdims=True).clip(min=1.0e-7)
        v = v - v[source].mean(0)
        unit = np.minimum(1.0, np.linalg.norm(v, axis=1) / 1.0e-7)
        self_sim -= 0.48 * 0.77 * 0.36 * weight * (1.0 - unit**2)
    for view in range(5):
        empty = ~ligands.fingerprints[:, view].any(axis=1)
        self_sim[empty] -= 0.48 * 0.77 * 0.64 / 5.0
    self_sim[~np.asarray(ligands.maccs).any(axis=1)] -= 0.48 * 0.23 * 0.44
    centered = enriched - row_mean[:, None] - column_mean[None, :] + grand_mean
    scale = np.sqrt((self_sim - 2.0 * row_mean + grand_mean).clip(min=1.0e-6))
    return old, enriched, centered / scale[:, None] / scale[source][None, :]


def mechanisms(D, X, C, O, P, E, S):
    """Name, ligand kernel, protein kernel and fit parameters.

    D is the fingerprint/graph reference. X adds topochemical features.
    C is X centred on the source. O and P compare directional signatures.
    E and S are centred language-model and sequence similarity matrices.
    """
    yield "pair", X, P, {"nuisance": 0.70}
    raw = {"drug_correction": 0.0, "protein_correction": 0.0}
    yield "uncentred", D, O, raw
    yield (
        "alternative",
        (0.5 * D + 0.5 * X),
        (0.86 * P + 0.09 * E + 0.05 * S),
        dict(**raw, nuisance=0.15, protein_nuisance=0.02, ridge=0.01),
    )
    yield (
        "specific",
        (0.66 * C + 0.34 * D + 0.03),
        (0.50 * P + 0.30 * E + 0.20 * S + 0.03),
        {
            "shrinkage": 1.0,
            "drug_correction": 1.0,
            "protein_correction": 0.0,
            "nuisance": 2.0,
            "protein_nuisance": 0.12,
            "ridge": 0.21,
        },
    )


def channels(catalogue: Catalogue, drug, protein, labels, query_drug, query_protein):
    """Compute assay-independent features for one or more query pairs.

    IDs must index their respective catalogue arrays. Only the measured
    training pairs contribute labels or define the comparison population.
    """
    cd = np.unique(drug)
    ct = np.unique(protein)
    qd, qt = np.asarray(query_drug, dtype=int), np.asarray(query_protein, dtype=int)
    if not len(qd) or qd.shape != qt.shape or qd.ndim != 1:
        raise ValueError("Provide aligned nonempty query vectors")
    if np.any(np.isin(qd, cd)) or np.any(np.isin(qt, ct)):
        raise ValueError("This joint-cold protocol requires new molecules and proteins")
    D, X, C = _chemical_views(catalogue.ligands, cd)
    O = directional_kernel(catalogue.regions, octave_only=True)
    P = 0.35 * O + 0.65 * directional_kernel(catalogue.regions, adaptive_weight=1.0)
    v = np.asarray(catalogue.language, dtype=float)
    v = v / np.linalg.norm(v, axis=1, keepdims=True).clip(min=1.0e-7)
    E = _centre(v @ v.T, ct)
    S = _centre(
        0.5
        * (
            _sequence_similarity(catalogue.sequences, 3)
            + _sequence_similarity(catalogue.sequences, 4)
        ),
        ct,
    )
    return from_kernels(
        drug,
        protein,
        labels,
        qd,
        qt,
        catalogue.chemical_cluster,
        catalogue.protein_cluster,
        D,
        X,
        C,
        O,
        P,
        E,
        S,
    )


def from_kernels(
    drug,
    protein,
    labels,
    qd,
    qt,
    chemical_cluster,
    protein_cluster,
    D,
    X,
    C,
    O,
    P,
    E,
    S,
):
    """Score supplied kernels. Ligand columns follow sorted training IDs."""
    cd = np.unique(drug)
    ct = np.unique(protein)
    out = {}
    for key, h, v, parameters in mechanisms(D, X, C, O, P, E, S):
        training_d, training_p = h[cd], v[np.ix_(ct, ct)]
        model = fit(drug, protein, labels, training_d, training_p, **parameters)
        q, t = h[qd], v[np.ix_(qt, ct)]
        if key == "pair":
            profiles = model.counterfactual(
                q,
                t,
                training_d,
                training_p,
                np.asarray(chemical_cluster)[cd],
                np.asarray(protein_cluster)[ct],
            )
            for name, x in profiles.items():
                name = name.replace("ligand_", "receptor_").replace(
                    "protein_", "permissive_"
                )
                out["pair" if name == "f" else name] = x
        else:
            out[key] = model.predict(q, t) - model.intercept
    return out
