# AIGIS

Association-Informed Graph Integration and Scoring (AIGIS) is a biological network-informed molecular target prediction tool for small-molecule drug discovery.

**Current status:** AIGIS implements the refined chemical prediction engine. Biological network integration is under development; no PPI, sequence, structure, GRN or adaptive propagation is implemented here. This private research repository has no assigned software licence pending publication, upstream-licensing and institutional IP review.

## Install

Use Python 3.11 in a fresh environment. Validated numerical dependencies are pinned:

```bash
python -m venv .venv
# Activate the environment using your platform's activation command.
python -m pip install .
python -m unittest discover -s tests -v
```

RDKit 2024.3.4 and NumPy 1.26.4 are installed. Reference export additionally needs `pip install '.[prepare]'`; validation against existing biological matrices uses `pip install '.[validation]'`. Real reference data are external and are not downloaded or distributed by package installation.

## Prepare reference data

[Reference preparation](docs/reference_data.md) describes the exact corrected ChEMBL34 workflow, required frozen artifacts, mapping/index provenance, identity exclusions and fingerprint caches. An assembler reuses those validated inputs; it does not re-filter or replace the original reference. Start the existing local ChEMBL34 database and supply credentials through libpq environment/pgpass, then run:

```bash
python scripts/prepare_reference.py \
  --workspace /path/to/research-workspace \
  --phase2c-data /path/to/phase2c-runtime \
  --phase2-data /path/to/phase2-runtime \
  --biology-data /path/to/prepared-biological-data \
  --output /path/to/aigis-reference
```

The bundle contains the 867,955 screened reference ligands, ordered protein metadata, cached fingerprints and an offline ChEMBL34 identity catalogue for per-query exclusions. All real data, credentials and caches remain outside Git. Full source reconstruction requires access to the archived research workflow and prepared UniProt mapping; those dependencies are documented rather than replaced by a newly curated database.

## Python API

```python
from aigis import ChemicalPredictor

with ChemicalPredictor("/path/to/aigis-reference") as predictor:
    results = predictor.predict("CCOc1ccccc1", top_k=10)
    for protein in results:
        print(protein.to_dict())

    evidence = predictor.analyze("CCOc1ccccc1")
    C_q = predictor.chemical_evidence("CCOc1ccccc1")  # compact 2,637-vector
    index = predictor.protein_index
    # analyze/predict/chemical_evidence reuse the most recent query computation.
```

Each prediction includes rank, ChEMBL target ID, UniProt accession, gene symbol, original global index, compact vector position, maximum chemical similarity, support count, supporting ligand IDs and individual similarities. Chemical evidence is **not a calibrated binding probability**. Unknown associations are not established negatives. Supply `query_id=` when a ChEMBL identity must be specified explicitly; ordinary SMILES-only queries, including previously unseen molecules, are supported.

## Command line

```bash
aigis configurations
aigis predict --reference /path/to/aigis-reference \
  --configuration aigis_default --smiles 'CCOc1ccccc1' --top-k 10 \
  --evidence-out /path/to/results/C_q.npy
aigis index --reference /path/to/aigis-reference
```

`--top-k` is the final **protein budget K**. The number of retrieved reference **ligands k** belongs to the configuration. Outputs are JSON; an optional `.npy` vector preserves all supported chemical evidence regardless of K.

## Method and configurations

The engine uses unchanged RDKit SMILES parsing, no added molecular standardization, stable reference-order ligand ties and the selected Phase II-C evidence/ranking logic. For each protein, `C(q,t)=max similarity(q,l)` over its supporting retrieved ligands; unsupported proteins have zero. Target ties use earliest supporting-ligand rank, then the original global protein index. Positive-evidence rankings are not padded with unsupported targets.

| Configuration | Fingerprint / Dice | Ligands k | Protein ranking |
|---|---|---:|---|
| `aigis_default` | Binary Morgan radius 3, 2,048 bits; bond types on, chirality off | 500 | Maximum supporting similarity |
| `maccs_anchor` | MACCS | 100 | Maximum supporting similarity |
| `moltar_pred_2025` | MACCS | 10 | Numerical ChEMBL target-ID order |

Presets are installed JSON resources under `src/aigis/configs/`. `ChemicalConfig` objects or JSON paths allow explicit changes to implemented fields; only the named settings have the reported frozen-benchmark validation. No activity weighting, popularity adjustment or new scoring function is applied.

The historical preset preserves the reproduced 2025 **prediction logic on this screened human-protein reference**. It is not the full original 100-drug broad-species/target benchmark: reference exclusions, target universe and evaluation conventions differ. Numerical-ID ordering is observed code behavior, not an established bug or an inference about the authors' intentions. Its separate ranking uses a supported-union indicator; `C_q` always exposes the actual maximum-similarity evidence, not that indicator. See [methodology and provenance](docs/methodology.md).

## Protein index and future integration

`C_q` follows the exact 2,637-target file order. Existing biological matrices use a **20,662-position global index with gaps in the target subset**. `index.records` provides both numbering systems and `index.sha256` versions their order/identifiers. Bundle loading verifies checksums; callers may require `expected_index_sha256=`.

```python
global_C = index.to_global(C_q)  # zero-filled 20,662-vector
# Check actual matrix/index metadata before consuming C:
index.assert_network_index(
    global_order_sha256=network_global_order_sha256,
    shape=adjacency.shape,
)
# Or restrict an existing global sparse matrix explicitly:
compact_adjacency = adjacency[index.global_indices][:, index.global_indices]
```

This is index conversion, not biological propagation. [Index contracts](docs/index_alignment.md) explain checksums, compact matrices and required metadata. Predictions and C are available together so later modules need not repeat chemistry.

## Validation and limitations

Automated synthetic tests cover parsing, fingerprints, Dice, stable retrieval, maximum/support scoring, empty/unsupported cases, ties, exclusions, index mismatch, k/K and unseen queries. [Numerical-equivalence validation](docs/validation.md) compares fresh predictions with the frozen Phase II-C reference outputs without parameter selection. Aggregate verification results are recorded in `validation/numerical_equivalence.json`; raw benchmark data remain external.

On the restricted 25-drug exploratory subset at K=10:

| Metric | MACCS anchor | Selected AIGIS chemistry |
|---|---:|---:|
| Precision@10 | 12.40% | 12.80% |
| Recall@10 | 51.20% | 52.56% |
| MAP@10 | 31.26% | 33.05% |
| Candidate recall | 56.20% | 73.44% |
| Mean candidate proteins | 27.0 | 99.6 |
| Development MAP@10 (45 drugs) | 32.66% | 41.51% |

The selected configuration substantially exceeds the reproduced numerical-ID baseline's restricted Recall@10 of 28.04%. Its difference from the stronger MACCS anchor is uncertain: +1.36 percentage points, paired 95% CI −11.00 to +13.16. These previously examined results are exploratory, not independent validation, experimental binding confirmation or a novelty claim. Future biological increments must hold chemistry, labels, exclusions and target budgets fixed and require an independent dataset.

## Attribution and licensing

AIGIS consolidates project-authored Phase II-C functions while acknowledging MolTarPred and its reproduced comparison implementation:

- Peón et al. (2019), *MolTarPred: A web tool for comprehensive target prediction with reliability estimation*, [doi:10.1111/cbdd.13516](https://doi.org/10.1111/cbdd.13516).
- He, Caba & Ballester (2025), *A precise comparison of molecular target prediction methods*, [doi:10.1039/D5DD00199D](https://doi.org/10.1039/D5DD00199D).
- ChEMBL data: EMBL-EBI, **ChEMBL_34**, [release DOI](https://doi.org/10.6019/chembl.database.34).

No upstream implementation files or real reference datasets are vendored. [Licensing/IP status](LICENSING.md) records the absent explicit licence in the archived upstream checkout, dependency licences and ChEMBL redistribution conditions. This repository must remain private until the relevant reviews are complete; no software licence is automatically assigned.
