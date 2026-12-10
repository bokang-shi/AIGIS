# AIGIS

Association-Informed Graph Integration and Scoring (AIGIS) is a computational tool for molecular target prediction in small-molecule drug discovery using biological networks.

**Current status:** v0.3.0 candidate preserves modular chemical prediction and adds opt-in research interfaces for aligned evidence, supplied protein graphs, candidate expansion and conventional learned ranking. These interfaces do not establish an independently validated biological improvement. Unpublished scientific recipes, data and trained research models are not distributed.

See the [research framework guide](docs/research-framework.md) for architecture, feature maturity, artifact requirements and an executable synthetic A/B/C/D demonstration. Existing chemical defaults remain unchanged.

## Install

Use Python 3.11. Numerical dependencies remain pinned to NumPy 1.26.4 and RDKit 2024.3.4.

```bash
python -m venv .venv
# Activate your environment.
python -m pip install .
python -m unittest discover -s tests -v
```

Installation includes software only. Corrected ChEMBL34 references, identity metadata, protein mappings, fingerprints and benchmark data remain external. [Licensing status](LICENSING.md) is unresolved; visibility is unchanged and no software licence is assigned.

## Choose the chemical baseline explicitly

| Preset | Fingerprint / similarity | Ligands k | Target score / ranking |
|---|---|---:|---|
| `moltarpred_refined` | Binary Morgan radius2, 2048 bits, bond types on, chirality off; Dice | 50 | Raw supporting-ligand count; recommended primary ranking research baseline. |
| `moltarpred_max` | Binary Morgan radius3, 2048 bits, bond types on, chirality off; Dice | 500 | Maximum supporting similarity; higher-candidate-coverage alternative. |
| `moltarpred_2025` | MACCS / Dice | 10 | Numerical ChEMBL target-ID order; historical prediction-logic control. |
| `aigis_default` | Same method as `moltarpred_max` | 500 | Preserved v0.1.0 constructor and CLI default. |
| `maccs_anchor` | MACCS / Dice | 100 | Preserved maximum-similarity anchor. |
| `moltar_pred_2025` | Same method as `moltarpred_2025` | 10 | Preserved v0.1.0 name. |

`moltarpred_refined` is the selected refined **research** baseline, not the official published MolTarPred algorithm or a universally superior predictor. Changing the recommendation does not change existing `ChemicalPredictor(reference_path)` results. Pass the preset explicitly, or use the exported `RECOMMENDED_PRESET` constant.

```python
from aigis import ChemicalPredictor, RECOMMENDED_PRESET

with ChemicalPredictor('/path/to/reference', RECOMMENDED_PRESET) as predictor:
    result = predictor.analyze('CCOc1ccccc1')
    top10 = result.top(10)
    C = predictor.chemical_evidence('CCOc1ccccc1')  # reuses the same query calculation
    index = predictor.protein_index
    for protein in top10:
        print(protein.rank, protein.chembl_target_id, protein.chemical_evidence_score)
        print(protein.supporting_ligand_ids, protein.supporting_similarities)
```

C is a compact float64 vector in the frozen 2,637-protein order. For count it contains raw integral counts; for maximum it contains maximum similarities. Scores are not calibrated binding probabilities. Unsupported targets have zero. Unknown associations are not experimentally established negatives. Query identity exclusions work for arbitrary SMILES; `query_id=` may specify a ChEMBL identity explicitly.

## Interchangeable chemical components

`ChemicalConfig`, dictionaries and JSON files independently specify MACCS/Morgan, Morgan radius/bits/chirality/bond switches, Dice/Tanimoto, fixed reference-ligand k, maximum/count/sum/mean aggregation and explicit normalization. Binary association weighting is supported; unsupported retrieval/threshold/activity combinations raise errors and never fall back to another method.

```python
from aigis import ChemicalConfig, ChemicalPredictor

config = ChemicalConfig(name='custom_mean', radius=2, fingerprint_bits=2048,
                        similarity='tanimoto', ligand_k=100, scoring='mean')
with ChemicalPredictor('/path/to/reference', config) as predictor:
    result = predictor.analyze('CCOc1ccccc1')
    counts = result.supporting_ligand_counts
    maxima = result.maximum_similarities
    means = result.mean_similarities
    sums = result.sum_similarities
```

The [configuration reference](docs/configuration.md) specifies every field, scoring range, zero-support convention and tie key. Count/sum are raw by default; `score_normalization='divide_by_retrieved'` explicitly reproduces Phase III count/k or sum/k. Evidence ranks use score, earliest supporting ligand, then original global protein index. [Examples](examples/modular.py) show presets, custom configuration, vector export and ligand evidence.

## Command line and k/K

```bash
aigis configurations
aigis predict --reference /path/to/reference --configuration moltarpred_refined   --smiles 'CCOc1ccccc1' --top-k 10 --evidence-out /path/to/results/C.npy
aigis index --reference /path/to/reference
```

`--top-k` is final **protein budget K**. `ligand_k` is retrieved **reference-ligand budget k**. Changing K truncates the full ranking without changing C or retrieval. JSON output retains the original fields and adds explicit configuration/support statistics.

## Reference compatibility and migration

[Reference preparation](docs/reference_data.md) preserves corrected ChEMBL34 filters, deterministic molecule-target deduplication/activity selection, all 867,955 screened ligands, binary associations, query-equivalence exclusions and the exact protein index. No new standardization or target remapping occurs.

Existing schema-1 bundles still load. To add cached Morgan-r2 fingerprints without copying the database/index, create a schema-2 overlay:

```bash
python scripts/extend_reference.py --base-reference /path/to/original-reference   --output /path/to/refined-reference
```

This generates only the requested fingerprint cache from the immutable ordered base. To reuse an archived exact cache, also pass `--source-cache /path/to/morgan_r2.bin --source-sha256 TRUSTED_FULL_SHA256`; the workflow checks the full hash, shape and deterministic fresh samples. The overlay binds its base manifest and protein index by checksum. Keep both directories available. [Migration details](docs/reference_data.md) explain relocation and from-scratch preparation.

## Protein alignment and future biology

`index.records` supplies compact position, original global position, ChEMBL ID, UniProt accession and gene symbol. C has 2,637 entries; existing global biological matrices have 20,662 positions. Use `index.to_global(C)` or explicitly project matrices with `index.global_indices`; verify actual matrix/index checksums. [Index contracts](docs/index_alignment.md) reject incompatible orderings. These conversions do not implement biological propagation.

Future biological experiments should use refined count as the primary chemical ranking comparator and maximum similarity as a secondary high-coverage comparator. Consume the explicit configuration, evidence units, features and index instead of reconstructing chemistry.

## Evidence and limitations

The complete Phase III study retained 7,267 prediction cases, with repeated compound/scaffold-grouped evaluation, nested selection, paired group-bootstrap uncertainty, predefined safeguards and simplicity-based selection. These overlapping comparisons are not independent observations. The all-development selection favored r2/k50/count; adoption as the primary refined research baseline is a research decision, not proof of universal optimality.

At K=10 on the previously examined 25-drug exploratory subset:

| Metric | Maximum alternative | Refined count |
|---|---:|---:|
| MAP@10 | 33.05% | 35.67% |
| Precision@10 | 12.80% | 12.40% |
| Recall@10 | 52.56% | 55.76% |
| Candidate recall | 73.44% | 55.76% |
| Mean candidate proteins | 99.56 | 14.80 |

The ranking improvement is small and statistically inconclusive: MAP difference +2.62 percentage points, 95% exploratory interval -5.75 to +12.24. Candidate recall falls by 17.69 pp (interval -31.33 to -6.35). The chemical selection procedure's compound OOF difference from the fixed previous default was -0.19 pp (interval -6.82 to +6.49). Keep the maximum alternative when candidate coverage matters. The benchmark is small, previously examined and incompletely annotated; independent scaffold/temporal validation remains necessary.

Fresh numerical checks reproduce the refined configuration's retrieval, similarities, support, raw counts, normalized Phase III vectors, target scores, ties, full rankings and metrics. All original presets are revalidated. [Validation](docs/validation.md) and [implementation decisions](docs/phase3b_implementation.md) separate software equivalence from scientific validation. No parameter was adjusted to force the reported metrics.

The historical preset implements prediction logic on the restricted screened human-target reference, not the complete original broad-target 100-drug benchmark or the original web service. ID ordering is observed behavior; no author-intended bug is inferred. Its C remains actual maximum similarity while ordering the target union numerically.

## Attribution and licensing

AIGIS uses project-authored research code and acknowledges:

- Peón et al. (2019), *MolTarPred: A web tool for comprehensive target prediction with reliability estimation*, [doi:10.1111/cbdd.13516](https://doi.org/10.1111/cbdd.13516).
- He, Caba & Ballester (2025), *A precise comparison of molecular target prediction methods*, [doi:10.1039/D5DD00199D](https://doi.org/10.1039/D5DD00199D).
- EMBL-EBI **ChEMBL_34**, [release DOI](https://doi.org/10.6019/chembl.database.34).

No upstream implementation files, real datasets, large caches, private correspondence or local research paths are included. [Licensing/IP status](LICENSING.md) distinguishes software, upstream and data obligations. GitHub was observed public during consolidation; this task leaves that visibility unchanged and assigns no software licence.
