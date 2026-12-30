# Implementation and methodological provenance

> **Historical guide.** See [Architecture v1.0](architecture.md) for the current research framework or [earlier configurations and releases](legacy.md) for related instructions.

**Version scope:** the Phase II-D/v0.1.0 account below records the original maximum engine. Version 0.2.0 preserves those presets and adds the explicitly selected Phase III refined count baseline and modular count/sum/mean/Tanimoto components. See [current configuration definitions](configuration.md) and [Phase III-B implementation decisions](phase3b_implementation.md). No new method search was conducted. Count/sum are raw unless explicitly divided by actual retrieval count; this differs in units from the Phase III normalized stored vectors while preserving rankings.

This is a consolidation of selected project-authored Phase II-C code, not a new optimisation experiment. [Source hashes](../validation/source_provenance.json) identify the preserved research implementation. No whole source file from the unlicensed archived upstream checkout is vendored.

| AIGIS component | Validated project source | Preserved behavior |
|---|---|---|
| `chemistry/fingerprints.py` | Phase II-C `prepare.py`, Morgan generation and query fingerprints | Exact parsing, binary representation, radius/bits/bond/chirality parameters and MACCS byte padding. |
| `chemistry/similarity.py` | Phase II-C `prepare.py::similarities` | RDKit bulk Dice converted directly to float64. |
| `chemistry/retrieval.py` | Phase II-C `Study.sorted_indices` / `retrieve` | Stable descending similarity with the original reference order for ties; fixed k. |
| `chemistry/scoring.py` | Phase II-C `Study.features` | First supporting hit in sorted retrieval sets maximum similarity and earliest support rank; every supporting ligand is retained. |
| Target ranking | Phase II-C `Study.orders` | Score descending, earliest support rank, original global protein index; separate numerical-ID union ordering. |
| Exclusion service | Project Phase II `prepare.py` identity rules, preserved in Phase II-C | Same ID/parent/connectivity/exact-SMILES/conditional neutral-fragment rules; materialized offline for arbitrary queries. |

The selected default is binary Morgan radius 3, 2,048 bits, bond types on, chirality off, Dice, 500 reference ligands, maximum supporting similarity and binary associations. No activity, target-frequency or additional normalization term is present. Unsupported proteins receive zero. Final target budget K truncates the complete ranking; it does not truncate the reusable evidence vector or change reference ligand budget k.

The original MolTarPred publication and the 2025 comparison are acknowledged in [README](../README.md). The archived 2025 initial predictor orders the union of retrieved-ligand targets by numerical ChEMBL ID. The `moltar_pred_2025` preset reproduces that prediction logic on the *current screened human reference*. It is not the full historical broad-species benchmark, its database, or an exact reproduction of the original 2019 service. Numerical-ID ordering is a recorded behavior; author intent and a confirmed bug are not inferred.

The historical Phase II-C ID-order NPZ stores a candidate-union indicator as its ranking score. AIGIS retains that ranking but exposes **actual maximum Dice** in `C_q` and `chemical_evidence_score`, as required by the chemical integration interface. That is an explicit representation distinction rather than a scoring change; equivalence validation compares this vector with the original maximum feature array and compares historical ranking separately.

## Necessary software decisions

1. **External bundle contract.** SQLite and byte-packed arrays replace research-specific Python pickle loading at runtime. Conversion preserves record order, associations and cached bytes. Source and bundle checksums identify the exact profile.
2. **One-query kernels.** Batch loops were factored into reusable single-query generator/retrieval/scoring functions. Numerical equivalence checks all three presets on all 100 structures, rather than assuming factorisation preserves results.
3. **Unseen-query exclusions.** The original batch mask is retained. A read-only full ChEMBL34 identity catalogue applies the same exclusions before retrieval for unseen queries and explicit IDs. This does not restandardize query/reference fingerprints or invent chemical equivalence beyond the recorded policy.
4. **Two explicit index spaces.** The API returns a compact 2,637-vector with original gapped global positions attached. It can be embedded into a 20,662-vector or used with explicitly restricted matrices. Silent shape-only alignment is rejected where checksum metadata disagree.
5. **Latest-query reuse.** `analyze` exposes predictions, supporting ligands and C together. `predict` and `chemical_evidence` reuse the latest query result; no stored benchmark prediction is consulted.
6. **Configuration scope.** Named defaults are JSON resources; callers may construct explicit configurations using implemented fields. New scoring functions, activity terms, target-popularity penalties and biological propagation are deliberately absent. Changed configurations have no implied validation claim.
7. **Reproducible environment.** Python 3.11, NumPy 1.26.4 and RDKit 2024.3.4 are pinned. Bundle loading rejects a different RDKit version rather than silently claiming numerical reproduction.

All of these are documented implementation adaptations. None selects new scientific parameters or changes the frozen benchmark. See [the implementation report](https://github.com/bokang-shi/AIGIS/blob/v1.0.0/docs/IMPLEMENTATION_REPORT.md) for checks, limitations and future integration steps.
