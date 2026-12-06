# Phase II-D implementation report

**Historical v0.1.0 record.** Current v0.2.0 functionality, validation and observed repository visibility are described in [the Phase III-B report](phase3b_implementation.md). The dated account below is retained as provenance; the earlier private-status assumption is not a description of the currently observed remote.

4 December 2026. AIGIS 0.1.0 consolidates the selected Phase II-C chemical predictor into a separate Python package and private Git repository. It performs no new methodological optimisation or biological propagation.

## Implemented software

The public `ChemicalPredictor` API accepts arbitrary SMILES, validates/parses the molecule, obtains the selected fingerprint, screens identity-equivalent references, performs stable nearest-ligand retrieval, calculates target evidence and returns deterministic predictions with supporting ligands. `predict`, `analyze` and `chemical_evidence` expose ranked targets and the complete C vector without duplicating the latest query computation. The JSON CLI supports presets, target budgets, evidence export and index metadata.

The default is binary Morgan radius 3 / 2,048 bits, bond types enabled, chirality disabled, Dice similarity, 500 retrieved ligands, maximum supporting similarity and binary associations. The MACCS/100 maximum anchor and MACCS/10 numerical-ID historical-order control are also named configurations. No activity weights, target-frequency penalty, new standardization or target-ranking rule was introduced.

The chemical engine depends on NumPy and RDKit, not biological modules, the research workspace, saved benchmark predictions or a running database. Offline prediction uses an external checksummed reference bundle. The exporter needs the archived corrected reference/mapping/fingerprints and read-only access to local ChEMBL34 identity metadata. This dependency is explicit; original unlicensed upstream files and historical research pipelines were not transferred wholesale.

## Repository structure

```text
src/aigis/config.py             Named, configurable presets
src/aigis/chemistry/            Fingerprints, Dice, retrieval, scoring, predictor
src/aigis/data/                 Reference export/loading and protein-index contracts
src/aigis/cli.py                Installed JSON command-line interface
src/aigis/configs/              Installed preset JSON
scripts/                       External reference assembly and equivalence validation
tests/                         Synthetic automated tests; no real benchmark data
validation/                    Sanitized aggregate checks and provenance hashes
docs/                          Methodology, data, index, validation and this report
examples/                      Unseen-query Python example
```

## Numerical and installation validation

All three presets were checked on all 100 frozen query structures using fresh API calculations. All 300 query/configuration checks passed with **exact** ligand identities/order, individual Dice values, support sets, evidence vectors, support ranks and complete target rankings. The 70 eligible P drugs at K=5,10,20,50 yield 840 reproduced metric rows, compared at absolute tolerance 1e-12. Both SMILES-only and explicit-ID identity exclusions agree on the frozen masked reference.

| Restricted exploratory metric at K=10 | MACCS anchor | AIGIS selected chemistry |
|---|---:|---:|
| Precision@10 | 12.40% | 12.80% |
| Recall@10 | 51.20% | 52.56% |
| MAP@10 | 31.26% | 33.05% |
| Candidate recall | 56.20% | 73.44% |
| Mean candidate proteins | 27.04 | 99.56 |
| Development MAP@10, 45 drugs | 32.66% | 41.51% |

The historical-order preset reproduces restricted Recall@10 of 28.04%. It preserves prediction logic on the new screened human reference, not the complete full historical evaluation conditions. The selected configuration's substantial difference from that baseline does not establish reliable superiority over the strong anchor: the earlier paired Recall@10 difference remains +1.36 percentage points, 95% CI −11.00 to +13.16. This is software validation on a previously examined exploratory set, not independent scientific validation or binding confirmation.

A wheel installed into a new Python 3.11 environment passed all 19 standard-library unit tests and dependency consistency checks. Tests cover invalid/valid SMILES, exact generators, Dice, stable retrieval, support multiplicity, unsupported targets, empty references/retrieval, target ties, ID/parent/salt/stereo exclusions, index mismatch, distinct k/K, unseen queries and CLI behavior. The installed wheel also produced a real-reference prediction for a non-benchmark example molecule without saved query predictions. Optional SciPy validation checks existing PPI global metadata and a checksum-verified sequence matrix's global/compact index compatibility.

`validation/numerical_equivalence.json` contains the actual calculated aggregates and index/matrix checks. Raw per-drug outputs remain outside Git. No expected metric is inserted into the prediction code or used for parameter selection.

## Index contract and explicit representation distinction

C follows the exact **2,637-target compact order**, with original global positions retained. Existing matrices have **20,662 global positions**. The API exposes metadata/checksums and an explicit zero-embedding method. Compact matrices require the corresponding target ordering; a global matrix requires the matching global-order checksum. This prevents silently treating a gapped subset as a new global numbering.

The historical Phase II-C ID-order score file stores a union indicator. AIGIS deliberately separates that ranking indicator from the requested C interface: `C_q` always contains actual maximum Dice, verified against the original maximum feature array, while the historical protein order remains exact. No historical file was rewritten. This is the only output-representation distinction identified during consolidation; the two earlier mean-reduction exceptions are outside the implemented maximum/ID-order kernels.

## Licensing, publication and privacy

The archived upstream checkout has no explicit licence grant identified at the recorded commit. No full upstream source file is copied, and no AIGIS MIT/GPL/other licence is assigned. Project-authored consolidation provenance and dependency/data licence inventories are recorded in [methodology](methodology.md) and [LICENSING](../LICENSING.md). These records do not settle institutional IP or derivative-work permission questions.

The destination is the existing private `bokang-shi/AIGIS` repository. No visibility change, force-push, release or upstream-repository modification is part of this task. Real references, identity metadata, raw benchmark data, fingerprint caches, credentials and machine-specific paths are excluded from version control. Only small synthetic test data and sanitized aggregate validation/provenance are included.

## Next steps

Keep this validated chemical configuration and its strong anchor fixed for subsequent PPI/sequence experiments. Consume `ChemicalEvidence.vector` with verified index metadata and matched ligand/target budgets. Biological propagation remains a separately authorised next implementation task. Retain the full historical research record outside the software repository, resolve licensing/IP before public distribution, and obtain a future independent evaluation dataset.
