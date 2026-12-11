# AIGIS

<img src="website/assets/brand/aigis-wordmark.svg" alt="AIGIS molecular, protein and network shield logo" width="420">

Association-Informed Graph Integration and Scoring (AIGIS) is a computational tool for molecular target prediction in small-molecule drug discovery using biological networks. AIGIS combines a working chemical prediction engine with explicit interfaces for protein metadata, biological relationship networks and conventional learned ranking.

[Project website](https://bokang-shi.github.io/AIGIS/) Â· [Interactive walkthrough](https://bokang-shi.github.io/AIGIS/demo/) Â· [Installation and GUI](docs/gui.md) Â· [Architecture](docs/research-framework.md) Â· [Licensing status](LICENSING.md)

The approved green website and GUI identity is proposed on `codex/visual-identity` in [draft PR #3](https://github.com/bokang-shi/AIGIS/pull/3). See the [design system](DESIGN_SYSTEM.md), [before-and-after comparison and preview instructions](VISUAL_REDESIGN_SUMMARY.md), [regression report](REGRESSION_TEST_REPORT.md) and [asset audit](PUBLIC_ASSET_AUDIT.md). The redesign reaches the production site after review and merge.

![The actual public GUI displaying clearly labelled synthetic example data](website/assets/public-gui.jpg)

The public application reuses the research workspace's visual design. It supports molecular input and drawings, target tables, supporting ligands, chemical similarity, model comparison, batch prediction, CSV/JSON exports and explicit model/resource availability. The screenshot contains synthetic demonstration data, not measured targets or private Model D predictions.

## Quick start

Use Python 3.11 and a checkout containing this upgrade. The review branch is explicit below; use main after merge.

```bash
git clone --branch codex/visual-identity https://github.com/bokang-shi/AIGIS.git
cd AIGIS
python -m venv .venv
# Activate .venv using the command appropriate for your shell, then:
python -m pip install ".[gui]"
aigis-gui --demo --open-browser
```

Alternatively invoke `.venv/Scripts/python -m aigis.gui.cli` on Windows or `.venv/bin/python -m aigis.gui.cli` on macOS/Linux. The server binds to localhost at port 8770. The [Windows demo launcher](scripts/Launch_AIGIS_Demo.cmd) uses the Python environment selected by your shell. No PyPI publication or native executable is implied.

`--demo` is an explicit synthetic walkthrough requiring no reference database. It accepts only the listed examples. It never supplies fallback results for a missing real model or reference.

## Genuine chemical prediction

Supply a compatible external AIGIS reference bundle:

```bash
aigis-gui --reference ./reference-bundle --open-browser
```

Python API:

```python
from aigis import ChemicalPredictor

with ChemicalPredictor("reference-bundle", configuration="moltarpred_refined") as predictor:
    for target in predictor.predict("CC(=O)Oc1ccccc1C(=O)O", top_k=10):
        print(target.rank, target.uniprot_accession, target.chemical_evidence_score)
```

Existing CLI:

```bash
aigis predict --reference ./reference-bundle --configuration moltarpred_refined --smiles 'CC(=O)Oc1ccccc1C(=O)O' --top-k 10
```

The existing constructor default remains `aigis_default`; the GUI explicitly selects the recommended refined preset. Public chemical APIs, defaults, fingerprint generation, identity exclusions and ranking logic are unchanged.

## Available predictors and interfaces

| Mode | Public availability | Required resources |
| --- | --- | --- |
| MolTarPred refined | Live chemical inference through API, CLI and GUI | Compatible reference; Morgan r2 / Dice / ligand k50 / support count |
| MolTarPred maximum | Live chemical inference through API, CLI and GUI | Compatible reference; Morgan r2 / Dice / ligand k500 / maximum similarity |
| AIGIS chemical default | Existing chemical preset, also in GUI | Compatible reference; Morgan r3 / Dice / ligand k500 / maximum similarity |
| MACCS anchor | Existing chemical preset, also in GUI | Compatible reference; MACCS / Dice / ligand k100 / maximum similarity |
| Historical order-control presets | Existing API/CLI; not a recommended GUI default | Compatible reference; see configuration guide |
| Synthetic chemical/integrated examples | GUI and static website | Invented target labels, scores, similarities and relationships |
| Pretrained Models A/B/C/D | Not bundled; unavailable in the public GUI | Separately cleared exact feature providers and trained artifacts |
| Pharmacological correction and other research predictors | Not bundled | Complete separately provisioned providers and models |
| User-trained conventional ranker | Public opt-in research framework | User-supplied aligned features, explicit training roles and optional ML dependencies |

The number of retrieved ligands, **k**, differs from the final target budget, **K**. Chemical presets may produce different candidate pools; raw comparison does not isolate biological value.

## Architecture and extensions

![AIGIS evidence and ranking architecture](website/assets/architecture.svg)

The public `aigis.framework` namespace supplies aligned evidence blocks, sparse graph/candidate interfaces, conventional logistic/HGB training and versioned model artifacts. A/B/C/D specify chemical-only, chemical+metadata, chemical+relationships and all-three feature schemas. These public interfaces do not recreate private historical feature recipes or weights.

```bash
python -m pip install ".[ml]"
python examples/research_demo.py --output demo_output
aigis research inspect demo_output/features
aigis research train --features demo_output/features --architecture D --output another_model
aigis research predict --features demo_output/features --model another_model --trusted-model --top-k 3 --output predictions.json
```

This example uses synthetic evidence. See the [framework guide](docs/research-framework.md) for custom evidence, target-order contracts, training roles and trusted model loading, and the [GUI provider contract](docs/gui.md#extension-contract) for graphical integration.

## Reference resources

Real databases, fingerprint caches, protein mappings and trained research artifacts are external. The reference loader validates checksums, the RDKit version and protein ordering. Schema-2 overlays also bind their schema-1 base. Missing or incompatible references fail explicitly.

The [reference guide](docs/reference_data.md) documents the existing exporter and exact contracts. Its project-input exporter requires compatible prepared artifacts; it is not a turnkey downloader for a newly curated database. Database access, source/release attribution and redistribution permissions require separate attention. Broad historical ChEMBL targets and the screened human-protein reference are distinct scopes.

## Documentation

- [Install, launch, configure, batch, export and troubleshoot](docs/gui.md)
- [Public/private software scope](docs/public-distribution.md)
- [Website development and Pages deployment](website/README.md)
- [Chemical configuration](docs/configuration.md)
- [Methodology and attribution](docs/methodology.md)
- [Reference preparation and relocation](docs/reference_data.md)
- [Target index alignment](docs/index_alignment.md)
- [Software validation and historical limitations](docs/validation.md)
- [Research evidence and model interfaces](docs/research-framework.md)

## Scientific status

AIGIS is research software. Molecular drawings, working inference and software regression tests do not establish a novel method or independent scientific superiority. Scores are evidence measures, not calibrated binding probabilities. Unrecorded associations are not measured negatives. Previously consumed development results are not independent confirmation. Private experiments and confidential numerical findings are not published by this upgrade.

## Citation and attribution

AIGIS acknowledges PeÃ³n et al. (2019), *MolTarPred: A web tool for comprehensive target prediction with reliability estimation*, [doi:10.1111/cbdd.13516](https://doi.org/10.1111/cbdd.13516); He, Caba & Ballester (2025), *A precise comparison of molecular target prediction methods*, [doi:10.1039/D5DD00199D](https://doi.org/10.1039/D5DD00199D); and EMBL-EBI [ChEMBL_34](https://doi.org/10.6019/chembl.database.34). Cite the exact software commit and configuration used. Do not describe AIGIS as a peer-reviewed new method solely because this implementation is available.

RDKit, NumPy, Flask and optional dependencies retain their own terms. No upstream implementation, real dataset or research model is bundled. **No software licence is assigned by this update.** Public visibility does not settle institutional IP, model disclosure or reuse rights; see [LICENSING.md](LICENSING.md).
