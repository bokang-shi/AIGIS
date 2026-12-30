# Licensing and data access

AIGIS source code is publicly readable. No software licence has been assigned to AIGIS. Rights to the software, model weights and underlying data are separate.

The repository provides source code, configuration, example predictions and aggregate research results. Fitted models, underlying assay records and private reference banks require separate access. The software reads local model assets.

## Data sources

[ChEMBL's official terms](https://chembl.gitbook.io/chembl-interface-documentation/frequently-asked-questions/general-questions) identify the database as CC BY-SA 3.0 Unported: attribution, release identification and share-alike conditions apply to adaptations redistributed under those terms. Reference bundles include corrected/filtered ChEMBL-derived data and UniProt-derived mapping, so data redistribution requires separate review of those sources. No real database, derived reference, identity catalogue, protein mapping or fingerprint cache is committed here. No commercial calculated-property fields are exported. ChEMBL_34 is cited explicitly; later releases are not substituted.

UniProt identifies its copyrightable database content as CC BY 4.0 in its [official API documentation](https://www.uniprot.org/api-documentation/proteomes) and [dataset licence metadata](https://sparql.uniprot.org/.well-known/void). Preserve attribution/release and review the combined derived mapping's redistribution obligations separately from AIGIS software licensing.

## Software and attribution

The archived `the614/Compare-target-prediction-methods` checkout at commit `736477318c1f26299c7696d7eb94d393596f0732` contains no explicit LICENSE/LICENCE/COPYING file, and no licence grant was found in its README. Public source availability is not assumed to permit relicensing. AIGIS does not copy those upstream implementation files. It consolidates the project's own Phase II-C generator, retrieval, maximum-evidence and ranking code, with provenance in [the methodology document](docs/methodology.md). This does not settle possible derivation or institutional ownership questions; retain the research record and obtain the necessary review.

Dependencies are installed normally, not vendored:

| Dependency | Checked version | Licence/status |
|---|---|---|
| RDKit | 2024.3.4 | BSD-3-Clause, verified in the installed distribution; [official overview](https://www.rdkit.org/docs/Overview.html). |
| NumPy | 1.26.4 | BSD-3-Clause terms in the installed distribution; [official licence](https://numpy.org/doc/stable/license.html). Its binary distribution includes additional notices. |
| psycopg2-binary, export only | 2.9.13 | LGPL with exceptions, as stated by the installed distribution. No PostgreSQL client binary is copied into AIGIS. |
| SciPy, optional biology/ML/validation | 1.17.1 | BSD-3-Clause, with binary dependency notices retained by its distribution. |
| scikit-learn, optional ML | 1.2.0 | BSD-3-Clause, verified in installed COPYING. |
| joblib, optional ML | 1.6.0 | BSD-3-Clause, verified in installed licence and metadata. |
| pandas, optional pharmacology adapters | 2.2.2 | BSD-3-Clause, verified in installed licence. |
| Biopython, optional structure adapters | 1.85 | Biopython License Agreement; individual-file exceptions and included notices remain applicable. |
| Pillow, transitive RDKit dependency | 13.0.0 in the clean environment | MIT-CMU as identified by the installed wheel metadata; no Pillow source/binary is vendored. |

Dependency licence obligations still apply when distributing packages or deployments. Their licences do not automatically determine the licence of project-authored AIGIS code.

Flask, PyTorch, LightGBM, safetensors and tokenizers are optional dependencies with their own terms. See [package dependencies](pyproject.toml).

<details>
<summary>Additional data sources and dependency notices</summary>

## Compact predictor

The compact extra installs LightGBM 4.6.0 (MIT), SciPy 1.17.1 and threadpoolctl (BSD-3-Clause). These dependencies ship separately. The source includes the inference algorithm, feature calculations and checksums.

The two external archives contain ligand fingerprints, study and measurement summaries, human protein mappings and fitted model parameters. ChEMBL and UniProt terms apply to their respective material. The treatment of any adapted database and of the fitted parameters needs a separate review. No rights to redistribute either archive are granted here. See [the model guide](docs/compact.md) and [Imperial's student IP guidance](https://www.imperial.ac.uk/enterprise/staff/working-with-industry/intellectual-property-guidance/student-ip-guidance/).

## Paired research model

The repository contains source code for the CPU inference algorithm and file digests. It contains no model weights, chemical reference library, protein matrices or live predictions.

The transfer archives combine ChEMBL-derived fingerprints and responses with numerical relationships from multiple protein resources. Before any redistribution, record the applicable versions, component terms and attribution for each source, including embeddings and structural inputs. Archive access and the rights to distribute derivative data or trained parameters are separate questions. The current bundle also includes fitted molecular classifiers and combination weights. This repository grants no access to these archives.

## Expanded model and kinase panel

The optional model uses filtered human ChEMBL 34 records, patent measurements curated by [BindingDB](https://doi.org/10.1093/nar/gkae1075) through 2023 and a separately prepared kinase pocket panel. The source distribution contains inference code and file digests only. It excludes weights, target counts by source, assay records, alignments and numerical pocket comparisons. Check the provenance and terms of each component before sharing any derived archive. The expanded Python dependencies are installed separately.

</details>
