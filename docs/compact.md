# Compact human target prediction on a CPU

> **Historical guide.** See [Architecture v1.0](architecture.md) for the current research framework or [earlier configurations and releases](legacy.md) for related instructions.

This guide covers the original compact ranking. To use the compact archive together with the paired model across all 2,637 indexed human proteins, see [integrated General](local-prediction.md#how-general-works).

The compact predictor ranks human proteins for small molecules. It takes SMILES as input and returns protein identifiers, relative scores and evidence from similar reference ligands. You need one approved data bundle. Once the Python dependencies and the model are installed, prediction works offline without training, a database server or a GPU.

## Install

Use 64-bit Python 3.11. In the source folder containing `pyproject.toml`, run `python -m venv .venv`. Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash.

```bash
python -m pip install ".[compact]"
aigis compact list
```

If you received the release wheel, use `python -m pip install "./aigis-0.4.0rc7-py3-none-any.whl[compact]"` in place of the source install. The example script and test suite are included in the source distribution.

## Choose a reference

The original ChEMBL 34 reference retained 2,637 mapped human single-protein targets after activity, structure and identifier filters. The compact model uses a subset with active or weak affinity evidence in its own reference. Its ligand and neural proposals both use that subset. Choose a bundle in advance and report its name alongside the software version.

| Bundle | Reference ligands | Protein pool | What the original reference excluded |
| --- | ---: | ---: | --- |
| `compact-scaffold-20261213` | 60,077 | 1,432 | Development compounds and their scaffold groups |
| `compact-compound-20261213` | 83,889 | 1,493 | Development compounds, allowing other ligands with a shared scaffold |

JSON results report the shared identifier count (`protein_index_size`), the bundle's upper bound (`candidate_universe_size`) and the number actually considered for this molecule (`candidate_count`). Increasing `top_k` cannot recover a protein outside the shortlist. Absence from the results says little about its activity.

The scaffold bundle is a useful starting point for reproducing the more restrictive reference. The compound bundle retains more analogues. These filters were set when the models were built. The software does **not** remove a newly submitted molecule, its analogues or its publications from the installed reference.

These archives are separate from the code and are currently restricted to authorised testing. AIGIS does not download them. The older chemical reference directory and the compact ZIP serve different predictors.

From the folder containing the chosen ZIP, install into a new directory. Allow about 110 MiB for the installed model in addition to the archive.

```bash
aigis compact install compact-scaffold-20261213.zip --model-dir ./models/scaffold
aigis compact verify --model-dir ./models/scaffold
```

The installer checks all 21 files against the SHA-256 digests shipped with this version and refuses to overwrite an existing model. The predictor checks them again on load. To change versions, use a new folder. You can set `AIGIS_COMPACT_DIR` to the installed folder in place of `--model-dir`. An explicit path takes precedence.

## Predict and inspect

```bash
aigis compact predict --model-dir ./models/scaffold --smiles "Cn1c(=O)c2c(ncn2C)n(C)c1=O" --top-k 3
python examples/compact.py --model-dir ./models/scaffold
```

Use this example to check the installation. A familiar compound can match a reference ligand and gives no estimate of accuracy on new scaffolds.

For a batch, save the following as `molecules.csv` in UTF-8. Use one parent structure per row. Omit names and internal spaces from the SMILES field.

```csv
id,smiles
caffeine,Cn1c(=O)c2c(ncn2C)n(C)c1=O
aspirin,CC(=O)Oc1ccccc1C(=O)O
```

```bash
aigis compact predict --model-dir ./models/scaffold --input molecules.csv --top-k 10 --format csv --output targets.csv
```

The CSV input requires `smiles`. The `id` column is optional. A plain text file can instead contain one SMILES per line. Blank text lines are skipped and the original line numbers serve as IDs. Output follows input order. Choose a new output filename on each run. If a molecule is invalid, the command reports the input position and leaves the output unwritten. The JSON output preserves the original IDs. The CSV exporter prefixes formula-like IDs with an apostrophe.

## Python

```python
from aigis.compact import CompactPredictor

ranker = CompactPredictor("./models/scaffold")
results = ranker.predict_many(
    ["Cn1c(=O)c2c(ncn2C)n(C)c1=O", "CC(=O)Oc1ccccc1C(=O)O"], top_k=3
)
for result in results:
    for target in result["targets"]:
        print(target["rank"], target["symbol"], target["accession"], target["score"])
```

Reuse the instance across batches so the fingerprint reference and fitted models load only once. For one molecule, call `ranker.predict(smiles, top_k=10)`.

## How to interpret a prediction

The predictor compares five fingerprints with reference ligands and summarises active and weak affinity records separately. It estimates which reference study best matches the molecule's analogue series. Four compact neural encoders also propose targets. Tree models rank the combined candidates and the software averages their standardised scores. The output includes up to `top_k` proteins from this shortlist. To score all indexed proteins with the separate paired model, see [local prediction](local-prediction.md).

- `score` gives the relative order within this prediction. It has no probability or potency units. Scores from different molecules and models use different scales.
- `affinity_evidence` summarises support from related ligands with recorded affinity. `alternative_study_evidence` records support outside the leading inferred study. These are model inputs. They do not measure the causal contribution of each feature.
- `neural_addition` flags a candidate added by the neural proposals. `study_estimate` is an inferred reference document ID. It does not identify the origin of the query.
- `same_morgan2_as_reference` reports a fingerprint match. Different chemical structures can share a fingerprint. Check inputs and reference overlap before evaluating predictions.
- `disconnected_input` flags a dot in the submitted SMILES. No salt stripping, parent selection or tautomer standardisation runs automatically. Review the structure before interpreting its ranks.

Missing observations do not establish inactivity. A ranking is a research hypothesis and requires experimental follow-up.

## Reproduce the software checks

After installing the compact extra, run `python -m unittest discover -s tests -p test_compact.py -v` from the source folder. The fixture tests work without a data archive. To include live predictions set `AIGIS_TEST_MODEL_DIR` to an installed directory and rerun the command. For the complete suite install `python -m pip install ".[compact,gui,ml]"` and run `python -m unittest discover -s tests -v`.

Record the Git commit or wheel digest, bundle name, `aigis compact verify` output, Python environment, exact input structures and target count. See [licensing and redistribution](../LICENSING.md) for the separate status of software and data.
