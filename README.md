# AIGIS

<img src="website/assets/brand/aigis-wordmark.svg" alt="AIGIS molecular, protein and network shield logo" width="420">

Association-Informed Graph Integration and Scoring (AIGIS) ranks possible human protein targets for small molecules. Use the local browser app, Python API or command line to compare target hypotheses and inspect their chemical and protein evidence. The three prediction tasks run on a CPU.

**What you can run now.** This repository includes the inference software, tests and a synthetic demonstration. The trained models, reference measurements and protein data are separate from the public source. There is no public model download. You need an authorised model archive to predict targets for your own compounds.

[Project website](https://bokang-shi.github.io/AIGIS/) | [Try the walkthrough](https://bokang-shi.github.io/AIGIS/demo/) | [Local prediction guide](docs/local-prediction.md) | [Resource and licence terms](LICENSING.md)

## Try the demonstration

Use 64-bit Python 3.11. Clone the project and create an environment.

```bash
git clone https://github.com/bokang-shi/AIGIS.git
cd AIGIS
python -m venv .venv
```

Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash. Then run the following from the repository root.

```bash
python -m pip install ".[gui]"
aigis-gui --demo --open-browser
```

Open [localhost:8770](http://127.0.0.1:8770) if the browser does not launch. Select an example and explore its target list and supporting ligands. The walkthrough uses invented data and accepts only its example molecules. Press Ctrl+C in the terminal to stop.

![Synthetic example in the AIGIS demonstration](website/assets/public-gui.jpg)

## Choose a prediction task

| Task | What AIGIS ranks | Reach of the supplied model format |
| --- | --- | --- |
| General | Targets suggested by chemical neighbours and neural predictions trained on affinity data | A shortlist drawn from 1,432 proteins with the scaffold reference or 1,493 with the compound reference |
| Affinity | Proteins with evidence for activity in Ki or Kd assays | All 2,637 indexed human proteins |
| Inhibition | Proteins with evidence for activity in IC50 assays | All 2,637 indexed human proteins |

The paired model combines molecular predictions with evidence from related proteins. A protein's measured ligand counts limit how far the molecular model can change its score. Of the 2,637 proteins in the ChEMBL 34 index, 646 have no direct measurements in either restricted reference library. Interpret those predictions with particular care.

Use a ranking to shortlist proteins for experimental follow-up, compare assay types or investigate which similar ligands support a target. A score gives a relative ordering. It does not estimate a binding probability or a concentration. Missing measurements are unknowns.

## Run predictions with authorised archives

In the activated environment, place the archives you have in the current directory. Install each archive once into a new folder.

```bash
python -m pip install ".[gui,compact,transfer]"
aigis compact install compact-scaffold-20261213.zip --model-dir ./models/general
aigis transfer install transfer-fused34-01.zip --model-dir ./models/transfer
aigis compact verify --model-dir ./models/general
aigis transfer verify --model-dir ./models/transfer
aigis-gui --compact ./models/general --transfer ./models/transfer --open-browser
```

With one archive, omit the other model's install and verify commands and its launch argument. Paste a SMILES string, choose a task, then select **Predict targets**. Open a protein to inspect its evidence. For multiple structures, use **Batch** and export results as CSV or JSON.

### Command line

```bash
aigis compact predict --model-dir ./models/general --smiles "CC(=O)Oc1ccccc1C(=O)O" --top-k 10
aigis transfer predict --model-dir ./models/transfer --endpoint inhibition --smiles "CC(=O)Oc1ccccc1C(=O)O" --top-k 10
```

### Python

```python
from aigis.predictor import TargetPredictor

predictor = TargetPredictor(compact_dir="./models/general", transfer_dir="./models/transfer")
result = predictor.predict("CC(=O)Oc1ccccc1C(=O)O", task="affinity", top_k=10)
for hit in result["targets"]:
    print(hit["rank"], hit["symbol"], hit["accession"])
```

The [local prediction guide](docs/local-prediction.md) covers batch input, the two assay endpoints and how scores are combined. The [compact guide](docs/compact.md) explains how the reference filters affect coverage.

## Test and extend AIGIS

```bash
python -m pip install ".[gui,ml,compact,transfer]"
python -m unittest discover -s tests -v
```

The public tests use synthetic inputs. Checks that require installed models skip automatically. See the [test instructions](docs/local-prediction.md#testing-the-installation) to run them with your own authorised resources.

- [Chemical reference workflow](docs/gui.md) and [configuration](docs/configuration.md) for the earlier fingerprint baselines. The number of ligands retrieved, *k*, differs from the number of targets returned, *K*.
- [Research interfaces](docs/research-framework.md) for aligned features and conventional rankers using your own evidence.
- [Data preparation](docs/reference_data.md), [target alignment](docs/index_alignment.md) and [methodology](docs/methodology.md).
- [Source distribution](docs/public-distribution.md), [change log](CHANGELOG.md) and [website](website/README.md).

## Attribution

AIGIS builds on research in ligand-based target prediction. For reproducibility, record the Git commit, archive identifier, task and requested target count.

- Peón et al. (2019). [MolTarPred](https://doi.org/10.1111/cbdd.13516).
- He, Caba and Ballester (2025). [A precise comparison of molecular target prediction methods](https://doi.org/10.1039/D5DD00199D).
- EMBL-EBI. [ChEMBL release 34](https://doi.org/10.6019/chembl.database.34).

No software licence has been assigned to AIGIS. The [licensing notes](LICENSING.md) explain the separate terms for dependencies and data.
