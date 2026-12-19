# AIGIS

<img src="website/assets/brand/aigis-wordmark.svg" alt="AIGIS molecular, protein and network shield logo" width="420">

Association-Informed Graph Integration and Scoring (AIGIS) ranks possible human protein targets for small molecules. Use the local browser app, Python API or command line to compare target hypotheses and inspect their chemical and protein evidence. All four prediction tasks run on a CPU.

**RC7** adds [Fusion](docs/fusion.md). It brings together broad target associations and measured activity, then reranks 64 candidates for each molecule. Open any prediction in the app to see the two initial ranks, assay counts and the weight given to the broad evidence. The [RC6 expanded models](docs/expanded.md) and the original tasks still work with their own archives.

This repository includes the inference software, tests and a synthetic demonstration. The trained models, reference measurements and protein data are separate from the public source. There is no public model download. You need an authorised model archive to predict targets for your own compounds.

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
| Fusion | A short list based on broad associations, active and weak assay records and related proteins | 2,637 indexed human proteins, with the first 64 reranked |
| General | Targets supported by the compact ranking, Ki/Kd and IC50 evidence, and links to related proteins | All 2,637 indexed human proteins with both models installed |
| Affinity | Proteins with evidence for activity in Ki or Kd assays | All 2,637 indexed human proteins |
| Inhibition | Proteins with evidence for activity in IC50 assays | All 2,637 indexed human proteins |

Use **Fusion** for a combined ranking. Its own archive contains all the resources it needs. Choose **Affinity** or **Inhibition** for a specific assay type.

The default General model uses one compact archive and `transfer-fused34-01`. The compact archive alone keeps the original shortlist of 1,432 eligible proteins under scaffold exclusion or 1,493 under compound exclusion. With both archives, a target outside that shortlist can enter the ranking through either assay model.

The optional **expanded** model uses a different evidence filter. It can rank 2,487 proteins for General, 1,191 for Affinity and 1,740 for Inhibition. It adds patent measurements and scores only targets with direct support. The default models retain the wider candidate set.

The size of the index and the number of proteins with recorded activity differ. Fusion has a positive annotation for 2,530 of the 2,637 proteins across its references. The strength of evidence varies. Of the 2,637 proteins in the ChEMBL 34 index, 646 have no direct measurements in either paired reference library. Inspect the ligand counts and protein links before interpreting a prediction.

Use a ranking to shortlist proteins for experimental follow-up, compare assay types or investigate which similar ligands support a target. A score gives a relative ordering. It does not estimate a binding probability or a concentration. Missing measurements are unknowns.

## Run predictions with authorised archives

In the activated environment, place each authorised archive in the current directory. Install it once into a new folder. The release candidates can run side by side.

### Fusion (RC7)

```bash
python -m pip install ".[gui,fusion]"
aigis fusion install fusion-bg-01.zip --model-dir ./models/rc7
aigis fusion verify --model-dir ./models/rc7
aigis-gui --fusion ./models/rc7 --open-browser
```

To make one prediction from the terminal, run `aigis fusion predict --model-dir ./models/rc7 --smiles "CC(=O)Oc1ccccc1C(=O)O"`. See the [Fusion guide](docs/fusion.md) for the Python API, batch input, score interpretation and how to switch versions.

### General, Affinity and Inhibition

```bash
python -m pip install ".[gui,compact,transfer]"
aigis compact install compact-scaffold-20261213.zip --model-dir ./models/general
aigis transfer install transfer-fused34-01.zip --model-dir ./models/transfer
aigis compact verify --model-dir ./models/general
aigis transfer verify --model-dir ./models/transfer
aigis-gui --compact ./models/general --transfer ./models/transfer --open-browser
```

Paste a SMILES string, choose a task, then select **Predict targets**. Open a protein to inspect its evidence. For multiple structures, use **Batch** and export results as CSV or JSON.

To reproduce the original General ranking, add `--compact-general` to the launch command. With one archive, omit the other model's install and verify commands and its launch argument. The paired archive alone provides Affinity and Inhibition.

### Add the optional RC6 model

Keep the existing two directories. If you have the separate expanded archive, install it once in a new directory.

```bash
python -m pip install ".[gui,compact,transfer,expanded]"
aigis expanded install expanded-cbp23-01.zip --model-dir ./models/rc6-expanded
aigis-gui --compact ./models/general --transfer ./models/transfer --expanded ./models/rc6-expanded --open-browser
```

Choose a task labelled **expanded** to change models. For kinase assay selection, open **Compare kinase pockets**. This tool compares aligned pocket positions independently of the molecule entered. The [expanded guide](docs/expanded.md) includes Python, batch and command-line examples.

### Command line

```bash
aigis general predict --compact-dir ./models/general --transfer-dir ./models/transfer --smiles "CC(=O)Oc1ccccc1C(=O)O" --top-k 10
aigis transfer predict --model-dir ./models/transfer --endpoint inhibition --smiles "CC(=O)Oc1ccccc1C(=O)O" --top-k 10
```

### Python

```python
from aigis.predictor import TargetPredictor

predictor = TargetPredictor(compact_dir="./models/general", transfer_dir="./models/transfer")
result = predictor.predict("CC(=O)Oc1ccccc1C(=O)O", task="general", top_k=10)
for hit in result["targets"]:
    print(hit["rank"], hit["symbol"], hit["accession"])
```

The [local prediction guide](docs/local-prediction.md) covers batch input, the two assay endpoints and how scores are combined. The [compact guide](docs/compact.md) explains how the reference filters affect coverage.

## Test and extend AIGIS

```bash
python -m pip install ".[gui,ml,compact,transfer,expanded,fusion]"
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
- [BindingDB in 2024](https://doi.org/10.1093/nar/gkae1075). The expanded model uses filtered human protein measurements from patents through 2023.

No software licence has been assigned to AIGIS. The [licensing notes](LICENSING.md) explain the separate terms for dependencies and data.
