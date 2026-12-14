<picture>
  <source media="(prefers-color-scheme: dark)" srcset="website/assets/brand/aigis-wordmark-inverse.svg">
  <img src="website/assets/brand/aigis-wordmark.svg" alt="AIGIS" width="245">
</picture>

# AIGIS · Human protein target prediction

**Association-Informed Graph Integration and Scoring (AIGIS)** ranks possible human protein targets for a small molecule. Start with a SMILES string, choose a prediction task and inspect the evidence behind each result. AIGIS runs locally on a CPU through a browser, Python or the command line.

[Explore the website](https://bokang-shi.github.io/AIGIS/) · [Try aspirin in the demo](https://bokang-shi.github.io/AIGIS/demo/?example=aspirin) · [Installation](#install-and-run-the-demo) · [Methods](https://bokang-shi.github.io/AIGIS/methodology.html) · [Research](https://bokang-shi.github.io/AIGIS/research.html)

**What you can run.** The public repository includes the RC4 inference code, tests and three synthetic examples. The [browser walkthrough](https://bokang-shi.github.io/AIGIS/demo/) needs no installation. Predicting targets for your own compounds requires an authorised model archive. Model files and reference data are separate and have no public download.

## Explore a ranking

In the [aspirin example](https://bokang-shi.github.io/AIGIS/demo/?example=aspirin), choose **Compare models** and then **Compare available models**. Target C moves from third to first. Open its [supporting evidence](https://bokang-shi.github.io/AIGIS/demo/?example=aspirin&target=C) to inspect two example ligands. Try [caffeine](https://bokang-shi.github.io/AIGIS/demo/?example=caffeine) or [lidocaine](https://bokang-shi.github.io/AIGIS/demo/?example=lidocaine) and export a CSV or JSON file.

[![AIGIS browser walkthrough showing the aspirin structure and six synthetic ranked targets](website/assets/public-gui.jpg)](https://bokang-shi.github.io/AIGIS/demo/?example=aspirin)

*The structures are real. The target names, scores, supporting evidence and network links in the walkthrough are illustrative.*

## Choose a prediction mode

| Task | Question | Eligible proteins |
| --- | --- | --- |
| General | Which targets should I investigate first? | Shortlist from 1,432 proteins with the scaffold reference or 1,493 with the compound reference |
| Affinity | Which proteins might show binding activity in K<sub>i</sub> or K<sub>d</sub> measurements? | All 2,637 indexed proteins |
| Inhibition | Which proteins might show activity in an IC<sub>50</sub> assay? | All 2,637 indexed proteins |

![AIGIS RC4. General mode ranks a chemical and neural shortlist. The paired modes combine molecular evidence, assay records and protein relationships.](website/assets/architecture.svg)

The general model looks for similar ligands, adds neural predictions and ranks candidates with tree models. The paired models also draw evidence from related proteins. They distinguish active measurements from weak ones and limit the influence of the molecular classifier when few measurements are available.

A high rank suggests an experiment to prioritise. Scores do not estimate potency or binding probability. Of the 2,637 human proteins in the ChEMBL 34 index, 646 have no direct measurements in either restricted paired library. A missing record leaves the response unknown. [How to read the evidence](docs/local-prediction.md#read-the-evidence)

## Install and run the demo

Use Git and **64-bit Python 3.11**. Clone the repository, then choose the commands for your operating system.

```bash
git clone https://github.com/bokang-shi/AIGIS.git
cd AIGIS
```

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS or Linux**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

Run the demo from the activated environment.

```bash
python -m pip install ".[gui]"
aigis-gui --demo --open-browser
```

Open [127.0.0.1:8770](http://127.0.0.1:8770/) if needed. Press Ctrl+C in the terminal to stop the server. The local demo uses the same synthetic data as the website.

## Predict with your own molecules

The following example assumes you have the compact scaffold archive in the current directory. Install it once into a new folder. To use affinity or inhibition instead, follow the [paired model instructions](docs/local-prediction.md#install).

```bash
python -m pip install ".[gui,compact,transfer]"
aigis compact install compact-scaffold-20261213.zip --model-dir ./models/general
aigis compact verify --model-dir ./models/general
aigis-gui --compact ./models/general --open-browser
```

### Command line

```bash
aigis compact predict --model-dir ./models/general --smiles "CC(=O)Oc1ccccc1C(=O)O" --top-k 10
```

### Python

```python
from aigis.predictor import TargetPredictor

model = TargetPredictor(compact_dir="./models/general")
result = model.predict("CC(=O)Oc1ccccc1C(=O)O", task="general", top_k=10)
for hit in result["targets"]:
    print(hit["rank"], hit["symbol"], hit["accession"])
```

For a series of compounds, reuse the model with `predict_many`. The [local guide](docs/local-prediction.md#batch-api-and-command-line) covers CSV input, endpoint selection and batch export. Use `aigis compact list` or `aigis transfer list` to inspect the supported archives without downloading them.

## How we evaluate rankings

The [interactive benchmark](https://bokang-shi.github.io/AIGIS/research.html#benchmark) compares the earlier **chemical presets** on 45 development drugs. At ten returned targets, the Morgan maximum and count settings recovered 62.58% and 62.12% of known targets on average. Their mean average precision was 0.4151 and 0.4464 respectively. The count setting put hits earlier on average while searching fewer ligands.

The presets change several choices together, including fingerprint radius and the number of ligands retrieved (*k*). The number of proteins returned (*K*) is a separate choice. These are development comparisons of the chemical engine. They do not estimate RC4 performance on new compounds.

[Original preset results](validation/v010_regression_020.json) · [Refined count results](validation/refined_equivalence.json) · [Metric definitions](scripts/validate_equivalence.py)

## Where to go next

| Goal | Guide |
| --- | --- |
| Compare reference coverage and exclusions | [Compact model](docs/compact.md) · [Paired scoring](docs/local-prediction.md#how-transfer-works) |
| Run the earlier chemical engine | [Reference GUI](docs/gui.md) · [Presets](docs/configuration.md) · [Method provenance](docs/methodology.md) |
| Prepare and align your own inputs | [Reference format](docs/reference_data.md) · [Target indices](docs/index_alignment.md) |
| Study the original A/B/C/D feature combinations | [Framework](docs/research-framework.md) · [Research scope](https://bokang-shi.github.io/AIGIS/research.html#scope) |
| Test or inspect a release | [Installation checks](docs/local-prediction.md#testing-the-installation) · [Distribution](docs/public-distribution.md) · [Change log](CHANGELOG.md) |

The larger offline ensemble, experimental adaptive transfer and kinase-selectivity studies are separate research work. They are not additional modes in the public application.

## Attribution and use

To make a result traceable, cite **Bokang Shi, AIGIS**, the [repository](https://github.com/bokang-shi/AIGIS), software version and commit. Record the archive or chemical preset, reference exclusions, input structures, task and target count.

### Related work and data

- Peón et al. (2019). [MolTarPred](https://pubmed.ncbi.nlm.nih.gov/30916462/).
- He, Caba and Ballester (2025). [A precise comparison of molecular target prediction methods](https://pubs.rsc.org/en/content/articlelanding/2025/dd/d5dd00199d). DOI 10.1039/D5DD00199D. [Authors’ code](https://github.com/the614/Compare-target-prediction-methods).
- EMBL-EBI (2024). [ChEMBL database, release 34](https://doi.org/10.6019/CHEMBL.database.34).

No software licence has been assigned to AIGIS. See [licensing and intellectual property](LICENSING.md) for the status of the code, dependencies and resources.
